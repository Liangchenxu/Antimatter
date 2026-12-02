"""Wave32 vs Reference 跨架构高并发差分模糊测试引擎 v0.2.0。

升级特性：
- 覆盖 **8 大前向融合算子 + 5 大反向梯度内核（共 13 个目标）**；
- 全面支持 **FP16 / BF16 / FP32** 跨精度对比（精确实现 BF16 16-bit 严格单调 ULP 距离计算，
  解决 `+0.0 / -0.0` 跨零偏移）；
- 单次战役默认执行 **2,000+ 组对抗用例**，输出全量 JSONL、精选 Edge-Case JSONL 与按
  `operator × direction × dtype` 三维细分统计汇总，直接对齐 XERJ Corpus Hub 语料标准。
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.fuzz.generators import (
    FuzzCaseSpec,
    build_strided_host_array,
    generate_fuzz_corpus_plan,
    make_extreme_range_array,
    make_subnormal_array,
    quantize_to_bf16_float32,
)
from antimatter.kernels import TRITON_AVAILABLE
from antimatter.kernels.attention import (
    flash_attention_reference_numpy,
    flash_attention_triton,
    paged_attention_decode_triton,
    paged_attention_reference_numpy,
    paged_flash_decode_triton,
)
from antimatter.kernels.cross_entropy import (
    cross_entropy_backward_reference_numpy,
    cross_entropy_backward_triton,
    cross_entropy_reference_numpy,
    cross_entropy_triton,
)
from antimatter.kernels.int8_paged_attention import (
    int8_paged_attention_reference_numpy,
    int8_paged_flash_decode_triton,
    quantize_kv_int8_numpy,
)
from antimatter.kernels.rmsnorm import (
    rmsnorm_backward_reference_numpy,
    rmsnorm_backward_triton,
    rmsnorm_reference_numpy,
    rmsnorm_triton,
)
from antimatter.kernels.rope import (
    build_rope_cache_numpy,
    rope_backward_reference_numpy,
    rope_backward_triton,
    rope_reference_numpy,
    rope_triton,
)
from antimatter.kernels.softmax import (
    softmax_backward_reference_numpy,
    softmax_backward_triton,
    softmax_reference_numpy,
    softmax_triton,
)
from antimatter.kernels.swiglu import (
    swiglu_backward_reference_numpy,
    swiglu_backward_triton,
    swiglu_reference_numpy,
    swiglu_triton,
)


@dataclass
class DiffMetrics:
    """两份输出张量的逐元素数值差分指标。"""

    max_abs_err: float
    mean_abs_err: float
    max_rel_err: float
    max_ulp_diff: int
    nan_mismatch: int
    inf_mismatch: int
    ref_nan_count: int
    dut_nan_count: int
    worst_index: List[int]
    worst_ref_val: float
    worst_dut_val: float


@dataclass
class FuzzOutcome:
    """单条差分测试的完整取证记录（可直接序列化至 XERJ JSONL 语料）。"""

    schema_version: str
    case_id: str
    operator: str
    direction: str
    category: str
    seed: int
    dtype: str
    shape: List[int]
    strides_desc: str
    params: Dict[str, Any]
    backend: str
    verdict: str  # PASS | PRECISION_DRIFT | SUBNORMAL_FTZ_DRIFT | NUMERICAL_INSTABILITY | RUNTIME_ERROR
    elapsed_ms: float
    metrics: Optional[Dict[str, Any]]
    repro_hint: str
    error: str = ""


def _ordered_float_bits(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """将 fp16 / bf16 / fp32 映射为严格单调递增有符号整数，用于精确 IEEE-754 ULP 距离计算。

    `+0.0` 与 `-0.0` 均映射到 `0`，避免跨零时产生虚假 `0x8000` / `0x80000000` 偏移。
    """
    if dtype_name == "fp16":
        a16 = np.asarray(arr, dtype=np.float16)
        bits = a16.view(np.uint16).astype(np.int32)
        mag = bits & 0x7FFF
        return np.where((bits & 0x8000) != 0, -mag, mag)
    if dtype_name == "bf16":
        # BF16 即 float32 高 16 位
        a32 = quantize_to_bf16_float32(arr)
        bits16 = (a32.view(np.uint32) >> np.uint32(16)).astype(np.int32)
        mag = bits16 & 0x7FFF
        return np.where((bits16 & 0x8000) != 0, -mag, mag)
    if dtype_name == "fp32":
        a32 = np.asarray(arr, dtype=np.float32)
        bits = a32.view(np.uint32).astype(np.int64)
        mag = bits & 0x7FFFFFFF
        return np.where((bits & 0x80000000) != 0, -mag, mag)
    raise ValueError(f"ULP 计算仅支持 fp16/bf16/fp32，收到 {dtype_name}")


def compute_diff_metrics(
    ref_fp64: np.ndarray,
    dut_arr: np.ndarray,
    target_dtype: str,
) -> DiffMetrics:
    """计算待测输出与 CPU FP64 黄金参考之间的误差与位级 ULP 偏移。"""
    ref64 = np.asarray(ref_fp64, dtype=np.float64)
    dut64 = np.asarray(dut_arr, dtype=np.float64)

    ref_nan = np.isnan(ref64)
    dut_nan = np.isnan(dut64)
    ref_inf = np.isinf(ref64)
    dut_inf = np.isinf(dut64)

    nan_mismatch = int(np.sum(ref_nan != dut_nan))
    inf_mismatch = int(
        np.sum((ref_inf != dut_inf) | (ref_inf & dut_inf & (np.sign(ref64) != np.sign(dut64))))
    )

    finite_mask = np.isfinite(ref64) & np.isfinite(dut64)
    if np.any(finite_mask):
        abs_diff = np.where(finite_mask, np.abs(dut64 - ref64), 0.0)
        rel_denom = np.maximum(np.abs(ref64), 1e-7)
        rel_diff = np.where(finite_mask, abs_diff / rel_denom, 0.0)
        max_abs = float(np.max(abs_diff))
        mean_abs = float(np.mean(abs_diff[finite_mask]))
        max_rel = float(np.max(rel_diff))
        flat_idx = int(np.argmax(abs_diff))
        worst_idx = [int(i) for i in np.unravel_index(flat_idx, abs_diff.shape)]
        worst_ref = float(ref64.flat[flat_idx])
        worst_dut = float(dut64.flat[flat_idx])

        if target_dtype == "fp16":
            ref_cast = np.clip(ref64, np.finfo(np.float16).min, np.finfo(np.float16).max).astype(np.float16)
            dut_cast = np.asarray(dut_arr, dtype=np.float16)
        elif target_dtype == "bf16":
            ref_cast = quantize_to_bf16_float32(np.clip(ref64, -3.38e38, 3.38e38))
            dut_cast = quantize_to_bf16_float32(dut_arr)
        else:
            ref_cast = np.clip(ref64, np.finfo(np.float32).min, np.finfo(np.float32).max).astype(np.float32)
            dut_cast = np.asarray(dut_arr, dtype=np.float32)

        ref_ord = _ordered_float_bits(ref_cast, target_dtype)
        dut_ord = _ordered_float_bits(dut_cast, target_dtype)
        ulp_arr = np.where(finite_mask, np.abs(dut_ord - ref_ord), 0)
        max_ulp = int(np.max(ulp_arr))
    else:
        max_abs = 0.0
        mean_abs = 0.0
        max_rel = 0.0
        max_ulp = 0
        worst_idx = []
        worst_ref = 0.0
        worst_dut = 0.0

    return DiffMetrics(
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        max_rel_err=max_rel,
        max_ulp_diff=max_ulp,
        nan_mismatch=nan_mismatch,
        inf_mismatch=inf_mismatch,
        ref_nan_count=int(np.sum(ref_nan)),
        dut_nan_count=int(np.sum(dut_nan)),
        worst_index=worst_idx,
        worst_ref_val=worst_ref,
        worst_dut_val=worst_dut,
    )


def classify_verdict(spec: FuzzCaseSpec, m: DiffMetrics) -> str:
    """根据精度物理分辨率与误差门限对差分结果精准分级。"""
    if m.nan_mismatch > 0 or m.inf_mismatch > 0:
        return "NUMERICAL_INSTABILITY"

    # 若按目标精度量化后位级差异 <= 2 ULP，属于目标浮点格式固有表示极限
    if m.max_ulp_diff <= 2:
        return "PASS"

    if spec.dtype == "bf16":
        abs_tol = 2e-2 if spec.operator in ("flash_attention", "paged_attention_decode", "int8_paged_flash_decode") else 1.5e-2
        rel_tol = 4e-2
    elif spec.dtype == "fp16":
        abs_tol = 5e-3 if spec.operator in ("flash_attention", "paged_attention_decode", "int8_paged_flash_decode") else 2e-3
        rel_tol = 2e-2
    else:
        abs_tol = 1e-4
        rel_tol = 1e-3

    if spec.category == "extreme_range":
        abs_tol *= 5.0
        rel_tol *= 3.0

    if m.max_abs_err <= abs_tol or (m.max_rel_err <= rel_tol and m.max_abs_err <= abs_tol * 20.0):
        return "PASS"

    if spec.category == "subnormal_float":
        return "SUBNORMAL_FTZ_DRIFT"
    return "PRECISION_DRIFT"


def _make_input_tensor_np(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    category: str,
    dtype_name: str,
    mode: str = "normal",
) -> np.ndarray:
    if category == "subnormal_float":
        return make_subnormal_array(rng, shape, dtype_name)
    if category == "extreme_range":
        return make_extreme_range_array(rng, shape, dtype_name, mode=mode)
    if dtype_name == "fp16":
        return rng.normal(0.0, 1.0, size=shape).astype(np.float16)
    if dtype_name == "bf16":
        return quantize_to_bf16_float32(rng.normal(0.0, 1.0, size=shape))
    return rng.normal(0.0, 1.0, size=shape).astype(np.float32)


def _to_gpu(arr: np.ndarray, device, dtype_name: str):
    import torch

    t = torch.from_numpy(np.ascontiguousarray(arr))
    if dtype_name == "bf16":
        return t.to(device=device, dtype=torch.bfloat16)
    if dtype_name == "fp16":
        return t.to(device=device, dtype=torch.float16)
    return t.to(device=device, dtype=torch.float32)


def _from_gpu(tensor, dtype_name: str) -> np.ndarray:
    import torch

    if dtype_name == "bf16" or tensor.dtype == torch.bfloat16:
        return tensor.to(torch.float32).cpu().numpy()
    return tensor.cpu().numpy()


def _cast_cpu_selftest(ref: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "fp16":
        return np.clip(ref, np.finfo(np.float16).min, np.finfo(np.float16).max).astype(np.float16)
    if dtype_name == "bf16":
        return quantize_to_bf16_float32(np.clip(ref, -3.38e38, 3.38e38))
    return np.clip(ref, np.finfo(np.float32).min, np.finfo(np.float32).max).astype(np.float32)


def run_single_fuzz_case(
    spec: FuzzCaseSpec,
    use_gpu_triton: bool = True,
    device_id: int = 0,
) -> FuzzOutcome:
    """执行单条前向或反向差分模糊测试并输出取证结果。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(spec.seed)
    backend = "triton_gfx1100_wave32" if (use_gpu_triton and TRITON_AVAILABLE) else "cpu_reference_selftest"
    repro_hint = (
        f"antimatter fuzz --replay-seed {spec.seed} --op {spec.operator} "
        f"--dir {spec.direction} --category {spec.category} --dtype {spec.dtype}"
    )

    try:
        if use_gpu_triton:
            import torch

            if not torch.cuda.is_available() or not TRITON_AVAILABLE:
                raise RuntimeError("GPU 或 Triton 不可用。")
            device = torch.device(f"cuda:{device_id}")
            t_dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[spec.dtype]
        else:
            torch = None
            device = None
            t_dt = None

        op = spec.operator
        direction = spec.direction
        mode = str(spec.params.get("mode", "normal"))
        metric_dtype = spec.dtype

        if op == "rmsnorm" and direction == "fwd":
            M, N = spec.shape
            x_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            w_np = _make_input_tensor_np(rng, (N,), "normal", spec.dtype)
            eps = float(spec.params.get("eps", 1e-6))
            x_view = build_strided_host_array(x_np, int(spec.params.get("col_stride", 1)), int(spec.params.get("row_stride", 1))) if spec.category == "large_stride" else x_np
            ref = rmsnorm_reference_numpy(x_view, w_np, eps=eps)
            if use_gpu_triton:
                if spec.category == "large_stride":
                    rs, cs = int(spec.params.get("row_stride", 2)), int(spec.params.get("col_stride", 3))
                    poison = torch.full((M * rs, N * cs), 1337.0, device=device, dtype=t_dt)
                    poison[::rs, ::cs] = _to_gpu(x_np, device, spec.dtype)
                    x_gpu = poison[::rs, ::cs]
                else:
                    x_gpu = _to_gpu(x_np, device, spec.dtype)
                dut = _from_gpu(rmsnorm_triton(x_gpu, _to_gpu(w_np, device, spec.dtype), eps=eps, autotune=False, block_n=256), spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "rmsnorm" and direction == "bwd":
            M, N = spec.shape
            x_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            dy_np = _make_input_tensor_np(rng, (M, N), "normal", spec.dtype)
            w_np = _make_input_tensor_np(rng, (N,), "normal", spec.dtype)
            eps = float(spec.params.get("eps", 1e-6))
            ref_dx, _ = rmsnorm_backward_reference_numpy(dy_np, x_np, w_np, eps=eps)
            ref = ref_dx
            if use_gpu_triton:
                dx_g, _ = rmsnorm_backward_triton(
                    _to_gpu(dy_np, device, spec.dtype),
                    _to_gpu(x_np, device, spec.dtype),
                    _to_gpu(w_np, device, spec.dtype),
                    eps=eps,
                    block_n=256,
                )
                dut = _from_gpu(dx_g, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "online_softmax" and direction == "fwd":
            M, N = spec.shape
            x_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            x_view = build_strided_host_array(x_np, int(spec.params.get("col_stride", 1)), int(spec.params.get("row_stride", 1))) if spec.category == "large_stride" else x_np
            ref = softmax_reference_numpy(x_view)
            if use_gpu_triton:
                if spec.category == "large_stride":
                    rs, cs = int(spec.params.get("row_stride", 2)), int(spec.params.get("col_stride", 3))
                    poison = torch.full((M * rs, N * cs), 1337.0, device=device, dtype=t_dt)
                    poison[::rs, ::cs] = _to_gpu(x_np, device, spec.dtype)
                    x_gpu = poison[::rs, ::cs]
                else:
                    x_gpu = _to_gpu(x_np, device, spec.dtype)
                dut = _from_gpu(softmax_triton(x_gpu, autotune=False, block_n=256), spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "online_softmax" and direction == "bwd":
            M, N = spec.shape
            x_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            y_np = _cast_cpu_selftest(softmax_reference_numpy(x_np), spec.dtype)
            dy_np = _make_input_tensor_np(rng, (M, N), "normal", spec.dtype)
            ref = softmax_backward_reference_numpy(dy_np, y_np)
            if use_gpu_triton:
                dx_g = softmax_backward_triton(_to_gpu(dy_np, device, spec.dtype), _to_gpu(y_np, device, spec.dtype), block_n=256)
                dut = _from_gpu(dx_g, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "rope" and direction == "fwd":
            B, S, H, D = spec.shape
            x_np = _make_input_tensor_np(rng, (B, S, H, D), spec.category, spec.dtype, mode=mode)
            cos64, sin64 = build_rope_cache_numpy(S, D)
            cos_np = _cast_cpu_selftest(cos64, spec.dtype)
            sin_np = _cast_cpu_selftest(sin64, spec.dtype)
            ref = rope_reference_numpy(x_np, cos_np, sin_np)
            if use_gpu_triton:
                if spec.params.get("transposed"):
                    x_gpu = _to_gpu(np.transpose(x_np, (0, 2, 1, 3)).copy(), device, spec.dtype).transpose(1, 2)
                else:
                    x_gpu = _to_gpu(x_np, device, spec.dtype)
                dut = _from_gpu(
                    rope_triton(x_gpu, _to_gpu(cos_np, device, spec.dtype), _to_gpu(sin_np, device, spec.dtype), autotune=False, block_h=4, block_d=64),
                    spec.dtype,
                )
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "rope" and direction == "bwd":
            B, S, H, D = spec.shape
            dy_np = _make_input_tensor_np(rng, (B, S, H, D), spec.category, spec.dtype, mode=mode)
            cos64, sin64 = build_rope_cache_numpy(S, D)
            cos_np = _cast_cpu_selftest(cos64, spec.dtype)
            sin_np = _cast_cpu_selftest(sin64, spec.dtype)
            ref = rope_backward_reference_numpy(dy_np, cos_np, sin_np)
            if use_gpu_triton:
                dut = _from_gpu(
                    rope_backward_triton(_to_gpu(dy_np, device, spec.dtype), _to_gpu(cos_np, device, spec.dtype), _to_gpu(sin_np, device, spec.dtype)),
                    spec.dtype,
                )
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "swiglu" and direction == "fwd":
            M, N = spec.shape
            g_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            u_np = _make_input_tensor_np(rng, (M, N), "normal", spec.dtype)
            if spec.category == "large_stride":
                rs, cs = int(spec.params.get("row_stride", 2)), int(spec.params.get("col_stride", 3))
                g_v = build_strided_host_array(g_np, cs, rs)
                u_v = build_strided_host_array(u_np, cs, rs)
            else:
                g_v, u_v = g_np, u_np
            ref = swiglu_reference_numpy(g_v, u_v)
            if use_gpu_triton:
                if spec.category == "large_stride":
                    rs, cs = int(spec.params.get("row_stride", 2)), int(spec.params.get("col_stride", 3))
                    pg = torch.full((M * rs, N * cs), 1337.0, device=device, dtype=t_dt)
                    pu = torch.full((M * rs, N * cs), 1337.0, device=device, dtype=t_dt)
                    pg[::rs, ::cs] = _to_gpu(g_np, device, spec.dtype)
                    pu[::rs, ::cs] = _to_gpu(u_np, device, spec.dtype)
                    g_gpu, u_gpu = pg[::rs, ::cs], pu[::rs, ::cs]
                else:
                    g_gpu, u_gpu = _to_gpu(g_np, device, spec.dtype), _to_gpu(u_np, device, spec.dtype)
                dut = _from_gpu(swiglu_triton(g_gpu, u_gpu, autotune=False, block_n=256), spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "swiglu" and direction == "bwd":
            M, N = spec.shape
            g_np = _make_input_tensor_np(rng, (M, N), spec.category, spec.dtype, mode=mode)
            u_np = _make_input_tensor_np(rng, (M, N), "normal", spec.dtype)
            dy_np = _make_input_tensor_np(rng, (M, N), "normal", spec.dtype)
            ref_dg, _ = swiglu_backward_reference_numpy(dy_np, g_np, u_np)
            ref = ref_dg
            if use_gpu_triton:
                dg_g, _ = swiglu_backward_triton(
                    _to_gpu(dy_np, device, spec.dtype),
                    _to_gpu(g_np, device, spec.dtype),
                    _to_gpu(u_np, device, spec.dtype),
                    block_n=256,
                )
                dut = _from_gpu(dg_g, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "online_cross_entropy" and direction == "fwd":
            M, V = spec.shape
            logits_np = _make_input_tensor_np(rng, (M, V), spec.category, spec.dtype, mode=mode)
            targets_np = rng.integers(0, V, size=(M,), dtype=np.int64)
            if spec.params.get("has_ignore") and M > 1:
                targets_np[0] = -100
            ref_loss, _ = cross_entropy_reference_numpy(logits_np, targets_np, ignore_index=-100)
            ref = ref_loss
            metric_dtype = "fp32"  # loss 输出恒为 FP32
            if use_gpu_triton:
                loss_g, _ = cross_entropy_triton(
                    _to_gpu(logits_np, device, spec.dtype),
                    torch.from_numpy(targets_np).to(device=device),
                    ignore_index=-100,
                    autotune=False,
                    block_v=512,
                )
                dut = loss_g.cpu().numpy()
            else:
                dut = ref.astype(np.float32)

        elif op == "online_cross_entropy" and direction == "bwd":
            M, V = spec.shape
            logits_np = _make_input_tensor_np(rng, (M, V), spec.category, spec.dtype, mode=mode)
            targets_np = rng.integers(0, V, size=(M,), dtype=np.int64)
            if spec.params.get("has_ignore") and M > 1:
                targets_np[0] = -100
            dloss_np = rng.normal(0.0, 1.0, size=(M,)).astype(np.float32)
            ref = cross_entropy_backward_reference_numpy(logits_np, targets_np, dloss_np, ignore_index=-100)
            if use_gpu_triton:
                lg = _to_gpu(logits_np, device, spec.dtype)
                tg = torch.from_numpy(targets_np).to(device=device)
                _, lse_g = cross_entropy_triton(lg, tg, ignore_index=-100, autotune=False, block_v=512)
                dlg = cross_entropy_backward_triton(
                    lg, tg, lse_g, torch.from_numpy(dloss_np).to(device=device), ignore_index=-100, inplace=False, block_v=512
                )
                dut = _from_gpu(dlg, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "flash_attention" and direction == "fwd":
            B, H, S, D = spec.shape
            causal = bool(spec.params.get("causal", True))
            q_np = _make_input_tensor_np(rng, (B, H, S, D), spec.category, spec.dtype, mode=mode)
            k_np = _make_input_tensor_np(rng, (B, H, S, D), spec.category, spec.dtype, mode=mode)
            v_np = _make_input_tensor_np(rng, (B, H, S, D), spec.category, spec.dtype, mode=mode)
            ref = flash_attention_reference_numpy(q_np, k_np, v_np, causal=causal)
            if use_gpu_triton:
                if spec.params.get("sliced_stride"):
                    q_big = torch.full((B, H, S * 2, D), 1337.0, device=device, dtype=t_dt)
                    k_big = torch.full((B, H, S * 2, D), 1337.0, device=device, dtype=t_dt)
                    v_big = torch.full((B, H, S * 2, D), 1337.0, device=device, dtype=t_dt)
                    q_big[:, :, ::2, :] = _to_gpu(q_np, device, spec.dtype)
                    k_big[:, :, ::2, :] = _to_gpu(k_np, device, spec.dtype)
                    v_big[:, :, ::2, :] = _to_gpu(v_np, device, spec.dtype)
                    q_g, k_g, v_g = q_big[:, :, ::2, :], k_big[:, :, ::2, :], v_big[:, :, ::2, :]
                else:
                    q_g, k_g, v_g = _to_gpu(q_np, device, spec.dtype), _to_gpu(k_np, device, spec.dtype), _to_gpu(v_np, device, spec.dtype)
                dut = _from_gpu(flash_attention_triton(q_g, k_g, v_g, causal=causal, autotune=False, block_m=32, block_n=32), spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "paged_attention_decode" and direction == "fwd":
            B, H_Q, H_KV, ctx_len, D = spec.shape
            page_size = int(spec.params.get("page_size", 16))
            splits = int(spec.params.get("num_splits", 1))
            pages_per_seq = (ctx_len + page_size - 1) // page_size
            total_blocks = B * pages_per_seq + 3
            q_np = _make_input_tensor_np(rng, (B, H_Q, D), spec.category, spec.dtype, mode=mode)
            k_np = _make_input_tensor_np(rng, (total_blocks, H_KV, page_size, D), spec.category, spec.dtype, mode=mode)
            v_np = _make_input_tensor_np(rng, (total_blocks, H_KV, page_size, D), spec.category, spec.dtype, mode=mode)
            bt_np = rng.permutation(total_blocks)[: B * pages_per_seq].astype(np.int32).reshape(B, pages_per_seq)
            lens_np = np.full((B,), ctx_len, dtype=np.int32)
            ref = paged_attention_reference_numpy(q_np, k_np, v_np, bt_np, lens_np)
            if use_gpu_triton:
                q_g, k_g, v_g = _to_gpu(q_np, device, spec.dtype), _to_gpu(k_np, device, spec.dtype), _to_gpu(v_np, device, spec.dtype)
                bt_g = torch.from_numpy(bt_np).to(device=device, dtype=torch.int32)
                lens_g = torch.from_numpy(lens_np).to(device=device, dtype=torch.int32)
                if splits > 1:
                    out_g = paged_flash_decode_triton(q_g, k_g, v_g, bt_g, lens_g, num_splits=splits)
                else:
                    out_g = paged_attention_decode_triton(q_g, k_g, v_g, bt_g, lens_g, autotune=False)
                dut = _from_gpu(out_g, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)

        elif op == "int8_paged_flash_decode" and direction == "fwd":
            B, H_Q, H_KV, ctx_len, D = spec.shape
            page_size = int(spec.params.get("page_size", 16))
            splits = int(spec.params.get("num_splits", 8))
            pages_per_seq = (ctx_len + page_size - 1) // page_size
            total_blocks = B * pages_per_seq + 3
            q_np = _make_input_tensor_np(rng, (B, H_Q, D), spec.category, spec.dtype, mode=mode)
            k_f = _make_input_tensor_np(rng, (total_blocks, H_KV, page_size, D), spec.category, spec.dtype, mode=mode)
            v_f = _make_input_tensor_np(rng, (total_blocks, H_KV, page_size, D), spec.category, spec.dtype, mode=mode)
            k_q, k_s = quantize_kv_int8_numpy(k_f)
            v_q, v_s = quantize_kv_int8_numpy(v_f)
            k_s = _cast_cpu_selftest(k_s, spec.dtype)
            v_s = _cast_cpu_selftest(v_s, spec.dtype)
            bt_np = rng.permutation(total_blocks)[: B * pages_per_seq].astype(np.int32).reshape(B, pages_per_seq)
            lens_np = np.full((B,), ctx_len, dtype=np.int32)
            ref = int8_paged_attention_reference_numpy(q_np, k_q, v_q, k_s, v_s, bt_np, lens_np)
            if use_gpu_triton:
                out_g = int8_paged_flash_decode_triton(
                    _to_gpu(q_np, device, spec.dtype),
                    torch.from_numpy(k_q).to(device=device),
                    torch.from_numpy(v_q).to(device=device),
                    _to_gpu(k_s, device, spec.dtype),
                    _to_gpu(v_s, device, spec.dtype),
                    torch.from_numpy(bt_np).to(device=device, dtype=torch.int32),
                    torch.from_numpy(lens_np).to(device=device, dtype=torch.int32),
                    num_splits=splits,
                )
                dut = _from_gpu(out_g, spec.dtype)
            else:
                dut = _cast_cpu_selftest(ref, spec.dtype)
        else:
            raise ValueError(f"不支持的差分组合: {op}/{direction}")

        metrics = compute_diff_metrics(ref, dut, metric_dtype)
        verdict = classify_verdict(spec, metrics)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FuzzOutcome(
            schema_version="antimatter.fuzz_edge_case.v2",
            case_id=spec.case_id,
            operator=spec.operator,
            direction=spec.direction,
            category=spec.category,
            seed=spec.seed,
            dtype=spec.dtype,
            shape=list(spec.shape),
            strides_desc=spec.strides_desc,
            params=spec.params,
            backend=backend,
            verdict=verdict,
            elapsed_ms=round(elapsed_ms, 3),
            metrics=asdict(metrics),
            repro_hint=repro_hint,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FuzzOutcome(
            schema_version="antimatter.fuzz_edge_case.v2",
            case_id=spec.case_id,
            operator=spec.operator,
            direction=spec.direction,
            category=spec.category,
            seed=spec.seed,
            dtype=spec.dtype,
            shape=list(spec.shape),
            strides_desc=spec.strides_desc,
            params=spec.params,
            backend=backend,
            verdict="RUNTIME_ERROR",
            elapsed_ms=round(elapsed_ms, 3),
            metrics=None,
            repro_hint=repro_hint,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
        )


def run_differential_fuzz_campaign(
    out_dir: Path,
    cases_per_operator: int = 180,
    base_seed: int = 20261202,
    use_gpu_triton: bool = True,
    device_id: int = 0,
    tag: str = "v020",
) -> Dict[str, Any]:
    """执行完整 v0.2.0 Wave32 2,000+ 组前向+反向差分模糊测试战役。"""
    plan = generate_fuzz_corpus_plan(
        cases_per_operator=cases_per_operator,
        base_seed=base_seed,
        include_v020=True,
    )
    outcomes: List[FuzzOutcome] = []
    for spec in plan:
        outcomes.append(
            run_single_fuzz_case(
                spec,
                use_gpu_triton=use_gpu_triton,
                device_id=device_id,
            )
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    all_jsonl = out_dir / f"fuzz_all_cases{suffix}_gfx1100.jsonl"
    edge_jsonl = out_dir / f"edge_cases{suffix}_gfx1100.jsonl"
    summary_json = out_dir / f"fuzz_summary{suffix}_gfx1100.json"

    edge_cases: List[FuzzOutcome] = []
    with all_jsonl.open("w", encoding="utf-8") as f_all, edge_jsonl.open("w", encoding="utf-8") as f_edge:
        for oc in outcomes:
            line = json.dumps(asdict(oc), ensure_ascii=False)
            f_all.write(line + "\n")
            is_edge = oc.verdict != "PASS" or (
                oc.metrics is not None and oc.metrics["max_ulp_diff"] >= 4
            )
            if is_edge:
                edge_cases.append(oc)
                f_edge.write(line + "\n")

    verdict_counts: Dict[str, int] = {}
    by_target: Dict[str, Dict[str, int]] = {}
    by_dtype: Dict[str, Dict[str, int]] = {}
    by_category: Dict[str, Dict[str, int]] = {}
    ulp_matrix: Dict[str, Dict[str, int]] = {}
    abs_matrix: Dict[str, Dict[str, float]] = {}

    for oc in outcomes:
        tkey = f"{oc.operator}:{oc.direction}"
        verdict_counts[oc.verdict] = verdict_counts.get(oc.verdict, 0) + 1
        by_target.setdefault(tkey, {})
        by_target[tkey][oc.verdict] = by_target[tkey].get(oc.verdict, 0) + 1
        by_dtype.setdefault(oc.dtype, {})
        by_dtype[oc.dtype][oc.verdict] = by_dtype[oc.dtype].get(oc.verdict, 0) + 1
        by_category.setdefault(oc.category, {})
        by_category[oc.category][oc.verdict] = by_category[oc.category].get(oc.verdict, 0) + 1
        if oc.metrics is not None:
            ulp_matrix.setdefault(tkey, {})
            abs_matrix.setdefault(tkey, {})
            ulp_matrix[tkey][oc.dtype] = max(ulp_matrix[tkey].get(oc.dtype, 0), int(oc.metrics["max_ulp_diff"]))
            abs_matrix[tkey][oc.dtype] = max(abs_matrix[tkey].get(oc.dtype, 0.0), float(oc.metrics["max_abs_err"]))

    summary: Dict[str, Any] = {
        "schema_version": "antimatter.fuzz_summary.v2",
        "generated_at_unix": time.time(),
        "base_seed": base_seed,
        "backend": outcomes[0].backend if outcomes else "none",
        "total_cases": len(outcomes),
        "edge_cases_captured": len(edge_cases),
        "verdict_counts": verdict_counts,
        "by_target": by_target,
        "by_dtype": by_dtype,
        "by_category": by_category,
        "worst_ulp_matrix": ulp_matrix,
        "worst_abs_err_matrix": abs_matrix,
        "artifacts": {
            "all_cases_jsonl": all_jsonl.name,
            "edge_cases_jsonl": edge_jsonl.name,
        },
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
