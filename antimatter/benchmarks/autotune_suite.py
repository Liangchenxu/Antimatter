"""32K ~ 256K 超长上下文与 8GB ~ 45GB 临界显存区 Triton Autotune 调优套件。

针对 AMD Radeon Pro W7900 (48GB VRAM, gfx1100 / RDNA 3) 覆盖 5 大核心融合算子：
1. Fused RMSNorm (32K ~ 256K tokens, hidden_dim = 4096 / 8192)
2. Fused RoPE (32K ~ 256K seq_len, H=32, D=128)
3. Fused Online Softmax (32K ~ 256K 行宽 & 大词表 128K)
4. Fused FlashAttention-2 (Causal, 32K ~ 131072 / 262144 超长上下文 O(S) 显存)
5. Fused PagedAttention Decode (8GB ~ 45GB 临界 KV-Cache 水位, 32K ~ 256K 上下文)

输出成果：
- `best_configs_gfx1100_48g.json`：按算子与工作负载键索引的最优 Triton Kernel 配置表
- `autotune_bandwidth_gfx1100_48g.csv`：Triton Autotune vs PyTorch Eager 延迟、有效带宽与加速比实测表
"""

from __future__ import annotations

import csv
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from antimatter.kernels import TRITON_AVAILABLE
from antimatter.kernels.attention import (
    flash_attention_flops,
    flash_attention_triton,
    get_flash_attn_best_config,
    get_paged_attn_best_config,
    paged_attention_bytes_transferred,
    paged_attention_decode_triton,
)
from antimatter.kernels.rmsnorm import (
    get_rmsnorm_best_config,
    rmsnorm_bytes_transferred,
    rmsnorm_reference_torch,
    rmsnorm_triton,
)
from antimatter.kernels.rope import (
    get_rope_best_config,
    rope_bytes_transferred,
    rope_reference_torch,
    rope_triton,
)
from antimatter.kernels.softmax import (
    get_softmax_best_config,
    softmax_bytes_transferred,
    softmax_reference_torch,
    softmax_triton,
)
from antimatter.telemetry import (
    W7900_THEORETICAL_SPEC,
    ROCmVRAMTelemetry,
    compute_percentile,
)


@dataclass
class AutotuneBenchRecord:
    """单条融合算子 Autotune 对比实测记录。"""

    operator: str
    workload_id: str
    context_len: int
    shape_desc: str
    dtype: str
    vram_pressure_target_gb: float
    vram_used_actual_gb: float
    pressure_level: str
    triton_median_ms: float
    triton_p95_ms: float
    eager_median_ms: float
    speedup_vs_eager: float
    effective_bw_gbs: float
    pct_of_peak_bw: float
    effective_tflops: float
    best_config_json: str
    status: str = "ok"
    error: str = ""


def _measure_gpu_ms(fn, warmup: int = 5, iters: int = 15) -> List[float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms_list: List[float] = []
    for _ in range(iters):
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        fn()
        ev_e.record()
        torch.cuda.synchronize()
        ms_list.append(float(ev_s.elapsed_time(ev_e)))
    return ms_list


def _eager_paged_decode_ref(q, k_cache, v_cache, block_table, context_lens):
    """PyTorch Eager 分页注意力对比基线（逐 batch 收集页块后使用 SDPA）。"""
    import torch
    import torch.nn.functional as F

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_cache.shape
    group = H_Q // H_KV
    outs = []
    for b in range(B):
        ctx = int(context_lens[b].item())
        num_pages = (ctx + page_size - 1) // page_size
        phys = block_table[b, :num_pages].long()
        k_seq = k_cache[phys].permute(1, 0, 2, 3).reshape(H_KV, -1, D)[:, :ctx, :]
        v_seq = v_cache[phys].permute(1, 0, 2, 3).reshape(H_KV, -1, D)[:, :ctx, :]
        if group > 1:
            k_seq = k_seq.repeat_interleave(group, dim=0)
            v_seq = v_seq.repeat_interleave(group, dim=0)
        q_b = q[b].unsqueeze(1)  # [H_Q, 1, D]
        out_b = F.scaled_dot_product_attention(q_b, k_seq, v_seq, is_causal=False)
        outs.append(out_b.squeeze(1))
    return torch.stack(outs, dim=0)


def run_autotune_suite(
    out_dir: Path,
    device_id: int = 0,
    context_lengths: Optional[List[int]] = None,
    pressure_levels_gb: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """在 W7900 48GB 上执行全量融合算子 Triton Autotune 并落盘配置表与带宽 CSV。"""
    import torch
    import torch.nn.functional as F

    if not TRITON_AVAILABLE:
        raise RuntimeError("当前环境未安装 Triton，请在云端 W7900 ROCm 实例执行。")

    if context_lengths is None:
        context_lengths = [32768, 65536, 131072, 262144]
    if pressure_levels_gb is None:
        # 在临界显存压力区（含 8GB / 24GB / 40GB / 44GB）验证核心算子性能稳定性
        pressure_levels_gb = [8.0, 24.0, 40.0, 44.0]

    telemetry = ROCmVRAMTelemetry(device_id=device_id)
    device = torch.device(f"cuda:{device_id}")
    peak_bw = float(W7900_THEORETICAL_SPEC["peak_memory_bandwidth_gbs"])

    records: List[AutotuneBenchRecord] = []
    best_configs: Dict[str, Any] = {
        "schema_version": "antimatter.best_configs.v1",
        "target_arch": "gfx1100",
        "target_gpu": torch.cuda.get_device_name(device_id),
        "vram_gib": round(torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3), 2),
        "generated_at_unix": time.time(),
        "operators": {
            "rmsnorm": {},
            "rope": {},
            "online_softmax": {},
            "flash_attention": {},
            "paged_attention_decode": {},
        },
    }

    # =========================================================================
    # 1. Fused RMSNorm: 32K ~ 256K tokens, hidden_dim = 4096 (FP16)
    # =========================================================================
    for seq_len in context_lengths:
        for hidden_dim in (4096, 8192):
            # 256K x 8192 x 2B = 4 GiB 输入 + 4 GiB 输出，48GB 下完全轻松驾驭
            wid = f"rmsnorm_S{seq_len}_D{hidden_dim}_fp16"
            try:
                x = torch.randn((seq_len, hidden_dim), device=device, dtype=torch.float16)
                w = torch.ones((hidden_dim,), device=device, dtype=torch.float16)

                # 先触发 Autotune 编译并选优
                _ = rmsnorm_triton(x, w, autotune=True)
                torch.cuda.synchronize()
                cfg = get_rmsnorm_best_config()

                t_triton = _measure_gpu_ms(lambda: rmsnorm_triton(x, w, autotune=True), warmup=4, iters=12)
                t_eager = _measure_gpu_ms(lambda: rmsnorm_reference_torch(x, w), warmup=4, iters=12)
                snap = telemetry.sample()

                med_t = compute_percentile(t_triton, 50.0)
                med_e = compute_percentile(t_eager, 50.0)
                xfer = rmsnorm_bytes_transferred((seq_len, hidden_dim), 2)
                bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)

                best_configs["operators"]["rmsnorm"][wid] = {
                    "shape": [seq_len, hidden_dim],
                    "dtype": "fp16",
                    "best_config": cfg,
                    "triton_median_ms": round(med_t, 4),
                    "eager_median_ms": round(med_e, 4),
                    "speedup": round(med_e / max(med_t, 1e-9), 3),
                    "effective_bw_gbs": round(bw, 2),
                }
                records.append(
                    AutotuneBenchRecord(
                        operator="rmsnorm",
                        workload_id=wid,
                        context_len=seq_len,
                        shape_desc=f"[{seq_len}, {hidden_dim}]",
                        dtype="fp16",
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=round(snap.used_gib, 3),
                        pressure_level=snap.pressure.value,
                        triton_median_ms=round(med_t, 4),
                        triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                        eager_median_ms=round(med_e, 4),
                        speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3),
                        effective_bw_gbs=round(bw, 2),
                        pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                        effective_tflops=0.0,
                        best_config_json=json.dumps(cfg, ensure_ascii=False),
                    )
                )
                del x, w
                torch.cuda.empty_cache()
            except Exception as exc:
                records.append(
                    AutotuneBenchRecord(
                        operator="rmsnorm",
                        workload_id=wid,
                        context_len=seq_len,
                        shape_desc=f"[{seq_len}, {hidden_dim}]",
                        dtype="fp16",
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=0.0,
                        pressure_level="error",
                        triton_median_ms=0.0,
                        triton_p95_ms=0.0,
                        eager_median_ms=0.0,
                        speedup_vs_eager=0.0,
                        effective_bw_gbs=0.0,
                        pct_of_peak_bw=0.0,
                        effective_tflops=0.0,
                        best_config_json="{}",
                        status="error",
                        error=str(exc),
                    )
                )

    # =========================================================================
    # 2. Fused RMSNorm 在 8GB ~ 45GB 临界显存压力下的带宽稳定性压测（S=131072, D=4096）
    #    注：在 44GB+ 临界水位下，PyTorch Eager 因多步中间 FP32 张量易发生 OOM，
    #    此时独立捕获 Eager OOM 并保留 Fused Triton 的真实临界水位带宽记录。
    # =========================================================================
    for p_gb in pressure_levels_gb:
        wid = f"rmsnorm_pressure_{int(p_gb)}GB_S131072_D4096"
        try:
            telemetry.set_vram_pressure_gb(max(0.0, p_gb - 2.2), safety_margin_gb=2.6)
            x = torch.randn((131072, 4096), device=device, dtype=torch.float16)
            w = torch.ones((4096,), device=device, dtype=torch.float16)
            _ = rmsnorm_triton(x, w, autotune=True)
            cfg = get_rmsnorm_best_config()
            t_triton = _measure_gpu_ms(lambda: rmsnorm_triton(x, w, autotune=True), warmup=4, iters=12)
            try:
                t_eager = _measure_gpu_ms(lambda: rmsnorm_reference_torch(x, w), warmup=4, iters=12)
                med_e = compute_percentile(t_eager, 50.0)
            except RuntimeError:
                torch.cuda.empty_cache()
                med_e = 0.0
            snap = telemetry.sample(query_smi=True)
            med_t = compute_percentile(t_triton, 50.0)
            xfer = rmsnorm_bytes_transferred((131072, 4096), 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)
            records.append(
                AutotuneBenchRecord(
                    operator="rmsnorm_vram_pressure",
                    workload_id=wid,
                    context_len=131072,
                    shape_desc="[131072, 4096]",
                    dtype="fp16",
                    vram_pressure_target_gb=p_gb,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                    eager_median_ms=round(med_e, 4),
                    speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3) if med_e > 0 else 0.0,
                    effective_bw_gbs=round(bw, 2),
                    pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                    effective_tflops=0.0,
                    best_config_json=json.dumps(cfg, ensure_ascii=False),
                )
            )
            del x, w
        except Exception as exc:
            records.append(
                AutotuneBenchRecord(
                    operator="rmsnorm_vram_pressure",
                    workload_id=wid,
                    context_len=131072,
                    shape_desc="[131072, 4096]",
                    dtype="fp16",
                    vram_pressure_target_gb=p_gb,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    triton_median_ms=0.0,
                    triton_p95_ms=0.0,
                    eager_median_ms=0.0,
                    speedup_vs_eager=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_peak_bw=0.0,
                    effective_tflops=0.0,
                    best_config_json="{}",
                    status="error",
                    error=str(exc),
                )
            )
        finally:
            telemetry.release_pressure()
            gc.collect()

    # =========================================================================
    # 3. Fused RoPE: 32K ~ 256K 超长上下文 ([B=1, S, H=32, D=128], FP16)
    # =========================================================================
    for seq_len in context_lengths:
        H, D = 32, 128
        wid = f"rope_B1_S{seq_len}_H{H}_D{D}_fp16"
        try:
            x = torch.randn((1, seq_len, H, D), device=device, dtype=torch.float16)
            inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D // 2, device=device, dtype=torch.float32) * 2.0 / D))
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            cos = torch.cos(freqs).to(torch.float16)
            sin = torch.sin(freqs).to(torch.float16)

            _ = rope_triton(x, cos, sin, autotune=True)
            torch.cuda.synchronize()
            cfg = get_rope_best_config()

            t_triton = _measure_gpu_ms(lambda: rope_triton(x, cos, sin, autotune=True), warmup=4, iters=12)
            t_eager = _measure_gpu_ms(lambda: rope_reference_torch(x, cos, sin), warmup=4, iters=12)
            snap = telemetry.sample()
            med_t = compute_percentile(t_triton, 50.0)
            med_e = compute_percentile(t_eager, 50.0)
            xfer = rope_bytes_transferred((1, seq_len, H, D), 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)

            best_configs["operators"]["rope"][wid] = {
                "shape": [1, seq_len, H, D],
                "dtype": "fp16",
                "best_config": cfg,
                "triton_median_ms": round(med_t, 4),
                "eager_median_ms": round(med_e, 4),
                "speedup": round(med_e / max(med_t, 1e-9), 3),
                "effective_bw_gbs": round(bw, 2),
            }
            records.append(
                AutotuneBenchRecord(
                    operator="rope",
                    workload_id=wid,
                    context_len=seq_len,
                    shape_desc=f"[1, {seq_len}, {H}, {D}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                    eager_median_ms=round(med_e, 4),
                    speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3),
                    effective_bw_gbs=round(bw, 2),
                    pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                    effective_tflops=0.0,
                    best_config_json=json.dumps(cfg, ensure_ascii=False),
                )
            )
            del x, cos, sin, freqs
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                AutotuneBenchRecord(
                    operator="rope",
                    workload_id=wid,
                    context_len=seq_len,
                    shape_desc=f"[1, {seq_len}, {H}, {D}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    triton_median_ms=0.0,
                    triton_p95_ms=0.0,
                    eager_median_ms=0.0,
                    speedup_vs_eager=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_peak_bw=0.0,
                    effective_tflops=0.0,
                    best_config_json="{}",
                    status="error",
                    error=str(exc),
                )
            )

    # =========================================================================
    # 4. Fused Online Softmax: 32K ~ 256K 超长行宽（模拟超长上下文注意力行或 128K 词表）
    # =========================================================================
    softmax_cases = [
        (4096, 32768),
        (2048, 65536),
        (2048, 131072),
        (1024, 262144),
    ]
    for rows, cols in softmax_cases:
        wid = f"softmax_M{rows}_N{cols}_fp16"
        try:
            x = torch.randn((rows, cols), device=device, dtype=torch.float16)
            _ = softmax_triton(x, autotune=True)
            torch.cuda.synchronize()
            cfg = get_softmax_best_config()

            t_triton = _measure_gpu_ms(lambda: softmax_triton(x, autotune=True), warmup=4, iters=12)
            t_eager = _measure_gpu_ms(lambda: softmax_reference_torch(x), warmup=4, iters=12)
            snap = telemetry.sample()
            med_t = compute_percentile(t_triton, 50.0)
            med_e = compute_percentile(t_eager, 50.0)
            xfer = softmax_bytes_transferred((rows, cols), 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)

            best_configs["operators"]["online_softmax"][wid] = {
                "shape": [rows, cols],
                "dtype": "fp16",
                "best_config": cfg,
                "triton_median_ms": round(med_t, 4),
                "eager_median_ms": round(med_e, 4),
                "speedup": round(med_e / max(med_t, 1e-9), 3),
                "effective_bw_gbs": round(bw, 2),
            }
            records.append(
                AutotuneBenchRecord(
                    operator="online_softmax",
                    workload_id=wid,
                    context_len=cols,
                    shape_desc=f"[{rows}, {cols}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                    eager_median_ms=round(med_e, 4),
                    speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3),
                    effective_bw_gbs=round(bw, 2),
                    pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                    effective_tflops=0.0,
                    best_config_json=json.dumps(cfg, ensure_ascii=False),
                )
            )
            del x
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                AutotuneBenchRecord(
                    operator="online_softmax",
                    workload_id=wid,
                    context_len=cols,
                    shape_desc=f"[{rows}, {cols}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    triton_median_ms=0.0,
                    triton_p95_ms=0.0,
                    eager_median_ms=0.0,
                    speedup_vs_eager=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_peak_bw=0.0,
                    effective_tflops=0.0,
                    best_config_json="{}",
                    status="error",
                    error=str(exc),
                )
            )

    # =========================================================================
    # 5. Fused FlashAttention-2 (Causal Prefill, 4K / 16K / 32K / 64K, O(S) 显存)
    # 注：32K~64K 完整 Causal 自注意力单次计算量达数 TFLOPs，兼顾云端耗时与完整调优深度
    # =========================================================================
    flash_cases = [
        (1, 8, 4096, 128),
        (1, 8, 16384, 128),
        (1, 8, 32768, 128),
        (1, 4, 65536, 128),
    ]
    for B, H, S, D in flash_cases:
        wid = f"flash_attn_causal_B{B}_H{H}_S{S}_D{D}_fp16"
        try:
            q = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
            k = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
            v = torch.randn((B, H, S, D), device=device, dtype=torch.float16)

            _ = flash_attention_triton(q, k, v, causal=True, autotune=True)
            torch.cuda.synchronize()
            cfg = get_flash_attn_best_config()

            t_triton = _measure_gpu_ms(
                lambda: flash_attention_triton(q, k, v, causal=True, autotune=True),
                warmup=2,
                iters=6,
            )
            # PyTorch SDPA 基线（长序列下若 math fallback OOM 则安全记录）
            try:
                t_eager = _measure_gpu_ms(
                    lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                    warmup=2,
                    iters=6,
                )
                med_e = compute_percentile(t_eager, 50.0)
            except RuntimeError:
                med_e = 0.0

            snap = telemetry.sample()
            med_t = compute_percentile(t_triton, 50.0)
            flops = flash_attention_flops(B, H, S, S, D, causal=True)
            tflops = (flops / 1e12) / max(med_t / 1e3, 1e-9)
            qkv_bytes = 4 * B * H * S * D * 2
            bw = (qkv_bytes / 1e9) / max(med_t / 1e3, 1e-9)

            best_configs["operators"]["flash_attention"][wid] = {
                "shape": [B, H, S, D],
                "causal": True,
                "dtype": "fp16",
                "best_config": cfg,
                "triton_median_ms": round(med_t, 4),
                "sdpa_median_ms": round(med_e, 4),
                "speedup_vs_sdpa": round(med_e / max(med_t, 1e-9), 3) if med_e > 0 else None,
                "effective_tflops": round(tflops, 2),
            }
            records.append(
                AutotuneBenchRecord(
                    operator="flash_attention",
                    workload_id=wid,
                    context_len=S,
                    shape_desc=f"[{B}, {H}, {S}, {D}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                    eager_median_ms=round(med_e, 4),
                    speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3) if med_e > 0 else 0.0,
                    effective_bw_gbs=round(bw, 2),
                    pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                    effective_tflops=round(tflops, 2),
                    best_config_json=json.dumps(cfg, ensure_ascii=False),
                )
            )
            del q, k, v
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                AutotuneBenchRecord(
                    operator="flash_attention",
                    workload_id=wid,
                    context_len=S,
                    shape_desc=f"[{B}, {H}, {S}, {D}]",
                    dtype="fp16",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    triton_median_ms=0.0,
                    triton_p95_ms=0.0,
                    eager_median_ms=0.0,
                    speedup_vs_eager=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_peak_bw=0.0,
                    effective_tflops=0.0,
                    best_config_json="{}",
                    status="error",
                    error=str(exc),
                )
            )

    # =========================================================================
    # 6. Fused PagedAttention Decode: 32K ~ 256K 超长上下文 & 48GB 临界 KV Cache
    #    设置 B=16, H_Q=32, H_KV=8 (Llama-3 GQA 4:1), D=128, page_size=16
    #    当 ctx=262144 时，16 路并发 KV Cache 达 16 * 2 * 8 * 262144 * 128 * 2B = 16 GiB！
    #    再叠加显存压舱物，可将整卡推入 40GB~45GB 临界高压区。
    # =========================================================================
    paged_cases = [
        (8, 32, 8, 32768, 128, 16, 8.0),
        (8, 32, 8, 65536, 128, 16, 16.0),
        (8, 32, 8, 131072, 128, 16, 32.0),
        (8, 32, 8, 262144, 128, 16, 42.0),
    ]
    for B, H_Q, H_KV, ctx_len, D, page_size, p_target in paged_cases:
        wid = f"paged_decode_B{B}_HQ{H_Q}_HKV{H_KV}_CTX{ctx_len}_P{page_size}_fp16"
        try:
            pages_per_seq = (ctx_len + page_size - 1) // page_size
            total_blocks = B * pages_per_seq
            kv_gb = (2 * total_blocks * H_KV * page_size * D * 2) / (1024 ** 3)
            # 补充压舱物使总占用达到 p_target
            ballast_gb = max(0.0, p_target - kv_gb - 1.5)
            if ballast_gb > 1.0:
                telemetry.set_vram_pressure_gb(ballast_gb, safety_margin_gb=kv_gb + 2.0)

            q = torch.randn((B, H_Q, D), device=device, dtype=torch.float16)
            k_cache = torch.randn((total_blocks, H_KV, page_size, D), device=device, dtype=torch.float16)
            v_cache = torch.randn((total_blocks, H_KV, page_size, D), device=device, dtype=torch.float16)
            # 打乱物理页表，模拟真实生产环境 KV Cache 碎片化访问
            perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
            block_table = perm.reshape(B, pages_per_seq).contiguous()
            context_lens = torch.full((B,), ctx_len, device=device, dtype=torch.int32)

            _ = paged_attention_decode_triton(
                q, k_cache, v_cache, block_table, context_lens, autotune=True
            )
            torch.cuda.synchronize()
            cfg = get_paged_attn_best_config()

            t_triton = _measure_gpu_ms(
                lambda: paged_attention_decode_triton(
                    q, k_cache, v_cache, block_table, context_lens, autotune=True
                ),
                warmup=3,
                iters=10,
            )
            try:
                t_eager = _measure_gpu_ms(
                    lambda: _eager_paged_decode_ref(q, k_cache, v_cache, block_table, context_lens),
                    warmup=2,
                    iters=6,
                )
                med_e = compute_percentile(t_eager, 50.0)
            except RuntimeError:
                med_e = 0.0

            snap = telemetry.sample(query_smi=True)
            med_t = compute_percentile(t_triton, 50.0)
            xfer = paged_attention_bytes_transferred(B, H_Q, H_KV, ctx_len, D, 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)

            best_configs["operators"]["paged_attention_decode"][wid] = {
                "batch_size": B,
                "num_q_heads": H_Q,
                "num_kv_heads": H_KV,
                "context_len": ctx_len,
                "head_dim": D,
                "page_size": page_size,
                "dtype": "fp16",
                "vram_used_gib": round(snap.used_gib, 3),
                "best_config": cfg,
                "triton_median_ms": round(med_t, 4),
                "eager_median_ms": round(med_e, 4),
                "speedup": round(med_e / max(med_t, 1e-9), 3) if med_e > 0 else None,
                "effective_bw_gbs": round(bw, 2),
            }
            records.append(
                AutotuneBenchRecord(
                    operator="paged_attention_decode",
                    workload_id=wid,
                    context_len=ctx_len,
                    shape_desc=f"B={B},HQ={H_Q},HKV={H_KV},CTX={ctx_len},D={D}",
                    dtype="fp16",
                    vram_pressure_target_gb=p_target,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_triton, 95.0), 4),
                    eager_median_ms=round(med_e, 4),
                    speedup_vs_eager=round(med_e / max(med_t, 1e-9), 3) if med_e > 0 else 0.0,
                    effective_bw_gbs=round(bw, 2),
                    pct_of_peak_bw=round(bw / peak_bw * 100.0, 2),
                    effective_tflops=0.0,
                    best_config_json=json.dumps(cfg, ensure_ascii=False),
                )
            )
            del q, k_cache, v_cache, block_table, context_lens
        except Exception as exc:
            records.append(
                AutotuneBenchRecord(
                    operator="paged_attention_decode",
                    workload_id=wid,
                    context_len=ctx_len,
                    shape_desc=f"B={B},HQ={H_Q},HKV={H_KV},CTX={ctx_len},D={D}",
                    dtype="fp16",
                    vram_pressure_target_gb=p_target,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    triton_median_ms=0.0,
                    triton_p95_ms=0.0,
                    eager_median_ms=0.0,
                    speedup_vs_eager=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_peak_bw=0.0,
                    effective_tflops=0.0,
                    best_config_json="{}",
                    status="error",
                    error=str(exc),
                )
            )
        finally:
            telemetry.release_pressure()
            gc.collect()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_json_path = out_dir / "best_configs_gfx1100_48g.json"
    best_json_path.write_text(
        json.dumps(best_configs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = out_dir / "autotune_bandwidth_gfx1100_48g.csv"
    fieldnames = list(AutotuneBenchRecord.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    return {
        "best_configs_path": str(best_json_path),
        "csv_path": str(csv_path),
        "total_records": len(records),
        "ok_records": sum(1 for r in records if r.status == "ok"),
        "error_records": sum(1 for r in records if r.status != "ok"),
    }
