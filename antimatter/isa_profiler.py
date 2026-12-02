"""底层 AMDGPU (gfx1100 / RDNA 3) ISA 汇编剖析器。

直接捕获 Triton 3.8.0 编译产物中的 `.amdgcn` AMDGPU ISA 源码与 HSA 元数据，解析每个
候选超参配置（`BLOCK_M/N`, `num_warps`, `num_stages`, `waves_per_eu`, `matrix_instr_nonkdim`）
对应的真实底层硬件特征：
- VGPR 数量 (`n_regs` / `.amdhsa_next_free_vgpr`) 与 SGPR 数量 (`.amdhsa_next_free_sgpr`)
- 寄存器溢出 (Register Spilling)：`scratch_load_*` / `scratch_store_*` 指令数与私有栈字节数
- RDNA 3 WMMA 矩阵核心指令密度：`v_wmma_*` 指令数与总指令占比 (%)
- LDS 共享内存占用 (`.amdhsa_group_segment_fixed_size` / `shared` bytes) 与 `ds_read/ds_write` 计数
- RDNA 3 Wave32 理论 Occupancy（基于 1536 VGPR/SIMD、64KB LDS/CU、16 Wave32/SIMD 硬件上限）

输出「超参配置 ↔ 底层 ISA 特征 ↔ 实测带宽/TFLOP/s」对照语料（`corpus/isa_profile_gfx1100.jsonl`），
用底层汇编铁证解释为何特定分块与 `waves_per_eu` 在 AMD W7900D (gfx1100) 上胜出或退化。
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from antimatter.kernels import TRITON_AVAILABLE
from antimatter.telemetry import compute_percentile


@dataclass
class AMDGCNISAFeatures:
    """从 `.amdgcn` 汇编文本解析出的底层 RDNA 3 (`gfx1100`) 指令与寄存器特征。"""

    vgpr_count: int
    sgpr_count: int
    lds_bytes: int
    scratch_bytes: int
    n_spills_meta: int
    spill_load_insns: int
    spill_store_insns: int
    total_spill_insns: int
    wmma_insns: int
    ds_lds_insns: int
    global_mem_insns: int
    waitcnt_insns: int
    total_insns: int
    wmma_ratio_pct: float
    wavefront_size: int
    theoretical_waves_per_simd: int
    occupancy_pct: float
    occupancy_limiter: str


@dataclass
class ISAProfileRecord:
    """单条「超参配置 ↔ AMDGPU ISA 特征 ↔ 实测性能」XERJ 语料记录。"""

    schema_version: str
    operator: str
    workload_id: str
    config_id: str
    config: Dict[str, Any]
    isa: Optional[Dict[str, Any]]
    median_ms: float
    p95_ms: float
    effective_tflops: float
    effective_bw_gbs: float
    status: str = "ok"
    error: str = ""


_RE_INT_DIRECTIVE = {
    "vgpr": re.compile(r"\.amdhsa_next_free_vgpr\s+(\d+)"),
    "sgpr": re.compile(r"\.amdhsa_next_free_sgpr\s+(\d+)"),
    "lds": re.compile(r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
    "scratch": re.compile(r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
    "wave32": re.compile(r"\.amdhsa_wavefront_size32\s+(\d+)"),
}


def parse_amdgcn_isa(
    amdgcn_text: str,
    n_regs_meta: Optional[int] = None,
    n_spills_meta: Optional[int] = None,
    shared_meta: Optional[int] = None,
    num_warps: int = 4,
) -> AMDGCNISAFeatures:
    """精确解析 AMDGCN (gfx1100) 汇编文本并推算 RDNA 3 Wave32 理论驻留率。"""
    vgpr = 0
    sgpr = 0
    lds = 0
    scratch = 0
    wave32_flag = 1

    m = _RE_INT_DIRECTIVE["vgpr"].search(amdgcn_text)
    if m:
        vgpr = int(m.group(1))
    if n_regs_meta is not None and n_regs_meta > 0:
        vgpr = max(vgpr, int(n_regs_meta))

    m = _RE_INT_DIRECTIVE["sgpr"].search(amdgcn_text)
    if m:
        sgpr = int(m.group(1))

    m = _RE_INT_DIRECTIVE["lds"].search(amdgcn_text)
    if m:
        lds = int(m.group(1))
    if shared_meta is not None and shared_meta > 0:
        lds = max(lds, int(shared_meta))

    m = _RE_INT_DIRECTIVE["scratch"].search(amdgcn_text)
    if m:
        scratch = int(m.group(1))

    m = _RE_INT_DIRECTIVE["wave32"].search(amdgcn_text)
    if m:
        wave32_flag = int(m.group(1))
    wavefront_size = 32 if wave32_flag == 1 else 64

    spill_loads = 0
    spill_stores = 0
    wmma_insns = 0
    ds_insns = 0
    global_insns = 0
    waitcnt_insns = 0
    total_insns = 0

    in_text_body = False
    for raw_line in amdgcn_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";") or line.startswith("//"):
            continue
        if line.startswith(".text"):
            in_text_body = True
            continue
        if line.startswith(".rodata") or line.startswith(".amdhsa_kernel") or line.startswith(".amdgpu_metadata"):
            in_text_body = False
            continue
        if not in_text_body:
            continue
        if line.startswith(".") or line.endswith(":"):
            continue

        # 提取助记符
        mnemonic = line.split()[0].lower()
        total_insns += 1
        if mnemonic.startswith("scratch_load"):
            spill_loads += 1
        elif mnemonic.startswith("scratch_store"):
            spill_stores += 1
        elif mnemonic.startswith("v_wmma_"):
            wmma_insns += 1
        elif mnemonic.startswith("ds_"):
            ds_insns += 1
        elif mnemonic.startswith(("global_load", "global_store", "buffer_load", "buffer_store", "flat_load", "flat_store")):
            global_insns += 1
        elif mnemonic.startswith("s_waitcnt"):
            waitcnt_insns += 1

    # RDNA 3 (gfx1100) 理论 Occupancy 估算：
    # 每个 SIMD32 有 1536 个 VGPR（按 24 VGPR 粒度分配），最多 16 个 Wave32；
    # 每个 CU 有 2 个 SIMD32 与 64KB LDS（单 Workgroup 最多 1024 线程）。
    max_waves_hw = 16
    if vgpr > 0:
        vgpr_gran = ((vgpr + 23) // 24) * 24
        waves_by_vgpr = min(max_waves_hw, 1536 // max(24, vgpr_gran))
    else:
        waves_by_vgpr = max_waves_hw

    if lds > 0:
        # 每 CU 64KB LDS，分摊到 2 个 SIMD32 上
        wgs_per_cu_by_lds = max(1, 65536 // lds)
        waves_by_lds = min(max_waves_hw, max(1, (wgs_per_cu_by_lds * num_warps) // 2))
    else:
        waves_by_lds = max_waves_hw

    if waves_by_vgpr <= waves_by_lds and waves_by_vgpr < max_waves_hw:
        limiter = "vgpr"
        eff_waves = waves_by_vgpr
    elif waves_by_lds < waves_by_vgpr:
        limiter = "lds"
        eff_waves = waves_by_lds
    else:
        limiter = "max_waves"
        eff_waves = max_waves_hw

    wmma_ratio = (wmma_insns / total_insns * 100.0) if total_insns > 0 else 0.0
    occ_pct = (eff_waves / max_waves_hw) * 100.0

    return AMDGCNISAFeatures(
        vgpr_count=vgpr,
        sgpr_count=sgpr,
        lds_bytes=lds,
        scratch_bytes=scratch,
        n_spills_meta=int(n_spills_meta or 0),
        spill_load_insns=spill_loads,
        spill_store_insns=spill_stores,
        total_spill_insns=spill_loads + spill_stores,
        wmma_insns=wmma_insns,
        ds_lds_insns=ds_insns,
        global_mem_insns=global_insns,
        waitcnt_insns=waitcnt_insns,
        total_insns=total_insns,
        wmma_ratio_pct=round(wmma_ratio, 3),
        wavefront_size=wavefront_size,
        theoretical_waves_per_simd=eff_waves,
        occupancy_pct=round(occ_pct, 2),
        occupancy_limiter=limiter,
    )


def _time_gpu_callable(fn, warmup: int = 3, iters: int = 8) -> List[float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms_list: List[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ms_list.append(float(s.elapsed_time(e)))
    return ms_list


def run_isa_profile_suite(
    out_corpus_dir: Path,
    out_results_dir: Path,
    device_id: int = 0,
) -> Dict[str, Any]:
    """在 W7900D 上对核心算子的候选超参网格逐一编译、提取 AMDGCN ISA 汇编并实测性能。"""
    import torch
    import triton

    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法运行 AMDGPU ISA 汇编剖析器。")

    from antimatter.kernels.attention import _flash_attn_fwd_impl, flash_attention_flops
    from antimatter.kernels.rmsnorm import _rmsnorm_fwd_kernel_impl, rmsnorm_bytes_transferred
    from antimatter.kernels.swiglu import _swiglu_fwd_impl, swiglu_bytes_transferred

    device = torch.device(f"cuda:{device_id}")
    records: List[ISAProfileRecord] = []

    # -------------------------------------------------------------------------
    # 1. FlashAttention-2 Causal [1, 8, 16384, 128] FP16 —— 剖析 WMMA 密度 vs VGPR Spill
    # -------------------------------------------------------------------------
    B, H, S, D = 1, 8, 16384, 128
    q = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
    k = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
    v = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
    o = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)
    fa_flops = flash_attention_flops(B, H, S, S, D, causal=True)
    fa_bytes = 4 * B * H * S * D * 2

    fa_grid_specs = [
        {"BLOCK_M": 32, "BLOCK_N": 32, "num_warps": 2, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 32, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 3, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 128, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 128, "BLOCK_N": 32, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
        {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
    ]

    for cfg in fa_grid_specs:
        cid = f"BM{cfg['BLOCK_M']}_BN{cfg['BLOCK_N']}_W{cfg['num_warps']}_S{cfg['num_stages']}_WPE{cfg['waves_per_eu']}"
        try:
            grid = (triton.cdiv(S, cfg["BLOCK_M"]), B * H)

            def launch_fa():
                return _flash_attn_fwd_impl[grid](
                    q, k, v, o,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                    H, S, S, D, sm_scale,
                    IS_CAUSAL=True,
                    BLOCK_M=cfg["BLOCK_M"],
                    BLOCK_N=cfg["BLOCK_N"],
                    BLOCK_D=128,
                    num_warps=cfg["num_warps"],
                    num_stages=cfg["num_stages"],
                    waves_per_eu=cfg["waves_per_eu"],
                    matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"],
                )

            handle = launch_fa()
            torch.cuda.synchronize()
            amdgcn = handle.asm.get("amdgcn", "")
            isa = parse_amdgcn_isa(
                amdgcn,
                n_regs_meta=getattr(handle, "n_regs", None),
                n_spills_meta=getattr(handle, "n_spills", None),
                shared_meta=getattr(getattr(handle, "metadata", None), "shared", None),
                num_warps=cfg["num_warps"],
            )
            times = _time_gpu_callable(launch_fa, warmup=2, iters=6)
            med_ms = compute_percentile(times, 50.0)
            tf = (fa_flops / 1e12) / max(med_ms / 1e3, 1e-9)
            bw = (fa_bytes / 1e9) / max(med_ms / 1e3, 1e-9)
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="flash_attention",
                    workload_id=f"flash_causal_B{B}_H{H}_S{S}_D{D}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=asdict(isa),
                    median_ms=round(med_ms, 4),
                    p95_ms=round(compute_percentile(times, 95.0), 4),
                    effective_tflops=round(tf, 2),
                    effective_bw_gbs=round(bw, 2),
                )
            )
        except Exception as exc:
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="flash_attention",
                    workload_id=f"flash_causal_B{B}_H{H}_S{S}_D{D}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=None,
                    median_ms=0.0,
                    p95_ms=0.0,
                    effective_tflops=0.0,
                    effective_bw_gbs=0.0,
                    status="error",
                    error=str(exc),
                )
            )
    del q, k, v, o
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 2. Fused RMSNorm [65536, 8192] FP16 —— 剖析访存受限核的 VGPR / Occupancy vs 带宽
    # -------------------------------------------------------------------------
    M_r, N_r = 65536, 8192
    xr = torch.randn((M_r, N_r), device=device, dtype=torch.float16)
    wr = torch.ones((N_r,), device=device, dtype=torch.float16)
    yr = torch.empty_like(xr)
    rms_bytes = rmsnorm_bytes_transferred((M_r, N_r), 2)

    rms_specs = [
        {"BLOCK_N": 256, "num_warps": 2, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 512, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 1024, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 1024, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 2048, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 4096, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1},
        {"BLOCK_N": 4096, "num_warps": 8, "num_stages": 2, "waves_per_eu": 1},
        {"BLOCK_N": 8192, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1},
    ]
    for cfg in rms_specs:
        cid = f"BN{cfg['BLOCK_N']}_W{cfg['num_warps']}_S{cfg['num_stages']}_WPE{cfg['waves_per_eu']}"
        try:
            def launch_rms():
                return _rmsnorm_fwd_kernel_impl[(M_r,)](
                    xr, wr, yr,
                    xr.stride(0), xr.stride(1), wr.stride(0), yr.stride(0), yr.stride(1),
                    N_r, 1e-6,
                    BLOCK_N=cfg["BLOCK_N"],
                    num_warps=cfg["num_warps"],
                    num_stages=cfg["num_stages"],
                    waves_per_eu=cfg["waves_per_eu"],
                )

            handle = launch_rms()
            torch.cuda.synchronize()
            isa = parse_amdgcn_isa(
                handle.asm.get("amdgcn", ""),
                n_regs_meta=getattr(handle, "n_regs", None),
                n_spills_meta=getattr(handle, "n_spills", None),
                shared_meta=getattr(getattr(handle, "metadata", None), "shared", None),
                num_warps=cfg["num_warps"],
            )
            times = _time_gpu_callable(launch_rms, warmup=3, iters=10)
            med_ms = compute_percentile(times, 50.0)
            bw = (rms_bytes / 1e9) / max(med_ms / 1e3, 1e-9)
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="rmsnorm",
                    workload_id=f"rmsnorm_M{M_r}_N{N_r}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=asdict(isa),
                    median_ms=round(med_ms, 4),
                    p95_ms=round(compute_percentile(times, 95.0), 4),
                    effective_tflops=0.0,
                    effective_bw_gbs=round(bw, 2),
                )
            )
        except Exception as exc:
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="rmsnorm",
                    workload_id=f"rmsnorm_M{M_r}_N{N_r}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=None,
                    median_ms=0.0,
                    p95_ms=0.0,
                    effective_tflops=0.0,
                    effective_bw_gbs=0.0,
                    status="error",
                    error=str(exc),
                )
            )
    del xr, wr, yr
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 3. Fused SwiGLU [32768, 14336] FP16 (Llama-3-8B FFN 维度)
    # -------------------------------------------------------------------------
    M_s, N_s = 32768, 14336
    gs = torch.randn((M_s, N_s), device=device, dtype=torch.float16)
    us = torch.randn((M_s, N_s), device=device, dtype=torch.float16)
    ys = torch.empty_like(gs)
    sw_bytes = swiglu_bytes_transferred((M_s, N_s), 2)

    for cfg in [
        {"BLOCK_N": 256, "num_warps": 2, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 512, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 1024, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 1024, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"BLOCK_N": 2048, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1},
        {"BLOCK_N": 4096, "num_warps": 8, "num_stages": 2, "waves_per_eu": 1},
    ]:
        cid = f"BN{cfg['BLOCK_N']}_W{cfg['num_warps']}_S{cfg['num_stages']}_WPE{cfg['waves_per_eu']}"
        try:
            grid = (M_s, triton.cdiv(N_s, cfg["BLOCK_N"]))

            def launch_sw():
                return _swiglu_fwd_impl[grid](
                    gs, us, ys,
                    gs.stride(0), gs.stride(1),
                    us.stride(0), us.stride(1),
                    ys.stride(0), ys.stride(1),
                    N_s,
                    BLOCK_N=cfg["BLOCK_N"],
                    num_warps=cfg["num_warps"],
                    num_stages=cfg["num_stages"],
                    waves_per_eu=cfg["waves_per_eu"],
                )

            handle = launch_sw()
            torch.cuda.synchronize()
            isa = parse_amdgcn_isa(
                handle.asm.get("amdgcn", ""),
                n_regs_meta=getattr(handle, "n_regs", None),
                n_spills_meta=getattr(handle, "n_spills", None),
                shared_meta=getattr(getattr(handle, "metadata", None), "shared", None),
                num_warps=cfg["num_warps"],
            )
            times = _time_gpu_callable(launch_sw, warmup=3, iters=10)
            med_ms = compute_percentile(times, 50.0)
            bw = (sw_bytes / 1e9) / max(med_ms / 1e3, 1e-9)
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="swiglu",
                    workload_id=f"swiglu_M{M_s}_N{N_s}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=asdict(isa),
                    median_ms=round(med_ms, 4),
                    p95_ms=round(compute_percentile(times, 95.0), 4),
                    effective_tflops=0.0,
                    effective_bw_gbs=round(bw, 2),
                )
            )
        except Exception as exc:
            records.append(
                ISAProfileRecord(
                    schema_version="antimatter.isa_profile.v1",
                    operator="swiglu",
                    workload_id=f"swiglu_M{M_s}_N{N_s}_fp16",
                    config_id=cid,
                    config=cfg,
                    isa=None,
                    median_ms=0.0,
                    p95_ms=0.0,
                    effective_tflops=0.0,
                    effective_bw_gbs=0.0,
                    status="error",
                    error=str(exc),
                )
            )
    del gs, us, ys
    torch.cuda.empty_cache()

    out_corpus_dir = Path(out_corpus_dir)
    out_results_dir = Path(out_results_dir)
    out_corpus_dir.mkdir(parents=True, exist_ok=True)
    out_results_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_corpus_dir / "isa_profile_gfx1100.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    # 按算子挑选最优与最差配置做对比摘要
    best_by_op: Dict[str, Any] = {}
    for op in ("flash_attention", "rmsnorm", "swiglu"):
        ok_recs = [r for r in records if r.operator == op and r.status == "ok"]
        if not ok_recs:
            continue
        key_fn = (lambda r: r.effective_tflops) if op == "flash_attention" else (lambda r: r.effective_bw_gbs)
        best = max(ok_recs, key=key_fn)
        worst = min(ok_recs, key=key_fn)
        best_by_op[op] = {
            "configs_tested": len(ok_recs),
            "best": asdict(best),
            "worst": asdict(worst),
        }

    summary = {
        "schema_version": "antimatter.isa_profile_summary.v1",
        "generated_at_unix": time.time(),
        "arch": "gfx1100",
        "total_profiles": len(records),
        "ok_profiles": sum(1 for r in records if r.status == "ok"),
        "by_operator": best_by_op,
    }
    summary_path = out_results_dir / "isa_profile_summary_gfx1100.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
