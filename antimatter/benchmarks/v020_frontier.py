"""Antimatter v0.2.0 极限前沿压测套件。

覆盖 5 大硬核极限场景（专为 AMD Radeon PRO W7900D 48GB / gfx1100 打造）：
1. **FlashAttention-2 深度 Autotune (`waves_per_eu` + `matrix_instr_nonkdim=16`) vs ROCm SDPA**；
2. **FP16 FlashDecoding (Split-K) 并行归约加速对比**（单 Split vs Split-K=16/32/64 在低 Batch / 长上下文下打满 96 CU）；
3. **Fused SwiGLU (`32K~256K × 14336`) vs PyTorch Eager**；
4. **152K 超大词表 (`V=152,064`) 分块 Online Fused Cross-Entropy vs PyTorch Eager 显存墙突破**；
5. **INT8 KV-Cache 在线反量化 Split-K FlashDecoding 突破 512K ~ 1M 超长上下文**（单卡 48GB 跑满 1M 并发）。
"""

from __future__ import annotations

import csv
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from antimatter.kernels import TRITON_AVAILABLE
from antimatter.kernels.attention import (
    flash_attention_flops,
    flash_attention_triton,
    get_flash_attn_best_config,
    paged_attention_bytes_transferred,
    paged_attention_decode_triton,
    paged_flash_decode_triton,
)
from antimatter.kernels.cross_entropy import (
    cross_entropy_bytes_transferred,
    cross_entropy_triton,
    get_cross_entropy_best_config,
)
from antimatter.kernels.int8_paged_attention import (
    int8_paged_bytes_transferred,
    int8_paged_flash_decode_triton,
)
from antimatter.kernels.swiglu import (
    get_swiglu_best_config,
    swiglu_bytes_transferred,
    swiglu_reference_torch,
    swiglu_triton,
)
from antimatter.telemetry import (
    W7900_THEORETICAL_SPEC,
    ROCmVRAMTelemetry,
    compute_percentile,
)


@dataclass
class FrontierBenchRecord:
    """v0.2.0 极限前沿压测记录。"""

    suite: str
    workload_id: str
    context_or_vocab: int
    batch_or_rows: int
    dtype: str
    vram_used_gib: float
    triton_peak_delta_mb: float
    eager_peak_delta_mb: float
    triton_median_ms: float
    triton_p95_ms: float
    baseline_median_ms: float
    speedup_vs_baseline: float
    effective_bw_gbs: float
    effective_tflops: float
    notes: str = ""
    status: str = "ok"
    error: str = ""


def _time_gpu(fn, warmup: int = 4, iters: int = 12) -> List[float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms: List[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ms.append(float(s.elapsed_time(e)))
    return ms


def run_v020_frontier_suite(out_dir: Path, device_id: int = 0) -> Dict[str, Any]:
    """执行 v0.2.0 五大极限前沿压测并落盘 CSV 与深度调优配置表。"""
    import torch
    import torch.nn.functional as F

    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，请在云端 W7900D 上执行。")

    device = torch.device(f"cuda:{device_id}")
    telemetry = ROCmVRAMTelemetry(device_id=device_id)
    records: List[FrontierBenchRecord] = []
    best_cfgs: Dict[str, Any] = {
        "schema_version": "antimatter.best_configs.v2",
        "target_arch": "gfx1100",
        "target_gpu": torch.cuda.get_device_name(device_id),
        "generated_at_unix": time.time(),
        "flash_attention_deep": {},
        "swiglu": {},
        "online_cross_entropy_152k": {},
        "splitk_flash_decoding": {},
        "int8_paged_1m": {},
    }

    # =========================================================================
    # 1. FlashAttention-2 深度 Autotune (waves_per_eu + matrix_instr_nonkdim=16)
    # =========================================================================
    for B, H, S, D in [(1, 8, 8192, 128), (1, 8, 16384, 128), (1, 8, 32768, 128), (1, 4, 65536, 128)]:
        wid = f"flash_deep_B{B}_H{H}_S{S}_D{D}_fp16"
        try:
            q = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
            k = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
            v = torch.randn((B, H, S, D), device=device, dtype=torch.float16)
            _ = flash_attention_triton(q, k, v, causal=True, autotune=True)
            torch.cuda.synchronize()
            cfg = get_flash_attn_best_config()

            t_tri = _time_gpu(lambda: flash_attention_triton(q, k, v, causal=True, autotune=True), warmup=2, iters=6)
            t_sdpa = _time_gpu(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), warmup=2, iters=6)
            snap = telemetry.sample()
            med_t = compute_percentile(t_tri, 50.0)
            med_b = compute_percentile(t_sdpa, 50.0)
            flops = flash_attention_flops(B, H, S, S, D, causal=True)
            tf = (flops / 1e12) / max(med_t / 1e3, 1e-9)
            sdpa_tf = (flops / 1e12) / max(med_b / 1e3, 1e-9)
            best_cfgs["flash_attention_deep"][wid] = {
                "best_config": cfg,
                "triton_tflops": round(tf, 2),
                "sdpa_tflops": round(sdpa_tf, 2),
                "speedup_vs_sdpa": round(med_b / max(med_t, 1e-9), 4),
            }
            records.append(
                FrontierBenchRecord(
                    suite="flash_attention_deep",
                    workload_id=wid,
                    context_or_vocab=S,
                    batch_or_rows=B * H,
                    dtype="fp16",
                    vram_used_gib=round(snap.used_gib, 3),
                    triton_peak_delta_mb=0.0,
                    eager_peak_delta_mb=0.0,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_tri, 95.0), 4),
                    baseline_median_ms=round(med_b, 4),
                    speedup_vs_baseline=round(med_b / max(med_t, 1e-9), 4),
                    effective_bw_gbs=0.0,
                    effective_tflops=round(tf, 2),
                    notes=f"sdpa_tflops={sdpa_tf:.2f}; cfg={json.dumps(cfg)}",
                )
            )
            del q, k, v
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                FrontierBenchRecord(
                    suite="flash_attention_deep", workload_id=wid, context_or_vocab=S, batch_or_rows=B * H,
                    dtype="fp16", vram_used_gib=0.0, triton_peak_delta_mb=0.0, eager_peak_delta_mb=0.0,
                    triton_median_ms=0.0, triton_p95_ms=0.0, baseline_median_ms=0.0, speedup_vs_baseline=0.0,
                    effective_bw_gbs=0.0, effective_tflops=0.0, status="error", error=str(exc),
                )
            )

    # =========================================================================
    # 2. FP16 FlashDecoding (Split-K) vs 单 Split PagedAttention (低 Batch 释放 96 CU)
    # =========================================================================
    for B, ctx, splits in [(1, 65536, 32), (1, 131072, 32), (1, 262144, 64), (4, 131072, 32), (8, 131072, 16)]:
        H_Q, H_KV, D, page_size = 32, 8, 128, 16
        wid = f"splitk_fp16_B{B}_CTX{ctx}_S{splits}"
        try:
            pages = (ctx + page_size - 1) // page_size
            total_blk = B * pages
            q = torch.randn((B, H_Q, D), device=device, dtype=torch.float16)
            kc = torch.randn((total_blk, H_KV, page_size, D), device=device, dtype=torch.float16)
            vc = torch.randn((total_blk, H_KV, page_size, D), device=device, dtype=torch.float16)
            bt = torch.randperm(total_blk, device=device, dtype=torch.int32).reshape(B, pages).contiguous()
            lens = torch.full((B,), ctx, device=device, dtype=torch.int32)

            t_splitk = _time_gpu(
                lambda: paged_flash_decode_triton(q, kc, vc, bt, lens, num_splits=splits, num_warps=4, waves_per_eu=2),
                warmup=3,
                iters=12,
            )
            t_single = _time_gpu(
                lambda: paged_attention_decode_triton(q, kc, vc, bt, lens, autotune=False, num_warps=2),
                warmup=3,
                iters=10,
            )
            snap = telemetry.sample()
            med_t = compute_percentile(t_splitk, 50.0)
            med_b = compute_percentile(t_single, 50.0)
            xfer = paged_attention_bytes_transferred(B, H_Q, H_KV, ctx, D, 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)
            best_cfgs["splitk_flash_decoding"][wid] = {
                "num_splits": splits,
                "splitk_ms": round(med_t, 4),
                "single_split_ms": round(med_b, 4),
                "speedup_vs_single": round(med_b / max(med_t, 1e-9), 3),
                "effective_bw_gbs": round(bw, 2),
            }
            records.append(
                FrontierBenchRecord(
                    suite="splitk_flash_decoding",
                    workload_id=wid,
                    context_or_vocab=ctx,
                    batch_or_rows=B,
                    dtype="fp16",
                    vram_used_gib=round(snap.used_gib, 3),
                    triton_peak_delta_mb=0.0,
                    eager_peak_delta_mb=0.0,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_splitk, 95.0), 4),
                    baseline_median_ms=round(med_b, 4),
                    speedup_vs_baseline=round(med_b / max(med_t, 1e-9), 3),
                    effective_bw_gbs=round(bw, 2),
                    effective_tflops=0.0,
                    notes=f"num_splits={splits} vs single_split",
                )
            )
            del q, kc, vc, bt, lens
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                FrontierBenchRecord(
                    suite="splitk_flash_decoding", workload_id=wid, context_or_vocab=ctx, batch_or_rows=B,
                    dtype="fp16", vram_used_gib=0.0, triton_peak_delta_mb=0.0, eager_peak_delta_mb=0.0,
                    triton_median_ms=0.0, triton_p95_ms=0.0, baseline_median_ms=0.0, speedup_vs_baseline=0.0,
                    effective_bw_gbs=0.0, effective_tflops=0.0, status="error", error=str(exc),
                )
            )

    # =========================================================================
    # 3. Fused SwiGLU: 32K ~ 256K × 14336 (Llama-3-8B FFN)
    # =========================================================================
    for seq_len in (32768, 65536, 131072, 262144):
        ffn_dim = 14336
        wid = f"swiglu_S{seq_len}_D{ffn_dim}_fp16"
        try:
            g = torch.randn((seq_len, ffn_dim), device=device, dtype=torch.float16)
            u = torch.randn((seq_len, ffn_dim), device=device, dtype=torch.float16)
            _ = swiglu_triton(g, u, autotune=True)
            torch.cuda.synchronize()
            cfg = get_swiglu_best_config()

            t_tri = _time_gpu(lambda: swiglu_triton(g, u, autotune=True), warmup=3, iters=10)
            try:
                t_eag = _time_gpu(lambda: swiglu_reference_torch(g, u), warmup=3, iters=10)
                med_b = compute_percentile(t_eag, 50.0)
            except RuntimeError:
                torch.cuda.empty_cache()
                med_b = 0.0

            snap = telemetry.sample()
            med_t = compute_percentile(t_tri, 50.0)
            xfer = swiglu_bytes_transferred((seq_len, ffn_dim), 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)
            best_cfgs["swiglu"][wid] = {
                "best_config": cfg,
                "triton_ms": round(med_t, 4),
                "eager_ms": round(med_b, 4),
                "speedup": round(med_b / max(med_t, 1e-9), 3) if med_b > 0 else None,
                "effective_bw_gbs": round(bw, 2),
            }
            records.append(
                FrontierBenchRecord(
                    suite="swiglu",
                    workload_id=wid,
                    context_or_vocab=seq_len,
                    batch_or_rows=ffn_dim,
                    dtype="fp16",
                    vram_used_gib=round(snap.used_gib, 3),
                    triton_peak_delta_mb=0.0,
                    eager_peak_delta_mb=0.0,
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_tri, 95.0), 4),
                    baseline_median_ms=round(med_b, 4),
                    speedup_vs_baseline=round(med_b / max(med_t, 1e-9), 3) if med_b > 0 else 0.0,
                    effective_bw_gbs=round(bw, 2),
                    effective_tflops=0.0,
                    notes="eager_oom" if med_b == 0.0 else "",
                )
            )
            del g, u
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                FrontierBenchRecord(
                    suite="swiglu", workload_id=wid, context_or_vocab=seq_len, batch_or_rows=ffn_dim,
                    dtype="fp16", vram_used_gib=0.0, triton_peak_delta_mb=0.0, eager_peak_delta_mb=0.0,
                    triton_median_ms=0.0, triton_p95_ms=0.0, baseline_median_ms=0.0, speedup_vs_baseline=0.0,
                    effective_bw_gbs=0.0, effective_tflops=0.0, status="error", error=str(exc),
                )
            )

    # =========================================================================
    # 4. 152K 超大词表 (V=152,064) Online Fused Cross-Entropy vs PyTorch Eager 显存墙突破
    #    测量不同 token 批大小 M = 2048 ~ 65536 下的峰值显存 Delta 与 Eager OOM 悬崖
    # =========================================================================
    V_152K = 152064
    for M in (2048, 4096, 8192, 16384, 32768, 65536):
        wid = f"ce_152k_M{M}_V{V_152K}_fp16"
        try:
            logits = torch.randn((M, V_152K), device=device, dtype=torch.float16)
            targets = torch.randint(0, V_152K, (M,), device=device, dtype=torch.int64)

            _ = cross_entropy_triton(logits, targets, autotune=True)
            torch.cuda.synchronize()
            cfg = get_cross_entropy_best_config()

            torch.cuda.reset_peak_memory_stats(device_id)
            base_alloc = torch.cuda.memory_allocated(device_id)
            t_tri = _time_gpu(lambda: cross_entropy_triton(logits, targets, autotune=True), warmup=3, iters=10)
            tri_delta_mb = max(0, torch.cuda.max_memory_allocated(device_id) - base_alloc) / (1024 * 1024)

            eag_delta_mb = -1.0
            med_b = 0.0
            note = ""
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device_id)
                base_alloc_e = torch.cuda.memory_allocated(device_id)
                t_eag = _time_gpu(
                    lambda: F.cross_entropy(logits.float(), targets, reduction="none"),
                    warmup=2,
                    iters=6,
                )
                eag_delta_mb = max(0, torch.cuda.max_memory_allocated(device_id) - base_alloc_e) / (1024 * 1024)
                med_b = compute_percentile(t_eag, 50.0)
            except RuntimeError:
                torch.cuda.empty_cache()
                eag_delta_mb = -1.0
                med_b = 0.0
                note = "eager_oom"

            snap = telemetry.sample()
            med_t = compute_percentile(t_tri, 50.0)
            xfer = cross_entropy_bytes_transferred(M, V_152K, 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)
            best_cfgs["online_cross_entropy_152k"][wid] = {
                "best_config": cfg,
                "triton_ms": round(med_t, 4),
                "eager_ms": round(med_b, 4),
                "triton_peak_delta_mb": round(tri_delta_mb, 2),
                "eager_peak_delta_mb": round(eag_delta_mb, 2),
                "effective_bw_gbs": round(bw, 2),
                "eager_oom": med_b == 0.0,
            }
            records.append(
                FrontierBenchRecord(
                    suite="online_cross_entropy_152k",
                    workload_id=wid,
                    context_or_vocab=V_152K,
                    batch_or_rows=M,
                    dtype="fp16",
                    vram_used_gib=round(snap.used_gib, 3),
                    triton_peak_delta_mb=round(tri_delta_mb, 2),
                    eager_peak_delta_mb=round(eag_delta_mb, 2),
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_tri, 95.0), 4),
                    baseline_median_ms=round(med_b, 4),
                    speedup_vs_baseline=round(med_b / max(med_t, 1e-9), 3) if med_b > 0 else 0.0,
                    effective_bw_gbs=round(bw, 2),
                    effective_tflops=0.0,
                    notes=note,
                )
            )
            del logits, targets
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:
            records.append(
                FrontierBenchRecord(
                    suite="online_cross_entropy_152k", workload_id=wid, context_or_vocab=V_152K, batch_or_rows=M,
                    dtype="fp16", vram_used_gib=0.0, triton_peak_delta_mb=0.0, eager_peak_delta_mb=-1.0,
                    triton_median_ms=0.0, triton_p95_ms=0.0, baseline_median_ms=0.0, speedup_vs_baseline=0.0,
                    effective_bw_gbs=0.0, effective_tflops=0.0, status="error", error=str(exc),
                )
            )

    # =========================================================================
    # 5. INT8 KV-Cache 在线反量化 Split-K FlashDecoding —— 单卡 48GB 突破 512K ~ 1M 上下文！
    #    GQA: H_Q=32, H_KV=8, D=128, page_size=16
    #    每 token INT8 KV 仅 2 KiB；B=16 @ 1M 上下文仅 32.5 GiB（FP16 需 64 GiB OOM！）
    #    B=20 @ 1M 上下文约 40.6 GiB（直逼 48GB 物理上限！）
    # =========================================================================
    int8_cases = [
        (1, 524288, 64),     # 单路 512K (~1.0 GiB KV)
        (8, 524288, 32),     # 8 路并发 512K (~8.1 GiB KV)
        (1, 1048576, 64),    # 单路 1M (~2.0 GiB KV)
        (8, 1048576, 32),    # 8 路并发 1M (~16.3 GiB KV)
        (16, 1048576, 32),   # 16 路并发 1M (~32.5 GiB KV，同规模 FP16 需 64 GiB 必 OOM!)
        (20, 1048576, 32),   # 20 路并发 1M (~40.6 GiB KV，CRITICAL 临界极限!)
    ]
    for B, ctx, splits in int8_cases:
        H_Q, H_KV, D, page_size = 32, 8, 128, 16
        wid = f"int8_paged_B{B}_CTX{ctx}_S{splits}"
        try:
            pages = (ctx + page_size - 1) // page_size
            total_blk = B * pages
            q = torch.randn((B, H_Q, D), device=device, dtype=torch.float16)
            k_q = torch.randint(-127, 127, (total_blk, H_KV, page_size, D), device=device, dtype=torch.int8)
            v_q = torch.randint(-127, 127, (total_blk, H_KV, page_size, D), device=device, dtype=torch.int8)
            k_s = torch.full((total_blk, H_KV, page_size), 0.015, device=device, dtype=torch.float16)
            v_s = torch.full((total_blk, H_KV, page_size), 0.015, device=device, dtype=torch.float16)
            bt = torch.randperm(total_blk, device=device, dtype=torch.int32).reshape(B, pages).contiguous()
            lens = torch.full((B,), ctx, device=device, dtype=torch.int32)

            t_int8 = _time_gpu(
                lambda: int8_paged_flash_decode_triton(
                    q, k_q, v_q, k_s, v_s, bt, lens, num_splits=splits, num_warps=4, num_stages=1
                ),
                warmup=3,
                iters=10,
            )
            snap = telemetry.sample(query_smi=True)
            med_t = compute_percentile(t_int8, 50.0)
            xfer = int8_paged_bytes_transferred(B, H_Q, H_KV, ctx, D, 2, 2)
            bw = (xfer / 1e9) / max(med_t / 1e3, 1e-9)
            fp16_equiv_gb = (2 * total_blk * H_KV * page_size * D * 2) / (1024 ** 3)
            best_cfgs["int8_paged_1m"][wid] = {
                "batch_size": B,
                "context_len": ctx,
                "num_splits": splits,
                "actual_vram_gib": round(snap.used_gib, 3),
                "fp16_equiv_kv_gib": round(fp16_equiv_gb, 2),
                "triton_ms": round(med_t, 4),
                "effective_bw_gbs": round(bw, 2),
                "fp16_would_oom_48g": fp16_equiv_gb >= 47.0,
            }
            records.append(
                FrontierBenchRecord(
                    suite="int8_paged_1m",
                    workload_id=wid,
                    context_or_vocab=ctx,
                    batch_or_rows=B,
                    dtype="int8_kv_fp16_q",
                    vram_used_gib=round(snap.used_gib, 3),
                    triton_peak_delta_mb=0.0,
                    eager_peak_delta_mb=round(fp16_equiv_gb * 1024.0, 1),
                    triton_median_ms=round(med_t, 4),
                    triton_p95_ms=round(compute_percentile(t_int8, 95.0), 4),
                    baseline_median_ms=0.0,
                    speedup_vs_baseline=0.0,
                    effective_bw_gbs=round(bw, 2),
                    effective_tflops=0.0,
                    notes=f"fp16_equiv_kv={fp16_equiv_gb:.1f}GiB; splits={splits}",
                )
            )
            del q, k_q, v_q, k_s, v_s, bt, lens
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:
            records.append(
                FrontierBenchRecord(
                    suite="int8_paged_1m", workload_id=wid, context_or_vocab=ctx, batch_or_rows=B,
                    dtype="int8_kv_fp16_q", vram_used_gib=0.0, triton_peak_delta_mb=0.0, eager_peak_delta_mb=0.0,
                    triton_median_ms=0.0, triton_p95_ms=0.0, baseline_median_ms=0.0, speedup_vs_baseline=0.0,
                    effective_bw_gbs=0.0, effective_tflops=0.0, status="error", error=str(exc),
                )
            )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "frontier_v020_gfx1100_48g.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FrontierBenchRecord.__dataclass_fields__.keys()))
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))

    cfg_path = out_dir / "best_configs_v020_gfx1100_48g.json"
    cfg_path.write_text(json.dumps(best_cfgs, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "csv_path": str(csv_path),
        "best_configs_path": str(cfg_path),
        "total_records": len(records),
        "ok_records": sum(1 for r in records if r.status == "ok"),
        "error_records": sum(1 for r in records if r.status != "ok"),
    }
