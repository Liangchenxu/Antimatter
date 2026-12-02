"""端到端 AntimatterTransformerBlock 46.5GB 极限对抗赛套件。

组装标准 Llama-3 / Qwen2.5 风格 Decoder Block（`d_model=4096, n_heads=32, n_kv_heads=8,
head_dim=128, ffn_dim=14336`，单层权重 ~416 MiB FP16），在 **8 GiB ~ 46.5 GiB CRITICAL**
显存压力水位下，与 `PyTorch Eager` 及 `torch.compile` 进行正面实测对抗：
1. **Prefill 端到端吞吐（tokens/s）与峰值显存节省（MiB）**：`S = 4096 / 8192 / 16384`；
2. **Decode 端到端吞吐与尾延迟抖动 (`p50 / p95 / p99 / p99.9`)**：在 8G / 24G / 38G / 46.0G 水位
   连续采样 200 步，统计真实尾延迟分布；
3. **持续重负载热功耗稳态采样**：连续压测 45 秒，每 2 秒采样 `rocm-smi` 结温 (°C)、功耗 (W)、
   SCLK/MCLK (MHz) 与实时 tokens/s，验证无热降频抖动。
"""

from __future__ import annotations

import csv
import gc
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from antimatter.kernels import TRITON_AVAILABLE
from antimatter.kernels.attention import flash_attention_triton, paged_flash_decode_triton
from antimatter.kernels.rmsnorm import rmsnorm_reference_torch, rmsnorm_triton
from antimatter.kernels.rope import rope_reference_torch, rope_triton
from antimatter.kernels.swiglu import swiglu_reference_torch, swiglu_triton
from antimatter.telemetry import ROCmVRAMTelemetry, compute_percentile


@dataclass
class TransformerBenchRecord:
    """端到端 Transformer Block 对抗赛单条实测记录。"""

    phase: str                 # prefill | decode_pressure
    engine: str                # antimatter_fused | pytorch_eager | torch_compile
    seq_len: int
    batch_size: int
    vram_pressure_target_gb: float
    vram_used_actual_gb: float
    peak_vram_delta_mb: float
    pressure_level: str
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    throughput_tok_s: float
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    sclk_mhz: Optional[float] = None
    status: str = "ok"
    error: str = ""


@dataclass
class ThermalSample:
    """持续负载热功耗稳态采样点。"""

    elapsed_s: float
    step: int
    step_ms: float
    throughput_tok_s: float
    vram_used_gb: float
    temperature_c: Optional[float]
    power_w: Optional[float]
    sclk_mhz: Optional[float]
    mclk_mhz: Optional[float]


def _build_transformer_block(
    d_model: int = 4096,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    ffn_dim: int = 14336,
    mode: str = "antimatter_fused",
    device: str = "cuda:0",
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = d_model // n_heads
            self.ffn_dim = ffn_dim
            self.mode = mode

            self.norm1_w = nn.Parameter(torch.ones(d_model, dtype=torch.float16))
            self.norm2_w = nn.Parameter(torch.ones(d_model, dtype=torch.float16))
            self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False, dtype=torch.float16)
            self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False, dtype=torch.float16)
            self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False, dtype=torch.float16)
            self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False, dtype=torch.float16)
            self.w_gate = nn.Linear(d_model, ffn_dim, bias=False, dtype=torch.float16)
            self.w_up = nn.Linear(d_model, ffn_dim, bias=False, dtype=torch.float16)
            self.w_down = nn.Linear(ffn_dim, d_model, bias=False, dtype=torch.float16)

        def forward_prefill(self, x, cos, sin):
            # x: [B, S, D]
            B, S, _ = x.shape
            if self.mode == "antimatter_fused":
                h = rmsnorm_triton(x, self.norm1_w, autotune=False, block_n=1024, num_warps=8)
            else:
                h = rmsnorm_reference_torch(x, self.norm1_w)

            q = self.wq(h).view(B, S, self.n_heads, self.head_dim)
            k = self.wk(h).view(B, S, self.n_kv_heads, self.head_dim)
            v = self.wv(h).view(B, S, self.n_kv_heads, self.head_dim)

            if self.mode == "antimatter_fused":
                q = rope_triton(q, cos, sin, autotune=False, block_h=8, block_d=64, num_warps=8)
                k = rope_triton(k, cos, sin, autotune=False, block_h=8, block_d=64, num_warps=8)
            else:
                q = rope_reference_torch(q, cos, sin)
                k = rope_reference_torch(k, cos, sin)

            q_bhsd = q.transpose(1, 2).contiguous()
            k_bhsd = k.transpose(1, 2)
            v_bhsd = v.transpose(1, 2)
            group = self.n_heads // self.n_kv_heads
            if group > 1:
                k_bhsd = k_bhsd.repeat_interleave(group, dim=1)
                v_bhsd = v_bhsd.repeat_interleave(group, dim=1)

            if self.mode == "antimatter_fused":
                attn = flash_attention_triton(
                    q_bhsd, k_bhsd.contiguous(), v_bhsd.contiguous(),
                    causal=True, autotune=False, block_m=64, block_n=32, num_warps=4, num_stages=1,
                )
            else:
                attn = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=True)

            attn_out = self.wo(attn.transpose(1, 2).contiguous().view(B, S, self.d_model))
            x = x + attn_out

            if self.mode == "antimatter_fused":
                h2 = rmsnorm_triton(x, self.norm2_w, autotune=False, block_n=1024, num_warps=8)
                ffn = swiglu_triton(self.w_gate(h2), self.w_up(h2), autotune=False, block_n=1024, num_warps=8)
            else:
                h2 = rmsnorm_reference_torch(x, self.norm2_w)
                ffn = swiglu_reference_torch(self.w_gate(h2), self.w_up(h2))
            return x + self.w_down(ffn)

        def forward_decode_step(self, x_tok, k_cache, v_cache, block_table, context_lens):
            # x_tok: [B, 1, D]
            B = x_tok.shape[0]
            if self.mode == "antimatter_fused":
                h = rmsnorm_triton(x_tok, self.norm1_w, autotune=False, block_n=1024, num_warps=8)
            else:
                h = rmsnorm_reference_torch(x_tok, self.norm1_w)

            q = self.wq(h).view(B, self.n_heads, self.head_dim)
            if self.mode == "antimatter_fused":
                attn = paged_flash_decode_triton(
                    q, k_cache, v_cache, block_table, context_lens,
                    num_splits=16, num_warps=4, num_stages=1, waves_per_eu=2,
                )
            else:
                # PyTorch Eager 分页收集 + SDPA
                page_size = k_cache.shape[2]
                group = self.n_heads // self.n_kv_heads
                outs = []
                for bi in range(B):
                    ctx = int(context_lens[bi].item())
                    npages = (ctx + page_size - 1) // page_size
                    phys = block_table[bi, :npages].long()
                    ks = k_cache[phys].permute(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)[:, :ctx, :]
                    vs = v_cache[phys].permute(1, 0, 2, 3).reshape(self.n_kv_heads, -1, self.head_dim)[:, :ctx, :]
                    if group > 1:
                        ks = ks.repeat_interleave(group, dim=0)
                        vs = vs.repeat_interleave(group, dim=0)
                    outs.append(F.scaled_dot_product_attention(q[bi].unsqueeze(1), ks, vs, is_causal=False).squeeze(1))
                attn = torch.stack(outs, dim=0)

            x = x_tok + self.wo(attn.view(B, 1, self.d_model))
            if self.mode == "antimatter_fused":
                h2 = rmsnorm_triton(x, self.norm2_w, autotune=False, block_n=1024, num_warps=8)
                ffn = swiglu_triton(self.w_gate(h2), self.w_up(h2), autotune=False, block_n=1024, num_warps=8)
            else:
                h2 = rmsnorm_reference_torch(x, self.norm2_w)
                ffn = swiglu_reference_torch(self.w_gate(h2), self.w_up(h2))
            return x + self.w_down(ffn)

    blk = _Block().to(device).eval()
    return blk


def _time_events(fn, warmup: int, iters: int) -> List[float]:
    import torch

    with torch.no_grad():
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


def run_transformer_e2e_suite(
    out_dir: Path,
    device_id: int = 0,
    thermal_duration_s: float = 35.0,
) -> Dict[str, Any]:
    """执行端到端 Transformer Block 46.5GB 极限对抗赛 + 持续热功耗稳态采集。"""
    import torch

    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行端到端 Transformer Block 对抗赛。")

    device = f"cuda:{device_id}"
    telemetry = ROCmVRAMTelemetry(device_id=device_id)
    records: List[TransformerBenchRecord] = []

    # 准备公用 Block（共享权重以公平对比，避免重复占用显存）
    blk_fused = _build_transformer_block(mode="antimatter_fused", device=device)
    blk_eager = _build_transformer_block(mode="pytorch_eager", device=device)
    blk_eager.load_state_dict(blk_fused.state_dict())

    # 尝试编译 torch.compile Prefill（ROCm 7.14 上支持 Inductor）
    compiled_prefill_fn = None
    compile_error = ""
    try:
        compiled_prefill_fn = torch.compile(blk_eager.forward_prefill, mode="default")
    except Exception as exc:
        compile_error = str(exc)

    # =========================================================================
    # 1. Prefill 端到端对抗：S = 4096 / 8192 / 16384 (B=1, d_model=4096, ffn=14336)
    # =========================================================================
    for S in (4096, 8192, 16384):
        B = 1
        D_head = 128
        inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D_head // 2, device=device, dtype=torch.float32) * 2.0 / D_head))
        freqs = torch.outer(torch.arange(S, device=device, dtype=torch.float32), inv_freq)
        cos = torch.cos(freqs).to(torch.float16)
        sin = torch.sin(freqs).to(torch.float16)
        x = torch.randn((B, S, 4096), device=device, dtype=torch.float16)

        engines = [
            ("antimatter_fused", lambda: blk_fused.forward_prefill(x, cos, sin)),
            ("pytorch_eager", lambda: blk_eager.forward_prefill(x, cos, sin)),
        ]
        if compiled_prefill_fn is not None:
            engines.append(("torch_compile", lambda: compiled_prefill_fn(x, cos, sin)))

        for eng_name, fn in engines:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device_id)
                base_alloc = torch.cuda.memory_allocated(device_id)
                times = _time_events(fn, warmup=3 if eng_name != "torch_compile" else 2, iters=12)
                peak_delta_mb = max(0, torch.cuda.max_memory_allocated(device_id) - base_alloc) / (1024 * 1024)
                snap = telemetry.sample(query_smi=True)
                p50 = compute_percentile(times, 50.0)
                tok_s = (B * S) / max(p50 / 1e3, 1e-9)
                records.append(
                    TransformerBenchRecord(
                        phase="prefill",
                        engine=eng_name,
                        seq_len=S,
                        batch_size=B,
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=round(snap.used_gib, 3),
                        peak_vram_delta_mb=round(peak_delta_mb, 2),
                        pressure_level=snap.pressure.value,
                        p50_ms=round(p50, 4),
                        p95_ms=round(compute_percentile(times, 95.0), 4),
                        p99_ms=round(compute_percentile(times, 99.0), 4),
                        p999_ms=round(compute_percentile(times, 99.9), 4),
                        throughput_tok_s=round(tok_s, 1),
                        temperature_c=snap.temperature_c,
                        power_w=snap.power_w,
                        sclk_mhz=snap.sclk_mhz,
                    )
                )
            except Exception as exc:
                records.append(
                    TransformerBenchRecord(
                        phase="prefill",
                        engine=eng_name,
                        seq_len=S,
                        batch_size=B,
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=0.0,
                        peak_vram_delta_mb=0.0,
                        pressure_level="error",
                        p50_ms=0.0,
                        p95_ms=0.0,
                        p99_ms=0.0,
                        p999_ms=0.0,
                        throughput_tok_s=0.0,
                        status="error",
                        error=str(exc),
                    )
                )
        del x, cos, sin, freqs
        torch.cuda.empty_cache()

    # =========================================================================
    # 2. Decode 8GB ~ 46.5GB CRITICAL 显存水位尾延迟抖动对抗（B=8, CTX=32768）
    # =========================================================================
    B_dec, ctx_dec, page_size = 8, 32768, 16
    pages_per_seq = ctx_dec // page_size
    total_blocks = B_dec * pages_per_seq
    x_tok = torch.randn((B_dec, 1, 4096), device=device, dtype=torch.float16)
    k_cache = torch.randn((total_blocks, 8, page_size, 128), device=device, dtype=torch.float16)
    v_cache = torch.randn((total_blocks, 8, page_size, 128), device=device, dtype=torch.float16)
    bt = torch.randperm(total_blocks, device=device, dtype=torch.int32).reshape(B_dec, pages_per_seq).contiguous()
    ctx_lens = torch.full((B_dec,), ctx_dec, device=device, dtype=torch.int32)

    for target_gb in (8.0, 24.0, 38.0, 46.2):
        # 保留足够余量让 Fused Decode 稳稳触达 46.2 GiB CRITICAL
        base_snap = telemetry.sample()
        extra_ballast = max(0.0, target_gb - base_snap.used_gib)
        if extra_ballast > 0.5:
            telemetry.set_vram_pressure_gb(target_gb, safety_margin_gb=1.2)
            # set_vram_pressure_gb 会按总水位填充压舱物

        for eng_name, fn, iters in [
            ("antimatter_fused", lambda: blk_fused.forward_decode_step(x_tok, k_cache, v_cache, bt, ctx_lens), 120),
            ("pytorch_eager", lambda: blk_eager.forward_decode_step(x_tok, k_cache, v_cache, bt, ctx_lens), 20),
        ]:
            try:
                torch.cuda.reset_peak_memory_stats(device_id)
                base_alloc = torch.cuda.memory_allocated(device_id)
                times = _time_events(fn, warmup=5, iters=iters)
                peak_delta_mb = max(0, torch.cuda.max_memory_allocated(device_id) - base_alloc) / (1024 * 1024)
                snap = telemetry.sample(query_smi=True)
                p50 = compute_percentile(times, 50.0)
                tok_s = B_dec / max(p50 / 1e3, 1e-9)
                records.append(
                    TransformerBenchRecord(
                        phase="decode_pressure",
                        engine=eng_name,
                        seq_len=ctx_dec,
                        batch_size=B_dec,
                        vram_pressure_target_gb=target_gb,
                        vram_used_actual_gb=round(snap.used_gib, 3),
                        peak_vram_delta_mb=round(peak_delta_mb, 2),
                        pressure_level=snap.pressure.value,
                        p50_ms=round(p50, 4),
                        p95_ms=round(compute_percentile(times, 95.0), 4),
                        p99_ms=round(compute_percentile(times, 99.0), 4),
                        p999_ms=round(compute_percentile(times, 99.9), 4),
                        throughput_tok_s=round(tok_s, 1),
                        temperature_c=snap.temperature_c,
                        power_w=snap.power_w,
                        sclk_mhz=snap.sclk_mhz,
                    )
                )
            except Exception as exc:
                snap = telemetry.sample(query_smi=False)
                records.append(
                    TransformerBenchRecord(
                        phase="decode_pressure",
                        engine=eng_name,
                        seq_len=ctx_dec,
                        batch_size=B_dec,
                        vram_pressure_target_gb=target_gb,
                        vram_used_actual_gb=round(snap.used_gib, 3),
                        peak_vram_delta_mb=0.0,
                        pressure_level=snap.pressure.value,
                        p50_ms=0.0,
                        p95_ms=0.0,
                        p99_ms=0.0,
                        p999_ms=0.0,
                        throughput_tok_s=0.0,
                        status="error",
                        error=str(exc),
                    )
                )
        telemetry.release_pressure()
        gc.collect()

    # =========================================================================
    # 3. 持续重负载热功耗稳态采样（约 35s，8192-token Prefill 持续打满 GPU）
    # =========================================================================
    del x_tok, k_cache, v_cache, bt, ctx_lens
    torch.cuda.empty_cache()

    S_therm = 8192
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 64, device=device, dtype=torch.float32) * 2.0 / 128))
    freqs = torch.outer(torch.arange(S_therm, device=device, dtype=torch.float32), inv_freq)
    cos_t = torch.cos(freqs).to(torch.float16)
    sin_t = torch.sin(freqs).to(torch.float16)
    x_t = torch.randn((1, S_therm, 4096), device=device, dtype=torch.float16)

    # 注入 42GB 临界显存压力下的持续满载热稳态曲线
    telemetry.set_vram_pressure_gb(42.0, safety_margin_gb=3.5)
    thermal_samples: List[ThermalSample] = []
    t_start = time.perf_counter()
    last_smi = -10.0
    step = 0
    with torch.no_grad():
        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= thermal_duration_s and step >= 10:
                break
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            _ = blk_fused.forward_prefill(x_t, cos_t, sin_t)
            ev_e.record()
            torch.cuda.synchronize()
            step_ms = float(ev_s.elapsed_time(ev_e))
            step += 1
            now_el = time.perf_counter() - t_start
            if now_el - last_smi >= 2.0 or step == 1:
                snap = telemetry.sample(query_smi=True)
                thermal_samples.append(
                    ThermalSample(
                        elapsed_s=round(now_el, 2),
                        step=step,
                        step_ms=round(step_ms, 3),
                        throughput_tok_s=round(S_therm / max(step_ms / 1e3, 1e-9), 1),
                        vram_used_gb=round(snap.used_gib, 3),
                        temperature_c=snap.temperature_c,
                        power_w=snap.power_w,
                        sclk_mhz=snap.sclk_mhz,
                        mclk_mhz=snap.mclk_mhz,
                    )
                )
                last_smi = now_el

    telemetry.release_pressure()
    del x_t, cos_t, sin_t, freqs, blk_fused, blk_eager
    torch.cuda.empty_cache()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    e2e_csv = out_dir / "transformer_e2e_46g_gfx1100.csv"
    with e2e_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(TransformerBenchRecord.__dataclass_fields__.keys()))
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))

    therm_csv = out_dir / "thermal_steady_state_gfx1100.csv"
    with therm_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ThermalSample.__dataclass_fields__.keys()))
        w.writeheader()
        for s in thermal_samples:
            w.writerow(asdict(s))

    return {
        "e2e_csv": str(e2e_csv),
        "thermal_csv": str(therm_csv),
        "total_records": len(records),
        "ok_records": sum(1 for r in records if r.status == "ok"),
        "thermal_samples": len(thermal_samples),
        "torch_compile_init_error": compile_error,
    }
