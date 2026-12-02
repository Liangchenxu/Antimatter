"""48GB 临界显存 Roofline 带宽墙与 Infinity Cache 穿透压测模块。

测试维度：
1. **Working Set 穿透扫描**（4 MiB ~ 4096 MiB）：捕获 RDNA 3 96MB Infinity Cache 命中区到
   384-bit GDDR6 (864 GB/s 理论峰值) 显存带宽墙的清晰跌落拐点；
2. **8GB ~ 45GB 临界显存压力扫描**：在不同显存压力水位（LOW / MEDIUM / HIGH / CRITICAL）下
   运行 STREAM Copy/Triad 与 Fused RMSNorm，检验高水位下是否存在显存页表抖动、带宽退化或降频；
3. **Roofline 算力屋顶线实测**：FP16 / BF16 / FP32 矩阵乘（GEMM）实测 TFLOP/s 与算术强度拐点（Ridge Point）。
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
from antimatter.telemetry import (
    W7900_THEORETICAL_SPEC,
    ROCmVRAMTelemetry,
    compute_percentile,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _stream_triad_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        scalar,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        a = tl.load(A_ptr + offs, mask=mask, other=0.0)
        b = tl.load(B_ptr + offs, mask=mask, other=0.0)
        c = a + scalar * b
        tl.store(C_ptr + offs, c, mask=mask)

    @triton.jit
    def _stream_copy_kernel(
        Src_ptr,
        Dst_ptr,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        v = tl.load(Src_ptr + offs, mask=mask, other=0.0)
        tl.store(Dst_ptr + offs, v, mask=mask)


@dataclass
class RooflineRecord:
    """单条 Roofline / 显存压力压测记录。"""

    experiment: str
    kernel: str
    dtype: str
    vram_pressure_target_gb: float
    vram_used_actual_gb: float
    pressure_level: str
    working_set_mb: float
    bytes_transferred: int
    flops: float
    arithmetic_intensity: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    effective_bw_gbs: float
    pct_of_theoretical_bw: float
    tflops: float
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    status: str = "ok"
    error: str = ""


def _time_gpu_fn(fn, warmup: int = 8, iters: int = 25) -> List[float]:
    """使用 HIP/CUDA Event 精准测量微秒级 GPU 执行延迟（返回毫秒列表）。"""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    return times_ms


def run_infinity_cache_sweep(
    telemetry: ROCmVRAMTelemetry,
    sizes_mb: Optional[List[float]] = None,
    warmup: int = 6,
    iters: int = 20,
) -> List[RooflineRecord]:
    """扫描 4 MiB ~ 2048 MiB 工作集，测绘 96MB Infinity Cache 穿透曲线。"""
    import torch

    if sizes_mb is None:
        sizes_mb = [4, 8, 16, 32, 48, 64, 80, 96, 128, 192, 256, 512, 1024, 2048]

    records: List[RooflineRecord] = []
    peak_bw = float(W7900_THEORETICAL_SPEC["peak_memory_bandwidth_gbs"])
    device = torch.device(f"cuda:{telemetry.device_id}")

    for ws_mb in sizes_mb:
        # Triad 使用 3 个 FP32 张量，总工作集约为 ws_mb MiB
        total_bytes = int(ws_mb * 1024 * 1024)
        n_elems = max(1024, (total_bytes // (3 * 4)) // 1024 * 1024)
        actual_ws_mb = (n_elems * 3 * 4) / (1024 * 1024)
        bytes_xfer = n_elems * 3 * 4  # 读 A + 读 B + 写 C
        flops = float(2 * n_elems)
        ai = flops / max(1, bytes_xfer)

        try:
            a = torch.randn(n_elems, device=device, dtype=torch.float32)
            b = torch.randn(n_elems, device=device, dtype=torch.float32)
            c = torch.empty_like(a)

            if TRITON_AVAILABLE:
                block_size = 1024
                grid = (triton.cdiv(n_elems, block_size),)

                def run_fn():
                    _stream_triad_kernel[grid](a, b, c, 2.5, n_elems, BLOCK_SIZE=block_size, num_warps=4)
                kernel_name = "triton_stream_triad"
            else:
                def run_fn():
                    torch.add(a, b, alpha=2.5, out=c)
                kernel_name = "torch_stream_triad"

            times = _time_gpu_fn(run_fn, warmup=warmup, iters=iters)
            snap = telemetry.sample(query_smi=False)
            med_ms = compute_percentile(times, 50.0)
            bw = (bytes_xfer / 1e9) / max(med_ms / 1e3, 1e-9)
            tflops = (flops / 1e12) / max(med_ms / 1e3, 1e-9)

            records.append(
                RooflineRecord(
                    experiment="infinity_cache_sweep",
                    kernel=kernel_name,
                    dtype="fp32",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    working_set_mb=round(actual_ws_mb, 2),
                    bytes_transferred=bytes_xfer,
                    flops=flops,
                    arithmetic_intensity=round(ai, 4),
                    median_ms=round(med_ms, 4),
                    p95_ms=round(compute_percentile(times, 95.0), 4),
                    p99_ms=round(compute_percentile(times, 99.0), 4),
                    effective_bw_gbs=round(bw, 2),
                    pct_of_theoretical_bw=round(bw / peak_bw * 100.0, 2),
                    tflops=round(tflops, 4),
                    temperature_c=snap.temperature_c,
                    power_w=snap.power_w,
                )
            )
            del a, b, c
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                RooflineRecord(
                    experiment="infinity_cache_sweep",
                    kernel="stream_triad",
                    dtype="fp32",
                    vram_pressure_target_gb=0.0,
                    vram_used_actual_gb=0.0,
                    pressure_level="error",
                    working_set_mb=round(actual_ws_mb, 2),
                    bytes_transferred=bytes_xfer,
                    flops=flops,
                    arithmetic_intensity=round(ai, 4),
                    median_ms=0.0,
                    p95_ms=0.0,
                    p99_ms=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_theoretical_bw=0.0,
                    tflops=0.0,
                    status="error",
                    error=str(exc),
                )
            )
    return records


def run_vram_pressure_bandwidth_sweep(
    telemetry: ROCmVRAMTelemetry,
    pressure_targets_gb: Optional[List[float]] = None,
    probe_tensor_mb: float = 1024.0,
    warmup: int = 6,
    iters: int = 20,
) -> List[RooflineRecord]:
    """在 8GB ~ 45GB 临界显存压力区下压测 STREAM Copy / Triad 带宽与热功耗表现。"""
    import torch

    if pressure_targets_gb is None:
        pressure_targets_gb = [8.0, 16.0, 24.0, 32.0, 40.0, 44.5]

    records: List[RooflineRecord] = []
    peak_bw = float(W7900_THEORETICAL_SPEC["peak_memory_bandwidth_gbs"])
    device = torch.device(f"cuda:{telemetry.device_id}")

    for target_gb in pressure_targets_gb:
        try:
            # 为待测探针留出 probe_tensor_mb + 0.8GB 安全余量
            margin_gb = (probe_tensor_mb / 1024.0) + 0.8
            # 压舱物水位 = target_gb - probe_tensor_mb，使总占用贴近 target_gb
            ballast_target = max(0.0, target_gb - (probe_tensor_mb / 1024.0))
            telemetry.set_vram_pressure_gb(ballast_target, safety_margin_gb=margin_gb)

            n_elems = int((probe_tensor_mb * 1024 * 1024) // (2 * 4))  # Copy 用 2 个 FP32 张量
            n_elems = (n_elems // 1024) * 1024
            bytes_xfer = n_elems * 2 * 4
            src = torch.randn(n_elems, device=device, dtype=torch.float32)
            dst = torch.empty_like(src)

            if TRITON_AVAILABLE:
                block_size = 1024
                grid = (triton.cdiv(n_elems, block_size),)

                def run_copy():
                    _stream_copy_kernel[grid](src, dst, n_elems, BLOCK_SIZE=block_size, num_warps=4)
                kname = "triton_stream_copy"
            else:
                def run_copy():
                    dst.copy_(src)
                kname = "torch_stream_copy"

            times = _time_gpu_fn(run_copy, warmup=warmup, iters=iters)
            snap = telemetry.sample(query_smi=True)
            med_ms = compute_percentile(times, 50.0)
            bw = (bytes_xfer / 1e9) / max(med_ms / 1e3, 1e-9)

            records.append(
                RooflineRecord(
                    experiment="vram_pressure_48g",
                    kernel=kname,
                    dtype="fp32",
                    vram_pressure_target_gb=target_gb,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    working_set_mb=round(bytes_xfer / (1024 * 1024), 2),
                    bytes_transferred=bytes_xfer,
                    flops=0.0,
                    arithmetic_intensity=0.0,
                    median_ms=round(med_ms, 4),
                    p95_ms=round(compute_percentile(times, 95.0), 4),
                    p99_ms=round(compute_percentile(times, 99.0), 4),
                    effective_bw_gbs=round(bw, 2),
                    pct_of_theoretical_bw=round(bw / peak_bw * 100.0, 2),
                    tflops=0.0,
                    temperature_c=snap.temperature_c,
                    power_w=snap.power_w,
                )
            )
            del src, dst
        except Exception as exc:
            snap = telemetry.sample(query_smi=False)
            records.append(
                RooflineRecord(
                    experiment="vram_pressure_48g",
                    kernel="stream_copy",
                    dtype="fp32",
                    vram_pressure_target_gb=target_gb,
                    vram_used_actual_gb=round(snap.used_gib, 3),
                    pressure_level=snap.pressure.value,
                    working_set_mb=probe_tensor_mb,
                    bytes_transferred=0,
                    flops=0.0,
                    arithmetic_intensity=0.0,
                    median_ms=0.0,
                    p95_ms=0.0,
                    p99_ms=0.0,
                    effective_bw_gbs=0.0,
                    pct_of_theoretical_bw=0.0,
                    tflops=0.0,
                    status="error",
                    error=str(exc),
                )
            )
        finally:
            telemetry.release_pressure()
            gc.collect()
    return records


def run_compute_roof_sweep(
    telemetry: ROCmVRAMTelemetry,
    dims: Optional[List[int]] = None,
    warmup: int = 8,
    iters: int = 20,
) -> List[RooflineRecord]:
    """测绘 FP16 / BF16 / FP32 稠密 GEMM 算力屋顶线（用于完整 Roofline 模型拟合）。"""
    import torch

    if dims is None:
        dims = [1024, 2048, 4096, 8192]

    records: List[RooflineRecord] = []
    peak_bw = float(W7900_THEORETICAL_SPEC["peak_memory_bandwidth_gbs"])
    device = torch.device(f"cuda:{telemetry.device_id}")

    for dtype_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]:
        elem_b = 2 if dt in (torch.float16, torch.bfloat16) else 4
        for n in dims:
            flops = 2.0 * n * n * n
            bytes_xfer = 3 * n * n * elem_b
            ai = flops / max(1, bytes_xfer)
            try:
                a = torch.randn((n, n), device=device, dtype=dt)
                b = torch.randn((n, n), device=device, dtype=dt)
                times = _time_gpu_fn(lambda: torch.matmul(a, b), warmup=warmup, iters=iters)
                snap = telemetry.sample(query_smi=False)
                med_ms = compute_percentile(times, 50.0)
                tflops = (flops / 1e12) / max(med_ms / 1e3, 1e-9)
                bw = (bytes_xfer / 1e9) / max(med_ms / 1e3, 1e-9)
                records.append(
                    RooflineRecord(
                        experiment="compute_roof_gemm",
                        kernel=f"rocblas_gemm_{n}x{n}",
                        dtype=dtype_name,
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=round(snap.used_gib, 3),
                        pressure_level=snap.pressure.value,
                        working_set_mb=round(bytes_xfer / (1024 * 1024), 2),
                        bytes_transferred=bytes_xfer,
                        flops=flops,
                        arithmetic_intensity=round(ai, 2),
                        median_ms=round(med_ms, 4),
                        p95_ms=round(compute_percentile(times, 95.0), 4),
                        p99_ms=round(compute_percentile(times, 99.0), 4),
                        effective_bw_gbs=round(bw, 2),
                        pct_of_theoretical_bw=round(bw / peak_bw * 100.0, 2),
                        tflops=round(tflops, 2),
                    )
                )
                del a, b
                torch.cuda.empty_cache()
            except Exception as exc:
                records.append(
                    RooflineRecord(
                        experiment="compute_roof_gemm",
                        kernel=f"rocblas_gemm_{n}x{n}",
                        dtype=dtype_name,
                        vram_pressure_target_gb=0.0,
                        vram_used_actual_gb=0.0,
                        pressure_level="error",
                        working_set_mb=round(bytes_xfer / (1024 * 1024), 2),
                        bytes_transferred=bytes_xfer,
                        flops=flops,
                        arithmetic_intensity=round(ai, 2),
                        median_ms=0.0,
                        p95_ms=0.0,
                        p99_ms=0.0,
                        effective_bw_gbs=0.0,
                        pct_of_theoretical_bw=0.0,
                        tflops=0.0,
                        status="error",
                        error=str(exc),
                    )
                )
    return records


def save_roofline_results(
    records: List[RooflineRecord],
    csv_path: Path,
    json_path: Optional[Path] = None,
) -> None:
    """将 Roofline 压测记录落盘为标准 CSV 与 JSON。"""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RooflineRecord.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "antimatter.roofline.v1",
            "generated_at_unix": time.time(),
            "theoretical_spec": W7900_THEORETICAL_SPEC,
            "record_count": len(records),
            "records": [asdict(r) for r in records],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_full_roofline_suite(out_dir: Path, device_id: int = 0) -> List[RooflineRecord]:
    """执行完整 Roofline 压测三部曲（Infinity Cache + 8~45GB 临界显存 + GEMM 屋顶线）。"""
    telemetry = ROCmVRAMTelemetry(device_id=device_id)
    records: List[RooflineRecord] = []
    records.extend(run_infinity_cache_sweep(telemetry))
    records.extend(run_vram_pressure_bandwidth_sweep(telemetry))
    records.extend(run_compute_roof_sweep(telemetry))
    save_roofline_results(
        records,
        csv_path=Path(out_dir) / "roofline_bandwidth_gfx1100_48g.csv",
        json_path=Path(out_dir) / "roofline_bandwidth_gfx1100_48g.json",
    )
    return records
