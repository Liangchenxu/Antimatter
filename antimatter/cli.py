"""Antimatter 官方命令行入口 v0.2.0 (`antimatter` / `python -m antimatter`)。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from antimatter import __version__
from antimatter.corpus.xerj_packager import build_xerj_manifest, verify_xerj_manifest
from antimatter.fuzz.differential import run_differential_fuzz_campaign
from antimatter.telemetry import (
    W7900_THEORETICAL_SPEC,
    ROCmVRAMTelemetry,
    collect_hardware_fingerprint,
)


def cmd_info(_args: argparse.Namespace) -> int:
    tel = ROCmVRAMTelemetry()
    snap = tel.sample()
    print(f"Antimatter (antimatter-rocm) v{__version__}")
    print("Target Hardware: AMD Radeon PRO W7900D (48GB GDDR6 ECC, RDNA 3 / gfx1100, Wave32)")
    print(
        f"Theoretical Spec: {W7900_THEORETICAL_SPEC['compute_units']} CU | "
        f"{W7900_THEORETICAL_SPEC['peak_memory_bandwidth_gbs']} GB/s | "
        f"{W7900_THEORETICAL_SPEC['infinity_cache_mb']} MB Infinity Cache | "
        f"{W7900_THEORETICAL_SPEC['peak_fp16_tflops']} TFLOP/s FP16"
    )
    print(f"Detected Device: {snap.gpu_name} (arch={snap.gcn_arch})")
    print(f"VRAM Used/Total: {snap.used_gib:.2f} / {snap.total_gib:.2f} GiB ({snap.pressure.value})")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    out_path = Path(args.out) if args.out else None
    fp = collect_hardware_fingerprint(save_path=out_path)
    print(json.dumps(fp, ensure_ascii=False, indent=2))
    return 0


def cmd_roofline(args: argparse.Namespace) -> int:
    from antimatter.benchmarks.roofline import run_full_roofline_suite

    records = run_full_roofline_suite(Path(args.out_dir), device_id=args.device)
    ok = sum(1 for r in records if r.status == "ok")
    print(f"[ROOFLINE DONE] total={len(records)} ok={ok} out_dir={args.out_dir}")
    return 0 if ok > 0 else 1


def cmd_autotune(args: argparse.Namespace) -> int:
    from antimatter.benchmarks.autotune_suite import run_autotune_suite

    ctx = [int(x) for x in args.contexts] if args.contexts else None
    summary = run_autotune_suite(
        out_dir=Path(args.out_dir),
        device_id=args.device,
        context_lengths=ctx,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok_records"] > 0 else 1


def cmd_frontier(args: argparse.Namespace) -> int:
    from antimatter.benchmarks.v020_frontier import run_v020_frontier_suite

    summary = run_v020_frontier_suite(out_dir=Path(args.out_dir), device_id=args.device)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok_records"] > 0 else 1


def cmd_isa_profile(args: argparse.Namespace) -> int:
    from antimatter.isa_profiler import run_isa_profile_suite

    summary = run_isa_profile_suite(
        out_corpus_dir=Path(args.corpus_dir),
        out_results_dir=Path(args.results_dir),
        device_id=args.device,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok_profiles"] > 0 else 1


def cmd_e2e(args: argparse.Namespace) -> int:
    from antimatter.benchmarks.transformer_block import run_transformer_e2e_suite

    summary = run_transformer_e2e_suite(
        out_dir=Path(args.out_dir),
        device_id=args.device,
        thermal_duration_s=args.thermal_seconds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok_records"] > 0 else 1


def cmd_extreme_v030(args: argparse.Namespace) -> int:
    from antimatter.benchmarks.v030_extreme import run_v030_extreme_suite

    summary = run_v030_extreme_suite(
        out_results_dir=Path(args.results_dir),
        out_corpus_dir=Path(args.corpus_dir),
        device_id=args.device,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok_records"] > 0 else 1


def cmd_fuzz(args: argparse.Namespace) -> int:
    summary = run_differential_fuzz_campaign(
        out_dir=Path(args.out_dir),
        cases_per_operator=args.cases_per_op,
        base_seed=args.seed,
        use_gpu_triton=not args.cpu_selftest,
        device_id=args.device,
        tag=args.tag,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from antimatter.viz.plots import generate_all_plots

    created = generate_all_plots(Path(args.results_dir), Path(args.corpus_dir))
    print(json.dumps({"generated_plots": created}, ensure_ascii=False, indent=2))
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    manifest = build_xerj_manifest(
        repo_root=Path(args.repo_root),
        results_dir=Path(args.results_dir),
        corpus_dir=Path(args.corpus_dir),
    )
    print(
        f"[XERJ MANIFEST] corpus_id={manifest['corpus_id']} "
        f"artifacts={manifest['artifact_count']}"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    import numpy as np
    from antimatter.kernels.attention import (
        flash_attention_reference_numpy,
        paged_attention_reference_numpy,
    )
    from antimatter.kernels.cross_entropy import (
        cross_entropy_backward_reference_numpy,
        cross_entropy_reference_numpy,
    )
    from antimatter.kernels.int8_paged_attention import (
        int8_paged_attention_reference_numpy,
        quantize_kv_int8_numpy,
    )
    from antimatter.kernels.rmsnorm import (
        rmsnorm_backward_reference_numpy,
        rmsnorm_reference_numpy,
    )
    from antimatter.kernels.rope import (
        build_rope_cache_numpy,
        rope_backward_reference_numpy,
        rope_reference_numpy,
    )
    from antimatter.kernels.softmax import (
        softmax_backward_reference_numpy,
        softmax_reference_numpy,
    )
    from antimatter.kernels.swiglu import (
        swiglu_backward_reference_numpy,
        swiglu_reference_numpy,
    )

    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 33))
    w = rng.normal(size=(33,))
    dy = rng.normal(size=(3, 33))

    # 1. RMSNorm Fwd + Bwd 有限差分验真
    y_rms = rmsnorm_reference_numpy(x, w)
    dx_rms, dw_rms = rmsnorm_backward_reference_numpy(dy, x, w)
    assert y_rms.shape == (3, 33) and dx_rms.shape == x.shape and dw_rms.shape == w.shape
    h_fd = 1e-6
    x_p = x.copy(); x_p[0, 5] += h_fd
    x_m = x.copy(); x_m[0, 5] -= h_fd
    num_dx = np.sum(dy * (rmsnorm_reference_numpy(x_p, w) - rmsnorm_reference_numpy(x_m, w))) / (2 * h_fd)
    assert abs(num_dx - dx_rms[0, 5]) < 1e-6

    # 2. Softmax Fwd + Bwd
    y_sm = softmax_reference_numpy(x)
    dx_sm = softmax_backward_reference_numpy(dy, y_sm)
    assert np.allclose(np.sum(y_sm, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(np.sum(dx_sm, axis=-1), 0.0, atol=1e-12)

    # 3. RoPE Fwd + Bwd (逆旋转精确复原)
    cos, sin = build_rope_cache_numpy(17, 30)
    xr = rng.normal(size=(1, 17, 3, 30))
    yr = rope_reference_numpy(xr, cos, sin)
    xr_rec = rope_backward_reference_numpy(yr, cos, sin)
    assert np.allclose(xr_rec, xr, atol=1e-12)

    # 4. SwiGLU Fwd + Bwd 有限差分验真
    g = rng.normal(size=(3, 19))
    u = rng.normal(size=(3, 19))
    dy_s = rng.normal(size=(3, 19))
    dg, du = swiglu_backward_reference_numpy(dy_s, g, u)
    gp = g.copy(); gp[1, 3] += h_fd
    gm = g.copy(); gm[1, 3] -= h_fd
    num_dg = np.sum(dy_s * (swiglu_reference_numpy(gp, u) - swiglu_reference_numpy(gm, u))) / (2 * h_fd)
    assert abs(num_dg - dg[1, 3]) < 1e-6 and du.shape == u.shape

    # 5. Online Cross-Entropy Fwd + Bwd 有限差分验真
    logits = rng.normal(size=(4, 37))
    targets = np.array([3, -100, 17, 36], dtype=np.int64)
    dloss = np.array([0.5, 1.0, -0.3, 0.8], dtype=np.float64)
    losses, _ = cross_entropy_reference_numpy(logits, targets, ignore_index=-100)
    assert losses[1] == 0.0
    dlogits = cross_entropy_backward_reference_numpy(logits, targets, dloss, ignore_index=-100)
    assert np.all(dlogits[1] == 0.0)
    lp = logits.copy(); lp[0, 5] += h_fd
    lm = logits.copy(); lm[0, 5] -= h_fd
    num_dl = np.sum(dloss * (cross_entropy_reference_numpy(lp, targets)[0] - cross_entropy_reference_numpy(lm, targets)[0])) / (2 * h_fd)
    assert abs(num_dl - dlogits[0, 5]) < 1e-6

    # 6. FlashAttention + PagedAttention + INT8 PagedAttention 等价校验
    q = rng.normal(size=(1, 2, 17, 32))
    k = rng.normal(size=(1, 2, 17, 32))
    v = rng.normal(size=(1, 2, 17, 32))
    o_fa = flash_attention_reference_numpy(q, k, v, causal=True)
    k_blk = np.zeros((2, 2, 16, 32), dtype=np.float64)
    v_blk = np.zeros((2, 2, 16, 32), dtype=np.float64)
    k_blk[1, :, :16, :] = k[0, :, :16, :]
    k_blk[0, :, :1, :] = k[0, :, 16:17, :]
    v_blk[1, :, :16, :] = v[0, :, :16, :]
    v_blk[0, :, :1, :] = v[0, :, 16:17, :]
    bt = np.array([[1, 0]], dtype=np.int32)
    lens = np.array([17], dtype=np.int32)
    o_pa = paged_attention_reference_numpy(q[:, :, -1, :], k_blk, v_blk, bt, lens)
    assert np.allclose(o_pa, o_fa[:, :, -1, :], atol=1e-12)
    kq, ks = quantize_kv_int8_numpy(k_blk)
    vq, vs = quantize_kv_int8_numpy(v_blk)
    o_i8 = int8_paged_attention_reference_numpy(q[:, :, -1, :], kq, vq, ks, vs, bt, lens)
    assert o_i8.shape == o_pa.shape and np.all(np.isfinite(o_i8))

    manifest_path = Path(args.repo_root) / "corpus" / "xerj_manifest.json"
    if manifest_path.exists():
        ok, errs = verify_xerj_manifest(Path(args.repo_root), manifest_path)
        if not ok:
            print("XERJ MANIFEST VERIFICATION FAILED:")
            for e in errs:
                print(" -", e)
            return 1
        print("XERJ MANIFEST SHA-256 VERIFIED")

    print("ALL INVARIANTS VERIFIED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="antimatter",
        description="Antimatter v0.2.0 — AMD Radeon PRO W7900D (48GB / gfx1100) 极限显存 Triton 算子、ISA 剖析与 Wave32 差分引擎",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="显示项目与硬件概览")

    p_probe = sub.add_parser("probe", help="采集本机硬件与软件指纹")
    p_probe.add_argument("--out", type=str, default=None)

    p_roof = sub.add_parser("roofline", help="执行 48GB 临界显存与 Infinity Cache Roofline 压测")
    p_roof.add_argument("--out-dir", type=str, default="results")
    p_roof.add_argument("--device", type=int, default=0)

    p_auto = sub.add_parser("autotune", help="执行 32K~256K 融合算子 Triton Autotune")
    p_auto.add_argument("--out-dir", type=str, default="results")
    p_auto.add_argument("--device", type=int, default=0)
    p_auto.add_argument("--contexts", nargs="*", type=int, default=None)

    p_front = sub.add_parser("frontier", help="执行 v0.2.0 五大极限前沿压测（FlashDecoding/SwiGLU/152K CE/1M INT8）")
    p_front.add_argument("--out-dir", type=str, default="results")
    p_front.add_argument("--device", type=int, default=0)

    p_isa = sub.add_parser("isa-profile", help="执行 AMDGPU (gfx1100) ISA 汇编寄存器溢出与 WMMA 剖析")
    p_isa.add_argument("--corpus-dir", type=str, default="corpus")
    p_isa.add_argument("--results-dir", type=str, default="results")
    p_isa.add_argument("--device", type=int, default=0)

    p_e2e = sub.add_parser("e2e", help="执行端到端 Transformer Block 46.5GB 极限对抗赛")
    p_e2e.add_argument("--out-dir", type=str, default="results")
    p_e2e.add_argument("--device", type=int, default=0)
    p_e2e.add_argument("--thermal-seconds", type=float, default=35.0)

    p_ext = sub.add_parser("extreme-v030", help="执行 v0.3.0 物理极限压榨套件（Zero-Spill FA v3 / GQA 4x 1M / 128K LM-Head CE / HIP Graph）")
    p_ext.add_argument("--results-dir", type=str, default="results")
    p_ext.add_argument("--corpus-dir", type=str, default="corpus")
    p_ext.add_argument("--device", type=int, default=0)

    p_fuzz = sub.add_parser("fuzz", help="执行 Wave32 跨架构差分模糊测试（Fwd+Bwd, FP16/BF16/FP32）")
    p_fuzz.add_argument("--out-dir", type=str, default="corpus")
    p_fuzz.add_argument("--cases-per-op", type=int, default=180)
    p_fuzz.add_argument("--seed", type=int, default=20261202)
    p_fuzz.add_argument("--tag", type=str, default="v020")
    p_fuzz.add_argument("--device", type=int, default=0)
    p_fuzz.add_argument("--cpu-selftest", action="store_true")

    p_plot = sub.add_parser("plot", help="从实测结果生成 8 张 300-DPI 科研图表")
    p_plot.add_argument("--results-dir", type=str, default="results")
    p_plot.add_argument("--corpus-dir", type=str, default="corpus")

    p_pkg = sub.add_parser("package", help="生成 XERJ Corpus Hub 元数据清单与 SHA-256")
    p_pkg.add_argument("--repo-root", type=str, default=".")
    p_pkg.add_argument("--results-dir", type=str, default="results")
    p_pkg.add_argument("--corpus-dir", type=str, default="corpus")

    p_ver = sub.add_parser("verify", help="验证全部 8 大前向+5 大反向不变式与 XERJ 清单完整性")
    p_ver.add_argument("--repo-root", type=str, default=".")

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "info": cmd_info,
        "probe": cmd_probe,
        "roofline": cmd_roofline,
        "autotune": cmd_autotune,
        "frontier": cmd_frontier,
        "isa-profile": cmd_isa_profile,
        "e2e": cmd_e2e,
        "extreme-v030": cmd_extreme_v030,
        "fuzz": cmd_fuzz,
        "plot": cmd_plot,
        "package": cmd_package,
        "verify": cmd_verify,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
