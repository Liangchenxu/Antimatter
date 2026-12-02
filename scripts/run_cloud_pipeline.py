"""一键全自动云端 W7900 压测与数据回传流水线（支持异步后台执行防网关超时）。

用法：
    python scripts/run_cloud_pipeline.py

特性：
- 耗时步骤在云端通过 nohup 后台执行并将退出码写入独立 `.rc` 文件，本地通过短心跳查询进度，
  彻底规避云端反代 / Azure Gateway 504 超时；
- 支持按步骤选择执行（`--steps probe roofline autotune fuzz pull plot package`），便于自动纠错重跑；
- 全部本地输出与缓存严格限制在 `G:\\Antimatter` 目录内，绝不写入 C 盘。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# 强制 matplotlib 等本地缓存留在仓库目录内，不触碰 C 盘
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))
os.environ.setdefault("TEMP", str(REPO_ROOT / ".tmp"))
os.environ.setdefault("TMP", str(REPO_ROOT / ".tmp"))

from scripts.remote_w7900 import W7900GatewayClient  # noqa: E402


REMOTE_ROOT = "/workspace/antimatter"

SYNC_GLOBS = [
    "pyproject.toml",
    "antimatter/**/*.py",
]

PULL_MAP = [
    (f"{REMOTE_ROOT}/results/hardware_fingerprint.json", REPO_ROOT / "results" / "hardware_fingerprint.json"),
    (f"{REMOTE_ROOT}/results/roofline_bandwidth_gfx1100_48g.csv", REPO_ROOT / "results" / "roofline_bandwidth_gfx1100_48g.csv"),
    (f"{REMOTE_ROOT}/results/roofline_bandwidth_gfx1100_48g.json", REPO_ROOT / "results" / "roofline_bandwidth_gfx1100_48g.json"),
    (f"{REMOTE_ROOT}/results/best_configs_gfx1100_48g.json", REPO_ROOT / "results" / "best_configs_gfx1100_48g.json"),
    (f"{REMOTE_ROOT}/results/autotune_bandwidth_gfx1100_48g.csv", REPO_ROOT / "results" / "autotune_bandwidth_gfx1100_48g.csv"),
    (f"{REMOTE_ROOT}/results/frontier_v020_gfx1100_48g.csv", REPO_ROOT / "results" / "frontier_v020_gfx1100_48g.csv"),
    (f"{REMOTE_ROOT}/results/best_configs_v020_gfx1100_48g.json", REPO_ROOT / "results" / "best_configs_v020_gfx1100_48g.json"),
    (f"{REMOTE_ROOT}/results/isa_profile_summary_gfx1100.json", REPO_ROOT / "results" / "isa_profile_summary_gfx1100.json"),
    (f"{REMOTE_ROOT}/results/transformer_e2e_46g_gfx1100.csv", REPO_ROOT / "results" / "transformer_e2e_46g_gfx1100.csv"),
    (f"{REMOTE_ROOT}/results/thermal_steady_state_gfx1100.csv", REPO_ROOT / "results" / "thermal_steady_state_gfx1100.csv"),
    (f"{REMOTE_ROOT}/results/extreme_v030_gfx1100_48g.csv", REPO_ROOT / "results" / "extreme_v030_gfx1100_48g.csv"),
    (f"{REMOTE_ROOT}/results/isa_v030_vs_v020_gfx1100.json", REPO_ROOT / "results" / "isa_v030_vs_v020_gfx1100.json"),
    (f"{REMOTE_ROOT}/corpus/edge_cases_gfx1100.jsonl", REPO_ROOT / "corpus" / "edge_cases_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/fuzz_all_cases_gfx1100.jsonl", REPO_ROOT / "corpus" / "fuzz_all_cases_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/fuzz_summary_gfx1100.json", REPO_ROOT / "corpus" / "fuzz_summary_gfx1100.json"),
    (f"{REMOTE_ROOT}/corpus/isa_profile_gfx1100.jsonl", REPO_ROOT / "corpus" / "isa_profile_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/edge_cases_v020_gfx1100.jsonl", REPO_ROOT / "corpus" / "edge_cases_v020_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/fuzz_all_cases_v020_gfx1100.jsonl", REPO_ROOT / "corpus" / "fuzz_all_cases_v020_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/fuzz_summary_v020_gfx1100.json", REPO_ROOT / "corpus" / "fuzz_summary_v020_gfx1100.json"),
    (f"{REMOTE_ROOT}/corpus/fuzz_v030_new_ops_gfx1100.jsonl", REPO_ROOT / "corpus" / "fuzz_v030_new_ops_gfx1100.jsonl"),
    (f"{REMOTE_ROOT}/corpus/fuzz_v030_summary_gfx1100.json", REPO_ROOT / "corpus" / "fuzz_v030_summary_gfx1100.json"),
]


def sync_code_to_cloud(client: W7900GatewayClient) -> int:
    """将本地源码树同步到云端 /workspace/antimatter。"""
    client.exec_cmd(
        f"mkdir -p {REMOTE_ROOT}/antimatter/kernels {REMOTE_ROOT}/antimatter/benchmarks "
        f"{REMOTE_ROOT}/antimatter/fuzz {REMOTE_ROOT}/antimatter/corpus "
        f"{REMOTE_ROOT}/antimatter/viz {REMOTE_ROOT}/results {REMOTE_ROOT}/corpus {REMOTE_ROOT}/logs"
    )
    uploaded = 0
    for pattern in SYNC_GLOBS:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if path.is_file():
                rel = path.relative_to(REPO_ROOT).as_posix()
                remote_path = f"{REMOTE_ROOT}/{rel}"
                client.upload_file(path, remote_path)
                uploaded += 1
                print(f"  [PUSH] {rel} -> {remote_path}", flush=True)
    return uploaded


def run_async_remote_step(
    client: W7900GatewayClient,
    job_name: str,
    cmd: str,
    max_wait_s: int = 2400,
    poll_interval_s: int = 8,
) -> None:
    """在云端通过 nohup 后台运行耗时步骤，短心跳监控直至完成，避免 HTTP 网关超时。"""
    log_path = f"{REMOTE_ROOT}/logs/{job_name}.log"
    rc_path = f"{REMOTE_ROOT}/logs/{job_name}.rc"
    sh_path = f"{REMOTE_ROOT}/logs/{job_name}.sh"

    script = (
        "#!/usr/bin/env bash\n"
        "set -o pipefail\n"
        f"cd {REMOTE_ROOT}\n"
        f"export PYTHONPATH={REMOTE_ROOT}\n"
        "export PYTHONUNBUFFERED=1\n"
        f"{cmd}\n"
        "RC=$?\n"
        f"echo $RC > {rc_path}\n"
        "exit $RC\n"
    )
    client.write_file(sh_path, script)
    launch = client.exec_cmd(
        f"rm -f {rc_path} {log_path} && chmod +x {sh_path} && "
        f"nohup bash {sh_path} > {log_path} 2>&1 < /dev/null & echo PID=$!",
        timeout=60,
    )
    print(f"\n=== [{job_name}] 已在云端启动: {(launch.get('stdout') or '').strip()} ===", flush=True)

    start_ts = time.time()
    last_tail = ""
    while True:
        time.sleep(poll_interval_s)
        elapsed = int(time.time() - start_ts)
        probe = client.exec_cmd(
            f"if [ -f {rc_path} ]; then echo DONE_RC=$(cat {rc_path}); else echo RUNNING; fi; "
            f"echo '---TAIL---'; tail -n 8 {log_path} 2>/dev/null || true",
            timeout=60,
        )
        out = probe.get("stdout") or ""
        parts = out.split("---TAIL---", 1)
        status_line = parts[0].strip()
        tail_txt = parts[1].strip() if len(parts) > 1 else ""

        if tail_txt and tail_txt != last_tail:
            print(f"  [{job_name} +{elapsed}s]\n{tail_txt}", flush=True)
            last_tail = tail_txt
        else:
            print(f"  [{job_name} +{elapsed}s] {status_line}", flush=True)

        if status_line.startswith("DONE_RC="):
            rc_str = status_line.split("=", 1)[1].strip()
            rc = int(rc_str) if rc_str.isdigit() else 1
            if rc != 0:
                full_log = client.exec_cmd(f"tail -n 80 {log_path} 2>/dev/null || true", timeout=60)
                print(full_log.get("stdout", ""), file=sys.stderr, flush=True)
                raise RuntimeError(f"云端步骤 [{job_name}] 失败，退出码={rc}")
            print(f"=== [{job_name}] 完成（耗时 {elapsed}s）===", flush=True)
            return

        if elapsed > max_wait_s:
            raise TimeoutError(f"云端步骤 [{job_name}] 超过最大等待时间 {max_wait_s}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Antimatter 云端 W7900 全自动跑数与回传流水线")
    parser.add_argument("--url", type=str, default=None, help="覆盖云端网关地址")
    parser.add_argument("--token", type=str, default=None, help="覆盖网关 Bearer Token")
    parser.add_argument("--cases-per-op", type=int, default=80, help="模块 B 每算子差分用例数")
    parser.add_argument("--python", type=str, default="python3", help="云端 Python 解释器路径")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["sync", "probe", "roofline", "autotune", "fuzz", "pull", "plot", "package"],
        help="指定要执行的步骤序列",
    )
    args = parser.parse_args()

    kwargs = {}
    if args.url:
        kwargs["base_url"] = args.url
    if args.token:
        kwargs["token"] = args.token
    client = W7900GatewayClient(**kwargs)
    steps: List[str] = list(args.steps)

    py = f"{args.python} -m antimatter"

    if "sync" in steps:
        print("[SYNC] 同步 Antimatter 源码至云端 /workspace/antimatter...", flush=True)
        n = sync_code_to_cloud(client)
        print(f"[OK] 共同步 {n} 个源码文件。", flush=True)

    if "probe" in steps:
        run_async_remote_step(
            client,
            "probe",
            f"{py} probe --out results/hardware_fingerprint.json",
            max_wait_s=180,
            poll_interval_s=4,
        )

    if "roofline" in steps:
        run_async_remote_step(
            client,
            "roofline",
            f"{py} roofline --out-dir results",
            max_wait_s=1200,
            poll_interval_s=8,
        )

    if "autotune" in steps:
        run_async_remote_step(
            client,
            "autotune",
            f"{py} autotune --out-dir results",
            max_wait_s=2400,
            poll_interval_s=10,
        )

    if "frontier" in steps:
        run_async_remote_step(
            client,
            "frontier_v020",
            f"{py} frontier --out-dir results",
            max_wait_s=2400,
            poll_interval_s=10,
        )

    if "isa" in steps:
        run_async_remote_step(
            client,
            "isa_profile",
            f"{py} isa-profile --corpus-dir corpus --results-dir results",
            max_wait_s=1800,
            poll_interval_s=8,
        )

    if "e2e" in steps:
        run_async_remote_step(
            client,
            "e2e_transformer",
            f"{py} e2e --out-dir results --thermal-seconds 35",
            max_wait_s=1800,
            poll_interval_s=10,
        )

    if "extreme" in steps:
        run_async_remote_step(
            client,
            "extreme_v030",
            f"{py} extreme-v030 --results-dir results --corpus-dir corpus",
            max_wait_s=2400,
            poll_interval_s=10,
        )

    if "fuzz" in steps:
        run_async_remote_step(
            client,
            "fuzz_v020",
            f"{py} fuzz --out-dir corpus --cases-per-op {args.cases_per_op} --seed 20261202 --tag v020",
            max_wait_s=1800,
            poll_interval_s=10,
        )

    if "pull" in steps:
        print("\n[PULL] 拉回全部真实压测产物至 G:\\Antimatter...", flush=True)
        for rpath, lpath in PULL_MAP:
            try:
                saved = client.pull_file(rpath, lpath)
                print(f"  [PULL] {rpath} -> {saved} ({saved.stat().st_size} bytes)", flush=True)
            except Exception as exc:
                print(f"  [WARN] 拉回 {rpath} 失败: {exc}", file=sys.stderr, flush=True)

    if "plot" in steps:
        print("\n[PLOT] 本地生成 300-DPI 科研图表...", flush=True)
        from antimatter.viz.plots import generate_all_plots

        plots = generate_all_plots(REPO_ROOT / "results", REPO_ROOT / "corpus")
        for p in plots:
            print(f"  [PLOT] {p}", flush=True)

    if "package" in steps:
        print("\n[PACKAGE] 打包 XERJ Corpus Hub 清单与 SHA-256...", flush=True)
        from antimatter.corpus.xerj_packager import build_xerj_manifest

        manifest = build_xerj_manifest(REPO_ROOT)
        print(
            f"[DONE] XERJ 清单生成完成：{manifest['corpus_id']}，共收录 {manifest['artifact_count']} 份真实产物。",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
