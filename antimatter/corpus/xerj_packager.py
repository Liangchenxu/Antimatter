"""XERJ Corpus Hub 标准语料清单与 SHA-256 完整性封装器。

对齐 Liangchenxu 在 XERJ Corpus Hub (`https://hub.xerj.org/contributors/Liangchenxu`) 的
工程收录标准：
- 语料标识：`CORPUS LIANGCHENXU--ANTIMATTER`
- 完整记录硬件指纹、ROCm/Triton 版本、调优配置表、压测 CSV、Wave32 差分 Edge-Case JSONL、
  每个文件的字节数与 SHA-256 摘要，以及一键复现指令；
- 提供离线完整性校验函数 `verify_xerj_manifest`，确保提交前零损坏、零缺失。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from antimatter import __version__

TEXT_ARTIFACT_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".txt", ".md"})


def normalize_text_file_lf(path: Path) -> bool:
    """将文本产物的换行符原地规范化为 LF (\\n)，返回是否发生修改。"""
    if path.suffix.lower() not in TEXT_ARTIFACT_SUFFIXES:
        return False
    raw = path.read_bytes()
    if b"\r\n" not in raw and b"\r" not in raw:
        return False
    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    path.write_bytes(normalized)
    return True


def compute_canonical_size_and_sha256(path: Path) -> Tuple[int, str]:
    """计算跨平台一致的字节体积与 SHA-256 摘要（文本产物统一按 LF 字节流计算）。"""
    h = hashlib.sha256()
    if path.suffix.lower() in TEXT_ARTIFACT_SUFFIXES:
        normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        h.update(normalized)
        return len(normalized), h.hexdigest()

    total_size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            total_size += len(chunk)
            h.update(chunk)
    return total_size, h.hexdigest()


def compute_sha256(path: Path) -> str:
    """计算跨平台一致的文件 SHA-256 十六进制摘要。"""
    _, digest = compute_canonical_size_and_sha256(path)
    return digest


def build_xerj_manifest(
    repo_root: Path,
    results_dir: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
    hardware_fingerprint_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """扫描 `results/` 与 `corpus/` 下全部实测产物，生成 XERJ 规范元数据清单。"""
    repo_root = Path(repo_root).resolve()
    results_dir = Path(results_dir) if results_dir else repo_root / "results"
    corpus_dir = Path(corpus_dir) if corpus_dir else repo_root / "corpus"
    out_path = Path(out_path) if out_path else corpus_dir / "xerj_manifest.json"

    hw_summary: Dict[str, Any] = {}
    fp_path = hardware_fingerprint_path or (results_dir / "hardware_fingerprint.json")
    if fp_path.exists():
        try:
            raw_fp = json.loads(fp_path.read_text(encoding="utf-8"))
            hw_summary = {
                "gpu": raw_fp.get("gpu"),
                "triton": raw_fp.get("triton"),
                "rocm_version": (raw_fp.get("rocm") or {}).get("version_file"),
                "software": raw_fp.get("software"),
            }
        except Exception:
            hw_summary = {"parse_error": f"无法解析 {fp_path.name}"}

    artifacts: List[Dict[str, Any]] = []
    for base_label, folder in (("results", results_dir), ("corpus", corpus_dir)):
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            if p.name in (".gitkeep", out_path.name):
                continue
            normalize_text_file_lf(p)
            rel = p.resolve().relative_to(repo_root).as_posix()
            canonical_size, canonical_sha = compute_canonical_size_and_sha256(p)
            entry: Dict[str, Any] = {
                "group": base_label,
                "path": rel,
                "size_bytes": canonical_size,
                "sha256": canonical_sha,
            }
            if p.suffix == ".jsonl":
                with p.open("r", encoding="utf-8") as f:
                    entry["line_count"] = sum(1 for line in f if line.strip())
            artifacts.append(entry)

    manifest: Dict[str, Any] = {
        "schema_version": "xerj.corpus.manifest.v1",
        "corpus_id": "CORPUS LIANGCHENXU--ANTIMATTER",
        "project": {
            "name": "Antimatter",
            "package": "antimatter-rocm",
            "version": __version__,
            "contributor": "Liangchenxu",
            "contributor_url": "https://hub.xerj.org/contributors/Liangchenxu",
            "repository": "https://github.com/Liangchenxu/Antimatter",
            "license": "MIT",
        },
        "target_hardware": {
            "gpu_model": "AMD Radeon PRO W7900",
            "vram_gb": 48,
            "arch": "gfx1100",
            "wavefront": "Wave32",
            "probed_fingerprint": hw_summary,
        },
        "generated_at_unix": time.time(),
        "reproducibility": {
            "probe_cmd": "antimatter probe --out results/hardware_fingerprint.json",
            "roofline_cmd": "antimatter roofline --out-dir results",
            "autotune_cmd": "antimatter autotune --out-dir results",
            "frontier_cmd": "antimatter frontier --out-dir results",
            "isa_profile_cmd": "antimatter isa-profile --corpus-dir corpus --results-dir results",
            "e2e_cmd": "antimatter e2e --out-dir results --thermal-seconds 35",
            "extreme_v030_cmd": "antimatter extreme-v030 --results-dir results --corpus-dir corpus",
            "fuzz_cmd": "antimatter fuzz --out-dir corpus --cases-per-op 210 --seed 20261202 --tag v020",
            "plot_cmd": "antimatter plot --results-dir results --corpus-dir corpus",
            "verify_cmd": "antimatter verify --repo-root .",
        },
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def verify_xerj_manifest(
    repo_root: Path,
    manifest_path: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    """逐项核验 XERJ 清单中每个文件的存在性、体积与 SHA-256 摘要。"""
    repo_root = Path(repo_root).resolve()
    manifest_path = Path(manifest_path) if manifest_path else repo_root / "corpus" / "xerj_manifest.json"
    if not manifest_path.exists():
        return False, [f"清单文件不存在: {manifest_path}"]

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    for item in data.get("artifacts", []):
        rel = item["path"]
        fp = repo_root / rel
        if not fp.exists():
            errors.append(f"缺失文件: {rel}")
            continue
        actual_size, actual_sha = compute_canonical_size_and_sha256(fp)
        if actual_size != item["size_bytes"]:
            errors.append(f"体积不匹配 {rel}: 期望 {item['size_bytes']}, 实际 {actual_size}")
        if actual_sha != item["sha256"]:
            errors.append(f"SHA-256 校验失败 {rel}")

    return len(errors) == 0, errors
