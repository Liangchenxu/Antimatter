"""验证 v0.2.0 全部绘图函数对缺失数据与最小合成数据的健壮性（严禁污染真实 results/）。"""

from __future__ import annotations

import json
from pathlib import Path

from antimatter.viz.plots import (
    plot_frontier_1m_and_152k,
    plot_fuzz_v020_heatmap,
    plot_isa_spill_and_wmma,
    plot_transformer_e2e_46g,
)


def test_v020_plot_functions_handle_missing_files(tmp_path: Path):
    assert plot_isa_spill_and_wmma(tmp_path / "missing.jsonl", tmp_path / "f5.png") is None
    assert plot_frontier_1m_and_152k(tmp_path / "missing.csv", tmp_path / "f6.png") is None
    assert plot_transformer_e2e_46g(tmp_path / "missing.csv", tmp_path / "m2.csv", tmp_path / "f7.png") is None
    assert plot_fuzz_v020_heatmap(tmp_path / "missing.json", tmp_path / "f8.png") is None


def test_isa_and_fuzz_v020_plot_smoke(tmp_path: Path):
    # 在临时目录用最小样例验证 matplotlib 渲染管线零异常
    isa_jsonl = tmp_path / "isa.jsonl"
    rec = {
        "operator": "flash_attention",
        "config_id": "BM64_BN32_W4_S1_WPE2",
        "status": "ok",
        "effective_tflops": 52.0,
        "isa": {"vgpr_count": 96, "total_spill_insns": 8, "scratch_bytes": 36, "wmma_ratio_pct": 18.5, "lds_bytes": 16384},
    }
    isa_jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    p5 = plot_isa_spill_and_wmma(isa_jsonl, tmp_path / "f5.png")
    assert p5 is not None and p5.exists() and p5.stat().st_size > 1000

    fz_json = tmp_path / "fz.json"
    fz_json.write_text(
        json.dumps(
            {
                "total_cases": 10,
                "by_target": {"rmsnorm:fwd": {"PASS": 10}},
                "worst_ulp_matrix": {"rmsnorm:fwd": {"fp16": 2, "bf16": 1, "fp32": 0}},
            }
        ),
        encoding="utf-8",
    )
    p8 = plot_fuzz_v020_heatmap(fz_json, tmp_path / "f8.png")
    assert p8 is not None and p8.exists() and p8.stat().st_size > 1000
