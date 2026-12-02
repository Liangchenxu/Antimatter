"""测试模块 B v0.2.0 差分模糊测试生成器、FP16/BF16/FP32 ULP 指标计算与 JSONL 语料输出。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from antimatter.fuzz.differential import (
    classify_verdict,
    compute_diff_metrics,
    run_differential_fuzz_campaign,
)
from antimatter.fuzz.generators import (
    FuzzCaseSpec,
    build_strided_host_array,
    generate_fuzz_corpus_plan,
    make_subnormal_array,
)


def test_subnormal_generator_produces_true_subnormals():
    rng = np.random.default_rng(7)
    arr16 = make_subnormal_array(rng, (128,), "fp16")
    assert arr16.dtype == np.float16
    assert np.all(arr16 != 0.0)
    assert np.all(np.abs(arr16) < np.finfo(np.float16).tiny)

    arr32 = make_subnormal_array(rng, (128,), "fp32")
    assert arr32.dtype == np.float32
    assert np.all(arr32 != 0.0)
    assert np.all(np.abs(arr32) < np.finfo(np.float32).tiny)

    arr_bf16 = make_subnormal_array(rng, (128,), "bf16")
    assert arr_bf16.dtype == np.float32
    assert np.all(arr_bf16 != 0.0)
    assert np.all(np.abs(arr_bf16) < np.finfo(np.float32).tiny)


def test_strided_host_array_preserves_values_with_poison_gaps():
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    view = build_strided_host_array(base, col_stride=3, row_stride=2)
    assert not view.flags["C_CONTIGUOUS"]
    assert np.array_equal(view, base)


def test_diff_metrics_and_verdict_classification_fp16_bf16_fp32():
    ref = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    dut_ok = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    m_ok = compute_diff_metrics(ref, dut_ok, "fp32")
    assert m_ok.max_ulp_diff == 0
    assert m_ok.nan_mismatch == 0

    # 验证 +0.0 与 -0.0 在 FP16 / BF16 / FP32 下 ULP 距离必须严格为 0
    for dt in ("fp16", "bf16", "fp32"):
        m_zero = compute_diff_metrics(
            np.array([0.0], dtype=np.float64),
            np.array([-0.0], dtype=np.float16 if dt == "fp16" else np.float32),
            dt,
        )
        assert m_zero.max_ulp_diff == 0

    spec = FuzzCaseSpec(
        case_id="t1",
        operator="rmsnorm",
        direction="fwd",
        category="subnormal_float",
        seed=1,
        dtype="fp32",
        shape=(1, 3),
        strides_desc="contiguous",
        params={},
    )
    assert classify_verdict(spec, m_ok) == "PASS"

    dut_drift = np.array([1.0, 2.5, 3.0], dtype=np.float32)
    m_drift = compute_diff_metrics(ref, dut_drift, "fp32")
    assert classify_verdict(spec, m_drift) == "SUBNORMAL_FTZ_DRIFT"

    dut_nan = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    m_nan = compute_diff_metrics(ref, dut_nan, "fp32")
    assert m_nan.nan_mismatch == 1
    assert classify_verdict(spec, m_nan) == "NUMERICAL_INSTABILITY"


def test_cpu_selftest_v020_fuzz_campaign_and_jsonl(tmp_path: Path):
    plan = generate_fuzz_corpus_plan(cases_per_operator=4, base_seed=99, include_v020=True)
    # 覆盖全部 13 个目标（8 前向 + 5 反向）
    targets = {(c.operator, c.direction) for c in plan}
    assert len(targets) == 13
    summary = run_differential_fuzz_campaign(
        out_dir=tmp_path,
        cases_per_operator=4,
        base_seed=99,
        use_gpu_triton=False,
        tag="v020",
    )
    assert summary["total_cases"] == len(plan)
    assert summary["verdict_counts"].get("RUNTIME_ERROR", 0) == 0
    all_lines = (tmp_path / "fuzz_all_cases_v020_gfx1100.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(all_lines) == len(plan)
    first = json.loads(all_lines[0])
    assert first["schema_version"] == "antimatter.fuzz_edge_case.v2"
