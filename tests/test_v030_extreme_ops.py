"""测试 v0.3.0 极限算子参考实现、自适应 Split-K 路由与新绘图函数健壮性。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from antimatter.kernels.chunked_lm_head_ce import chunked_lm_head_ce_reference_numpy
from antimatter.kernels.cross_entropy import cross_entropy_reference_numpy
from antimatter.kernels.fused_residual_rmsnorm import fused_residual_rmsnorm_reference_numpy
from antimatter.kernels.gqa_flash_decode import choose_optimal_splits
from antimatter.kernels.rmsnorm import rmsnorm_reference_numpy
from antimatter.viz.plots import (
    plot_v030_gqa_and_flashv3_leap,
    plot_v030_lmhead_and_hipgraph,
)


def test_choose_optimal_splits_scales_with_batch():
    s_b1 = choose_optimal_splits(batch_size=1, num_kv_heads=8, ctx_len=1048576, page_size=16)
    s_b8 = choose_optimal_splits(batch_size=8, num_kv_heads=8, ctx_len=131072, page_size=16)
    s_b20 = choose_optimal_splits(batch_size=20, num_kv_heads=8, ctx_len=1048576, page_size=16)
    assert s_b1 >= 32
    assert 4 <= s_b8 <= 8
    assert 2 <= s_b20 <= 4


def test_fused_residual_rmsnorm_matches_decomposed_fp64():
    rng = np.random.default_rng(301)
    x = rng.normal(size=(5, 65))
    res = rng.normal(size=(5, 65))
    w = rng.normal(1.0, 0.2, size=(65,))
    y_fused, res_out = fused_residual_rmsnorm_reference_numpy(x, res, w, eps=1e-6)
    res_expected = x + res
    y_expected = rmsnorm_reference_numpy(res_expected, w, eps=1e-6)
    assert np.allclose(res_out, res_expected, atol=1e-12)
    assert np.allclose(y_fused, y_expected, atol=1e-12)


def test_chunked_lm_head_ce_matches_materialized_fp64():
    rng = np.random.default_rng(302)
    h = rng.normal(size=(7, 32))
    w = rng.normal(size=(129, 32))
    t = np.array([0, -100, 17, 64, 128, 3, 99], dtype=np.int64)
    loss_chunked = chunked_lm_head_ce_reference_numpy(h, w, t, ignore_index=-100)
    loss_direct, _ = cross_entropy_reference_numpy(h @ w.T, t, ignore_index=-100)
    assert np.allclose(loss_chunked, loss_direct, atol=1e-12)


def test_v030_plot_missing_files(tmp_path: Path):
    assert plot_v030_gqa_and_flashv3_leap(tmp_path / "m.csv", tmp_path / "f9.png") is None
    assert plot_v030_lmhead_and_hipgraph(tmp_path / "m.csv", tmp_path / "f10.png") is None
