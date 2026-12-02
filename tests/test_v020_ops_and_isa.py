"""测试 v0.2.0 新增算子（SwiGLU / 152K Online CE / INT8 PagedAttn）、Backward 有限差分与 AMDGCN ISA 解析器。"""

from __future__ import annotations

import numpy as np

from antimatter.isa_profiler import parse_amdgcn_isa
from antimatter.kernels.cross_entropy import (
    cross_entropy_backward_reference_numpy,
    cross_entropy_reference_numpy,
)
from antimatter.kernels.int8_paged_attention import (
    int8_paged_attention_reference_numpy,
    int8_paged_bytes_transferred,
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
    swiglu_bytes_transferred,
    swiglu_reference_numpy,
)


def test_swiglu_fwd_and_bwd_finite_difference():
    rng = np.random.default_rng(202)
    g = rng.normal(size=(4, 31))
    u = rng.normal(size=(4, 31))
    dy = rng.normal(size=(4, 31))
    dg, du = swiglu_backward_reference_numpy(dy, g, u)
    h = 1e-6
    gp, gm = g.copy(), g.copy()
    gp[2, 7] += h
    gm[2, 7] -= h
    num_dg = np.sum(dy * (swiglu_reference_numpy(gp, u) - swiglu_reference_numpy(gm, u))) / (2 * h)
    assert abs(num_dg - dg[2, 7]) < 1e-6

    up, um = u.copy(), u.copy()
    up[2, 7] += h
    um[2, 7] -= h
    num_du = np.sum(dy * (swiglu_reference_numpy(g, up) - swiglu_reference_numpy(g, um))) / (2 * h)
    assert abs(num_du - du[2, 7]) < 1e-6
    assert swiglu_bytes_transferred((32768, 14336), 2) == 3 * 32768 * 14336 * 2


def test_online_cross_entropy_fwd_bwd_and_ignore_index():
    rng = np.random.default_rng(203)
    logits = rng.normal(size=(5, 65))
    targets = np.array([0, -100, 33, 64, 17], dtype=np.int64)
    dloss = np.array([1.0, 2.0, -0.5, 0.25, 0.8], dtype=np.float64)
    losses, _ = cross_entropy_reference_numpy(logits, targets, ignore_index=-100)
    assert losses[1] == 0.0
    grad = cross_entropy_backward_reference_numpy(logits, targets, dloss, ignore_index=-100)
    assert np.all(grad[1] == 0.0)
    # 梯度沿词表和恒为 0
    assert np.allclose(np.sum(grad, axis=-1), 0.0, atol=1e-12)

    h = 1e-6
    lp, lm = logits.copy(), logits.copy()
    lp[2, 11] += h
    lm[2, 11] -= h
    num_g = np.sum(
        dloss
        * (
            cross_entropy_reference_numpy(lp, targets)[0]
            - cross_entropy_reference_numpy(lm, targets)[0]
        )
    ) / (2 * h)
    assert abs(num_g - grad[2, 11]) < 1e-6


def test_rmsnorm_rope_softmax_backward_identities():
    rng = np.random.default_rng(204)
    x = rng.normal(size=(3, 37))
    w = rng.normal(size=(37,))
    dy = rng.normal(size=(3, 37))
    dx, dw = rmsnorm_backward_reference_numpy(dy, x, w)
    h = 1e-6
    xp, xm = x.copy(), x.copy()
    xp[1, 9] += h
    xm[1, 9] -= h
    num_dx = np.sum(dy * (rmsnorm_reference_numpy(xp, w) - rmsnorm_reference_numpy(xm, w))) / (2 * h)
    assert abs(num_dx - dx[1, 9]) < 1e-6
    assert dw.shape == w.shape

    cos, sin = build_rope_cache_numpy(13, 30)
    xr = rng.normal(size=(2, 13, 3, 30))
    yr = rope_reference_numpy(xr, cos, sin)
    assert np.allclose(rope_backward_reference_numpy(yr, cos, sin), xr, atol=1e-12)

    y_sm = softmax_reference_numpy(x)
    dx_sm = softmax_backward_reference_numpy(dy, y_sm)
    assert np.allclose(np.sum(dx_sm, axis=-1), 0.0, atol=1e-12)


def test_int8_paged_quantization_and_reference():
    rng = np.random.default_rng(205)
    B, H_Q, H_KV, ctx, D, page_size = 2, 4, 2, 37, 32, 16
    pages = (ctx + page_size - 1) // page_size
    total_blk = B * pages + 1
    q = rng.normal(size=(B, H_Q, D))
    k_f = rng.normal(size=(total_blk, H_KV, page_size, D))
    v_f = rng.normal(size=(total_blk, H_KV, page_size, D))
    k_q, k_s = quantize_kv_int8_numpy(k_f)
    v_q, v_s = quantize_kv_int8_numpy(v_f)
    assert k_q.dtype == np.int8 and np.max(np.abs(k_q)) <= 127
    bt = rng.permutation(total_blk)[: B * pages].astype(np.int32).reshape(B, pages)
    lens = np.array([ctx, ctx - 5], dtype=np.int32)
    out = int8_paged_attention_reference_numpy(q, k_q, v_q, k_s, v_s, bt, lens)
    assert out.shape == (B, H_Q, D) and np.all(np.isfinite(out))
    assert int8_paged_bytes_transferred(16, 32, 8, 1048576, 128) > 0


def test_amdgcn_isa_parser():
    fake_asm = """
    .text
    _flash_kernel:
        global_load_b128 v[0:3], v[4:5], off
        s_waitcnt vmcnt(0)
        ds_write_b128 v0, v[0:3]
        ds_read_b128 v[8:11], v0
        v_wmma_f32_16x16x16_f16 v[32:39], v[0:7], v[8:15], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[16:23], v[8:15], v[40:47]
        scratch_store_b32 off, v12, s32 offset:16
        scratch_load_b32 v12, off, s32 offset:16
        s_endpgm
    .rodata
    .amdhsa_kernel _flash_kernel
        .amdhsa_next_free_vgpr 96
        .amdhsa_next_free_sgpr 48
        .amdhsa_group_segment_fixed_size 16384
        .amdhsa_private_segment_fixed_size 64
        .amdhsa_wavefront_size32 1
    .end_amdhsa_kernel
    """
    feat = parse_amdgcn_isa(fake_asm, num_warps=4)
    assert feat.vgpr_count == 96
    assert feat.sgpr_count == 48
    assert feat.lds_bytes == 16384
    assert feat.scratch_bytes == 64
    assert feat.spill_load_insns == 1
    assert feat.spill_store_insns == 1
    assert feat.total_spill_insns == 2
    assert feat.wmma_insns == 2
    assert feat.ds_lds_insns == 2
    assert feat.global_mem_insns == 1
    assert feat.wavefront_size == 32
    assert feat.wmma_ratio_pct > 20.0
    assert feat.theoretical_waves_per_simd == 8  # min(1536/96=16, (65536/16384)*4/2=8)
    assert feat.occupancy_limiter == "lds"
