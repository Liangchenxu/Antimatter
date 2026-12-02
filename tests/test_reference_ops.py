"""测试五大融合算子的高精度 FP64 参考实现与数学不变式（零 skip，CPU 可全绿运行）。"""

from __future__ import annotations

import numpy as np

from antimatter.kernels.attention import (
    flash_attention_flops,
    flash_attention_reference_numpy,
    paged_attention_bytes_transferred,
    paged_attention_reference_numpy,
)
from antimatter.kernels.rmsnorm import (
    rmsnorm_bytes_transferred,
    rmsnorm_reference_numpy,
)
from antimatter.kernels.rope import (
    build_rope_cache_numpy,
    rope_bytes_transferred,
    rope_reference_numpy,
)
from antimatter.kernels.softmax import (
    softmax_bytes_transferred,
    softmax_reference_numpy,
)


def test_rmsnorm_reference_non_pow2_and_scale_invariance():
    rng = np.random.default_rng(101)
    x = rng.normal(size=(5, 65)).astype(np.float32)
    w = np.ones((65,), dtype=np.float32)
    y1 = rmsnorm_reference_numpy(x, w, eps=1e-12)
    y2 = rmsnorm_reference_numpy(x * 7.5, w, eps=1e-12)
    assert np.allclose(y1, y2, atol=1e-6)
    # 单位权重下 RMS 均方根应逼近 1.0
    rms = np.sqrt(np.mean(y1 * y1, axis=-1))
    assert np.allclose(rms, 1.0, atol=1e-6)
    assert rmsnorm_bytes_transferred((32768, 4096), 2) == (2 * 32768 * 4096 + 4096) * 2


def test_rope_norm_preservation_and_zero_position_identity():
    rng = np.random.default_rng(102)
    cos, sin = build_rope_cache_numpy(seq_len=33, head_dim=30)
    x = rng.normal(size=(2, 33, 5, 30)).astype(np.float32)
    y = rope_reference_numpy(x, cos, sin)
    # 位置 0 的旋转角为 0，应精确恒等
    assert np.allclose(y[:, 0], x[:, 0], atol=1e-12)
    # 旋转变换严格保范数
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-6)
    assert rope_bytes_transferred((1, 32768, 32, 128), 2) > 0


def test_softmax_shift_invariance_and_probability_simplex():
    rng = np.random.default_rng(103)
    x = rng.normal(0.0, 20.0, size=(7, 129)).astype(np.float64)
    y1 = softmax_reference_numpy(x)
    y2 = softmax_reference_numpy(x + 1000.0)
    assert np.allclose(y1, y2, atol=1e-12)
    assert np.allclose(np.sum(y1, axis=-1), 1.0, atol=1e-12)
    assert np.all(y1 >= 0.0)
    assert softmax_bytes_transferred((1024, 262144), 2) == 2 * 1024 * 262144 * 2


def test_flash_and_paged_attention_exact_equivalence_gqa():
    rng = np.random.default_rng(104)
    B, H_Q, H_KV, S, D = 2, 4, 2, 35, 32  # 非 2 的幂次序列长 35，GQA 2:1
    page_size = 16
    q = rng.normal(size=(B, H_Q, S, D))
    k_kv = rng.normal(size=(B, H_KV, S, D))
    v_kv = rng.normal(size=(B, H_KV, S, D))

    # 展开 GQA 得到 FlashAttention 参考结果
    k_rep = np.repeat(k_kv, H_Q // H_KV, axis=1)
    v_rep = np.repeat(v_kv, H_Q // H_KV, axis=1)
    o_flash = flash_attention_reference_numpy(q, k_rep, v_rep, causal=True)

    # 构造打乱页表的 PagedAttention KV-Cache
    pages_per_seq = (S + page_size - 1) // page_size  # 3 页
    total_blocks = B * pages_per_seq + 2
    k_cache = np.zeros((total_blocks, H_KV, page_size, D), dtype=np.float64)
    v_cache = np.zeros((total_blocks, H_KV, page_size, D), dtype=np.float64)
    perm = rng.permutation(total_blocks)[: B * pages_per_seq].astype(np.int32)
    bt = perm.reshape(B, pages_per_seq)
    for b in range(B):
        for p in range(pages_per_seq):
            phys = int(bt[b, p])
            s0 = p * page_size
            s1 = min(S, s0 + page_size)
            k_cache[phys, :, : s1 - s0, :] = k_kv[b, :, s0:s1, :]
            v_cache[phys, :, : s1 - s0, :] = v_kv[b, :, s0:s1, :]

    o_paged = paged_attention_reference_numpy(
        q[:, :, -1, :],
        k_cache,
        v_cache,
        bt,
        np.array([S, S], dtype=np.int32),
    )
    assert np.allclose(o_paged, o_flash[:, :, -1, :], atol=1e-12)
    assert flash_attention_flops(1, 8, 32768, 32768, 128, causal=True) > 0
    assert paged_attention_bytes_transferred(8, 32, 8, 262144, 128, 2) > 0
