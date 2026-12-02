"""Fused FlashAttention & PagedAttention Decode 算子（RDNA 3 gfx1100 Wave32 定制）。

设计考量（针对 AMD Radeon Pro W7900 48GB / Navi 31）：
1. **LDS 64KB 约束保护**：RDNA 3 每 CU 的 LDS 为 64KB，因此 FlashAttention 搜索空间聚焦于
   `BLOCK_M ∈ {32, 64}`, `BLOCK_N ∈ {32, 64}`, `num_warps ∈ {4, 8}`, `num_stages ∈ {1, 2}`，
   规避 CDNA 大 tile 导致寄存器溢出 (VGPR spilling) 与 LDS 编译报错。
2. **32K ~ 256K 超长上下文 O(S) 显存**：
   - FlashAttention 仅将 Q/K/V/O 驻留显存，不物化 S×S 注意力矩阵；
   - PagedAttention Decode 面向单步解码（Q: `[B, H, D]`，KV Cache 按 `[num_blocks, H_kv, BLOCK_SIZE, D]`
     分页存储），支持在 48GB 临界显存下稳定推演至 256K 上下文长度，并支持 GQA (Grouped-Query Attention)。
3. **非 2 的幂次序列与头维兼容**：所有边界读写显式带 mask 与 64-bit 偏移，用于模块 B 差分模糊测试。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs, next_power_of_2

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _FLASH_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"BLOCK_M": 32, "BLOCK_N": 32}, "num_warps": 2, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 32, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 3, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64}, "num_warps": 4, "num_stages": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 128, "BLOCK_N": 32}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 128, "BLOCK_N": 32}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16},
        {"kwargs": {"BLOCK_M": 128, "BLOCK_N": 64}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1, "matrix_instr_nonkdim": 16},
    ]

    @triton.jit
    def _flash_attn_fwd_impl(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        H,
        S_Q,
        S_K,
        D,
        sm_scale,
        IS_CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < S_Q
        mask_d = offs_d < D

        q_ptrs = (
            Q_ptr
            + b * stride_qb
            + h * stride_qh
            + offs_m[:, None].to(tl.int64) * stride_qs
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + h * stride_kh
        v_base = V_ptr + b * stride_vb + h * stride_vh

        if IS_CAUSAL:
            end_n = tl.minimum(S_K, (pid_m + 1) * BLOCK_M)
        else:
            end_n = S_K

        # 使用 tl.exp2 配合 log2(e) 缩放，在 RDNA 3 上可触发原生 V_EXP_F32 快速路径
        qk_scale = sm_scale * 1.4426950408889634

        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S_K

            k_ptrs = (
                k_base
                + offs_n[:, None].to(tl.int64) * stride_ks
                + offs_d[None, :].to(tl.int64) * stride_kd
            )
            k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            valid_mask = mask_m[:, None] & mask_n[None, :]
            if IS_CAUSAL:
                valid_mask = valid_mask & (offs_m[:, None] >= offs_n[None, :])
            qk = tl.where(valid_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.where(valid_mask, tl.exp2(qk - m_new[:, None]), 0.0)

            v_ptrs = (
                v_base
                + offs_n[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd
            )
            v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]

        o_ptrs = (
            O_ptr
            + b * stride_ob
            + h * stride_oh
            + offs_m[:, None].to(tl.int64) * stride_os
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

    @triton.autotune(
        configs=build_triton_configs(_FLASH_CONFIG_SPECS),
        key=["S_Q", "S_K", "D", "IS_CAUSAL"],
    )
    @triton.jit
    def _flash_attn_fwd_autotune_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        H,
        S_Q,
        S_K,
        D,
        sm_scale,
        IS_CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _flash_attn_fwd_impl(
            Q_ptr,
            K_ptr,
            V_ptr,
            O_ptr,
            stride_qb,
            stride_qh,
            stride_qs,
            stride_qd,
            stride_kb,
            stride_kh,
            stride_ks,
            stride_kd,
            stride_vb,
            stride_vh,
            stride_vs,
            stride_vd,
            stride_ob,
            stride_oh,
            stride_os,
            stride_od,
            H,
            S_Q,
            S_K,
            D,
            sm_scale,
            IS_CAUSAL=IS_CAUSAL,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
        )

    _PAGED_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"NUM_KV_SPLITS": 1}, "num_warps": 2, "num_stages": 1},
        {"kwargs": {"NUM_KV_SPLITS": 1}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"NUM_KV_SPLITS": 1}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"NUM_KV_SPLITS": 1}, "num_warps": 4, "num_stages": 2},
    ]

    @triton.jit
    def _paged_attn_decode_impl(
        Q_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Block_table_ptr,
        Context_lens_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_btb,
        stride_bts,
        stride_ob,
        stride_oh,
        stride_od,
        H_Q,
        H_KV,
        D,
        sm_scale,
        PAGE_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_KV_SPLITS: tl.constexpr,
    ):
        # Grid: (B, H_Q) —— 单步 Decode 扫描整条分页 KV Cache（支持高达 256K 上下文）
        b = tl.program_id(0).to(tl.int64)
        h_q = tl.program_id(1).to(tl.int64)
        group_size = H_Q // H_KV
        h_kv = h_q // group_size

        ctx_len = tl.load(Context_lens_ptr + b).to(tl.int32)
        num_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_p = tl.arange(0, PAGE_SIZE)

        q = tl.load(
            Q_ptr + b * stride_qb + h_q * stride_qh + offs_d.to(tl.int64) * stride_qd,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        bt_row = Block_table_ptr + b * stride_btb

        for page_idx in range(0, num_pages):
            phys_blk = tl.load(bt_row + page_idx * stride_bts).to(tl.int64)
            tok_pos = page_idx * PAGE_SIZE + offs_p
            mask_p = tok_pos < ctx_len

            k_ptrs = (
                K_cache_ptr
                + phys_blk * stride_kblk
                + h_kv * stride_kh
                + offs_p[:, None].to(tl.int64) * stride_ks
                + offs_d[None, :].to(tl.int64) * stride_kd
            )
            k = tl.load(k_ptrs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

            # [PAGE_SIZE] 注意力分数
            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_p, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(mask_p, tl.exp(scores - m_new), 0.0)

            v_ptrs = (
                V_cache_ptr
                + phys_blk * stride_vblk
                + h_kv * stride_vh
                + offs_p[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd
            )
            v = tl.load(v_ptrs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l
        o_ptrs = (
            O_ptr + b * stride_ob + h_q * stride_oh + offs_d.to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_d)

    @triton.autotune(
        configs=build_triton_configs(_PAGED_CONFIG_SPECS),
        key=["H_Q", "D", "PAGE_SIZE"],
    )
    @triton.jit
    def _paged_attn_decode_autotune_kernel(
        Q_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Block_table_ptr,
        Context_lens_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_btb,
        stride_bts,
        stride_ob,
        stride_oh,
        stride_od,
        H_Q,
        H_KV,
        D,
        sm_scale,
        PAGE_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_KV_SPLITS: tl.constexpr,
    ):
        _paged_attn_decode_impl(
            Q_ptr,
            K_cache_ptr,
            V_cache_ptr,
            Block_table_ptr,
            Context_lens_ptr,
            O_ptr,
            stride_qb,
            stride_qh,
            stride_qd,
            stride_kblk,
            stride_kh,
            stride_ks,
            stride_kd,
            stride_vblk,
            stride_vh,
            stride_vs,
            stride_vd,
            stride_btb,
            stride_bts,
            stride_ob,
            stride_oh,
            stride_od,
            H_Q,
            H_KV,
            D,
            sm_scale,
            PAGE_SIZE=PAGE_SIZE,
            BLOCK_D=BLOCK_D,
            NUM_KV_SPLITS=NUM_KV_SPLITS,
        )


def flash_attention_reference_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = True,
) -> np.ndarray:
    """CPU FP64 黄金参考实现。输入 q/k/v 形状 `[B, H, S, D]`。"""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    scale = 1.0 / math.sqrt(q64.shape[-1])
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale
    if causal:
        sq, sk = scores.shape[-2], scores.shape[-1]
        mask = np.triu(np.ones((sq, sk), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    max_s = np.max(scores, axis=-1, keepdims=True)
    # 防止全 -inf 行产生 NaN
    safe_max = np.where(np.isneginf(max_s), 0.0, max_s)
    exps = np.exp(scores - safe_max)
    denom = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, exps / np.where(denom > 0.0, denom, 1.0), 0.0)
    return np.matmul(probs, v64)


def paged_attention_reference_numpy(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    block_table: np.ndarray,
    context_lens: np.ndarray,
) -> np.ndarray:
    """CPU FP64 PagedAttention Decode 黄金参考实现。

    - q: `[B, H_q, D]`
    - k_cache, v_cache: `[num_blocks, H_kv, page_size, D]`
    - block_table: `[B, max_pages]`
    - context_lens: `[B]`
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k_cache, dtype=np.float64)
    v64 = np.asarray(v_cache, dtype=np.float64)
    B, H_q, D = q64.shape
    H_kv = k64.shape[1]
    page_size = k64.shape[2]
    group_size = H_q // H_kv
    scale = 1.0 / math.sqrt(D)
    out = np.zeros((B, H_q, D), dtype=np.float64)

    for b in range(B):
        ctx = int(context_lens[b])
        if ctx <= 0:
            continue
        num_pages = (ctx + page_size - 1) // page_size
        phys_ids = [int(block_table[b, p]) for p in range(num_pages)]
        # [num_pages, H_kv, page_size, D] -> [H_kv, ctx, D]
        k_seq = np.transpose(k64[phys_ids], (1, 0, 2, 3)).reshape(H_kv, -1, D)[:, :ctx, :]
        v_seq = np.transpose(v64[phys_ids], (1, 0, 2, 3)).reshape(H_kv, -1, D)[:, :ctx, :]
        for h_q in range(H_q):
            h_kv = h_q // group_size
            scores = np.matmul(k_seq[h_kv], q64[b, h_q]) * scale
            m = np.max(scores)
            exps = np.exp(scores - m)
            probs = exps / np.sum(exps)
            out[b, h_q] = np.matmul(probs, v_seq[h_kv])
    return out


def flash_attention_triton(
    q,
    k,
    v,
    causal: bool = True,
    autotune: bool = True,
    block_m: int = 64,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton FlashAttention 算子。输入形状 `[B, H, S, D]`。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU FlashAttention Kernel。")
    import torch

    B, H, S_Q, D = q.shape
    _, _, S_K, _ = k.shape
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)
    o = torch.empty((B, H, S_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H == 0 or S_Q == 0 or S_K == 0:
        return o

    if autotune:
        grid = lambda meta: (triton.cdiv(S_Q, meta["BLOCK_M"]), B * H)
        _flash_attn_fwd_autotune_kernel[grid](
            q,
            k,
            v,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            H,
            S_Q,
            S_K,
            D,
            sm_scale,
            IS_CAUSAL=causal,
            BLOCK_D=block_d,
        )
    else:
        grid = (triton.cdiv(S_Q, block_m), B * H)
        _flash_attn_fwd_impl[grid](
            q,
            k,
            v,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            H,
            S_Q,
            S_K,
            D,
            sm_scale,
            IS_CAUSAL=causal,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o


def paged_attention_decode_triton(
    q,
    k_cache,
    v_cache,
    block_table,
    context_lens,
    autotune: bool = True,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton PagedAttention Decode 算子。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU PagedAttention Kernel。")
    import torch

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_cache.shape
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)
    o = torch.empty((B, H_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H_Q == 0:
        return o

    grid = (B, H_Q)
    if autotune:
        _paged_attn_decode_autotune_kernel[grid](
            q,
            k_cache,
            v_cache,
            block_table,
            context_lens,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            H_Q,
            H_KV,
            D,
            sm_scale,
            PAGE_SIZE=page_size,
            BLOCK_D=block_d,
        )
    else:
        _paged_attn_decode_impl[grid](
            q,
            k_cache,
            v_cache,
            block_table,
            context_lens,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            H_Q,
            H_KV,
            D,
            sm_scale,
            PAGE_SIZE=page_size,
            BLOCK_D=block_d,
            NUM_KV_SPLITS=1,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o


def get_flash_attn_best_config() -> Optional[Dict[str, Any]]:
    """提取 FlashAttention Autotune 选出的最优配置。"""
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_flash_attn_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
    }


def get_paged_attn_best_config() -> Optional[Dict[str, Any]]:
    """提取 PagedAttention Decode Autotune 选出的最优配置。"""
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_paged_attn_decode_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
    }


def flash_attention_flops(B: int, H: int, S_Q: int, S_K: int, D: int, causal: bool = True) -> float:
    """估算 FlashAttention 前向计算 FLOPs（两次矩阵乘 4 * B * H * S_Q * S_K * D，因果减半）。"""
    flops = 4.0 * B * H * S_Q * S_K * D
    return flops * 0.5 if causal else flops


def paged_attention_bytes_transferred(
    B: int,
    H_Q: int,
    H_KV: int,
    ctx_len: int,
    D: int,
    dtype_bytes: int,
) -> int:
    """估算 PagedAttention 单步 Decode 的 HBM 有效读写字节数（高度访存受限）。"""
    kv_bytes = 2 * B * H_KV * ctx_len * D * dtype_bytes
    qo_bytes = 2 * B * H_Q * D * dtype_bytes
    return kv_bytes + qo_bytes


if TRITON_AVAILABLE:
    @triton.jit
    def _paged_flash_decode_stage1(
        Q_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Block_table_ptr,
        Context_lens_ptr,
        Mid_O_ptr,
        Mid_LSE_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_btb,
        stride_bts,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_mlb,
        stride_mlh,
        stride_mls,
        H_Q,
        H_KV,
        D,
        sm_scale,
        NUM_SPLITS,
        PAGE_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """FP16/BF16 FlashDecoding (Split-K) Stage-1：将长 KV 序列切分至 96 CU 并行归约。"""
        b = tl.program_id(0).to(tl.int64)
        h_q = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2).to(tl.int64)

        group_size = H_Q // H_KV
        h_kv = h_q // group_size

        ctx_len = tl.load(Context_lens_ptr + b).to(tl.int32)
        total_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (total_pages + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = split_id * pages_per_split
        end_page = tl.minimum(total_pages, start_page + pages_per_split)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        mo_ptrs = (
            Mid_O_ptr
            + b * stride_mob
            + h_q * stride_moh
            + split_id * stride_mos
            + offs_d.to(tl.int64) * stride_mod
        )
        ml_ptr = Mid_LSE_ptr + b * stride_mlb + h_q * stride_mlh + split_id * stride_mls

        if start_page >= end_page:
            tl.store(mo_ptrs, tl.zeros((BLOCK_D,), dtype=tl.float32), mask=mask_d)
            tl.store(ml_ptr, -float("inf"))
            return

        q = tl.load(
            Q_ptr + b * stride_qb + h_q * stride_qh + offs_d.to(tl.int64) * stride_qd,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        offs_p = tl.arange(0, PAGE_SIZE)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        bt_row = Block_table_ptr + b * stride_btb

        for page_idx in range(start_page, end_page):
            phys_blk = tl.load(bt_row + page_idx * stride_bts).to(tl.int64)
            tok_pos = page_idx * PAGE_SIZE + offs_p
            mask_p = tok_pos < ctx_len

            k_ptrs = (
                K_cache_ptr
                + phys_blk * stride_kblk
                + h_kv * stride_kh
                + offs_p[:, None].to(tl.int64) * stride_ks
                + offs_d[None, :].to(tl.int64) * stride_kd
            )
            k = tl.load(k_ptrs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_p, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(mask_p, tl.exp(scores - m_new), 0.0)

            v_ptrs = (
                V_cache_ptr
                + phys_blk * stride_vblk
                + h_kv * stride_vh
                + offs_p[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd
            )
            v = tl.load(v_ptrs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        tl.store(mo_ptrs, acc * inv_l, mask=mask_d)
        tl.store(ml_ptr, lse)

    @triton.jit
    def _paged_flash_decode_stage2(
        Mid_O_ptr,
        Mid_LSE_ptr,
        O_ptr,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_mlb,
        stride_mlh,
        stride_mls,
        stride_ob,
        stride_oh,
        stride_od,
        D,
        NUM_SPLITS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        m_global = -float("inf")
        for s in range(0, NUM_SPLITS):
            lse_s = tl.load(Mid_LSE_ptr + b * stride_mlb + h * stride_mlh + s * stride_mls)
            m_global = tl.maximum(m_global, lse_s)

        denom = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s in range(0, NUM_SPLITS):
            lse_s = tl.load(Mid_LSE_ptr + b * stride_mlb + h * stride_mlh + s * stride_mls)
            w = tl.where(lse_s == -float("inf"), 0.0, tl.exp(lse_s - m_global))
            o_s = tl.load(
                Mid_O_ptr
                + b * stride_mob
                + h * stride_moh
                + s * stride_mos
                + offs_d.to(tl.int64) * stride_mod,
                mask=mask_d,
                other=0.0,
            )
            acc += o_s * w
            denom += w

        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        tl.store(
            O_ptr + b * stride_ob + h * stride_oh + offs_d.to(tl.int64) * stride_od,
            (acc * inv_d).to(O_ptr.dtype.element_ty),
            mask=mask_d,
        )


def paged_flash_decode_triton(
    q,
    k_cache,
    v_cache,
    block_table,
    context_lens,
    num_splits: int = 16,
    num_warps: int = 4,
    num_stages: int = 1,
    waves_per_eu: int = 2,
):
    """调用 FP16/BF16 FlashDecoding (Split-K) 并行归约内核，打满 W7900D 96 CU 带宽。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 Split-K FlashDecoding Kernel。")
    import torch

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_cache.shape
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)
    o = torch.empty((B, H_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H_Q == 0:
        return o

    mid_o = torch.empty((B, H_Q, num_splits, D), device=q.device, dtype=torch.float32)
    mid_lse = torch.empty((B, H_Q, num_splits), device=q.device, dtype=torch.float32)

    _paged_flash_decode_stage1[(B, H_Q, num_splits)](
        q, k_cache, v_cache, block_table, context_lens, mid_o, mid_lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_table.stride(0), block_table.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        H_Q, H_KV, D, sm_scale, num_splits,
        PAGE_SIZE=page_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
    )
    _paged_flash_decode_stage2[(B, H_Q)](
        mid_o, mid_lse, o,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        D,
        NUM_SPLITS=num_splits,
        BLOCK_D=block_d,
        num_warps=2,
    )
    return o
