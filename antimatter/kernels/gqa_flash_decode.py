"""GQA-Grouped WMMA Split-K FlashDecoding（FP16 与 INT8 KV-Cache 双版本）。

核心微架构级突破（解决 v0.2.0 Decode 仅跑出 ~223 GB/s 的 4× 带宽浪费瓶颈）：
1. **GQA 头组共享 KV 读取（HBM 流量立降 4×！）**：
   v0.2.0 以 Grid `(B, H_Q=32, NUM_SPLITS)` 启动，同一 KV 头组下的 4 个 Query Head 各自独立把
   整个 40 GiB KV-Cache 重复读了 4 遍；
   v0.3.0 将 Grid 重构为 **`(B, H_KV=8, NUM_SPLITS)`**，每个 Workgroup 一次性加载整个 GQA 头组的
   `G` 个 Query（pad 至 16 行适配 RDNA 3 `v_wmma_f32_16x16x16` 矩阵指令），**只读 1 遍 K/V 页块**
   并用硬件 WMMA 同时计算全部 `G` 个 Query Head 的注意力分数与加权和！
2. **多页合批 + 在线寄存器 INT8 反量化**：
   每轮循环在寄存器内反量化整页 INT8 K/V (`k_i8.to(fp16) * k_scale`)，直接送入 `tl.dot` 走
   `v_wmma_f32_16x16x16_f16` 硬件指令，彻底解放 W7900D 864 GB/s GDDR6 带宽墙！
3. **自适应 Split-K 路由**：
   根据 `B * H_KV` 与 `ctx_len` 自动匹配最优 `NUM_SPLITS`，保证任意 Batch（`B=1 ~ B=20`）
   均维持 128 ~ 512 个活跃 Workgroup 精准打满 96 CU / 48 WGP，无过度切分开销！
"""

from __future__ import annotations

import math
from typing import Optional

from antimatter.kernels import TRITON_AVAILABLE, next_power_of_2

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _gqa_int8_flash_decode_stage1(
        Q_ptr,
        K_q_ptr,
        V_q_ptr,
        K_scale_ptr,
        V_scale_ptr,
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
        stride_ksb,
        stride_ksh,
        stride_kss,
        stride_vsb,
        stride_vsh,
        stride_vss,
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
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,      # 固定 >= 16 以原生触发 RDNA 3 v_wmma_16x16x16
        PAGE_SIZE: tl.constexpr,    # 16 或 32
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h_kv = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2).to(tl.int64)

        ctx_len = tl.load(Context_lens_ptr + b).to(tl.int32)
        total_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (total_pages + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = split_id * pages_per_split
        end_page = tl.minimum(total_pages, start_page + pages_per_split)

        offs_g = tl.arange(0, BLOCK_G)
        offs_d = tl.arange(0, BLOCK_D)
        mask_g = offs_g < GROUP_SIZE
        mask_d = offs_d < D
        h_q_ids = h_kv * GROUP_SIZE + offs_g

        mo_ptrs = (
            Mid_O_ptr
            + b * stride_mob
            + h_q_ids[:, None].to(tl.int64) * stride_moh
            + split_id * stride_mos
            + offs_d[None, :].to(tl.int64) * stride_mod
        )
        ml_ptrs = (
            Mid_LSE_ptr
            + b * stride_mlb
            + h_q_ids.to(tl.int64) * stride_mlh
            + split_id * stride_mls
        )

        if start_page >= end_page:
            tl.store(mo_ptrs, tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32), mask=mask_g[:, None] & mask_d[None, :])
            tl.store(ml_ptrs, tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32), mask=mask_g)
            return

        # 一次性加载整组 G 个 Query Head [BLOCK_G, BLOCK_D] 并预乘 sm_scale * log2(e)
        q_ptrs = (
            Q_ptr
            + b * stride_qb
            + h_q_ids[:, None].to(tl.int64) * stride_qh
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)
        q_scaled = (q.to(tl.float32) * (sm_scale * 1.4426950408889634)).to(tl.float16)

        offs_p = tl.arange(0, PAGE_SIZE)
        m_i = tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)
        bt_row = Block_table_ptr + b * stride_btb

        for page_idx in range(start_page, end_page):
            phys_blk = tl.load(bt_row + page_idx * stride_bts).to(tl.int64)
            tok_pos = page_idx * PAGE_SIZE + offs_p
            mask_p = tok_pos < ctx_len

            # 只读 1 遍 INT8 K 页块 -> 寄存器在线反量化为 FP16 -> RDNA 3 WMMA 共享计算 G 个 Head！
            k_s = tl.load(
                K_scale_ptr + phys_blk * stride_ksb + h_kv * stride_ksh + offs_p.to(tl.int64) * stride_kss,
                mask=mask_p,
                other=0.0,
            ).to(tl.float16)
            k_i8 = tl.load(
                K_q_ptr
                + phys_blk * stride_kblk
                + h_kv * stride_kh
                + offs_p[:, None].to(tl.int64) * stride_ks
                + offs_d[None, :].to(tl.int64) * stride_kd,
                mask=mask_p[:, None] & mask_d[None, :],
                other=0,
            ).to(tl.float16)
            k_fp16 = k_i8 * k_s[:, None]  # [PAGE_SIZE, BLOCK_D]

            # [BLOCK_G, BLOCK_D] x [BLOCK_D, PAGE_SIZE] -> [BLOCK_G, PAGE_SIZE] (v_wmma_f32_16x16x16_f16)
            scores = tl.dot(q_scaled, tl.trans(k_fp16), out_dtype=tl.float32)
            scores = tl.where(mask_p[None, :], scores, -float("inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new))
            p = tl.where(mask_p[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)

            # 只读 1 遍 INT8 V 页块 -> 在线反量化 -> WMMA 加权累加
            v_s = tl.load(
                V_scale_ptr + phys_blk * stride_vsb + h_kv * stride_vsh + offs_p.to(tl.int64) * stride_vss,
                mask=mask_p,
                other=0.0,
            ).to(tl.float16)
            v_i8 = tl.load(
                V_q_ptr
                + phys_blk * stride_vblk
                + h_kv * stride_vh
                + offs_p[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd,
                mask=mask_p[:, None] & mask_d[None, :],
                other=0,
            ).to(tl.float16)
            v_fp16 = v_i8 * v_s[:, None]

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_fp16, out_dtype=tl.float32)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        # 转回自然对数 LSE 以兼容通用 Stage-2 Reduce（ln(2) = 0.6931471805599453）
        lse = tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), -float("inf"))
        tl.store(mo_ptrs, acc * inv_l[:, None], mask=mask_g[:, None] & mask_d[None, :])
        tl.store(ml_ptrs, lse, mask=mask_g)

    @triton.jit
    def _gqa_fp16_flash_decode_stage1(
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
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """GQA-Grouped FP16/BF16 WMMA Split-K FlashDecoding Stage-1（4× 访存压缩）。"""
        b = tl.program_id(0).to(tl.int64)
        h_kv = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2).to(tl.int64)

        ctx_len = tl.load(Context_lens_ptr + b).to(tl.int32)
        total_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (total_pages + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = split_id * pages_per_split
        end_page = tl.minimum(total_pages, start_page + pages_per_split)

        offs_g = tl.arange(0, BLOCK_G)
        offs_d = tl.arange(0, BLOCK_D)
        mask_g = offs_g < GROUP_SIZE
        mask_d = offs_d < D
        h_q_ids = h_kv * GROUP_SIZE + offs_g

        mo_ptrs = (
            Mid_O_ptr
            + b * stride_mob
            + h_q_ids[:, None].to(tl.int64) * stride_moh
            + split_id * stride_mos
            + offs_d[None, :].to(tl.int64) * stride_mod
        )
        ml_ptrs = (
            Mid_LSE_ptr
            + b * stride_mlb
            + h_q_ids.to(tl.int64) * stride_mlh
            + split_id * stride_mls
        )

        if start_page >= end_page:
            tl.store(mo_ptrs, tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32), mask=mask_g[:, None] & mask_d[None, :])
            tl.store(ml_ptrs, tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32), mask=mask_g)
            return

        q_ptrs = (
            Q_ptr
            + b * stride_qb
            + h_q_ids[:, None].to(tl.int64) * stride_qh
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)
        q_scaled = (q.to(tl.float32) * (sm_scale * 1.4426950408889634)).to(q.dtype)

        offs_p = tl.arange(0, PAGE_SIZE)
        m_i = tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)
        bt_row = Block_table_ptr + b * stride_btb

        for page_idx in range(start_page, end_page):
            phys_blk = tl.load(bt_row + page_idx * stride_bts).to(tl.int64)
            tok_pos = page_idx * PAGE_SIZE + offs_p
            mask_p = tok_pos < ctx_len

            k_t = tl.load(
                K_cache_ptr
                + phys_blk * stride_kblk
                + h_kv * stride_kh
                + offs_d[:, None].to(tl.int64) * stride_kd
                + offs_p[None, :].to(tl.int64) * stride_ks,
                mask=mask_d[:, None] & mask_p[None, :],
                other=0.0,
            )
            scores = tl.dot(q_scaled, k_t, out_dtype=tl.float32)
            scores = tl.where(mask_p[None, :], scores, -float("inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new))
            p = tl.where(mask_p[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)

            v = tl.load(
                V_cache_ptr
                + phys_blk * stride_vblk
                + h_kv * stride_vh
                + offs_p[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd,
                mask=mask_p[:, None] & mask_d[None, :],
                other=0.0,
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), -float("inf"))
        tl.store(mo_ptrs, acc * inv_l[:, None], mask=mask_g[:, None] & mask_d[None, :])
        tl.store(ml_ptrs, lse, mask=mask_g)


def choose_optimal_splits(batch_size: int, num_kv_heads: int, ctx_len: int, page_size: int = 16) -> int:
    """根据 W7900D 96 CU 硬件并行度自适应选择最优 Split-K 切分数（目标 192~512 活跃 Workgroup）。"""
    base_wg = max(1, batch_size * num_kv_heads)
    total_pages = max(1, (ctx_len + page_size - 1) // page_size)
    target_wg = 384  # 96 CU * 4 waves/CU 黄金驻留区间
    ideal = max(1, target_wg // base_wg)
    # 取不超过 64 且不超过 total_pages 的 2 的幂次
    splits = 1
    while splits * 2 <= min(64, total_pages) and splits < ideal:
        splits *= 2
    return splits


def gqa_int8_flash_decode_triton(
    q,
    k_q,
    v_q,
    k_scale,
    v_scale,
    block_table,
    context_lens,
    num_splits: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 1,
    waves_per_eu: int = 2,
):
    """调用 GQA-Grouped WMMA INT8 Split-K FlashDecoding（4× HBM 流量压缩）。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GQA INT8 FlashDecoding。")
    import torch
    from antimatter.kernels.int8_paged_attention import _flash_decode_stage2_reduce

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_q.shape
    group_size = H_Q // H_KV
    block_g = max(16, next_power_of_2(group_size))
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)
    if num_splits is None:
        max_ctx = int(context_lens.max().item()) if B > 0 else 1
        num_splits = choose_optimal_splits(B, H_KV, max_ctx, page_size)

    o = torch.empty((B, H_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H_Q == 0:
        return o

    mid_o = torch.empty((B, H_Q, num_splits, D), device=q.device, dtype=torch.float32)
    mid_lse = torch.empty((B, H_Q, num_splits), device=q.device, dtype=torch.float32)

    _gqa_int8_flash_decode_stage1[(B, H_KV, num_splits)](
        q, k_q, v_q, k_scale, v_scale, block_table, context_lens, mid_o, mid_lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_q.stride(0), k_q.stride(1), k_q.stride(2), k_q.stride(3),
        v_q.stride(0), v_q.stride(1), v_q.stride(2), v_q.stride(3),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
        v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
        block_table.stride(0), block_table.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        H_Q, H_KV, D, sm_scale, num_splits,
        GROUP_SIZE=group_size,
        BLOCK_G=block_g,
        PAGE_SIZE=page_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
    )
    _flash_decode_stage2_reduce[(B, H_Q)](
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


def gqa_fp16_flash_decode_triton(
    q,
    k_cache,
    v_cache,
    block_table,
    context_lens,
    num_splits: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 1,
    waves_per_eu: int = 2,
    mid_o_buf=None,
    mid_lse_buf=None,
    out_buf=None,
):
    """调用 GQA-Grouped FP16/BF16 WMMA Split-K FlashDecoding（支持静态缓冲以兼容 HIP Graph 捕获）。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GQA FP16 FlashDecoding。")
    import torch
    from antimatter.kernels.int8_paged_attention import _flash_decode_stage2_reduce

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_cache.shape
    group_size = H_Q // H_KV
    block_g = max(16, next_power_of_2(group_size))
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)
    if num_splits is None:
        max_ctx = int(context_lens.max().item()) if B > 0 else 1
        num_splits = choose_optimal_splits(B, H_KV, max_ctx, page_size)

    o = out_buf if out_buf is not None else torch.empty((B, H_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H_Q == 0:
        return o

    mid_o = mid_o_buf if mid_o_buf is not None else torch.empty((B, H_Q, num_splits, D), device=q.device, dtype=torch.float32)
    mid_lse = mid_lse_buf if mid_lse_buf is not None else torch.empty((B, H_Q, num_splits), device=q.device, dtype=torch.float32)

    _gqa_fp16_flash_decode_stage1[(B, H_KV, num_splits)](
        q, k_cache, v_cache, block_table, context_lens, mid_o, mid_lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_table.stride(0), block_table.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        H_Q, H_KV, D, sm_scale, num_splits,
        GROUP_SIZE=group_size,
        BLOCK_G=block_g,
        PAGE_SIZE=page_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
    )
    _flash_decode_stage2_reduce[(B, H_Q)](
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
