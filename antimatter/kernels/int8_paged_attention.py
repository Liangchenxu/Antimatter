"""INT8 KV-Cache 在线反量化 Fused PagedAttention + Two-Stage Split-K FlashDecoding。

核心突破（面向 AMD Radeon PRO W7900D 48GB / gfx1100）：
1. **单卡 48GB 突破 512K ~ 1M 超长上下文 Decode**：
   - 采用对称 Per-Token/Per-Head INT8 量化存储 K/V Cache（`int8` 张量 + `fp16` 逐 token 缩放因子
     `k_scale/v_scale: [num_blocks, H_kv, page_size]`），显存体积相较 FP16 压缩接近 **2×**，
     使得 `B=16, H_Q=32, H_KV=8, D=128, CTX=1,048,576 (1M)` 仅需约 **32.5 GiB** 即可在单卡 W7900D
     稳定运行（同规模 FP16 需 >64 GiB 直接 OOM）；
2. **FlashDecoding (Split-K) 并行归约**：
   - 传统单步 Decode 若仅按 `(B, H_Q)` 启动 Grid，当 `B=1~4` 时仅几十个 Workgroup，无法打满
     W7900D 的 **96 CU / 48 WGP**；
   - Split-K 将超长 KV 序列沿页维度切分为 `NUM_SPLITS`（如 16/32/64）个并行分片，Grid 扩展至
     `(B, H_Q, NUM_SPLITS)`，Stage-1 在寄存器内在线反量化并输出局部 `(mid_o, mid_lse)`，
     Stage-2 以 LogSumExp 精确合并，大幅提升带宽利用率与超长上下文解码速度。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, next_power_of_2

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _int8_paged_flash_decode_stage1(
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
        PAGE_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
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

            k_s = tl.load(
                K_scale_ptr + phys_blk * stride_ksb + h_kv * stride_ksh + offs_p.to(tl.int64) * stride_kss,
                mask=mask_p,
                other=0.0,
            ).to(tl.float32)
            k_i8 = tl.load(
                K_q_ptr
                + phys_blk * stride_kblk
                + h_kv * stride_kh
                + offs_p[:, None].to(tl.int64) * stride_ks
                + offs_d[None, :].to(tl.int64) * stride_kd,
                mask=mask_p[:, None] & mask_d[None, :],
                other=0,
            ).to(tl.float32)
            k = k_i8 * k_s[:, None]

            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_p, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(mask_p, tl.exp(scores - m_new), 0.0)

            v_s = tl.load(
                V_scale_ptr + phys_blk * stride_vsb + h_kv * stride_vsh + offs_p.to(tl.int64) * stride_vss,
                mask=mask_p,
                other=0.0,
            ).to(tl.float32)
            v_i8 = tl.load(
                V_q_ptr
                + phys_blk * stride_vblk
                + h_kv * stride_vh
                + offs_p[:, None].to(tl.int64) * stride_vs
                + offs_d[None, :].to(tl.int64) * stride_vd,
                mask=mask_p[:, None] & mask_d[None, :],
                other=0,
            ).to(tl.float32)
            v = v_i8 * v_s[:, None]

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        tl.store(mo_ptrs, acc * inv_l, mask=mask_d)
        tl.store(ml_ptr, lse)

    @triton.jit
    def _flash_decode_stage2_reduce(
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


def quantize_kv_int8_numpy(kv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按最后一维 (D) 做对称 INT8 量化，返回 `(kv_int8, scale_fp32)`。"""
    kv64 = np.asarray(kv, dtype=np.float64)
    max_abs = np.max(np.abs(kv64), axis=-1)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(kv64 / scale[..., None].astype(np.float64)), -127, 127).astype(np.int8)
    return q, scale


def int8_paged_attention_reference_numpy(
    q: np.ndarray,
    k_q: np.ndarray,
    v_q: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    block_table: np.ndarray,
    context_lens: np.ndarray,
) -> np.ndarray:
    """CPU FP64 黄金参考实现（与 INT8 量化输入在线反量化后完全等价）。"""
    q64 = np.asarray(q, dtype=np.float64)
    k_deq = k_q.astype(np.float64) * k_scale.astype(np.float64)[..., None]
    v_deq = v_q.astype(np.float64) * v_scale.astype(np.float64)[..., None]
    B, H_Q, D = q64.shape
    H_KV = k_deq.shape[1]
    page_size = k_deq.shape[2]
    group_size = H_Q // H_KV
    sm_scale = 1.0 / math.sqrt(D)
    out = np.zeros((B, H_Q, D), dtype=np.float64)

    for b in range(B):
        ctx = int(context_lens[b])
        if ctx <= 0:
            continue
        num_pages = (ctx + page_size - 1) // page_size
        phys = [int(block_table[b, p]) for p in range(num_pages)]
        k_seq = np.transpose(k_deq[phys], (1, 0, 2, 3)).reshape(H_KV, -1, D)[:, :ctx, :]
        v_seq = np.transpose(v_deq[phys], (1, 0, 2, 3)).reshape(H_KV, -1, D)[:, :ctx, :]
        for h_q in range(H_Q):
            h_kv = h_q // group_size
            scores = np.matmul(k_seq[h_kv], q64[b, h_q]) * sm_scale
            m = np.max(scores)
            exps = np.exp(scores - m)
            probs = exps / np.sum(exps)
            out[b, h_q] = np.matmul(probs, v_seq[h_kv])
    return out


def int8_paged_flash_decode_triton(
    q,
    k_q,
    v_q,
    k_scale,
    v_scale,
    block_table,
    context_lens,
    num_splits: int = 32,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 INT8 KV-Cache 在线反量化 + Two-Stage Split-K FlashDecoding 算子。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 INT8 Paged FlashDecoding Kernel。")
    import torch

    B, H_Q, D = q.shape
    _, H_KV, page_size, _ = k_q.shape
    block_d = max(16, next_power_of_2(D))
    sm_scale = 1.0 / math.sqrt(D)

    o = torch.empty((B, H_Q, D), device=q.device, dtype=q.dtype)
    if B == 0 or H_Q == 0:
        return o

    mid_o = torch.empty((B, H_Q, num_splits, D), device=q.device, dtype=torch.float32)
    mid_lse = torch.empty((B, H_Q, num_splits), device=q.device, dtype=torch.float32)

    _int8_paged_flash_decode_stage1[(B, H_Q, num_splits)](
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
        PAGE_SIZE=page_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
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


def int8_paged_bytes_transferred(
    B: int,
    H_Q: int,
    H_KV: int,
    ctx_len: int,
    D: int,
    q_dtype_bytes: int = 2,
    scale_bytes: int = 2,
) -> int:
    """估算 INT8 Paged FlashDecoding 单步有效 HBM 读写量（1B/elem KV + scale + Q/O）。"""
    kv_int8 = 2 * B * H_KV * ctx_len * D * 1
    kv_scales = 2 * B * H_KV * ctx_len * scale_bytes
    qo = 2 * B * H_Q * D * q_dtype_bytes
    return kv_int8 + kv_scales + qo
