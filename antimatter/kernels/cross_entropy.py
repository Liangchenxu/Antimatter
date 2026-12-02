"""152K 超大词表分块 Online Fused Cross-Entropy 前向与反向算子（RDNA 3 gfx1100 Wave32）。

核心价值（针对 Qwen2.5 152,064 / Llama-3 128,256 超大词表）：
- **彻底打破显存墙**：PyTorch Eager `F.cross_entropy(logits, targets)` 在执行 `log_softmax` 时会
  物化完整的 `[M, V]` FP32 概率/对数概率中间张量（例如 `M=32768, V=152064` 仅中间张量就需
  `19.9 GiB`，前向+反向瞬时逼近或突破 48GB 显存墙）；
- **O(M) 额外显存**：本内核沿词表维 `V` 分块流式计算 Online LogSumExp，前向仅额外分配
  `loss: [M]` 与 `lse: [M]`（仅 256 KiB！），反向支持单遍融合计算 `dlogits`（可选原地覆写
  `inplace=True` 进一步零额外显存占用）；
- 完整支持 `ignore_index`（如 `-100`）、非 2 的幂次词表维（如 `152064`, `3071`）与 FP64 黄金参考。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _CE_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"BLOCK_V": 1024}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_V": 2048}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_V": 2048}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_V": 4096}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_V": 4096}, "num_warps": 8, "num_stages": 2, "waves_per_eu": 1},
        {"kwargs": {"BLOCK_V": 8192}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1},
    ]

    @triton.jit
    def _online_ce_fwd_impl(
        Logits_ptr,
        Targets_ptr,
        Loss_ptr,
        Lse_ptr,
        stride_lr,
        stride_lc,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(Targets_ptr + row).to(tl.int64)
        if target == ignore_index:
            tl.store(Loss_ptr + row, 0.0)
            tl.store(Lse_ptr + row, 0.0)
            return

        row_ptr = Logits_ptr + row * stride_lr
        m_i = -float("inf")
        l_i = 0.0

        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            vals = tl.load(
                row_ptr + cols.to(tl.int64) * stride_lc,
                mask=mask,
                other=-float("inf"),
            ).to(tl.float32)
            blk_max = tl.max(vals, axis=0)
            new_m = tl.maximum(m_i, blk_max)
            scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
            exp_v = tl.where(mask, tl.exp(vals - new_m), 0.0)
            l_i = l_i * scale + tl.sum(exp_v, axis=0)
            m_i = new_m

        lse = m_i + tl.log(l_i)
        target_val = tl.load(row_ptr + target * stride_lc).to(tl.float32)
        loss = lse - target_val
        tl.store(Loss_ptr + row, loss)
        tl.store(Lse_ptr + row, lse)

    @triton.autotune(
        configs=build_triton_configs(_CE_CONFIG_SPECS),
        key=["V"],
    )
    @triton.jit
    def _online_ce_fwd_autotune_kernel(
        Logits_ptr,
        Targets_ptr,
        Loss_ptr,
        Lse_ptr,
        stride_lr,
        stride_lc,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        _online_ce_fwd_impl(
            Logits_ptr,
            Targets_ptr,
            Loss_ptr,
            Lse_ptr,
            stride_lr,
            stride_lc,
            V,
            ignore_index,
            BLOCK_V=BLOCK_V,
        )

    @triton.jit
    def _online_ce_bwd_impl(
        Logits_ptr,
        Targets_ptr,
        Lse_ptr,
        DLoss_ptr,
        DLogits_ptr,
        stride_lr,
        stride_lc,
        stride_dr,
        stride_dc,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        cols = col_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < V
        c64 = cols.to(tl.int64)

        target = tl.load(Targets_ptr + row).to(tl.int64)
        if target == ignore_index:
            tl.store(DLogits_ptr + row * stride_dr + c64 * stride_dc, 0.0, mask=mask)
            return

        lse = tl.load(Lse_ptr + row).to(tl.float32)
        dloss = tl.load(DLoss_ptr + row).to(tl.float32)
        vals = tl.load(Logits_ptr + row * stride_lr + c64 * stride_lc, mask=mask, other=-float("inf")).to(tl.float32)
        probs = tl.exp(vals - lse)
        is_t = (c64 == target).to(tl.float32)
        grad = (probs - is_t) * dloss
        tl.store(DLogits_ptr + row * stride_dr + c64 * stride_dc, grad, mask=mask)


def cross_entropy_reference_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
) -> Tuple[np.ndarray, np.ndarray]:
    """CPU FP64 黄金前向参考，返回 `(per_token_loss, lse)`。"""
    x64 = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    M, _ = x64.shape
    max_v = np.max(x64, axis=-1, keepdims=True)
    lse = np.squeeze(max_v, axis=-1) + np.log(np.sum(np.exp(x64 - max_v), axis=-1))
    loss = np.zeros((M,), dtype=np.float64)
    for i in range(M):
        if t[i] == ignore_index:
            loss[i] = 0.0
            lse[i] = 0.0
        else:
            loss[i] = lse[i] - x64[i, t[i]]
    return loss, lse


def cross_entropy_backward_reference_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    dloss: np.ndarray,
    ignore_index: int = -100,
) -> np.ndarray:
    """CPU FP64 黄金反向梯度参考，返回 `dlogits: [M, V]`。"""
    x64 = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    dl = np.asarray(dloss, dtype=np.float64)
    M, V = x64.shape
    max_v = np.max(x64, axis=-1, keepdims=True)
    exps = np.exp(x64 - max_v)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    grad = probs.copy()
    for i in range(M):
        if t[i] == ignore_index:
            grad[i, :] = 0.0
        else:
            grad[i, t[i]] -= 1.0
            grad[i, :] *= dl[i]
    return grad


def cross_entropy_triton(
    logits,
    targets,
    ignore_index: int = -100,
    autotune: bool = True,
    block_v: int = 2048,
    num_warps: int = 8,
    num_stages: int = 1,
):
    """执行分块 Online Fused Cross-Entropy 前向，返回 `(losses_fp32, lse_fp32)`。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Online Cross-Entropy Kernel。")
    import torch

    assert logits.ndim == 2, f"期望 2D logits [M, V]，实际为 {logits.shape}"
    M, V = logits.shape
    losses = torch.empty((M,), device=logits.device, dtype=torch.float32)
    lse = torch.empty((M,), device=logits.device, dtype=torch.float32)
    if M == 0 or V == 0:
        return losses, lse

    grid = (M,)
    if autotune:
        _online_ce_fwd_autotune_kernel[grid](
            logits, targets, losses, lse,
            logits.stride(0), logits.stride(1),
            V, int(ignore_index),
        )
    else:
        _online_ce_fwd_impl[grid](
            logits, targets, losses, lse,
            logits.stride(0), logits.stride(1),
            V, int(ignore_index),
            BLOCK_V=block_v,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return losses, lse


def cross_entropy_backward_triton(
    logits,
    targets,
    lse,
    dloss,
    ignore_index: int = -100,
    inplace: bool = False,
    block_v: int = 2048,
    num_warps: int = 8,
):
    """执行 Online Fused Cross-Entropy 反向，返回 `dlogits`（支持 `inplace=True` 零额外显存）。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Cross-Entropy Backward Kernel。")
    import torch

    M, V = logits.shape
    dlogits = logits if inplace else torch.empty_like(logits)
    if M == 0 or V == 0:
        return dlogits

    grid = (M, triton.cdiv(V, block_v))
    _online_ce_bwd_impl[grid](
        logits, targets, lse, dloss, dlogits,
        logits.stride(0), logits.stride(1),
        dlogits.stride(0), dlogits.stride(1),
        V, int(ignore_index),
        BLOCK_V=block_v,
        num_warps=num_warps,
    )
    return dlogits


def get_cross_entropy_best_config() -> Optional[Dict[str, Any]]:
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_online_ce_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
        "waves_per_eu": getattr(best, "waves_per_eu", None),
    }


def cross_entropy_bytes_transferred(M: int, V: int, dtype_bytes: int) -> int:
    """前向最小访存量：读一遍 logits + 写 loss/lse。"""
    return M * V * dtype_bytes + M * 8
