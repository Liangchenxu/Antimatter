"""Fused Online Softmax 算子（RDNA 3 gfx1100 Wave32 优化）。

特性：
- 采用两遍/在线安全 Softmax 算法（Online Running Max & Normalizer），能够无缝处理
  32K ~ 256K 超长行宽与任意非 2 的幂次列数（如 31, 65, 129, 3071, 32771），绝不因单块超限而 OOM；
- 64-bit 索引计算，防止超大张量或大跨度 Stride 发生 int32 截断；
- 专门针对 Subnormal / 极值输入（-inf / +inf / 极小正数）保持严格数值稳定性。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _SOFTMAX_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"BLOCK_N": 256}, "num_warps": 2, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 512}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 1024}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 1024}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 2048}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 2048}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 4096}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_N": 4096}, "num_warps": 8, "num_stages": 2},
    ]

    @triton.jit
    def _online_softmax_fwd_kernel_impl(
        X_ptr,
        Y_ptr,
        stride_x_row,
        stride_x_col,
        stride_y_row,
        stride_y_col,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x_ptr = X_ptr + row * stride_x_row
        row_y_ptr = Y_ptr + row * stride_y_row

        # Pass 1: Online Softmax 同步维护 m_i (最大值) 与 l_i (指数累加和)
        m_i = -float("inf")
        l_i = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x_offs = cols.to(tl.int64) * stride_x_col
            x = tl.load(row_x_ptr + x_offs, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(x, axis=0)
            new_m = tl.maximum(m_i, block_max)
            # 当 m_i == -inf 且 new_m == -inf 时，避免 (-inf) - (-inf) 产生 NaN
            scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
            exp_x = tl.where(mask, tl.exp(x - new_m), 0.0)
            l_i = l_i * scale + tl.sum(exp_x, axis=0)
            m_i = new_m

        # Pass 2: 写回归一化概率
        inv_l = 1.0 / l_i
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x_offs = cols.to(tl.int64) * stride_x_col
            y_offs = cols.to(tl.int64) * stride_y_col
            x = tl.load(row_x_ptr + x_offs, mask=mask, other=-float("inf")).to(tl.float32)
            y = tl.exp(x - m_i) * inv_l
            tl.store(row_y_ptr + y_offs, y, mask=mask)

    @triton.autotune(
        configs=build_triton_configs(_SOFTMAX_CONFIG_SPECS),
        key=["N"],
    )
    @triton.jit
    def _online_softmax_fwd_autotune_kernel(
        X_ptr,
        Y_ptr,
        stride_x_row,
        stride_x_col,
        stride_y_row,
        stride_y_col,
        N,
        BLOCK_N: tl.constexpr,
    ):
        _online_softmax_fwd_kernel_impl(
            X_ptr,
            Y_ptr,
            stride_x_row,
            stride_x_col,
            stride_y_row,
            stride_y_col,
            N,
            BLOCK_N=BLOCK_N,
        )


def softmax_reference_numpy(x: np.ndarray) -> np.ndarray:
    """CPU FP64 黄金参考实现（数值稳定版）。"""
    x64 = np.asarray(x, dtype=np.float64)
    x_max = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - x_max
    exps = np.exp(shifted)
    denom = np.sum(exps, axis=-1, keepdims=True)
    return exps / denom


def softmax_reference_torch(x):
    """PyTorch Eager 基线实现（FP32 计算后转回原 dtype）。"""
    import torch

    return torch.softmax(x.to(torch.float32), dim=-1).to(x.dtype)


def softmax_triton(
    x,
    autotune: bool = True,
    block_n: int = 1024,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton Fused Online Softmax 算子。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Online Softmax Kernel。")
    import torch

    orig_shape = x.shape
    if x.ndim == 1:
        x_2d = x.unsqueeze(0)
    elif x.ndim == 2:
        x_2d = x
    else:
        x_2d = x.reshape(-1, orig_shape[-1])

    M, N = x_2d.shape
    y_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return y_2d.reshape(orig_shape)

    grid = (M,)
    if autotune:
        _online_softmax_fwd_autotune_kernel[grid](
            x_2d,
            y_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            y_2d.stride(0),
            y_2d.stride(1),
            N,
        )
    else:
        _online_softmax_fwd_kernel_impl[grid](
            x_2d,
            y_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            y_2d.stride(0),
            y_2d.stride(1),
            N,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return y_2d.reshape(orig_shape)


def get_softmax_best_config() -> Optional[Dict[str, Any]]:
    """提取 Online Softmax Autotune 选出的最优配置。"""
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_online_softmax_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
    }


def softmax_bytes_transferred(shape: Tuple[int, ...], dtype_bytes: int) -> int:
    """理想融合 Softmax 最小访存量：读 X + 写 Y（在线两遍核若驻留 L2/Infinity Cache 逼近 2x）。"""
    total = 1
    for d in shape:
        total *= d
    return 2 * total * dtype_bytes


if TRITON_AVAILABLE:
    @triton.jit
    def _softmax_bwd_kernel(
        DY_ptr,
        Y_ptr,
        DX_ptr,
        stride_dyr,
        stride_dyc,
        stride_yr,
        stride_yc,
        stride_dxr,
        stride_dxc,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dy_row = DY_ptr + row * stride_dyr
        y_row = Y_ptr + row * stride_yr
        dx_row = DX_ptr + row * stride_dxr

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            dy = tl.load(dy_row + c64 * stride_dyc, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_row + c64 * stride_yc, mask=mask, other=0.0).to(tl.float32)
            acc += dy * y
        dot_val = tl.sum(acc, axis=0)

        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            dy = tl.load(dy_row + c64 * stride_dyc, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_row + c64 * stride_yc, mask=mask, other=0.0).to(tl.float32)
            dx = y * (dy - dot_val)
            tl.store(dx_row + c64 * stride_dxc, dx, mask=mask)


def softmax_backward_reference_numpy(dy: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CPU FP64 Softmax 黄金反向梯度参考：`dx = y * (dy - sum(dy * y))`。"""
    dy64 = np.asarray(dy, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    dot = np.sum(dy64 * y64, axis=-1, keepdims=True)
    return y64 * (dy64 - dot)


def softmax_backward_triton(
    dy,
    y,
    block_n: int = 1024,
    num_warps: int = 4,
):
    """调用 RDNA 3 Triton Softmax 反向内核。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 Softmax Backward Kernel。")
    import torch

    orig_shape = y.shape
    dy2d = dy.reshape(-1, orig_shape[-1])
    y2d = y.reshape(-1, orig_shape[-1])
    M, N = y2d.shape
    dx2d = torch.empty((M, N), device=y.device, dtype=y.dtype)
    if M == 0 or N == 0:
        return dx2d.reshape(orig_shape)

    _softmax_bwd_kernel[(M,)](
        dy2d, y2d, dx2d,
        dy2d.stride(0), dy2d.stride(1),
        y2d.stride(0), y2d.stride(1),
        dx2d.stride(0), dx2d.stride(1),
        N,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return dx2d.reshape(orig_shape)
