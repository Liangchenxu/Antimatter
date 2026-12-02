"""Fused RMSNorm 算子（RDNA 3 gfx1100 Wave32 优化 + 参考实现）。

特性：
- 单次 HBM 读写融合：相比 PyTorch Eager (`pow -> mean -> rsqrt -> mul -> mul`) 降低约 50% 访存流量；
- 兼容任意 2D/3D 形状、非 2 的幂次隐藏维（如 3071 / 4097 / 8193）以及非连续大跨度 Stride；
- 支持 `BLOCK_N` 分块循环，隐藏维超出单块容量时不会崩溃；
- 内部累加严格采用 FP32，输出转换回原精度；同时提供 FP64 黄金参考用于差分模糊测试。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _RMSNORM_CONFIG_SPECS: List[Dict[str, Any]] = [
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
    def _rmsnorm_fwd_kernel_impl(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_x_col,
        stride_w,
        stride_y_row,
        stride_y_col,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x_ptr = X_ptr + row * stride_x_row
        row_y_ptr = Y_ptr + row * stride_y_row

        # 第一遍扫描：使用 FP32 累加平方和，支持任意 N（含非 2 的幂次）及任意大跨度 stride
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            col_offs = cols.to(tl.int64) * stride_x_col
            x = tl.load(row_x_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * x

        mean_sq = tl.sum(acc, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)

        # 第二遍扫描：应用归一化与权重缩放
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x_offs = cols.to(tl.int64) * stride_x_col
            w_offs = cols.to(tl.int64) * stride_w
            y_offs = cols.to(tl.int64) * stride_y_col
            x = tl.load(row_x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + w_offs, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd * w
            tl.store(row_y_ptr + y_offs, y, mask=mask)

    @triton.autotune(
        configs=build_triton_configs(_RMSNORM_CONFIG_SPECS),
        key=["N"],
    )
    @triton.jit
    def _rmsnorm_fwd_autotune_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_x_col,
        stride_w,
        stride_y_row,
        stride_y_col,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        _rmsnorm_fwd_kernel_impl(
            X_ptr,
            W_ptr,
            Y_ptr,
            stride_x_row,
            stride_x_col,
            stride_w,
            stride_y_row,
            stride_y_col,
            N,
            eps,
            BLOCK_N=BLOCK_N,
        )


def rmsnorm_reference_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """CPU FP64 黄金参考实现（用于差分模糊测试 Oracle）。"""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + float(eps))
    return (x64 * rstd) * w64


def rmsnorm_reference_torch(x, weight, eps: float = 1e-6):
    """PyTorch Eager 基线实现（FP32 中间累加，返回原 dtype）。"""
    import torch

    x32 = x.to(torch.float32)
    w32 = weight.to(torch.float32)
    mean_sq = x32.pow(2).mean(dim=-1, keepdim=True)
    y32 = x32 * torch.rsqrt(mean_sq + eps) * w32
    return y32.to(x.dtype)


def rmsnorm_triton(
    x,
    weight,
    eps: float = 1e-6,
    autotune: bool = True,
    block_n: int = 1024,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton Fused RMSNorm 算子，支持非连续 2D 输入与任意大跨度 stride。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Fused RMSNorm Kernel。")
    import torch

    orig_shape = x.shape
    if x.ndim == 1:
        x_2d = x.unsqueeze(0)
    elif x.ndim == 2:
        x_2d = x
    else:
        # 若为 3D+ 且前导维连续则视图展开，否则仅在无法直接展平时连续化
        x_2d = x.reshape(-1, orig_shape[-1])

    M, N = x_2d.shape
    y_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)

    if M == 0 or N == 0:
        return y_2d.reshape(orig_shape)

    grid = (M,)
    if autotune:
        _rmsnorm_fwd_autotune_kernel[grid](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            y_2d.stride(0),
            y_2d.stride(1),
            N,
            float(eps),
        )
    else:
        _rmsnorm_fwd_kernel_impl[grid](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            y_2d.stride(0),
            y_2d.stride(1),
            N,
            float(eps),
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return y_2d.reshape(orig_shape)


def get_rmsnorm_best_config() -> Optional[Dict[str, Any]]:
    """提取 Triton Autotune 选出的最优配置。"""
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_rmsnorm_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
    }


def rmsnorm_bytes_transferred(shape: Tuple[int, ...], dtype_bytes: int) -> int:
    """计算理想融合 RMSNorm 的 HBM 有效读写字节数：读 X + 读 W + 写 Y。"""
    n = shape[-1]
    total_elems = 1
    for d in shape:
        total_elems *= d
    return (2 * total_elems + n) * dtype_bytes


if TRITON_AVAILABLE:
    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        DX_ptr,
        DW_partial_ptr,
        stride_dyr,
        stride_dyc,
        stride_xr,
        stride_xc,
        stride_w,
        stride_dxr,
        stride_dxc,
        stride_dwr,
        stride_dwc,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dy_row = DY_ptr + row * stride_dyr
        x_row = X_ptr + row * stride_xr
        dx_row = DX_ptr + row * stride_dxr
        dw_row = DW_partial_ptr + row * stride_dwr

        # Pass 1: 计算 mean(x^2) 与 mean(dy * w * x)
        sum_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        sum_dywx = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            x = tl.load(x_row + c64 * stride_xc, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + c64 * stride_dyc, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + c64 * stride_w, mask=mask, other=0.0).to(tl.float32)
            sum_sq += x * x
            sum_dywx += (dy * w) * x

        mean_sq = tl.sum(sum_sq, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        coeff = (tl.sum(sum_dywx, axis=0) / N) * (rstd * rstd * rstd)

        # Pass 2: 写回 dx 与每行对 dw 的局部贡献
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            x = tl.load(x_row + c64 * stride_xc, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + c64 * stride_dyc, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + c64 * stride_w, mask=mask, other=0.0).to(tl.float32)
            dx = (dy * w) * rstd - x * coeff
            dw_part = dy * (x * rstd)
            tl.store(dx_row + c64 * stride_dxc, dx, mask=mask)
            tl.store(dw_row + c64 * stride_dwc, dw_part, mask=mask)


def rmsnorm_backward_reference_numpy(
    dy: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """CPU FP64 RMSNorm 黄金反向梯度参考，返回 `(dx, dw)`。"""
    dy64 = np.asarray(dy, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + float(eps))
    dyw = dy64 * w64
    mean_dywx = np.mean(dyw * x64, axis=-1, keepdims=True)
    dx = dyw * rstd - x64 * mean_dywx * (rstd ** 3)
    reduce_axes = tuple(range(x64.ndim - 1))
    dw = np.sum(dy64 * (x64 * rstd), axis=reduce_axes)
    return dx, dw


def rmsnorm_backward_triton(
    dy,
    x,
    weight,
    eps: float = 1e-6,
    block_n: int = 1024,
    num_warps: int = 4,
):
    """调用 RDNA 3 Triton Fused RMSNorm 反向内核，返回 `(dx, dw)`。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 RMSNorm Backward Kernel。")
    import torch

    orig_shape = x.shape
    dy2d = dy.reshape(-1, orig_shape[-1])
    x2d = x.reshape(-1, orig_shape[-1])
    M, N = x2d.shape
    dx2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
    dw_partial = torch.empty((M, N), device=x.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return dx2d.reshape(orig_shape), torch.zeros_like(weight)

    _rmsnorm_bwd_dx_kernel[(M,)](
        dy2d, x2d, weight, dx2d, dw_partial,
        dy2d.stride(0), dy2d.stride(1),
        x2d.stride(0), x2d.stride(1),
        weight.stride(0),
        dx2d.stride(0), dx2d.stride(1),
        dw_partial.stride(0), dw_partial.stride(1),
        N, float(eps),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    dw = dw_partial.sum(dim=0).to(weight.dtype)
    return dx2d.reshape(orig_shape), dw
