"""Fused Residual-Add + RMSNorm 融合算子（RDNA 3 gfx1100 Wave32）。

在标准 Pre-Norm Transformer Block 中，每层存在两次 `residual = residual + sublayer_out; y = rmsnorm(residual, w)`。
传统拆分实现需要 5 次全张量 HBM 读写（读 x + 读 res + 写 res_new + 读 res_new + 写 y）；
本融合核在单次 Launch 内完成残差相加、更新残差流与 RMS 归一化，将 HBM 流量压至 4 次（读 x/res + 写 res_new/y），
同时消灭两次 Kernel Launch 开销，原生支持 HIP Graph 捕获。
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_residual_rmsnorm_kernel(
        X_ptr,
        Res_ptr,
        W_ptr,
        Out_res_ptr,
        Y_ptr,
        stride_xr,
        stride_xc,
        stride_rr,
        stride_rc,
        stride_w,
        stride_orr,
        stride_orc,
        stride_yr,
        stride_yc,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = X_ptr + row * stride_xr
        r_row = Res_ptr + row * stride_rr
        or_row = Out_res_ptr + row * stride_orr
        y_row = Y_ptr + row * stride_yr

        # Pass 1: 融合计算 h = x + res，写回新残差流并累加平方和
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            x = tl.load(x_row + c64 * stride_xc, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_row + c64 * stride_rc, mask=mask, other=0.0).to(tl.float32)
            h = x + r
            tl.store(or_row + c64 * stride_orc, h, mask=mask)
            acc += h * h

        rstd = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)

        # Pass 2: 利用刚驻留 L1/L2/Infinity Cache 的新残差流完成归一化输出
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            c64 = cols.to(tl.int64)
            h = tl.load(or_row + c64 * stride_orc, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + c64 * stride_w, mask=mask, other=0.0).to(tl.float32)
            tl.store(y_row + c64 * stride_yc, h * rstd * w, mask=mask)


def fused_residual_rmsnorm_reference_numpy(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """CPU FP64 黄金参考实现，返回 `(y, updated_residual)`。"""
    h = np.asarray(x, dtype=np.float64) + np.asarray(residual, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    rstd = 1.0 / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + float(eps))
    return (h * rstd) * w, h


def fused_residual_rmsnorm_triton(
    x,
    residual,
    weight,
    eps: float = 1e-6,
    block_n: int = 1024,
    num_warps: int = 8,
    inplace_residual: bool = False,
):
    """调用 RDNA 3 Fused Residual-Add + RMSNorm，返回 `(y, updated_residual)`。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 Fused Residual-RMSNorm。")
    import torch

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    r2d = residual.reshape(-1, orig_shape[-1])
    M, N = x2d.shape
    out_r2d = r2d if inplace_residual else torch.empty_like(r2d)
    y2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return y2d.reshape(orig_shape), out_r2d.reshape(orig_shape)

    _fused_residual_rmsnorm_kernel[(M,)](
        x2d, r2d, weight, out_r2d, y2d,
        x2d.stride(0), x2d.stride(1),
        r2d.stride(0), r2d.stride(1),
        weight.stride(0),
        out_r2d.stride(0), out_r2d.stride(1),
        y2d.stride(0), y2d.stride(1),
        N, float(eps),
        BLOCK_N=block_n,
        num_warps=num_warps,
        waves_per_eu=1,
    )
    return y2d.reshape(orig_shape), out_r2d.reshape(orig_shape)
