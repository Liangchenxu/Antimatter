"""Fused SwiGLU 前向与反向算子（RDNA 3 gfx1100 Wave32 优化 + FP64 黄金参考）。

数学定义：
- Forward: `y = SiLU(gate) * up = (gate * sigmoid(gate)) * up`
- Backward:
    `sig = sigmoid(gate)`
    `dup = dy * gate * sig`
    `dgate = dy * up * sig * (1 + gate * (1 - sig))`

单次融合核将 Eager 模式的 4~5 次 HBM 读写压缩为 1 次融合遍历（读 gate/up，写 y），
支持 FP16 / BF16 / FP32、非 2 的幂次维度与大跨度非连续 Stride（64-bit 寻址）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _SWIGLU_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"BLOCK_N": 256}, "num_warps": 2, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_N": 512}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_N": 1024}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_N": 1024}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_N": 2048}, "num_warps": 4, "num_stages": 1, "waves_per_eu": 1},
        {"kwargs": {"BLOCK_N": 2048}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 2},
        {"kwargs": {"BLOCK_N": 4096}, "num_warps": 8, "num_stages": 1, "waves_per_eu": 1},
        {"kwargs": {"BLOCK_N": 4096}, "num_warps": 8, "num_stages": 2, "waves_per_eu": 0},
    ]

    @triton.jit
    def _swiglu_fwd_impl(
        G_ptr,
        U_ptr,
        Y_ptr,
        stride_gr,
        stride_gc,
        stride_ur,
        stride_uc,
        stride_yr,
        stride_yc,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        c64 = cols.to(tl.int64)

        g = tl.load(G_ptr + row * stride_gr + c64 * stride_gc, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + row * stride_ur + c64 * stride_uc, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(Y_ptr + row * stride_yr + c64 * stride_yc, y, mask=mask)

    @triton.autotune(
        configs=build_triton_configs(_SWIGLU_CONFIG_SPECS),
        key=["N"],
    )
    @triton.jit
    def _swiglu_fwd_autotune_kernel(
        G_ptr,
        U_ptr,
        Y_ptr,
        stride_gr,
        stride_gc,
        stride_ur,
        stride_uc,
        stride_yr,
        stride_yc,
        N,
        BLOCK_N: tl.constexpr,
    ):
        _swiglu_fwd_impl(
            G_ptr,
            U_ptr,
            Y_ptr,
            stride_gr,
            stride_gc,
            stride_ur,
            stride_uc,
            stride_yr,
            stride_yc,
            N,
            BLOCK_N=BLOCK_N,
        )

    @triton.jit
    def _swiglu_bwd_impl(
        DY_ptr,
        G_ptr,
        U_ptr,
        DG_ptr,
        DU_ptr,
        stride_dyr,
        stride_dyc,
        stride_gr,
        stride_gc,
        stride_ur,
        stride_uc,
        stride_dgr,
        stride_dgc,
        stride_dur,
        stride_duc,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        c64 = cols.to(tl.int64)

        dy = tl.load(DY_ptr + row * stride_dyr + c64 * stride_dyc, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row * stride_gr + c64 * stride_gc, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + row * stride_ur + c64 * stride_uc, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dy * silu_g
        # d(silu(g))/dg = sig * (1 + g * (1 - sig))
        dg = dy * u * (sig + silu_g * (1.0 - sig))

        tl.store(DG_ptr + row * stride_dgr + c64 * stride_dgc, dg, mask=mask)
        tl.store(DU_ptr + row * stride_dur + c64 * stride_duc, du, mask=mask)


def _sigmoid_fp64(x: np.ndarray) -> np.ndarray:
    """数值稳定的 FP64 sigmoid（防止大负值 exp 溢出）。"""
    return np.where(
        x >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0))),
        np.exp(np.clip(x, -700.0, 700.0)) / (1.0 + np.exp(np.clip(x, -700.0, 700.0))),
    )


def swiglu_reference_numpy(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """CPU FP64 黄金前向参考实现。"""
    g64 = np.asarray(gate, dtype=np.float64)
    u64 = np.asarray(up, dtype=np.float64)
    return (g64 * _sigmoid_fp64(g64)) * u64


def swiglu_backward_reference_numpy(
    dy: np.ndarray,
    gate: np.ndarray,
    up: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """CPU FP64 黄金反向梯度参考实现，返回 `(dgate, dup)`。"""
    dy64 = np.asarray(dy, dtype=np.float64)
    g64 = np.asarray(gate, dtype=np.float64)
    u64 = np.asarray(up, dtype=np.float64)
    sig = _sigmoid_fp64(g64)
    silu = g64 * sig
    dup = dy64 * silu
    dgate = dy64 * u64 * (sig + silu * (1.0 - sig))
    return dgate, dup


def swiglu_reference_torch(gate, up):
    """PyTorch Eager 基线实现。"""
    import torch.nn.functional as F

    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def swiglu_triton(
    gate,
    up,
    autotune: bool = True,
    block_n: int = 1024,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton Fused SwiGLU 前向算子。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Fused SwiGLU Kernel。")
    import torch

    orig_shape = gate.shape
    g2d = gate.unsqueeze(0) if gate.ndim == 1 else (gate if gate.ndim == 2 else gate.reshape(-1, orig_shape[-1]))
    u2d = up.unsqueeze(0) if up.ndim == 1 else (up if up.ndim == 2 else up.reshape(-1, orig_shape[-1]))
    M, N = g2d.shape
    y2d = torch.empty((M, N), device=gate.device, dtype=gate.dtype)
    if M == 0 or N == 0:
        return y2d.reshape(orig_shape)

    if autotune:
        grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))
        _swiglu_fwd_autotune_kernel[grid](
            g2d, u2d, y2d,
            g2d.stride(0), g2d.stride(1),
            u2d.stride(0), u2d.stride(1),
            y2d.stride(0), y2d.stride(1),
            N,
        )
    else:
        grid = (M, triton.cdiv(N, block_n))
        _swiglu_fwd_impl[grid](
            g2d, u2d, y2d,
            g2d.stride(0), g2d.stride(1),
            u2d.stride(0), u2d.stride(1),
            y2d.stride(0), y2d.stride(1),
            N,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return y2d.reshape(orig_shape)


def swiglu_backward_triton(
    dy,
    gate,
    up,
    block_n: int = 1024,
    num_warps: int = 4,
):
    """调用 RDNA 3 Triton Fused SwiGLU 反向算子，返回 `(dgate, dup)`。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Fused SwiGLU Backward Kernel。")
    import torch

    orig_shape = gate.shape
    dy2d = dy.reshape(-1, orig_shape[-1])
    g2d = gate.reshape(-1, orig_shape[-1])
    u2d = up.reshape(-1, orig_shape[-1])
    M, N = g2d.shape
    dg2d = torch.empty((M, N), device=gate.device, dtype=gate.dtype)
    du2d = torch.empty((M, N), device=gate.device, dtype=gate.dtype)
    if M == 0 or N == 0:
        return dg2d.reshape(orig_shape), du2d.reshape(orig_shape)

    grid = (M, triton.cdiv(N, block_n))
    _swiglu_bwd_impl[grid](
        dy2d, g2d, u2d, dg2d, du2d,
        dy2d.stride(0), dy2d.stride(1),
        g2d.stride(0), g2d.stride(1),
        u2d.stride(0), u2d.stride(1),
        dg2d.stride(0), dg2d.stride(1),
        du2d.stride(0), du2d.stride(1),
        N,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return dg2d.reshape(orig_shape), du2d.reshape(orig_shape)


def get_swiglu_best_config() -> Optional[Dict[str, Any]]:
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_swiglu_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
        "waves_per_eu": getattr(best, "waves_per_eu", None),
    }


def swiglu_bytes_transferred(shape: Tuple[int, ...], dtype_bytes: int) -> int:
    """理想融合 SwiGLU 访存量：读 gate + 读 up + 写 y = 3x。"""
    total = 1
    for d in shape:
        total *= d
    return 3 * total * dtype_bytes
