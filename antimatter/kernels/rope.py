"""Fused RoPE (Rotary Position Embedding) 算子（RDNA 3 gfx1100 Wave32 优化）。

特性：
- 专为 32K ~ 256K 超长上下文设计的半维配对旋转融合内核（NeoX 风格：前半维与后半维配对）；
- 支持 64-bit 显存偏移计算（避免 256K 长序列下 `(B, S, H, D)` 出现 int32 索引溢出）；
- 支持任意非连续大跨度 stride 与非 2 的幂次 `head_dim`（只要为偶数）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from antimatter.kernels import TRITON_AVAILABLE, build_triton_configs

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    _ROPE_CONFIG_SPECS: List[Dict[str, Any]] = [
        {"kwargs": {"BLOCK_H": 1, "BLOCK_D": 64}, "num_warps": 2, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 2, "BLOCK_D": 64}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 4, "BLOCK_D": 64}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 4, "BLOCK_D": 64}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 8, "BLOCK_D": 64}, "num_warps": 4, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 8, "BLOCK_D": 64}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 4, "BLOCK_D": 128}, "num_warps": 8, "num_stages": 1},
        {"kwargs": {"BLOCK_H": 8, "BLOCK_D": 128}, "num_warps": 8, "num_stages": 2},
    ]

    @triton.jit
    def _rope_fwd_kernel_impl(
        X_ptr,
        Cos_ptr,
        Sin_ptr,
        Y_ptr,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_xd,
        stride_cs,
        stride_cd,
        stride_yb,
        stride_ys,
        stride_yh,
        stride_yd,
        S,
        H,
        HALF_D,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)

        b = pid_bs // S
        s = pid_bs % S

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H

        base_x = X_ptr + b * stride_xb + s * stride_xs
        base_y = Y_ptr + b * stride_yb + s * stride_ys
        base_cos = Cos_ptr + s * stride_cs
        base_sin = Sin_ptr + s * stride_cs

        for d_start in range(0, HALF_D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HALF_D
            mask_2d = h_mask[:, None] & d_mask[None, :]

            cos_v = tl.load(
                base_cos + d_offs.to(tl.int64) * stride_cd,
                mask=d_mask,
                other=1.0,
            ).to(tl.float32)
            sin_v = tl.load(
                base_sin + d_offs.to(tl.int64) * stride_cd,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)

            x1_offs = (
                h_offs[:, None].to(tl.int64) * stride_xh
                + d_offs[None, :].to(tl.int64) * stride_xd
            )
            x2_offs = (
                h_offs[:, None].to(tl.int64) * stride_xh
                + (d_offs[None, :] + HALF_D).to(tl.int64) * stride_xd
            )

            x1 = tl.load(base_x + x1_offs, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(base_x + x2_offs, mask=mask_2d, other=0.0).to(tl.float32)

            y1 = x1 * cos_v[None, :] - x2 * sin_v[None, :]
            y2 = x2 * cos_v[None, :] + x1 * sin_v[None, :]

            y1_offs = (
                h_offs[:, None].to(tl.int64) * stride_yh
                + d_offs[None, :].to(tl.int64) * stride_yd
            )
            y2_offs = (
                h_offs[:, None].to(tl.int64) * stride_yh
                + (d_offs[None, :] + HALF_D).to(tl.int64) * stride_yd
            )
            tl.store(base_y + y1_offs, y1, mask=mask_2d)
            tl.store(base_y + y2_offs, y2, mask=mask_2d)

    @triton.autotune(
        configs=build_triton_configs(_ROPE_CONFIG_SPECS),
        key=["S", "H", "HALF_D"],
    )
    @triton.jit
    def _rope_fwd_autotune_kernel(
        X_ptr,
        Cos_ptr,
        Sin_ptr,
        Y_ptr,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_xd,
        stride_cs,
        stride_cd,
        stride_yb,
        stride_ys,
        stride_yh,
        stride_yd,
        S,
        H,
        HALF_D,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rope_fwd_kernel_impl(
            X_ptr,
            Cos_ptr,
            Sin_ptr,
            Y_ptr,
            stride_xb,
            stride_xs,
            stride_xh,
            stride_xd,
            stride_cs,
            stride_cd,
            stride_yb,
            stride_ys,
            stride_yh,
            stride_yd,
            S,
            H,
            HALF_D,
            BLOCK_H=BLOCK_H,
            BLOCK_D=BLOCK_D,
        )


def build_rope_cache_numpy(
    seq_len: int,
    head_dim: int,
    base: float = 500000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """生成 FP64 精度 cos/sin 旋转缓存（默认 base=500000 对齐 Llama-3 超长上下文）。"""
    assert head_dim % 2 == 0, "RoPE 要求 head_dim 为偶数"
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))
    pos = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def rope_reference_numpy(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """CPU FP64 黄金参考实现。输入 x 形状为 [B, S, H, D]，cos/sin 为 [S, D/2]。"""
    x64 = np.asarray(x, dtype=np.float64)
    c64 = np.asarray(cos, dtype=np.float64)[None, :, None, :]
    s64 = np.asarray(sin, dtype=np.float64)[None, :, None, :]
    half = x64.shape[-1] // 2
    x1 = x64[..., :half]
    x2 = x64[..., half:]
    y1 = x1 * c64 - x2 * s64
    y2 = x2 * c64 + x1 * s64
    return np.concatenate([y1, y2], axis=-1)


def rope_reference_torch(x, cos, sin):
    """PyTorch Eager 基线实现。输入 x: [B, S, H, D]，cos/sin: [S, D/2]。"""
    import torch

    x32 = x.to(torch.float32)
    c32 = cos.to(torch.float32).unsqueeze(0).unsqueeze(2)
    s32 = sin.to(torch.float32).unsqueeze(0).unsqueeze(2)
    half = x32.shape[-1] // 2
    x1 = x32[..., :half]
    x2 = x32[..., half:]
    y1 = x1 * c32 - x2 * s32
    y2 = x2 * c32 + x1 * s32
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


def rope_triton(
    x,
    cos,
    sin,
    autotune: bool = True,
    block_h: int = 4,
    block_d: int = 64,
    num_warps: int = 4,
    num_stages: int = 1,
):
    """调用 RDNA 3 Triton Fused RoPE 算子。"""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton 未安装，无法执行 GPU Fused RoPE Kernel。")
    import torch

    assert x.ndim == 4, f"期望 4D 张量 [B, S, H, D]，实际为 {x.shape}"
    B, S, H, D = x.shape
    assert D % 2 == 0, f"RoPE 要求 head_dim 为偶数，实际为 {D}"
    half_d = D // 2

    y = torch.empty((B, S, H, D), device=x.device, dtype=x.dtype)
    if B == 0 or S == 0 or H == 0 or D == 0:
        return y

    if autotune:
        grid = lambda meta: (B * S, triton.cdiv(H, meta["BLOCK_H"]))
        _rope_fwd_autotune_kernel[grid](
            x,
            cos,
            sin,
            y,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            cos.stride(0),
            cos.stride(1),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            y.stride(3),
            S,
            H,
            half_d,
        )
    else:
        grid = (B * S, triton.cdiv(H, block_h))
        _rope_fwd_kernel_impl[grid](
            x,
            cos,
            sin,
            y,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            cos.stride(0),
            cos.stride(1),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            y.stride(3),
            S,
            H,
            half_d,
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return y


def get_rope_best_config() -> Optional[Dict[str, Any]]:
    """提取 RoPE Autotune 选出的最优配置。"""
    if not TRITON_AVAILABLE:
        return None
    best = getattr(_rope_fwd_autotune_kernel, "best_config", None)
    if best is None:
        return None
    return {
        "kwargs": dict(best.kwargs),
        "num_warps": int(best.num_warps),
        "num_stages": int(best.num_stages),
    }


def rope_bytes_transferred(shape: Tuple[int, int, int, int], dtype_bytes: int) -> int:
    """理想融合 RoPE 访存量：读 X + 写 Y + 读 cos/sin 缓存。"""
    B, S, H, D = shape
    x_bytes = B * S * H * D * dtype_bytes
    cs_bytes = 2 * S * (D // 2) * dtype_bytes
    return 2 * x_bytes + cs_bytes


def rope_backward_reference_numpy(
    dy: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """CPU FP64 RoPE 黄金反向梯度参考（正交旋转矩阵转置等价于 -sin 逆旋转）。"""
    return rope_reference_numpy(dy, cos, -np.asarray(sin, dtype=np.float64))


def rope_backward_triton(
    dy,
    cos,
    sin,
    autotune: bool = False,
    block_h: int = 4,
    block_d: int = 64,
    num_warps: int = 4,
):
    """调用 RDNA 3 Triton Fused RoPE 反向算子（利用旋转正交性以 -sin 零额外内核开销复算）。"""
    return rope_triton(
        dy,
        cos,
        -sin,
        autotune=autotune,
        block_h=block_h,
        block_d=block_d,
        num_warps=num_warps,
    )
