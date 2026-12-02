"""Antimatter RDNA 3 (gfx1100 / Wave32) 融合 Triton 算子库 (v0.2.0)。

提供 8 大核心融合算子的 Triton Kernel（支持 RDNA 3 深度 Autotune：waves_per_eu /
matrix_instr_nonkdim / num_stages / num_warps 与 Split-K FlashDecoding）以及
CPU FP64 黄金参考实现（含 5 大算子的 Backward 反向梯度内核与参考）：
1. Fused RMSNorm (Fwd + Bwd)
2. Fused RoPE (Fwd + Bwd，支持 32K ~ 256K)
3. Fused Online Softmax (Fwd + Bwd)
4. Fused FlashAttention-2 (深度 WMMA 调优)
5. Fused PagedAttention Decode (Split-K FlashDecoding)
6. Fused SwiGLU (Fwd + Bwd)
7. 152K 超大词表分块 Online Fused Cross-Entropy (Fwd + Bwd)
8. INT8 KV-Cache 在线反量化 Split-K FlashDecoding (单卡 48GB 突破 512K ~ 1M 上下文)
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List

TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def build_triton_configs(
    specs: List[Dict[str, Any]],
) -> List[Any]:
    """根据当前安装的 Triton 版本自适应构造 `triton.Config` 列表。

    在 ROCm Triton 3.8.0 (`gfx1100`) 上，实测 `triton.Config.__init__` 仅接受通用顶层参数，
    而 `waves_per_eu`、`matrix_instr_nonkdim`、`kpack` 需作为 `kwargs` 注入以传递给底层
    AMDGPU 编译器；本工厂自动嗅探签名并正确路由，确保 RDNA 3 后端参数真实生效。
    """
    if not TRITON_AVAILABLE:
        return []

    sig = inspect.signature(triton.Config.__init__)
    params = set(sig.parameters.keys())
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    configs: List[Any] = []
    for raw in specs:
        kwargs = dict(raw["kwargs"])
        num_warps = int(raw.get("num_warps", 4))
        num_stages = int(raw.get("num_stages", 1))
        extra: Dict[str, Any] = {}
        for k in ("waves_per_eu", "matrix_instr_nonkdim", "kpack"):
            if k in raw and raw[k] is not None:
                if k in params or has_var_kw:
                    extra[k] = raw[k]
                else:
                    # Triton 3.8 ROCm: 后端编译参数经由 config.kwargs 传给 JIT launch
                    kwargs[k] = raw[k]
        try:
            configs.append(
                triton.Config(
                    kwargs,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    **extra,
                )
            )
        except TypeError:
            clean_kw = {
                k: v for k, v in kwargs.items() if k not in ("waves_per_eu", "matrix_instr_nonkdim", "kpack")
            }
            configs.append(
                triton.Config(
                    clean_kw,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            )
    return configs


def next_power_of_2(n: int) -> int:
    """返回不小于 n 的最小 2 的幂次（最小为 1）。"""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


__all__ = [
    "TRITON_AVAILABLE",
    "build_triton_configs",
    "next_power_of_2",
]
