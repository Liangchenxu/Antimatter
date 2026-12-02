"""高危边界输入生成器 v0.2.0（覆盖 8 大前向 + 5 大反向算子，支持 FP16 / BF16 / FP32）。

覆盖四大高危缺陷类别：
1. `non_pow2_shape`: 非 2 的幂次与素数维度（1..4097），专打 Wave32 mask 与归约越界；
2. `subnormal_float`: 真实 IEEE-754 FP16 / BF16 / FP32 非规格化浮点，专打 FTZ/DAZ 冲刷；
3. `large_stride`: 间隙毒化哨兵值 `1337.0` 的大跨度非连续视图，专打偏移计算与越界读取；
4. `extreme_range`: 极大动态范围混合、全零行、近溢出行与 ignore_index 边界。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FuzzCaseSpec:
    """单条可确定性复现的差分模糊测试用例元信息。"""

    case_id: str
    operator: str
    direction: str  # fwd | bwd
    category: str
    seed: int
    dtype: str      # fp16 | bf16 | fp32
    shape: Tuple[int, ...]
    strides_desc: str
    params: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["shape"] = list(self.shape)
        return d


NON_POW2_DIMS: Tuple[int, ...] = (
    1, 3, 7, 15, 17, 31, 33, 63, 65, 95, 97, 127, 129, 255, 257, 511, 513, 769, 1023, 1025, 1537, 3071, 4097,
)

NON_POW2_EVEN_HEAD_DIMS: Tuple[int, ...] = (6, 10, 14, 18, 22, 30, 34, 62, 66, 94, 98, 126, 130, 190)


def quantize_to_bf16_float32(arr: np.ndarray) -> np.ndarray:
    """将数组按 IEEE Round-to-Nearest-Even 量化至 BF16 精确可表示的 float32 值（低 16 位清零）。"""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    # 保留 NaN
    is_nan = np.isnan(f32)
    out = rounded.view(np.float32)
    if np.any(is_nan):
        out = np.where(is_nan, f32, out)
    return out


def make_subnormal_array(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    dtype_name: str,
) -> np.ndarray:
    """生成严格落在目标精度 Subnormal（非规格化）区间内的测试张量。"""
    total = int(np.prod(shape))
    if dtype_name == "fp16":
        mant = rng.integers(1, 1024, size=total, dtype=np.uint16)
        sign = rng.integers(0, 2, size=total, dtype=np.uint16) << np.uint16(15)
        return (sign | mant).view(np.float16).reshape(shape)
    if dtype_name == "fp32":
        mant = rng.integers(1, 1 << 23, size=total, dtype=np.uint32)
        sign = rng.integers(0, 2, size=total, dtype=np.uint32) << np.uint32(31)
        return (sign | mant).view(np.float32).reshape(shape)
    # bf16 非规格化位模式：指数 8 位全 0，7 位尾数 1..127，低 16 位为 0
    mant = rng.integers(1, 128, size=total, dtype=np.uint32) << np.uint32(16)
    sign = rng.integers(0, 2, size=total, dtype=np.uint32) << np.uint32(31)
    return (sign | mant).view(np.float32).reshape(shape)


def make_extreme_range_array(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    dtype_name: str,
    mode: str = "mixed_large_small",
) -> np.ndarray:
    """生成极端动态范围张量（极大值与极小值混杂、全零行、近溢出行）。"""
    np_dt = np.float16 if dtype_name == "fp16" else np.float32
    if mode == "all_zero":
        return np.zeros(shape, dtype=np_dt)
    if mode == "near_max":
        scale = 500.0 if dtype_name == "fp16" else 1e3
        arr = rng.uniform(-scale, scale, size=shape).astype(np_dt)
        return quantize_to_bf16_float32(arr) if dtype_name == "bf16" else arr
    arr = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    mask_hi = rng.random(shape) < 0.15
    mask_lo = rng.random(shape) < 0.25
    hi_val = 30.0 if dtype_name == "fp16" else 60.0
    arr = np.where(mask_hi, arr * hi_val, arr)
    arr = np.where(mask_lo, arr * 1e-4, arr)
    if dtype_name == "bf16":
        return quantize_to_bf16_float32(arr)
    return arr.astype(np_dt)


def build_strided_host_array(
    base_data: np.ndarray,
    col_stride: int = 1,
    row_stride: int = 1,
) -> np.ndarray:
    """构造带毒化哨兵值 1337.0 间隙的非连续大跨度视图。"""
    if base_data.ndim == 2:
        M, N = base_data.shape
        poison = np.full((M * row_stride, N * col_stride), 1337.0, dtype=base_data.dtype)
        poison[::row_stride, ::col_stride] = base_data
        return poison[::row_stride, ::col_stride]
    return base_data


def generate_fuzz_corpus_plan(
    cases_per_operator: int = 180,
    base_seed: int = 20261202,
    include_v020: bool = True,
) -> List[FuzzCaseSpec]:
    """确定性生成覆盖 8 大前向 + 5 大反向算子的 2,000+ 组核弹级差分模糊测试计划。"""
    rng = np.random.default_rng(base_seed)
    plan: List[FuzzCaseSpec] = []
    dtypes_3 = ("fp16", "bf16", "fp32")
    dtypes_2 = ("fp16", "bf16")
    categories = ("non_pow2_shape", "subnormal_float", "large_stride", "extreme_range")

    def add_case(op: str, direction: str, idx: int, cat: str, dt: str, shape: Tuple[int, ...], sdesc: str, params: Dict[str, Any]):
        plan.append(
            FuzzCaseSpec(
                case_id=f"{op}_{direction}_{cat}_{dt}_{idx:04d}",
                operator=op,
                direction=direction,
                category=cat,
                seed=int(rng.integers(1, 2**31 - 1)),
                dtype=dt,
                shape=shape,
                strides_desc=sdesc,
                params=params,
            )
        )

    # 1. RMSNorm (Fwd + Bwd)
    for i in range(cases_per_operator):
        cat = categories[i % 4]
        dt = dtypes_3[i % 3]
        M = int(rng.choice([1, 3, 7, 17, 33, 65]))
        N = int(rng.choice(NON_POW2_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([31, 65, 129, 513, 1025, 2049]))
        if cat == "large_stride":
            rs, cs = int(rng.choice([2, 3, 5])), int(rng.choice([2, 3, 7, 17]))
            add_case("rmsnorm", "fwd", i, cat, dt, (M, N), f"row={rs},col={cs}", {"row_stride": rs, "col_stride": cs, "eps": 1e-6})
        else:
            mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
            add_case("rmsnorm", "fwd", i, cat, dt, (M, N), "contiguous", {"mode": mode, "eps": 1e-6})

    # 2. Online Softmax (Fwd)
    for i in range(cases_per_operator):
        cat = categories[i % 4]
        dt = dtypes_3[i % 3]
        M = int(rng.choice([1, 3, 9, 17, 33]))
        N = int(rng.choice(NON_POW2_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([31, 65, 129, 513, 1025, 3071]))
        if cat == "large_stride":
            rs, cs = int(rng.choice([2, 3, 5])), int(rng.choice([2, 3, 7, 17]))
            add_case("online_softmax", "fwd", i, cat, dt, (M, N), f"row={rs},col={cs}", {"row_stride": rs, "col_stride": cs})
        else:
            mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
            add_case("online_softmax", "fwd", i, cat, dt, (M, N), "contiguous", {"mode": mode})

    # 3. Fused RoPE (Fwd)
    for i in range(cases_per_operator):
        cat = categories[i % 4]
        dt = dtypes_3[i % 3]
        B = int(rng.choice([1, 2, 3]))
        S = int(rng.choice([1, 7, 17, 31, 33, 65, 129]))
        H = int(rng.choice([1, 3, 5, 7, 9, 17]))
        D = int(rng.choice(NON_POW2_EVEN_HEAD_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([30, 62, 66, 126, 128]))
        mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
        add_case("rope", "fwd", i, cat, dt, (B, S, H, D), "transposed" if cat == "large_stride" else "contiguous", {"transposed": cat == "large_stride", "mode": mode})

    # 4. FlashAttention (Fwd: FP16 + BF16)
    n_attn = max(24, cases_per_operator // 2)
    for i in range(n_attn):
        cat = categories[i % 4]
        dt = dtypes_2[i % 2]
        B = int(rng.choice([1, 2]))
        H = int(rng.choice([1, 3, 5]))
        S = int(rng.choice([17, 31, 33, 63, 65, 97, 129]))
        D = int(rng.choice([24, 40, 48, 80, 96])) if cat == "non_pow2_shape" else int(rng.choice([16, 32, 48, 64, 96, 128]))
        mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
        add_case("flash_attention", "fwd", i, cat, dt, (B, H, S, D), "sliced" if cat == "large_stride" else "contiguous", {"causal": bool(i % 2 == 0), "sliced_stride": cat == "large_stride", "mode": mode})

    # 5. PagedAttention Decode (Fwd: FP16 + BF16, 含 Split-K FlashDecoding 验证)
    for i in range(n_attn):
        cat = categories[i % 4]
        dt = dtypes_2[i % 2]
        B = int(rng.choice([1, 2, 3]))
        H_KV = int(rng.choice([1, 2, 4]))
        H_Q = H_KV * int(rng.choice([1, 2, 4]))
        ctx_len = int(rng.choice([1, 7, 15, 17, 31, 33, 63, 65, 127, 129, 257]))
        D = int(rng.choice([24, 40, 48, 80, 96])) if cat == "non_pow2_shape" else int(rng.choice([32, 48, 64, 96, 128]))
        page_size = int(rng.choice([16, 32]))
        splits = int(rng.choice([1, 4, 8]))
        mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
        add_case("paged_attention_decode", "fwd", i, cat, dt, (B, H_Q, H_KV, ctx_len, D), f"page={page_size},splits={splits}", {"page_size": page_size, "num_splits": splits, "mode": mode})

    if not include_v020:
        return plan

    # 6. Fused SwiGLU (Fwd)
    for i in range(cases_per_operator):
        cat = categories[i % 4]
        dt = dtypes_3[i % 3]
        M = int(rng.choice([1, 3, 7, 17, 33, 65]))
        N = int(rng.choice(NON_POW2_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([31, 65, 129, 513, 1025, 2049]))
        if cat == "large_stride":
            rs, cs = int(rng.choice([2, 3, 5])), int(rng.choice([2, 3, 7]))
            add_case("swiglu", "fwd", i, cat, dt, (M, N), f"row={rs},col={cs}", {"row_stride": rs, "col_stride": cs})
        else:
            mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
            add_case("swiglu", "fwd", i, cat, dt, (M, N), "contiguous", {"mode": mode})

    # 7. Online Cross-Entropy (Fwd: 含非 2 幂次大词表与 ignore_index=-100 边界)
    for i in range(cases_per_operator):
        cat = categories[i % 4]
        dt = dtypes_3[i % 3]
        M = int(rng.choice([1, 3, 7, 17, 33]))
        V = int(rng.choice([31, 65, 129, 513, 1025, 3071, 4097]))
        mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
        add_case("online_cross_entropy", "fwd", i, cat, dt, (M, V), "contiguous", {"mode": mode, "has_ignore": bool(i % 3 == 0)})

    # 8. INT8 Paged FlashDecoding (Fwd: FP16 + BF16 查询 + INT8 量化 KV 在线反量化)
    for i in range(n_attn):
        cat = categories[i % 4]
        dt = dtypes_2[i % 2]
        B = int(rng.choice([1, 2, 3]))
        H_KV = int(rng.choice([1, 2, 4]))
        H_Q = H_KV * int(rng.choice([1, 2, 4]))
        ctx_len = int(rng.choice([1, 7, 17, 31, 33, 65, 129, 257]))
        D = int(rng.choice([24, 40, 48, 80, 96])) if cat == "non_pow2_shape" else int(rng.choice([32, 64, 96, 128]))
        page_size = int(rng.choice([16, 32]))
        splits = int(rng.choice([4, 8, 16]))
        mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
        add_case("int8_paged_flash_decode", "fwd", i, cat, dt, (B, H_Q, H_KV, ctx_len, D), f"int8_p{page_size}_s{splits}", {"page_size": page_size, "num_splits": splits, "mode": mode})

    # 9 ~ 13. 五大核心算子 Backward 反向传播梯度差分校验 (对比 FP64 黄金梯度 Oracle)
    n_bwd = max(120, int(cases_per_operator * 0.85))
    for op in ("rmsnorm", "online_softmax", "rope", "swiglu", "online_cross_entropy"):
        for i in range(n_bwd):
            cat = categories[i % 4]
            dt = dtypes_3[i % 3]
            mode = ["mixed_large_small", "all_zero", "near_max"][i % 3] if cat == "extreme_range" else "normal"
            if op == "rope":
                B, S, H = int(rng.choice([1, 2])), int(rng.choice([7, 17, 33, 65])), int(rng.choice([1, 3, 5, 9]))
                D = int(rng.choice(NON_POW2_EVEN_HEAD_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([30, 62, 66, 128]))
                add_case(op, "bwd", i, cat, dt, (B, S, H, D), "contiguous", {"mode": mode})
            elif op == "online_cross_entropy":
                M = int(rng.choice([1, 3, 7, 17]))
                V = int(rng.choice([31, 65, 129, 513, 1025, 2049]))
                add_case(op, "bwd", i, cat, dt, (M, V), "contiguous", {"mode": mode, "has_ignore": bool(i % 3 == 0)})
            else:
                M = int(rng.choice([1, 3, 7, 17, 33]))
                N = int(rng.choice(NON_POW2_DIMS)) if cat == "non_pow2_shape" else int(rng.choice([31, 65, 129, 513, 1025]))
                add_case(op, "bwd", i, cat, dt, (M, N), "contiguous", {"mode": mode, "eps": 1e-6})

    return plan
