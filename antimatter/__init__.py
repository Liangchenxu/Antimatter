"""Antimatter: AMD Radeon Pro W7900 (48GB VRAM, RDNA 3 / gfx1100) 极限显存 Triton 算子引擎。

核心模块：
- telemetry: ROCm/HIP 显存水位监测与硬件指纹采集（对齐 Omni-VRAM MemoryPressure 契约）
- kernels: RDNA 3 Wave32 专属融合 Triton 算子（RMSNorm / RoPE / Online Softmax / FlashAttention / PagedAttention）
- benchmarks: 48GB 临界显存 Roofline 带宽压测与 32K~256K 超长上下文 Autotune 调优
- fuzz: Wave32 vs Reference 跨架构高并发差分模糊测试与 Edge-Case 语料取证
- corpus: XERJ 生态语料清单封装与 SHA-256 完整性校验
- viz: 300-DPI 科研级可视化图表生成
"""

from __future__ import annotations

__version__ = "0.3.0"
__all__ = ["__version__"]
