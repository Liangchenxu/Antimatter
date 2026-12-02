# Antimatter v0.2.0 架构设计与生态互补说明

## 1. 参考仓库（`_ref/`）分析与生态互补边界

| 前序仓库 | 借鉴规范与工程哲学 | 与 Antimatter 的互补边界（不重复造轮子） |
|---|---|---|
| **Omni-VRAM** | `MemoryPressure` 四级压力分级（`<50% / 50-70% / 70-85% / >=85%`）、微秒级百分位延迟统计、`docs/releases/` 只增不改档案、零 skip 单测标准 | Omni-VRAM 聚焦 NVIDIA CUDA + NVML；Antimatter 聚焦 AMD ROCm/HIP (`gfx1100` 48GB) 的 `ROCmVRAMTelemetry`、8~46.5GB 压舱物注入与 `to_omni_vram_dict()` 生态兼容导出 |
| **bedrock-tricore** | `pyproject.toml` 现代打包规范、`antimatter` CLI 风格、300-DPI Matplotlib 科研图表、`results/` 指标留档 | bedrock-tricore 聚焦 O(1) 无注意力序列算子；Antimatter 聚焦现代 LLM 融合算子在 RDNA 3 48GB 下的 Roofline、ISA 汇编剖析、1M INT8 上下文与端到端 Block 极限压榨 |
| **c2safe-fuzz** | 确定性种子驱动的差分对拍思想、反例取证与诚实披露口径、`/.xerjignore` 配置 | c2safe-fuzz 面向 C → Safe Rust 逐字节 memcmp；Antimatter 拓展至 **RDNA 3 Wave32 Triton GPU Kernel (前向+反向) vs CPU IEEE-754 FP64 Oracle**，支持 FP16/BF16/FP32 精确位级 ULP 偏移、Subnormal FTZ 检测与间隙毒化 Stride 检测 |
| **algo-time-machine** | XERJ Corpus Hub 贡献者徽章与语料标识规范（`CORPUS LIANGCHENXU--ANTIMATTER`）、纯证据驱动报告口径 | 完整生成并 SHA-256 锁定 XERJ 语料清单，支持 `antimatter verify` 离线验真 |

## 2. v0.2.0 系统架构

```mermaid
flowchart TD
    A["本地全自动调度器 scripts/run_cloud_pipeline.py\n(nohup 后台任务 + .rc 短心跳防反代超时)"] -->|"POST /write 同步源码"| B["云端 AMD Radeon PRO W7900D\n48GB GDDR6 ECC · gfx1100 · 96 CU · Wave32 · ROCm 7.14 · Triton 3.8"]
    B --> C["8 大 RDNA 3 融合算子库 antimatter/kernels/\nRMSNorm / RoPE / Softmax / FlashAttn-2 / Split-K PagedAttn\nSwiGLU / 152K Online CE / INT8 1M FlashDecoding + 5 大 Backward"]
    B --> D["底层 ISA 汇编剖析器 antimatter/isa_profiler.py\n解析 .amdgcn: VGPR/SGPR/Spill/v_wmma 密度/LDS Occupancy"]
    B --> E["端到端对抗套件 antimatter/benchmarks/transformer_block.py\nAntimatterTransformerBlock vs Eager vs torch.compile @46.5GB + 热功耗稳态"]
    B --> F["核弹级差分引擎 antimatter/fuzz/differential.py\n2,000+ 组 Fwd+Bwd × FP16/BF16/FP32 vs CPU FP64 Oracle"]
    C & D & E & F -->|"Base64 拉回 G:\Antimatter"| G["300-DPI 科研图表 (fig1 ~ fig8)\nXERJ Corpus Hub 清单 (SHA-256 锁定)"]
```

## 3. RDNA 3 (`gfx1100`) 关键底层优化与创新点

1. **ROCm Triton 3.8.0 后端参数路由 (`waves_per_eu` / `matrix_instr_nonkdim=16`)**：
   通过 `build_triton_configs()` 嗅探 `triton.Config.__init__` 签名，将 `waves_per_eu` 与 `matrix_instr_nonkdim` 自动注入 `kwargs` 传递给底层 AMDGPU 编译器，驱动 `v_wmma_f32_16x16x16_f16` 矩阵核心指令并精细平衡 VGPR 占用与 Wave 驻留率。
2. **Two-Stage Split-K FlashDecoding + INT8 在线反量化**：
   在低 Batch 超长上下文（512K ~ 1M tokens）解码时，将分页 KV 沿页维度切分为 `NUM_SPLITS`（16~64）并行打满 W7900D 的 96 CU / 48 WGP；配合对称 Per-Token/Per-Head INT8 量化，在寄存器内实时反量化（`k_i8 * k_scale`），单卡 48GB 稳健突破 **1M 并发上下文**（同等 FP16 需 >64 GiB 必 OOM）。
3. **152K 超大词表分块 Online Cross-Entropy**：
   以 `O(M)` 额外显存流式计算 Online LogSumExp，彻底消除 PyTorch Eager `log_softmax` 物化 `[M, 152064]` FP32 中间张量引发的 20~40 GiB 显存爆炸与 OOM 悬崖。
4. **AMDGCN `.amdgcn` ISA 汇编铁证剖析**：
   直接从 Triton `CompiledKernel.asm['amdgcn']` 统计 `scratch_load/store` 寄存器溢出指令、`v_wmma_*` 指令占比、VGPR/SGPR/LDS 字节数与理论 Occupancy，用硬件汇编级铁证定量解释各超参配置在 RDNA 3 上的性能分化。
