<div align="center">

# Antimatter (`antimatter-rocm` v0.3.0)

### 面向 AMD Radeon PRO W7900 (48GB VRAM, RDNA 3 / `gfx1100`) 的物理极限 Triton 融合算子库、Zero-Spill AMDGPU ISA 剖析器、1M 上下文 & 128K×152K 显存墙突破引擎与 Wave32 差分模糊测试平台

[![PyPI version](https://img.shields.io/pypi/v/antimatter-rocm?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/antimatter-rocm/)
[![pip install antimatter-rocm](https://img.shields.io/badge/pip_install-antimatter--rocm-3776AB?logo=python&logoColor=white)](https://pypi.org/project/antimatter-rocm/)
[![Publish to PyPI](https://github.com/Liangchenxu/Antimatter/actions/workflows/publish.yml/badge.svg)](https://github.com/Liangchenxu/Antimatter/actions/workflows/publish.yml)
[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Liangchenxu/badge.svg)](https://hub.xerj.org/contributors/Liangchenxu)
![Target GPU](https://img.shields.io/badge/GPU-AMD_Radeon_PRO_W7900D_48GB-ED1C24?logo=amd&logoColor=white)
![Architecture](https://img.shields.io/badge/Arch-RDNA_3_%2F_gfx1100_(Wave32)-1F77B4)
![FlashAttn v3](https://img.shields.io/badge/FlashAttn_v3-64.4_TF%2Fs_(1.32%C3%97_SDPA)-0B8457)
![GQA Decode](https://img.shields.io/badge/GQA_FP16_Decode-717.9_GB%2Fs_(83.1%25)-6C3483)
![46.2GB Graph](https://img.shields.io/badge/46.2GB_HIP_Graph-39.6%C3%97_vs_Eager-EE4C2C)
![Fuzz Verdicts](https://img.shields.io/badge/Wave32_Fuzz-2%2C495_Cases_%7C_0_Crash-brightgreen)
![Tests](https://img.shields.io/badge/Tests-23%2F23_Passing_%7C_0_Skip-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**XERJ 语料标识**：`CORPUS LIANGCHENXU--ANTIMATTER` · **贡献者主页**：<https://hub.xerj.org/contributors/Liangchenxu> · **演进档案**：[v0.1.0](docs/releases/v0.1.0.md) | [v0.2.0](docs/releases/v0.2.0.md) | [v0.3.0](docs/releases/v0.3.0.md)

</div>

---

## 1. 终极实测战报（AMD Radeon PRO W7900D 48GB 真实硬件）

全部数据均直采自真实 **AMD Radeon PRO W7900D (47.984 GiB GDDR6 ECC, `gfx1100`, VBIOS `113-D7070910-100`, 96 CU / 48 WGP, Wave32, 64 KB LDS, PyTorch `2.12.0+rocm7.14.1`, Triton `3.8.0`)**，并由 [corpus/xerj_manifest.json](corpus/xerj_manifest.json) 对全部 **31 份真实产物**完成 SHA-256 锁定：

| 极限维度 | v0.3.0 物理极限实测战果 | 相比基线 / v0.2.0 跃升 | 佐证产物 |
|---|---|---|---|
| **Zero-Spill FlashAttention-2 v3** | 64K Causal 飙至 **`64.37 TFLOP/s`**（32K `63.79 TF/s`, 16K `61.69 TF/s`）；AMDGCN ISA 实证 `WPE=2` 实现严格 **`0-Spill (0 B scratch)`** | **`1.321×`** 反超 ROCm PyTorch SDPA (`48.71 TF/s`)；较 v0.2.0 暴涨 **+29%** | [extreme_v030_gfx1100_48g.csv](results/extreme_v030_gfx1100_48g.csv)<br>[isa_v030_vs_v020_gfx1100.json](results/isa_v030_vs_v020_gfx1100.json) |
| **GQA-Grouped WMMA FP16 Decode** | `B=4, 131K` 撞穿 **`717.92 GB/s`（83.1% 理论峰值，追平 STREAM Triad `713.4 GB/s`！）**；`B=1, 262K` 仅 **`1.542 ms` (`696.26 GB/s`)** | **`10.40×`** vs 单 Split；全 Batch (`B=1~8`) 零倒挂稳居 `~700 GB/s` | [fig9_v030_gqa_flashv3_leap_gfx1100.png](results/fig9_v030_gqa_flashv3_leap_gfx1100.png) |
| **GQA-Grouped INT8 512K~1M 上下文** | `B=1 @ 1M` 首破 8ms：**`7.94 ms`**；`B=8 @ 512K` **`296.56 GB/s`**；单卡 48GB 稳跑 **`B=20 @ 1M`（41.12 GiB，等价 FP16 80 GiB 必 OOM！）** | 较 v0.2.0 全线再提速 **`1.19× ~ 1.35×`**（`B=20 @ 1M`: `233ms → 181.7ms`） | [fig6](results/fig6_frontier_1m_152k_vram_wall_gfx1100.png) · [fig9](results/fig9_v030_gqa_flashv3_leap_gfx1100.png) |
| **128K × 152K Zero-Logit LM-Head + CE** | 单卡 48GB 跑通 **`131,072 tokens × 152,064 vocab`**（传统需 **`111.4 GiB`** 连 80G H100 都炸），额外显存锁死 **`513 MiB`**，稳定 **`55.07 TFLOP/s`**；纯 152K Online CE 峰值 **`823.62 GB/s` (95.3%)** | 显存狂省 **220×+**；中规模 (`16K~32K`) 反而比传统路径快 **`1.19×`** | [fig10_v030_128k_lmhead_hipgraph_gfx1100.png](results/fig10_v030_128k_lmhead_hipgraph_gfx1100.png) |
| **46.2 GiB 端到端 Block + HIP Graph** | 46.22 GiB CRITICAL 满载 Decode（GQA + Fused Residual-RMSNorm + HIP Graph）：**`2.373 ms / 3,371.3 tok/s`**，尾延迟 **`p99=2.408 ms / p99.9=2.411 ms`**（38 μs 零抖动！） | **`39.6×`** vs PyTorch Eager（46.2G 下 Eager OOM）；较 v0.2.0 再快 **`1.60×`** | [fig7](results/fig7_transformer_e2e_46g_gfx1100.png) · [fig10](results/fig10_v030_128k_lmhead_hipgraph_gfx1100.png) |
| **96 MB Infinity Cache & AMDGCN ISA** | 96 MiB 命中 **`1,559.05 GB/s`**；128 MiB 穿透 `672.7 GB/s`；34 组真实 `.amdgcn` 汇编剖析定量揭示 **`286 Spill (14.6 TF/s)` vs `0~8 Spill (56~64 TF/s)`** | 硬件级汇编铁证解释 RDNA 3 256-VGPR + 64KB-LDS 调优规律 | [fig1](results/fig1_roofline_infinity_cache_gfx1100.png) · [fig5](results/fig5_isa_spill_wmma_gfx1100.png) |
| **2,495 组核弹级 Wave32 差分模糊测试** | v0.2.0 **2,255 组**（13 个 Fwd+Bwd × FP16/BF16/FP32）+ v0.3.0 **240 组**（5 大新算子 100% PASS）：**0 Crash / 0 NaN-Inf**，全量 445 组 Edge-Case 语料可确定性复现 | 覆盖全部 12 个前沿算子与 5 大反向梯度（890/890 Bwd 100% PASS） | [fuzz_summary_v020_gfx1100.json](corpus/fuzz_summary_v020_gfx1100.json)<br>[fuzz_v030_summary_gfx1100.json](corpus/fuzz_v030_summary_gfx1100.json)<br>[fig8](results/fig8_fuzz_2000_fwd_bwd_heatmap_gfx1100.png) |

---

## 2. 科研级实测可视化图谱（10 × 300-DPI）

### 图 9 — v0.3.0 物理极限压榨飞跃（Zero-Spill FlashAttn v3 64.4 TF/s & GQA-WMMA 718 GB/s）

![v0.3.0 FlashAttn v3 & GQA-WMMA Decode Leap](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig9_v030_gqa_flashv3_leap_gfx1100.png)

### 图 10 — 128K×152K Zero-Logit LM-Head+CE (111 GiB → 513 MiB) & 46.2GB HIP Graph Decode

![v0.3.0 128K LM-Head CE & 46.2GB HIP Graph Decode](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig10_v030_128k_lmhead_hipgraph_gfx1100.png)

### 图 5 — AMDGPU (`gfx1100`) ISA 寄存器溢出与 WMMA 指令密度铁证

![AMDGPU ISA Register Spilling & WMMA](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig5_isa_spill_wmma_gfx1100.png)

### 图 6 — 152K 词表 Online Cross-Entropy 与 512K~1M INT8 上下文显存墙突破

![Breaking 48GB Memory Wall](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig6_frontier_1m_152k_vram_wall_gfx1100.png)

### 图 7 — 端到端 Transformer Block 46.2GB 对抗赛（吞吐 / 尾延迟 / 43.5GB 热稳态）

![End-to-End Transformer Block 46.2GB Showdown](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig7_transformer_e2e_46g_gfx1100.png)

### 图 8 — 2,255 组 Wave32 前向+反向跨精度差分模糊测试 ULP 热力图

![2255 Cases Wave32 Differential Fuzz Heatmap](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig8_fuzz_2000_fwd_bwd_heatmap_gfx1100.png)

<details>
<summary><b>展开查看 v0.1.0 基础 Roofline 与 32K~256K Autotune 图谱（图 1 ~ 图 4）</b></summary>

![W7900 Roofline & Infinity Cache](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig1_roofline_infinity_cache_gfx1100.png)
![W7900 48GB VRAM Pressure](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig2_vram_pressure_48g_gfx1100.png)
![W7900 Autotune Speedup & Bandwidth](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig3_autotune_speedup_256k_gfx1100.png)
![Wave32 Differential Fuzz Report](https://raw.githubusercontent.com/Liangchenxu/Antimatter/main/results/fig4_wave32_fuzz_summary_gfx1100.png)

</details>

---

## 3. 快速开始与一键验真

```bash
# 从 PyPI 安装 Antimatter
pip install antimatter-rocm

# 本地开发安装 + 零 skip 单元测试 + 31 份 XERJ 真实产物 SHA-256 离线验真
pip install -e ".[dev,viz]"
pytest
antimatter info
antimatter verify --repo-root .

# 在 AMD Radeon PRO W7900D (ROCm) 上复现全部 v0.1.0 ~ v0.3.0 实测
antimatter probe --out results/hardware_fingerprint.json
antimatter roofline --out-dir results
antimatter autotune --out-dir results
antimatter frontier --out-dir results
antimatter isa-profile --corpus-dir corpus --results-dir results
antimatter e2e --out-dir results --thermal-seconds 35
antimatter extreme-v030 --results-dir results --corpus-dir corpus
antimatter fuzz --out-dir corpus --cases-per-op 210 --seed 20261202 --tag v020
antimatter plot --results-dir results --corpus-dir corpus
antimatter package --repo-root .
antimatter verify --repo-root .
```

## License

[MIT](LICENSE)
