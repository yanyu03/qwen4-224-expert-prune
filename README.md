---
library_name: llama.cpp
license: apache-2.0
language:
  - zh
  - en
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - qwen4
  - moe
  - mixture-of-experts
  - expert-pruning
  - gguf
  - llama.cpp
  - local-inference
  - 8gb-vram
---

[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Model-jianghu03%2Fqwen4--35b--a3b--224e-yellow)](https://huggingface.co/jianghu03/qwen4-35b-a3b-224e)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)
[![GitHub](https://img.shields.io/badge/GitHub-qwen4--224--expert--prune-black)](https://github.com/yanyu03/qwen4-224-expert-prune)
[![Weights](https://img.shields.io/badge/Weights-16.51%20GiB%20%C2%B7%20UD--IQ4__XS-green)](https://huggingface.co/jianghu03/qwen4-35b-a3b-224e/tree/main)

# Qwen4-35B-A3B-224E

*[English README](README_EN.md)*

> [!Note]
> 本仓库是 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的**专家剪枝衍生版**：MoE 专家数从 256 裁到 **224**，其余架构不动。
>
> 目的只有一个：让 35B 的 Q4 权重装进 **8GB 显存**，并在单卡上把 decode 推到约 **100 tok/s**。
>
> 权重为 GGUF 格式，配 llama.cpp 系运行时使用。剪枝脚本、网关、压测与调优记录一并开源：<https://github.com/yanyu03/qwen4-224-expert-prune>

> [!Tip]
> 如果你只是想把 Qwen4-35B-A3B 跑起来，用官方或 unsloth 的完整版更省事。
>
> 这个版本面向的是「显存不够、必须把权重拆到内存里、还要尽量不掉太多能力」的场景。

## 为什么剪

Qwen4-35B-A3B 的 Q4 量化权重约 30GB，8GB 显存放不下。llama.cpp 一类运行时的做法是把一部分专家留在内存，decode 时按需经 PCIe 拉取。于是 decode 速度被 PCIe 带宽锁死：

```
单 token 需跨越 PCIe 的专家字节数 ÷ PCIe 带宽 = decode 上限
实测 13.3 GB/s ≈ 本机 PCIe 4.0 x8 的有效带宽（理论单向 15.75 GB/s）
```

减少专家数量，单 token 需要跨越 PCIe 的专家随之减少，专家缓存的命中率上升（实测 decode 阶段命中 87–93%），decode 速度就上来了。

这不是无损的，代价写在「已知限制」里。

## 剪枝做了什么

| 项目 | 上游 Qwen4-35B-A3B | 本仓库 224E |
|---|---|---|
| MoE 专家数（每层） | 256 | **224** |
| 层数 | 40 | 40（不变） |
| 激活专家 | 8 routed + 1 shared | 8 routed + 1 shared（结构不变） |
| Hidden Dimension | 2048 | 2048（不变） |
| 注意力 / Tokenizer / n-gram 嵌入 | — | 均未改动 |
| 上下文 | 1,048,576 | 1,048,576（不变） |
| GGUF 体积（UD-IQ4_XS） | 29.84 GB（两分卷） | **16.51 GB**（单文件） |

剪枝依据 **imatrix 重要性分数**：逐层为每个专家打分，保留前 224 个，其余连同 router 行与关联张量整列删除，并改写 GGUF 的 `n_expert` 元数据。

视觉编码器、MTP 头、分词表都保持原样，所以**多模态输入理论上仍然可用**，但本仓库只在纯文本路径上做过验证（见「已知限制」）。

> [!Important]
> 运行时配置里的 **TopK = 6**（本机引擎 `strata-q4-e224-k6`）是一项独立于权重剪枝的加速设置，激活 6 routed + 1 shared 而非 8 + 1。它会让速度更快、能力更低。想要更接近原版能力，把 TopK 调回 8。

## 实测

同机对照，同一套引擎与采样参数，只改专家数：

| 指标 | 256E（原版） | 224E（本仓库） | 变化 |
|---|---|---|---|
| 权重体积 | 29.84 GB | 16.51 GB | −44.6% |
| 显存峰值 | 超 8GB，需换出 | 约 7.4 GB | 装得下 |
| decode（TopK 6） | — | 约 100 tok/s | — |
| decode（TopK 8） | 约 60 tok/s | — | 基线参照 |
| 专家缓存命中 | — | 87–93% | — |
| KV 流式读 VRAM 命中 | — | 98.6–98.7% | — |

> 上表数值来自本机单次实测（RTX 4060 Laptop 8GB、PCIe 4.0 x8、Strata 0.1.75.2），不是跨硬件通用结论。换卡、换引擎版本都应重测。

### 标准基准五项（已跑）

| Benchmark | 测什么 | 样本 | 分数 |
|---|---|---|---|
| HumanEval | Python 函数级代码 | 164（全量） | **86.59%** |
| MBPP | Python 函数级代码 | 150 / 500 | **66.67%** |
| GSM8K | 小学数学应用题 | 150 / 1319 | **86.67%** |
| MMLU | 57 学科知识（英） | 400 / 14042 | **72.25%** |
| C-Eval（法律） | 中文法律知识 | 221（全量） | **73.76%** |

全部关闭思考、`temperature=0`，同机同配置。HumanEval 上有 256E 原版对照：224E 86.59% vs 256E 85.98%，差 1 题（0.61pp），是标准误（2.66pp）的 0.23 倍，**统计上不可区分**。

口径提示：MMLU 这里是生成+解析，非官方 logprob 打分；HumanEval 是单次贪心，非多次采样 pass@1。**分数不宜与排行榜直接对比。** 方法、判分踩坑记录与六项局限见 **[docs/BENCHMARK.md](docs/BENCHMARK.md)**。

## 快速开始

### 选项一：直接下载权重

```bash
# 约 16.5 GB
hf download jianghu03/qwen4-35b-a3b-224e qwen4-35b-a3b-224e-UD-IQ4_XS.gguf \
  --local-dir ./qwen4-224e
```

### 选项二：从上游自行剪枝（可审计）

```powershell
# 1. 拉上游分卷，约 30GB
.\scripts\pull-qwen4.ps1 -Quant UD-IQ4_XS -Source modelscope

# 2. 由 imatrix 生成专家重要性
python .\scripts\analyze_imatrix.py --input imatrix.dat --out experts.json

# 3. 剪到 224 专家
python .\scripts\prune_gguf.py `
    --src .\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
    --src2 .\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf `
    --dst .\trunk40-224e.gguf --keep-experts 224 --scores experts.json

# 4. 评测
python .\scripts\eval_pruned.py --model .\trunk40-224e.gguf
```

### 起服务

```bash
llama-server -m ./trunk40-224e.gguf \
  --n-expert 224 --top-k 6 \
  -c 131072 -ngl 99 \
  --host 127.0.0.1 --port 8099
```

> `--n-expert` 必须与剪枝后的专家数一致，否则张量形状对不上、加载会失败。

### 配套网关（可选）

本仓库的 `gateway/dsh-gateway.py` 在客户端与 llama-server 之间做四件事：规则注入、前向泄压、前缀缓存标准化、工具回灌截流。实测前缀缓存命中 97.7%（真实长时间会话稳态 99.1–99.8%），相对零缓存省约 88% 成本。详见 `gateway/` 与 `bench/`。

## 采样参数

沿用上游推荐，实测可用：

- 思考模式：`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`
- 非思考模式：`temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`

## 已知限制

诚实列出，避免误用：

1. **剪枝按重要性保留，不按功能类别挑选。**（完整讨论见 [docs/FAQ.md](docs/FAQ.md)） 被裁掉的 32 个专家在长尾任务上的影响未做逐项归因，无法保证某类能力不受损。
2. **未做多模态回归测试。** 视觉编码器没动，但本仓库没有验证图像/视频输入的输出质量。
3. **没有官方 benchmark 分数。** 不要拿这个版本声称它等于原版的榜单水平。
4. **速度结论绑定硬件。** 100 tok/s 是 RTX 4060 Laptop 8GB + PCIe 4.0 x8 的数字，换卡须重测。
5. **TopK 6 会进一步降低能力。** 追求质量请用 TopK 8。

## 许可与署名

上游模型 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 与 GGUF 分卷 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 均以 **Apache 2.0** 发布。本仓库是衍生作品，按该许可随附许可证文本、标明改动（专家数 256 → 224）、保留上游署名，具体见 `NOTICE` 与 `docs/UPSTREAM.md`。

本项目与阿里巴巴集团、Qwen Team、Unsloth AI 无隶属关系，亦未获其背书。名称仅用于标识衍生来源。

## 引用

```bibtex
@misc{qwen4-35ba3b,
    title  = {{Qwen4-35B-A3B}},
    author = {{Qwen Team}},
    month  = {December},
    year   = {2026},
    url    = {https://huggingface.co/Qwen/Qwen4-35B-A3B}
}

@misc{qwen4-224e,
    title  = {{Qwen4-35B-A3B-224E: Expert-Pruned Variant for 8GB VRAM}},
    author = {yanyu03},
    month  = {December},
    year   = {2026},
    note   = {Derived from Qwen4-35B-A3B (Apache-2.0)},
    url    = {https://github.com/yanyu03/qwen4-224-expert-prune}
}
```





