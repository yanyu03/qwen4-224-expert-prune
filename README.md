# Qwen4-35B-A3B 224 专家剪枝版 · 调优方案

把 256 专家的 Qwen4-35B-A3B 剪到 **224 专家**（-12.5%），在 8GB 显存的机器上把 decode 推到约 100 tok/s，并配一套本地推理网关（规则注入、前向泄压、前缀缓存、云端多上游路由）。

本文将「怎么剪、怎么调、实测到什么程度」连同可复现脚本一并公开。

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/prune_gguf.py` | GGUF 专家剪枝：按 imatrix 重要性保留 Top-N 专家，重写 tensor 与元数据 |
| `scripts/analyze_imatrix.py` | 从 imatrix 统计各层专家重要性，导出保留清单 |
| `scripts/probe_experts.py` | 探针：对比剪枝前后专家激活分布漂移 |
| `scripts/bias_router.py` | 路由偏置微调（不改权重，只校正常用路径） |
| `scripts/eval_pruned.py` | 剪枝后评测：困惑度、代码题、中文散文 |
| `gateway/dsh-gateway.py` | 本地推理网关（8788 → llama-server 8099） |
| `gateway/dsh-gateway-cloud.py` | 云端多上游网关（8799，支持 chat-completions 与 responses） |
| `gateway/micro-rules.json` | 按需微规则包（pwsh / office_com / swe_edit / report / sql） |
| `bench/*.py` | 缓存命中、并发稳定性、长时浸泡三套压测 |
| `docs/TUNING.md` | 第一轮调优记录 |
| `docs/TUNING_DAY2_STRATA.md` | 第二轮：Strata 引擎参数与 arena224 模式 |
| `docs/coding-experts-report.md` | 编码相关专家的定位分析 |
| `docs/COLUMN_QWEN4_AND_CORPUS_AUDIT.md` | 权重列与语料的审计 |

## 剪枝在做什么

Qwen4-35B-A3B 是 MoE：40 层、每层 256 专家、TopK 6、每 token 激活约 3B。

`prune_gguf.py` 依据 imatrix（重要性矩阵）给每层专家打分，保留前 224 个，其余整列裁掉，同时改写 GGUF 里的专家计数与索引。层数、TopK、注意力结构都不变，所以 llama.cpp / Strata 这类运行时不需要改代码，只要把配置里的 `n_expert` 从 256 改成 224。

改完的效果：

| 指标 | 原版 256 | 剪枝 224 | 变化 |
|---|---|---|---|
| 专家总数 | 40 × 256 | 40 × 224 | -12.5% |
| 权重文件 | 29.8 GB（两分卷） | 16.5 GB | -44.6% |
| 显存峰值 | 超 8GB | 约 7.4 GB | 能装进 8GB |
| decode | 约 60 tok/s | 约 100 tok/s | +67% |

> 剪枝版权重不随本仓分发，用 `scripts/` 下的脚本从上游 GGUF 自行生成，或从本项目的 HuggingFace 仓库下载（见「权重获取」）。

## 为什么能提速

8GB 显存装不下 35B 的 Q4 权重，运行时必须把一部分专家放在内存、按需经 PCIe 拉取。decode 速度就卡在 PCIe 带宽上：

```
理论下限 ≈ 单次激活专家字节数 / PCIe 带宽
实测 13.3 GB/s ≈ RTX 4060 Ti 8GB 的 PCIe 4.0 x16 上限
```

剪掉 12.5% 专家后，单 token 需要跨越 PCIe 的专家更少，专家缓存的命中率上升（实测 decode 阶段专家缓存命中 87–93%），因此提速。

这条路径在剪枝 + KV 流式 + 专家缓存三项叠加后基本贴住硬件上限，继续压也只能拿到个位数百分比。

## 网关做了什么

`dsh-gateway.py` 位于客户端与 llama-server 之间，处理四件事：

1. **规则注入**：把精简后的协作规则追加到首条 system，并抹掉其中的易变字段（时间戳、日期），让前缀逐字节稳定。
2. **前向泄压**：上下文水位到 60% / 80% / 90% 分别提醒、截流、建锚点压缩，按 BM25 召回关键片段，避免等到硬压缩时丢信息。
3. **前缀缓存**：规范化 system、工具定义按名排序、记录前缀指纹；把 llama.cpp 的 `timings.cache_n` 翻译成 OpenAI 标准的 `usage.prompt_tokens_details.cached_tokens`，让客户端认识缓存命中。
4. **观测掩码**：工具回灌超过阈值时按「首段 + 疑似报错行 + 尾段」截断，只按内容判定，不破坏前缀复用。

实测（`bench/` 三套脚本）：

| 项目 | 结果 |
|---|---|
| 前缀缓存命中 | 97.7%（DSH 真实流量稳态 99.1–99.8%） |
| 相对零缓存省成本 | 88.4% |
| 并发 8 路流式 | 24/24 成功，P95 2973ms |
| 12 分钟浸泡 | 60/60 成功，P95 2701ms |
| 13 分钟资源采样 | 句柄 163 稳定，内存 31.3 → 29.2 MB |
| 上游故障注入（7 类） | 全部正确降级，无挂死 |
| 代理故障注入（3 类） | 全部返回 502，最慢 10s 超时 |

`dsh-gateway-cloud.py` 是同一套记账与诊断逻辑的云端版本，支持按模型名前缀路由到不同上游（`cloud/*` 与 `comd/*`），两种协议并存：`/v1/chat/completions` 与 `/v1/responses`。

## 环境

- GPU：RTX 4060 Ti 8GB（PCIe 4.0 x16）
- 引擎：Strata 0.1.75.2，自定义 `strata-q4-e224-k6-sm89.exe`
- 运行时：Windows 11、Python 3.12（标准库，无第三方依赖）
- 上下文：131072（也测过 64K / 256K）

## 权重获取

两条路：

1. **自行生成**（推荐，可审计）：按 `scripts/pull-qwen4.ps1` 拉上游 `unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ4_XS` 分卷，再跑 `prune_gguf.py --keep-experts 224`。
2. **直接下载**：本项目的 HuggingFace 仓库（见 README 顶部的徽章与链接）。

## 复现步骤

```powershell
# 1. 拉上游权重（约 30GB）
.\scripts\pull-qwen4.ps1 -Quant UD-IQ4_XS -Source modelscope

# 2. 生成专家重要性（需要标定语料，或复用上游 imatrix）
python .\scripts\analyze_imatrix.py --input imatrix.dat --out experts.json

# 3. 剪枝到 224 专家
python .\scripts\prune_gguf.py --src .\Qwen4-35B-A3B-UD-IQ4_XS-*.gguf `
    --dst .\trunk40-224.gguf --keep-experts 224 --scores experts.json

# 4. 评测
python .\scripts\eval_pruned.py --model .\trunk40-224.gguf

# 5. 起服务与网关
#    引擎配置里把 n_expert 改成 224
python .\gateway\dsh-gateway.py
```

## 已知限制

- 剪枝是**按重要性保留**，不是按功能类别挑选。被裁掉的专家在长尾任务上的影响未做逐项归因。
- 评测覆盖中文散文、代码题、SQL；**未做**多模态输入（图像/视频）的回归，虽然 Qwen4-35B-A3B 原生支持。
- decode 100 tok/s 的结论绑定在这套硬件与 PCIe 配置上，换卡要重测。
- 网关的流式转发在上游中途断链时不会补发错误帧，客户端需自行判断「没有 finish_reason」。
- 未做连接池：每次请求新建 TCP + TLS，实测建连约 300ms，约占总延迟 15%。

## 许可与署名

模型权重源自阿里巴巴 Qwen 团队的 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)，按 **Apache 2.0** 发布；GGUF 分卷来自 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)。

本项目是衍生作品，改动为「专家数 256 → 224」，详见 `NOTICE`。分发遵循 Apache 2.0：随附许可证文本、标明改动、保留上游版权与署名。本项目与阿里巴巴、unsloth 无隶属关系，也未获其背书。

## 引用

```bibtex
@misc{qwen4-224-expert-prune,
  title  = {Qwen4-35B-A3B 224-Expert Prune: Pruning and Local Inference Tuning},
  author = {yanyu03},
  year   = {2026},
  note   = {Derived from Qwen4-35B-A3B (Apache-2.0)},
  url    = {https://github.com/yanyu03/qwen4-224-expert-prune}
}
```
