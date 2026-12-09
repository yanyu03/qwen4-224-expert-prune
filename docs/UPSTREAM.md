# 上游资产记录

用于 Apache 2.0 第 4 节的合规留痕：记录衍生所用上游的具体版本、模型卡、许可证与获取日期。长期商用时建议连同原始 LICENSE 文件一并归档。

## 基础模型

| 项目 | 值 |
|---|---|
| 模型名 | Qwen4-35B-A3B |
| 发布方 | Alibaba Group / Qwen Team |
| 发布日期 | 2026-12-03（HF 仓库创建）／2026-12-04（官宣开源） |
| 许可证 | Apache License 2.0 |
| 模型卡 | https://huggingface.co/Qwen/Qwen4-35B-A3B |
| 镜像 | https://modelscope.cn/models/Qwen/Qwen4-35B-A3B |
| 架构 | MoE，35B 总参数 / 约 3B 激活，40 层，原 256 专家，TopK 6 |
| 原生上下文 | 1,048,576 tokens |
| 输入模态 | 文本、图像、视频 |

## 量化分卷（实际使用）

| 项目 | 值 |
|---|---|
| 仓库 | unsloth/Qwen4-35B-A3B-GGUF |
| 量化 | UD-IQ4_XS |
| 分卷 | `-00001-of-00002.gguf`（19.11 GB）+ `-00002-of-00002.gguf`（10.73 GB） |
| 附加 | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（1.87 GB） |
| 许可证 | Apache License 2.0 |
| 获取渠道 | ModelScope（默认，单流约 3.34 MB/s）或 HuggingFace |
| HF | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF |
| ModelScope | https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF |

## 本地下载留痕

| 项目 | 值 |
|---|---|
| 分卷 1 落盘时间 | 2026-12-05 17:06 |
| 分卷 2 落盘时间 | 2026-12-05 17:18 |
| MTP 头落盘时间 | 2026-12-05 17:25 |
| 剪枝产物 | 2026-12-07 16:31，`trunk40-UD-IQ4_XS.gguf`（16.51 GB） |

## 剪枝对比基线

同机还保留了一份未剪枝的 prepared 产物（`trunk40` 18.55 GB，256 专家），用于剪枝前后的对照测试。两者差异仅在专家数，其余结构一致。

## 商标声明

本项目与阿里巴巴集团、Qwen Team、Unsloth AI 均无隶属或背书关系。仓库名与文档中出现的 "Qwen"、"Unsloth" 仅用于标识衍生来源，这是 Apache 2.0 署名义务的要求，不构成商标使用授权。若需在商业产品中使用这些名称作为品牌，应另行取得权利人许可。
