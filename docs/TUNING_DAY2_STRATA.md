# Qwen4-35B-A3B 调教全记录（第二篇：Strata 引擎迁移、顺天性解限、Office COM 技能与 128K 实战）

> **报告头（L5 六字段）**
> - **日期**：2026-12-06（13:56 – 23:40 持续 10 小时生产运行复盘）
> - **设备与系统**：Windows 11 x64 / AMD Ryzen 9 7945HX（16C32T，双 CCD）/ 31.69 GB DDR5-5600 / NVIDIA GeForce RTX 4060 Laptop（8,188 MiB VRAM）/ Samsung PM9A1 NVMe SSD
> - **工具与版本**：Strata `0.2.28`（`strata-q4-lite 0.1.75.1 CUDA 12.9` + `strata-control 0.1.75.2`）、`llama.cpp b13002`（对照基线）、DSH `dsh-gateway.py`（`127.0.0.1:8788`）、PowerShell 7 + MS Office COM
> - **样本量**：同口径速度对照 `n=3` 轮/档；质量回归 `stack_eval` `n=12` 题 + 8 题高难 IQ `n=8` + 5 项 Agent 天性 `n=5`；256K 衰减曲线 `n=5` 深度档；真实 DSH 生产会话 `n=78` 轮（累计生成 `64,159` tokens）
> - **实测与外推**：所有速度和内存占用为本机实测；64 GB RAM / 16 GB VRAM 与 A100 推算已显式标注 `[EXTRAPOLATED]`
> - **结论强度**：工程实证（单机可复现；非跨机型普适基准）

---

## 一、从 `llama.cpp` 到 Strata：为什么要换引擎？

在上一篇 [TUNING.md](file:///C:/models/qwen4-35b-a3b/TUNING.md) 中，我们将 `llama.cpp b13002` 调到了 8 核 + 16 GB 硬上限 + MTP + `-Experts 6`（砍 2 个专家）的 `40.1–42.74 t/s`。

今天针对社区讨论引入 **Strata** 引擎做同硬件 A/B 实测：
> **用户原话**：“拿来测一下，看看我们的暴力lammacpp还是它更好”

### 1.1 同模型 `UD-IQ4_XS`（64K）核心 A/B 实测

| 方案 | 激活专家 | CPU | 显存剩余 | 内存 WS / 剩余 | 暖态 Decode | 3.9K Prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` 全专家 + MTP | 8（无损） | 8 核 | ~348–494 MiB | 16.0 GB / 4.5–5.0 GB | 35.3–36.1 t/s | 较低 |
| `llama.cpp` `-Experts 6` + MTP | 6（砍 2） | 8 核 | ~348–494 MiB | 16.0 GB / 4.5–5.0 GB | 40.1–42.74 t/s | 较低 |
| Strata 满血默认（未开 MTP） | 8（无损） | 15+1 核（满） | 645 MiB | 16.7 GB / 4.45 GB | 55.1–57.7 t/s | 1,637.9 t/s |
| **Strata 均衡档 + MTP（定型）** | **8（无损）** | **8 核（半载）** | **1,048 MiB** | **16.66 GB / 4.08 GB** | **68.2–69.0 t/s** | **1,358.1 t/s** |

**底层拉开代差的 4 个原因**（来自引擎日志 `ud-iq4_xs-64k.engine.log`）：
1. **跨层热专家动态显存缓存**：不再像 `llama.cpp --n-cpu-moe 39` 按整层一刀切，而是在 8 GB 显存里维护跨层热专家槽位并自适应换入（`STRATA_ADAPT_FETCH=2`），实际命中率达到 **53%–70%**；
2. **CPU + GPU PCIe 混合协同**：未命中专家由 8 核 CPU 池（`44.2 GB/s`）与 PCIe 流式搬运（`13.3 GB/s`，`pcie_frac=0.15`）并行分担；
3. **CUDA Graph + MTP + Suffix 查表联合验证**：代码与结构化输出下 MTP 接受率高达 **83%–89%**；
4. **KV Streaming + PLE Direct I/O**：11.5 GB Engram 表（Shard 2）走 SSD Direct I/O 不污染内存页缓存，64K/128K KV 流式调度在显存中命中率达 **99.4%+**。

---

## 二、资源边界探索与量化对比（含 L3 撤回记录）

> **用户原话**：“那么我认为的是，高占用太离谱，速度快是快了，剩余RAM仅4G，CPU16线程是满的，显卡几乎也满了”
> **用户原话**：“我认为可以给12.5-15.5G，按需要扩大，显存含系统必备在内留1G左右，也可以换用更小的IQ3XL”
> **用户原话**：“先看看IQ3的智商，如果不如IQ4，就删掉吧”

### 2.1 Eco 限内存实测与 `UD-IQ3_XXS` 对照

- **强压内存（`--ram-keep-gib 10`）**：虽然 `strata.exe` WS 降到了 `11.2–12.4 GB`（剩余 RAM `9.0–10.0 GB`），但缺失的冷专家被迫从 NVMe 实时回读（5 条请求读盘 `71.5 GB`），Decode 腰斩至 `26.1 t/s`。
- **`UD-IQ3_XXS`（17.21 GB Shard 1，硬链接复用 Shard 2）同条件实测**：
  - **速度**：Decode `54.3–56.3 t/s`（比 `UD-IQ4_XS` 慢 **-23%**），3.9K Prefill `801 t/s`（慢 **-41%**）——因为 3-bit i-quant 在 CPU 端查表反量化指令开销更高；
  - **内存**：`strata.exe` WS 仍为 `16.66 GB`（与 `UD-IQ4_XS` 持平），显存剩余反而更少（`877 MiB` vs `1,048 MiB`）；
  - **智商（8 题高难 IQ 盲测 + `stack_eval` 12 题）**：两者均 `7/8`（除 Q2 因 `max_tokens=1000` 思考截断外 `7/7` 全过）与 `9/12` 持平，但 `UD-IQ4_XS` 官方 KL 散度更低（`0.0207` vs `0.0337`）。

> **撤回记录（L3）**：2026-12-06 10:12 曾基于文件体积推算 `UD-IQ3_XXS` 可将常驻内存压到 `13.0–14.5 GB` 并保持 `65–70+ t/s` `[EXTRAPOLATED]`；10:47 真机实测推翻该估算（实际 WS `16.66 GB`、`54.3–56.3 t/s`），已于 10:58 清理 `UD-IQ3_XXS` 全部权重与视图（释放约 35 GB 磁盘），保留 `UD-IQ4_XS` 为唯一主力。

---

## 三、核心调教策略：拆掉“规则墙”，顺天性 + 自动挡

> **用户原话**：“我们先进行基本的Coding调教，和初步解限，让模型适度的松绑，看看能不能激发天性，通过天性适应环境和规则，毕竟不能指望35B的脑子和ds的300B比”
> **用户原话**：“我做的补充是，要带着Powershell操作规范，其余的顺天性”

### 3.1 为什么 35B-A3B 不能套 300B 的高压规则墙？

1. **顺天性极简基座（117 字）替代长禁令墙**（[micro-rules.json](file:///C:/models/gemma4-e2b/micro-rules.json)）：
   - 仅锚定角色与四条直觉（Windows PowerShell 实干助手 / 读写命令直接调工具 / 改前先读、危险删除先确认 / 未读未跑不编造），为 DSH 省出 **1,089 字符**常驻前缀，同时把裸跑失败的隐式 `write_file` 一次盘活。
2. **网关自动挡思考与采样校准**（[dsh-gateway.py](file:///C:/models/gemma4-e2b/dsh-gateway.py)）：
   - **纯问答 / 办公 / 备课（无 `tools`）**：默认 `enable_thinking=False`、`temperature=0.3`、`top_p=0.95`，零思考等待，手起刀落（`stack_eval` 12 题仅用 `33.9s`）；
   - **Agent 工具链（带 `tools`）**：自动切 `enable_thinking=True, reasoning_effort="low"`、`temperature=0.4`；实测 Qwen4 的 `effort=low` 会自适应分配思考量——常规写盘/读文件/PowerShell 管道 **0 字思考**秒发（1.1–3.9s），遇到 `FileNotFoundError` 仅花 **26 字**自主调用 `list_dir` 自救，遇到模糊删除指令展开 **513 字**克制不盲删，5 项 Agent 天性测试达成 **5/5 全过**。
3. **按需尾注微规则（不打碎 KV 前缀）**：
   - `pwsh`（含 PowerShell 7 反踩坑：cmdlet 无括号、.NET 必加括号、`-LiteralPath`、`[IO.Path]::GetDirectoryName`、Here-String 零缩进）、`office_com`、`swe_edit`、`report`（收窄触发词避免误伤日常办公汇报）、`sql`。
4. **DSH 模型别名兼容**：
   - 在 `dsh-gateway.py` 的 `/v1/models` 与 `/v1/models/<id>` 显式暴露 `qwen4-35b-a3b` 与 `gemma-4-e2b` 别名，确保 DSH `cordis.patch.yml` 直连 `http://127.0.0.1:8788/v1` 不报 `404 MODEL_NOT_FOUND`。

---

## 四、Office 场景摸底与 `office-com` 零依赖技能

> **用户原话**：“Github有Office类技能或工具链，本机有MSOffice及其COM接口”
> **用户原话**：“我记得有WPSskill，以及mcpoffice可以考虑，先看看Qwen的模型习惯”
> **用户原话**：“慢慢调，看看通过Skill制作Office文件”

1. **零提示摸底发现**：Qwen4 在 PowerShell 环境下会为 DOCX/EXCEL 幻觉出不存在的 `Install-Module docx / EPPlus`，但在 PPT 上天然写出了高质量的 `PowerPoint.Application` COM 代码。
2. **顺天性落地方案**：新建可复用技能 [office-com/SKILL.md](file:///c:/Users/Administrator/Desktop/GOOGLE/.agents/skills/office-com/SKILL.md) 与渲染引擎 [New-OfficeDoc.ps1](file:///c:/Users/Administrator/Desktop/GOOGLE/.agents/skills/office-com/scripts/New-OfficeDoc.ps1)（纯 PowerShell 7 + 本机 MS Office COM，零 Python 第三方库依赖）：
   - 模型只需输出简洁 JSON 规格（发挥内容与教学天性），脚本负责中文字体（微软雅黑）、Excel 原生公式 `CalculateFull()` 真重算与 `AutoFit()`、PPT 16:9 三套主题 + 演讲者口播备注 + PNG 逐页导出，以及 `try/finally Quit() + ReleaseComObject` 防僵尸进程；
   - 真机验货：`lesson.docx`（15.6 KB + PDF 139.4 KB，生成 `74.2 t/s`）、`grades.xlsx`（10.2 KB，生成 `77.9 t/s`）、`meeting.pptx`（49.8 KB + 4 张 PNG 截图）全部跑通。

---

## 五、长上下文衰减曲线与算子/调度策略实测

> **用户原话**：“然后是原生开256+上下文的时候它的衰减曲线怎么样”
> **用户原话**：“我们看看这些算子可以怎么用到本机上，包括策略”
> **用户原话**：“可以，进行算子调优，走策略和思路，不需要照搬代码”

### 5.1 原生 256K 衰减曲线实测（8 核 + MTP，`n=1` 轮）

| 实测输入长度 | Prefill | Decode（MTP） | 50% 深度大海捞针 |
| :---: | :---: | :---: | :---: |
| 7,454 tok (~7.5K) | 438.4 t/s (17.0s) | 52.1 t/s (78.3%) | PASS |
| 29,696 tok (~30K) | 451.7 t/s (65.7s) | 57.1 t/s (83.9%) | PASS |
| 59,407 tok (~60K) | 458.0 t/s (129.7s) | 58.8 t/s (89.2%) | PASS |
| 118,553 tok (~119K) | 435.8 t/s (272.0s) | 48.2 t/s (77.2%) | PASS |
| **236,870 tok (~237K)** | **407.5 t/s (581.3s)** | **49.7 t/s (78.0%)** | **PASS** |

- **规律**：长度拉大 31.8 倍，Prefill 仅衰减 -11%、Decode 仍稳在 ~50 t/s、召回 5/5；但 256K 起步会把空闲显存压到 `332 MiB`、剩余 RAM 压到 `1.27 GB`，因此最终选 **128K** 作为日常主力甜点。

### 5.2 算子/调度策略 A/B 筛选结果

- **保留（正收益）**：
  - `--expert-profile-save` + 自动加载 `learned-profile.bin`：冷启动首轮热专家命中率从 `49.7%` 提至 **`59.6%`（+9.9%）**；
  - `--set conversation-cache-mib=0 --set prompt-cache=2`：解决 128K 长聊 1 小时后 CUDA 锁页内存顶到 `31.2 GB` 的膨胀问题，连续运行 10 小时峰值 WS 死锁在 **`16.77 GB`**。
- **弃用（实测负收益）**：
  - `--kv k8v4`（64K 档 Prefill 慢 -28%，Decode 慢 3 t/s，显存几乎未省）；
  - `--host-core last`（7945HX 跨双 CCD 同步导致 CPU 池从 `44.2` 掉到 `35.5 GB/s`）与 `sibling`（与 Core 0 争 SMT 降至 `39.2 GB/s`）。

---

## 六、今日全天（`13:56 – 23:40`）DSH 128K 实战成绩单

- **运行时长**：近 **10 小时**持续在线，0 崩溃、0 重启；
- **请求与吞吐（`n=78` 轮，最高上下文 `61,478` tok）**：
  - 累计生成 **`64,159` tokens**；
  - Decode 速度（≥50 tok，`n=76`）：均速 **`60.8 t/s`**（最低 `42.3 t/s`，峰值 **`90.7 t/s`**）；
  - MTP 总体接受率：**`79.2%`**；
  - 网关 KV 前缀命中：**71/77 命中**，复用 `2,484,861` / 新增 `582,720`（**`81.0%`**）；
  - 工具调用稳定性：**`rescued: 0` / `args_dropped: 0` / `tools_renamed: 0`**；晚间 `session-d916616b` 单场 44 次工具调用（36 次 `pwsh` + 5 次 `write` + 3 次 `read`）0 报错，经 1 次 60K Compaction 后仍严格保持“只给思路不甩代码”的角色设定与抗幻觉边界。
- **待优化遗留项**：`dsh-gateway.py` 中 `core (8 工具) ↔ web (10 工具)` 切换曾在 7 轮对话里于 token `2,462` 处打碎 KV 缓存，后续可将 `web_search/web_fetch` 并入 `CORE_TOOLS` 消除。

---

## 七、复现、回退与最可能被推翻的 3 条结论（L4 / L8）

- **日常一键入口**：双击桌面 [启动本地AI-Strata.cmd](file:///C:/Users/Administrator/Desktop/启动本地AI-Strata.cmd)（默认空仓挂机，按需启动 `[1]` 128K 主力、`[2]` 一键停机释放内存、`[4]` 64K、`[5]` 256K、`[6]` 备用 `llama.cpp`）。
- **命令行复现**：
  ```powershell
  pwsh -NoProfile -ExecutionPolicy Bypass -File 'C:\models\gemma4-e2b\local-ai.ps1' -Action Start -Engine strata -Profile coding -SkipTask
  ```
- **回退方式**：桌面菜单选 `[6]` 可切回原 `llama.cpp`；完整还原配置可用 `C:\models\gemma4-e2b\` 下的 `*.bak-20261206` 与 `C:\Users\Administrator\.dsh\profiles\desktop\cordis.patch.yml.bak-20261206-128k` 覆盖。
- **最可能被后续复测推翻的 3 条结论（L8）**：
  1. `UD-IQ3_XXS` 与 `UD-IQ4_XS` 智商打平（`7/8`）仅基于 8 题自建集，更大规模代码/数学基准下 3-bit 可能拉大差距；
  2. `256K` 衰减曲线与 `128K` 全天统计均来自单机（`n=1` 轮曲线 / 单日工作流），更换长文类型或并发场景时吞吐会变化；
  3. `k8v4` 在 64K 为负收益，但在 256K 超长文档或更高内存压力下仍可能因节省主机锁页 KV 内存而转正。
