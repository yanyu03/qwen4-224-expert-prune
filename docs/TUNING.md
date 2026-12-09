# Qwen4-35B-A3B 本机调优与 DSH 适配全过程报告书

> - **日期**：2026-12-05
> - **设备与硬件**：Windows 11 / AMD Ryzen 9 7945HX (16C32T, 双 CCD) / 31.7 GB DDR5-5600 / NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB) / Samsung PM9A1 1TB NVMe SSD
> - **工具与版本**：`llama.cpp b13002`（`v1.1.1-dev`, `e339c7d31`, CUDA 12.4）+ `unsloth/Qwen4-35B-A3B-GGUF`（`UD-IQ4_XS` 20.52 GB + `engram-IQ4_NL` 11.52 GB + `mtp-Qwen4-35B-A3B-Q8_0` 2.01 GB）+ DSH `cordis.patch.yml` + `dsh-gateway.py` + `dsha-team`
> - **样本数**：速度/显存/剪枝扫描为单次观测（`n=1`）；全栈真跑 `n=12`；核心回归 `n=5`；智商探针 `n=6`；DSH 真实会话 `n=34` 次请求；专家激活探针 `8,192` tokens（16 chunks × 512）
> - **是否实测**：除标注 `[EXTRAPOLATED]` 的推算项外，全部数据均为本机实测
> - **结论强度**：硬件边界、16 GB 硬限、MTP/专家数提速、KV 缓存复用与 DSH 真实多步 SWE 表现均已由本机运行态直接验证

---

## 一、背景与选型：为什么引入 Qwen4-35B-A3B

本机原有本地模型为 `Gemma 4 E2B`（`Q4_K_M`，2.89 GB，配 1,184 行 `dsh-gateway.py` 适配网关）。实测中 Gemma 4 E2B 单步速度高（109–145 t/s），但多轮 Agent 习惯较弱（真实会话 `session-d90d685f` 中出现过相对路径写错 `cwd`、口头承诺调 `write` 却未发 `tool-call`、`pwsh` 乱塞提权字段等问题）。

因此引入 **Qwen4-35B-A3B**（40 层主干 + 1 层 MTP，每层 256 路由专家选 8 + 1 共享专家，原生训练上下文 `n_ctx_train = 1,048,576`），在 31.7 GB 内存 + 8 GB 显存笔记本上选用 **`UD-IQ4_XS`**（4.25 bpw，主体 20.52 GB + 11.52 GB `engram` 懒加载），配合 `llama.cpp b13002` 的 `--load-mode mmap --lazy-mode on` 与 `--cpu-moe` 运行。

---

## 二、上下文容量与长文本性能实测

| 上下文 (`-c`) | 加载结果 | 加载耗时 | 全卡显存占用 / 空闲（8,188 MiB） | 结论 |
|---|---|---:|---|---|
| **32K (`32768`)** | 成功 | 5.88 s | 5,482 / 2,475 MiB | 宽松常驻 |
| **64K (`65536`)** | 成功 | ~5 s | 6,123 / 1,834 MiB（开 MTP） | **主力 Coding 黄金档** |
| **128K (`131072`)** | 成功 | 4.06 s | 6,614 / 1,343 MiB（无 MTP）；7,709 / 248 MiB（开 MTP） | 仅无 MTP 时安全 |
| **256K (`262144`)** | 成功 | 10.22 s | 7,892 / 65 MiB | 逼近 WDDM 共享内存溢出，不推荐 |
| **512K (`524288`)** | 成功 | 15.69 s | 7,701 / 256 MiB（已溢出共享显存） | 不推荐 |

- **20K 长文本实测**（`ctx=131072`，`prompt_n=19,835`）：Prefill **473.26 t/s**（41.91 s），Decode **16.37 t/s**，准确提取代码函数名，显存剩 1,351 MiB。
- **收敛策略**：`local-ai.ps1` 中 `qwen4` 默认 `-Profile coding` 锁定 **64K + MTP**；`-Profile long`（128K）**自动关闭 MTP** 以保留 `≥1.3 GB` 显存安全垫。

---

## 三、Decode 速度逐级优化实测（23.88 → 42.74 t/s）

### 3.1 MTP 步长与线程数扫描（64K + 16GB 硬限，热态第 2 轮）

| 配置 | 热态 Decode 速度 | MTP 接受率 (`acc`) | 结论 |
|---|---:|---:|---|
| 无 MTP，128K，`-t 8` | 23.12 t/s | 0.00 | 基线 |
| **`--spec-draft-n-max 2` + `-t 8`** | **34.80 t/s** | **0.81** | **步长与线程冠军**（单 CCD 吃满 DDR5 带宽，留另一颗 8 核 CCD 给宿主） |
| `--spec-draft-n-max 3` + `-t 12` | 34.27 t/s | 0.63 | 跨 CCD 通信反而略慢 |
| `--spec-draft-n-max 3` + `-t 8` | 32.12 t/s | 0.63 | 草稿拒绝率升高 |
| `--spec-draft-n-max 4` + `-t 8` | 26.18 t/s | 0.45 | 浪费带宽，显著变慢 |

### 3.2 关闭后台 LM Studio + `--n-cpu-moe` 局部上卡扫描

关闭占卡约 2 GB 的 LM Studio 后，空闲显存基线升至 **6,406 MiB**：

| 配置 | 热态 Decode 速度 | 全卡显存占用 / 空闲 | 结论 |
|---|---:|---|---|
| `--cpu-moe`（全 CPU MoE） | 35.35 t/s | 5,863 / 2,094 MiB | 最稳兜底 |
| **`--n-cpu-moe 39`（1 层 MoE 上卡）** | **~36.0 t/s** | **7,455 / 502 MiB** | **自适应默认**（空闲显存 `>=6,200 MiB` 自动启用，否则回退 `--cpu-moe`） |
| `--n-cpu-moe 38`（2 层上卡） | 36.49 t/s | 7,231–7,851 / 106–726 MiB | 多窗口波动时偏紧 |
| `--n-cpu-moe 37`（3 层上卡） | 37.11 t/s | 7,635 / 322 MiB | 贴顶不建议常驻 |
| `--n-cpu-moe 34 / 32` | 超时卡慢 | 触发 WDDM 共享显存溢出 | 不可用 |

### 3.3 动态削减每步激活专家数（`--override-kv qwen4exp.expert_used_count`）

| 每步激活专家数 | 热态 Decode 速度 | 5 维核心回归 | 12 题 `stack_eval.py` | 结论 |
|---:|---:|---|---|---|
| 8（默认） | 35.3 – 36.1 t/s | 5 / 5 | 9 / 12 | 满血基线 |
| **6（`-Experts 6`）** | **40.1 – 42.74 t/s** | **5 / 5** | **9 / 12**（逐题一致） | **综合甜点冠军**（每步省 25% DDR5 搬运，零掉分） |
| 4 | 45.38 t/s | 算术/指令服从退化 | 未测 | 伤智商，不推荐 |

---

## 四、内存硬封顶、防卡顿与硬件寿命实测

1. **16 GB 物理内存硬封顶（解决 RAM 逼近 30 GB 卡顿）**：
   - 未限流前 `llama-server.exe` 的 mmap 工作集曾冲至 **17.94 GB**，压得整机空闲内存仅剩 **1.8 GB**。
   - 在 `local-ai.ps1` 中通过 Win32 `SetProcessWorkingSetSizeEx` 施加 **`QUOTA_LIMITS_HARDWS_MAX_ENABLE`（`0x00000006`）** 硬上限（`-MaxRamGb 16`）。
   - 连续 18 轮压测后实测：`llama_ws_gb = 16.00 GB`、`llama_peak_ws_gb = 16.00 GB`、系统空闲内存维持 **4.5–5.0 GB**，冷页自动换回 NVMe `.gguf` 文件，零 OOM、零桌面卡顿。
2. **低频待机与硬件寿命实测**：
   - **GPU**：待机 **45.1 ℃**、**6.73 W**、核心降频至 **240 MHz**；
   - **NVMe SSD（三星 PM9A1 1TB）**：健康度 `Healthy`，**磨损度 `Wear = 0%`**，`llama-server.exe` 累计写入 **`WriteMB = 0.00 MB`**（纯只读 `mmap` 不消耗 NAND 擦写寿命）。

---

## 五、DSH 体系集成、微规则复用与前向泄压

1. **DSH 接入**：
   - [cordis.patch.yml](file:///C:/Users/Administrator/.dsh/profiles/desktop/cordis.patch.yml) 新增 `local-qwen4`（`qwen4-35b-a3b`，`contextWindow: 65536`，`maxTokens: 4096`，复用 `http://127.0.0.1:8788/v1`）。
   - `dsha-team` 插件新增 `local` 角色、`--local` 路由、`--no-cache` 开关、3 分钟 TTL 结果复用缓存（命中仅 1–2 ms）与本地单槽串行锁（适配 `-np 1`），单元测试 **7/7 通过**。
2. **极简常驻基座 + 按需微规则胶囊**（[micro-rules.json](file:///C:/models/gemma4-e2b/micro-rules.json) + [dsh-gateway.py](file:///C:/models/gemma4-e2b/dsh-gateway.py)）：
   - 常驻 `system` 基座从 `1,228` 字符压至 **`182` 字符**（-85%），逐字节恒定以保护 KV 前缀缓存；
   - 4 个可复用胶囊（`pwsh` / `swe_edit` / `report` / `sql`）按当轮 `user` 意图热加载并尾注，不打碎前文 KV 缓存。
   - **真实 DSH 会话实测（`session-cf5044f9`，34 次请求）**：KV 命中率 **95.28%**（`cached_tokens: 390,851` vs `new_tokens: 19,356`），BigRes 观测掩码累计截流 **207,912 字符**，`rescued = 0`、`args_dropped = 0`、`tools_renamed = 0`。
3. **DSH 前向泄压**（[relief_store.py](file:///C:/models/gemma4-e2b/relief_store.py)）：
   - Qwen4 64K 档水位收紧为 **`L1=0.55 (35K) / L2=0.72 (46K) / L3=0.85 (54K)`**，自动生成四柱检查点落盘至 `Cache\Qwen4\<slug>\CHECKPOINT.md`。
4. **思考模式边界**：
   - 网关支持 `LOCAL_THINKING=1`（`local-ai.ps1 -Thinking`）。实测开启后原始 Decode 仍达 **32.57 t/s**，但无预算上限时单题思考可吃光 `1,024` tokens 导致正文为空；日常 Coding 保持默认关思考，需开启时建议配合 `llama-server` 原生 `--reasoning-budget 1024 --no-reasoning-preserve`。

---

## 六、MoE 专家激活探针与剪枝 / 路由加权实验结论

1. **全 40 层 × 256 专家 Coding 激活测绘**（[coding-experts-report.md](file:///C:/models/qwen4-35b-a3b/coding-experts-report.md)，8,192 tokens）：
   - 集中度均值：**Top-64 占 75.5%** · **Top-128 占 92.3%** · **Top-192 占 98.5%**；全模型平均零激活 `5.7 / 256`，`<5` 次极冷 `16.1 / 256`（集中在 `blk.19 / 24 / 20` 中层）。
   - 头号编码劳模：`blk.16 #105`（6,592 次，80.5%）、`blk.15 #111`（5,454 次）、`blk.06 #148`（5,275 次）、`blk.32 #150`（5,274 次）。
2. **物理剪枝 vs 温和路由加权 vs 动态 Top-6 对比**：

| 方案 | 磁盘占用 | 热态 Decode | 5 维回归 | 结论 |
|---|---:|---:|---:|---|
| 物理剪枝 `K192` / `EngCore-K192` | 15.99 GB | 35.2–36.0 t/s | 3/5 – 4/5 | 破坏路由器归一化与算术/抗幻觉，不提速 |
| 物理剪枝 `K128`（能力悬崖底线） | 11.47 GB | 36.8 t/s | 4/5（掉算术） | 跌破 128 到 `K96` 代码即失败 |
| 温和路由加权（Top-5 `×1.04` / 其余 `×0.99`） | 20.52 GB | 34.43 t/s | **5 / 5** | 能力无损但未提速 |
| **满血原版 + 16GB 硬限 + `-Experts 6`** | 20.52 GB | **40.1 – 42.7 t/s** | **5 / 5** | **最终胜出**：零损软精简 + 动态省带宽 |

---

## 七、能力与真实任务验收汇总

- **真实 DSH 多步 SWE（`session-cf5044f9`）**：单轮自主连跑 9 步（`pwsh` 排查 → 多文件 `read`/`edit` → 主动 `npx vue-tsc --noEmit` + `npx vite build` 构建通过）；跨目录模糊线索能并行 `[read, read]` 精准定位 CSS flex 根因，报错即自愈。
- **6 题智商探针（不思考模式）**：**5.5 / 6**（JS 闭包、精确乘法 `1234×5678 = 7006652`、拒绝伪参数 `json.loads(strict_utf8)`、拓扑环检测、数据库 `Lost Update` 并发原子更新方案全过；仅逻辑谜题首句抢答后中途自纠）。
- **12 题全栈真跑（`stack_eval.py`）**：前端 **3/3**、后端 **3/3**、数据库 1/3（两题逻辑对但多 `SELECT` 了列）、无 Schema 文本工具 2/3，总计 **9/12**（`6 专家` 与 `8 专家` 逐题一致）。
- **Flex 教材与演示页考试（`-Experts 6`）**：教材 88/100（38.42 t/s）；演示页 42.74 t/s（CSS 架构现代且 7/7 断言通过，偶发 1 行 `---` 串台且在 `max_tokens=2400` 处截断，DSH `4096` 上限可完整输出）；随后实时总结 Flex（35.72 t/s）已校对落盘至 `C:\Users\Administrator\Desktop\前端\css\flex知识点.md`。

---

## 八、复现、运维与回滚命令

### 启动与状态查看
```powershell
# 1) 启动最终收敛形态（64K + MTP + n_cpu_moe=39 自适应 + 16GB 硬限 + 6 专家 40+ t/s）
pwsh -NoProfile -File "C:\models\gemma4-e2b\local-ai.ps1" -Action Start -Engine qwen4 -Profile coding -MaxRamGb 16 -Experts 6 -SkipTask

# 2) 启动满血 8 专家稳健档（36 t/s）
pwsh -NoProfile -File "C:\models\gemma4-e2b\local-ai.ps1" -Action Start -Engine qwen4 -Profile coding -MaxRamGb 16 -SkipTask

# 3) 查看实时显存、内存工作集、网关与状态
pwsh -NoProfile -File "C:\models\gemma4-e2b\local-ai.ps1" -Action Status
Invoke-RestMethod 'http://127.0.0.1:8788/water' | ConvertTo-Json -Depth 4
Invoke-RestMethod 'http://127.0.0.1:8788/cache' | ConvertTo-Json -Depth 4

# 4) 切回 Gemma 4 E2B（145 t/s 轻内存档）
pwsh -NoProfile -File "C:\models\gemma4-e2b\local-ai.ps1" -Action Stop
pwsh -NoProfile -File "C:\models\gemma4-e2b\local-ai.ps1" -Action Start -Engine gemma4 -Profile coding -SkipTask
```

### 复现验收命令
```powershell
node --test "C:\Users\Administrator\.dsh\plugins\dsha-team\test.mjs"
python "C:\models\gemma4-e2b\stack_eval.py" --port 8788
```

### 回滚方式
```powershell
Copy-Item -LiteralPath "C:\Users\Administrator\.dsh\profiles\desktop\cordis.patch.yml.bak-qwen4-20261205" -Destination "C:\Users\Administrator\.dsh\profiles\desktop\cordis.patch.yml" -Force
Copy-Item -LiteralPath "C:\models\gemma4-e2b\local-ai.ps1.bak-20261205-adapt" -Destination "C:\models\gemma4-e2b\local-ai.ps1" -Force
Copy-Item -LiteralPath "C:\models\gemma4-e2b\dsh-gateway.py.bak-20261205-swe" -Destination "C:\models\gemma4-e2b\dsh-gateway.py" -Force
Copy-Item -LiteralPath "C:\models\gemma4-e2b\relief_store.py.bak-20261205-swe" -Destination "C:\models\gemma4-e2b\relief_store.py" -Force
```
