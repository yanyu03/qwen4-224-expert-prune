#!/usr/bin/env python3
"""DSH 本地模型网关：127.0.0.1:8788 -> llama-server 127.0.0.1:8099

功能：
1. DSHA 精简规则注入（追加到首条 system）。
2. 采样统一 + 默认关思考。
3. 前向泄压：60/80/90% 水位尾部提醒；L2/L3 自动落盘 Cache\\Gemma4\\。
4. **缓存命中设计**（本版新增）：
   a. 前缀规范化：抹掉 system 里的时间戳/日期等易变字段，让前缀逐字节稳定；
   b. 工具定义按名字排序，避免顺序抖动打碎缓存；
   c. 记录前缀指纹，/cache 可查命中率；
   d. 把 llama.cpp 的 timings.cache_n 翻译成 OpenAI 标准
      usage.prompt_tokens_details.cached_tokens（流式与非流式都改），让 DSH 认识缓存命中。
5. **论文策略迁移（DSH 研究 / 推理期上下文治理）**（本版新增）：
   a. 观测掩码 / BigRes 截流：工具回灌超 LOCAL_MASK_MIN 字符时按
      「首 MASK_HEAD + 疑似报错行 + 尾 MASK_TAIL」截断；只按内容判定，
      同输入同输出，因此不影响前缀复用。
   b. 结构分解：/water 给出 system / tools / 工具回灌三块字符量，便于看常驻前缀熵。
   c. 净 I/O 比：/cache 给出 new_tokens 与 out_tokens 并算 io_ratio。
   d. EWM 斜率：/slope 用指数加权估计单步净增 token 与距各水位的剩余步数。
   e. 预填速度与首字预估：timings.prompt_ms 折算 prefill_tps，/water 给 est_ttft_ms。
"""
import ast
import gc
import hashlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client

LISTEN = ("127.0.0.1", 8788)
UPSTREAM = ("127.0.0.1", 8099)
MARK = "<!--LOCAL-ADAPT-1-->"
RELIEF_MARK = "【前向泄压"

CTX = int(os.environ.get("LOCAL_CTX", "131072"))
L1 = float(os.environ.get("LOCAL_L1", "0.60"))
L2 = float(os.environ.get("LOCAL_L2", "0.80"))
L3 = float(os.environ.get("LOCAL_L3", "0.90"))
RELIEF_TAG = os.environ.get("LOCAL_RELIEF_TAG", "Gemma4")
AUTO_COMPACT = os.environ.get("LOCAL_AUTO_COMPACT", "1").strip().lower() in ("1", "true", "on", "yes")
COMPACT_KEEP_TAIL = max(2, int(os.environ.get("LOCAL_COMPACT_KEEP_TAIL", "4")))
COMPACT_MIN_STEPS = max(4, int(os.environ.get("LOCAL_COMPACT_MIN_STEPS", "12")))
BM25_RECALL_ON = os.environ.get("LOCAL_BM25_RECALL", "1").strip().lower() in ("1", "true", "on", "yes")
BM25_MARK = "<!--BM25-RECALL-->"
THINKING = os.environ.get("LOCAL_THINKING", "0").strip().lower() in ("1", "true", "on", "yes")
AUTO_EFFORT = os.environ.get("LOCAL_AUTO_EFFORT", "1").strip().lower() not in ("0", "false", "off", "no")
COMPACT_RULES = os.environ.get("LOCAL_COMPACT_RULES", "1").strip().lower() not in ("0", "false", "off", "no")
MICRO_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "micro-rules.json")
MICRO_MARK = "【按需微规则"
_MICRO_CACHE = {"mtime": 0.0, "base": "", "packs": []}

# 预算治理（2026-12-08）：思考模式下 max_tokens 低于地板一律抬升；
# 非流式响应若 content 空且 finish_reason=length（思考吃光预算），关思考重发一次。
# 原实现只抬 [2048, 12288)，低于 2048 的小预算（如 800）会漏过 → 空输出。
THINK_FLOOR = int(os.environ.get("LOCAL_THINK_FLOOR", "12288"))
BUDGET_RESCUE_ON = os.environ.get("LOCAL_BUDGET_RESCUE", "1").strip().lower() in ("1", "true", "on", "yes")
# 默认思考强度（2026-12-08 实测：low≈1488 / medium≈2551 / high≈5729 思考 token）。
# 工具类仍走 auto_low，不受此项影响。
DEFAULT_EFFORT = os.environ.get("LOCAL_DEFAULT_EFFORT", "medium").strip().lower() or "medium"
# 流式请求（DSH 主链路）思考链更长，地板抬到 STREAM_FLOOR 预防空流；非流式仍有响应级 rescue 兜底。
STREAM_FLOOR = int(os.environ.get("LOCAL_STREAM_FLOOR", "16384"))


def _pick_effort(msgs):
    """按最后一条 user 意图选思考强度：改写/闲聊/翻译→low，代码/推理→medium。

    实测（2026-12-08）：同一改写题 low r=90 / medium r=137 / high r=176，
    low 档省约 34% 思考 token（工具类仍由 auto_low 单独处理）。
    """
    txt = ""
    for m in reversed(msgs or []):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            txt = c
        elif isinstance(c, list):
            txt = " ".join(p.get("text", "") for p in c
                           if isinstance(p, dict) and p.get("type") == "text")
        break
    if not txt:
        return DEFAULT_EFFORT
    if re.search(r"(改写|润色|翻译|简洁|精简|压缩|简述|解释|总结|介绍|口语|闲聊|一句话)", txt):
        return "low"
    if re.search(r"(代码|函数|bug|报错|修复|实现|脚本|SQL|算法|推理|证明|计算|调试|部署)", txt):
        return "medium"
    return DEFAULT_EFFORT


def load_micro_rules():
    """热加载 micro-rules.json；改 JSON 即生效无需重启网关。"""
    if not COMPACT_RULES or not os.path.exists(MICRO_RULES_PATH):
        return None
    try:
        mt = os.path.getmtime(MICRO_RULES_PATH)
        if mt != _MICRO_CACHE["mtime"]:
            raw = json.loads(open(MICRO_RULES_PATH, encoding="utf-8").read())
            packs = []
            for p in raw.get("packs") or []:
                pat = p.get("pattern")
                rule = (p.get("rule") or "").strip()
                pid = (p.get("id") or "").strip()
                if pid and pat and rule:
                    packs.append((pid, re.compile(pat, re.I), rule))
            _MICRO_CACHE["base"] = (raw.get("core_base") or "").strip()
            _MICRO_CACHE["packs"] = packs
            _MICRO_CACHE["mtime"] = mt
        return _MICRO_CACHE
    except Exception:
        return None


def pick_micro_rules(user_text):
    """按当前轮 user 意图匹配极短微规则，返回 (ids, block_text)。"""
    cfg = load_micro_rules()
    if not cfg or not user_text:
        return [], ""
    ids, lines = [], []
    for pid, rx, rule in cfg["packs"]:
        if rx.search(user_text):
            ids.append(pid)
            lines.append(f"- [{pid}] {rule}")
    if not lines:
        return [], ""
    return ids, f"\n\n{MICRO_MARK} · {'+'.join(ids)}】\n" + "\n".join(lines)

# 观测掩码（BigRes 截流）：只按内容判定，同一输入必得同一输出，因此不破坏前缀缓存。
MASK_MIN = int(os.environ.get("LOCAL_MASK_MIN", "6000"))
MASK_HEAD = int(os.environ.get("LOCAL_MASK_HEAD", "4000"))
MASK_TAIL = int(os.environ.get("LOCAL_MASK_TAIL", "1200"))
MASK_MAX_KEEP = int(os.environ.get("LOCAL_MASK_LINES", "15"))
# 读类工具的回灌就是文件正文，截掉中段等于挖洞，阈值单独放宽。
READ_TOOLS = {"read", "grep", "glob", "working_directory"}
MASK_BIG = (int(os.environ.get("LOCAL_MASK_MIN_READ", "32000")),
            int(os.environ.get("LOCAL_MASK_HEAD_READ", "24000")),
            int(os.environ.get("LOCAL_MASK_TAIL_READ", "5000")))
ERR_RX = re.compile(r"(?i)(error|exception|traceback|fatal|failed|失败|错误|异常|报错|panic|denied|timeout)")

ADAPT = MARK + """
[本地副手适配层 / 必须遵守]
1. 措辞强度不得超过证据强度；没跑过的测试、没读过的文件，写"未执行/未读"，不要编造结果。
2. 任何数字给出来源；只有 1 次测量就写"单次观测"，不得外推。
3. 结论与证据冲突时，明确写"撤回：<旧结论>"。
4. 交付物必须附"复现命令"与"回滚方式"。
5. 需要工具时必须走工具调用通道；禁止在正文里写 render_diagram(...)、{"tool": ...} 这类调用文本。
6. 代码放 ``` 围栏并标语言；只输出用户要求的内容，不要额外客套。
7. 中文回答；拿不准的细节写"需核实"。
8. 你能做的是单步任务；复杂目标请先拆成可验证的小步，再说下一步。
9. 执行系统命令只用 pwsh 工具：必填 command，可选 description / timeoutMs / run_in_background。
   不要传 justification、sandbox_permissions、workdir 这些字段（宿主会直接拒掉整条调用）；要换目录用 working_directory 工具。
10. 命令写 PowerShell 语法：Get-ChildItem / Get-Content / Test-Path / Select-String，检索用 rg；
   禁止 cmd 的 dir / type / copy / findstr 与 bash 的 ls / cat / grep -r。
11. 本适配层已停用 glob 工具：列目录、找文件一律用 pwsh（Get-ChildItem -LiteralPath <目录> -Force，
   需要递归加 -Recurse -File，可按 -Filter *.ps1 过滤，必要时 -Exclude node_modules）。
   本规则优先于 system 里「Use the glob tool」那条旧指引。
12. 调用 read 时不要填 limit / offset（不填即读全文）；读完再判断，没看到目标就换更宽的范围重读，
    绝不能只读一行就下结论。要看整份文件就直接读，不要再追加参数。
13. [Deep SWE 稳定性] 涉及读/写/改本地文件必须直接发起 read/write/edit/pwsh 工具调用，禁止只贴代码教程或口头说“我将写入”而不落盘；目标不在当前 cwd 时一律传完整绝对路径。
14. [验证与防死循环] 每次改码后跑 1 条最小验证命令（语法检查/单测/实跑）；同一报错连续失败 2 次即停手报告根因与现状，禁止盲目重复重试。
15. [前向泄压接力] 收到【前向泄压】L2/L3 提示时，优先输出 DSH 四柱检查点（目标与硬约束 / 当前断点 / 执行坐标 / 下一条可执行判定），便于新会话无损接力。
"""

# 宿主的 system 提示里写着「Use the glob tool — not shell find」，弱模型会照做；
# 本地副手改走 pwsh，所以把这一句在网关侧改写掉，避免和 ADAPT 第 11 条打架。
SYS_PATCHES = [
    ("Use the glob tool — not shell find — to discover files by path pattern.",
     "Use the pwsh tool (Get-ChildItem) — not glob — to list directories and discover files."),
]

# 云端 1M DeepSeek 与本地 128K 解耦：仅在本地 8788 网关侧剥离云端 450K/500K 手动换窗条款，不动 AGENTS.md 原文。
SYS_REGEX_PATCHES = [
    (re.compile(r"^- \*\*前向泄压（45/46[–-]48/50 准则）。\*\*[^\r\n]*$", re.M),
     "- **本地 128K 上下文托管**：当前为本地 128K 模型，上下文前向泄压与历史检索由本地网关全自动托管，无需手动查水位或换窗，请持续完成当前任务。"),
    (re.compile(r"^- \*\*检查点四柱与泄压落点。\*\*[^\r\n]*$", re.M), ""),
    (re.compile(r"^- \*\*上下文顾问链（按需调用）。\*\*[^\r\n]*$", re.M), ""),
]

SAMPLING = {"temperature": 0.3, "top_p": 0.95, "top_k": 40}
SAMPLING_AGENT = {"temperature": 0.4, "top_p": 0.95, "top_k": 40}

# ---------------- 工具按需调度 ----------------
# 工具定义排在 prompt 最前面，换子集就打碎整段前缀缓存，所以用「粘性模式」：
# 只有在最新一句用户话里出现明确信号时才切模式，否则沿用上一次。
# 注意：core 系模式不再下发 glob —— 本地副手统一走 pwsh；同时常驻纳入 web_search / web_fetch，
# 消除 core <-> web 来回切换在 token 2462 处打碎长上下文 KV 前缀缓存的问题。
CORE_TOOLS = {"ask_user_question", "edit", "grep", "pwsh", "read", "write",
              "working_directory", "todo_write", "web_search", "web_fetch"}
MODES = {
    "core": CORE_TOOLS,
    "diagram": CORE_TOOLS | {"render_diagram"},
    "web": CORE_TOOLS,
    "session": CORE_TOOLS | {"session_search", "session_event_search", "session_trace",
                             "session_event_read", "session_event_trace"},
    "full": None,
}
DIAGRAM_RX = re.compile(r"(结构图|架构图|层级图|思维导图|流程图|对比图|画一?个|画图|图谱|diagram)")
WEB_RX = re.compile(r"(搜索|搜一下|查一下|查询|最新|网址|官网|https?://|google|arxiv|github)")
SESSION_RX = re.compile(r"(上次会话|之前的会话|历史会话|session_|召回|翻一下记录)")
FILE_RX = re.compile(r"(目录|文件|读取|读一下|写入|改成|路径|代码|脚本|[A-Za-z]:\\|\.(?:py|ps1|js|ts|vue|json|md|ya?ml|gguf|txt)\b)")
FORCE_MODE = os.environ.get("LOCAL_TOOLS_MODE", "").strip()
CUR_MODE = [FORCE_MODE if FORCE_MODE in MODES else "core"]


def pick_mode(text):
    """按最新一句用户话切模式；没有信号就沿用当前模式（保住前缀缓存）。"""
    if FORCE_MODE in MODES:
        return FORCE_MODE
    t = text or ""
    if DIAGRAM_RX.search(t):
        return "diagram"
    if SESSION_RX.search(t):
        return "session"
    if WEB_RX.search(t):
        return "web"
    if FILE_RX.search(t):
        return "core"
    return CUR_MODE[0]


def route_tools(msgs, tools):
    """返回 (过滤后的工具列表, 模式名)。"""
    if not tools:
        return tools, CUR_MODE[0]
    last_user = ""
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = text_of(m.get("content"))
            break
    mode = pick_mode(last_user)
    CUR_MODE[0] = mode
    keep = MODES.get(mode)
    if keep is None:
        return tools, mode
    picked = [t for t in tools
              if ((t or {}).get("function") or {}).get("name") in keep]
    return (picked or tools), mode


# 参数层面的引导：弱模型更容易照抄 schema 描述，而不是记住 system 里的规则。
SCHEMA_HINTS = {
    "read": {
        "limit": "不填即读全文；除非用户明确只读前 N 行，否则不要设置本参数。",
        "offset": "起始行，通常不需要设置；不填从第 1 行开始。",
    },
}


def tune_tool_schemas(tools):
    """在 schema 描述里补一句，压低 read 自设小 limit 的概率。确定性改写，前提是缓存友好。"""
    for t in tools or []:
        fn = (t or {}).get("function") or {}
        hints = SCHEMA_HINTS.get(fn.get("name"))
        if not hints:
            continue
        props = ((fn.get("parameters") or {}).get("properties") or {})
        for key, hint in hints.items():
            node = props.get(key)
            if isinstance(node, dict) and hint not in (node.get("description") or ""):
                node["description"] = ((node.get("description") or "") + " " + hint).strip()
    return tools


SLIM_TOOLS_ON = os.environ.get("LOCAL_SLIM_TOOLS", "1").strip().lower() not in ("0", "false", "off", "no")
_WS_COLLAPSE_RX = re.compile(r"[ \t\r\n]+")


def _trim_desc(s, max_len):
    s = _WS_COLLAPSE_RX.sub(" ", (s or "").strip())
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    for sep in ("。", ". ", "; ", "；"):
        pos = cut.rfind(sep)
        if pos >= int(max_len * 0.55):
            return cut[:pos + len(sep)].strip()
    return cut.rstrip() + "…"


def slim_tool_schemas(tools):
    """2A 固定前缀确定性瘦身（论文 §4.1）：压缩工具 schema 空白与冗长描述，同输入同输出，零破坏 KV 前缀。"""
    if not tools or not SLIM_TOOLS_ON:
        return tools, 0, 0
    raw_chars = len(json.dumps(tools, ensure_ascii=False))
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(t)
            continue
        t2 = dict(t)
        fn = t.get("function")
        if isinstance(fn, dict):
            fn2 = dict(fn)
            if isinstance(fn2.get("description"), str):
                fn2["description"] = _trim_desc(fn2["description"], 360)
            params = fn2.get("parameters")
            if isinstance(params, dict):
                p2 = {k: v for k, v in params.items() if k not in ("$schema",) and not (k == "additionalProperties" and v is False)}
                props = p2.get("properties")
                if isinstance(props, dict):
                    pr2 = {}
                    for pk, pv in props.items():
                        if isinstance(pv, dict):
                            nv = {k: v for k, v in pv.items()
                                  if not (k == "title" and str(v).lower() == str(pk).lower())
                                  and not (k == "examples" and not v)}
                            if isinstance(nv.get("description"), str):
                                # 保留 tune_tool_schemas 注入的关键提示
                                d = _WS_COLLAPSE_RX.sub(" ", nv["description"].strip())
                                if len(d) > 180 and not any(h in d for h in SCHEMA_HINTS.get(fn2.get("name", ""), {}).values()):
                                    d = _trim_desc(d, 180)
                                nv["description"] = d
                            pr2[pk] = nv
                        else:
                            pr2[pk] = pv
                    p2["properties"] = pr2
                fn2["parameters"] = p2
            t2["function"] = fn2
        out.append(t2)
    slim_chars = len(json.dumps(out, ensure_ascii=False))
    return out, raw_chars, max(0, raw_chars - slim_chars)


def _shannon_entropy(text):
    if not text:
        return 0.0
    n = len(text)
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    return round(-sum((c / n) * math.log2(c / n) for c in freq.values()), 3)


def _audit_prefix(msgs, tools, tools_raw_chars, prompt_tokens):
    """2A 固定前缀熵值与构成审计（论文 §4.1）：量化 system 与 tools 底座占比、重复行与最重工具。"""
    sys_txts = [text_of(m.get("content")) for m in (msgs or []) if isinstance(m, dict) and m.get("role") == "system"]
    sys_all = "\n".join(sys_txts)
    sys_lines = [ln.strip() for ln in sys_all.splitlines() if len(ln.strip()) >= 8]
    sys_dup_lines = max(0, len(sys_lines) - len(set(sys_lines)))
    sys_tok = count_tokens(sys_all) if sys_all else 0

    tools_list = tools if isinstance(tools, list) else []
    tools_slim_json = json.dumps(tools_list, ensure_ascii=False) if tools_list else ""
    tools_tok = count_tokens(tools_slim_json) if tools_slim_json else 0
    heavy = []
    for t in tools_list:
        if isinstance(t, dict):
            nm = ((t.get("function") or {}) or {}).get("name") or "?"
            sz = len(json.dumps(t, ensure_ascii=False))
            heavy.append((sz, nm))
    heavy.sort(key=lambda x: -x[0])

    fixed_tok = sys_tok + tools_tok
    return {
        "sys_chars": len(sys_all),
        "sys_tok_est": sys_tok,
        "sys_dup_lines": sys_dup_lines,
        "sys_entropy_bits": _shannon_entropy(sys_all[:8000]),
        "tools_count": len(tools_list),
        "tools_raw_chars": tools_raw_chars,
        "tools_slim_chars": len(tools_slim_json),
        "tools_saved_chars": max(0, tools_raw_chars - len(tools_slim_json)),
        "tools_tok_est": tools_tok,
        "fixed_prefix_tok_est": fixed_tok,
        "fixed_prefix_share": round(fixed_tok / max(1, prompt_tokens), 4) if prompt_tokens else None,
        "top_heavy_tools": [{"name": nm, "chars": sz} for sz, nm in heavy[:5]],
    }



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import relief_store
except Exception as _e:
    relief_store = None
    sys.stderr.write(f"[gw] relief_store 不可用: {_e}\n")
_SAVED = {}
_ANCHOR_LOCK = threading.Lock()
_ANCHORS = {}       # conv_key -> {"anchor_idx", "checkpoint", "slug", "cycle", "orig_tokens", "compacted_tokens"}
_CANDIDATES = {}    # conv_key -> {"checkpoint", "slug", "src"}
_DISTILLING = set() # (conv_key, cycle)
_REAL_TOKS = {}     # conv_key -> 上轮 Strata 实测 usage.prompt_tokens（对齐真实水位，消除估算低估）

# 易变字段：抹掉后前缀才稳定
VOLATILE = [
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"), "<TS>"),
    (re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"), "<DATE>"),
    (re.compile(r"(?<!\d)\d{1,2}:\d{2}(:\d{2})?(?!\d)"), "<TIME>"),
    (re.compile(r"(当前时间|现在时间|当前日期|Current time|Current date)[:：].*"), r"\1: <TS>"),
]
STATS = {"req": 0, "hit": 0, "cache_n": 0, "prompt_n": 0, "out": 0,
         "masked": 0, "saved": 0, "tool_chars": 0, "prefill_tps": 0.0,
         "rescued": 0, "streamed": 0, "budget_rescued": 0,
         "esc_stripped": 0, "arg_dropped": 0, "tool_renamed": 0, "desc_filled": 0,
         "kv_saves": 0, "kv_restores": 0, "kv_restore_ms": 0.0, "kv_save_ms": 0.0, "kv_errors": 0,
         "auto_compactions": 0, "ewm_early_compactions": 0, "bm25_recalls": 0, "l3_deferred": 0,
         "distill_ok": 0, "distill_fallback": 0, "compact_tokens_saved": 0,
         "prefix_slim_saved_chars": 0, "age_masked_distill": 0}
HIST = deque(maxlen=16)
FINOPS_LOG = deque(maxlen=256)
LAST_PREFIX_AUDIT = {}
EWM_ALPHA = 0.35

# ---------------- NVMe 硬盘 KV 会话快照池（零内存膨胀，跨会话/重启秒恢复） ----------------
KV_DISK_ON = os.environ.get("LOCAL_KV_DISK", "0").strip().lower() in ("1", "true", "on", "yes")
KV_DISK_DIR = os.environ.get("LOCAL_KV_DIR", r"C:\Tools\strata\kv-cache").strip()
KV_DISK_MAX_BYTES = int(float(os.environ.get("LOCAL_KV_MAX_GB", "10")) * (1024 ** 3))
KV_DISK_MIN_TOKS = int(os.environ.get("LOCAL_KV_MIN_TOKS", "4000"))
KV_DISK_STEP_TOKS = int(os.environ.get("LOCAL_KV_STEP_TOKS", "12000"))
_KV_LOCK = threading.Lock()
_KV_ACTIVE = {"key": "", "tokens": 0, "saved_at_tokens": 0}


def session_key_of(parsed_body: dict) -> str:
    """按 system + 工具名集合 + 首条 user 消息生成稳定会话指纹（同会话多轮不变，不同会话隔离）。"""
    msgs = parsed_body.get("messages") or []
    sys_s = ""
    first_u = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        r = m.get("role")
        if r == "system" and not sys_s:
            sys_s = text_of(m.get("content"))[:400]
        elif r == "user" and not first_u:
            first_u = text_of(m.get("content"))[:400]
        if sys_s and first_u:
            break
    tnames = ",".join(sorted(tool_names(parsed_body)))
    h = hashlib.sha256(f"{sys_s}\n||{tnames}||\n{first_u}".encode("utf-8", "ignore")).hexdigest()[:16]
    return f"sess_{h}.bin"


def _kv_slot_rpc(action: str, filename: str):
    """调用 Strata/llama-server 原生 POST /slots/0?action=save|restore。"""
    payload = json.dumps({"filename": filename}).encode("utf-8")
    conn = http.client.HTTPConnection(*UPSTREAM, timeout=60)
    try:
        conn.request("POST", f"/slots/0?action={action}", body=payload,
                     headers={"Host": f"{UPSTREAM[0]}:{UPSTREAM[1]}", "Content-Type": "application/json",
                              "Content-Length": str(len(payload))})
        r = conn.getresponse()
        raw = r.read()
        if r.status == 200:
            return json.loads(raw.decode("utf-8", "replace"))
        sys.stderr.write(f"[gw-kv] {action} {filename} HTTP {r.status}: {raw[:160]!r}\n")
        STATS["kv_errors"] += 1
        return None
    except Exception as e:
        sys.stderr.write(f"[gw-kv] {action} {filename} err: {e}\n")
        STATS["kv_errors"] += 1
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _evict_kv_disk(keep_name: str = ""):
    """按最近修改时间 LRU 清理 NVMe KV 池，总占用严控在 KV_DISK_MAX_BYTES 以内。"""
    if not KV_DISK_DIR or not os.path.isdir(KV_DISK_DIR):
        return
    try:
        items = []
        total = 0
        for fn in os.listdir(KV_DISK_DIR):
            if not (fn.startswith("sess_") and fn.endswith(".bin")):
                continue
            fp = os.path.join(KV_DISK_DIR, fn)
            try:
                st = os.stat(fp)
                items.append((st.st_mtime, st.st_size, fp, fn))
                total += st.st_size
            except OSError:
                continue
        items.sort()  # 最旧在前
        for _, sz, fp, fn in items:
            if total <= KV_DISK_MAX_BYTES:
                break
            if fn == keep_name:
                continue
            try:
                os.remove(fp)
                total -= sz
            except OSError:
                pass
    except Exception:
        pass


def disk_kv_prepare(sess_key: str, est_tokens: int):
    """请求转发前：若切换了会话，先把旧会话 SAVE 到 NVMe，再把新会话（若有）从 NVMe RESTORE 回来。"""
    if not KV_DISK_ON or not sess_key or not KV_DISK_DIR:
        return
    with _KV_LOCK:
        cur = _KV_ACTIVE["key"]
        if cur == sess_key:
            return
        # 1) 旧会话若足够长且自上次保存后有新增，先落盘
        if cur and _KV_ACTIVE["tokens"] >= KV_DISK_MIN_TOKS and _KV_ACTIVE["tokens"] > _KV_ACTIVE["saved_at_tokens"]:
            res = _kv_slot_rpc("save", cur)
            if res:
                STATS["kv_saves"] += 1
                STATS["kv_save_ms"] = round(float((res.get("timings") or {}).get("save_ms") or 0), 1)
                _evict_kv_disk(keep_name=cur)
        # 2) 新会话在 NVMe 上有快照则立即 RESTORE
        fp = os.path.join(KV_DISK_DIR, sess_key)
        restored_toks = 0
        if os.path.isfile(fp) and est_tokens >= KV_DISK_MIN_TOKS:
            res = _kv_slot_rpc("restore", sess_key)
            if res:
                STATS["kv_restores"] += 1
                STATS["kv_restore_ms"] = round(float((res.get("timings") or {}).get("restore_ms") or 0), 1)
                restored_toks = int(res.get("n_restored") or 0)
                try:
                    os.utime(fp, None)
                except OSError:
                    pass
                sys.stderr.write(f"[gw-kv] RESTORED {sess_key} ({restored_toks} tok in {STATS['kv_restore_ms']} ms)\n")
        _KV_ACTIVE["key"] = sess_key
        _KV_ACTIVE["tokens"] = max(est_tokens, restored_toks)
        _KV_ACTIVE["saved_at_tokens"] = restored_toks


def disk_kv_after(sess_key: str, est_tokens: int):
    """请求结束后：每增长 KV_DISK_STEP_TOKS（默认 12K）自动落盘一次快照，防重启丢缓存。"""
    if not KV_DISK_ON or not sess_key or not KV_DISK_DIR:
        return
    with _KV_LOCK:
        if _KV_ACTIVE["key"] != sess_key:
            _KV_ACTIVE["key"] = sess_key
            _KV_ACTIVE["saved_at_tokens"] = 0
        _KV_ACTIVE["tokens"] = max(_KV_ACTIVE["tokens"], est_tokens)
        grew = _KV_ACTIVE["tokens"] - _KV_ACTIVE["saved_at_tokens"]
        if _KV_ACTIVE["tokens"] >= KV_DISK_MIN_TOKS and (
            _KV_ACTIVE["saved_at_tokens"] == 0 or grew >= KV_DISK_STEP_TOKS
        ):
            res = _kv_slot_rpc("save", sess_key)
            if res:
                STATS["kv_saves"] += 1
                STATS["kv_save_ms"] = round(float((res.get("timings") or {}).get("save_ms") or 0), 1)
                _KV_ACTIVE["saved_at_tokens"] = max(_KV_ACTIVE["tokens"], int(res.get("n_saved") or 0))
                _evict_kv_disk(keep_name=sess_key)
                sys.stderr.write(f"[gw-kv] SAVED {sess_key} ({res.get('n_saved')} tok in {STATS['kv_save_ms']} ms)\n")


def disk_kv_stats() -> dict:
    files, total = 0, 0
    if KV_DISK_DIR and os.path.isdir(KV_DISK_DIR):
        for fn in os.listdir(KV_DISK_DIR):
            if fn.startswith("sess_") and fn.endswith(".bin"):
                try:
                    total += os.path.getsize(os.path.join(KV_DISK_DIR, fn))
                    files += 1
                except OSError:
                    pass
    return {
        "enabled": KV_DISK_ON,
        "dir": KV_DISK_DIR,
        "files": files,
        "used_mb": round(total / 1048576, 1),
        "max_gb": round(KV_DISK_MAX_BYTES / (1024 ** 3), 1),
        "saves": STATS["kv_saves"],
        "restores": STATS["kv_restores"],
        "last_save_ms": STATS["kv_save_ms"],
        "last_restore_ms": STATS["kv_restore_ms"],
        "errors": STATS["kv_errors"],
        "active": _KV_ACTIVE["key"] or None,
    }


def ewm_slope():
    """单步净增 token 的指数加权估计（论文 4-1）。"""
    xs = list(HIST)
    if len(xs) < 2:
        return None
    s = float(xs[1] - xs[0])
    for i in range(2, len(xs)):
        s = EWM_ALPHA * float(xs[i] - xs[i - 1]) + (1.0 - EWM_ALPHA) * s
    return s


def steps_to(target):
    s = ewm_slope()
    cur = HIST[-1] if HIST else 0
    if not s or s <= 0:
        return None
    return int(math.ceil(max(0.0, target - cur) / s))



def upstream_post(path, payload, timeout=60):
    conn = http.client.HTTPConnection(*UPSTREAM, timeout=timeout)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return json.loads(data.decode("utf-8")) if data else {}


_HAS_TOKENIZE = None  # None=未探测, True=llama.cpp支持, False=Strata无/tokenize直接走本地高速估算

def count_tokens(text):
    global _HAS_TOKENIZE
    if not text:
        return 0
    if _HAS_TOKENIZE is not False:
        try:
            toks = upstream_post("/tokenize", {"content": text}, timeout=3).get("tokens")
            if toks:
                _HAS_TOKENIZE = True
                return len(toks)
            _HAS_TOKENIZE = False
        except Exception:
            _HAS_TOKENIZE = False
    # 本地高速 BPE 近似估算（含代码/JSON 校准，免去无效 HTTP 往返）
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, int(cjk * 0.72 + (len(text) - cjk) * 0.36))


def _estimate_request_tokens(msgs, tools=None):
    """估算真实送往引擎的总输入 token（含 content + assistant tool_calls 参数 + tools schema），对齐 Strata 实测值。"""
    parts = []
    for m in (msgs or []):
        if not isinstance(m, dict):
            continue
        c = text_of(m.get("content"))
        if c:
            parts.append(c)
        tc = m.get("tool_calls")
        if tc:
            try:
                parts.append(json.dumps(tc, ensure_ascii=False))
            except Exception:
                pass
    if tools:
        try:
            parts.append(json.dumps(tools, ensure_ascii=False))
        except Exception:
            pass
    return count_tokens("\n".join(parts)) if parts else 0


def text_of(content):
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


# ---------------- 工作区快照（P0） ----------------
# 弱模型不会主动列目录，习惯拿文件名猜项目结构，猜错就把一轮对话浪费掉。
# 这里由网关把「当前工作区顶层清单」直接写进适配层，省掉一轮 Get-ChildItem。
# 缓存友好：快照按 cwd 冻结 WS_TTL 秒，同 cwd 的多轮请求得到逐字节相同的 system 前缀。
WS_MARK = "<!--WS-SNAP-1-->"
WS_ON = os.environ.get("LOCAL_WS_SNAPSHOT", "1").strip().lower() not in ("0", "false", "off", "no")
WS_TTL = float(os.environ.get("LOCAL_WS_TTL", "900"))
WS_MAX = int(os.environ.get("LOCAL_WS_MAX", "24"))
WS_CWD_RX = [
    re.compile(r'Current working directory:[ \t]*"?([^"\r\n]+?)"?[.。]?[ \t]*(?:\r?\n|$)', re.M | re.I),
    re.compile(r'当前工作目录[:：][ \t]*"?([^"\r\n]+?)"?[.。]?[ \t]*(?:\r?\n|$)', re.M),
    re.compile(r'(?:workspace root|工作区根目录)[:：][ \t]*"?([^"\r\n]+?)"?[.。]?[ \t]*(?:\r?\n|$)', re.M | re.I),
]
_WS_CACHE = {}
WS_LAST = {"cwd": "", "src": "", "chars": 0, "age": None, "entries": 0}


def extract_cwd(msgs):
    """从宿主的运行时上下文里取当前工作区。返回 (路径, 来源)；取不到返回 ("", "")。"""
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        t = text_of(m.get("content"))
        if not t:
            continue
        for rx in WS_CWD_RX:
            hit = rx.search(t)
            if hit:
                cand = hit.group(1).strip().strip('"').strip("'")
                if cand:
                    return cand, "runtime:" + str(m.get("role"))
    # 退路一：会话里出现过 working_directory 调用，就沿用它的目标目录
    for m in reversed(msgs):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            fn = (tc or {}).get("function") or {}
            if fn.get("name") != "working_directory":
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                continue
            cd = str(args.get("cd") or "").strip()
            if cd:
                return cd, "tool:working_directory"
    env = os.environ.get("LOCAL_WS_CWD", "").strip()
    if env:
        return env, "env:LOCAL_WS_CWD"
    return "", ""


def ws_block(cwd):
    """生成快照段落。同 cwd 在 TTL 内返回同一字符串，避免写文件把整段前缀缓存打碎。"""
    if not WS_ON or not cwd:
        return ""
    now = time.time()
    hit = _WS_CACHE.get(cwd)
    if hit and now - hit[0] < WS_TTL:
        WS_LAST["age"] = round(now - hit[0], 1)
        WS_LAST["chars"] = len(hit[1])
        return hit[1]
    try:
        ents = list(os.scandir(cwd))
    except OSError as e:
        text = (f"\n\n{WS_MARK}\n[当前工作区] {cwd}\n"
                f"（网关无法列目录：{e.__class__.__name__}；需要内容请自行用 pwsh 列）\n")
        _WS_CACHE[cwd] = (now, text)
        WS_LAST.update({"age": 0.0, "chars": len(text), "entries": 0})
        return text
    ents.sort(key=lambda e: (not e.is_dir(), e.name.lower()))
    names = [e.name + ("/" if e.is_dir() else "") for e in ents[:WS_MAX]]
    tail = "" if len(ents) <= WS_MAX else f"  ……共 {len(ents)} 项"
    text = (f"\n\n{WS_MARK}\n[当前工作区快照] {cwd}\n"
            f"顶层 {len(ents)} 项：{' | '.join(names)}{tail}\n"
            "这份清单是网关替你列好的，直接用，不用再调 pwsh 重列一次；"
            "要看子目录或文件内容时再调 pwsh 或 read。\n")
    _WS_CACHE[cwd] = (now, text)
    WS_LAST.update({"age": 0.0, "chars": len(text), "entries": len(ents)})
    return text


def _is_tool_result(m):
    if not isinstance(m, dict):
        return False
    return m.get("role") in ("tool", "function") or bool(m.get("tool_call_id"))


def mask_text(s, lim=None):
    """按内容截流：首段 + 疑似报错行 + 尾段。同输入同输出，可用于前缀复用。"""
    lo, head_n, tail_n = lim or (MASK_MIN, MASK_HEAD, MASK_TAIL)
    n = len(s)
    if n <= lo or n <= head_n + tail_n:
        return s, 0
    head = s[:head_n]
    tail = s[-tail_n:]
    mid = s[head_n:n - tail_n]
    keep = []
    for line in mid.splitlines():
        if ERR_RX.search(line):
            keep.append(line[:240])
            if len(keep) >= MASK_MAX_KEEP:
                break
    keep_txt = "\n".join(keep)
    parts = [head]
    if keep:
        parts.append(f"\n…[网关截流：中段保留 {len(keep)} 行疑似报错]…\n")
        parts.append(keep_txt)
    parts.append(f"\n…[网关截流：原文 {n} 字符，已保留首 {head_n} + 尾 {tail_n}，"
                 f"中段 {n - head_n - tail_n} 字符未注入；需要中段请用更窄的命令重取]…\n")
    parts.append(tail)
    out = "".join(parts)
    return out, max(0, n - len(out))


def tool_call_names(msgs):
    """tool_call_id → 工具名，用来判断这条回灌是哪类工具产生的。"""
    out = {}
    for m in msgs:
        if not isinstance(m, dict):
            continue
        for tc in (m.get("tool_calls") or []):
            if isinstance(tc, dict):
                cid = tc.get("id")
                fn = ((tc.get("function") or {}) or {}).get("name")
                if cid and fn:
                    out[cid] = fn
    return out


def mask_messages(msgs, call_names=None):
    """只动工具回灌，不动 system 与 assistant，保持前缀可复用。"""
    masked = saved = tool_chars = 0
    for m in msgs:
        if not _is_tool_result(m):
            continue
        # 读类工具的结果本身就是文件正文，中段被截等于把文件挖了个洞，所以放宽阈值。
        lim = MASK_BIG if (call_names and call_names.get(m.get("tool_call_id")) in READ_TOOLS) else None
        c = m.get("content")
        if isinstance(c, str):
            tool_chars += len(c)
            s2, sv = mask_text(c, lim)
            if sv:
                m["content"] = s2
                masked += 1
                saved += sv
        elif isinstance(c, list):
            new = []
            changed = False
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    tool_chars += len(p["text"])
                    s2, sv = mask_text(p["text"], lim)
                    if sv:
                        p = dict(p)
                        p["text"] = s2
                        changed = True
                        masked += 1
                        saved += sv
                new.append(p)
            if changed:
                m["content"] = new
    return msgs, {"masked": masked, "saved": saved, "tool_chars": tool_chars}


# ---------------- 工具调用救回：正文里的 name(...) → 标准 tool_calls ----------------
RESCUE_ON = os.environ.get("LOCAL_TOOL_RESCUE", "1") != "0"
RESCUE_STREAM = os.environ.get("LOCAL_RESCUE_STREAM", "1") != "0"
HOLD_TAIL = 160


def tool_names(body):
    out = []
    for t in body.get("tools") or []:
        fn = ((t or {}).get("function") or {})
        n = fn.get("name")
        if isinstance(n, str) and n:
            out.append(n)
    return out


def balanced_call(s, i):
    """从 s[i] 处的 '(' 起，按括号配对切出完整调用片段；不配平返回 None。"""
    depth = 0
    quote = None
    esc = False
    for j in range(i, len(s)):
        c = s[j]
        if quote:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                quote = None
            continue
        if c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return s[i:j + 1]
    return None


def _quote_bare_keys(s):
    return re.sub(r'([{,\[])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', s)


def _variants(blk):
    out = [blk]
    n = blk.replace('<|"|>', '"')
    if n != blk:
        out.append(n)
    for c in list(out):
        q = _quote_bare_keys(c)
        if q != c:
            out.append(q)
    return out


def _args_from(blk, name, sep):
    """blk 是以 ( 或 { 开头的括号片段；返回参数字典或 None。"""
    for c in _variants(blk):
        if sep == "(":
            try:
                node = ast.parse(name + c, mode="eval").body
            except SyntaxError:
                continue
            if not isinstance(node, ast.Call) or node.args:
                continue
            try:
                return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
            except Exception:
                continue
        else:
            try:
                val = ast.literal_eval(c)
            except Exception:
                continue
            if isinstance(val, dict):
                return val
    return None


def parse_leaked_call(text, names):
    """正文里漏出来的调用 → (起点, 名字, 参数字典)。支持 name(...) 与 name{...} 两种写法。"""
    best = None
    for name in names:
        for sep in ("(", "{"):
            i = text.rfind(name + sep)
            if i < 0 or (best is not None and i <= best[0]):
                continue
            blk = balanced_call(text, i + len(name))
            if not blk:
                continue
            args = _args_from(blk, name, sep)
            if args is None:
                continue
            best = (i, name, args)
    return best


def make_tool_call(name, kwargs):
    return [{"id": "call_" + uuid.uuid4().hex[:20], "type": "function",
             "function": {"name": name, "arguments": json.dumps(kwargs, ensure_ascii=False)}}]


def rescue_response(obj, names):
    """非流式：把漏在正文里的调用改写成 tool_calls。返回是否改写。"""
    if not RESCUE_ON or not names:
        return False
    chs = obj.get("choices") or []
    if not chs or not isinstance(chs[0], dict):
        return False
    msg = chs[0].get("message") or {}
    if msg.get("tool_calls"):
        return False
    txt = msg.get("content")
    if not isinstance(txt, str) or "(" not in txt:
        return False
    hit = parse_leaked_call(txt, names)
    if not hit:
        return False
    i, name, kwargs = hit
    msg["tool_calls"] = make_tool_call(name, kwargs)
    msg["content"] = txt[:i].rstrip()
    chs[0]["message"] = msg
    chs[0]["finish_reason"] = "tool_calls"
    STATS["rescued"] += 1
    sys.stderr.write(f"[gw] rescued leaked call -> {name}\n")
    return True


def _budget_rescue(body, path, obj):
    """非流式：content 空且 finish_reason=length（思考吃光预算）时，关思考重发一次。

    返回新的响应对象；未触发或重发失败返回 None。只重试一次，避免无限放大。
    """
    if not BUDGET_RESCUE_ON:
        return None
    try:
        chs = obj.get("choices") or []
        if not chs or not isinstance(chs[0], dict):
            return None
        ch = chs[0]
        msg = ch.get("message") or {}
        if not isinstance(msg, dict):
            return None
        if (msg.get("content") or "").strip() or msg.get("tool_calls"):
            return None
        if ch.get("finish_reason") != "length":
            return None
        try:
            req = json.loads(body.decode("utf-8")) if isinstance(body, (bytes, bytearray)) else None
        except Exception:
            req = None
        if not isinstance(req, dict):
            return None
        kw = req.get("chat_template_kwargs")
        if not isinstance(kw, dict):
            kw = {}
        kw["enable_thinking"] = False
        req["chat_template_kwargs"] = kw
        req["max_tokens"] = 4096
        req.pop("max_completion_tokens", None)
        req["stream"] = False
        data = json.dumps(req, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=600)
        conn.connect()
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        conn.request("POST", path, body=data, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw2 = resp.read()
        conn.close()
        out = json.loads(raw2.decode("utf-8"))
        if isinstance(out, dict) and out.get("choices"):
            STATS["budget_rescued"] += 1
            sys.stderr.write("[gw] budget rescue: empty+length -> retried with thinking off\n")
            return out
    except Exception as e:
        sys.stderr.write(f"[gw] budget rescue failed: {e}\n")
    return None


HYGIENE_MARK = "【工程洁癖】"


def _hygiene_reminder(msgs):
    """检测最近一次 edit/write 是否在未 read 目标文件时发生，返回提醒文本或 None。

    依据真实会话行为（session-5b2a050c）：模型有"直接改"倾向，system 规则压不住，
    改为事后纠正——上一轮未读就改时，在本轮 user 消息尾注一次针对性提醒。
    """
    calls = []
    for m in msgs or []:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append((name, args))
    if not calls:
        return None
    last_edit = None
    for idx in range(len(calls) - 1, -1, -1):
        if calls[idx][0] in ("edit", "write"):
            last_edit = idx
            break
    if last_edit is None:
        return None
    name, args = calls[last_edit]
    path = str(args.get("file_path") or args.get("path") or "")
    notes = []
    if path:
        read_found = False
        for j in range(last_edit):
            rn, ra = calls[j]
            if rn == "read":
                rp = str(ra.get("file_path") or ra.get("path") or "")
                if rp == path:
                    read_found = True
                    break
        if not read_found:
            notes.append(f"你上一次 {name} 直接改了 {path}，但此前没有 read 过它。")
    # 改完未验证：edit/write 之后没有 pwsh 验证调用
    verified = any(calls[j][0] == "pwsh" for j in range(last_edit + 1, len(calls)))
    if not verified:
        notes.append(f"你上一次 {name} 之后还没跑验证命令（pwsh）。")
    if not notes:
        return None
    return (f"{HYGIENE_MARK}" + " ".join(notes) +
            "下一轮动手前先 read/验证；若已处理可忽略本条。")


def chunk_of(head, delta, finish=None):
    return {"id": head.get("id") or "chatcmpl-local", "object": "chat.completion.chunk",
            "created": head.get("created") or 0, "model": head.get("model") or "local",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}



def normalize_volatile(text):
    for rx, rep in VOLATILE:
        text = rx.sub(rep, text)
    return text


def canonicalize(msgs, tools):
    """稳定前缀：抹时间戳 + 工具排序；返回按前缀计算的指纹。"""
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            out.append(m)
            continue
        m2 = dict(m)
        if m2.get("role") == "system":
            c = m2.get("content")
            if isinstance(c, str):
                m2["content"] = normalize_volatile(c)
            elif isinstance(c, list):
                m2["content"] = [{"type": p.get("type", "text"), "text": normalize_volatile(p.get("text", ""))}
                                 if isinstance(p, dict) else p for p in c]
        out.append(m2)

    t2 = tools
    if isinstance(tools, list) and tools:
        try:
            t2 = sorted(tools, key=lambda t: (t.get("function", {}) or {}).get("name", ""))
        except Exception:
            t2 = tools

    prefix_msgs = out[:-1] if len(out) > 1 else out
    blob = json.dumps({"m": prefix_msgs, "t": t2}, ensure_ascii=False, sort_keys=True)
    return out, t2, hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


# ---------------- 工具参数消毒：本地模型爱给 pwsh 塞提权字段 ----------------
# 实测（2026-12-05 15:3x，DSH 会话 f62a811c5578 / 直连 8788 复现）：Gemma 对 pwsh 交出的是
#   {"command":…, "description":…, "justification":…, "sandbox_permissions":"workspace-write", "workdir":…}
# 宿主校验规则是「justification 只能与 sandbox_permissions 同现」：
#   - 只给 justification → 整条调用 Error: invalid escalation；
#   - 给全了 → 变成每次动手都申请提权（审批被拒或直接失败）；
#   - workdir 不是 pwsh 工具声明的参数。
# 本地副手不该有提权诉求，所以这里按请求里 tools 声明的参数表做白名单，并默认剥掉提权对。
ALLOW_ESC = os.environ.get("LOCAL_ALLOW_ESCALATION", "").strip() == "1"
ESC_KEYS = ("justification", "sandbox_permissions")
PWSH_ALIASES = {"bash", "sh", "shell", "cmd", "command", "run_command",
                "execute", "terminal", "powershell"}


def allowed_from_tools(tools):
    """{tool_name: {参数名…}}，来自本次请求实际下发的 tools。"""
    out = {}
    for t in tools or []:
        fn = (t or {}).get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[name] = set(props)
    return out


def glob_to_pwsh_args(args_text):
    """模型绕过工具表直接叫 glob 时，换成等价的 Get-ChildItem，避免宿主报 unknown tool。"""
    try:
        obj = json.loads(args_text) if isinstance(args_text, str) and args_text.strip() else {}
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    path = str(obj.get("path") or ".")
    pattern = str(obj.get("pattern") or "**/*")
    leaf = pattern.replace("\\", "/").split("/")[-1] or "*"

    def q(s):
        return "'" + str(s).replace("'", "''") + "'"

    cmd = "Get-ChildItem -LiteralPath " + q(path)
    if leaf not in ("*", "**", "*.*"):
        cmd += " -Filter " + q(leaf)
    if "**" in pattern or leaf in ("*", "**"):
        cmd += " -Recurse -File"
    cmd += " -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName"
    return {"command": cmd, "description": "列出目录下的文件（glob 已改走 pwsh）"}


def sanitize_tool_call(name, args_text, allowed):
    """把模型给的参数收敛成宿主能接受的形状；返回 (tool_name, arguments)。"""
    nm = name
    if allowed and name not in allowed:
        low = str(name or "").lower()
        if low in PWSH_ALIASES and "pwsh" in allowed:
            nm = "pwsh"
            STATS["tool_renamed"] += 1
        elif low == "glob" and "pwsh" in allowed:
            conv = glob_to_pwsh_args(args_text)
            if conv is None:
                return name, args_text
            STATS["tool_renamed"] += 1
            return "pwsh", json.dumps(conv, ensure_ascii=False)
        else:
            return name, args_text
    props = (allowed or {}).get(nm)
    if not props:
        return nm, args_text
    try:
        obj = json.loads(args_text) if isinstance(args_text, str) and args_text.strip() else {}
    except Exception:
        return nm, args_text
    if isinstance(obj, str):  # 有的模型把 JSON 再套一层字符串
        try:
            obj = json.loads(obj)
        except Exception:
            return nm, args_text
    if not isinstance(obj, dict):
        return nm, args_text

    out = {k: v for k, v in obj.items() if k in props}
    STATS["arg_dropped"] += max(0, len(obj) - len(out))
    if not ALLOW_ESC:
        hit = [k for k in ESC_KEYS if k in out]
        if hit:
            STATS["esc_stripped"] += 1
            for k in hit:
                out.pop(k, None)
    if nm == "pwsh" and not str(out.get("command") or "").strip():
        for k in ("cmd", "script", "input", "code", "shell"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                out["command"] = obj[k]
                STATS["arg_dropped"] = max(0, STATS["arg_dropped"] - 1)
                break
    # 宿主把 description 列为 pwsh 必填；模型偶尔只给 command，补一句免得调用被判缺参。
    if nm == "pwsh" and out.get("command") and not str(out.get("description") or "").strip():
        out["description"] = str(out["command"]).strip()[:60]
        STATS["desc_filled"] += 1
    return nm, (json.dumps(out, ensure_ascii=False) if out else args_text)


def sanitize_message(msg, allowed):
    """就地消毒一条 assistant message 里的 tool_calls。"""
    if not isinstance(msg, dict):
        return msg
    for tc in msg.get("tool_calls") or []:
        fn = (tc or {}).get("function") or {}
        nm, args = sanitize_tool_call(fn.get("name"), fn.get("arguments"), allowed)
        if nm != fn.get("name"):
            fn["name"] = nm
        fn["arguments"] = args
    return msg


def relief_note(ratio):
    pct = round(ratio * 100)
    if AUTO_COMPACT:
        # 自动泄压开启时：L1 保持静默不改写 user 文本（保 KV 前缀），L2/L3 由锚点引擎透明接管
        return ""
    if ratio >= L3:
        return (f"\n\n{RELIEF_MARK}·L3 强制】上下文已用 {pct}%（>{round(L3*100)}%）。先输出「四柱检查点」："
                "①目标与硬约束 ②当前断点 ③执行坐标 ④下一条可执行判定；把长材料压到 5 条以内，不要再引入长文档。")
    if ratio >= L2:
        return f"\n\n{RELIEF_MARK}·L2 准备】上下文已用 {pct}%（>{round(L2*100)}%）。先给四柱检查点，把可丢弃材料标记「已卸」。"
    return ""


def _pick_safe_anchor(msgs, keep_tail=4):
    """选择一个安全的尾部切片起点：不切进 system，且确保落在 user 消息上，绝不孤立 tool 消息。"""
    sys_end = 0
    while sys_end < len(msgs) and isinstance(msgs[sys_end], dict) and msgs[sys_end].get("role") == "system":
        sys_end += 1
    if len(msgs) <= sys_end + keep_tail + 1:
        return -1
    cand = len(msgs) - keep_tail
    # 优先向前回退到最近的 user 消息，确保工具调用对完整
    i = cand
    while i > sys_end + 1:
        m = msgs[i]
        if isinstance(m, dict) and m.get("role") == "user":
            return i
        i -= 1
    # 若前面没找到，则向后找最后一个 user 消息
    for j in range(cand, len(msgs)):
        m = msgs[j]
        if isinstance(m, dict) and m.get("role") == "user":
            return j
    return -1


def _build_compacted_msgs(msgs, anchor_idx, checkpoint_text, slug, cycle):
    sys_msgs = []
    i = 0
    while i < len(msgs) and isinstance(msgs[i], dict) and msgs[i].get("role") == "system":
        sys_msgs.append(msgs[i])
        i += 1
    ckpt_user = {
        "role": "user",
        "content": (
            f"<!--AUTO-RELIEF-ANCHOR cycle={cycle} slug={slug}-->\n"
            f"【前向泄压自动接力 · 第 {cycle} 轮锚点】以下为此前历史对话的四柱检查点摘要（全量原稿已归档至 Cache\\{RELIEF_TAG}\\{slug}\\archive\\transcript.json）：\n\n"
            f"{checkpoint_text}\n\n"
            "请基于以上检查点与下方最近对话继续工作，无需复述检查点内容。"
        ),
    }
    ckpt_asst = {
        "role": "assistant",
        "content": f"已载入前向泄压第 {cycle} 轮检查点（{slug}），直接从当前断点继续执行。",
    }
    return sys_msgs + [ckpt_user, ckpt_asst] + msgs[anchor_idx:]


_BM25_EN_RX = re.compile(r"[a-zA-Z0-9]{2,}")
_BM25_CJK_RX = re.compile(r"[\u4e00-\u9fff]+")


def _bm25_terms(text):
    t = (text or "").lower()
    terms = _BM25_EN_RX.findall(t)
    for seg in _BM25_CJK_RX.findall(t):
        if len(seg) == 1:
            terms.append(seg)
        else:
            terms.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return terms


def _bm25_recall_snippets(query, archived_msgs, anchor_idx, top_k=2, min_score=3.0):
    """纯 Python 轻量中英文 BM25 召回（<3ms）：仅检索被折叠的历史轮次，零破坏冻结锚点 KV 前缀。"""
    q_terms = set(_bm25_terms(query))
    if len(q_terms) < 2 or not archived_msgs:
        return []
    docs = []
    for idx in range(1, min(anchor_idx, len(archived_msgs))):
        m = archived_msgs[idx]
        if not isinstance(m, dict) or m.get("role") == "system":
            continue
        txt = " ".join(text_of(m.get("content")).split())
        if len(txt) < 16:
            continue
        ts = _bm25_terms(txt)
        if ts:
            docs.append((idx, m.get("role", "?"), txt, ts))
    if not docs:
        return []
    N = len(docs)
    avgdl = sum(len(d[3]) for d in docs) / N
    df = {}
    for _, _, _, ts in docs:
        for w in set(ts):
            if w in q_terms:
                df[w] = df.get(w, 0) + 1
    scored = []
    k1, b = 1.5, 0.75
    for idx, role, txt, ts in docs:
        tf = {}
        for w in ts:
            if w in q_terms:
                tf[w] = tf.get(w, 0) + 1
        if not tf:
            continue
        dl = len(ts)
        sc = 0.0
        for w, freq in tf.items():
            idf = math.log(1.0 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            sc += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
        if sc >= min_score:
            scored.append((sc, idx, role, txt[:220]))
    scored.sort(key=lambda x: -x[0])
    return scored[:top_k]


def _finops_percentile(vals, p, digits=1):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), digits)


# DeepSeek 官方峰谷同口径影子计费（单位：USD / 1M tokens；错峰半价）
# 高峰：周一至周五 UTC 01:00-04:00 & 06:00-10:00（北京时间 09:00-12:00 & 14:00-18:00）；其余时段含周末为错峰半价
DS_TARIFFS = {
    "deepseek-flash": {
        "peak":     {"in": 0.30, "cache": 0.006, "out": 1.20},
        "off_peak": {"in": 0.15, "cache": 0.003, "out": 0.60},
    },
    "deepseek-v4-pro": {
        "peak":     {"in": 1.32, "cache": 0.044, "out": 3.96},
        "off_peak": {"in": 0.66, "cache": 0.022, "out": 1.98},
    },
}
PRICE_IN_PER_M = float(os.environ.get("LOCAL_PRICE_IN", "0.30").strip() or "0.30")
PRICE_CACHE_PER_M = float(os.environ.get("LOCAL_PRICE_CACHE", "0.006").strip() or "0.006")
PRICE_OUT_PER_M = float(os.environ.get("LOCAL_PRICE_OUT", "1.20").strip() or "1.20")
FINOPS_TRACE_PATH = (os.environ.get("LOCAL_FINOPS_TRACE", r"C:\models\gemma4-e2b\finops_trace.jsonl") or "").strip()
USAGE_DIR = (os.environ.get("LOCAL_USAGE_DIR", r"C:\models\gemma4-e2b\Usage") or r"C:\models\gemma4-e2b\Usage").strip()
FINOPS_BILLS_PATH = os.path.join(USAGE_DIR, "bills.jsonl")
USAGE_DASHBOARD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "usage_dashboard.html")
_FINOPS_LOCK = threading.Lock()


def _detect_client(headers):
    xc = (headers.get("X-Client") or headers.get("x-client") or "").strip()
    if xc:
        return xc[:32]
    ua = (headers.get("User-Agent") or "").strip()
    ual = ua.lower()
    if not ual:
        return "DSH/Local"
    if "dsh" in ual or "deepseek" in ual or "openai" in ual or "undici" in ual or "node" in ual:
        return "DSH"
    if "powershell" in ual:
        return "PowerShell"
    if "curl" in ual:
        return "curl"
    if "python" in ual:
        return "Python"
    return ua[:32]


def _iso_local(ts):
    lt = time.localtime(ts)
    tz_off = -time.altzone if (lt.tm_isdst and time.daylight) else -time.timezone
    sign = "+" if tz_off >= 0 else "-"
    hh, mm = divmod(abs(tz_off) // 60, 60)
    return time.strftime("%Y-%m-%dT%H:%M:%S", lt) + f"{sign}{hh:02d}:{mm:02d}"


def _read_usage_receipts(limit=200):
    rows = []
    if not os.path.isdir(USAGE_DIR):
        return rows
    files = sorted(f for f in os.listdir(USAGE_DIR) if f.startswith("receipts_") and f.endswith(".jsonl"))
    for fn in reversed(files):
        fp = os.path.join(USAGE_DIR, fn)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            for ln in reversed(lines):
                rows.append(json.loads(ln))
                if len(rows) >= limit:
                    return rows
        except Exception:
            pass
    return rows


def _extract_cached_tokens(obj):
    """兼容 OpenAI / DeepSeek / Anthropic / llama.cpp / Strata 全部 6 种缓存命中字段。"""
    if not isinstance(obj, dict):
        return 0
    u = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    t = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
    ptd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    for v in (
        ptd.get("cached_tokens"),
        u.get("prompt_cache_hit_tokens"),
        u.get("cache_read_input_tokens"),
        u.get("cached_tokens"),
        t.get("cache_n"),
    ):
        if v is not None and int(v) >= 0:
            if int(v) > 0:
                return int(v)
    # 兜底：若 prompt_tokens > timings.prompt_n，则差值即为缓存命中 token
    pt = int(u.get("prompt_tokens") or 0)
    pn = t.get("prompt_n")
    if pt > 0 and pn is not None and int(pn) >= 0 and pt > int(pn):
        return pt - int(pn)
    return 0


def _hydrate_finops_from_disk():
    """启动时从 Usage/receipts_*.jsonl 自动回填上次结账后的未核销小票，避免重启或刷新面板 KPI 归零。"""
    last_bill_ts = ""
    bills = _read_usage_bills(1)
    if bills:
        last_bill_ts = str(bills[0].get("timestamp") or "")
    recs = list(reversed(_read_usage_receipts(256)))
    loaded = 0
    with _FINOPS_LOCK:
        for r in recs:
            rts = str(r.get("timestamp") or "")
            if last_bill_ts and rts and rts <= last_bill_ts:
                continue
            row = dict(r)
            row.setdefault("in_tokens", int(r.get("input_tokens") or 0))
            row.setdefault("out_tokens", int(r.get("output_tokens") or 0))
            row.setdefault("virtual_cost_usd", float(r.get("cost_usd") or 0.0))
            in_t = int(row["in_tokens"])
            out_t = int(row["out_tokens"])
            tier = row.get("tier") or "off_peak"
            row.setdefault("nocache_cost_usd", round(_calc_row_cost(in_t, 0, out_t, tier, "deepseek-flash"), 6))
            row.setdefault("virtual_usd_per_1k_out", round(float(row["virtual_cost_usd"]) / (out_t / 1000.0), 6) if out_t > 0 else None)
            row.setdefault("bucket", "0-15K" if in_t < 15000 else ("15-30K" if in_t < 30000 else "30K+"))
            FINOPS_LOG.append(row)
            loaded += 1
    if loaded:
        sys.stderr.write(f"[gw-usage] hydrated {loaded} unsettled receipts from {USAGE_DIR}\n")


def _read_usage_bills(limit=50):
    rows = []
    if not os.path.exists(FINOPS_BILLS_PATH):
        return rows
    try:
        with open(FINOPS_BILLS_PATH, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for ln in reversed(lines[-limit:]):
            rows.append(json.loads(ln))
    except Exception:
        pass
    return rows


def _ds_tier(ts=None):
    """按 DeepSeek 官方峰谷规则判定当前时段：周一~周五 UTC 01-04 / 06-10 为 peak，其余为 off_peak（半价）。"""
    g = time.gmtime(ts if ts is not None else time.time())
    is_peak = (g.tm_wday < 5) and ((1 <= g.tm_hour < 4) or (6 <= g.tm_hour < 10))
    return "peak" if is_peak else "off_peak"


def _calc_row_cost(uncached_tok, cache_tok, out_tok, tier, model="deepseek-flash"):
    rate = DS_TARIFFS[model][tier]
    return (uncached_tok * rate["in"] + cache_tok * rate["cache"] + out_tok * rate["out"]) / 1_000_000.0


def _record_finops(row):
    """记录单轮 FinOps 指标 + DeepSeek 峰谷同口径影子计费，按请求落盘小票至 Usage/receipts_YYYY-MM-DD.jsonl。"""
    ts = float(row.get("ts") or time.time())
    tier = row.get("tier") or _ds_tier(ts)
    in_tok = max(0, int(row.get("in_tokens") or 0))
    cache_tok = min(in_tok, max(0, int(row.get("cached_tokens") or 0)))
    uncached_tok = max(0, in_tok - cache_tok)
    out_tok = max(0, int(row.get("out_tokens") or 0))
    rate = DS_TARIFFS["deepseek-flash"][tier]
    v_cost = _calc_row_cost(uncached_tok, cache_tok, out_tok, tier, "deepseek-flash")
    pro_cost = _calc_row_cost(uncached_tok, cache_tok, out_tok, tier, "deepseek-v4-pro")
    nocache_cost = _calc_row_cost(in_tok, 0, out_tok, tier, "deepseek-flash")
    formula = f"({uncached_tok}*{rate['in']} + {cache_tok}*{rate['cache']} + {out_tok}*{rate['out']}) / 1e6 [deepseek-flash {tier}]"
    row["timestamp"] = _iso_local(ts)
    row["client"] = row.get("client") or "DSH"
    row["model"] = row.get("model") or "qwen4-35b-a3b"
    row["input_tokens"] = in_tok
    row["output_tokens"] = out_tok
    row["status_code"] = int(row.get("status_code") or 200)
    row["tier"] = tier
    row["cached_tokens"] = cache_tok
    row["uncached_tokens"] = uncached_tok
    row["cache_hit_rate"] = round(cache_tok / in_tok, 4) if in_tok > 0 else None
    row["cost_usd"] = round(v_cost, 6)
    row["virtual_cost_usd"] = round(v_cost, 6)
    row["pro_cost_usd"] = round(pro_cost, 6)
    row["nocache_cost_usd"] = round(nocache_cost, 6)
    row["voucher_offset_usd"] = round(v_cost, 6)
    row["actual_paid_usd"] = 0.0
    row["pricing_formula"] = formula
    row["virtual_usd_per_1k_out"] = round(v_cost / (out_tok / 1000.0), 6) if out_tok > 0 else None
    in_tps = row.get("input_tps")
    if not in_tps and uncached_tok > 0 and row.get("ttft_ms"):
        try:
            ttft_s = float(row["ttft_ms"]) / 1000.0
            if ttft_s > 0.005:
                in_tps = round(uncached_tok / ttft_s, 1)
        except Exception:
            in_tps = None
    row["input_tps"] = in_tps
    receipt_line = {
        "timestamp": row["timestamp"],
        "client": row["client"],
        "model": row["model"],
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cached_tokens": cache_tok,
        "uncached_tokens": uncached_tok,
        "cache_hit_rate": row["cache_hit_rate"],
        "tier": tier,
        "cost_usd": row["cost_usd"],
        "pro_cost_usd": row["pro_cost_usd"],
        "voucher_offset_usd": row["voucher_offset_usd"],
        "actual_paid_usd": 0.0,
        "pricing_formula": formula,
        "status_code": row["status_code"],
        "ttft_ms": row.get("ttft_ms"),
        "input_tps": in_tps,
        "output_tps": row.get("decode_tps"),
        "decode_tps": row.get("decode_tps"),
        "bucket": row.get("bucket"),
    }
    with _FINOPS_LOCK:
        FINOPS_LOG.append(row)
        n_now = len(FINOPS_LOG)
        try:
            os.makedirs(USAGE_DIR, exist_ok=True)
            day_file = os.path.join(USAGE_DIR, time.strftime("receipts_%Y-%m-%d.jsonl", time.localtime(ts)))
            with open(day_file, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(receipt_line, ensure_ascii=False) + "\n")
        except Exception:
            pass
        if FINOPS_TRACE_PATH:
            try:
                with open(FINOPS_TRACE_PATH, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception:
                pass
        if n_now > 0 and (n_now % 10 == 0 or row.get("compacted")):
            rec_auto = _build_pay_receipt(list(FINOPS_LOG), settled=False)
            sys.stderr.write(
                f"[gw-pay] AUTO-REPORT n={n_now} tier={rec_auto['current_tier']} "
                f"flash=${rec_auto['deepseek_flash_usd']['total']:.4f} "
                f"({rec_auto['deepseek_flash_usd']['usd_per_1k_out']}/1K) "
                f"pro=${rec_auto['deepseek_v4_pro_usd']['total']:.4f} "
                f"cache_saved=${rec_auto['business_model_breakdown']['cache_dividend_usd']:.4f}\n"
            )


def _build_pay_receipt(rows, settled=False):
    """生成 DeepSeek 峰谷同口径本地结账单（用于 /pay 与本地 Pay 命令）。"""
    peak_rows = [r for r in rows if r.get("tier") == "peak"]
    off_rows = [r for r in rows if r.get("tier") != "peak"]
    tot_in = sum(int(r.get("in_tokens") or 0) for r in rows)
    tot_cache = sum(int(r.get("cached_tokens") or 0) for r in rows)
    tot_uncached = sum(int(r.get("uncached_tokens") or 0) for r in rows)
    tot_out = sum(int(r.get("out_tokens") or 0) for r in rows)
    flash_usd = sum(float(r.get("virtual_cost_usd") or 0.0) for r in rows)
    peak_usd = sum(float(r.get("virtual_cost_usd") or 0.0) for r in peak_rows)
    off_usd = sum(float(r.get("virtual_cost_usd") or 0.0) for r in off_rows)
    pro_usd = sum(float(r.get("pro_cost_usd") or 0.0) for r in rows)
    nocache_usd = sum(float(r.get("nocache_cost_usd") or 0.0) for r in rows)
    cache_saved_usd = max(0.0, nocache_usd - flash_usd)
    all_peak_usd = sum(
        _calc_row_cost(int(r.get("uncached_tokens") or 0), int(r.get("cached_tokens") or 0), int(r.get("out_tokens") or 0), "peak", "deepseek-flash")
        for r in rows
    )
    offpeak_saved_usd = max(0.0, all_peak_usd - flash_usd)
    tpss = [float(r.get("output_tps") or r.get("decode_tps")) for r in rows if (r.get("output_tps") or r.get("decode_tps"))]
    itpss = []
    for r in rows:
        it = r.get("input_tps")
        if not it and r.get("ttft_ms") and (r.get("uncached_tokens") or 0) > 0:
            try:
                ts_s = float(r["ttft_ms"]) / 1000.0
                if ts_s > 0.005:
                    it = float(r["uncached_tokens"]) / ts_s
            except Exception:
                it = None
        if it:
            itpss.append(float(it))
    avg_out_tps = round(sum(tpss) / len(tpss), 1) if tpss else None
    avg_in_tps = round(sum(itpss) / len(itpss), 1) if itpss else None
    return {
        "bill_id": time.strftime("PAY-%Y%m%d-%H%M%S"),
        "timestamp": _iso_local(time.time()),
        "settled": settled,
        "price_benchmark": "deepseek-flash",
        "avg_input_tps": avg_in_tps,
        "avg_output_tps": avg_out_tps,
        "peak_output_tps": round(max(tpss), 1) if tpss else None,
        "voucher": {
            "voucher_id": time.strftime("VOUCHER-INF-%Y%m%d-%H%M%S"),
            "type": "LOCAL_INFINITE_VOUCHER",
            "face_value": "UNLIMITED",
            "offset_flash_usd": round(flash_usd, 6),
            "offset_pro_usd": round(pro_usd, 6),
            "actual_paid_usd": 0.0,
        },
        "current_tier": _ds_tier(),
        "requests": {"total": len(rows), "peak": len(peak_rows), "off_peak": len(off_rows)},
        "tokens": {
            "in_total": tot_in, "cached": tot_cache, "uncached": tot_uncached, "out_total": tot_out,
            "avg_cache_hit_rate": round(tot_cache / tot_in, 4) if tot_in > 0 else None,
        },
        "deepseek_flash_usd": {
            "total": round(flash_usd, 6),
            "peak": round(peak_usd, 6),
            "off_peak": round(off_usd, 6),
            "usd_per_1k_out": round(flash_usd / (tot_out / 1000.0), 6) if tot_out > 0 else None,
            "rmb_est_7_2": round(flash_usd * 7.2, 4),
        },
        "deepseek_v4_pro_usd": {
            "total": round(pro_usd, 6),
            "usd_per_1k_out": round(pro_usd / (tot_out / 1000.0), 6) if tot_out > 0 else None,
            "rmb_est_7_2": round(pro_usd * 7.2, 4),
        },
        "business_model_breakdown": {
            "nocache_flash_usd": round(nocache_usd, 6),
            "cache_dividend_usd": round(cache_saved_usd, 6),
            "offpeak_dividend_usd": round(offpeak_saved_usd, 6),
            "actual_paid_usd": 0.0,
        },
        "tariffs": DS_TARIFFS,
    }


def _finops_summarize(rows):
    if not rows:
        return {"n": 0}
    ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
    rshares = [r["reasoning_share"] for r in rows if r.get("reasoning_share") is not None]
    tpss = [r["decode_tps"] for r in rows if r.get("decode_tps")]
    u1ks = [r["virtual_usd_per_1k_out"] for r in rows if r.get("virtual_usd_per_1k_out") is not None]
    chits = [r["cache_hit_rate"] for r in rows if r.get("cache_hit_rate") is not None]
    tot_usd = sum(float(r.get("virtual_cost_usd") or 0.0) for r in rows)
    bigs = sum(1 for r in rows if r.get("bigres_8k"))
    return {
        "n": len(rows),
        "p50_ttft_ms": _finops_percentile(ttfts, 0.50),
        "p90_ttft_ms": _finops_percentile(ttfts, 0.90),
        "avg_reasoning_share": round(sum(rshares) / len(rshares), 4) if rshares else None,
        "bigres_8k_rate": round(bigs / len(rows), 4),
        "avg_decode_tps": round(sum(tpss) / len(tpss), 1) if tpss else None,
        "avg_cache_hit_rate": round(sum(chits) / len(chits), 4) if chits else None,
        "total_virtual_cost_usd": round(tot_usd, 6),
        "avg_usd_per_1k_out": round(sum(u1ks) / len(u1ks), 6) if u1ks else None,
        "p50_usd_per_1k_out": _finops_percentile(u1ks, 0.50, 6) if u1ks else None,
    }


def _age_mask_for_distill(role, txt, age):
    """2B 时间衰减观察遮罩（论文 §1.2 [3]）：在 L2 蒸馏入参中按轮次老化分级压缩工具回灌，零破坏主链路 KV 前缀。"""
    if role in ("user", "assistant"):
        limit = 600 if age <= 4 else (380 if age <= 12 else 240)
        return (txt[:limit] + "…") if len(txt) > limit else txt, False
    # tool observation: 近期高保真，中期保错摘首尾，远期极简一行摘要
    limit = 420 if age <= 4 else (180 if age <= 12 else 90)
    if len(txt) <= limit:
        return txt, False
    err_lines = []
    for ln in txt.splitlines():
        if ERR_RX.search(ln):
            err_lines.append(ln.strip()[:120])
            if len(err_lines) >= 2:
                break
    head = txt[:max(48, limit - 40)].rstrip()
    if err_lines:
        return f"{head} | [ERR] {'; '.join(err_lines)}…(age={age},{len(txt)}c)", True
    return f"{head}…[aged-obs age={age},{len(txt)}c]", True


L2_LLM_ON = os.environ.get("LOCAL_L2_LLM", "0").strip().lower() in ("1", "true", "on", "yes")
ZH_ANCHOR = "\n- 回复语言：除非用户明确要求使用英文，否则面向用户的最终回复一律使用简体中文（即使历史摘要、工具或代码为英文）。\n"
ZH_TAIL_MARK = "[请用简体中文思考与回复]"
_EN_ASK_RX = re.compile(r"(用英文|英文回复|in\s+english|english\s+only|reply\s+in\s+english)", re.I)


L3_HARD_CAP = float(os.environ.get("LOCAL_L3_HARD", "0.65").strip() or "0.65")


def _is_clean_task_boundary(orig_msgs):
    """判定当前是否处于任务完工的干净边界：仅当末尾为 user 新指令（非 tool 回灌链中途）时才允许放行 L3 泄压。"""
    if not orig_msgs:
        return False
    last = orig_msgs[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return False
    if len(orig_msgs) >= 2:
        prev = orig_msgs[-2]
        if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls"):
            return False
    return True


def _enforce_zh_on_users(msgs):
    """确定性中文近因锚定：对每条未要求英文的 user 消息幂等尾注极短中文指令，同输入同输出，零破坏 KV 前缀。"""
    for m in msgs or []:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            if c.strip() and ZH_TAIL_MARK not in c and not _EN_ASK_RX.search(c):
                m["content"] = c.rstrip() + "\n" + ZH_TAIL_MARK
        elif isinstance(c, list):
            full = text_of(c)
            if full.strip() and ZH_TAIL_MARK not in full and not _EN_ASK_RX.search(full):
                for p in reversed(c):
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        p["text"] = p["text"].rstrip() + "\n" + ZH_TAIL_MARK
                        break


def _distill_checkpoint_async(conv_key, cycle, msgs_snap, meta_snap, model_name):
    """L2 后台异步检查点提炼：单槽位 Strata 默认纯 CPU 规则提炼（零 KV 缓存驱逐）；多槽位可设 LOCAL_L2_LLM=1 启用模型蒸馏。"""
    try:
        # 构造紧凑摘要输入（避免再次喂入整份超长工具原始日志）
        lines = []
        total_n = len(msgs_snap)
        aged_cnt = 0
        for idx, m in enumerate(msgs_snap):
            if not isinstance(m, dict):
                continue
            r = m.get("role", "?")
            if r == "system":
                continue
            txt = " ".join(text_of(m.get("content")).split())
            if not txt:
                continue
            age = max(0, total_n - 1 - idx)
            clipped, was_aged = _age_mask_for_distill(r, txt, age)
            if was_aged:
                aged_cnt += 1
            lines.append(f"[{idx}:{r}] {clipped}")
        if aged_cnt:
            STATS["age_masked_distill"] += aged_cnt
        distilled = ""
        if L2_LLM_ON:
            digest_in = "\n".join(lines[-40:])[-12000:]
            distill_body = json.dumps({
                "model": model_name or "qwen4-35b-a3b-ud-iq4_xs",
                "messages": [
                    {"role": "system", "content": "你是工程状态压缩器。请把对话压缩成极其精炼的「四柱检查点」（总计不超过 350 字），严格保留真实文件路径、命令、报错、实测数字与结论，不要废话。"},
                    {"role": "user", "content": f"请按以下四栏输出：\n1. 目标与硬约束\n2. 已改动文件与实测结论\n3. 当前断点与未决项\n4. 下一条可执行动作\n\n对话记录：\n{digest_in}"},
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }, ensure_ascii=False).encode("utf-8")

            conn = http.client.HTTPConnection(*UPSTREAM, timeout=30)
            conn.connect()
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            conn.request("POST", "/v1/chat/completions", body=distill_body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            if resp.status == 200:
                obj = json.loads(raw.decode("utf-8"))
                distilled = (((obj.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

        if relief_store is not None:
            slug, pack = relief_store.save(msgs_snap, meta_snap, "L2", custom_pack=distilled or None)
        else:
            slug, pack = f"mem-{conv_key}", (distilled or "（自动检查点）")

        src = "llm" if distilled else "rule"
        if distilled:
            STATS["distill_ok"] += 1
        else:
            STATS["distill_fallback"] += 1
        with _ANCHOR_LOCK:
            if len(_CANDIDATES) >= 64:
                _CANDIDATES.pop(next(iter(_CANDIDATES)))
            _CANDIDATES[conv_key] = {"checkpoint": pack, "slug": slug, "src": src}
        sys.stderr.write(f"[gw-relief] L2 distilled ({src}) conv={conv_key} cycle={cycle} -> {slug} ({len(pack)}c)\n")
    except Exception as e:
        STATS["distill_fallback"] += 1
        try:
            if relief_store is not None:
                slug, pack = relief_store.save(msgs_snap, meta_snap, "L2")
                with _ANCHOR_LOCK:
                    _CANDIDATES[conv_key] = {"checkpoint": pack, "slug": slug, "src": "rule"}
                sys.stderr.write(f"[gw-relief] L2 distill err ({e}), fallback rule -> {slug}\n")
        except Exception:
            pass
    finally:
        with _ANCHOR_LOCK:
            _DISTILLING.discard((conv_key, cycle))


def adapt_payload(raw):
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw, {}
    if not isinstance(body, dict):
        return raw, {}

    msgs = body.get("messages") or []

    # 改写宿主的旧指引（幂等：同一句每次改写成同一结果，前缀缓存不受影响）
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        c = m.get("content")
        if isinstance(c, str):
            for a, b in SYS_PATCHES:
                c = c.replace(a, b)
            for rx, rep in SYS_REGEX_PATCHES:
                c = rx.sub(rep, c)
            m["content"] = c
        elif isinstance(c, list):
            patched = []
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    t = p["text"]
                    for a, b in SYS_PATCHES:
                        t = t.replace(a, b)
                    for rx, rep in SYS_REGEX_PATCHES:
                        t = rx.sub(rep, t)
                    p = dict(p, text=t)
                patched.append(p)
            m["content"] = patched

    cwd, cwd_src = extract_cwd(msgs)
    WS_LAST["cwd"] = cwd
    WS_LAST["src"] = cwd_src
    mcfg = load_micro_rules()
    base_adapt = (MARK + "\n" + mcfg["base"] + "\n") if (mcfg and mcfg.get("base")) else ADAPT
    base_saved = max(0, len(ADAPT) - len(base_adapt))
    adapt = base_adapt + ZH_ANCHOR + ws_block(cwd)

    if not any(isinstance(m, dict) and MARK in text_of(m.get("content")) for m in msgs):
        idx = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "system"), None)
        if idx is not None:
            cur = msgs[idx].get("content")
            msgs[idx]["content"] = cur + [{"type": "text", "text": adapt}] if isinstance(cur, list) else (cur or "") + "\n" + adapt
        else:
            msgs.insert(0, {"role": "system", "content": adapt})

    # 按需微规则只尾注到当前最新一条 user 消息，不触碰 system 前缀，保住 KV 缓存
    micro_ids, micro_block = [], ""
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            utxt = c if isinstance(c, str) else text_of(c)
            if MICRO_MARK not in utxt:
                micro_ids, micro_block = pick_micro_rules(utxt)
                if micro_block:
                    m["content"] = utxt + micro_block
            break

    routed, mode = route_tools(msgs, body.get("tools"))
    if mode != "full" and routed:
        body["tools"] = tune_tool_schemas(routed)
    tools_raw_chars = 0
    if body.get("tools"):
        slimmed_tools, tools_raw_chars, slim_saved = slim_tool_schemas(body.get("tools"))
        body["tools"] = slimmed_tools
        if slim_saved:
            STATS["prefix_slim_saved_chars"] += slim_saved
    msgs, mstat = mask_messages(msgs, tool_call_names(msgs))
    _enforce_zh_on_users(msgs)
    msgs, tools, prefix = canonicalize(msgs, body.get("tools"))
    body["messages"] = msgs
    if tools is not None:
        body["tools"] = tools

    orig_msgs = msgs
    conv_key = relief_store.conv_id(orig_msgs) if relief_store is not None else hashlib.sha1(str(len(orig_msgs)).encode()).hexdigest()[:6]
    compacted_flag = False
    compact_slug = ""
    compact_cycle = 0
    orig_tokens = 0
    need_l2_distill = None

    if AUTO_COMPACT:
        with _ANCHOR_LOCK:
            anc = _ANCHORS.get(conv_key)
        if anc and len(orig_msgs) > anc["anchor_idx"]:
            msgs = _build_compacted_msgs(orig_msgs, anc["anchor_idx"], anc["checkpoint"], anc["slug"], anc["cycle"])
            anc["turns_since"] = anc.get("turns_since", 0) + 1
            compacted_flag = True
            compact_slug = anc["slug"]
            compact_cycle = anc["cycle"]

    est_tokens = _estimate_request_tokens(msgs, tools)
    with _ANCHOR_LOCK:
        prev_real = _REAL_TOKS.get(conv_key, 0)
    tokens = max(est_tokens, prev_real)
    ratio = tokens / CTX if CTX else 0

    # EWM 斜率提前预警与冷却保护（论文 §6.1 & §7.3）：
    # 若斜率 >= 3000 tok/步且预计 <=2 步触达 L3，且已有 L2 候选检查点并过冷却期，则主动在干净边界提前折叠
    slope_now = ewm_slope()
    ewm_early = False
    if AUTO_COMPACT and L2 <= ratio < L3 and slope_now is not None and slope_now >= 3000:
        est_rem = (L3 * CTX - tokens) / slope_now
        with _ANCHOR_LOCK:
            has_ready_cand = conv_key in _CANDIDATES
            old_anc_chk = _ANCHORS.get(conv_key)
            turns_ok = (old_anc_chk is None) or (old_anc_chk.get("turns_since", 0) >= COMPACT_MIN_STEPS)
        if est_rem <= 2.0 and has_ready_cand and turns_ok:
            ewm_early = True

    if AUTO_COMPACT and (ratio >= L3 or ewm_early):
        clean_boundary = _is_clean_task_boundary(orig_msgs)
        if not clean_boundary and ratio < L3_HARD_CAP:
            STATS["l3_deferred"] += 1
            sys.stderr.write(
                f"[gw-relief] DEFER L3 (mid-task, waiting for work completion) "
                f"conv={conv_key} {tokens}/{CTX} ({ratio*100:.1f}% < hard {L3_HARD_CAP*100:.0f}%)\n"
            )
            new_idx = -1
        else:
            with _ANCHOR_LOCK:
                old_anc_guard = _ANCHORS.get(conv_key)
                hard_cooldown_ok = (old_anc_guard is None) or (old_anc_guard.get("turns_since", 0) >= 4)
            new_idx = _pick_safe_anchor(orig_msgs, COMPACT_KEEP_TAIL) if hard_cooldown_ok else -1
        if new_idx > 0:
            orig_tokens = tokens
            with _ANCHOR_LOCK:
                cand = _CANDIDATES.pop(conv_key, None)
                old_anc = _ANCHORS.get(conv_key)
                next_cycle = (old_anc["cycle"] + 1) if old_anc else 1
            if cand:
                ckpt_text, c_slug, c_src = cand["checkpoint"], cand["slug"], cand["src"]
            elif relief_store is not None:
                try:
                    c_slug, ckpt_text = relief_store.save(orig_msgs, {"tokens": tokens, "ratio": ratio}, "L3")
                    c_src = "rule"
                except Exception as _re:
                    sys.stderr.write(f"[gw-relief] L3 relief_store.save failed ({_re}), fallback mem\n")
                    c_slug, ckpt_text, c_src = f"mem-{conv_key}", "（自动检查点）", "mem"
            else:
                c_slug, ckpt_text, c_src = f"mem-{conv_key}", "（自动检查点）", "rule"
            msgs = _build_compacted_msgs(orig_msgs, new_idx, ckpt_text, c_slug, next_cycle)
            tokens = _estimate_request_tokens(msgs, tools)
            ratio = tokens / CTX if CTX else 0
            saved_tok = max(0, orig_tokens - tokens)
            with _ANCHOR_LOCK:
                if len(_ANCHORS) >= 64:
                    _ANCHORS.pop(next(iter(_ANCHORS)))
                _ANCHORS[conv_key] = {
                    "anchor_idx": new_idx, "checkpoint": ckpt_text, "slug": c_slug,
                    "cycle": next_cycle, "orig_tokens": orig_tokens, "compacted_tokens": tokens,
                    "turns_since": 0,
                }
                _REAL_TOKS[conv_key] = tokens
            STATS["auto_compactions"] += 1
            if ewm_early:
                STATS["ewm_early_compactions"] += 1
            STATS["compact_tokens_saved"] += saved_tok
            compacted_flag = True
            compact_slug = c_slug
            compact_cycle = next_cycle
            sys.stderr.write(
                f"[gw-relief] AUTO-COMPACT ({'ewm-early' if ewm_early else 'L3'}) cycle={next_cycle} src={c_src} "
                f"conv={conv_key} {orig_tokens} -> {tokens} tok (saved {saved_tok}, anchor={new_idx}/{len(orig_msgs)}, slug={c_slug})\n"
            )
    elif AUTO_COMPACT and ratio >= L2:
        with _ANCHOR_LOCK:
            has_cand = conv_key in _CANDIDATES
            cur_cycle = (_ANCHORS.get(conv_key) or {}).get("cycle", 0)
            in_flight = (conv_key, cur_cycle + 1) in _DISTILLING
        if not has_cand and not in_flight:
            need_l2_distill = {
                "conv_key": conv_key, "cycle": cur_cycle + 1,
                "msgs": list(orig_msgs), "meta": {"tokens": tokens, "ratio": ratio},
                "model": body.get("model"),
            }

    # 零破坏前缀 BM25 历史微召回（论文 §4.2）：仅在已折叠会话里，尾注到最新 user 消息，不动冻结锚点前缀
    bm25_hits = 0
    if BM25_RECALL_ON and compacted_flag and msgs:
        with _ANCHOR_LOCK:
            anc_now = _ANCHORS.get(conv_key)
        if anc_now and len(orig_msgs) > anc_now["anchor_idx"]:
            last_u = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
            if last_u is not None:
                utxt = text_of(last_u.get("content"))
                if BM25_MARK not in utxt and len(utxt) >= 8:
                    snips = _bm25_recall_snippets(utxt, orig_msgs, anc_now["anchor_idx"], top_k=2, min_score=4.0)
                    if snips:
                        bm25_hits = len(snips)
                        STATS["bm25_recalls"] += 1
                        recall_blk = "\n\n" + BM25_MARK + "\n【BM25 历史片段召回（按需参考）】\n" + "\n".join(
                            f"- [轮次{idx}/{role}] {txt}" for _, idx, role, txt in snips
                        )
                        if isinstance(last_u.get("content"), str):
                            last_u["content"] = utxt + recall_blk
                        elif isinstance(last_u.get("content"), list):
                            last_u["content"] = list(last_u["content"]) + [{"type": "text", "text": recall_blk}]

    # 工程洁癖事后纠正：最近一次 edit/write 未先 read 目标时，尾注提醒（与 BM25 同位置，不破坏前缀）
    if msgs:
        u_hyg = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
        if u_hyg is not None:
            utxt_h = text_of(u_hyg.get("content"))
            if HYGIENE_MARK not in utxt_h:
                hnote = _hygiene_reminder(msgs)
                if hnote:
                    if isinstance(u_hyg.get("content"), str):
                        u_hyg["content"] = utxt_h + "\n\n" + hnote
                    elif isinstance(u_hyg.get("content"), list):
                        u_hyg["content"] = list(u_hyg["content"]) + [{"type": "text", "text": "\n\n" + hnote}]
                    STATS["hygiene_flags"] = STATS.get("hygiene_flags", 0) + 1
                    sys.stderr.write(f"[gw] hygiene reminder injected ({len(hnote)} chars)\n")

    bigres_8k = any(
        isinstance(m, dict) and m.get("role") == "tool" and len(text_of(m.get("content"))) > 8192
        for m in orig_msgs[-6:]
    )

    body["messages"] = msgs
    sys_chars = sum(len(text_of(m.get("content"))) for m in msgs
                    if isinstance(m, dict) and m.get("role") == "system")
    tools_chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    try:
        LAST_PREFIX_AUDIT.clear()
        LAST_PREFIX_AUDIT.update(_audit_prefix(msgs, tools, tools_raw_chars or tools_chars, tokens))
    except Exception:
        pass
    STATS["masked"] += mstat["masked"]
    STATS["saved"] += mstat["saved"]
    STATS["tool_chars"] += mstat["tool_chars"]
    level = "L3" if ratio >= L3 else ("L2" if ratio >= L2 else ("L1" if ratio >= L1 else "OK"))

    slug = compact_slug
    if (not AUTO_COMPACT) and relief_store is not None and level in ("L2", "L3"):
        try:
            cid = relief_store.conv_id(msgs)
            key = f"{cid}:{level}"
            if key not in _SAVED:
                slug, _ = relief_store.save(msgs, {"tokens": tokens, "ratio": ratio}, level)
                _SAVED[key] = slug
                sys.stderr.write(f"[gw] relief saved -> Cache\\{RELIEF_TAG}\\{slug}\n")
            else:
                slug = _SAVED[key]
        except Exception as e:
            sys.stderr.write(f"[gw] relief save failed: {e}\n")

    note = relief_note(ratio)
    if slug:
        note += (f"\n（已落盘：Cache\\{RELIEF_TAG}\\{slug}\\CHECKPOINT.md；换会话读它即可接手。）")
    if note:
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                base = c if isinstance(c, str) else text_of(c)
                if RELIEF_MARK not in base:
                    m["content"] = base + note
                break
        body["messages"] = msgs

    has_tools = bool(body.get("tools"))
    kw = body.get("chat_template_kwargs")
    if not isinstance(kw, dict):
        kw = {}
    auto_low = (has_tools and AUTO_EFFORT and "enable_thinking" not in kw)
    eff_thinking = True if auto_low else bool(kw.get("enable_thinking", THINKING))
    samp = SAMPLING_AGENT if has_tools else SAMPLING
    for k, v in samp.items():
        body.setdefault(k, v)
    max_cap = 16384 if eff_thinking else 8192
    req_max = int(body.get("max_completion_tokens") or body.get("max_tokens") or 0)
    if req_max > 0:
        if eff_thinking and 0 < req_max < THINK_FLOOR:
            req_max = THINK_FLOOR
        final_max = min(req_max, max_cap)
    else:
        final_max = 12288 if eff_thinking else 4096
    body["max_tokens"] = final_max
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = final_max
    # 流式请求（DSH 主链路）思考链更长，地板抬到 STREAM_FLOOR 预防空流
    if bool(body.get("stream")) and eff_thinking and final_max < max_cap:
        final_max = min(max(final_max, STREAM_FLOOR), max_cap)
        body["max_tokens"] = final_max
        if "max_completion_tokens" in body:
            body["max_completion_tokens"] = final_max
    if auto_low:
        kw["enable_thinking"] = True
        kw.setdefault("reasoning_effort", "low")
    else:
        kw.setdefault("enable_thinking", THINKING)
        if eff_thinking:
            kw.setdefault("reasoning_effort", _pick_effort(msgs))
    body["chat_template_kwargs"] = kw

    HIST.append(tokens)
    stream_flag = bool(body.get("stream"))
    t_names = tool_names(body)
    s_key = session_key_of(body)
    return json.dumps(body, ensure_ascii=False).encode("utf-8"), {
        "tokens": tokens, "ratio": round(ratio, 4), "level": level, "prefix": prefix,
        "masked": mstat["masked"], "saved": mstat["saved"], "tool_chars": mstat["tool_chars"],
        "sys_chars": sys_chars, "tools_chars": tools_chars,
        "micro_ids": micro_ids, "micro_chars": len(micro_block), "base_saved": base_saved,
        "mode": mode, "tools_sent": len(tools or []),
        "allowed": allowed_from_tools(tools),
        "stream": stream_flag, "names": t_names, "sess_key": s_key, "conv_key": conv_key,
        "model": body.get("model") or "qwen4-35b-a3b",
        "compacted": compacted_flag, "compact_cycle": compact_cycle, "compact_slug": compact_slug,
        "bm25_hits": bm25_hits, "bigres_8k": bigres_8k,
        "need_l2_distill": need_l2_distill}


def add_cache_usage(obj):
    """把 llama.cpp 的 cache_n 翻译成 OpenAI 标准字段。"""
    t = obj.get("timings") or {}
    cache_n = t.get("cache_n")
    if cache_n is None:
        return obj
    u = obj.get("usage")
    if not isinstance(u, dict):
        u = {}
        obj["usage"] = u
    u.setdefault("prompt_tokens_details", {})
    u["prompt_tokens_details"]["cached_tokens"] = int(cache_n)
    u.setdefault("prompt_tokens", int(t.get("prompt_n", 0)) + int(cache_n))
    u.setdefault("total_tokens", int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0)))
    STATS["cache_n"] += int(cache_n)
    STATS["prompt_n"] += int(t.get("prompt_n", 0))
    STATS["req"] += 1
    if cache_n > 0:
        STATS["hit"] += 1
    STATS["out"] += int(u.get("completion_tokens") or 0)
    pms = float(t.get("prompt_ms") or 0)
    pn = int(t.get("prompt_n") or 0)
    # 命中缓存的请求 prompt_n 只有个位数，用它算预填速度会得到无意义的值，故设下限。
    if pms > 0 and pn >= 32:
        STATS["prefill_tps"] = round(pn / (pms / 1000.0), 1)
    return obj


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    last_meta = {"tokens": 0, "ratio": 0.0}

    def log_message(self, fmt, *args):
        sys.stderr.write("[gw] " + (fmt % args) + "\n")

    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _proxy(self, method, path, body=None, extra_headers=None, stream=False, names=None, allowed=None, meta=None):
        names = names or []
        t_start = time.perf_counter()
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=900)
        conn.connect()
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        headers = {"Host": f"{UPSTREAM[0]}:{UPSTREAM[1]}"}
        if extra_headers:
            headers.update(extra_headers)
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()

        if not stream:
            payload = resp.read()
            wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            try:
                obj = json.loads(payload.decode("utf-8"))
                if isinstance(obj, dict) and "choices" in obj:
                    rescue_response(obj, names)
                    if BUDGET_RESCUE_ON:
                        _o2 = _budget_rescue(body, path, obj)
                        if _o2 is not None:
                            obj = _o2
                    r_chars = c_chars = 0
                    for ch in obj.get("choices") or []:
                        if isinstance(ch, dict):
                            m_out = ch.get("message") or {}
                            sanitize_message(m_out, allowed)
                            r_chars += len(m_out.get("reasoning_content") or "")
                            c_chars += len(m_out.get("content") or "")
                    obj = add_cache_usage(obj)
                    if meta:
                        real_in = int((obj.get("usage") or {}).get("prompt_tokens") or 0)
                        if real_in > 0 and meta.get("conv_key"):
                            with _ANCHOR_LOCK:
                                if len(_REAL_TOKS) >= 64:
                                    _REAL_TOKS.pop(next(iter(_REAL_TOKS)))
                                _REAL_TOKS[meta["conv_key"]] = real_in
                        tok_in = real_in or int(meta.get("tokens") or 0)
                        bkt = "0-15K" if tok_in < 15000 else ("15-30K" if tok_in < 30000 else "30K+")
                        tm = obj.get("timings") or {}
                        u_ns = obj.get("usage") or {}
                        cache_tok = _extract_cached_tokens(obj)
                        out_tok = int(u_ns.get("completion_tokens") or tm.get("predicted_n") or 0)
                        pred_ms = float(tm.get("predicted_ms") or 0)
                        dtps = round(out_tok / (pred_ms / 1000.0), 1) if (pred_ms > 0 and out_tok > 0) else (round(out_tok / (wall_ms / 1000.0), 1) if (wall_ms > 0 and out_tok > 0) else None)
                        _record_finops({
                            "ts": round(time.time(), 1), "conv_key": meta.get("conv_key", ""),
                            "client": meta.get("client", "DSH"), "model": meta.get("model", "qwen4-35b-a3b"),
                            "status_code": resp.status,
                            "in_tokens": tok_in, "cached_tokens": cache_tok, "bucket": bkt,
                            "ttft_ms": round(float(tm.get("prompt_ms") or wall_ms), 1),
                            "reasoning_share": round(r_chars / max(1, r_chars + c_chars), 4) if (r_chars + c_chars) else None,
                            "bigres_8k": bool(meta.get("bigres_8k")), "out_tokens": out_tok, "decode_tps": dtps,
                            "compacted": bool(meta.get("compacted")), "bm25_hits": int(meta.get("bm25_hits") or 0),
                        })
                    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            except Exception:
                pass
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            conn.close()
            return

        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() in ("transfer-encoding", "connection", "content-length"):
                continue
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(data: bytes):
            self.wfile.write(b"%X\r\n" % len(data) + data + b"\r\n")
            self.wfile.flush()

        s_ttft_ms = None
        s_r_chars = 0
        s_c_chars = 0
        s_out_tok = 0
        s_real_in_tok = 0
        s_cache_tok = 0
        s_pred_ms = 0.0

        rx = None
        if RESCUE_ON and RESCUE_STREAM and names:
            rx = re.compile("|".join(re.escape(n + "(") for n in sorted(names, key=len, reverse=True)))
        head = {}
        q = ""
        triggered = False
        trigger_obj = None
        held = []
        held_text = ""
        tc_buf = {}  # index -> 累积中的 tool_call：参数是分片流出来的，攒齐再消毒

        def emit_obj(o):
            # 末尾必须是空行：SSE 以空行分事件，否则相邻 data 行会被拼接成坏 JSON。
            emit(b"data: " + json.dumps(o, ensure_ascii=False).encode("utf-8") + b"\n\n")

        def emit_text(t):
            if t:
                emit_obj(chunk_of(head, {"content": t}))

        def flush_tool_calls():
            """把攒好的 tool_calls 消毒后一次性发出；返回是否真的发了。"""
            if not tc_buf:
                return False
            calls = []
            for idx in sorted(tc_buf):
                slot = tc_buf[idx]
                nm, args = sanitize_tool_call(slot["function"].get("name"),
                                              slot["function"].get("arguments"), allowed)
                slot["function"] = {"name": nm, "arguments": args}
                if not slot.get("id"):
                    slot["id"] = "call_local_%06d" % idx
                calls.append(slot)
            tc_buf.clear()
            emit_obj(chunk_of(head, {"tool_calls": calls}))
            return True

        try:
            for raw_line in resp:
                line = raw_line.rstrip(b"\r\n")
                if not (line.startswith(b"data: ") and line[6:7] == b"{"):
                    # [DONE] 统一在收尾处发一次，避免上游那次排在尾巴文本之前把客户端截停。
                    if line.strip() in (b"data: [DONE]", b"[DONE]"):
                        continue
                    if not triggered:
                        emit(line + b"\n")
                    continue
                try:
                    obj = json.loads(line[6:].decode("utf-8"))
                except Exception:
                    if not triggered:
                        emit(line + b"\n")
                    continue
                if not head:
                    head = {"id": obj.get("id"), "created": obj.get("created"), "model": obj.get("model")}
                if triggered:
                    held.append(obj)
                    continue
                chs = obj.get("choices") or []
                piece = (chs[0].get("delta") or {}).get("content") if chs and isinstance(chs[0], dict) else None
                if isinstance(piece, str):
                    q += piece
                    m = rx.search(q) if rx else None
                    if m:
                        emit_text(q[:m.start()])
                        held_text = q[m.start():]
                        q = ""
                        triggered = True
                        trigger_obj = obj
                        continue
                    if len(q) > HOLD_TAIL:
                        emit_text(q[:-HOLD_TAIL])
                        q = q[-HOLD_TAIL:]
                    continue
                # 工具调用分片：先攒，等 finish 帧到了再消毒下发（否则 DSH 会先按原始参数校验）。
                tc_delta = None
                if chs and isinstance(chs[0], dict):
                    tc_delta = (chs[0].get("delta") or {}).get("tool_calls")
                if tc_delta:
                    for t in tc_delta:
                        idx = t.get("index", 0)
                        slot = tc_buf.setdefault(idx, {"index": idx, "id": t.get("id") or "",
                                                       "type": "function",
                                                       "function": {"name": "", "arguments": ""}})
                        if t.get("id"):
                            slot["id"] = t["id"]
                        fn = t.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] = fn["name"]
                        if isinstance(fn.get("arguments"), str):
                            slot["function"]["arguments"] += fn["arguments"]
                    if not chs[0].get("finish_reason"):
                        continue
                # 结束块之前必须把暂存的尾巴吐出去，否则它排在 finish 与 [DONE] 之后会被客户端丢掉。
                if chs and isinstance(chs[0], dict) and chs[0].get("finish_reason") and q:
                    emit_text(q)
                    q = ""
                if chs and isinstance(chs[0], dict) and chs[0].get("finish_reason"):
                    flush_tool_calls()
                if chs and isinstance(chs[0], dict):
                    dl0 = chs[0].get("delta") or {}
                    rc0 = dl0.get("reasoning_content")
                    cc0 = dl0.get("content")
                    if isinstance(rc0, str) and rc0:
                        if s_ttft_ms is None:
                            s_ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                        s_r_chars += len(rc0)
                    if isinstance(cc0, str) and cc0:
                        if s_ttft_ms is None:
                            s_ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                        s_c_chars += len(cc0)
                if obj.get("timings") or obj.get("usage"):
                    obj = add_cache_usage(obj)
                    tm0 = obj.get("timings") or {}
                    if tm0.get("predicted_ms"):
                        s_pred_ms = float(tm0["predicted_ms"])
                    u0 = obj.get("usage") or {}
                    if u0.get("prompt_tokens"):
                        s_real_in_tok = int(u0["prompt_tokens"])
                    c_ext = _extract_cached_tokens(obj)
                    if c_ext > 0:
                        s_cache_tok = c_ext
                    s_out_tok = int(u0.get("completion_tokens") or tm0.get("predicted_n") or s_out_tok)
                emit_obj(obj)
            flushed = flush_tool_calls()
            if triggered:
                adv = held_text
                for o in held:
                    for ch in (o.get("choices") or []):
                        d = ch.get("delta") or {}
                        if isinstance(d.get("content"), str):
                            adv += d["content"]
                hit = parse_leaked_call(adv, names)
                if hit:
                    i, name, kwargs = hit
                    emit_text(adv[:i].rstrip())
                    one = make_tool_call(name, kwargs)[0]
                    one["index"] = 0
                    emit_obj(chunk_of(head, {"tool_calls": [one]}))
                    STATS["rescued"] += 1
                    sys.stderr.write(f"[gw] rescued leaked call (stream) -> {name}\n")
                    finish = "tool_calls"
                else:
                    emit_text(adv)
                    finish = "stop"
                tail = {}
                for o in ([trigger_obj] + held):
                    if isinstance(o, dict):
                        if o.get("usage"):
                            tail["usage"] = o["usage"]
                        if o.get("timings"):
                            tail["timings"] = o["timings"]
                fin = chunk_of(head, {}, finish)
                if tail:
                    fin.update(tail)
                    fin = add_cache_usage(fin)
                emit_obj(fin)
            elif q:
                emit_text(q)
            elif flushed:
                # 上游没给 finish 帧就被掐断：补一个，避免客户端拿不到 finish_reason。
                emit_obj(chunk_of(head, {}, "tool_calls"))
            emit(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()
            if meta and (s_ttft_ms is not None or s_out_tok > 0):
                if s_real_in_tok > 0 and meta.get("conv_key"):
                    with _ANCHOR_LOCK:
                        if len(_REAL_TOKS) >= 64:
                            _REAL_TOKS.pop(next(iter(_REAL_TOKS)))
                        _REAL_TOKS[meta["conv_key"]] = s_real_in_tok
                tok_in = s_real_in_tok or int(meta.get("tokens") or 0)
                bkt = "0-15K" if tok_in < 15000 else ("15-30K" if tok_in < 30000 else "30K+")
                gen_s = max(0.001, (time.perf_counter() - t_start) - ((s_ttft_ms or 0) / 1000.0))
                dtps = round(s_out_tok / (s_pred_ms / 1000.0), 1) if (s_pred_ms > 0 and s_out_tok > 0) else (round(s_out_tok / gen_s, 1) if s_out_tok > 0 else None)
                _record_finops({
                    "ts": round(time.time(), 1), "conv_key": meta.get("conv_key", ""),
                    "client": meta.get("client", "DSH"), "model": meta.get("model", "qwen4-35b-a3b"),
                    "status_code": resp.status,
                    "in_tokens": tok_in, "cached_tokens": s_cache_tok, "bucket": bkt,
                    "ttft_ms": s_ttft_ms,
                    "reasoning_share": round(s_r_chars / max(1, s_r_chars + s_c_chars), 4) if (s_r_chars + s_c_chars) else None,
                    "bigres_8k": bool(meta.get("bigres_8k")), "out_tokens": s_out_tok, "decode_tps": dtps,
                    "compacted": bool(meta.get("compacted")), "bm25_hits": int(meta.get("bm25_hits") or 0),
                })

    def _openai_models(self):
        """把 llama-server 的模型列表规整成 OpenAI 标准形状。"""
        try:
            conn = http.client.HTTPConnection(*UPSTREAM, timeout=30)
            conn.request("GET", "/v1/models", headers={"Host": f"{UPSTREAM[0]}:{UPSTREAM[1]}"})
            r = conn.getresponse()
            raw = json.loads(r.read().decode("utf-8"))
            conn.close()
        except Exception as e:
            self._json(502, {"error": {"message": f"upstream models failed: {e}", "type": "gateway_error", "code": "UPSTREAM"}})
            return
        data = []
        seen = set()
        raw_list = raw.get("data") or []
        for m in raw_list:
            mid = m.get("id")
            if mid and mid not in seen:
                seen.add(mid)
                data.append({
                    "id": mid,
                    "object": "model",
                    "created": int(m.get("created") or 0),
                    "owned_by": "local-llama",
                    "meta": m.get("meta") or {},
                })
        # 兼容 DSH cordis.patch.yml 里登记的固定别名（避免 Strata 返回 qwen4-35b-a3b-ud-iq4_xs 导致 DSH 找不到模型）
        base_meta = (raw_list[0].get("meta") or {}) if raw_list else {}
        base_created = int(raw_list[0].get("created") or 0) if raw_list else 0
        for alias in ("qwen4-35b-a3b", "gemma-4-e2b"):
            if raw_list and alias not in seen:
                seen.add(alias)
                data.append({
                    "id": alias,
                    "object": "model",
                    "created": base_created,
                    "owned_by": "local-llama",
                    "meta": base_meta,
                })
        self._json(200, {"object": "list", "data": data})

    def do_GET(self):
        p = self.path.rstrip("/")
        if p == "/v1/models":
            self._openai_models()
            return
        if p.startswith("/v1/models/"):
            want = p[len("/v1/models/"):]
            try:
                conn = http.client.HTTPConnection(*UPSTREAM, timeout=30)
                conn.request("GET", "/v1/models", headers={"Host": f"{UPSTREAM[0]}:{UPSTREAM[1]}"})
                r = conn.getresponse()
                raw = json.loads(r.read().decode("utf-8"))
                conn.close()
                raw_list = raw.get("data") or []
                hit = next((m for m in raw_list if m.get("id") == want), None)
                if not hit and raw_list and want in ("qwen4-35b-a3b", "gemma-4-e2b"):
                    hit = dict(raw_list[0], id=want)
                if hit:
                    self._json(200, {"id": hit.get("id"), "object": "model", "created": int(hit.get("created") or 0),
                                     "owned_by": "local-llama", "meta": hit.get("meta") or {}})
                else:
                    self._json(404, {"error": {"message": f"model '{want}' not found", "type": "invalid_request_error", "code": "MODEL_NOT_FOUND"}})
            except Exception as e:
                self._json(502, {"error": {"message": str(e), "type": "gateway_error", "code": "UPSTREAM"}})
            return
        if p == "/tools":
            keep = MODES.get(CUR_MODE[0])
            self._json(200, {"mode": CUR_MODE[0], "force": FORCE_MODE or None,
                             "sent": sorted(keep) if keep else "全部(不过滤)",
                             "modes": {k: (sorted(v) if v else "全部") for k, v in MODES.items()}})
            return
        if p == "/finops":
            rows = list(FINOPS_LOG)
            b0 = [r for r in rows if r["bucket"] == "0-15K"]
            b1 = [r for r in rows if r["bucket"] == "15-30K"]
            b2 = [r for r in rows if r["bucket"] == "30K+"]
            self._json(200, {
                "overall": _finops_summarize(rows),
                "buckets": {
                    "0-15K": _finops_summarize(b0),
                    "15-30K": _finops_summarize(b1),
                    "30K+": _finops_summarize(b2),
                },
                "auto_relief": {
                    "compactions": STATS["auto_compactions"],
                    "ewm_early_compactions": STATS["ewm_early_compactions"],
                    "l3_deferred": STATS["l3_deferred"],
                    "bm25_recalls": STATS["bm25_recalls"],
                    "tokens_saved": STATS["compact_tokens_saved"],
                    "distill_ok": STATS["distill_ok"],
                    "distill_fallback": STATS["distill_fallback"],
                    "age_masked_distill": STATS["age_masked_distill"],
                    "prefix_slim_saved_chars": STATS["prefix_slim_saved_chars"],
                },
                "prefix_audit": dict(LAST_PREFIX_AUDIT),
                "shadow_pricing": {
                    "model": "deepseek-flash",
                    "current_tier": _ds_tier(),
                    "tariffs": DS_TARIFFS,
                    "trace_path": FINOPS_TRACE_PATH,
                },
            })
            return
        if p.split("?", 1)[0] == "/pay":
            q_str = (self.path.split("?", 1)[1] if "?" in self.path else "").lower()
            do_settle = ("settle=1" in q_str) or ("reset=1" in q_str)
            do_all = ("all=1" in q_str)
            with _FINOPS_LOCK:
                if do_all and FINOPS_TRACE_PATH and os.path.exists(FINOPS_TRACE_PATH):
                    rows = []
                    try:
                        with open(FINOPS_TRACE_PATH, "r", encoding="utf-8") as fp:
                            for ln in fp:
                                ln = ln.strip()
                                if ln:
                                    rows.append(json.loads(ln))
                    except Exception:
                        rows = list(FINOPS_LOG)
                else:
                    rows = list(FINOPS_LOG)
                receipt = _build_pay_receipt(rows, settled=do_settle)
                if do_settle and rows and not do_all:
                    if FINOPS_BILLS_PATH:
                        try:
                            os.makedirs(os.path.dirname(FINOPS_BILLS_PATH), exist_ok=True)
                            with open(FINOPS_BILLS_PATH, "a", encoding="utf-8") as fp:
                                fp.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                        except Exception:
                            pass
                    FINOPS_LOG.clear()
            self._json(200, receipt)
            return
        if p.split("?", 1)[0] == "/usage/api":
            with _FINOPS_LOCK:
                rows = list(FINOPS_LOG)
            b0 = [r for r in rows if r["bucket"] == "0-15K"]
            b1 = [r for r in rows if r["bucket"] == "15-30K"]
            b2 = [r for r in rows if r["bucket"] == "30K+"]
            self._json(200, {
                "usage_dir": USAGE_DIR,
                "current_tier": _ds_tier(),
                "pay": _build_pay_receipt(rows, settled=False),
                "finops": {
                    "overall": _finops_summarize(rows),
                    "buckets": {"0-15K": _finops_summarize(b0), "15-30K": _finops_summarize(b1), "30K+": _finops_summarize(b2)},
                    "auto_relief": {
                        "compactions": STATS["auto_compactions"],
                        "bm25_recalls": STATS["bm25_recalls"],
                        "tokens_saved": STATS["compact_tokens_saved"],
                        "prefix_slim_saved_chars": STATS["prefix_slim_saved_chars"],
                    },
                },
                "receipts": _read_usage_receipts(200),
                "bills": _read_usage_bills(50),
            })
            return
        if p.split("?", 1)[0] == "/usage/export":
            q_str = (self.path.split("?", 1)[1] if "?" in self.path else "").lower()
            fmt = "csv" if "format=csv" in q_str else "json"
            scope = "bills" if "scope=bills" in q_str else "receipts"
            data_rows = _read_usage_bills(500) if scope == "bills" else _read_usage_receipts(10000)
            fname = time.strftime(f"local_usage_{scope}_%Y%m%d_%H%M%S.{fmt}")
            if fmt == "json":
                payload = json.dumps({
                    "exported_at": _iso_local(time.time()),
                    "price_benchmark": "deepseek-flash",
                    "scope": scope,
                    "count": len(data_rows),
                    "items": data_rows,
                }, ensure_ascii=False, indent=2).encode("utf-8")
                ctype_out = "application/json; charset=utf-8"
            else:
                import csv, io
                buf = io.StringIO()
                w = csv.writer(buf)
                if scope == "bills":
                    w.writerow(["bill_id", "voucher_id", "timestamp", "price_benchmark", "requests_total", "requests_peak", "requests_off_peak", "in_tokens", "cached_tokens", "out_tokens", "avg_output_tps", "flash_cost_usd", "usd_per_1k_out", "cache_dividend_usd", "offpeak_dividend_usd", "actual_paid_usd"])
                    for b in data_rows:
                        rq = b.get("requests") or {}
                        tk = b.get("tokens") or {}
                        fl = b.get("deepseek_flash_usd") or {}
                        bm = b.get("business_model_breakdown") or {}
                        vc = b.get("voucher") or {}
                        w.writerow([b.get("bill_id"), vc.get("voucher_id"), b.get("timestamp"), b.get("price_benchmark", "deepseek-flash"), rq.get("total"), rq.get("peak"), rq.get("off_peak"), tk.get("in_total"), tk.get("cached"), tk.get("out_total"), b.get("avg_output_tps"), fl.get("total"), fl.get("usd_per_1k_out"), bm.get("cache_dividend_usd"), bm.get("offpeak_dividend_usd"), 0.0])
                else:
                    w.writerow(["timestamp", "client", "model", "input_tokens", "output_tokens", "cached_tokens", "input_tps", "output_tps", "tier", "cost_usd", "pricing_formula", "status_code"])
                    for r in data_rows:
                        itp = r.get("input_tps")
                        if not itp and r.get("ttft_ms") and (r.get("uncached_tokens") or 0) > 0:
                            try:
                                itp = round(float(r["uncached_tokens"]) / max(0.005, float(r["ttft_ms"]) / 1000.0), 1)
                            except Exception:
                                itp = None
                        w.writerow([r.get("timestamp"), r.get("client"), r.get("model"), r.get("input_tokens"), r.get("output_tokens"), r.get("cached_tokens"), itp, r.get("output_tps") or r.get("decode_tps"), r.get("tier"), r.get("cost_usd"), r.get("pricing_formula"), r.get("status_code")])
                payload = ("\ufeff" + buf.getvalue()).encode("utf-8")
                ctype_out = "text/csv; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype_out)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return
        if p.split("?", 1)[0] == "/usage":
            if os.path.exists(USAGE_DASHBOARD_PATH):
                with open(USAGE_DASHBOARD_PATH, "rb") as fp:
                    html = fp.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(html)
            else:
                self._json(404, {"error": "usage_dashboard.html not found"})
            return
        if p == "/water":
            m = Handler.last_meta
            level = "L3" if m["ratio"] >= L3 else ("L2" if m["ratio"] >= L2 else ("L1" if m["ratio"] >= L1 else "OK"))
            tps = STATS["prefill_tps"]
            self._json(200, {"ctx": CTX, "tokens": m["tokens"], "ratio": m["ratio"], "level": level,
                             "thinking": THINKING,
                             "thresholds": {"L1": L1, "L2": L2, "L3": L3},
                             "breakdown": {"system_chars": m.get("sys_chars", 0),
                                           "tools_chars": m.get("tools_chars", 0),
                                           "tool_result_chars": m.get("tool_chars", 0)},
                             "tools": {"mode": m.get("mode"), "sent": m.get("tools_sent", 0)},
                             "micro_rules": {"compact": COMPACT_RULES, "active": m.get("micro_ids", []),
                                             "injected_chars": m.get("micro_chars", 0),
                                             "base_saved_chars": m.get("base_saved", 0)},
                             "mask": {"messages": m.get("masked", 0), "chars_saved": m.get("saved", 0),
                                      "min": MASK_MIN, "head": MASK_HEAD, "tail": MASK_TAIL},
                             "auto_relief": {
                                 "enabled": AUTO_COMPACT, "keep_tail": COMPACT_KEEP_TAIL,
                                 "active_anchors": len(_ANCHORS), "pending_candidates": len(_CANDIDATES),
                                 "compactions": STATS["auto_compactions"],
                                 "tokens_saved": STATS["compact_tokens_saved"],
                                 "distill_ok": STATS["distill_ok"], "distill_fallback": STATS["distill_fallback"],
                                 "last_compacted": bool(m.get("compacted")),
                                 "last_cycle": m.get("compact_cycle", 0),
                                 "last_slug": m.get("compact_slug", ""),
                             },
                             "prefill_tps": tps,
                             "est_ttft_ms": int(m["tokens"] / tps * 1000) if tps else None})
            return
        if p == "/ws":
            self._json(200, {"enabled": WS_ON, "ttl_s": WS_TTL, "max": WS_MAX,
                             "cwd": WS_LAST.get("cwd") or None, "source": WS_LAST.get("src") or None,
                             "entries": WS_LAST.get("entries"), "chars": WS_LAST.get("chars"),
                             "age_s": WS_LAST.get("age"),
                             "header": "Current working directory:" if WS_LAST.get("src", "").startswith("runtime") else None,
                             "mode": CUR_MODE[0]})
            return
        if p == "/slope":
            s = ewm_slope()
            cur = HIST[-1] if HIST else 0
            self._json(200, {"samples": len(HIST), "tokens": cur,
                             "slope_tokens_per_step": round(s, 1) if s is not None else None,
                             "steps_to_L2": steps_to(L2 * CTX), "steps_to_L3": steps_to(L3 * CTX),
                             "steps_to_ctx": steps_to(CTX)})
            return
        if p == "/cache":
            tot = STATS["cache_n"] + STATS["prompt_n"]
            out = STATS["out"]
            self._json(200, {"requests": STATS["req"], "hit_requests": STATS["hit"],
                             "cached_tokens": STATS["cache_n"], "new_tokens": STATS["prompt_n"],
                             "out_tokens": out,
                             "hit_rate": round(STATS["cache_n"] / tot, 4) if tot else 0,
                             "io_ratio": round(STATS["prompt_n"] / out, 2) if out else None,
                             "mask": {"messages": STATS["masked"], "chars_saved": STATS["saved"],
                                      "tool_chars_seen": STATS["tool_chars"]},
                             "rescue": {"enabled": RESCUE_ON, "stream": RESCUE_STREAM,
                                        "rescued": STATS["rescued"]},
                             "budget_rescue": {"enabled": BUDGET_RESCUE_ON, "floor": THINK_FLOOR,
                                               "rescued": STATS["budget_rescued"]},
                             "hygiene": {"enabled": True, "flagged": STATS.get("hygiene_flags", 0)},
                             "sanitize": {"allow_escalation": ALLOW_ESC,
                                          "calls_with_esc_stripped": STATS["esc_stripped"],
                                          "args_dropped": STATS["arg_dropped"],
                                          "tools_renamed": STATS["tool_renamed"], "desc_filled": STATS["desc_filled"]},
                             "streamed_requests": STATS["streamed"],
                             "prefill_tps": STATS["prefill_tps"],
                             "disk_kv": disk_kv_stats(),
                             "last_prefix": Handler.last_meta.get("prefix", "")})
            return
        self._proxy("GET", self.path)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        ctype = self.headers.get("Content-Type", "application/json")
        body, meta = raw, {}
        stream = False
        names = []
        sess_key = ""
        est_toks = 0
        if "json" in ctype and self.path.rstrip("/").endswith("/chat/completions"):
            body, meta = adapt_payload(raw)
            if isinstance(meta, dict):
                meta["client"] = _detect_client(self.headers)
            Handler.last_meta = meta or Handler.last_meta
            est_toks = max(int((meta or {}).get("tokens") or 0), len(body) // 4)
            if meta and meta.get("ratio", 0) >= L1:
                sys.stderr.write(f"[gw] water {meta['tokens']}/{CTX} = {meta['ratio']*100:.0f}% prefix={meta.get('prefix')}\n")
            stream = bool((meta or {}).get("stream"))
            names = (meta or {}).get("names") or []
            sess_key = (meta or {}).get("sess_key") or ""
            if stream:
                STATS["streamed"] += 1
            if names:
                sys.stderr.write(f"[gw] tools={len(names)} stream={stream}\n")
            if sess_key:
                disk_kv_prepare(sess_key, est_toks)
        self._proxy("POST", self.path, body, {"Content-Type": ctype}, stream=stream, names=names,
                    allowed=(meta or {}).get("allowed"), meta=meta)
        if sess_key:
            disk_kv_after(sess_key, est_toks)
        l2_job = (meta or {}).get("need_l2_distill")
        if l2_job:
            ck, cyc = l2_job["conv_key"], l2_job["cycle"]
            with _ANCHOR_LOCK:
                already = (ck, cyc) in _DISTILLING or ck in _CANDIDATES
                if not already:
                    _DISTILLING.add((ck, cyc))
            if not already:
                t = threading.Thread(
                    target=_distill_checkpoint_async,
                    args=(ck, cyc, l2_job["msgs"], l2_job["meta"], l2_job["model"]),
                    daemon=True,
                )
                t.start()
        if n >= 65536:
            raw = body = None
            gc.collect(0)


class FastThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32


if __name__ == "__main__":
    _hydrate_finops_from_disk()
    print(f"gateway on {LISTEN} -> {UPSTREAM} ctx={CTX} relief={L1}/{L2}/{L3} usage=http://127.0.0.1:{LISTEN[1]}/usage", flush=True)
    FastThreadingHTTPServer(LISTEN, Handler).serve_forever()

