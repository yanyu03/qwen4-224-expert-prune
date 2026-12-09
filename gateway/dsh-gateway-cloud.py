#!/usr/bin/env python3
"""DSH 云端网关：127.0.0.1:8799 -> https://opencode.ai/inference/go/v1

与小千问网关（dsh-gateway.py，8788 -> 127.0.0.1:8099）**物理隔离**：
  - 独立文件、独立进程、独立端口、独立账本
  - 不碰 strata 的 /tokenize、KV 缓存、思考地板、AUTO_COMPACT、预算救援
  - 上游是 HTTPS + Bearer + 可选 x-opencode-session

功能（刻意做薄）：
  1. 透传 OpenAI-compatible /v1/chat/completions（流式与非流式）
  2. 统一记账：Usage\\cloud\\receipts_YYYY-MM-DD.jsonl（字段对齐本地网关）
  3. 模型名剥前缀（cloud/xxx -> xxx），DSH 侧可读性
  4. 可选日预算护栏（OC_DAILY_USD，默认关闭 -> 超限返回 429）
  5. 可选规则注入（OC_INJECT=1，默认关闭，维持隔离语义）

用法：
  python dsh-gateway-cloud.py            # 端口 8799
  OC_DAILY_USD=3 python dsh-gateway-cloud.py

key 来源（按序）：环境变量 OPENCODE_GO_API_KEY -> ~/.dsh/.credentials.yaml 同名键
"""
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# ── 启动配置 ──────────────────────────────────────────────────────────────
# WMI 创建进程时不继承调用者的环境变量，因此配置优先从 cloud-gw.env 读取
# （KEY=VALUE 每行一条），再用进程环境变量覆盖同名项。
# --env <path> 可指定别的配置文件（多实例测试用）。
_HERE_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_FILE = os.path.join(_HERE_DIR, "cloud-gw.env")
for _i, _a in enumerate(sys.argv):
    if _a == "--env" and _i + 1 < len(sys.argv):
        _ENV_FILE = os.path.abspath(sys.argv[_i + 1])
if os.path.exists(_ENV_FILE):
    try:
        for _line in open(_ENV_FILE, encoding="utf-8"):
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _v = _line.split("=", 1)
            _k = _k.strip()
            _v = _v.strip().strip('"').strip("'")
            if _k and _k not in os.environ:
                os.environ[_k] = _v
    except Exception as _e:
        print(f"[cloud] env file load failed: {_e}", flush=True)

LISTEN = ("127.0.0.1", int(os.environ.get("OC_PORT", "8799")))
UPSTREAM_HOST = os.environ.get("OC_UPSTREAM_HOST", "opencode.ai")
UPSTREAM_PREFIX = os.environ.get("OC_UPSTREAM_PREFIX", "/inference/go/v1")
UPSTREAM_SECURE = os.environ.get("OC_UPSTREAM_SECURE", "1") != "0"
KEY_ENV = os.environ.get("OC_KEY_ENV", "OPENCODE_GO_API_KEY")
DEFAULT_MODEL = os.environ.get("OC_DEFAULT_MODEL", "deepseek-v4.1-flash")
INJECT = os.environ.get("OC_INJECT", "0").strip().lower() in ("1", "true", "on", "yes")
NEED_USAGE = os.environ.get("OC_STREAM_USAGE", "1").strip().lower() in ("1", "true", "on", "yes")
DAILY_USD = float(os.environ.get("OC_DAILY_USD", "0") or 0)
TIMEOUT = float(os.environ.get("OC_TIMEOUT", "600"))
MARK = "<!--CLOUD-GW-1-->"
DEBUG_PREFIX = os.environ.get("OC_DEBUG_PREFIX", "1").strip().lower() in ("1", "true", "on", "yes")

# ── 多上游路由 ────────────────────────────────────────────────────────────
# 模型名前缀 -> 上游。请求路径后缀（/chat/completions 或 /responses）原样转发，
# 因此同一个端口可以同时服务 chat-completions 与 responses 两种协议。
ROUTES = {
    "cloud": {
        "host": os.environ.get("OC_UPSTREAM_HOST", "opencode.ai"),
        "prefix": os.environ.get("OC_UPSTREAM_PREFIX", "/inference/go/v1"),
        "port": int(os.environ.get("OC_UPSTREAM_PORT") or 0) or None,
        "secure": os.environ.get("OC_UPSTREAM_SECURE", "1") != "0",
        "key_env": "OPENCODE_GO_API_KEY",
        "prices": {
            "deepseek-v4.1-flash": (0.15, 0.60, 0.003),
            "deepseek-v4-pro": (0.66, 1.98, 0.022),
            "claude-haiku-5-5": (0.10, 0.50, 0.01),
            "minimax-m3": (0.30, 1.20, 0.06),
            "qwen3.7-plus": (0.40, 1.60, 0.04),
        },
        "extra_headers": {"x-opencode-session": None},  # 占位，运行时填
    },
    "comd": {
        "host": os.environ.get("OC_COMD_HOST", "api.commandcode.ai"),
        "prefix": os.environ.get("OC_COMD_PREFIX", "/provider/v1"),
        "port": int(os.environ.get("OC_COMD_PORT") or 0) or None,
        "secure": os.environ.get("OC_COMD_SECURE", "1") != "0",
        "key_env": "COMMAND_API_KEY",
        "prices": {
            "deepseek/deepseek-v4.1-flash": (0.15, 0.60, 0.003),
            "xiaomi/mimo-v2.6-pro": (0.30, 1.20, 0.06),
            "z-ai/glm-5.3-flash": (0.10, 0.40, 0.01),
        },
        "extra_headers": {},
    },
}
DEFAULT_SECURE = os.environ.get("OC_UPSTREAM_SECURE", "1") != "0"

# 出网代理：显式 OC_PROXY 优先，其次系统 HTTPS_PROXY；本地回环地址不走代理。
# 一起兜底 7890 是因为 WMI 启动的进程不等于调用者环境，会丢临时 env。
PROXY = (os.environ.get("OC_PROXY")
         or os.environ.get("HTTPS_PROXY")
         or os.environ.get("https_proxy")
         or "http://127.0.0.1:7890").strip()
PROXY_OFF = os.environ.get("OC_PROXY_OFF", "0").strip().lower() in ("1", "true", "on", "yes")
PROXY_FALLBACK = os.environ.get("OC_PROXY_FALLBACK", "0").strip().lower() in ("1", "true", "on", "yes")
if PROXY_OFF:
    PROXY = ""


def proxy_label():
    if not PROXY:
        return "direct"
    try:
        u = urlsplit(PROXY)
        return f"{u.scheme or 'http'}://{u.hostname}:{u.port or ''}"
    except Exception:
        return "invalid"


def make_conn(via_proxy=True, host=None, port=None, secure=None):
    """建立到上游的连接；via_proxy 且配置了代理时用 CONNECT 隧道（TLS 端到端）。"""
    target = host or UPSTREAM_HOST
    tls = DEFAULT_SECURE if secure is None else secure
    tport = port or (443 if tls else 80)
    if tls:
        if PROXY and via_proxy:
            u = urlsplit(PROXY)
            ph, pp = (u.hostname or "127.0.0.1"), (u.port or 7890)
            c = http.client.HTTPSConnection(ph, pp, timeout=TIMEOUT)
            c.set_tunnel(target, tport)
            return c
        return http.client.HTTPSConnection(target, tport, timeout=TIMEOUT)
    return http.client.HTTPConnection(target, tport, timeout=TIMEOUT)

HERE = os.path.dirname(os.path.abspath(__file__))
USAGE_DIR = os.path.join(HERE, "Usage", "cloud")
TZ = timezone(timedelta(hours=8))

DEFAULT_PRICE = (0.15, 0.60, 0.003)

_LOCK = threading.Lock()
_DAY = {"date": "", "usd": 0.0, "req": 0}
_KEYS = {}


def _log(*a):
    print("[cloud]", *a, flush=True)


def load_key(env_name):
    """按 key 名从环境变量或 ~/.dsh/.credentials.yaml 取密钥，进程内缓存。"""
    if env_name in _KEYS:
        return _KEYS[env_name]
    k = (os.environ.get(env_name) or "").strip()
    if not k:
        cred = os.path.join(os.path.expanduser("~"), ".dsh", ".credentials.yaml")
        try:
            pat = re.compile(r"^\s*" + re.escape(env_name) + r"\s*:\s*['\"]?([^'\"\s]+)")
            for line in open(cred, encoding="utf-8"):
                m = pat.match(line)
                if m:
                    k = m.group(1).strip()
                    break
        except Exception as e:
            _log("credentials read failed:", e)
    _KEYS[env_name] = k
    return k


def route_for(model):
    """按模型名前缀选上游；无前缀时落到默认路由（opencode-go）。"""
    if "/" in model:
        head = model.split("/", 1)[0]
        if head in ROUTES:
            return head, ROUTES[head]
        # 模型自带斜杠（如 deepseek/deepseek-v4.1-flash）→ 归 comd
        if head in ("deepseek", "xiaomi", "google", "moonshotai", "z-ai"):
            return "comd", ROUTES["comd"]
    return "cloud", ROUTES["cloud"]


def strip_route_prefix(model):
    """去掉路由前缀 cloud/ 或 comd/；保留厂商自有斜杠（deepseek/xxx）。"""
    if "/" in model:
        head = model.split("/", 1)[0]
        if head in ROUTES:
            return model.split("/", 1)[1]
    return model


def today():
    return datetime.now(TZ).strftime("%Y-%m-%d")


def cost_usd(model, unc, cached, out, route="cloud"):
    table = ROUTES.get(route, {}).get("prices") or {}
    p_in, p_out, p_cr = table.get(model, DEFAULT_PRICE)
    return (unc * p_in + cached * p_cr + out * p_out) / 1e6


def record(**kw):
    """追加一行收据；同时累加当日预算。"""
    os.makedirs(USAGE_DIR, exist_ok=True)
    d = today()
    row = {"timestamp": datetime.now(TZ).isoformat(timespec="seconds"),
           "route": kw.pop("route", "cloud"), "tier": "flat"}
    row.update(kw)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    # 文件写入与计数必须在同一把锁内：多线程同时 append 会写出撕裂行（2026-12-09 实测）。
    with _LOCK:
        try:
            with open(os.path.join(USAGE_DIR, f"receipts_{d}.jsonl"), "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            _log("record failed:", e)
        if _DAY["date"] != d:
            _DAY.update(date=d, usd=0.0, req=0)
        _DAY["usd"] += float(row.get("cost_usd") or 0.0)
        _DAY["req"] += 1


def day_spent():
    d = today()
    with _LOCK:
        if _DAY["date"] != d:
            return 0.0
        return _DAY["usd"]


def session_for(req, fallback=""):
    """上游要求 x-opencode-session；缺失时给稳定 id（不用 messages 哈希，避免时间戳漂移）。"""
    if fallback:
        return fallback
    u = req.get("user")
    if isinstance(u, str) and u.strip():
        return "gw-" + hashlib.sha256(u.strip().encode("utf-8")).hexdigest()[:16]
    return "gw-cloud-main"


def usage_from(obj):
    """从响应体/流尾 chunk 取 usage；兼容 chat-completions 与 responses 两种字段名。"""
    u = (obj or {}).get("usage") or {}
    if not isinstance(u, dict):
        return None
    # chat-completions: prompt_tokens / completion_tokens
    # responses:        input_tokens  / output_tokens
    tot_in = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    det = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = int(det.get("cached_tokens") or u.get("cached_tokens") or 0)
    if not tot_in and not out:
        return None
    oc = u.get("opencode") or {}
    if not isinstance(oc, dict):
        oc = {}
    rdet = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    return {"in": tot_in, "out": out, "cached": cached,
            "unc": max(0, tot_in - cached),
            "reasoning": int(rdet.get("reasoning_tokens") or 0),
            "list_cost": oc.get("list_cost"),
            "allowance": oc.get("allowance"),
            "billing": oc.get("billing_source")}


def _iter_events(resp):
    """统一读取上游响应体：SSE 逐行给出，JSON 一次性给出。"""
    ctype = (resp.getheader("Content-Type") or "").lower()
    if "event-stream" in ctype:
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                yield line[5:].strip()
        return
    payload = resp.read()
    yield ("json", payload)


def prefix_fingerprint(req):
    """前缀指纹：检测 system/instructions 稳定性与易变字段，用于缓存诊断。"""
    if not DEBUG_PREFIX:
        return {}
    parts = []
    sys_txt = ""
    if isinstance(req.get("instructions"), str):
        sys_txt = req["instructions"]
        parts.append(sys_txt)
    msgs = req.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "system":
                c = m.get("content")
                if isinstance(c, str):
                    sys_txt = c if not sys_txt else sys_txt + c
                    parts.append(c)
            else:
                break
    try:
        sys_obj = {"instructions": req.get("instructions"),
                   "messages": req.get("messages") or req.get("input") or [],
                   "tools": req.get("tools")}
        blob = json.dumps(sys_obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        blob = "".join(parts)
    sys_hash = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
    ts_hit = bool(re.search(
        r"\b20\d\d-\d\d-\d\d[T ]\d\d:\d\d|\b\d\d:\d\d:\d\d\b|Current time|当前时间|今天日期",
        sys_txt or blob[:4000]))
    tools = req.get("tools") or []
    tool_names = [((t.get("function") or t).get("name") or "") for t in tools if isinstance(t, dict)]
    tools_hash = hashlib.sha256("|".join(tool_names).encode("utf-8")).hexdigest()[:12] if tool_names else ""
    return {"prefix_hash": sys_hash, "prefix_ts": ts_hit,
            "tools_hash": tools_hash, "tool_count": len(tool_names)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静默，避免刷屏
        return

    # ---------- 基础输出 ----------
    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg, etype="gateway_error", ecode=None):
        self._json(code, {"error": {"message": msg, "type": etype,
                                    "code": ecode or etype.upper()}})

    # ---------- GET ----------
    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/") or "/"
        if p in ("/health", "/"):
            self._json(200, {"status": "ok", "gateway": "multi", "port": LISTEN[1],
                             "routes": {k: f"https://{v['host']}{v['prefix']}" for k, v in ROUTES.items()},
                             "key_loaded": {k: bool(load_key(v["key_env"])) for k, v in ROUTES.items()},
                             "inject": INJECT, "debug_prefix": DEBUG_PREFIX,
                             "proxy": proxy_label(), "proxy_fallback": PROXY_FALLBACK,
                             "daily_limit_usd": DAILY_USD, "spent_today_usd": round(day_spent(), 6)})
            return
        if p == "/usage":
            self._json(200, {"gateway": "multi", "date": today(), "requests": _DAY["req"],
                             "spent_usd": round(day_spent(), 6), "limit_usd": DAILY_USD,
                             "usage_dir": USAGE_DIR})
            return
        if p == "/v1/models":
            data = []
            for rk, rv in ROUTES.items():
                for m in (rv.get("prices") or {}):
                    data.append({"id": f"{rk}/{m}", "object": "model", "owned_by": rk})
            self._json(200, {"object": "list", "data": data})
            return
        self._err(404, f"no route: {p}", "invalid_request_error", "NOT_FOUND")

    # ---------- POST ----------
    def do_POST(self):
        p = self.path.split("?")[0].rstrip("/") or "/"
        if p not in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
            self._err(404, f"no route: {p}", "invalid_request_error", "NOT_FOUND")
            return
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            self._err(400, "invalid JSON body", "invalid_request_error", "BAD_JSON")
            return
        if DAILY_USD > 0 and day_spent() >= DAILY_USD:
            self._err(429, f"cloud daily budget hit: ${day_spent():.4f} >= ${DAILY_USD:.2f}",
                      "rate_limit_error", "BUDGET_EXCEEDED")
            return

        model_in = str(req.get("model") or DEFAULT_MODEL)
        route_key, route = route_for(model_in)
        model = strip_route_prefix(model_in)
        key = load_key(route["key_env"])
        if not key:
            self._err(502, f"missing {route['key_env']} (env or ~/.dsh/.credentials.yaml)",
                      "gateway_error", "NO_KEY")
            return
        req["model"] = model
        req_stream = bool(req.get("stream"))
        fp = prefix_fingerprint(req)

        if INJECT:
            msgs = req.get("messages")
            if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict) \
                    and msgs[0].get("role") == "system":
                c = msgs[0].get("content")
                if isinstance(c, str) and MARK not in c:
                    msgs[0]["content"] = c + "\n\n" + MARK + " 云端网关在环"

        if req_stream and NEED_USAGE:
            so = dict(req.get("stream_options") or {})
            so["include_usage"] = True
            req["stream_options"] = so

        body = json.dumps(req, ensure_ascii=False).encode("utf-8")
        client = self.headers.get("x-dsh-client") or self._client_from_ua()
        conv = session_for(req, self.headers.get("x-opencode-session") or self.headers.get("x-conversation-id") or "")
        t0 = time.perf_counter()

        hdrs = {
            "Host": route["host"],
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Accept": "text/event-stream" if req_stream else "application/json",
            "Content-Length": str(len(body)),
        }
        if route_key == "cloud":
            hdrs["x-opencode-session"] = conv
        upath = route["prefix"] + p[len("/v1"):]

        def attempt(via_proxy):
            # 失败路径显式关闭 socket：connect 成功但 request/getresponse 抛错时，
            # 仅靠 GC 回收会短暂堆积半开连接。
            c = make_conn(via_proxy, route["host"], route.get("port"), route.get("secure"))
            try:
                c.connect()
                try:
                    c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass
                c.request("POST", upath, body=body, headers=hdrs)
                return c, c.getresponse()
            except Exception:
                try:
                    c.close()
                except Exception:
                    pass
                raise

        conn = resp = None
        try:
            conn, resp = attempt(True)
        except Exception as e:
            if PROXY and PROXY_FALLBACK:
                _log(f"proxy path failed ({e!r}); falling back to direct")
                try:
                    conn, resp = attempt(False)
                except Exception as e2:
                    _log("direct retry also failed:", repr(e2))
                    self._err(502, f"upstream unreachable: {e2}", "gateway_error", "UPSTREAM")
                    return
            else:
                _log(f"upstream connect failed [{route_key}]:", repr(e))
                self._err(502, f"upstream unreachable: {e}", "gateway_error", "UPSTREAM")
                return

        try:
            if req_stream and "event-stream" in (resp.getheader("Content-Type") or ""):
                self._relay_stream(resp, model, client, conv, t0, route_key, fp)
            else:
                self._relay_json(resp, model, client, conv, t0, route_key, fp)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as e:
            # 客户端已断开：没有可写的通道，静默收尾即可（不要再去 _err）。
            _log(f"client gone during relay [{route_key}]: {type(e).__name__}")
        except Exception as e:
            _log("relay failed:", repr(e))
            try:
                self._err(502, f"relay failed: {e}", "gateway_error", "RELAY")
            except Exception:
                pass
        finally:
            try:
                resp.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

    def _client_from_ua(self):
        ua = (self.headers.get("User-Agent") or "").lower()
        for k in ("opencode", "dsh", "codex", "claude", "cursor", "python", "curl"):
            if k in ua:
                return k
        return "unknown"

    # ---------- 非流式 ----------
    def _relay_json(self, resp, model, client, conv, t0, route_key="cloud", fp=None):
        payload = resp.read()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        u = None
        try:
            obj = json.loads(payload.decode("utf-8"))
            u = usage_from(obj)
        except Exception:
            obj = None
        if resp.status >= 400:
            _log(f"upstream[{route_key}] {resp.status}: {payload[:200]}")
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        if u:
            self._bill(model, client, conv, u, resp.status, wall_ms, t0, route_key=route_key, fp=fp)

    # ---------- 流式 ----------
    def _relay_stream(self, resp, model, client, conv, t0, route_key="cloud", fp=None):
        self.send_response(resp.status)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        u = None
        ttft = None
        while True:
            line = resp.readline()
            if not line:
                break
            if ttft is None and line.strip():
                ttft = round((time.perf_counter() - t0) * 1000.0, 1)
            try:
                self.wfile.write(line)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break
            s = line.strip()
            if s.startswith(b"data:"):
                chunk = s[5:].strip()
                if chunk and chunk != b"[DONE]":
                    try:
                        obj = json.loads(chunk.decode("utf-8"))
                        got = usage_from(obj)
                        if got:
                            u = got
                    except Exception:
                        pass
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if u:
            self._bill(model, client, conv, u, resp.status, wall_ms, t0, ttft, route_key=route_key, fp=fp)
        else:
            _log(f"stream closed without usage [{route_key}] model={model} -> partial record")
            row = dict(model=model, client=client, conv_key=conv[-8:], status_code=resp.status,
                       input_tokens=0, output_tokens=0, cached_tokens=0, uncached_tokens=0,
                       cache_hit_rate=0.0, cost_usd=0.0, ttft_ms=ttft, wall_ms=wall_ms,
                       output_tps=None, partial=True)
            row.update(fp or {})
            record(route=route_key, **row)

    def _bill(self, model, client, conv, u, status, wall_ms, t0, ttft=None, route_key="cloud", fp=None):
        # 优先用上游回传的 list_cost（订阅额度口径），价表仅作回退
        cost = u.get("list_cost")
        if cost is None:
            cost = cost_usd(model, u["unc"], u["cached"], u["out"], route_key)
        hit = (u["cached"] / u["in"]) if u["in"] else 0.0
        tps = round(u["out"] / (wall_ms / 1000.0), 1) if wall_ms > 0 and u["out"] else None
        row = dict(model=model, client=client, conv_key=conv[-8:], status_code=status,
                   input_tokens=u["in"], output_tokens=u["out"], cached_tokens=u["cached"],
                   uncached_tokens=u["unc"], cache_hit_rate=round(hit, 4),
                   cost_usd=round(float(cost), 6),
                   reasoning_tokens=u.get("reasoning", 0), allowance_usd=u.get("allowance"),
                   billing_source=u.get("billing"),
                   ttft_ms=ttft if ttft is not None else round(wall_ms, 1), wall_ms=wall_ms,
                   output_tps=tps, partial=False)
        row.update(fp or {})
        record(route=route_key, **row)
        _log(f"[{route_key}] {model} in={u['in']} cached={u['cached']} out={u['out']} "
             f"${float(cost):.6f} ({wall_ms:.0f}ms){(' ts' if (fp or {}).get('prefix_ts') else '')}")


def main():
    # 自己写日志：不依赖启动方 stdout 重定向，便于用 WMI 脱离父进程树启动。
    log_path = os.environ.get("OC_LOG_FILE") or os.path.join(HERE, "cloud-gw.out")
    try:
        sys.stdout = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout
    except Exception:
        pass
    info = ", ".join(f"{k}->{v['host']}{v['prefix']}" for k, v in ROUTES.items())
    keys = ", ".join(f"{k}:{'yes' if load_key(v['key_env']) else 'MISSING'}" for k, v in ROUTES.items())
    _log(f"multi gateway on {LISTEN} | {info} | {keys} | "
         f"proxy={proxy_label()} inject={INJECT} debug_prefix={DEBUG_PREFIX} budget={DAILY_USD}")
    srv = ThreadingHTTPServer(LISTEN, Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()


