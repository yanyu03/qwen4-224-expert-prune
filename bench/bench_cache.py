#!/usr/bin/env python3
"""云端网关缓存基准：模拟 DSH 真实多轮形态（前缀逐轮增长），对比 cloud 与 comd。

用法：python bench_cache.py [rounds]
输出：每轮 in / cached / 命中率 / 延迟，便于判断缓存是否被打破。
"""
import json
import http.client
import sys
import time

GW = ("127.0.0.1", 8799)
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 6

SYSTEM = (
    "You are a coding agent. Follow the project rules strictly. "
    "Answer concisely and use tools when needed. "
) * 60  # 约 1.5K tokens 的稳定 system

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "读取文件内容",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "写入文件",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
]

# responses API 要求扁平 tool 定义（无嵌套 function 键）
TOOLS_RESP = [
    {"type": "function", "name": "read_file", "description": "读取文件内容",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"type": "function", "name": "write_file", "description": "写入文件",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
]


def post(path, payload, timeout=180):
    body = json.dumps(payload).encode()
    c = http.client.HTTPConnection(*GW, timeout=timeout)
    c.request("POST", path, body=body, headers={"Content-Type": "application/json",
                                                "x-dsh-client": "bench"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def parse_usage(raw_bytes, is_sse):
    usage = None
    if is_sse:
        for line in raw_bytes.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if not p or p == "[DONE]":
                continue
            try:
                o = json.loads(p)
            except Exception:
                continue
            u = o.get("usage")
            if u:
                usage = u
    else:
        try:
            usage = (json.loads(raw_bytes) or {}).get("usage")
        except Exception:
            usage = None
    if not usage:
        return None
    u = usage
    tot_in = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    det = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = int(det.get("cached_tokens") or 0)
    return tot_in, cached, out


def run_cloud(rounds):
    """chat/completions：消息列表逐轮追加。"""
    msgs = [{"role": "system", "content": SYSTEM}]
    rows = []
    for i in range(rounds):
        msgs.append({"role": "user", "content": f"第 {i+1} 轮：请回复 OK 即可。"})
        payload = {"model": "cloud/deepseek-v4.1-flash", "messages": msgs,
                   "tools": TOOLS, "max_tokens": 60, "stream": False}
        t0 = time.perf_counter()
        st, data = post("/v1/chat/completions", payload)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        u = parse_usage(data, False)
        if st != 200 or not u:
            rows.append((i + 1, 0, 0, 0, ms, f"ERR{st}"))
            continue
        tin, cac, out = u
        rows.append((i + 1, tin, cac, out, ms, ""))
        msgs.append({"role": "assistant", "content": "OK"})
    return rows


def run_comd(rounds):
    """responses：instructions 固定，input 逐轮追加。"""
    inp = []
    rows = []
    for i in range(rounds):
        inp.append({"role": "user", "content": [{"type": "input_text", "text": f"第 {i+1} 轮：请回复 OK 即可。"}]})
        payload = {"model": "comd/deepseek/deepseek-v4.1-flash", "instructions": SYSTEM,
                   "input": inp, "tools": TOOLS_RESP, "max_output_tokens": 60, "stream": False}
        t0 = time.perf_counter()
        st, data = post("/v1/responses", payload)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        u = parse_usage(data, False)
        if st != 200 or not u:
            rows.append((i + 1, 0, 0, 0, ms, f"ERR{st}"))
            continue
        tin, cac, out = u
        rows.append((i + 1, tin, cac, out, ms, ""))
        inp.append({"role": "assistant", "content": [{"type": "output_text", "text": "OK"}]})
    return rows


def show(name, rows):
    print(f"\n=== {name} ===")
    print(f"{'轮':>3} {'输入':>8} {'命中':>8} {'命中率':>8} {'输出':>5} {'延迟ms':>8}")
    hit_sum = in_sum = 0
    for r, tin, cac, out, ms, err in rows:
        rate = (cac / tin * 100) if tin else 0.0
        if tin:
            hit_sum += cac
            in_sum += tin
        print(f"{r:>3} {tin:>8,} {cac:>8,} {rate:>7.1f}% {out:>5} {ms:>8.0f} {err}")
    if in_sum:
        print(f"合计命中率 {hit_sum/in_sum*100:.1f}%  (输入 {in_sum:,} / 命中 {hit_sum:,})")


if __name__ == "__main__":
    show("cloud (chat/completions)", run_cloud(ROUNDS))
    show("comd  (responses)", run_comd(ROUNDS))
