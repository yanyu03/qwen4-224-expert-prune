#!/usr/bin/env python3
"""HumanEval pass@1 评测：对本地 Strata 引擎跑全量 164 题，逐题执行官方单元测试。

用法：
    python humaneval_eval.py --tag e224                       # 当前引擎（224E）
    python humaneval_eval.py --tag e256 --limit 164           # 切到 256E 后再跑

输出：
    results_<tag>.json  逐题明细（含生成的代码与失败原因）
    控制台打印 pass@1 与失败分类

设计要点：
  - 关思考（enable_thinking=False）、temperature=0，取可复现与速度
  - 每题在独立子进程 + 临时目录执行，10 秒超时，防死循环与相互污染
  - 代码提取优先取 ```python 块，取不到就退回全文
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import http.client

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "HumanEval.jsonl.gz")
INSTRUCTION = "\n\n只输出完整可运行的 Python 代码，用 ```python 代码块包裹，不要解释。"
TIMEOUT_EXEC = 10


def ask(host, port, prompt, max_tokens=512, thinking=False):
    body = json.dumps({
        "model": "qwen4-35b-a3b-ud-iq4_xs",
        "messages": [{"role": "user", "content": prompt + INSTRUCTION}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }).encode()
    t0 = time.time()
    c = http.client.HTTPConnection(host, port, timeout=300)
    c.request("POST", "/v1/chat/completions", body=body,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    d = r.read()
    c.close()
    o = json.loads(d)
    ch = o["choices"][0]
    msg = ch.get("message") or {}
    u = o.get("usage") or {}
    return {
        "ms": round((time.time() - t0) * 1000, 1),
        "finish": ch.get("finish_reason"),
        "content": msg.get("content") or "",
        "out_tokens": u.get("completion_tokens") or 0,
    }


def extract_code(text):
    """从回复里取出 Python 代码；优先 markdown 代码块。"""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    # 没有代码块：从第一个 import/def/class 开始截取
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(from\s+\w+\s+import|import\s+\w+|def\s+\w+\s*\(|class\s+\w+)", line):
            return "\n".join(lines[i:])
    return text


def run_tests(task, completion):
    """拼成完整程序后跑官方 test，返回 (是否通过, 失败原因)。"""
    program = task["prompt"] + completion + "\n\n" + task["test"] + f"\n\ncheck({task['entry_point']})\n"
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            p = subprocess.run([sys.executable, "-I", path],
                               capture_output=True, text=True,
                               timeout=TIMEOUT_EXEC, cwd=td)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if p.returncode == 0:
            return True, ""
        err = (p.stderr or "").strip().splitlines()
        tail = err[-1] if err else f"exit {p.returncode}"
        if "SyntaxError" in (p.stderr or ""):
            return False, "syntax"
        if "AssertionError" in (p.stderr or ""):
            return False, "assert"
        if "NameError" in (p.stderr or ""):
            return False, "name"
        if "IndentationError" in (p.stderr or ""):
            return False, "indent"
        return False, tail[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="结果标签，如 e224 / e256")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--limit", type=int, default=164, help="跑前 N 题")
    ap.add_argument("--thinking", action="store_true", help="开思考（默认关）")
    args = ap.parse_args()

    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]
    tasks = tasks[: args.limit]
    print(f"[{args.tag}] 题库 {len(tasks)} 题，引擎 {args.host}:{args.port}", flush=True)

    results = []
    passed = 0
    fails = {}
    t0 = time.time()
    for i, task in enumerate(tasks):
        try:
            r = ask(args.host, args.port, task["prompt"], thinking=args.thinking)
        except Exception as e:
            results.append({"task_id": task["task_id"], "ok": False,
                            "reason": f"request_error: {type(e).__name__}", "ms": 0})
            fails["request_error"] = fails.get("request_error", 0) + 1
            print(f"  [{i+1}/{len(tasks)}] {task['task_id']} REQ-ERR {e}", flush=True)
            continue
        code = extract_code(r["content"])
        ok, why = run_tests(task, code)
        if ok:
            passed += 1
        else:
            fails[why] = fails.get(why, 0) + 1
        results.append({
            "task_id": task["task_id"], "ok": ok, "reason": why,
            "ms": r["ms"], "out_tokens": r["out_tokens"],
            "finish": r["finish"], "code_len": len(code), "code": code,
        })
        mark = "PASS" if ok else f"FAIL({why})"
        print(f"  [{i+1}/{len(tasks)}] {task['task_id']:<16} {mark:<16} {r['ms']:.0f}ms", flush=True)

    dur = time.time() - t0
    n = len(results)
    p1 = passed / n * 100 if n else 0
    summary = {
        "tag": args.tag, "tasks": n, "passed": passed,
        "pass_at_1": round(p1, 2), "duration_s": round(dur, 1),
        "avg_ms": round(sum(x["ms"] for x in results) / n, 1) if n else 0,
        "fail_breakdown": fails,
        "engine": f"{args.host}:{args.port}",
        "settings": {"temperature": 0.0, "enable_thinking": args.thinking, "max_tokens": 512},
    }
    out_path = os.path.join(HERE, f"results_{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "detail": results}, f, ensure_ascii=False, indent=1)

    print(f"\n=== [{args.tag}] HumanEval pass@1 ===")
    print(f"通过 {passed}/{n} = {p1:.2f}%")
    print(f"总耗时 {dur/60:.1f} 分钟，平均 {summary['avg_ms']} ms/题")
    if fails:
        print("失败分类:", json.dumps(fails, ensure_ascii=False))
    print(f"明细: {out_path}")


if __name__ == "__main__":
    main()

