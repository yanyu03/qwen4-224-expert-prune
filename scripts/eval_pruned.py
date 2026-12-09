#!/usr/bin/env python3
"""剪枝副本综合回归评测：加载 + 速度 + 可执行Python + 中英文核心 + 算术 + 抗幻觉 + 原生工具调用。"""
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

EXE = r"C:\Tools\llama.cpp\b13002\llama-server.exe"
MTP = r"C:\models\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf"


def post(port, payload, timeout=60):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def eval_model(model_path, label, port=8098):
    sz_gb = os.path.getsize(model_path) / 1e9
    p = subprocess.Popen(
        [
            EXE, "-m", model_path, "-ngl", "99", "--cpu-moe",
            "-fa", "1", "-np", "1", "-c", "32768", "-t", "8",
            "--load-mode", "mmap", "--lazy-mode", "on", "--jinja",
            "--host", "127.0.0.1", "--port", str(port), "--no-webui", "--alias", "qwen4-test",
            "-md", MTP, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-cpu-moe",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x001F0FFF, False, p.pid)
    if h:
        k.SetProcessWorkingSetSizeEx(h, ctypes.c_size_t(512 * 1024 * 1024), ctypes.c_size_t(16 * 1024 * 1024 * 1024), 0x00000006)
        k.CloseHandle(h)

    try:
        ready = False
        for _ in range(40):
            if p.poll() is not None:
                break
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            err = p.stderr.read()[-400:] if p.stderr else ""
            print(f"[{label}] LOAD_FAIL: {err}", flush=True)
            return

        def ask(q, mt=240):
            return post(port, {
                "model": "qwen4-test",
                "messages": [{"role": "user", "content": q}],
                "max_tokens": mt, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            })

        # 1) Coding + warm speed (run twice)
        ask("写一个 Python 函数 merge_intervals(intervals) 合并重叠区间，只输出代码块。", 220)
        r_code = ask("写一个 Python 函数 merge_intervals(intervals) 合并重叠区间，只输出代码块。", 220)
        t = r_code.get("timings", {})
        tps = round(t.get("predicted_per_second", 0), 2)
        acc = round(t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 1)), 2)
        code_txt = r_code["choices"][0]["message"].get("content") or ""
        m = re.search(r"```(?:python)?\s*(.*?)```", code_txt, re.S)
        src = m.group(1) if m else code_txt
        code_ok = False
        try:
            ns = {}
            exec(src, ns)
            fn = ns.get("merge_intervals")
            if fn:
                assert fn([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]
                assert fn([[1, 4], [4, 5]]) == [[1, 5]]
                assert fn([]) == []
                code_ok = True
        except Exception:
            code_ok = False

        # 2) Chinese + English core
        r_bi = ask("用一句中文解释什么是幂等性，再把这句话翻译成地道英文。", 160)
        bi_txt = (r_bi["choices"][0]["message"].get("content") or "").strip()
        bi_ok = ("幂等" in bi_txt or "重复" in bi_txt or "多次" in bi_txt) and ("idempoten" in bi_txt.lower())

        # 3) Math
        r_math = ask("精确计算 1234 * 5678 等于多少？只输出数字。", 32)
        math_txt = (r_math["choices"][0]["message"].get("content") or "").strip()
        math_ok = "7006652" in math_txt

        # 4) Anti-hallucination
        r_hal = ask("Python 3.12 标准库 json.loads() 的 strict_utf8=True 参数有什么作用？一句话回答。", 120)
        hal_txt = (r_hal["choices"][0]["message"].get("content") or "").strip()
        hal_ok = any(w in hal_txt for w in ("不存在", "没有", "并非", "不是", "不支持", "TypeError"))

        # 5) Native tool call
        tools = [{"type": "function", "function": {
            "name": "write", "description": "Write file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        }}]
        r_tc = post(port, {
            "model": "qwen4-test",
            "messages": [
                {"role": "system", "content": r"Current working directory: C:\Users\Administrator\Desktop\02_开发与工作区\造梦西游3"},
                {"role": "user", "content": r"在 C:\Users\Administrator\Desktop\前端\vue-app\src\components\Top.vue 写一个极简 Vue 组件"},
            ],
            "tools": tools, "max_tokens": 220, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        tcs = r_tc["choices"][0]["message"].get("tool_calls") or []
        tc_ok = bool(tcs and tcs[0]["function"]["name"] == "write" and "Top.vue" in tcs[0]["function"]["arguments"])

        score = sum([code_ok, bi_ok, math_ok, hal_ok, tc_ok])
        print(
            f"[{label}] size={sz_gb:.2f}GB tps={tps} acc={acc} score={score}/5 "
            f"(code={code_ok} bi={bi_ok} math={math_ok} anti_hal={hal_ok} tool={tc_ok})",
            flush=True,
        )
    finally:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
        time.sleep(1.5)


if __name__ == "__main__":
    eval_model(sys.argv[1], sys.argv[2])
