#!/usr/bin/env python3
"""Qwen4-35B-A3B Coding 专家激活探针：构建三合一校准集并运行 llama-imatrix 统计。"""
import glob
import os
import subprocess
import sys

ROOT = r"C:\models\qwen4-35b-a3b"
MODEL = os.path.join(ROOT, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
IMATRIX_EXE = r"C:\Tools\llama.cpp\b13002\llama-imatrix.exe"
CALIB = os.path.join(ROOT, "calib-coding.txt")
OUT = os.path.join(ROOT, "coding-imatrix.gguf")


def build_calib():
    files = [
        r"C:\models\gemma4-e2b\dsh-gateway.py",
        r"C:\models\gemma4-e2b\relief_store.py",
        r"C:\models\gemma4-e2b\local-ai.ps1",
        r"C:\Users\Administrator\.dsh\plugins\dsha-team\lib\catalog.js",
        r"C:\Users\Administrator\.dsh\plugins\dsha-team\lib\runner.js",
    ]
    vue_files = (
        glob.glob(r"C:\Users\Administrator\Desktop\前端\vue-app\src\*.*")
        + glob.glob(r"C:\Users\Administrator\Desktop\前端\vue-app\src\*\*.*")
    )
    parts = []
    for f in files + vue_files[:8]:
        if os.path.isfile(f):
            txt = open(f, encoding="utf-8", errors="replace").read()[:7000]
            parts.append(f"### FILE: {os.path.basename(f)}\n{txt}")

    zh_swe = (
        "\n### DSH 中文工具对话与 SQL 示例\n"
        "用户：修改 C:\\Users\\Administrator\\Desktop\\前端\\vue-app\\src\\App.vue 引入 Top.vue 组件并验证构建。\n"
        '助手：{"tool": "read", "arguments": {"file_path": "C:\\\\Users\\\\Administrator\\\\Desktop\\\\前端\\\\vue-app\\\\src\\\\App.vue"}}\n'
        '助手：{"tool": "edit", "arguments": {"file_path": "C:\\\\Users\\\\Administrator\\\\Desktop\\\\前端\\\\vue-app\\\\src\\\\App.vue", "old_string": "<main>", "new_string": "<Top /><main>"}}\n'
        '助手：{"tool": "pwsh", "arguments": {"command": "npx vue-tsc --noEmit && npx vite build"}}\n'
        "SQL：SELECT u.name, SUM(o.amount) AS total FROM users u LEFT JOIN orders o ON u.id = o.user_id "
        "GROUP BY u.id HAVING COUNT(o.id) >= 2 ORDER BY total DESC;\n"
    ) * 6

    general_core = (
        "\n### 通用中英文工程推理、数学与系统设计核心语料\n"
        "1. 分布式与并发：两台服务器同时读取余额 100 并各自扣减 60，若未采用乐观锁（version CAS）或悲观行锁（SELECT ... FOR UPDATE）或原子更新（UPDATE acc SET balance = balance - 60 WHERE id = 1 AND balance >= 60），会产生 Lost Update（丢失更新）。\n"
        "2. 幂等性与重试：Idempotency ensures that repeating the same API request multiple times produces the exact same side effect as executing it once. Use idempotency keys, unique constraints, and bounded exponential backoff.\n"
        "3. 算法与算术：归并排序时间复杂度 O(n log n)，拓扑排序用于检测有向无环图（DAG）中的循环依赖。多位乘法示例：1234 * 5678 = 7006652，2048 * 256 = 524288，65536 / 1024 = 64，987 * 654 = 645498。\n"
        "4. 逻辑推理与严谨性：在软件工程排错中，若假设 A 推出矛盾则 A 为假；若某个 API 参数在标准库文档中不存在（如 json.loads 没有 strict_utf8 参数），必须明确指出不存在并给出真实签名，禁止编造。\n"
        "5. Architecture & Debugging: When diagnosing memory pressure on Windows, distinguish between private commit bytes and file-backed mmap working set. Capping working set size with SetProcessWorkingSetSizeEx prevents pagefile thrashing while keeping hot weights resident in RAM.\n"
    ) * 8

    text = "\n\n".join(parts) + zh_swe + general_core
    with open(CALIB, "w", encoding="utf-8") as fp:
        fp.write(text)
    print(f"[probe] calib built: {CALIB} ({len(text)} chars, {len(parts)} files + general/math/en core)", flush=True)


def run_probe(chunks=16):
    cmd = [
        IMATRIX_EXE,
        "-m", MODEL,
        "-f", CALIB,
        "-o", OUT,
        "--output-format", "gguf",
        "--chunks", str(chunks),
        "-c", "512",
        "-ngl", "99",
        "--cpu-moe",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-t", "8",
        "--no-ppl",
        "-ofreq", str(chunks),
    ]
    print("[probe] running llama-imatrix...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("[probe] FAILED:", r.returncode, flush=True)
        print(r.stderr[-1500:], flush=True)
        sys.exit(r.returncode)
    print("[probe] imatrix saved:", OUT, os.path.getsize(OUT), "bytes", flush=True)

    st = subprocess.run(
        [IMATRIX_EXE, "--in-file", OUT, "--show-statistics"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    stat_out = (st.stdout or "") + "\n" + (st.stderr or "")
    stat_file = os.path.join(ROOT, "coding-imatrix-stats.txt")
    with open(stat_file, "w", encoding="utf-8") as fp:
        fp.write(stat_out)
    print(f"[probe] stats written: {stat_file} ({len(stat_out.splitlines())} lines)", flush=True)
    for line in stat_out.splitlines():
        if any(k in line for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "Active", "Layer", "Total", "sum", "zero", "dead", "expert")):
            print(line, flush=True)


if __name__ == "__main__":
    build_calib()
    run_probe(chunks=24)
