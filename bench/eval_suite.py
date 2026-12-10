#!/usr/bin/env python3
"""标准基准套件：MMLU / GSM8K / MBPP / C-Eval 四项，统一走本地引擎。

用法：
    python eval_suite.py --tag e224                 # 默认抽样规模
    python eval_suite.py --tag e224 --mmlu 400 --gsm8k 150 --mbpp 150 --ceval 100

判分方式：
    MMLU / C-Eval  —— 让模型输出选项字母，正则提取后与答案比对
    GSM8K          —— 抽取最终数值，与参考答案的 #### 数值比对
    MBPP           —— 执行官方 test_list，断言逐一通过才算对

设计要点：
  - 四类统一关闭思考（enable_thinking=False）、temperature=0，便于可比并提速
  - 每个 benchmark 的抽样按固定步长取，不用随机，便于复现
  - MBPP 在独立子进程 + 临时目录跑，10 秒超时
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import http.client

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
HOST, PORT = "127.0.0.1", 8099


def ask(prompt, max_tokens=512, stop=None):
    body = {
        "model": "qwen4-35b-a3b-ud-iq4_xs",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stop:
        body["stop"] = stop
    raw = json.dumps(body).encode()
    t0 = time.time()
    c = http.client.HTTPConnection(HOST, PORT, timeout=300)
    c.request("POST", "/v1/chat/completions", body=raw,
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
        "text": msg.get("content") or "",
        "finish": ch.get("finish_reason"),
        "out": u.get("completion_tokens") or 0,
    }


def sample(items, n):
    """固定步长抽样，覆盖全域且可复现。"""
    if not items or n <= 0 or n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


# ---------------- MMLU / C-Eval 选择题 ----------------

def build_mcq(q, choices, subject=None, lang="en"):
    """few-shot 强约束：给两个示例，让模型照格式只吐一个字母。

    实测（2026-12-10）：单纯写「只输出字母」模型仍会展开解题过程，
    max_tokens 一截断就把答案挤掉；给示例后输出稳定为单字母。
    """
    labels = "ABCD"
    head = f"Subject: {subject}\n\n" if subject else ""
    body = "".join(f"{labels[i]}. {c}\n" for i, c in enumerate(choices))
    if lang == "zh":
        shots = ("问题：水的化学式是什么？\nA. CO2\nB. H2O\nC. O2\nD. NaCl\n答案：B\n\n"
                 "问题：3 加 4 等于多少？\nA. 5\nB. 6\nC. 7\nD. 8\n答案：C\n\n")
        tail = "答案："
    else:
        shots = ("Question: What is the chemical formula of water?\nA. CO2\nB. H2O\n"
                 "C. O2\nD. NaCl\nAnswer: B\n\n"
                 "Question: What is 3 plus 4?\nA. 5\nB. 6\nC. 7\nD. 8\nAnswer: C\n\n")
        tail = "Answer:"
    return f"{head}{shots}Question: {q}\n\n{body}\n{tail}"


def parse_letter(text, n=4, prefer="first"):
    """解析选项字母。

    prefer="first"：取最先出现的 A–D（适合直接作答的知识题）
    prefer="last" ：模型先解题时，结论通常在末尾，取「答案是 X」或最后一个候选字母
    """
    t = (text or "").upper()
    if prefer == "last":
        m = re.findall(r"(?:答案是|答案|正确答案是|应选|故选|ANSWER\s*(?:IS|:))\s*[：:\s]*([A-D])", t)
        if m:
            return "ABCD".index(m[-1])
        cands = re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", t)
        if cands:
            return "ABCD".index(cands[-1])
        return None
    for m in re.finditer(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", t):
        i = "ABCD".index(m.group(1))
        if i < n:
            return i
    m = re.search(r"([A-D])", t)
    if m:
        i = "ABCD".index(m.group(1))
        return i if i < n else None
    return None


def run_mcq(path, n, tag, kind):
    import pandas as pd
    df = pd.read_parquet(path)
    items = sample(df.to_dict("records"), n)
    lang = "zh" if kind == "ceval" else "en"
    # C-Eval 是中文数学/物理题，模型倾向完整推导；给足输出并取末尾结论。
    # MMLU 多为知识型选择题，短输出即可。
    mt = 320 if kind == "ceval" else 16
    prefer = "last" if kind == "ceval" else "first"
    ok = 0
    detail = []
    t0 = time.time()
    for i, row in enumerate(items):
        if kind == "mmlu":
            choices = list(row["choices"])
            prompt = build_mcq(row["question"], choices, row.get("subject"), lang)
            gold = int(row["answer"])
        else:  # ceval
            choices = [row[k] for k in ("A", "B", "C", "D")]
            prompt = build_mcq(row["question"], choices, None, lang)
            gold = ord(str(row["answer"]).strip().upper()) - 65
        r = ask(prompt, max_tokens=mt)
        pred = parse_letter(r["text"], len(choices), prefer)
        hit = (pred == gold)
        ok += hit
        detail.append({"i": i, "gold": gold, "pred": pred, "ok": hit,
                       "ms": r["ms"], "raw": r["text"][:80],
                       "tail": r["text"][-80:]})
        if (i + 1) % 50 == 0:
            print(f"    [{kind}] {i+1}/{len(items)} 正确率 {ok/(i+1)*100:.1f}%", flush=True)
    dur = time.time() - t0
    acc = ok / len(items) * 100 if items else 0
    print(f"  {tag}/{kind}: {ok}/{len(items)} = {acc:.2f}%  ({dur/60:.1f} 分钟)", flush=True)
    return {"bench": kind, "n": len(items), "correct": ok, "score": round(acc, 2),
            "duration_s": round(dur, 1),
            "avg_ms": round(sum(x["ms"] for x in detail) / len(detail), 1) if detail else 0,
            "detail": detail}


# ---------------- GSM8K 数学 ----------------

def run_gsm8k(path, n, tag):
    import pandas as pd
    df = pd.read_parquet(path)
    items = sample(df.to_dict("records"), n)
    ok = 0
    detail = []
    t0 = time.time()
    for i, row in enumerate(items):
        prompt = (f"Solve the problem. Show brief reasoning, then write the final "
                  f"numeric answer on a last line as: #### <number>\n\n{row['question']}")
        r = ask(prompt, max_tokens=600)
        gold_m = re.search(r"####\s*([\-\d,\.]+)", row["answer"])
        gold = gold_m.group(1).replace(",", "") if gold_m else None
        pred_m = re.findall(r"####\s*([\-\d,\.]+)", r["text"])
        pred = pred_m[-1].replace(",", "") if pred_m else None
        if pred is None:  # 回退：取最后一个数字
            nums = re.findall(r"-?\d[\d,]*\.?\d*", r["text"])
            pred = nums[-1].replace(",", "") if nums else None
        try:
            hit = gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4
        except Exception:
            hit = (gold == pred)
        ok += hit
        detail.append({"i": i, "gold": gold, "pred": pred, "ok": hit, "ms": r["ms"]})
        if (i + 1) % 20 == 0:
            print(f"    [gsm8k] {i+1}/{len(items)} 正确率 {ok/(i+1)*100:.1f}%", flush=True)
    dur = time.time() - t0
    acc = ok / len(items) * 100 if items else 0
    print(f"  {tag}/gsm8k: {ok}/{len(items)} = {acc:.2f}%  ({dur/60:.1f} 分钟)", flush=True)
    return {"bench": "gsm8k", "n": len(items), "correct": ok, "score": round(acc, 2),
            "duration_s": round(dur, 1),
            "avg_ms": round(sum(x["ms"] for x in detail) / len(detail), 1) if detail else 0,
            "detail": detail}


# ---------------- MBPP 代码 ----------------

def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(from\s+\w+\s+import|import\s+\w+|def\s+\w+\s*\()", line):
            return "\n".join(lines[i:])
    return text


def run_mbpp(path, n, tag):
    import pandas as pd
    df = pd.read_parquet(path)
    rows = df.to_dict("records")
    items = sample(rows, n)
    ok = 0
    detail = []
    t0 = time.time()
    for i, row in enumerate(items):
        # MBPP 的 text 不提供函数名，测试却按固定名字调用，必须从 assert 里反推
        tl = row.get("test_list")
        tl = [str(x) for x in tl] if tl is not None and len(tl) else []
        fname = None
        for line in tl:
            m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", line)
            if m:
                fname = m.group(1)
                break
        name_hint = f"Name the function exactly `{fname}`.\n\n" if fname else ""
        # MBPP 的 text 不给签名；给一条用法示例（官方 MBPP 也把首个测试当接口提示），
        # 避免模型猜参数个数导致 TypeError 误判
        usage = f"Expected usage: `{tl[0]}`\n\n" if tl else ""
        prompt = (f"Write a Python function for the task below. Output only the code "
                  f"in a ```python block.\n\n{name_hint}{usage}{row['text']}")
        r = ask(prompt, max_tokens=600)
        code = extract_code(r["text"])
        # MBPP 用 test_setup_code 提供导入/前置代码；test_list 是 numpy 数组，
        # 不能直接对它做真值判断（会触发 ambiguous ValueError）
        setup = row.get("test_setup_code")
        imports = setup if isinstance(setup, str) else ""
        tests = "\n".join(tl)
        program = f"{imports}\n{code}\n\n{tests}\n"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "t.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(program)
            try:
                pr = subprocess.run([sys.executable, "-I", p], capture_output=True,
                                    text=True, timeout=10, cwd=td)
                hit = pr.returncode == 0
                why = "" if hit else ((pr.stderr or "").strip().splitlines() or ["?"])[-1][:60]
            except subprocess.TimeoutExpired:
                hit, why = False, "timeout"
        ok += hit
        detail.append({"i": i, "ok": hit, "why": why, "ms": r["ms"]})
        if (i + 1) % 20 == 0:
            print(f"    [mbpp] {i+1}/{len(items)} 正确率 {ok/(i+1)*100:.1f}%", flush=True)
    dur = time.time() - t0
    acc = ok / len(items) * 100 if items else 0
    print(f"  {tag}/mbpp: {ok}/{len(items)} = {acc:.2f}%  ({dur/60:.1f} 分钟)", flush=True)
    return {"bench": "mbpp", "n": len(items), "correct": ok, "score": round(acc, 2),
            "duration_s": round(dur, 1),
            "avg_ms": round(sum(x["ms"] for x in detail) / len(detail), 1) if detail else 0,
            "detail": detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mmlu", type=int, default=400)
    ap.add_argument("--ceval", type=int, default=100)
    ap.add_argument("--gsm8k", type=int, default=150)
    ap.add_argument("--mbpp", type=int, default=150)
    ap.add_argument("--only", default="", help="只跑某几项，逗号分隔：mmlu,ceval,gsm8k,mbpp")
    ap.add_argument("--ceval-subset", default="ceval_law.parquet", help="C-Eval 子集文件名")
    args = ap.parse_args()

    want = set(args.only.split(",")) if args.only else {"mmlu", "ceval", "gsm8k", "mbpp"}
    print(f"[{args.tag}] 套件启动，引擎 {HOST}:{PORT}", flush=True)
    t0 = time.time()
    results = []
    if "mmlu" in want:
        results.append(run_mcq(os.path.join(DATA, "mmlu_test.parquet"), args.mmlu, args.tag, "mmlu"))
    if "ceval" in want:
        results.append(run_mcq(os.path.join(DATA, args.ceval_subset), args.ceval, args.tag, "ceval"))
    if "gsm8k" in want:
        results.append(run_gsm8k(os.path.join(DATA, "gsm8k_test.parquet"), args.gsm8k, args.tag))
    if "mbpp" in want:
        results.append(run_mbpp(os.path.join(DATA, "mbpp_test.parquet"), args.mbpp, args.tag))

    total = time.time() - t0
    summary = {"tag": args.tag, "engine": f"{HOST}:{PORT}",
               "settings": {"temperature": 0.0, "enable_thinking": False},
               "total_duration_min": round(total / 60, 1), "benchmarks": results}
    out = os.path.join(HERE, f"suite_{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print(f"\n=== 套件汇总 [{args.tag}] ===")
    for r in results:
        print(f"  {r['bench']:<6} {r['score']:>6.2f}%  ({r['correct']}/{r['n']}, {r['avg_ms']} ms/题)")
    print(f"总耗时 {total/60:.1f} 分钟")
    print(f"明细: {out}")


if __name__ == "__main__":
    main()

