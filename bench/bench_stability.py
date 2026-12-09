#!/usr/bin/env python3
"""云端网关稳定性压测：并发流式 / 中途断开 / 快速连发，统计错误类型与资源泄漏。

用法：python bench_stability.py [并发数]
不写入业务仓，仅本地临时验证。
"""
import json
import http.client
import socket
import sys
import threading
import time

GW = ("127.0.0.1", 8799)
CONC = int(sys.argv[1]) if len(sys.argv) > 1 else 8

RESULTS = []
LOCK = threading.Lock()


def note(case, ok, ms, err=""):
    with LOCK:
        RESULTS.append({"case": case, "ok": ok, "ms": ms, "err": err})


def payload_stream(n=1):
    return {"model": "cloud/deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": f"回复 OK（第 {n} 次）"}],
            "max_tokens": 40, "stream": True}


def read_stream(c, stop_after_chunks=None):
    """读流；返回 (chunks, usage_seen)。stop_after_chunks 用于模拟客户端中断。"""
    r = c.getresponse()
    if r.status != 200:
        body = r.read()[:200]
        raise RuntimeError(f"HTTP {r.status}: {body}")
    chunks = 0
    usage = False
    for raw in r:
        if not raw.strip():
            continue
        chunks += 1
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:") and '"usage"' in line:
            usage = True
        if stop_after_chunks and chunks >= stop_after_chunks:
            break
    return chunks, usage


def one_stream(idx):
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(*GW, timeout=120)
        body = json.dumps(payload_stream(idx)).encode()
        c.request("POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "x-dsh-client": "load"})
        chunks, usage = read_stream(c)
        c.close()
        ms = round((time.perf_counter() - t0) * 1000, 1)
        note("concurrent_stream", chunks > 0, ms, "" if usage else "no_usage")
    except Exception as e:
        note("concurrent_stream", False, round((time.perf_counter() - t0) * 1000, 1), repr(e)[:120])


def one_abort(idx):
    """读到第一个 chunk 就断开，模拟用户按停止。"""
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(*GW, timeout=60)
        body = json.dumps(payload_stream(1000 + idx)).encode()
        c.request("POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "x-dsh-client": "abort"})
        read_stream(c, stop_after_chunks=1)
        try:
            c.sock.close()
        except Exception:
            pass
        c.close()
        note("client_abort", True, round((time.perf_counter() - t0) * 1000, 1))
    except Exception as e:
        note("client_abort", False, round((time.perf_counter() - t0) * 1000, 1), repr(e)[:120])


def one_fast(idx):
    """快速非流式小请求。"""
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(*GW, timeout=60)
        body = json.dumps({"model": "cloud/deepseek-v4.1-flash",
                           "messages": [{"role": "user", "content": f"OK {idx}"}],
                           "max_tokens": 8, "stream": False}).encode()
        c.request("POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "x-dsh-client": "fast"})
        r = c.getresponse()
        data = r.read()
        c.close()
        ok = r.status == 200
        note("fast_serial", ok, round((time.perf_counter() - t0) * 1000, 1),
             "" if ok else f"HTTP {r.status}")
    except Exception as e:
        note("fast_serial", False, round((time.perf_counter() - t0) * 1000, 1), repr(e)[:120])


def run_parallel(fn, n, rounds=1):
    for rd in range(rounds):
        ths = [threading.Thread(target=fn, args=(rd * 100 + i,)) for i in range(n)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()


def summarize():
    by = {}
    for r in RESULTS:
        k = r["case"]
        d = by.setdefault(k, {"n": 0, "ok": 0, "ms": [], "errs": {}})
        d["n"] += 1
        if r["ok"]:
            d["ok"] += 1
        else:
            d["errs"][r["err"]] = d["errs"].get(r["err"], 0) + 1
        d["ms"].append(r["ms"])
    print(f"\n{'用例':<20} {'总数':>5} {'成功':>5} {'成功率':>7} {'均值ms':>8} {'P95ms':>8} {'最大ms':>8}")
    print("-" * 74)
    for k, d in by.items():
        ms = sorted(d["ms"])
        p95 = ms[int(len(ms) * 0.95) - 1] if ms else 0
        print(f"{k:<20} {d['n']:>5} {d['ok']:>5} {d['ok']/d['n']*100:>6.1f}% "
              f"{sum(ms)/len(ms):>8.0f} {p95:>8.0f} {max(ms):>8.0f}")
        for e, cnt in d["errs"].items():
            print(f"    ! {cnt}x {e}")
    tot = len(RESULTS)
    okc = sum(1 for r in RESULTS if r["ok"])
    print(f"\n总计 {tot} 次，成功 {okc}，失败 {tot-okc}，成功率 {okc/tot*100:.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    print(f"并发 {CONC} 路 × 3 轮 流式 …")
    run_parallel(one_stream, CONC, 3)
    print("客户端中途断开 × 6 …")
    run_parallel(one_abort, 6, 1)
    print("快速连发 30 次（串行）…")
    for i in range(30):
        one_fast(i)
    summarize()
    print(f"\n总耗时 {time.time()-t0:.1f}s")
