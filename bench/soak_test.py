#!/usr/bin/env python3
"""长时间浸泡测试：每 10 秒一次请求，持续 N 分钟，找缓慢泄漏与偶发失败。

用法：python soak_test.py [分钟] [端口]
输出：每轮一行，末尾汇总成功率与延迟分布。
"""
import json
import http.client
import sys
import time

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 12
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8799
INTERVAL = 10.0

OK = FAIL = 0
LATS = []
ERRS = {}


def one(i):
    global OK, FAIL
    stream = (i % 2 == 0)  # 交替流式/非流式
    payload = {"model": "cloud/deepseek-v4.1-flash",
               "messages": [{"role": "user", "content": f"soak {i}: 回复 OK"}],
               "max_tokens": 20, "stream": stream}
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=90)
        c.request("POST", "/v1/chat/completions",
                  body=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", "x-dsh-client": "soak"})
        r = c.getresponse()
        if r.status != 200:
            body = r.read()[:120]
            raise RuntimeError(f"HTTP {r.status}: {body}")
        if stream:
            n = 0
            for raw in r:
                if raw.strip():
                    n += 1
            if n == 0:
                raise RuntimeError("empty stream")
        else:
            r.read()
        c.close()
        ms = round((time.perf_counter() - t0) * 1000)
        LATS.append(ms)
        OK += 1
        print(f"  #{i:>3} {'sse' if stream else 'json'} ok {ms}ms", flush=True)
    except Exception as e:
        FAIL += 1
        key = repr(e)[:90]
        ERRS[key] = ERRS.get(key, 0) + 1
        ms = round((time.perf_counter() - t0) * 1000)
        LATS.append(ms)
        print(f"  #{i:>3} {'sse' if stream else 'json'} FAIL {ms}ms {key}", flush=True)


if __name__ == "__main__":
    end = time.time() + MINUTES * 60
    i = 0
    t_start = time.time()
    while time.time() < end:
        one(i)
        i += 1
        remain = end - time.time()
        if remain <= 0:
            break
        time.sleep(min(INTERVAL, remain))
    dur = time.time() - t_start
    print(f"\n=== 浸泡汇总 ===")
    print(f"时长 {dur/60:.1f} 分钟，请求 {OK+FAIL} 次")
    print(f"成功 {OK} / 失败 {FAIL}，成功率 {OK/(OK+FAIL)*100 if OK+FAIL else 0:.1f}%")
    if LATS:
        s = sorted(LATS)
        print(f"延迟 均值 {sum(s)/len(s):.0f}ms  P50 {s[len(s)//2]}ms  P95 {s[int(len(s)*0.95)-1]}ms  max {s[-1]}ms")
    for e, n in ERRS.items():
        print(f"  ! {n}x {e}")
