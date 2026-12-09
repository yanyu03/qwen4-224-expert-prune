#!/usr/bin/env python3
"""轻量路由器加权（不动任何量化专家权重，仅对已探明 Top-5 编码劳模专家的 F32 路由器权重温和加权）。
原文件绝对只读，输出到 C:\\models\\qwen4-35b-a3b\\pruned\\Qwen4-35B-A3B-RouterBias-00001-of-00002.gguf。
"""
import argparse
import array
import os
import re
import shutil
import struct
import sys

ROOT = r"C:\models\qwen4-35b-a3b"
SRC_S1 = os.path.join(ROOT, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SRC_S2 = os.path.join(ROOT, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
REPORT = os.path.join(ROOT, "coding-experts-report.md")
OUT_DIR = os.path.join(ROOT, "pruned")


def load_top5_from_report():
    top5_map = {}
    for line in open(REPORT, encoding="utf-8"):
        m = re.match(r"^\|\s*blk\.(\d+)\s*\|.*\|\s*(#\d+:\d+.*)\|$", line.strip())
        if not m:
            continue
        L = int(m.group(1))
        ids = [int(x) for x in re.findall(r"#(\d+):\d+", m.group(2))]
        top5_map[L] = set(ids)
    assert len(top5_map) == 40, f"expected 40 layers in report, got {len(top5_map)}"
    return top5_map


def apply_bias(boost=1.04, damp=0.99):
    sys.path.insert(0, ROOT)
    from analyze_imatrix import parse_gguf_tensors

    os.makedirs(OUT_DIR, exist_ok=True)
    out_s1 = os.path.join(OUT_DIR, "Qwen4-35B-A3B-RouterBias-00001-of-00002.gguf")
    out_s2 = os.path.join(OUT_DIR, "Qwen4-35B-A3B-RouterBias-00002-of-00002.gguf")

    top5_map = load_top5_from_report()
    print(f"[bias] copying shard 1 -> {out_s1} ...", flush=True)
    shutil.copyfile(SRC_S1, out_s1)
    if not os.path.exists(out_s2):
        os.link(SRC_S2, out_s2)

    tensors, data_start = parse_gguf_tensors(out_s1)
    patched = 0
    with open(out_s1, "r+b") as f:
        for L in range(40):
            k = f"blk.{L}.ffn_gate_inp.weight"
            dims, ttype, off = tensors[k]
            assert dims == [2048, 256] and ttype == 0, f"unexpected {k}: {dims} type={ttype}"
            pos = data_start + off
            f.seek(pos)
            raw = f.read(2048 * 256 * 4)
            arr = array.array("f")
            arr.frombytes(raw)
            hot = top5_map[L]
            for e in range(256):
                scale = boost if e in hot else damp
                base = e * 2048
                for j in range(base, base + 2048):
                    arr[j] *= scale
            f.seek(pos)
            f.write(arr.tobytes())
            patched += 1

    print(f"[bias] DONE: patched {patched} router tensors (top5 x{boost}, others x{damp})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boost", type=float, default=1.04)
    ap.add_argument("--damp", type=float, default=0.99)
    args = ap.parse_args()
    apply_bias(args.boost, args.damp)
