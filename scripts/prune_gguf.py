#!/usr/bin/env python3
"""无损 GGUF MoE 专家剪枝工具（零反量化、零重量化，仅按最外维切片保留 Top-K 专家）。
原文件绝对只读，剪枝副本输出到 C:\\models\\qwen4-35b-a3b\\pruned\\，Shard 2 自动建硬链接不占额外空间。
用法：python prune_gguf.py --keep 192
"""
import argparse
import array
import os
import re
import struct
import sys

ROOT = r"C:\models\qwen4-35b-a3b"
SRC_S1 = os.path.join(ROOT, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SRC_S2 = os.path.join(ROOT, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
IMATRIX = os.path.join(ROOT, "coding-imatrix.gguf")
OUT_DIR = os.path.join(ROOT, "pruned")

# ggml_type -> (block_size, type_size_bytes)
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 54),  # IQ2_XXS
    17: (256, 66),  # IQ2_XS
    18: (256, 74),  # IQ3_XXS
    19: (256, 98),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp|ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight$")
GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def tensor_nbytes(dims, ttype):
    if ttype not in GGML_TYPES:
        raise ValueError(f"Unsupported ggml_type={ttype}")
    blck, tsz = GGML_TYPES[ttype]
    ne = 1
    for d in dims:
        ne *= d
    assert ne % blck == 0, f"ne={ne} not divisible by block={blck} for type={ttype}"
    return (ne // blck) * tsz


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def write_str(buf, s):
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def read_kv_raw(f, vtype):
    start = f.tell()
    if vtype == 8:
        read_str(f)
    elif vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            read_kv_raw(f, et)
    else:
        f.read(GGUF_VAL_SIZES[vtype])
    end = f.tell()
    f.seek(start)
    return f.read(end - start)


def load_keep_map(imatrix_path, keep_k):
    sys.path.insert(0, ROOT)
    from analyze_imatrix import parse_gguf_tensors, read_f32

    tensors, data_start = parse_gguf_tensors(imatrix_path)
    keep_map = {}
    with open(imatrix_path, "rb") as f:
        for L in range(40):
            ck = f"blk.{L}.ffn_down_exps.weight.counts"
            dims, _, off = tensors[ck]
            counts = read_f32(f, data_start, dims, off)
            ranked = sorted(range(len(counts)), key=lambda e: counts[e], reverse=True)
            keep_map[L] = sorted(ranked[:keep_k])
    keep_map[40] = keep_map[39]  # unused MTP block in shard 1
    return keep_map


def prune(keep_k):
    os.makedirs(OUT_DIR, exist_ok=True)
    out_s1 = os.path.join(OUT_DIR, f"Qwen4-35B-A3B-Coding-K{keep_k}-00001-of-00002.gguf")
    out_s2 = os.path.join(OUT_DIR, f"Qwen4-35B-A3B-Coding-K{keep_k}-00002-of-00002.gguf")

    keep_map = load_keep_map(IMATRIX, keep_k)
    print(f"[prune] keep_k={keep_k}/256 loaded from imatrix", flush=True)

    with open(SRC_S1, "rb") as fin:
        magic = fin.read(4)
        assert magic == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fin.read(20))
        align = 32
        kvs = []
        for _ in range(n_kv):
            k = read_str(fin)
            vt = struct.unpack("<I", fin.read(4))[0]
            raw_v = read_kv_raw(fin, vt)
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", raw_v)[0]
            if k == "qwen4exp.expert_count" and vt == 4:
                raw_v = struct.pack("<I", keep_k)
            kvs.append((k, vt, raw_v))

        t_infos = []
        for _ in range(n_tensors):
            name = read_str(fin)
            nd = struct.unpack("<I", fin.read(4))[0]
            dims = [struct.unpack("<Q", fin.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack("<I", fin.read(4))[0]
            offset = struct.unpack("<Q", fin.read(8))[0]
            t_infos.append((name, dims, ttype, offset))

        src_data_start = ((fin.tell() + align - 1) // align) * align

        # Build output tensor descriptors & offsets
        out_infos = []
        cur_off = 0
        pruned_count = 0
        for name, dims, ttype, src_off in t_infos:
            m = EXPERT_TENSOR_RE.match(name)
            if m and dims[-1] == 256:
                L = int(m.group(1))
                new_dims = list(dims)
                new_dims[-1] = keep_k
                pruned_count += 1
                keep_ids = keep_map[L]
            else:
                new_dims = dims
                keep_ids = None
            nb = tensor_nbytes(new_dims, ttype)
            out_infos.append((name, dims, new_dims, ttype, src_off, cur_off, nb, keep_ids))
            cur_off = ((cur_off + nb + align - 1) // align) * align

        # Serialize header
        hdr = bytearray()
        hdr.extend(b"GGUF")
        hdr.extend(struct.pack("<IQQ", ver, n_tensors, n_kv))
        for k, vt, raw_v in kvs:
            write_str(hdr, k)
            hdr.extend(struct.pack("<I", vt))
            hdr.extend(raw_v)
        for name, _old_d, new_d, ttype, _so, new_off, _nb, _ki in out_infos:
            write_str(hdr, name)
            hdr.extend(struct.pack("<I", len(new_d)))
            for d in new_d:
                hdr.extend(struct.pack("<Q", d))
            hdr.extend(struct.pack("<I", ttype))
            hdr.extend(struct.pack("<Q", new_off))

        pad = ((len(hdr) + align - 1) // align) * align - len(hdr)
        hdr.extend(b"\x00" * pad)

        print(f"[prune] writing {out_s1} (pruned {pruned_count} expert tensors)...", flush=True)
        with open(out_s1, "wb") as fout:
            fout.write(hdr)
            out_data_start = len(hdr)
            for name, old_d, new_d, ttype, src_off, new_off, new_nb, keep_ids in out_infos:
                # Pad to new_off
                want_pos = out_data_start + new_off
                cur_pos = fout.tell()
                if want_pos > cur_pos:
                    fout.write(b"\x00" * (want_pos - cur_pos))

                fin.seek(src_data_start + src_off)
                if keep_ids is None:
                    # Stream copy untouched tensor
                    rem = new_nb
                    while rem > 0:
                        chunk = fin.read(min(rem, 8 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name}")
                        fout.write(chunk)
                        rem -= len(chunk)
                else:
                    old_nb = tensor_nbytes(old_d, ttype)
                    assert old_nb % 256 == 0
                    exp_bytes = old_nb // 256
                    raw = fin.read(old_nb)
                    assert len(raw) == old_nb
                    for e in keep_ids:
                        fout.write(raw[e * exp_bytes : (e + 1) * exp_bytes])

    if not os.path.exists(out_s2):
        os.link(SRC_S2, out_s2)
    sz_gb = os.path.getsize(out_s1) / 1e9
    print(f"[prune] DONE: {out_s1} ({sz_gb:.2f} GB) + hardlinked Shard 2", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, required=True)
    args = ap.parse_args()
    prune(args.keep)
