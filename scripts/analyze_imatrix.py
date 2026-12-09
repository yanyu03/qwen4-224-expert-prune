#!/usr/bin/env python3
"""直接解析 coding-imatrix.gguf，输出 Qwen4 全 40 层 x 256 专家的 Coding 激活清单。"""
import array
import os
import re
import struct

IMATRIX = r"C:\models\qwen4-35b-a3b\coding-imatrix.gguf"
REPORT = r"C:\models\qwen4-35b-a3b\coding-experts-report.md"

GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_val(f, vtype):
    if vtype == 8:
        read_str(f)
    elif vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            skip_val(f, et)
    else:
        f.read(GGUF_VAL_SIZES[vtype])


def parse_gguf_tensors(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"bad magic: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tensors[name] = (dims, ttype, offset)
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        return tensors, data_start


def read_f32(f, data_start, dims, offset):
    n = 1
    for d in dims:
        n *= d
    f.seek(data_start + offset)
    arr = array.array("f")
    arr.frombytes(f.read(n * 4))
    return arr


def main():
    tensors, data_start = parse_gguf_tensors(IMATRIX)
    print(f"total tensors in imatrix: {len(tensors)}")
    sample = [k for k in sorted(tensors) if "exps" in k][:10]
    print("sample exps tensors:", [(k, tensors[k][0], tensors[k][1]) for k in sample])

    # 寻找 blk.L.ffn_down_exps.weight.counts 或 in_sum2
    layer_rows = []
    with open(IMATRIX, "rb") as f:
        for L in range(40):
            cnt_key = f"blk.{L}.ffn_down_exps.weight.counts"
            sum_key = f"blk.{L}.ffn_down_exps.weight.in_sum2"
            if cnt_key not in tensors:
                cnt_key = f"blk.{L}.ffn_gate_exps.weight.counts"
                sum_key = f"blk.{L}.ffn_gate_exps.weight.in_sum2"
            if cnt_key not in tensors:
                continue
            c_dims, _, c_off = tensors[cnt_key]
            s_dims, _, s_off = tensors[sum_key]
            counts = read_f32(f, data_start, c_dims, c_off)
            sums = read_f32(f, data_start, s_dims, s_off)
            # counts shape is usually [1, 256] or [256]
            n_exp = len(counts)
            if n_exp != 256:
                continue
            # compute per-expert mean energy (sum2 / max(count,1)) and count
            stride = len(sums) // n_exp
            energies = []
            for e in range(n_exp):
                c = counts[e]
                s = sum(sums[e * stride : (e + 1) * stride])
                energies.append((e, c, s))
            total_c = sum(x[1] for x in energies)
            zeros = sum(1 for x in energies if x[1] <= 0)
            cold5 = sum(1 for x in energies if x[1] < 5)
            by_c = sorted(energies, key=lambda x: x[1], reverse=True)
            top64_share = sum(x[1] for x in by_c[:64]) / max(1.0, total_c) * 100
            top128_share = sum(x[1] for x in by_c[:128]) / max(1.0, total_c) * 100
            top192_share = sum(x[1] for x in by_c[:192]) / max(1.0, total_c) * 100
            top5 = [(x[0], int(x[1])) for x in by_c[:5]]
            layer_rows.append((L, zeros, cold5, top64_share, top128_share, top192_share, total_c, top5))

    if not layer_rows:
        print("No 256-expert counts tensors found. Check tensor names above.")
        return

    avg_zero = sum(r[1] for r in layer_rows) / len(layer_rows)
    avg_cold5 = sum(r[2] for r in layer_rows) / len(layer_rows)
    avg_t64 = sum(r[3] for r in layer_rows) / len(layer_rows)
    avg_t128 = sum(r[4] for r in layer_rows) / len(layer_rows)
    avg_t192 = sum(r[5] for r in layer_rows) / len(layer_rows)
    print(
        f"SUMMARY (40 layers x 256 experts, 8192 Coding tokens): "
        f"avg_zero={avg_zero:.1f}/256, avg_lt5={avg_cold5:.1f}/256, "
        f"Top64={avg_t64:.1f}%, Top128={avg_t128:.1f}%, Top192={avg_t192:.1f}%"
    )

    md = [
        "# Qwen4-35B-A3B Coding 专家激活探针清单（40 层 × 256 专家）",
        "",
        f"- 校准样本：`calib-coding.txt`（16 chunks × 512 = 8,192 tokens，三合一：Python/Vue/JS/PS1/SQL + 中文指令 + DSH 工具调用）",
        f"- 全模型均值：零激活专家 **{avg_zero:.1f} / 256**，极冷专家（<5次） **{avg_cold5:.1f} / 256**",
        f"- 集中度均值：Top-64 占 **{avg_t64:.1f}%** · Top-128 占 **{avg_t128:.1f}%** · Top-192 占 **{avg_t192:.1f}%**",
        "",
        "| 层 | 零激活 | <5次(极冷) | Top64占比 | Top128占比 | Top192占比 | Top-5 最热专家 (ID:次数) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for L, z, c5, t64, t128, t192, tot, top5 in layer_rows:
        t5_s = ", ".join(f"#{e}:{c}" for e, c in top5)
        md.append(f"| blk.{L:02d} | {z} | {c5} | {t64:.1f}% | {t128:.1f}% | {t192:.1f}% | {t5_s} |")

    with open(REPORT, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")
    print("report written:", REPORT)
    for row in layer_rows[:6] + layer_rows[-4:]:
        print(f"  blk.{row[0]:02d}: zero={row[1]} <5={row[2]} Top64={row[3]:.1f}% Top192={row[5]:.1f}% Top5={row[7]}")


if __name__ == "__main__":
    main()
