#!/usr/bin/env python3
"""把 224 专家剪枝版权重推到 HuggingFace。

前置：已执行 `hf auth login`（或设了 HF_TOKEN 环境变量）。
用法：
    python upload_hf.py --repo qwen4-35b-a3b-224e --dry-run   # 只看计划
    python upload_hf.py --repo qwen4-35b-a3b-224e             # 真推（16.5GB，耗时长）

设计要点：
  - 权重与元数据分两步推：元数据秒级完成，权重可断点续传
  - 已存在的文件默认跳过，重跑不会重复上传
  - 不打印 token
"""
import argparse
import os
import sys
import time

# 大文件走传统 LFS 而非 xet：实测本机 xet 上传到 135MB 后卡死不动，
# 禁用后 LFS 通道稳定在 4.5-6 MB/s（2026-12-10 实测）。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
# 剪枝产物默认在本仓上级目录；也可用 --weight 指定
WEIGHT = os.environ.get("QWEN4_224E_WEIGHT") or os.path.join(
    os.path.dirname(HERE), "trunk40-UD-IQ4_XS.gguf")
META_DIR = HERE
META_FILES = ["README.md", "LICENSE", "NOTICE", "docs/UPSTREAM.md", "docs/TUNING.md",
              "docs/TUNING_DAY2_STRATA.md", "docs/coding-experts-report.md",
              "docs/COLUMN_QWEN4_AND_CORPUS_AUDIT.md"]
REMOTE_NAME = "qwen4-35b-a3b-224e-UD-IQ4_XS.gguf"


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="qwen4-35b-a3b-224e", help="HF 仓库名（不含用户名）")
    ap.add_argument("--private", action="store_true", help="建私有仓库")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划")
    ap.add_argument("--meta-only", action="store_true", help="只推元数据，不推权重")
    ap.add_argument("--weight", default=WEIGHT, help="剪枝产物 gguf 路径")
    args = ap.parse_args()
    weight = args.weight

    try:
        from huggingface_hub import HfApi, login, whoami
    except ImportError:
        sys.exit("缺 huggingface_hub，先跑: python -m pip install -U huggingface_hub")

    # 登录检查
    try:
        me = whoami()
        user = me.get("name") or me.get("user")
        print(f"[auth] 已登录: {user}")
    except Exception as e:
        print(f"[auth] 未登录或 token 无效: {e}")
        print("       先执行:  hf auth login")
        sys.exit(1)

    api = HfApi()
    repo_id = f"{user}/{args.repo}"

    # 权重检查
    if not os.path.exists(weight):
        sys.exit(f"权重不存在: {weight}")
    wsize = os.path.getsize(weight)

    print(f"\n[plan] 仓库      : {repo_id}")
    print(f"[plan] 可见性    : {'private' if args.private else 'public'}")
    print(f"[plan] 权重      : {weight}")
    print(f"[plan] 权重体积  : {human(wsize)}  ->  {REMOTE_NAME}")
    for m in META_FILES:
        p = os.path.join(META_DIR, m.replace("/", os.sep))
        print(f"[plan] 元数据    : {'OK ' if os.path.exists(p) else 'MISS'} {m}")

    if args.dry_run:
        print("\n[dry-run] 未执行上传")
        return

    # 1. 建仓
    api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"\n[repo] 就绪: https://huggingface.co/{repo_id}")

    # 2. 元数据
    t0 = time.time()
    for m in META_FILES:
        p = os.path.join(META_DIR, m.replace("/", os.sep))
        if not os.path.exists(p):
            print(f"[meta] 跳过（不存在）: {m}")
            continue
        api.upload_file(path_or_fileobj=p, path_in_repo=m, repo_id=repo_id)
        print(f"[meta] 已传: {m}")
    print(f"[meta] 完成，用时 {time.time()-t0:.1f}s")

    if args.meta_only:
        print("\n[完成] 仅元数据。权重未上传。")
        return

    # 3. 权重（大文件，走 LFS，失败自动重试）
    print(f"\n[weight] 开始上传 {human(wsize)}，LFS 通道，可能耗时数十分钟")
    t0 = time.time()
    last_err = None
    for attempt in range(1, 4):
        try:
            print(f"[weight] 第 {attempt} 次尝试 …", flush=True)
            api.upload_file(
                path_or_fileobj=weight,
                path_in_repo=REMOTE_NAME,
                repo_id=repo_id,
                commit_message="feat: 上传 224 专家剪枝版权重 (UD-IQ4_XS, 16.51GB)",
            )
            last_err = None
            break
        except Exception as e:
            last_err = e
            print(f"[weight] 第 {attempt} 次失败: {type(e).__name__}: {str(e)[:160]}", flush=True)
            if attempt < 3:
                print(f"[weight] 30 秒后重试（已传分块通常会被复用）", flush=True)
                time.sleep(30)
    if last_err is not None:
        print(f"\n[失败] 三次尝试都未完成: {last_err}")
        print("       重跑本脚本会继续，已完成的分块不会重传。")
        sys.exit(2)
    dur = time.time() - t0
    mbps = (wsize / (1024 * 1024)) / dur if dur > 0 else 0
    print(f"[weight] 完成，用时 {dur/60:.1f} 分钟，平均 {mbps:.2f} MB/s")
    print(f"\n[done] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()

