"""Low-memory Hugging Face checkpoint uploader for AutoDL No-GPU mode (2 GiB cgroup cap).

Why this exists:
  AutoDL No-GPU instances cap container memory at 2 GiB (cgroup v2 memory.max = 2147483648).
  Default hf_xet parallel uploads spawn many concurrent 64 MB chunk buffers and trigger
  Linux OOM killer on multi-GB safetensors files. Setting conservative Xet concurrency
  environment variables keeps RSS around 200-400 MB while still sustaining ~10-15 MB/s.

Usage:
  export HF_TOKEN="<your_token>"
  export HF_ENDPOINT="https://hf-mirror.com"   # optional on mainland China hosts
  python docker/upload_hf_lowmem.py \
    --repo teemola/yuzusoft-qwen3-tts-1.7b \
    --folder ./work/runs/arm_c1_emo/checkpoint-step-728 \
    --path-in-repo arm_c1_emo_checkpoint-step-728
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def set_lowmem_xet_env() -> None:
    # Must be set BEFORE importing huggingface_hub / hf_xet
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "2")
    os.environ.setdefault("HF_XET_MAX_CONCURRENT_UPLOADS", "2")
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", str(128 * 1024 * 1024))
    os.environ.setdefault("RUST_LOG", "warn")


def main() -> None:
    set_lowmem_xet_env()
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. user/model-name")
    ap.add_argument("--folder", required=True, help="Local checkpoint directory")
    ap.add_argument("--path-in-repo", default="", help="Subfolder inside HF repo")
    ap.add_argument("--private", action="store_true", default=True)
    ap.add_argument("--commit-message", default="Upload checkpoint via low-memory Xet uploader")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable before running.")

    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"ERROR: Not a directory: {folder}")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    print(f"Uploading {folder} -> {args.repo}/{args.path_in_repo} ...", flush=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=str(folder),
        path_in_repo=args.path_in_repo,
        commit_message=args.commit_message,
    )
    print("UPLOAD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
