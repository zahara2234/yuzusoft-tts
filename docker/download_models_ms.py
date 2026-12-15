"""Fast multi-threaded ModelScope downloader with chunked resume.

Why this exists:
  On mainland China cloud hosts (e.g. AutoDL), huggingface.co is blocked and
  hf-mirror.com can throttle large safetensors to <1 MB/s or drop connections.
  ModelScope CDN serves official Qwen3-TTS weights at high domestic bandwidth,
  and chunked parallel range downloads with per-chunk resume avoid losing
  progress on transient disconnects.

Usage:
  python docker/download_models_ms.py --out ./work/models
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

DEFAULT_REPOS = [
    ("Qwen/Qwen3-TTS-Tokenizer-12Hz", "Qwen3-TTS-Tokenizer-12Hz"),
    ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-TTS-12Hz-1.7B-Base"),
    ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen3-TTS-12Hz-1.7B-CustomVoice"),
]

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB per range request
MAX_WORKERS = 8


def list_ms_files(repo_id: str, subdir: str = "") -> list[dict]:
    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files"
    params = {"Revision": "master", "Recursive": "True"}
    if subdir:
        params["Root"] = subdir
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    return [f for f in data.get("Data", {}).get("Files", []) if f.get("Type") == "blob"]


def download_small(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dst)


def download_chunked(url: str, dst: Path, total_size: int, workers: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    state_file = dst.with_suffix(dst.suffix + ".done")

    done_chunks: set[int] = set()
    if state_file.exists() and part.exists() and part.stat().st_size == total_size:
        try:
            done_chunks = set(json.loads(state_file.read_text()))
        except Exception:
            done_chunks = set()
    else:
        with part.open("wb") as f:
            f.truncate(total_size)

    n_chunks = (total_size + CHUNK_BYTES - 1) // CHUNK_BYTES
    pending = [i for i in range(n_chunks) if i not in done_chunks]
    if not pending:
        part.replace(dst)
        state_file.unlink(missing_ok=True)
        return

    fd = os.open(str(part), os.O_RDWR)
    t0 = time.time()
    bytes_done = len(done_chunks) * CHUNK_BYTES

    def fetch_one(idx: int) -> tuple[int, int]:
        start = idx * CHUNK_BYTES
        end = min(total_size - 1, start + CHUNK_BYTES - 1)
        expected = end - start + 1
        for attempt in range(5):
            try:
                r = requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(15, 90),
                )
                if r.status_code in (200, 206) and len(r.content) == expected:
                    os.pwrite(fd, r.content, start)
                    return idx, expected
            except Exception:
                pass
            time.sleep(min(2 * (attempt + 1), 8))
        raise RuntimeError(f"Failed chunk {idx} ({start}-{end}) for {dst.name}")

    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_one, i): i for i in pending}
            for fut in cf.as_completed(futs):
                idx, nbytes = fut.result()
                done_chunks.add(idx)
                bytes_done = min(total_size, bytes_done + nbytes)
                state_file.write_text(json.dumps(sorted(done_chunks)))
                dt = max(0.1, time.time() - t0)
                pct = 100.0 * bytes_done / total_size
                mb_s = (bytes_done / 1e6) / dt
                print(
                    f"  [{dst.parent.name}/{dst.name}] {pct:5.1f}% "
                    f"({bytes_done/1e6:.0f}/{total_size/1e6:.0f} MB) avg {mb_s:.1f} MB/s",
                    flush=True,
                )
    finally:
        os.close(fd)

    part.replace(dst)
    state_file.unlink(missing_ok=True)


def fetch_repo(repo_id: str, dst_dir: Path, workers: int) -> None:
    files = list_ms_files(repo_id)
    print(f"[REPO] {repo_id} ({len(files)} files) -> {dst_dir}", flush=True)
    for f in files:
        rel = f["Path"]
        size = int(f.get("Size", 0))
        dst = dst_dir / rel
        if dst.exists() and (size == 0 or dst.stat().st_size == size):
            print(f"  [SKIP] {rel} ({size/1e6:.1f} MB)", flush=True)
            continue
        url = (
            f"https://www.modelscope.cn/models/{repo_id}/resolve/master/"
            f"{quote(rel, safe='/')}"
        )
        if size >= 64 * 1024 * 1024:
            download_chunked(url, dst, size, workers)
        else:
            print(f"  [GET]  {rel} ({size/1e3:.1f} KB)", flush=True)
            download_small(url, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory for downloaded models")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument(
        "--repos",
        nargs="*",
        help="Optional override repo ids (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    repos = [(r, r.split("/")[-1]) for r in args.repos] if args.repos else DEFAULT_REPOS
    for repo_id, folder in repos:
        fetch_repo(repo_id, out / folder, args.workers)
    print("ALL_MODELS_READY", flush=True)


if __name__ == "__main__":
    main()
