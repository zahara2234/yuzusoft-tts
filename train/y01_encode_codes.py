"""Content-hashed Qwen3-TTS 12Hz codec encoder (fixes upstream ID-only resume metadata bug).

Caches audio_codes keyed by (audio_sha256, codec_id) in <cache_dir>/codes_cache.jsonl,
so changing a row's text, instruct, speaker, or split NEVER resurrects stale metadata,
while identical wav bytes are encoded once and reused instantaneously across Arm C1 and Arm C1+Emo.

Usage:
    python y01_encode_codes.py --in train_rows.jsonl --out train_with_codes.jsonl --cache work/codes_cache.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

CODEC_ID = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
CODEC_HZ = 12.5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tokenizer", default=CODEC_ID)
    args = ap.parse_args()

    import soundfile as sf
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSTokenizer

    in_path = Path(args.inp)
    out_path = Path(args.out)
    cache_path = Path(args.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in in_path.open("r", encoding="utf-8") if l.strip()]

    # Load content-hash cache: key = "<sha256>::<codec_id>"
    cache: dict[str, list[list[int]]] = {}
    if cache_path.exists():
        for l in cache_path.open("r", encoding="utf-8"):
            if not l.strip():
                continue
            rec = json.loads(l)
            if rec.get("codec_id") == args.tokenizer and "sha256" in rec and "audio_codes" in rec:
                cache[rec["sha256"]] = rec["audio_codes"]

    # Hash and verify every audio file (24 kHz mono)
    hashes: dict[str, str] = {}
    durs: dict[str, float] = {}
    todo_by_hash: dict[str, tuple[str, float]] = {}
    for r in rows:
        ap_str = r["audio"]
        if ap_str not in hashes:
            p = Path(ap_str)
            info = sf.info(str(p))
            if info.samplerate != 24000 or info.channels != 1:
                raise SystemExit(f"{ap_str}: {info.samplerate} Hz x {info.channels} ch, expected 24kHz mono")
            h = sha256_file(p)
            d = info.frames / float(info.samplerate)
            hashes[ap_str] = h
            durs[ap_str] = d
            if h not in cache and h not in todo_by_hash:
                todo_by_hash[h] = (ap_str, d)

    print(f"[codes] {in_path.name}: {len(rows)} rows, {len(hashes)} unique wavs, "
          f"{len(hashes) - len(todo_by_hash)} cache hits, {len(todo_by_hash)} to encode", flush=True)

    if todo_by_hash:
        tok_dir = snapshot_download(args.tokenizer)
        tok = Qwen3TTSTokenizer.from_pretrained(tok_dir, device_map="cuda:0")
        todo_items = sorted(todo_by_hash.items(), key=lambda kv: kv[1][1])
        with cache_path.open("a", encoding="utf-8") as cf:
            for i in range(0, len(todo_items), args.batch):
                chunk = todo_items[i:i + args.batch]
                paths = [ap_str for _, (ap_str, _) in chunk]
                enc = tok.encode(paths)
                for (h, (ap_str, dur)), codes_t in zip(chunk, enc.audio_codes):
                    codes = codes_t.cpu().tolist()
                    expected = dur * CODEC_HZ
                    if abs(len(codes) - expected) > 3.5 or len(codes[0]) != 16:
                        raise SystemExit(f"{ap_str}: got {len(codes)}x{len(codes[0])} frames for {dur:.2f}s")
                    cache[h] = codes
                    cf.write(json.dumps({
                        "sha256": h,
                        "codec_id": args.tokenizer,
                        "n_frames": len(codes),
                        "audio_codes": codes,
                    }) + "\n")
                if (i // args.batch) % 25 == 0:
                    cf.flush()
                    print(f"[codes] encoded {min(i + args.batch, len(todo_items))}/{len(todo_items)}", flush=True)
            cf.flush()

    # Always write fresh metadata from input rows + cached audio_codes (zero stale metadata possible)
    with out_path.open("w", encoding="utf-8") as out_f:
        for r in rows:
            h = hashes[r["audio"]]
            out_row = {**r, "audio_sha256": h, "audio_codes": cache[h]}
            out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[codes] wrote {out_path} ({len(rows)} rows, {mb:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
