"""Package the frozen Gate-1 artifacts + cloud/ scripts into a single clean archive for AutoDL upload.

Only packages the 7,257 wav files present in frozen_japanese_manifest.jsonl (excluding all dropped,
reverb, bleep, and ASR-failed clips), plus:
  - frozen_japanese_manifest.jsonl (SHA-256 verified)
  - dataset_manifest_summary.json
  - ref_clips_60.json
  - human_overrides.json
  - emo_instruct_train_v2.json
  - cloud/*.py and cloud/run_autodl_pipeline.sh
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

W = Path(os.environ.get("YUZU_ROOT", Path(__file__).resolve().parent.parent))
OUT_TAR = W / "work" / "yuzusoft_tts_autodl_bundle.tar"


def main() -> None:
    frozen_path = W / "work" / "frozen_japanese_manifest.jsonl"
    frozen_sha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    summary = json.loads((W / "work" / "dataset_manifest_summary.json").read_text(encoding="utf-8"))
    assert frozen_sha == summary["manifest_sha256"], (
        f"Manifest SHA mismatch! disk={frozen_sha} vs summary={summary['manifest_sha256']}"
    )

    rows = [json.loads(l) for l in frozen_path.open("r", encoding="utf-8") if l.strip()]

    meta_files = [
        (W / "work" / "frozen_japanese_manifest.jsonl", "frozen_japanese_manifest.jsonl"),
        (W / "work" / "dataset_manifest_summary.json", "dataset_manifest_summary.json"),
        (W / "work" / "ref_clips_60.json", "ref_clips_60.json"),
        (W / "work" / "human_overrides.json", "human_overrides.json"),
        (W / "work" / "emo_instruct_train_v2.json", "emo_instruct_train_v2.json"),
    ]
    cloud_files = sorted(
        [p for p in (W / "cloud").iterdir() if p.is_file() and p.suffix in (".py", ".sh") and p.name != "build_upload_bundle.py"]
    )

    # Use uncompressed .tar (PCM16 wav compresses poorly; .tar is instant to pack/unpack & streams cleanly over scp/rsync)
    with tarfile.open(OUT_TAR, "w") as tf:
        for src, arc in meta_files:
            tf.add(src, arcname=arc)
        for src in cloud_files:
            tf.add(src, arcname=f"cloud/{src.name}")
        for r in rows:
            rel = f"wav24k/{r['speaker']}/{r['voice_id']}.wav"
            tf.add(W / "work" / rel, arcname=rel)

    size_mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(json.dumps({
        "bundle": str(OUT_TAR),
        "size_mb": round(size_mb, 1),
        "wavs_packed": len(rows),
        "cloud_scripts": [p.name for p in cloud_files],
        "manifest_sha256": frozen_sha,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
