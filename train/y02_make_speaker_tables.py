"""Compute locked speaker embeddings using Qwen3-TTS-12Hz-1.7B-Base speaker_encoder.

Produces:
  1. speaker_table.pt: {"names": ["mako", "lena", "nanami"], "table": [3, 2048] fp32, "refs": ...}
     (exact order guaranteed -> codec rows 3020, 3021, 3022)
  2. aux_speaker_table.pt: {"names": [...], "table": [N_aux, 2048] fp32}
     (training-only native ZH/EN replay speakers, never exported into checkpoints)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sft as T

TARGET_ORDER = ["mako", "lena", "nanami"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="Pod workspace root containing wav24k/ and ref_clips_60.json")
    ap.add_argument("--base_model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--aux_json", default="", help="Optional aux_speakers.json from p05_replay.py")
    ap.add_argument("--out_target", required=True)
    ap.add_argument("--out_aux", default="")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    work = Path(args.work)
    refs_doc = json.loads((work / "ref_clips_60.json").read_text(encoding="utf-8"))
    for spk in TARGET_ORDER:
        if spk not in refs_doc or len(refs_doc[spk]) < 20:
            raise SystemExit(f"ref_clips_60.json missing/insufficient clips for {spk}")

    base_dir = snapshot_download(args.base_model)
    wrapper = Qwen3TTSModel.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model = wrapper.model
    model.speaker_encoder.eval()

    target_vecs = []
    refs_resolved = {}
    for spk in TARGET_ORDER:
        paths = [work / item["wav"] for item in refs_doc[spk]]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{spk}: {len(missing)} ref wavs missing, e.g. {missing[0]}")
        vec = T.speaker_embedding(model, spk, paths, "cuda:0", torch.bfloat16).float().cpu()
        target_vecs.append(vec)
        refs_resolved[spk] = [str(p) for p in paths]

    target_table = torch.cat(target_vecs, dim=0)
    out_t = Path(args.out_target)
    out_t.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"names": TARGET_ORDER, "table": target_table, "refs": refs_resolved}, out_t)

    # Diagnostic pairwise cosine similarity between the 3 target heroines
    u = torch.nn.functional.normalize(target_table, dim=-1)
    cos = (u @ u.T).tolist()
    print(f"[speaker_table] saved {out_t} names={TARGET_ORDER} shape={tuple(target_table.shape)}")
    for i, a in enumerate(TARGET_ORDER):
        row_s = "  ".join(f"{b}:{cos[i][j]:.3f}" for j, b in enumerate(TARGET_ORDER))
        print(f"  cos({a:6s}): {row_s}")

    if args.aux_json and args.out_aux and Path(args.aux_json).exists():
        aux_map = json.loads(Path(args.aux_json).read_text(encoding="utf-8"))
        aux_names = sorted(k.lower() for k in aux_map.keys())
        if set(aux_names) & set(TARGET_ORDER):
            raise SystemExit(f"aux speaker name collision with target speakers!")
        aux_vecs = []
        for n in aux_names:
            orig_k = next(k for k in aux_map if k.lower() == n)
            paths = [Path(p) for p in aux_map[orig_k]]
            vec = T.speaker_embedding(model, n, paths, "cuda:0", torch.bfloat16).float().cpu()
            aux_vecs.append(vec)
        aux_table = torch.cat(aux_vecs, dim=0)
        out_a = Path(args.out_aux)
        out_a.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"names": aux_names, "table": aux_table}, out_a)
        print(f"[aux_speaker_table] saved {out_a} n={len(aux_names)} shape={tuple(aux_table.shape)}")


if __name__ == "__main__":
    main()
