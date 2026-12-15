"""Assemble single-variable paired manifests for Arm C1 vs Arm C1+Emo.

Input (inside --work):
  - frozen_japanese_manifest.jsonl (7,257 clean JA clips, global game+scene split)
  - emo_instruct_train_v2.json (397 strict Stage-2 + human-verified JA emotion instructions)
  - replay/replay_rows.jsonl (native AISHELL-3 ZH + LibriTTS-R EN from p05_replay.py)
  - r_replay/r_rows.jsonl (preset multilingual instruct replay R set)
  - pseudo_zh/pseudo_zh_rows.jsonl (Base-generated gated self-voice Mandarin)

Outputs (inside <work>/manifests/):
  - arm_c1_train_rows.jsonl      (heroines have instruct="" ONLY; R set keeps preset instructs)
  - arm_c1_emo_train_rows.jsonl  (EXACT same rows & audio, ONLY difference = 397 heroine rows get JA instruct!)
  - val_rows.jsonl               (clean JA val split + replay val split)
  - assembly_report.json         (full counts, hours, share breakdown by speaker/language/source)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    work = Path(args.work)

    ja_rows = read_jsonl(work / "frozen_japanese_manifest.jsonl")
    emo_doc = json.loads((work / "emo_instruct_train_v2.json").read_text(encoding="utf-8"))
    emo_map = emo_doc["assignments"]

    replay_rows = read_jsonl(work / "replay" / "replay_rows.jsonl")
    r_rows = read_jsonl(work / "r_replay" / "r_rows.jsonl")
    pseudo_rows = read_jsonl(work / "pseudo_zh" / "pseudo_zh_rows.jsonl")

    c1_train, emo_train, val_rows = [], [], []

    # 1. Target heroines (Japanese)
    for r in ja_rows:
        wav_path = str(work / "wav24k" / r["speaker"] / f"{r['voice_id']}.wav")
        base_row = {
            "id": r["voice_id"],
            "audio": wav_path,
            "text": r["text"],
            "language": "japanese",
            "speaker": r["speaker"],
            "instruct": "",
            "dur": r["dur"],
            "source": "target_ja",
        }
        if r["split"] == "train":
            c1_train.append(base_row)
            emo_a = emo_map.get(r["voice_id"])
            if emo_a:
                emo_train.append({**base_row, "instruct": emo_a["instruct"], "emo_label": emo_a["label"]})
            else:
                emo_train.append(base_row)
        elif r["split"] == "val":
            val_rows.append(base_row)

    # 2. Native ZH/EN replay (aux speakers)
    for r in replay_rows:
        row = {
            "id": r["id"],
            "audio": r["audio"],
            "text": r["text"],
            "language": r["language"],
            "speaker": r["speaker"].lower(),
            "instruct": "",
            "dur": r["dur"],
            "source": f"native_replay_{r['language']}",
        }
        if r.get("split", "train") == "val":
            val_rows.append(row)
        else:
            c1_train.append(row)
            emo_train.append(row)

    # 3. Preset multilingual instruct replay (R set — vivian/serena/ono_anna/ryan)
    for r in r_rows:
        row = {
            "id": r["id"],
            "audio": r["audio"],
            "text": r["text"],
            "language": r["language"],
            "speaker": r["speaker"].lower(),
            "instruct": r.get("instruct", ""),
            "dur": r["dur"],
            "source": f"preset_r_{r['language']}",
        }
        c1_train.append(row)
        emo_train.append(row)

    # 4. Self-voice gated pseudo-ZH (heroines speaking native Mandarin, no instruct)
    for r in pseudo_rows:
        row = {
            "id": r["id"],
            "audio": r["audio"],
            "text": r["text"],
            "language": "chinese",
            "speaker": r["speaker"].lower(),
            "instruct": "",
            "dur": r["dur"],
            "source": "pseudo_zh_base",
        }
        c1_train.append(row)
        emo_train.append(row)

    # Assert exact 1-to-1 row pairing between Arm C1 and Arm C1+Emo!
    assert len(c1_train) == len(emo_train)
    diff_cnt = 0
    for a, b in zip(c1_train, emo_train):
        assert a["id"] == b["id"] and a["audio"] == b["audio"] and a["text"] == b["text"] and a["speaker"] == b["speaker"]
        if a["instruct"] != b["instruct"]:
            diff_cnt += 1

    out_dir = work / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("arm_c1_train_rows.jsonl", c1_train),
        ("arm_c1_emo_train_rows.jsonl", emo_train),
        ("val_rows.jsonl", val_rows),
    ]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summarize(rows):
        tot_h = sum(r["dur"] for r in rows) / 3600.0
        by_src = Counter()
        hrs_src = Counter()
        by_lang = Counter()
        ins_cnt = 0
        for r in rows:
            by_src[r["source"]] += 1
            hrs_src[r["source"]] += r["dur"] / 3600.0
            by_lang[r["language"]] += 1
            if r.get("instruct"):
                ins_cnt += 1
        return {
            "clips": len(rows),
            "hours": round(tot_h, 3),
            "with_instruct": ins_cnt,
            "by_language": dict(by_lang),
            "by_source": {k: {"clips": by_src[k], "hours": round(hrs_src[k], 3), "pct_clips": round(100 * by_src[k] / max(1, len(rows)), 2)} for k in sorted(by_src)},
        }

    rep = {
        "single_variable_diff_rows": diff_cnt,
        "arm_c1_train": summarize(c1_train),
        "arm_c1_emo_train": summarize(emo_train),
        "val": summarize(val_rows),
    }
    (out_dir / "assembly_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
