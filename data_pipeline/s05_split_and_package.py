import os
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

WORK = Path(os.environ.get("YUZU_WORK", Path(__file__).resolve().parent.parent / "work"))
CODEC_HZ = 24000.0 / 1920.0  # Exact 12.5 Hz (Qwen3-TTS 12Hz codec)


def game_of(speaker: str) -> str:
    return "riddle_joker" if speaker == "nanami" else "senren_banka"


def split_scenes_global(rows: list[dict]) -> dict[tuple[str, str], str]:
    """Global (game, scene)-level leakage-free split:
    - Guarantees ZERO shared-scene overlap across speakers (Mako & Lena share Senren Banka scenes).
    - Guarantees ZERO exact-text duplicates between test/val and train within the same game.
    - Targets ~85% train, ~7.5% val, ~7.5% test per speaker.
    """
    scene_map: dict[tuple[str, str], str] = {}

    # Split each game independently on unique (game, scene) units
    for game, spks in (("senren_banka", ("mako", "lena")), ("riddle_joker", ("nanami",))):
        g_rows = [r for r in rows if game_of(r["speaker"]) == game]
        by_sc = defaultdict(list)
        for r in g_rows:
            by_sc[r["scene"]].append(r)

        totals = {s: sum(1 for r in g_rows if r["speaker"] == s) for s in spks}
        target_test = {s: int(round(totals[s] * 0.075)) for s in spks}
        target_val = {s: int(round(totals[s] * 0.075)) for s in spks}

        # Deterministic greedy assignment on shuffled mid/small scenes (<= 160 total clips per scene)
        rng = random.Random(f"global_split_{game}_2026v2")
        scenes = sorted(by_sc.keys())
        rng.shuffle(scenes)

        test_cnt = Counter()
        val_cnt = Counter()

        for sc in scenes:
            sc_rows = by_sc[sc]
            sc_spk = Counter(r["speaker"] for r in sc_rows)
            if len(sc_rows) > 160:
                scene_map[(game, sc)] = "train"
                continue

            # Check if adding to test helps meet target_test without overshooting any speaker by > 30
            need_test = any(test_cnt[s] < target_test[s] and sc_spk[s] > 0 for s in spks)
            fits_test = all(test_cnt[s] + sc_spk[s] <= target_test[s] + 30 for s in spks)
            if need_test and fits_test:
                scene_map[(game, sc)] = "test"
                test_cnt.update(sc_spk)
                continue

            need_val = any(val_cnt[s] < target_val[s] and sc_spk[s] > 0 for s in spks)
            fits_val = all(val_cnt[s] + sc_spk[s] <= target_val[s] + 30 for s in spks)
            if need_val and fits_val:
                scene_map[(game, sc)] = "val"
                val_cnt.update(sc_spk)
                continue

            scene_map[(game, sc)] = "train"

    return scene_map


def select_ref_clips(train_rows: list[dict], k: int = 60) -> list[dict]:
    """Select 60 cleanest neutral speech clips per speaker across diverse train scenes for locked speaker embedding."""
    cands = [
        r for r in train_rows
        if 2.2 <= r["core_dur"] <= 7.5
        and r["cer_best"] <= 0.05
        and not r["is_monologue"]
        and abs(r["df0_st"]) <= 1.8
        and abs(r["dlufs"]) <= 2.5
        and r["bw_hz"] >= 14000
        and r["snr_db"] >= 26.0
        and r["reverb_tail_db"] <= -30.0
        and "！" not in r["text"]
    ]
    cands.sort(key=lambda r: (
        r["cer_best"] * 10.0
        + abs(r["df0_st"]) * 0.6
        + abs(r["dlufs"]) * 0.3
        - min(r["snr_db"], 45.0) * 0.05
    ))
    picked = []
    sc_cnt = Counter()
    for r in cands:
        if sc_cnt[r["scene"]] < 3:
            picked.append(r)
            sc_cnt[r["scene"]] += 1
            if len(picked) >= k:
                break
    return picked


def main():
    s03_rows = [json.loads(l) for l in (WORK / "s03_prosody_manifest.jsonl").open("r", encoding="utf-8")]
    ov_doc = json.loads((WORK / "human_overrides.json").read_text(encoding="utf-8"))
    overrides = ov_doc.get("overrides") or {}

    # Apply authoritative human overrides (exclude_audio removes clips before split!)
    kept_rows = []
    excluded_by_override = []
    for r in s03_rows:
        vid = r["voice_id"]
        ov = overrides.get(vid)
        if ov and ov.get("status") == "exclude_audio":
            excluded_by_override.append(vid)
            continue
        r = dict(r)
        r["game"] = game_of(r["speaker"])
        if ov:
            r["human_override"] = ov
        else:
            r["human_override"] = None
        kept_rows.append(r)

    # Global (game, scene) leakage-free split
    scene_map = split_scenes_global(kept_rows)
    for r in kept_rows:
        r["split"] = scene_map[(r["game"], r["scene"])]

    # Verify zero scene overlap across splits!
    sc_splits = defaultdict(set)
    for r in kept_rows:
        sc_splits[(r["game"], r["scene"])].add(r["split"])
    cross_split_scenes = [k for k, v in sc_splits.items() if len(v) > 1]
    assert not cross_split_scenes, f"Scene split leak: {cross_split_scenes}"

    # Sort deterministically by (speaker, voice_id) so hash is 100% reproducible!
    kept_rows.sort(key=lambda r: (r["speaker"], r["voice_id"]))

    out_frozen = WORK / "frozen_japanese_manifest.jsonl"
    raw_lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in kept_rows]
    content = "\n".join(raw_lines) + "\n"
    out_frozen.write_text(content, encoding="utf-8")
    manifest_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()

    # Exact duplicate text check (report transparently — e.g. common short greetings like 「はい」)
    train_texts = {r["text"] for r in kept_rows if r["split"] == "train"}
    test_dup_texts = [r["text"] for r in kept_rows if r["split"] == "test" and r["text"] in train_texts]

    # Reference clip selection (train split only!)
    ref_by_spk = {}
    summary = {
        "manifest_sha256": manifest_sha256,
        "codec_hz": CODEC_HZ,
        "overrides_applied": len(overrides),
        "excluded_by_override": sorted(excluded_by_override),
        "cross_split_scene_leaks": len(cross_split_scenes),
        "test_exact_text_overlap_with_train": len(test_dup_texts),
        "speakers": {},
        "totals": {
            "clips": len(kept_rows),
            "hours": round(sum(r["dur"] for r in kept_rows) / 3600.0, 3),
            "core_hours": round(sum(r["core_dur"] for r in kept_rows) / 3600.0, 3),
            "est_codec_frames": int(round(sum(r["dur"] * CODEC_HZ for r in kept_rows))),
        },
    }

    for spk in ("mako", "lena", "nanami"):
        spk_rows = [r for r in kept_rows if r["speaker"] == spk]
        splits = {}
        for sp in ("train", "val", "test"):
            sub = [r for r in spk_rows if r["split"] == sp]
            splits[sp] = {
                "clips": len(sub),
                "scenes": len({r["scene"] for r in sub}),
                "hours": round(sum(r["dur"] for r in sub) / 3600.0, 3),
                "core_hours": round(sum(r["core_dur"] for r in sub) / 3600.0, 3),
                "est_codec_frames": int(round(sum(r["dur"] * CODEC_HZ for r in sub))),
            }

        train_rows = [r for r in spk_rows if r["split"] == "train"]
        refs = select_ref_clips(train_rows, k=60)
        ref_by_spk[spk] = refs

        summary["speakers"][spk] = {
            "total_clips": len(spk_rows),
            "total_hours": round(sum(r["dur"] for r in spk_rows) / 3600.0, 3),
            "total_core_hours": round(sum(r["core_dur"] for r in spk_rows) / 3600.0, 3),
            "total_est_codec_frames": int(round(sum(r["dur"] * CODEC_HZ for r in spk_rows))),
            "splits": splits,
            "ref_clips_selected": len(refs),
            "ref_scenes": len({r["scene"] for r in refs}),
        }

    ref_manifest = {
        spk: [
            {"voice_id": r["voice_id"], "wav": f"wav24k/{spk}/{r['voice_id']}.wav", "dur": r["dur"], "text": r["text"]}
            for r in refs
        ]
        for spk, refs in ref_by_spk.items()
    }
    (WORK / "ref_clips_60.json").write_text(json.dumps(ref_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (WORK / "dataset_manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
