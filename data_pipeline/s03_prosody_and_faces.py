import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

WORK = Path(os.environ.get("YUZU_WORK", Path(__file__).resolve().parent.parent / "work"))


def extract_f0_rate(args):
    vid, wav_path, lex_len = args
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # Trim the known 0.12s lead and 0.25s tail padding
    y_core = y[int(0.12 * sr): max(int(0.12 * sr) + 1, len(y) - int(0.25 * sr))]
    core_dur = len(y_core) / sr
    # Fast pitch via librosa.yin (20x faster than pyin, accurate enough for median F0)
    f0 = librosa.yin(y_core, fmin=110.0, fmax=750.0, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y_core, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    rms_db = 20.0 * np.log10(rms + 1e-9)
    voiced = (rms_db > np.percentile(rms_db, 45)) & (f0 > 120.0) & (f0 < 700.0)
    vf0 = f0[voiced]
    if len(vf0) >= 5:
        f0_med = float(np.median(vf0))
        f0_iqr_st = float(12.0 * np.log2(np.percentile(vf0, 75) / max(1.0, np.percentile(vf0, 25))))
    else:
        f0_med = 0.0
        f0_iqr_st = 0.0
    rate = lex_len / max(0.3, core_dur)
    return {
        "vid": vid,
        "core_dur": round(core_dur, 3),
        "f0_med": round(f0_med, 1),
        "f0_iqr_st": round(f0_iqr_st, 2),
        "rate": round(rate, 2),
    }


def main():
    rows = [json.loads(l) for l in (WORK / "s02_verified_manifest.jsonl").open("r", encoding="utf-8")]
    kept = [r for r in rows if r["final_keep"]]

    tasks = [(r["voice_id"], r["wav"], r["lex_len"]) for r in kept]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        pros = list(ex.map(extract_f0_rate, tasks, chunksize=64))
    pros_by_id = {p["vid"]: p for p in pros}

    # Speaker baselines
    spk_f0 = defaultdict(list)
    spk_lufs = defaultdict(list)
    spk_rate = defaultdict(list)
    for r in kept:
        p = pros_by_id[r["voice_id"]]
        if p["f0_med"] > 0:
            spk_f0[r["speaker"]].append(p["f0_med"])
        spk_lufs[r["speaker"]].append(r["lufs_raw"])
        spk_rate[r["speaker"]].append(p["rate"])

    spk_base = {
        spk: {
            "f0_med": float(np.median(spk_f0[spk])),
            "lufs_med": float(np.median(spk_lufs[spk])),
            "rate_med": float(np.median(spk_rate[spk])),
        }
        for spk in ("mako", "lena", "nanami")
    }

    # Aggregate by (speaker, face)
    by_spk_face = defaultdict(list)
    for r in kept:
        p = pros_by_id[r["voice_id"]]
        r.update(p)
        b = spk_base[r["speaker"]]
        r["df0_st"] = round(12.0 * math.log2(p["f0_med"] / b["f0_med"]), 2) if p["f0_med"] > 0 else 0.0
        r["dlufs"] = round(r["lufs_raw"] - b["lufs_med"], 2)
        if r.get("face"):
            by_spk_face[(r["speaker"], r["face"])].append(r)

    # Save enriched manifest
    with (WORK / "s03_prosody_manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    face_profiles = {}
    for spk in ("mako", "lena", "nanami"):
        items = []
        for (s, face), lst in by_spk_face.items():
            if s != spk or len(lst) < 20:
                continue
            scenes = len({x["scene"] for x in lst})
            df0s = [x["df0_st"] for x in lst if x["f0_med"] > 0]
            dlufss = [x["dlufs"] for x in lst]
            rates = [x["rate"] for x in lst]
            excl = sum("！" in x["text"] or "!" in x["text"] for x in lst) / len(lst)
            ques = sum("？" in x["text"] or "?" in x["text"] for x in lst) / len(lst)
            ellip = sum("……" in x["text"] for x in lst) / len(lst)
            # Pick 8 diverse samples from distinct scenes with length 10..45 chars
            good = [x for x in lst if 8 <= x["lex_len"] <= 48] or lst
            seen_sc = set()
            samples = []
            for x in good:
                if x["scene"] not in seen_sc:
                    seen_sc.add(x["scene"])
                    samples.append(f"{x['text']} ({x['zh'][:30]})")
                    if len(samples) >= 8:
                        break
            if len(samples) < 8:
                for x in good:
                    s_txt = f"{x['text']} ({x['zh'][:30]})"
                    if s_txt not in samples:
                        samples.append(s_txt)
                        if len(samples) >= 8:
                            break
            items.append({
                "face": face,
                "count": len(lst),
                "scenes": scenes,
                "df0_st_med": round(float(np.median(df0s)), 2) if df0s else 0.0,
                "dlufs_med": round(float(np.median(dlufss)), 2),
                "rate_med": round(float(np.median(rates)), 2),
                "excl_pct": round(100 * excl, 1),
                "ques_pct": round(100 * ques, 1),
                "ellip_pct": round(100 * ellip, 1),
                "samples": samples,
            })
        items.sort(key=lambda x: -x["count"])
        face_profiles[spk] = items

    out_path = WORK / "s03_face_profiles.json"
    out_path.write_text(json.dumps({"baselines": spk_base, "faces": face_profiles}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "baselines": {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in spk_base.items()},
        "face_counts_ge20": {k: len(v) for k, v in face_profiles.items()},
        "out": str(out_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
