import json
import os
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


def extract_env_meta(env_dict, speaker_names):
    if not isinstance(env_dict, dict):
        return None, None, "", ""
    data = env_dict.get("data")
    if not isinstance(data, list):
        return None, None, "", ""
    msgwin_face = None
    char_face = None
    stage_file = ""
    active_lse = ""
    for item in data:
        if not (isinstance(item, list) and len(item) >= 3 and isinstance(item[2], dict)):
            continue
        kind, cls_or_name, obj = item[0], item[1], item[2]
        if kind == "stage" and isinstance(obj.get("redraw"), dict):
            im = obj["redraw"].get("imageFile") or {}
            if isinstance(im, dict) and im.get("file"):
                stage_file = str(im["file"])
        elif cls_or_name == "loopse":
            rep = obj.get("replay") or {}
            if isinstance(rep, dict) and rep.get("state") == 1 and rep.get("filename"):
                active_lse = str(rep["filename"])
        img = (obj.get("redraw") or {}).get("imageFile") or {}
        if not isinstance(img, dict):
            continue
        opts = img.get("options") or {}
        face_val = opts.get("face")
        file_val = img.get("file")
        if kind == "face" and cls_or_name == "msgwin" and face_val is not None:
            msgwin_face = {"file": file_val, "face": str(face_val), "pose": str(opts.get("pose", "")), "dress": str(opts.get("dress", ""))}
        elif cls_or_name == "character" and kind in speaker_names and face_val is not None:
            char_face = {"file": file_val, "face": str(face_val), "pose": str(opts.get("pose", "")), "dress": str(opts.get("dress", ""))}
    return msgwin_face, char_face, stage_file, active_lse


def extract_face_from_env(env_dict, speaker_names):
    m, c, _, _ = extract_env_meta(env_dict, speaker_names)
    return m, c


def parse_ks_scripts(scripts_dir: Path, prefix: str, speaker_names: list[str]):
    entries = {}
    scene_stats = []
    voice_types = Counter()
    face_counter = Counter()
    all_scene_files = sorted(scripts_dir.glob("*.ks.json"))
    pref_re = re.compile(rf"^{re.escape(prefix)}\d", re.IGNORECASE)

    for sf_path in all_scene_files:
        try:
            doc = json.loads(sf_path.read_text(encoding="utf-8"))
        except Exception as e:
            scene_stats.append({"scene": sf_path.name, "error": str(e)})
            continue

        sc_count = 0
        sc_with_face = 0
        sc_ids = []
        for scene in doc.get("scenes") or []:
            texts = scene.get("texts") or []
            for row in texts:
                if not isinstance(row, list):
                    continue
                voice_list = None
                lang_list = None
                env_dict = None
                for el in row:
                    if isinstance(el, list) and el and isinstance(el[0], dict) and "voice" in el[0]:
                        voice_list = el
                    elif isinstance(el, list) and el and isinstance(el[0], list) and len(el[0]) >= 2 and isinstance(el[0][1], str):
                        lang_list = el
                    elif isinstance(el, dict) and "data" in el:
                        env_dict = el
                if not voice_list:
                    continue
                for v in voice_list:
                    vid = v.get("voice")
                    if not isinstance(vid, str) or not pref_re.match(vid):
                        continue
                    vid_l = vid.lower()
                    vtype = v.get("type")
                    voice_types[str(vtype)] += 1
                    jp_raw = lang_list[0][1] if (lang_list and len(lang_list) > 0 and len(lang_list[0]) > 1) else ""
                    jp_ruby = lang_list[0][3] if (lang_list and len(lang_list) > 0 and len(lang_list[0]) > 3 and isinstance(lang_list[0][3], str)) else ""
                    jp_clean = lang_list[0][4] if (lang_list and len(lang_list) > 0 and len(lang_list[0]) > 4 and isinstance(lang_list[0][4], str)) else ""
                    en_text = lang_list[1][1] if (lang_list and len(lang_list) > 1 and len(lang_list[1]) > 1) else ""
                    zh_text = lang_list[2][1] if (lang_list and len(lang_list) > 2 and len(lang_list[2]) > 1) else ""
                    mface, cface, stage_file, active_lse = extract_env_meta(env_dict, speaker_names)
                    face = mface or cface
                    if face:
                        sc_with_face += 1
                        face_counter[face["face"]] += 1
                    sc_count += 1
                    sc_ids.append(vid_l)
                    entries[vid_l] = {
                        "voice_id": vid_l,
                        "scene": sf_path.name,
                        "speaker": v.get("name", ""),
                        "type": vtype,
                        "jp_raw": jp_raw,
                        "jp_ruby": jp_ruby,
                        "jp_clean": jp_clean,
                        "zh": zh_text,
                        "en": en_text,
                        "face": face["face"] if face else None,
                        "face_src": "msgwin" if mface else ("char" if cface else None),
                        "stage": stage_file,
                        "active_lse": active_lse,
                    }
        if sc_count > 0:
            scene_stats.append({
                "scene": sf_path.name,
                "lines": sc_count,
                "with_face": sc_with_face,
                "voice_ids": sc_ids,
            })

    return {
        "total_script_files": len(all_scene_files),
        "scenes_with_char": len(scene_stats),
        "entries": entries,
        "scene_stats": scene_stats,
        "voice_types": dict(voice_types),
        "top_faces": face_counter.most_common(20),
        "total_with_face": sum(face_counter.values()),
    }


def norm_jp(s: str) -> str:
    s = re.sub(r"\[[^\]]*\]", "", s or "")
    s = re.sub(r"[「」『』（）()\s　…・、。！？!?―—\-~♪♥♡]", "", s)
    return s.strip()


def effective_bandwidth_hz(audio: np.ndarray, sr: int) -> float:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < 2048:
        return 0.0
    n_fft = 4096
    hop = 2048
    frames = []
    win = np.hanning(n_fft)
    for start in range(0, len(audio) - n_fft, hop):
        seg = audio[start:start + n_fft]
        if np.sqrt(np.mean(seg ** 2)) < 0.005:
            continue
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        frames.append(spec)
    if not frames:
        return 0.0
    psd = np.median(np.stack(frames, axis=0), axis=0)
    psd_db = 10.0 * np.log10(psd + 1e-12)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    peak_db = np.max(psd_db[(freqs >= 150) & (freqs <= 4000)])
    # highest frequency where smoothed PSD stays above peak - 45 dB
    kernel = np.ones(15) / 15.0
    smooth_db = np.convolve(psd_db, kernel, mode="same")
    above = freqs[smooth_db >= peak_db - 45.0]
    return float(above[-1]) if len(above) else 0.0


def ffprobe_info(path: Path) -> dict:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name,sample_rate,channels,bit_rate:format=duration,bit_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True
    )
    if p.returncode != 0:
        return {"error": p.stderr.strip()}
    j = json.loads(p.stdout)
    st = (j.get("streams") or [{}])[0]
    fm = j.get("format") or {}
    return {
        "codec": st.get("codec_name"),
        "sample_rate": int(st["sample_rate"]) if st.get("sample_rate") else None,
        "channels": st.get("channels"),
        "bit_rate": int(st.get("bit_rate") or fm.get("bit_rate") or 0),
        "duration": float(fm.get("duration") or 0.0),
    }


def audit_game(cfg: dict) -> dict:
    zip_path = Path(cfg["hf_zip"])
    extract_dir = Path(cfg["extract_dir"])
    extract_dir.mkdir(parents=True, exist_ok=True)
    prefix = cfg["prefix"].lower()

    folder_counts = Counter()
    exts = Counter()
    target_members = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            top = parts[0].lower() if len(parts) > 1 else "(root)"
            ext = Path(info.filename).suffix.lower()
            folder_counts[top] += 1
            exts[ext] += 1
            if top == prefix:
                target_members.append(info)
        # Extract target folder if not already extracted
        existing_ogg = list(extract_dir.glob("*.ogg")) + list(extract_dir.glob("*.wav"))
        if len(existing_ogg) < sum(1 for m in target_members if m.filename.endswith((".ogg", ".wav"))):
            for m in target_members:
                out_f = extract_dir / Path(m.filename).name
                if not out_f.exists():
                    out_f.write_bytes(zf.read(m))

    ogg_files = {p.stem.lower(): p for p in extract_dir.iterdir() if p.suffix.lower() in (".ogg", ".wav", ".flac")}
    lab_files = {p.stem.lower(): p for p in extract_dir.iterdir() if p.suffix.lower() == ".lab"}

    # Parse .ks.json scripts
    ks = parse_ks_scripts(Path(cfg["scripts_dir"]), prefix, cfg["speaker_names"])
    ks_ids = set(ks["entries"].keys())
    ogg_ids = set(ogg_files.keys())
    lab_ids = set(lab_files.keys())

    # Compare against scripts_json/<prefix>.json
    sj_path = Path(cfg["scripts_json"])
    sj_ids = set()
    if sj_path.exists():
        sj_data = json.loads(sj_path.read_text(encoding="utf-8"))
        sj_ids = {str(r.get("File", "")).lower() for r in sj_data if r.get("File")}

    # Per-scene coverage breakdown
    missing_by_scene = []
    full_scenes = 0
    partial_scenes = 0
    zero_scenes = 0
    for sc in ks["scene_stats"]:
        if "error" in sc:
            continue
        ids = sc["voice_ids"]
        have = sum(1 for i in ids if i in ogg_ids)
        miss = len(ids) - have
        if miss == 0:
            full_scenes += 1
        elif have == 0:
            zero_scenes += 1
        else:
            partial_scenes += 1
        if miss > 0:
            missing_by_scene.append({
                "scene": sc["scene"],
                "total": len(ids),
                "have": have,
                "missing": miss,
            })

    # Audio scan across ALL extracted audio files
    durations = []
    sr_counter = Counter()
    ch_counter = Counter()
    broken_files = []
    for vid, path in sorted(ogg_files.items()):
        try:
            info = sf.info(str(path))
            durations.append(info.duration)
            sr_counter[info.samplerate] += 1
            ch_counter[info.channels] += 1
        except Exception as e:
            broken_files.append({"id": vid, "err": str(e)})

    durs = np.array(durations, dtype=np.float64) if durations else np.array([0.0])
    dur_buckets = {
        "<1.0s": int(np.sum(durs < 1.0)),
        "1.0-1.5s": int(np.sum((durs >= 1.0) & (durs < 1.5))),
        "1.5-12.0s": int(np.sum((durs >= 1.5) & (durs <= 12.0))),
        ">12.0s": int(np.sum(durs > 12.0)),
    }

    # Stratified sample for bandwidth + ffprobe + text match + spot check
    rng = random.Random(42)
    matched_ids = sorted(ogg_ids & ks_ids)
    sample_ids = rng.sample(matched_ids, min(40, len(matched_ids))) if matched_ids else []
    bws = []
    peaks = []
    rms_dbs = []
    clip_count = 0
    for vid in sample_ids:
        y, sr = sf.read(str(ogg_files[vid]), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        bws.append(effective_bandwidth_hz(y, sr))
        pk = float(np.max(np.abs(y))) if len(y) else 0.0
        peaks.append(pk)
        if np.sum(np.abs(y) >= 0.999) >= 3:
            clip_count += 1
        rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 1e-9
        rms_dbs.append(20.0 * np.log10(max(rms, 1e-9)))

    probes = [ffprobe_info(ogg_files[vid]) for vid in sample_ids[:8]]

    # Check .lab vs .ks.json text match on all matched IDs that have .lab
    exact_match = 0
    norm_match = 0
    mismatch_examples = []
    both_lab_ks = sorted(lab_ids & ks_ids)
    for vid in both_lab_ks:
        lab_t = lab_files[vid].read_text(encoding="utf-8", errors="replace").strip()
        ks_t = ks["entries"][vid]["jp_raw"]
        ks_c = ks["entries"][vid]["jp_clean"] or ks_t
        if lab_t == ks_t or lab_t == ks_c:
            exact_match += 1
            norm_match += 1
        elif norm_jp(lab_t) == norm_jp(ks_t) or norm_jp(lab_t) == norm_jp(ks_c):
            norm_match += 1
        else:
            if len(mismatch_examples) < 5:
                mismatch_examples.append({"id": vid, "lab": lab_t[:60], "ks_raw": ks_t[:60]})

    # Spot check 6 clips
    spot_checks = []
    for vid in sample_ids[:6]:
        ent = ks["entries"][vid]
        lab_t = lab_files[vid].read_text(encoding="utf-8", errors="replace").strip() if vid in lab_files else None
        info = sf.info(str(ogg_files[vid]))
        spot_checks.append({
            "id": vid,
            "scene": ent["scene"],
            "speaker": ent["speaker"],
            "face": ent["face"],
            "type": ent["type"],
            "dur": round(info.duration, 2),
            "sr": info.samplerate,
            "lab": lab_t,
            "ks_raw": ent["jp_raw"],
            "zh": ent["zh"],
        })

    # Extra files in ZIP not in ks.json
    extra_in_zip = sorted(ogg_ids - ks_ids)
    missing_from_zip = sorted(ks_ids - ogg_ids)

    return {
        "id": cfg["id"],
        "game_name": cfg["game_name"],
        "char_name": cfg["char_name"],
        "hf_url": cfg["hf_url"],
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 1),
        "zip_top_folders_count": len(folder_counts),
        "zip_top_10_folders": folder_counts.most_common(10),
        "zip_extensions": dict(exts),
        "extracted_audio_count": len(ogg_files),
        "extracted_lab_count": len(lab_files),
        "broken_audio_count": len(broken_files),
        "scripts_total_files": ks["total_script_files"],
        "scripts_scenes_with_char": ks["scenes_with_char"],
        "scripts_char_lines": len(ks_ids),
        "scripts_json_lines": len(sj_ids),
        "matched_audio_and_script": len(ogg_ids & ks_ids),
        "script_coverage_pct": round(100.0 * len(ogg_ids & ks_ids) / max(1, len(ks_ids)), 2),
        "missing_from_zip_count": len(missing_from_zip),
        "missing_from_zip_sample": missing_from_zip[:15],
        "extra_in_zip_not_in_script_count": len(extra_in_zip),
        "extra_in_zip_sample": extra_in_zip[:15],
        "scene_coverage_summary": {
            "full_100pct": full_scenes,
            "partial": partial_scenes,
            "zero_0pct": zero_scenes,
            "scenes_with_missing_top25": sorted(missing_by_scene, key=lambda x: -x["missing"])[:25],
        },
        "voice_types_in_script": ks["voice_types"],
        "face_coverage_pct": round(100.0 * ks["total_with_face"] / max(1, len(ks_ids)), 2),
        "top_15_faces": ks["top_faces"][:15],
        "audio_stats": {
            "total_hours": round(float(np.sum(durs)) / 3600.0, 2),
            "total_minutes": round(float(np.sum(durs)) / 60.0, 1),
            "median_dur_s": round(float(np.median(durs)), 2),
            "p95_dur_s": round(float(np.percentile(durs, 95)), 2),
            "max_dur_s": round(float(np.max(durs)), 2),
            "dur_buckets": dur_buckets,
            "sample_rates": dict(sr_counter),
            "channels": dict(ch_counter),
            "codec_probes": probes[:3],
            "effective_bw_median_hz": round(float(np.median(bws)), 0) if bws else 0,
            "effective_bw_p10_hz": round(float(np.percentile(bws, 10)), 0) if bws else 0,
            "rms_db_median": round(float(np.median(rms_dbs)), 1) if rms_dbs else 0,
            "sample_clipping_clips": clip_count,
        },
        "lab_vs_ks_match": {
            "compared": len(both_lab_ks),
            "exact_pct": round(100.0 * exact_match / max(1, len(both_lab_ks)), 2),
            "norm_pct": round(100.0 * norm_match / max(1, len(both_lab_ks)), 2),
            "mismatch_examples": mismatch_examples,
        },
        "spot_checks": spot_checks,
    }


def main():
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    results = [audit_game(g) for g in cfg["games"]]
    out_path = Path(cfg["work_dir"]) / "work" / "audit_sources.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
