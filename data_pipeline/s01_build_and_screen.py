import json
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_sources as A

DUAL_SPEAKER_RE = re.compile(r"[」』]\s*(?:\\n|\n)\s*[「『]")
CENSOR_SYMBOL_RE = re.compile(r"[○●◯×✕※■□]")
RUBY_PAIR_RE = re.compile(r"\[([^\]]+)\]([^\s\[\]「」『』、。！？!?…・])")
KATAKANA_ONLY_RE = re.compile(r"^[\u30A0-\u30FFー・　\s]+$")
NON_LEX_RE = re.compile(r"[「」『』（）()\[\]\s　…・、。！？!?―—\-~～♪♥♡❤ッっ“”\"'.,;:]+")
MOAN_KISS_RE = re.compile(
    r"(?:ん+|あん|あっ|あぁ+|はぁ+|はっ|ふぁ+|ふっ|ひゃ|ひっ|くぅ|くっ|やっ|やぁ|いっ|ぁ+|ぅ+|ぉ+|ちゅ+|じゅる|じゅ+|れろ|ぺろ|ぷは|んぐ|んふ|んぅ|ンん|うぅ|あわ|ひゃわ)[っッぁぃぅぇぉー～…、。！？!?]*",
    re.IGNORECASE,
)


def clean_script_text(ent: dict) -> dict:
    raw = (ent.get("jp_raw") or "").strip()
    is_dual = bool(DUAL_SPEAKER_RE.search(raw))

    # Remove literal escaped \n and real newlines inside single bubble
    t = raw.replace("\\n", "").replace("\n", "")
    t = t.strip()

    is_monologue = False
    if (t.startswith("「（") and t.endswith("）」")) or (t.startswith("（") and t.endswith("）")):
        is_monologue = True
    # Strip outer Japanese dialogue brackets
    if t.startswith("「") and t.endswith("」"):
        t = t[1:-1]
    elif t.startswith("『") and t.endswith("』"):
        t = t[1:-1]
        is_monologue = True
    if t.startswith("（") and t.endswith("）"):
        t = t[1:-1]
        is_monologue = True

    # Build ASR reading version (expand ruby) and training version (keep kanji unless katakana gikun / special reading)
    def repl_train(m):
        rb = m.group(1).strip()
        ch = m.group(2)
        if KATAKANA_ONLY_RE.match(rb):
            return rb.replace("　", "").replace(" ", "")
        return ch

    def repl_asr(m):
        rb = m.group(1).strip().replace("　", "").replace(" ", "")
        return rb

    t_train = RUBY_PAIR_RE.sub(repl_train, t)
    t_asr = RUBY_PAIR_RE.sub(repl_asr, t)
    # Remove any stray remaining [...] tags
    t_train = re.sub(r"\[[^\]]*\]", "", t_train)
    t_asr = re.sub(r"\[[^\]]*\]", "", t_asr)

    # Clean redundant full-width space after punctuation, keep single space elsewhere if needed
    t_train = re.sub(r"([！？。、…♪])\u3000+", r"\1", t_train).replace("\u3000", " ").strip()
    t_asr = re.sub(r"([！？。、…♪])\u3000+", r"\1", t_asr).replace("\u3000", " ").strip()

    # Check lexical content & pure non-lexical moaning/kissing
    lex = NON_LEX_RE.sub("", t_train)
    rem_moan = NON_LEX_RE.sub("", MOAN_KISS_RE.sub("", t_train))
    is_empty = len(lex) == 0
    is_pure_nonlex = (not is_empty) and (len(rem_moan) <= 1 and len(lex) >= 2 and (1.0 - len(rem_moan) / len(lex)) >= 0.85)
    # Exception: genuine short Japanese words like いい / うん / はい / ああ / えっ shouldn't be killed if short real words
    if t_train.strip("！？。、…♪～っッ") in {"うん", "はい", "いいえ", "ええ", "ああ", "えっ", "あっ", "ん", "はいっ", "うんっ", "いや", "まあ"}:
        is_pure_nonlex = False

    return {
        "text": t_train,
        "text_asr": t_asr,
        "raw": raw,
        "lex_len": len(lex),
        "is_dual": is_dual,
        "is_censor_bleep": bool(CENSOR_SYMBOL_RE.search(t_train)),
        "is_monologue": is_monologue,
        "is_empty": is_empty,
        "is_pure_nonlex": is_pure_nonlex,
    }


def process_one_clip(args):
    vid, ogg_path_str, out_wav_str = args
    ogg_path = Path(ogg_path_str)
    out_wav = Path(out_wav_str)
    try:
        y, sr = sf.read(str(ogg_path), dtype="float32")
    except Exception as e:
        return {"vid": vid, "error": str(e)}

    if y.ndim > 1:
        y = y.mean(axis=1)
    raw_dur = len(y) / sr
    if len(y) < int(0.15 * sr):
        return {"vid": vid, "raw_dur": raw_dur, "error": "too_short_raw"}

    # Frame RMS (20ms window, 10ms hop) at native 48 kHz
    win = int(0.02 * sr)
    hop = int(0.01 * sr)
    n_frames = max(1, (len(y) - win) // hop + 1)
    rms_list = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        seg = y[s:s + win]
        rms_list[i] = np.sqrt(np.mean(seg * seg) + 1e-12)

    rms_db = 20.0 * np.log10(rms_list + 1e-12)
    peak_rms_db = float(np.percentile(rms_db, 95))
    noise_db = float(np.percentile(rms_db, 10))
    active_db = float(np.percentile(rms_db, 85))
    snr_db = active_db - noise_db

    # Spectral features on active frames (LTAS phone / muffled detector)
    active_thresh = max(-52.0, peak_rms_db - 28.0)
    active_idx = np.where(rms_db >= active_thresh)[0]
    if len(active_idx) == 0:
        return {"vid": vid, "raw_dur": raw_dur, "error": "silent"}

    # FFT on 4096-sample windows over active regions
    n_fft = 4096
    hann = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    specs = []
    # Sample up to 30 frames evenly across active_idx
    step = max(1, len(active_idx) // 30)
    for fi in active_idx[::step][:30]:
        center = fi * hop + win // 2
        st = max(0, min(len(y) - n_fft, center - n_fft // 2))
        if st + n_fft <= len(y):
            seg = y[st:st + n_fft]
            specs.append(np.abs(np.fft.rfft(seg * hann)) ** 2)

    if specs:
        psd = np.median(np.stack(specs, axis=0), axis=0)
        psd_db = 10.0 * np.log10(psd + 1e-12)
        e_lf = float(np.mean(psd[(freqs >= 80) & (freqs < 300)]))
        e_mid = float(np.mean(psd[(freqs >= 300) & (freqs < 3000)]))
        e_hf = float(np.mean(psd[(freqs >= 4000) & (freqs < 10000)]))
        e_vhf = float(np.mean(psd[(freqs >= 10000) & (freqs < 16000)]))
        hf_ratio_db = 10.0 * math.log10((e_hf + 1e-12) / (e_mid + 1e-12))
        vhf_ratio_db = 10.0 * math.log10((e_vhf + 1e-12) / (e_mid + 1e-12))
        lf_ratio_db = 10.0 * math.log10((e_lf + 1e-12) / (e_mid + 1e-12))
        # Effective bandwidth (-45 dB rolloff)
        pk_band = float(np.max(psd_db[(freqs >= 150) & (freqs <= 4000)]))
        smooth = np.convolve(psd_db, np.ones(15) / 15.0, mode="same")
        above = freqs[smooth >= pk_band - 45.0]
        bw_hz = float(above[-1]) if len(above) else 0.0
    else:
        hf_ratio_db = vhf_ratio_db = lf_ratio_db = 0.0
        bw_hz = 0.0

    # Narrowband synthetic sine-wave censor bleep detector (e.g. mak312_012: 1025Hz, purity 0.9998, zero pitch drift)
    bleep_frames = 0
    max_bleep_run = 0
    prev_pk = -999
    bf_fft = 2048
    bf_win = np.hanning(bf_fft).astype(np.float32)
    bf_freqs = np.fft.rfftfreq(bf_fft, d=1.0 / sr)
    bf_hop = int(0.02 * sr)
    tone_band = (bf_freqs >= 700.0) & (bf_freqs <= 2500.0)
    for pos in range(0, max(0, len(y) - bf_fft + 1), bf_hop):
        seg = y[pos:pos + bf_fft]
        if float(np.sqrt(np.mean(seg * seg))) < 0.04:
            bleep_frames = 0
            prev_pk = -999
            continue
        sp = np.abs(np.fft.rfft(seg * bf_win)) ** 2
        tot = float(np.sum(sp)) + 1e-12
        pk_i = int(np.argmax(sp))
        if tone_band[pk_i]:
            lo = max(0, pk_i - 2)
            hi = min(len(sp), pk_i + 3)
            purity = float(np.sum(sp[lo:hi])) / tot
            if purity >= 0.992 and (prev_pk == -999 or abs(pk_i - prev_pk) <= 1):
                bleep_frames += 1
                prev_pk = pk_i
                if bleep_frames > max_bleep_run:
                    max_bleep_run = bleep_frames
                continue
        bleep_frames = 0
        prev_pk = -999
    has_sine_bleep = max_bleep_run >= 6  # >= 120ms rock-steady pure synthetic sine tone

    # Reverb tail proxy: compare energy 60-200ms after last loud frame vs active speech
    loud_idx = np.where(rms_db >= peak_rms_db - 18.0)[0]
    if len(loud_idx) > 0:
        last_loud = int(loud_idx[-1])
        tail_frames = rms_list[last_loud + 6: min(n_frames, last_loud + 22)]
        reverb_tail_db = 20.0 * math.log10(float(np.mean(tail_frames)) + 1e-12) - active_db if len(tail_frames) >= 4 else -60.0
    else:
        reverb_tail_db = -60.0

    # Trim dead silence using active_idx with 40ms safety margin before resampling
    trim_s = max(0, int(active_idx[0]) * hop - int(0.04 * sr))
    trim_e = min(len(y), int(active_idx[-1]) * hop + win + int(0.06 * sr))
    y_trim = y[trim_s:trim_e]

    # Exact 2:1 polyphase decimation 48k -> 24k (or generic resample if not 48k)
    if sr == 48000:
        y24 = resample_poly(y_trim, 1, 2).astype(np.float32)
    else:
        g = math.gcd(24000, sr)
        y24 = resample_poly(y_trim, 24000 // g, sr // g).astype(np.float32)

    # Pad 0.12s lead + 0.25s tail (aligned with starryark b01_build.py)
    lead_pad = np.zeros(int(0.12 * 24000), dtype=np.float32)
    tail_pad = np.zeros(int(0.25 * 24000), dtype=np.float32)
    y24 = np.concatenate([lead_pad, y24, tail_pad])
    dur_24k = len(y24) / 24000.0

    # Loudness normalization to -23.0 LUFS with +12 dB max positive gain cap & -1 dBFS ceiling
    meter = pyln.Meter(24000)
    try:
        lufs = float(meter.integrated_loudness(y24.astype(np.float64)))
        if not math.isfinite(lufs) or lufs < -70.0:
            raise ValueError("non-finite lufs")
    except Exception:
        # Short clip fallback: active RMS approximation
        lufs = active_db - 0.691

    gain_db = -23.0 - lufs
    gain_db_clamped = max(-18.0, min(12.0, gain_db))
    scale = 10.0 ** (gain_db_clamped / 20.0)
    y_norm = y24 * scale

    peak_after = float(np.max(np.abs(y_norm)))
    ceiling = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS = 0.89125
    peak_limited = False
    if peak_after > ceiling:
        y_norm = y_norm * (ceiling / peak_after)
        peak_limited = True

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), y_norm, 24000, subtype="PCM_16")

    return {
        "vid": vid,
        "raw_dur": round(raw_dur, 3),
        "dur": round(dur_24k, 3),
        "bw_hz": round(bw_hz, 0),
        "hf_ratio_db": round(hf_ratio_db, 2),
        "vhf_ratio_db": round(vhf_ratio_db, 2),
        "lf_ratio_db": round(lf_ratio_db, 2),
        "snr_db": round(snr_db, 2),
        "reverb_tail_db": round(reverb_tail_db, 2),
        "has_sine_bleep": has_sine_bleep,
        "lufs_raw": round(lufs, 2),
        "gain_db": round(gain_db_clamped, 2),
        "peak_limited": peak_limited,
    }


def robust_z(vals: np.ndarray) -> np.ndarray:
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826
    if mad < 1e-6:
        return np.zeros_like(vals)
    return (vals - med) / mad


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work_dir = Path(cfg["work_dir"]) / "work"
    wav_root = work_dir / "wav24k"
    summary = {}
    all_rows = []

    for g in cfg["games"]:
        cid = g["id"]
        extract_dir = Path(g["extract_dir"])
        ogg_map = {p.stem.lower(): p for p in extract_dir.iterdir() if p.suffix.lower() in (".ogg", ".wav")}
        ks = A.parse_ks_scripts(Path(g["scripts_dir"]), g["prefix"], g["speaker_names"])

        matched = sorted(set(ogg_map.keys()) & set(ks["entries"].keys()))
        tasks = [(vid, str(ogg_map[vid]), str(wav_root / cid / f"{vid}.wav")) for vid in matched]

        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            audio_results = list(ex.map(process_one_clip, tasks, chunksize=32))

        audio_by_vid = {r["vid"]: r for r in audio_results}

        # Compute speaker-relative robust z-scores for LTAS & reverb screening
        valid_vids = [v for v in matched if "error" not in audio_by_vid[v]]
        hf_arr = np.array([audio_by_vid[v]["hf_ratio_db"] for v in valid_vids])
        vhf_arr = np.array([audio_by_vid[v]["vhf_ratio_db"] for v in valid_vids])
        bw_arr = np.array([audio_by_vid[v]["bw_hz"] for v in valid_vids])
        rev_arr = np.array([audio_by_vid[v]["reverb_tail_db"] for v in valid_vids])

        hf_z = dict(zip(valid_vids, robust_z(hf_arr)))
        vhf_z = dict(zip(valid_vids, robust_z(vhf_arr)))
        rev_z = dict(zip(valid_vids, robust_z(rev_arr)))

        drop_counts = Counter()
        mono_rev = []
        norm_rev = []
        mono_hf = []
        norm_hf = []
        fx_samples = []

        char_rows = []
        for vid in matched:
            ent = ks["entries"][vid]
            txt = clean_script_text(ent)
            aud = audio_by_vid[vid]

            flags = []
            if "error" in aud:
                flags.append(f"audio_err:{aud['error']}")
            else:
                hz = float(hf_z[vid])
                vz = float(vhf_z[vid])
                rz = float(rev_z[vid])
                aud["hf_z"] = round(hz, 2)
                aud["vhf_z"] = round(vz, 2)
                aud["rev_z"] = round(rz, 2)

                if txt["is_monologue"]:
                    mono_rev.append(aud["reverb_tail_db"])
                    mono_hf.append(aud["hf_ratio_db"])
                else:
                    norm_rev.append(aud["reverb_tail_db"])
                    norm_hf.append(aud["hf_ratio_db"])

                # Hard phone / heavy bandpass / extreme muffled screening
                if aud["bw_hz"] < 7500.0 or (hz < -3.8 and vz < -3.5):
                    flags.append("fx_bandpass_or_muffled")
                if aud["reverb_tail_db"] > -16.0 and rz > 3.5:
                    flags.append("fx_reverb_tail")
                if aud.get("has_sine_bleep"):
                    flags.append("fx_sine_bleep")
                if aud["snr_db"] < 14.0:
                    flags.append("low_snr")
                if aud["dur"] < 1.0:
                    flags.append("too_short_<1s")
                elif aud["dur"] > 16.0:
                    flags.append("too_long_>16s")

            if txt["is_dual"]:
                flags.append("dual_speaker")
            if txt["is_censor_bleep"]:
                flags.append("censor_bleep_symbol")
            stage_s = ent.get("stage", "") or ""
            lse_s = ent.get("active_lse", "") or ""
            if ("風呂" in stage_s) or ("風呂" in lse_s) or ("魂の世界" in lse_s) or ("精神" in lse_s):
                flags.append("fx_closed_space_reverb")
            if txt["is_empty"]:
                flags.append("empty_punct")
            if txt["is_pure_nonlex"]:
                flags.append("pure_nonlex")

            if flags:
                for fl in flags:
                    drop_counts[fl] += 1
                if ("fx_bandpass_or_muffled" in flags or "fx_reverb_tail" in flags) and len(fx_samples) < 8:
                    fx_samples.append({
                        "vid": vid, "flags": flags, "bw_hz": aud.get("bw_hz"),
                        "hf_z": aud.get("hf_z"), "rev_db": aud.get("reverb_tail_db"),
                        "mono": txt["is_monologue"], "text": txt["text"][:50],
                    })

            row = {
                "speaker": cid,
                "voice_id": vid,
                "wav": str(wav_root / cid / f"{vid}.wav"),
                "scene": ent["scene"],
                "stage": ent.get("stage", ""),
                "active_lse": ent.get("active_lse", ""),
                "face": ent["face"],
                "text": txt["text"],
                "text_asr": txt["text_asr"],
                "zh": ent["zh"],
                "en": ent["en"],
                "lex_len": txt["lex_len"],
                "is_monologue": txt["is_monologue"],
                "dur": aud.get("dur", 0.0),
                "raw_dur": aud.get("raw_dur", 0.0),
                "bw_hz": aud.get("bw_hz", 0.0),
                "hf_ratio_db": aud.get("hf_ratio_db", 0.0),
                "hf_z": aud.get("hf_z", 0.0),
                "snr_db": aud.get("snr_db", 0.0),
                "reverb_tail_db": aud.get("reverb_tail_db", -60.0),
                "lufs_raw": aud.get("lufs_raw", 0.0),
                "gain_db": aud.get("gain_db", 0.0),
                "pre_flags": flags,
                "pre_keep": len(flags) == 0,
            }
            char_rows.append(row)
            all_rows.append(row)

        kept = [r for r in char_rows if r["pre_keep"]]
        summary[cid] = {
            "total": len(char_rows),
            "pre_keep_count": len(kept),
            "pre_keep_hours": round(sum(r["dur"] for r in kept) / 3600.0, 2),
            "drop_flag_counts": dict(drop_counts),
            "monologue_count": len(mono_rev),
            "monologue_reverb_median_db": round(float(np.median(mono_rev)), 2) if mono_rev else None,
            "normal_reverb_median_db": round(float(np.median(norm_rev)), 2) if norm_rev else None,
            "monologue_hf_median_db": round(float(np.median(mono_hf)), 2) if mono_hf else None,
            "normal_hf_median_db": round(float(np.median(norm_hf)), 2) if norm_hf else None,
            "fx_samples": fx_samples,
        }

    manifest_path = work_dir / "s01_pre_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sum_path = work_dir / "s01_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
