import os
import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import pykakasi

WORK = Path(os.environ.get("YUZU_WORK", Path(__file__).resolve().parent.parent / "work"))
KKS = pykakasi.kakasi()
PUNCT_RE = re.compile(r"[「」『』（）()\[\]\s　…・、。！？!?―—\-~～♪♥♡❤.,;:\"'“”‘’]+")
SMALL_MAP = str.maketrans("ぁぃぅぇぉゃゅょゎ", "あいうえおやゆよわ")
PROPER_NOUN_MAP = [
    ("常陸茉子", "ひたちまこ"), ("常陸", "ひたち"), ("茉子", "まこ"),
    ("芳乃", "よしの"), ("朝武", "ともたけ"), ("有地", "ありち"), ("将臣", "まさおみ"),
    ("叢雨", "むらさめ"), ("芦花", "ろか"), ("鞍馬", "くらま"), ("廉太郎", "れんたろう"),
    ("小春", "こはる"), ("玄十郎", "げんじゅうろう"), ("安晴", "やすはる"), ("美津叶", "みづは"),
    ("女将", "おかみ"), ("くノ一", "くのいち"), ("お祖父", "おじい"), ("お祖母", "おばあ"),
    ("お兄", "おにい"), ("お姉", "おねえ"), ("苗字", "みょうじ"), ("御神刀", "ごしんとう"),
    ("在原", "ありはら"), ("七海", "ななみ"), ("暁", "さとる"), ("三司", "みつかさ"),
    ("あやせ", "あやせ"), ("二条院", "にじょういん"), ("羽月", "はづき"), ("式部", "しきべ"),
    ("茉優", "まゆ"), ("壬生", "みぶ"), ("千咲", "ちさき"), ("星幽", "あすとらる"),
    ("１", "いち"), ("２", "に"), ("３", "さん"), ("４", "よん"), ("５", "ご"),
    ("６", "ろく"), ("７", "なな"), ("８", "はち"), ("９", "きゅう"), ("０", "ぜろ"),
    ("1", "いち"), ("2", "に"), ("3", "さん"), ("4", "よん"), ("5", "ご"),
    ("6", "ろく"), ("7", "なな"), ("8", "はち"), ("9", "きゅう"), ("0", "ぜろ"),
]


def to_hira(text: str) -> str:
    t = PUNCT_RE.sub("", text or "")
    if not t:
        return ""
    for k, v in PROPER_NOUN_MAP:
        if k in t:
            t = t.replace(k, v)
    res = KKS.convert(t)
    hira = "".join(item["hira"] for item in res)
    hira = PUNCT_RE.sub("", hira)
    hira = hira.replace("ー", "").replace("〜", "").replace("～", "")
    # Drop glottal stop sokuon (っ/ッ) for fair Japanese anime script vs ASR comparison
    hira = hira.replace("っ", "").replace("ッ", "")
    hira = hira.translate(SMALL_MAP)
    return hira


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def cer_hira(ref: str, hyp: str) -> float:
    rh = to_hira(ref)
    hh = to_hira(hyp)
    if not rh:
        return 1.0 if hh else 0.0
    return round(levenshtein(rh, hh) / len(rh), 4)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_qwen_pass(batch_size: int = 16):
    from mlx_audio.stt import load as load_stt

    pre_rows = [r for r in load_jsonl(WORK / "s01_pre_manifest.jsonl") if r["pre_keep"]]
    out_path = WORK / "asr_qwen.jsonl"
    done = {r["voice_id"]: r for r in load_jsonl(out_path)}
    todo = [r for r in pre_rows if r["voice_id"] not in done]
    # Sort by duration so batches have minimal padding overhead!
    todo.sort(key=lambda r: r["dur"])

    if not todo:
        print(json.dumps({"pass": "qwen", "already_done": len(done), "todo": 0}))
        return

    model = load_stt("mlx-community/Qwen3-ASR-0.6B-8bit")
    t0 = time.time()
    processed = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            paths = [r["wav"] for r in batch]
            try:
                res_list = model.generate(paths, language="Japanese", batch_size=len(paths))
                if not isinstance(res_list, list):
                    res_list = [res_list]
            except Exception:
                # Fallback one-by-one for this batch
                res_list = []
                for p in paths:
                    try:
                        res_list.append(model.generate(p, language="Japanese"))
                    except Exception as e:
                        res_list.append(type("E", (), {"text": f""})())
            for r, res in zip(batch, res_list):
                hyp = (getattr(res, "text", "") or "").strip()
                # Check both text and ruby-expanded text_asr, take lower CER
                c1 = cer_hira(r["text"], hyp)
                c2 = cer_hira(r["text_asr"], hyp)
                c = min(c1, c2)
                rec = {
                    "voice_id": r["voice_id"],
                    "speaker": r["speaker"],
                    "qwen_text": hyp,
                    "cer_qwen": c,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                processed += 1
            fout.flush()
            if (i // batch_size) % 10 == 0:
                mx.clear_cache()
                elapsed = time.time() - t0
                rate = processed / max(0.1, elapsed)
                print(f"[qwen] {len(done)+processed}/{len(pre_rows)} ({rate:.1f} clips/s)", flush=True)

    elapsed = time.time() - t0
    print(json.dumps({
        "pass": "qwen",
        "total_done": len(done) + processed,
        "newly_processed": processed,
        "elapsed_s": round(elapsed, 1),
        "rate_clips_s": round(processed / max(0.1, elapsed), 2),
    }, ensure_ascii=False))


def rescore_qwen():
    pre_by_id = {r["voice_id"]: r for r in load_jsonl(WORK / "s01_pre_manifest.jsonl")}
    q_rows = load_jsonl(WORK / "asr_qwen.jsonl")
    updated = []
    gt18 = Counter()
    for qr in q_rows:
        r = pre_by_id.get(qr["voice_id"])
        if not r:
            continue
        hyp = qr.get("qwen_text", "")
        c = min(cer_hira(r["text"], hyp), cer_hira(r["text_asr"], hyp))
        qr["cer_qwen"] = c
        if c > 0.18:
            gt18[qr["speaker"]] += 1
        updated.append(qr)
    out_path = WORK / "asr_qwen.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for qr in updated:
            f.write(json.dumps(qr, ensure_ascii=False) + "\n")
    print(json.dumps({"rescored": len(updated), "gt_018_by_spk": dict(gt18), "total_gt_018": sum(gt18.values())}))


def run_whisper_pass(thresh: float = 0.18, cal_per_spk: int = 50):
    import mlx_whisper

    pre_rows = [r for r in load_jsonl(WORK / "s01_pre_manifest.jsonl") if r["pre_keep"]]
    pre_by_id = {r["voice_id"]: r for r in pre_rows}
    q_map = {r["voice_id"]: r for r in load_jsonl(WORK / "asr_qwen.jsonl")}
    out_path = WORK / "asr_whisper.jsonl"
    done = {r["voice_id"]: r for r in load_jsonl(out_path)}

    # All clips with cer_qwen > thresh + stratified calibration sample from <= thresh
    need_ids = set()
    low_by_spk = {}
    for vid, qr in q_map.items():
        if vid not in pre_by_id:
            continue
        if qr["cer_qwen"] > thresh:
            need_ids.add(vid)
        else:
            low_by_spk.setdefault(qr["speaker"], []).append(vid)

    rng = random.Random(2026)
    cal_ids = set()
    for spk, vids in sorted(low_by_spk.items()):
        vids_s = sorted(vids)
        picked = rng.sample(vids_s, min(cal_per_spk, len(vids_s)))
        cal_ids.update(picked)
        need_ids.update(picked)

    todo = [pre_by_id[vid] for vid in sorted(need_ids) if vid not in done]
    if not todo:
        print(json.dumps({"pass": "whisper", "already_done": len(done), "todo": 0}))
        return

    t0 = time.time()
    processed = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, r in enumerate(todo, 1):
            try:
                res = mlx_whisper.transcribe(
                    r["wav"],
                    path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                    language="ja",
                    condition_on_previous_text=False,
                )
                hyp = (res.get("text") or "").strip()
            except Exception:
                hyp = ""
            c = min(cer_hira(r["text"], hyp), cer_hira(r["text_asr"], hyp))
            rec = {
                "voice_id": r["voice_id"],
                "speaker": r["speaker"],
                "whisper_text": hyp,
                "cer_whisper": c,
                "is_cal": r["voice_id"] in cal_ids,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            processed += 1
            if idx % 25 == 0:
                fout.flush()
                mx.clear_cache()
                elapsed = time.time() - t0
                print(f"[whisper] {len(done)+processed}/{len(need_ids)} ({processed/max(0.1,elapsed):.2f} clips/s)", flush=True)
        fout.flush()

    elapsed = time.time() - t0
    print(json.dumps({
        "pass": "whisper",
        "total_needed": len(need_ids),
        "total_done": len(done) + processed,
        "newly_processed": processed,
        "elapsed_s": round(elapsed, 1),
    }, ensure_ascii=False))


def run_merge():
    pre_rows = load_jsonl(WORK / "s01_pre_manifest.jsonl")
    q_map = {r["voice_id"]: r for r in load_jsonl(WORK / "asr_qwen.jsonl")}
    w_map = {r["voice_id"]: r for r in load_jsonl(WORK / "asr_whisper.jsonl")}

    verified = []
    stats = {}
    for spk in ("mako", "lena", "nanami"):
        stats[spk] = {
            "pre_keep": 0, "final_keep": 0, "final_hours": 0.0,
            "drop_reasons": Counter(), "cer_qwen_all": [],
            "cal_total": 0, "cal_whisper_disagree": 0,
            "exempt_kept": 0, "rescued_by_whisper": 0,
            "dropped_examples": [],
        }

    for r in pre_rows:
        spk = r["speaker"]
        vid = r["voice_id"]
        if not r["pre_keep"]:
            continue
        st = stats[spk]
        st["pre_keep"] += 1

        qr = q_map.get(vid, {})
        wr = w_map.get(vid, {})
        cq = qr.get("cer_qwen", 1.0)
        cw = wr.get("cer_whisper", None)
        st["cer_qwen_all"].append(cq)

        if wr.get("is_cal"):
            st["cal_total"] += 1
            if cw is not None and cw > 0.25:
                st["cal_whisper_disagree"] += 1

        c_best = min(cq, cw) if cw is not None else cq
        drop = []

        # Drop echoed inner monologues discovered in s01 (+14 to +18 dB reverb tail in Senren*Banka)
        if r["is_monologue"] and r["reverb_tail_db"] > -36.0:
            drop.append("echo_monologue_reverb")

        # Expressive short-line exemption vs standard dual-ASR gate
        is_short_exempt = (r["lex_len"] <= 6 and r["dur"] >= 1.0 and r["snr_db"] >= 20.0)
        limit = 0.35 if is_short_exempt else 0.18
        if c_best > limit:
            drop.append("dual_asr_mismatch")

        keep = len(drop) == 0
        if keep:
            st["final_keep"] += 1
            st["final_hours"] += r["dur"] / 3600.0
            if cq > 0.18 and cw is not None and cw <= limit:
                st["rescued_by_whisper"] += 1
            elif is_short_exempt and c_best > 0.18:
                st["exempt_kept"] += 1
        else:
            for d in drop:
                st["drop_reasons"][d] += 1
            if "dual_asr_mismatch" in drop and len(st["dropped_examples"]) < 8:
                st["dropped_examples"].append({
                    "vid": vid, "text": r["text"][:45],
                    "qwen": (qr.get("qwen_text") or "")[:45],
                    "whisper": (wr.get("whisper_text") or "")[:45],
                    "cq": cq, "cw": cw,
                })

        out_r = dict(r)
        out_r["qwen_text"] = qr.get("qwen_text", "")
        out_r["cer_qwen"] = cq
        out_r["whisper_text"] = wr.get("whisper_text", None)
        out_r["cer_whisper"] = cw
        out_r["cer_best"] = c_best
        out_r["final_drop_reasons"] = drop
        out_r["final_keep"] = keep
        verified.append(out_r)

    out_jsonl = WORK / "s02_verified_manifest.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in verified:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    for spk, st in stats.items():
        cqs = sorted(st["cer_qwen_all"])
        med = cqs[len(cqs) // 2] if cqs else 0.0
        p90 = cqs[int(len(cqs) * 0.9)] if cqs else 0.0
        summary[spk] = {
            "pre_keep": st["pre_keep"],
            "final_keep": st["final_keep"],
            "keep_rate_pct": round(100.0 * st["final_keep"] / max(1, st["pre_keep"]), 2),
            "final_hours": round(st["final_hours"], 2),
            "cer_qwen_median": round(med, 4),
            "cer_qwen_p90": round(p90, 4),
            "rescued_by_whisper": st["rescued_by_whisper"],
            "exempt_kept": st["exempt_kept"],
            "cal_total": st["cal_total"],
            "cal_whisper_disagree_gt025": st["cal_whisper_disagree"],
            "drop_reasons": dict(st["drop_reasons"]),
            "dropped_examples": st["dropped_examples"],
        }
    (WORK / "s02_asr_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(out_jsonl), "summary": summary}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["qwen", "rescore_qwen", "whisper", "merge"], required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    if args.mode == "qwen":
        run_qwen_pass(batch_size=args.batch_size)
    elif args.mode == "rescore_qwen":
        rescore_qwen()
    elif args.mode == "whisper":
        run_whisper_pass()
    elif args.mode == "merge":
        run_merge()


if __name__ == "__main__":
    main()
