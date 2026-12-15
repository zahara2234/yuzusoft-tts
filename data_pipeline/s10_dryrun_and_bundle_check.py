import os
import hashlib, json, subprocess, sys
from pathlib import Path

W = Path(os.environ.get("YUZU_ROOT", Path(__file__).resolve().parent.parent))
# 1. Dry-run y04_assemble_arms.py against work/ (replay/r_replay/pseudo_zh are empty locally, generated on GPU pod)
res = subprocess.run(
    [sys.executable, str(W / "cloud/y04_assemble_arms.py"), "--work", str(W / "work")],
    capture_output=True, text=True, check=True,
)
assembly = json.loads(res.stdout)

# 2. Verify every single wav referenced by arm_c1_train_rows.jsonl, val_rows.jsonl, and ref_clips_60.json exists & is 24kHz mono!
import soundfile as sf
missing = []
bad_fmt = []
total_bytes = 0
checked = set()

for fn in ("manifests/arm_c1_train_rows.jsonl", "manifests/val_rows.jsonl"):
    for l in (W / "work" / fn).open():
        r = json.loads(l)
        p = Path(r["audio"])
        if str(p) in checked:
            continue
        checked.add(str(p))
        if not p.exists():
            missing.append(str(p))
        else:
            total_bytes += p.stat().st_size

# Also verify all test split wavs + ref_clips_60.json
frozen = [json.loads(l) for l in (W / "work/frozen_japanese_manifest.jsonl").open()]
for r in frozen:
    p = W / "work/wav24k" / r["speaker"] / f"{r['voice_id']}.wav"
    if str(p) not in checked:
        checked.add(str(p))
        if not p.exists():
            missing.append(str(p))
        else:
            total_bytes += p.stat().st_size

refs = json.loads((W / "work/ref_clips_60.json").read_text())
ref_missing = []
for spk, lst in refs.items():
    for it in lst:
        if not (W / "work" / it["wav"]).exists():
            ref_missing.append(it["wav"])

# Spot-check 30 wav headers across speakers
for r in frozen[::240]:
    p = W / "work/wav24k" / r["speaker"] / f"{r['voice_id']}.wav"
    info = sf.info(str(p))
    if info.samplerate != 24000 or info.channels != 1:
        bad_fmt.append((str(p), info.samplerate, info.channels))

# Verify zero bathhouse/bleep contamination in frozen manifest
bad_vids = {"mak312_012", "mak012_020", "len012_181"}
found_bad = [r["voice_id"] for r in frozen if r["voice_id"] in bad_vids or "風呂" in (r.get("stage","") + r.get("active_lse","")) or "魂の世界" in r.get("active_lse","")]

print(json.dumps({
    "dryrun_single_var_diff": assembly["single_variable_diff_rows"],
    "c1_train_ja_clips": assembly["arm_c1_train"]["clips"],
    "c1_emo_train_instruct_clips": assembly["arm_c1_emo_train"]["with_instruct"],
    "val_ja_clips": assembly["val"]["clips"],
    "total_unique_wavs_verified": len(checked),
    "missing_wavs": len(missing),
    "missing_refs": len(ref_missing),
    "bad_audio_fmt_spotcheck": bad_fmt,
    "contaminated_clips_remaining": found_bad,
    "upload_wav_size_mb": round(total_bytes / (1024 * 1024), 1),
}, ensure_ascii=False, indent=2))
