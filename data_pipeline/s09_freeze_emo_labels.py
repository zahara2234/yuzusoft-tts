import os
import json
from collections import Counter, defaultdict
from pathlib import Path

W = Path(os.environ.get("YUZU_ROOT", Path(__file__).resolve().parent.parent))
frozen = [json.loads(l) for l in (W / "work/frozen_japanese_manifest.jsonl").open()]
fmap = {r["voice_id"]: r for r in frozen}
ov = json.loads((W / "work/human_overrides.json").read_text())["overrides"]
s2 = {}
for l in (W / "work/s09_stage2_verified.jsonl").open():
    if l.strip():
        r = json.loads(l)
        s2[r["voice_id"]] = r

# Concise natural Japanese acting instructions
# (no contradictory fixed pitch/loudness directives fighting -23 LUFS normalization or high-F0 crying).
INSTRUCT_JA = {
    "cheerful": "明るく弾むように、笑みを浮かべて嬉しそうに話す",
    "gentle_intimate": "優しく穏やかに寄り添うような、柔らかい声で話す",
    "worried_concerned": "相手を気遣い、少し心配そうに話す",
    "curious_confused": "不思議そうに首を傾げながら、興味津々に尋ねる口調で話す",
    "shy_happy": "少し照れながらも、嬉しさを隠せない柔らかな声で話す",
    "coquettish_clingy": "甘えてねだるように、甘い声で話す",
    "jealous_pouty": "ヤキモチを焼いて少し拗ねたように、ふくれっ面で話す",
    "vulnerable_sad": "寂しそうに落ち込んで、今にも泣き出しそうな弱い声で話す",
    "teasing_smug": "少し意地悪にからかうように、楽しげな含み笑いで話す",
    "exasperated_tsukkomi": "呆れたように軽くため息をついて、ツッコむように話す",
    "surprised_shocked": "とても驚いて、びっくりした声で話す",
    "anxious_flustered": "とても焦って慌てふためいたように、早口で必死に話す",
    "tense_serious": "切迫した危機の中で声を張り詰め、緊張感たっぷりに話す",
    "angry_stern": "本気で怒ったように強い口調で、厳しく叱りつけるように話す",
    "solemn_determined": "落ち着いて真っ直ぐに、強い決意を込めた真剣な口調で話す",
}

# Build authoritative high-purity emotion assignment for train split:
# 1. Human override keep_instruct -> authoritative (always included if label in INSTRUCT_JA)
# 2. Human override keep_no_instruct / exclude_audio -> strictly NO instruct
# 3. Auto Stage-2 purity gate: s2_keep_prob >= 0.65 (verified across both Stage-1 16-way choice & Stage-2 binary QA)
# 4. Anti-overfit guard: NO oversampling; if a (speaker, label) pair has < 3 clips across < 2 scenes,
#    keep the audio as clean no-instruct unless human-verified, OR keep it pooled across all 3 speakers
#    (since all 3 speakers share the talker's instruct space, cross-speaker total >= 5 with >= 3 scenes avoids memorization).
raw_assigned = {}
for vid, r in fmap.items():
    if r["split"] != "train":
        continue
    o = ov.get(vid)
    if o:
        if o["status"] == "keep_instruct" and o.get("label") in INSTRUCT_JA:
            raw_assigned[vid] = {"label": o["label"], "source": "human_override", "s2_prob": 1.0}
        continue
    v = s2.get(vid)
    if v and v["s2_keep_prob"] >= 0.65 and v["label"] in INSTRUCT_JA:
        raw_assigned[vid] = {"label": v["label"], "source": "stage2_verified", "s2_prob": v["s2_keep_prob"]}

# Check cross-speaker label support & scene diversity
lbl_scenes = defaultdict(set)
lbl_counts = Counter()
for vid, a in raw_assigned.items():
    lbl_counts[a["label"]] += 1
    lbl_scenes[a["label"]].add((fmap[vid]["game"], fmap[vid]["scene"]))

# Require cross-speaker >= 4 clips AND >= 3 distinct scenes (or human_override) so no label memorizes 1 line
final_assigned = {}
dropped_sparse = Counter()
for vid, a in sorted(raw_assigned.items()):
    lbl = a["label"]
    if a["source"] == "human_override" or (lbl_counts[lbl] >= 4 and len(lbl_scenes[lbl]) >= 3):
        final_assigned[vid] = {
            **a,
            "speaker": fmap[vid]["speaker"],
            "instruct": INSTRUCT_JA[lbl],
        }
    else:
        dropped_sparse[lbl] += 1

out = {
    "policy": {
        "stage2_keep_prob_threshold": 0.65,
        "min_label_clips_cross_speaker": 4,
        "min_label_scenes_cross_speaker": 3,
        "oversampling": "NONE (1x natural occurrence only)",
        "instruct_dropout_in_trainer": 0.30,
        "non_assigned_clean_audio_fate": "kept as no-instruct training data (100% timbre preserved)",
    },
    "instruct_ja": INSTRUCT_JA,
    "assignments": final_assigned,
}
(W / "work/emo_instruct_train_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

# Print breakdown & Mako/Nanami spot checks
by_lbl = Counter(a["label"] for a in final_assigned.values())
by_spk = Counter(a["speaker"] for a in final_assigned.values())
by_spk_lbl = Counter((a["speaker"], a["label"]) for a in final_assigned.values())
print(json.dumps({
    "train_total": sum(1 for r in frozen if r["split"]=="train"),
    "instruct_assigned": len(final_assigned),
    "instruct_pct": round(100 * len(final_assigned) / sum(1 for r in frozen if r["split"]=="train"), 2),
    "no_instruct_kept": sum(1 for r in frozen if r["split"]=="train") - len(final_assigned),
    "by_spk": dict(by_spk),
    "dropped_sparse": dict(dropped_sparse),
    "by_label": [
        {
            "label": lbl, "total": c, "scenes": len(lbl_scenes[lbl]),
            "mako": by_spk_lbl[("mako", lbl)],
            "lena": by_spk_lbl[("lena", lbl)],
            "nanami": by_spk_lbl[("nanami", lbl)],
        }
        for lbl, c in by_lbl.most_common()
    ],
}, ensure_ascii=False, indent=2))
