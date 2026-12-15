"""Generate two crucial anti-forgetting datasets on the GPU pod (before training starts):

1. Preset Multilingual Instruct Replay (R set, on-policy from untrained CustomVoice):
   - Chinese presets (vivian, serena) x neutral + 8 key romance/companion Chinese instructs
   - Japanese preset (ono_anna) x neutral + 10 key romance/companion Japanese instructs
   - English preset (ryan) x neutral + 5 English instructs
   Keeps CustomVoice's multilingual instruction-following alive across all 3 languages during full FT!
   NEVER uses our 3 target characters for pseudo-emotions (follows starryark C1 recipe).

2. Gated Self-Voice Mandarin (E1b pseudo-ZH from Base x-vector-only):
   - Uses Base 1.7B + each heroine's locked vector (mako / lena / nanami) on AISHELL-3 test texts
     (disjoint from replay train texts and disjoint from eval probes).
   - Multi-sample generation (2 takes per text), gated on:
       (a) Qwen3-ASR (or faster-whisper) forced Chinese CER <= 0.06
       (b) Duration 2.0-12.0 s & non-runaway (chars/sec in [1.8, 7.5])
       (c) Base speaker_encoder cosine similarity >= p25 of that speaker's valid ZH samples
   - Keeps top --pseudo_cap (default 140) clean Mandarin clips per heroine (~420 clips total, ~5% of train)
     to directly decouple heroine timbre from Japanese accent!
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p03_build as A

CV_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

R_SPEC = [
    ("vivian", "chinese", [
        "", "用明快开心、带着笑意的活泼语气说", "用温柔体贴、轻柔亲密的语气说",
        "用略带担忧和关切的语气说", "用害羞不好意思但心里开心的语气说",
        "用甜软撒娇黏人的语气说", "用脆弱委屈、伤心失落的语气说",
        "用带点坏笑故意调侃逗弄的语气说", "用非常惊讶吓一跳的语气说",
        "用特别着急慌张急切辩解的语气说", "用真正愤怒严厉斥责的语气说",
    ]),
    ("serena", "chinese", [
        "", "用明快开心、带着笑意的活泼语气说", "用温柔体贴、轻柔亲密的语气说",
        "用略带担忧和关切的语气说", "用脆弱委屈、伤心失落的语气说",
        "用带点坏笑故意调侃逗弄的语气说", "用沉稳认真、坚定承诺的语气说",
    ]),
    ("ono_anna", "japanese", [
        "",
        "明るく弾むように、笑みを浮かべて嬉しそうに話す",
        "優しく穏やかに寄り添うような、柔らかい声で話す",
        "相手を気遣い、少し心配そうに話す",
        "少し照れながらも、嬉しさを隠せない柔らかな声で話す",
        "甘えてねだるように、甘い声で話す",
        "寂しそうに落ち込んで、今にも泣き出しそうな弱い声で話す",
        "少し意地悪にからかうように、楽しげな含み笑いで話す",
        "呆れたように軽くため息をついて、ツッコむように話す",
        "とても驚いて、びっくりした声で話す",
        "とても焦って慌てふためいたように、早口で必死に話す",
        "切迫した危機の中で声を張り詰め、緊張感たっぷりに話す",
        "本気で怒ったように強い口調で、厳しく叱りつけるように話す",
    ]),
    ("ryan", "english", [
        "",
        "Speak cheerfully and brightly with a warm smile.",
        "Speak softly, gently, and affectionately.",
        "Speak with clear concern and worry.",
        "Speak in a surprised and startled tone.",
        "Speak firmly and seriously with determination.",
    ]),
]

ZH_R_TEXTS = [
    "今天下午的阳光很舒服，我们一起去散散步吧。",
    "刚才那份资料我已经整理好了，放在你桌子上。",
    "等一下再出门吧，外面的风看起来有点大。",
    "你最近熬夜太多了，今天晚上早点休息好不好。",
    "刚才听到的那个消息，真的让我完全没想到。",
    "明明说好要一起吃晚饭的，怎么突然变卦了呢。",
    "别一个人硬撑着，有什么烦心事都可以告诉我。",
    "这家店的甜点比想象中还要好吃，下次再来吧。",
    "手机一直没接通，我还以为路上出什么事了。",
    "我可不是专门为了等你才站在这里的，别误会了。",
    "这次的事情很紧急，必须马上确认所有细节。",
    "不管以后遇到什么困难，我都会一直站在你这边。",
    "你刚才的表情太好笑了，我实在忍不住想笑。",
    "如果太累的话，就稍微靠过来休息一会儿吧。",
    "这种事情怎么能随便开玩笑呢，我是认真的。",
    "快点把伞拿上，天色马上就要下大雨了。",
    "只要能和你待在一起，去哪里我都觉得很开心。",
    "为什么突然不说话了，是不是哪里不舒服呀。",
    "真拿你没办法，每次都要我跟在后面收拾残局。",
    "谢谢你一直记得我喜欢的东西，我真的很开心。",
    "刚才差点就赶不上末班车了，真是惊险极了。",
    "明天周末不用早起，我们可以好好放松一整天。",
    "别老盯着屏幕看了，起来活动一下肩膀吧。",
    "这件事我答应过你，就一定会说到做到。",
]

JA_R_TEXTS = [
    "今日の午後はいい天気ですね、少し散歩でもしませんか。",
    "さっきの資料はもうまとめておきましたよ、机の上にあります。",
    "もうすぐ雨が降りそうだから、傘を持って行ったほうがいいよ。",
    "最近ずっと遅くまで起きているみたいだけど、体調は大丈夫？",
    "そんな話、今まで一度も聞いたことがなかったよ。",
    "一緒に帰るって約束したのに、もう忘れちゃったの？",
    "ひとりで抱え込まないで、困ったことがあったら何でも話してね。",
    "このお店のスイーツ、思ったよりずっと美味しいね。",
    "連絡が全然つかないから、何かあったのかと思って焦ったんだよ。",
    "べ、別にあなたのために作ったわけじゃないんだから、勘違いしないでよね。",
    "今は緊急事態なんだから、すぐに全員で移動しないと危ないよ。",
    "これから何があっても、私は絶対にあなたの味方でいるって約束する。",
    "今の顔、すごく面白かったよ。思わず笑っちゃった。",
    "疲れているなら、少しだけ休んでいってもいいんだよ。",
    "いくら冗談でも、そういう言い方は良くないと思うよ。",
    "早く準備しないと、次の電車に乗り遅れちゃうよ。",
    "こうして二人でのんびり過ごせる時間が、一番好きかも。",
    "さっきからずっと考え込んでるけど、何か気になることでもあるの？",
    "まったく、本当に世話が焼けるんだから。しょうがないなぁ。",
    "覚えていてくれてありがとう、すごく嬉しいよ。",
    "もう少しで間に合わなくなるところだったね、危なかった。",
    "明日はお休みだし、朝はゆっくり寝ていようね。",
]

EN_R_TEXTS = [
    "The weather is really nice this afternoon, let us go for a short walk.",
    "I already finished organizing the notes and left them on your desk.",
    "You have been staying up way too late lately, please get some rest tonight.",
    "I honestly did not expect to hear that news today.",
    "Do not try to handle everything by yourself, you can always talk to me.",
    "We need to move quickly now, this situation is getting urgent.",
    "No matter what happens next, I promise I will stand by your side.",
    "That look on your face just now was hilarious, I could not stop laughing.",
    "If you are tired, just lean back and relax for a little while.",
    "Thank you for remembering what I like, that really means a lot to me.",
    "Hold on, wait a second, that is not what I meant at all.",
    "Let us grab some coffee after work and catch up on everything.",
]


def load_aishell3_test_texts(work: Path, n_needed: int, seed: int = 31) -> list[str]:
    """Fetch AISHELL-3 test/content.txt (disjoint from train replay!) and clean into Mandarin sentences."""
    import p05_replay as RP
    repo = "shenyunhang/AISHELL-3"
    rev = RP.ZH_REPOS[repo]
    meta = work / "replay" / "cache" / "zh_meta" / repo.replace("/", "__")
    meta.mkdir(parents=True, exist_ok=True)
    test_txt = RP.cached_get([RP.hf_resolve(repo, rev, "test/content.txt")], meta / "test_content.txt", "zh_meta").decode("utf-8")
    train_txt = RP.cached_get([RP.hf_resolve(repo, rev, "train/content.txt")], meta / "train_content.txt", "zh_meta").decode("utf-8")
    test_map = RP.zh_parse_content(test_txt)
    train_map = RP.zh_parse_content(train_txt)
    train_set = {h for h, _ in train_map.values() if h}
    numerals = set("零〇一二三四五六七八九十百千万亿两")
    pool = sorted({
        h for _, (h, _) in test_map.items()
        if h and 8 <= len(h) <= 28 and h not in train_set and sum(c in numerals for c in h) <= 1
    })
    rng = random.Random(seed)
    rng.shuffle(pool)
    return [h + ("？" if h.endswith("吗") else "。") for h in pool[:n_needed]]


def zh_cer(ref: str, hyp: str) -> float:
    clean = lambda s: re.sub(r"[^\u4e00-\u9fff]", "", s or "")
    a, b = clean(ref), clean(hyp)
    if not a:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, rc in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, hc in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(a)


def generate_r_set(work: Path, texts_per_pair: int, batch_size: int, seed: int) -> Path:
    import pyloudnorm
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    out_dir = work / "r_replay"
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "r_rows.jsonl"
    if rows_path.exists() and sum(1 for _ in rows_path.open()) >= 200:
        print(f"[R] {rows_path} already exists, skipping generation")
        return rows_path

    cv_dir = snapshot_download(CV_MODEL)
    cv = Qwen3TTSModel.from_pretrained(cv_dir, dtype=torch.bfloat16, device_map="cuda:0")
    meter = pyloudnorm.Meter(A.SR)
    rng = random.Random(seed)

    pool_by_lang = {"chinese": ZH_R_TEXTS, "japanese": JA_R_TEXTS, "english": EN_R_TEXTS}
    jobs = []
    idx = 0
    for spk, lang, instructs in R_SPEC:
        texts = list(pool_by_lang[lang])
        for ins in instructs:
            rng.shuffle(texts)
            for t in texts[:texts_per_pair]:
                jobs.append((f"r_{idx:05d}", spk, lang, ins, t))
                idx += 1

    print(f"[R] generating {len(jobs)} on-policy preset multilingual instruct replay clips...", flush=True)
    kept = []
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i:i + batch_size]
        lang_title = [x[2].capitalize() for x in chunk]
        wavs, sr = cv.generate_custom_voice(
            text=[x[4] for x in chunk],
            language=lang_title,
            speaker=[x[1] for x in chunk],
            instruct=[x[3] for x in chunk],
            non_streaming_mode=True,
            max_new_tokens=360,
        )
        for (cid, spk, lang, ins, txt), wav in zip(chunk, wavs):
            wav_np = np.asarray(wav, dtype=np.float32)
            norm_wav, _ = A.normalise_audio(wav_np, meter)
            if norm_wav is None:
                continue
            dur = len(norm_wav) / float(A.SR)
            if not (1.5 <= dur <= 14.0):
                continue
            wp = wav_dir / f"{cid}.wav"
            sf.write(str(wp), norm_wav, A.SR, subtype="PCM_16")
            kept.append({
                "id": cid,
                "audio": str(wp),
                "text": txt,
                "language": lang,
                "speaker": spk,
                "instruct": ins,
                "split": "train",
                "dur": round(dur, 3),
                "source": "preset_r_replay",
            })
        if (i // batch_size) % 5 == 0:
            print(f"[R] {min(i + batch_size, len(jobs))}/{len(jobs)} done ({len(kept)} kept)", flush=True)

    with rows_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    del cv
    torch.cuda.empty_cache()
    print(f"[R] wrote {len(kept)} clips -> {rows_path}", flush=True)
    return rows_path


def generate_pseudo_zh(work: Path, speaker_table_path: Path, texts_per_spk: int,
                       samples_per_text: int, cap_per_spk: int, batch_size: int, seed: int) -> Path:
    import pyloudnorm
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

    out_dir = work / "pseudo_zh"
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "pseudo_zh_rows.jsonl"
    if rows_path.exists() and sum(1 for _ in rows_path.open()) >= 60:
        print(f"[pseudo_zh] {rows_path} already exists, skipping")
        return rows_path

    tbl = torch.load(speaker_table_path, map_location="cpu", weights_only=False)
    names = [n.lower() for n in tbl["names"]]
    vecs = tbl["table"].float()

    all_texts = load_aishell3_test_texts(work, texts_per_spk * len(names), seed=seed)
    base_dir = snapshot_download(BASE_MODEL)
    base = Qwen3TTSModel.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cuda:0")
    base.model.speaker_encoder.eval()
    meter = pyloudnorm.Meter(A.SR)

    # 1. Generate raw candidates via Base x-vector-only
    raw_cands = []
    for si, spk in enumerate(names):
        spk_texts = all_texts[si * texts_per_spk:(si + 1) * texts_per_spk]
        prompt_item = VoiceClonePromptItem(
            ref_code=None,
            ref_spk_embedding=vecs[si].unsqueeze(0).to("cuda:0", dtype=torch.bfloat16),
            x_vector_only_mode=True,
            icl_mode=False,
            ref_text=None,
        )
        jobs = [(ti, txt, rep) for ti, txt in enumerate(spk_texts) for rep in range(samples_per_text)]
        print(f"[pseudo_zh] {spk}: generating {len(jobs)} Base Mandarin candidates...", flush=True)
        for i in range(0, len(jobs), batch_size):
            chunk = jobs[i:i + batch_size]
            wavs, sr = base.generate_voice_clone(
                text=[x[1] for x in chunk],
                language=["Chinese"] * len(chunk),
                voice_clone_prompt=[prompt_item] * len(chunk),
                non_streaming_mode=True,
                max_new_tokens=320,
            )
            for (ti, txt, rep), wav in zip(chunk, wavs):
                wav_np = np.asarray(wav, dtype=np.float32)
                norm_wav, _ = A.normalise_audio(wav_np, meter)
                if norm_wav is None:
                    continue
                dur = len(norm_wav) / float(A.SR)
                hanzi = len(re.findall(r"[\u4e00-\u9fff]", txt))
                cps = hanzi / max(0.3, dur - 0.37)
                if not (2.0 <= dur <= 12.0 and 1.8 <= cps <= 7.5):
                    continue
                wp = wav_dir / f"raw_{spk}_{ti:04d}_{rep}.wav"
                sf.write(str(wp), norm_wav, A.SR, subtype="PCM_16")
                # Measure speaker similarity immediately using Base speaker_encoder
                import train_sft as T
                emb = T.speaker_embedding(base.model, spk, [wp], "cuda:0", torch.bfloat16).float().cpu()
                sim = float(torch.nn.functional.cosine_similarity(emb, vecs[si:si+1]).item())
                raw_cands.append({
                    "id": f"pzh_{spk}_{ti:04d}_{rep}",
                    "speaker": spk,
                    "text_idx": ti,
                    "text": txt,
                    "audio": str(wp),
                    "dur": round(dur, 3),
                    "sim": round(sim, 4),
                })

    del base
    torch.cuda.empty_cache()

    # 2. Gate by Chinese ASR (faster-whisper large-v3-turbo or transformers whisper)
    print(f"[pseudo_zh] ASR-gating {len(raw_cands)} candidates...", flush=True)
    asr_ok = []
    try:
        from faster_whisper import WhisperModel
        wm = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
        for c in raw_cands:
            segs, info = wm.transcribe(c["audio"], language="zh", beam_size=1)
            hyp = "".join(s.text for s in segs)
            cer = zh_cer(c["text"], hyp)
            c["cer"] = round(cer, 4)
            c["hyp"] = hyp
            if cer <= 0.06:
                asr_ok.append(c)
        del wm
    except Exception as exc:
        print(f"[pseudo_zh] faster-whisper unavailable ({exc}), trying transformers whisper-large-v3-turbo", flush=True)
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                       device="cuda:0", torch_dtype=torch.float16)
        for c in raw_cands:
            out = asr(c["audio"], generate_kwargs={"language": "chinese", "task": "transcribe"})
            hyp = out["text"]
            cer = zh_cer(c["text"], hyp)
            c["cer"] = round(cer, 4)
            c["hyp"] = hyp
            if cer <= 0.06:
                asr_ok.append(c)
        del asr
    torch.cuda.empty_cache()

    # 3. Per-speaker p25 speaker-sim floor, best take per text, top cap_per_spk by sim
    kept = []
    report = {}
    for spk in names:
        sub = [c for c in asr_ok if c["speaker"] == spk]
        if not sub:
            report[spk] = {"raw": sum(1 for c in raw_cands if c["speaker"] == spk), "asr_ok": 0, "kept": 0}
            continue
        p25 = float(np.percentile([c["sim"] for c in sub], 25))
        best_by_ti = {}
        for c in sub:
            if c["sim"] < p25:
                continue
            prev = best_by_ti.get(c["text_idx"])
            if prev is None or c["sim"] > prev["sim"]:
                best_by_ti[c["text_idx"]] = c
        chosen = sorted(best_by_ti.values(), key=lambda x: -x["sim"])[:cap_per_spk]
        for c in chosen:
            kept.append({
                "id": c["id"],
                "audio": c["audio"],
                "text": c["text"],
                "language": "chinese",
                "speaker": spk,
                "instruct": "",
                "split": "train",
                "dur": c["dur"],
                "sim": c["sim"],
                "cer": c["cer"],
                "source": "pseudo_zh_base",
            })
        report[spk] = {
            "raw": sum(1 for c in raw_cands if c["speaker"] == spk),
            "asr_ok": len(sub),
            "sim_p25": round(p25, 4),
            "kept": len(chosen),
            "kept_hours": round(sum(x["dur"] for x in chosen) / 3600.0, 3),
        }

    with rows_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pseudo_zh] summary: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return rows_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--speaker_table", required=True)
    ap.add_argument("--r_per_pair", type=int, default=14)
    ap.add_argument("--pseudo_texts_per_spk", type=int, default=190)
    ap.add_argument("--pseudo_cap", type=int, default=140)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--skip_r", action="store_true")
    ap.add_argument("--skip_pseudo", action="store_true")
    args = ap.parse_args()

    work = Path(args.work)
    if not args.skip_r:
        generate_r_set(work, args.r_per_pair, args.batch, args.seed)
    if not args.skip_pseudo:
        generate_pseudo_zh(work, Path(args.speaker_table), args.pseudo_texts_per_spk,
                           2, args.pseudo_cap, args.batch, args.seed)


if __name__ == "__main__":
    main()
