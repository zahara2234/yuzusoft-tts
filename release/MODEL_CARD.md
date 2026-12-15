---
license: other
license_name: unofficial-fan-model
license_link: https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b#rights-and-responsible-use
language:
- ja
- zh
- en
base_model:
- Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
base_model_relation: finetune
pipeline_tag: text-to-speech
library_name: qwen-tts
tags:
- text-to-speech
- tts
- qwen3-tts
- custom-voice
- character-voice
- multi-speaker
- cross-lingual-tts
- emotion-control
- dual-track-streaming
- japanese
- mandarin
- english
- yuzusoft
- senren-banka
- riddle-joker
- speech-synthesis
- voice-model
- game-voice
- anime
---

# Yuzusoft (柚子社 / ゆずソフト) character voices: Qwen3-TTS text-to-speech in Japanese, Mandarin and English

**Yuzusoft character-voice TTS: 3 heroines — Hitachi Mako (常陸茉子 / 常陆茉子) and Lena Liechtenauer (レナ・リヒテナウアー / 蕾娜·列支敦瑙尔) from *Senren * Banka* (千恋*万花), and Arihara Nanami (在原七海) from *RIDDLE JOKER*. They speak Japanese, Mandarin Chinese and English with no reference audio, support natural-language emotion/style `instruct`, and are aligned for low-latency Dual-Track streaming. Built on `Qwen3-TTS-12Hz-1.7B-CustomVoice`. Unofficial fan project, not affiliated with Yuzusoft (ゆずソフト), NekoNyan, Hikari Field, or the voice cast.**

This repository holds two paired single-variable Epoch-2.0 checkpoints trained on identical audio and split rows:

- **`arm_c1_emo_checkpoint-step-728/` (recommended default):** `Arm C1+Emo` — includes 397 strictly vetted Japanese emotion `instruct` annotations across 13 emotion categories on heroine lines (1× natural occurrence, no oversampling, trainer `instruct_dropout=0.30`), alongside 506 on-policy preset multilingual instruct replay clips.
- **`arm_c1_checkpoint-step-728/` (no-heroine-instruct baseline):** `Arm C1` — exact same 8,717 training clips, with empty `instruct=""` on all heroine rows (zero-shot instruction transfer via the 506 preset replay rows only).

- **Each voice is called by its speaker id (`mako`, `lena`, `nanami`).** No reference audio is needed.
- **Three languages:** Japanese (the characters' native language) plus Mandarin Chinese and English. Explicit language ids, native replay (AISHELL-3 + LibriTTS-R), and gated in-voice pseudo-Mandarin keep the Japanese accent out of Mandarin.
- **Emotion & style control:** Built on `CustomVoice` rather than `Base`, preserving the 9 upstream preset voices (zero weight drift verified: `0.0`) and natural-language `instruct` conditioning in both Japanese and Chinese.
- **Dual-Track streaming ready:** Trained with 50% mixed Dual-Track text-lead augmentation (`lead ∈ {0, 1..24}`) so the model works cleanly in both offline full-prefill synthesis and real-time incremental streaming (`lead=16/24`).

**Also known as:** 柚子社 · ゆずソフト · 千恋万花 · 千恋*万花 · 千恋＊万花 · *Senren * Banka* · 常陆茉子 · 常陸茉子 · 蕾娜 · 蕾娜·列支敦瑙尔 · レナ・リヒテナウアー · *RIDDLE JOKER* · 谜语小丑 · 在原七海.

日本語：ゆずソフト作品（『千恋＊万花』常陸茉子・レナ・リヒテナウアー、『RIDDLE JOKER』在原七海）の非公式ファンメイド TTS（Qwen3-TTS-1.7B-CustomVoice フルファインチューン）。話者 ID で直接合成でき、参照音声は不要です。日本語・中国語・英語および感情指示（`instruct`）に対応します。公式・声優とは一切関係ありません。

中文：柚子社 3 位角色（《千恋*万花》常陆茉子、蕾娜·列支敦瑙尔，《RIDDLE JOKER》在原七海）的非官方粉丝向语音合成（TTS）模型，基于 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 纯全量 fp32 微调。按说话人 ID 直接合成，无需参考音频；支持日语、普通话、英语及自然语言情绪指令，并针对 Dual-Track 实时流式合成做了训练对齐。与柚子社官方、发行商及声优无关。

| | |
|---|---|
| **Voices** | 3 character speaker rows (`mako` = 3020, `lena` = 3021, `nanami` = 3022) + 9 preserved upstream CustomVoice presets |
| **Languages** | Japanese, Mandarin Chinese, English (`language="Japanese" / "Chinese" / "English"`) |
| **Emotion / Style** | Natural-language `instruct` parameter (13 vetted heroine emotion categories in `Arm C1+Emo` + multilingual preset replay) |
| **Type** | Qwen3-TTS `custom_voice` checkpoint: text in, speech out, no reference audio; includes `tokenizer.json` and `speech_tokenizer/` |
| **Base model** | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice), full fine-tune (fp32 master weights, bf16 autocast) |
| **Training data** | 6,107 clean Japanese character lines (from 7,257 kept / 9.73 h across train/val/test), + 1,792 native Mandarin/English replay clips (55 auxiliary speakers), + 506 on-policy preset multilingual instruct clips, + 312 gated in-voice pseudo-Mandarin clips = **8,717 training rows** (627 validation rows, zero scene overlap) |
| **Checkpoints** | `arm_c1_emo_checkpoint-step-728` (Ep 2.0, recommended) and `arm_c1_checkpoint-step-728` (Ep 2.0, baseline) — trained 2026-12-15 |
| **License** | Unofficial fan model, no rights granted ([details](#rights-and-responsible-use)) |

## Use (Python)

Because this repository stores both paired Ep 2.0 checkpoints side-by-side, pass `subfolder` (or download a single subfolder with `huggingface_hub.snapshot_download`) when loading:

```python
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel   # pip install qwen-tts transformers==4.57.3

tts = Qwen3TTSModel.from_pretrained(
    "teemola/yuzusoft-qwen3-tts-1.7b",
    subfolder="arm_c1_emo_checkpoint-step-728",   # or "arm_c1_checkpoint-step-728"
    device_map="cuda",
    dtype=torch.bfloat16,
)

# Japanese with emotion instruction
wavs, sr = tts.generate_custom_voice(
    text="そんなこと言われたら……ちょっと、照れてしまいますよ。",
    speaker="mako",                  # "mako" | "lena" | "nanami"
    language="Japanese",             # "Japanese" | "Chinese" | "English"
    instruct="少し照れながらも、嬉しさを隠せない柔らかな声で話す",
)
sf.write("mako_shy.wav", wavs[0], sr)

# Mandarin Chinese (no reference audio, native accent)
wavs, sr = tts.generate_custom_voice(
    text="今天上午九点，我们在车站门口集合，顺便把资料交接一下。",
    speaker="nanami",
    language="Chinese",
    instruct="",
)
sf.write("nanami_zh.wav", wavs[0], sr)
```

**Usage notes:**
- **Always pass `language`.** Training set an explicit language id on 75% of rows (`p_auto=0.25`); passing `"Chinese"` or `"English"` explicitly is what keeps Mandarin and English free of a Japanese accent.
- **Keep stochastic sampling enabled** (e.g. temperature 0.75–0.9, top-k 50). Greedy decoding causes neural codec language models to loop.
- **Emotion `instruct` works in Japanese and Chinese.** In `arm_c1_emo_checkpoint-step-728`, the 13 Japanese instruction templates listed below were directly supervised on heroine audio; Chinese emotion instructions transfer through the shared CustomVoice instruction space and the 506 multilingual preset replay clips.
- **Apple Silicon (MLX):** Every checkpoint folder already exports `tokenizer.json` and `speech_tokenizer/`, so it can be quantized directly to MLX 8-bit (~2.9 GB) with `mlx-audio` without repacking tokenizers.
- Generated audio is synthetic: **label it as AI-generated** wherever you share it.

## 中文说明

非官方柚子社角色语音合成（TTS）模型，包含《千恋*万花》的**常陆茉子（`mako`）**、**蕾娜·列支敦瑙尔（`lena`）**与《RIDDLE JOKER》的**在原七海（`nanami`）**共 3 位角色，基于 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 纯全量微调。**无需参考音频**，按说话人 ID 直接合成，支持**日语、普通话、英语及中英混说**，并保留底模预置声线与自然语言情绪指令（`instruct`）能力。

本仓库同时保存两组单变量对照的 Ep 2.0 权重：
- **`arm_c1_emo_checkpoint-step-728`（默认推荐）**：在 397 条经两阶段严格提纯与人工核验的角色日语台词上加入了 13 类日语情绪指令，情绪起伏与日/中文表现力更强。
- **`arm_c1_checkpoint-step-728`（无角色标签基线）**：完全相同的 8,717 条音频与划分，角色行不挂任何情绪指令（仅靠预置 R 集零样本迁移），适合做听感 A/B 对照或追求更克制平稳的日常播报。

```python
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 中国大陆网络
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel  # pip install qwen-tts transformers==4.57.3

tts = Qwen3TTSModel.from_pretrained(
    "teemola/yuzusoft-qwen3-tts-1.7b",
    subfolder="arm_c1_emo_checkpoint-step-728",
    device_map="cuda",
    dtype=torch.bfloat16,
)
wavs, sr = tts.generate_custom_voice(
    text="如果你待会儿顺路经过便利店，帮我带一瓶热乌龙茶回来吧。",
    speaker="lena",
    language="Chinese",
    instruct="开心轻快地笑着说",
)
sf.write("lena_zh.wav", wavs[0], sr)
```

**使用规则：**
- 生成的音频均为 AI 合成，公开发布须明确标注“AI生成”（《人工智能生成合成内容标识办法》，2025-09-01 起施行）。
- 禁止商用，禁止冒充声优、制作组或官方，禁止用于损害角色及声优形象的内容。
- 非官方粉丝自制作品，与柚子社（ゆずソフト）、发行商及声优均无关；权利方或声优提出要求时将立即下架。

## Voices

Each target heroine occupies a locked codec-embedding row (`3020–3022`) initialized from the mean `Qwen3-TTS-12Hz-1.7B-Base` speaker-encoder vector of screened reference clips and kept frozen during training. All 9 upstream `CustomVoice` preset rows (`vivian`, `serena`, `ono_anna`, `ryan`, `uncle_fu`, `aiden`, `sohee`, `eric`, `dylan`) remain untouched (`preset_max_drift = 0.0`).

| `speaker` | Row | Character (JA) | 中文名 | Source Title | Clean JA Data (kept / train) | Emo-tagged Train Rows |
|---|---:|---|---|---|---:|---:|
| `mako` | 3020 | 常陸茉子 | 常陆茉子 | *Senren * Banka* (千恋*万花) | 2,792 clips · 3.62 h (2,351 train) | 125 |
| `lena` | 3021 | レナ・リヒテナウアー | 蕾娜·列支敦瑙尔 | *Senren * Banka* (千恋*万花) | 2,105 clips · 2.77 h (1,756 train) | 154 |
| `nanami` | 3022 | 在原七海 | 在原七海 | *RIDDLE JOKER* | 2,360 clips · 3.34 h (2,000 train) | 118 |
| **Total** | — | — | — | — | **7,257 clips · 9.73 h (6,107 train)** | **397** |

### Emotion Instructions (`Arm C1+Emo`)

397 high-purity heroine training clips across 13 emotion categories passed two-stage acoustic + contextual classification (Stage-2 probability ≥ 0.65, cross-speaker scene floor ≥ 3 scenes, 1× natural occurrence with no oversampling, plus human spot audit). Two candidate categories (`angry_stern`, `solemn_determined`) did not meet the purity floor and were left untagged rather than padded with noisy clips.

| Category | Japanese `instruct` Prompt | Total | `mako` | `lena` | `nanami` |
|---|---|---:|---:|---:|---:|
| `cheerful` | 明るく弾むように、笑みを浮かべて嬉しそうに話す | 92 | 6 | 84 | 2 |
| `anxious_flustered` | とても焦って慌てふためいたように、早口で必死に話す | 77 | 33 | 13 | 31 |
| `shy_happy` | 少し照れながらも、嬉しさを隠せない柔らかな声で話す | 51 | 24 | 7 | 20 |
| `surprised_shocked` | とても驚いて、びっくりした声で話す | 38 | 7 | 18 | 13 |
| `teasing_smug` | 少し意地悪にからかうように、楽しげな含み笑いで話す | 37 | 16 | 7 | 14 |
| `gentle_intimate` | 優しく穏やかに寄り添うような、柔らかい声で話す | 29 | 6 | 12 | 11 |
| `tense_serious` | 切迫した危機の中で声を張り詰め、緊張感たっぷりに話す | 19 | 15 | 4 | 0 |
| `worried_concerned` | 相手を気遣い、少し心配そうに話す | 14 | 4 | 1 | 9 |
| `exasperated_tsukkomi` | 呆れたように軽くため息をついて、ツッコむように話す | 12 | 5 | 1 | 6 |
| `coquettish_clingy` | 甘えてねだるように、甘い声で話す | 8 | 3 | 4 | 1 |
| `curious_confused` | 不思議そうに首を傾げながら、興味津々に尋ねる口調で話す | 7 | 3 | 2 | 2 |
| `vulnerable_sad` | 寂しそうに落ち込んで、今にも泣き出しそうな弱い声で話す | 7 | 1 | 1 | 5 |
| `jealous_pouty` | ヤキモチを焼いて少し拗ねたように、ふくれっ面で話す | 6 | 2 | 0 | 4 |

## Evaluation

All 6 saved checkpoints (Ep 1.0 / 1.5 / 2.0 for both `Arm C1` and `Arm C1+Emo`) were evaluated on the exact same **102-probe suite** (34 probes × 3 heroines: 6 held-out game Japanese lines with zero scene overlap, 6 neutral Mandarin lines with kanji/hanzi traps, 6 English & ZH-EN code-mixed lines, 8 Japanese emotion-instruct lines, and 8 Chinese emotion-instruct lines). Full JSON reports live in `eval/scoreboard_6ckpts.json` and `reports/`.

| Checkpoint | Val Loss ↓ | Val `dt0` / `dt24` ↓ | ZH CER ↓ | EN/Mix CER ↓ | Emo-JA CER ↓ | Emo-ZH CER ↓ | Speaker Cosine ↑ | 3-Spk Top-1 ↑ | Runaways ↓ | Emo-JA F0 std (Hz) ↑ | Preset Drift |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm C1 · Ep 1.0 (step 364) | 2.385 | 2.396 / 2.385 | **0.0044** | 0.0297 | 0.0116 | 0.0083 | 0.9854 | **100.0%** | 0/102 | 46.25 | 0.0 |
| Arm C1 · Ep 1.5 (step 546) | 2.371 | 2.382 / 2.371 | 0.0068 | 0.0470 | 0.0229 | 0.0082 | 0.9849 | 97.9% | 0/102 | 41.47 | 0.0 |
| **Arm C1 · Ep 2.0 (step 728)** | 2.364 | 2.375 / 2.364 | **0.0044** | 0.0368 | **0.0069** | 0.0124 | 0.9852 | **100.0%** | **0/102** | 45.26 | **0.0** |
| Arm C1+Emo · Ep 1.0 (step 364) | 2.389 | 2.401 / 2.389 | 0.0154 | 0.0322 | 0.0190 | 0.0083 | 0.9854 | 98.9% | 0/102 | 39.49 | 0.0 |
| Arm C1+Emo · Ep 1.5 (step 546) | 2.370 | 2.381 / 2.370 | 0.0181 | **0.0267** | 0.0129 | **0.0063** | 0.9847 | 99.3% | 0/102 | 40.99 | 0.0 |
| **Arm C1+Emo · Ep 2.0 (step 728)** | **2.362** | **2.373 / 2.362** | 0.0137 | 0.0302 | 0.0183 | **0.0063** | 0.9843 | 98.1% | **0/102** | **54.59** | **0.0** |

*Note on `ja_heldout` surface CER (omitted from the summary column above, recorded in `eval/scoreboard_6ckpts.json` as 0.2067–0.3915):* Whisper ASR outputs standard orthography (`私`, `一人`, `サトル君`, `村雨`) whereas the visual-novel scripts write character-specific pronouns and ateji names (`ワタシ`, `わたし`, `１人`, `暁君` read as *Satoru-kun*, `ムラサメ`). On standard Japanese sentences (`emo_ja`), ASR CER is **0.0069–0.0183**. See `eval/EVAL_RESULTS.md` for per-speaker tables and raw transcript comparisons.

### Per-Speaker Breakdown (Ep 2.0 Checkpoints)

| Checkpoint | Speaker | JA Cosine / Top-1 | ZH CER / Top-1 | EN/Mix CER / Top-1 | Emo-JA CER / Top-1 | Emo-ZH CER / Top-1 |
|---|---|---:|---:|---:|---:|---:|
| `arm_c1` Ep 2.0 | `mako` | 0.9873 / 100% | 0.0133 / 100% | 0.0400 / 100% | 0.0000 / 100% | 0.0125 / 100% |
| `arm_c1` Ep 2.0 | `lena` | 0.9843 / 100% | 0.0000 / 100% | 0.0200 / 100% | 0.0069 / 100% | 0.0063 / 100% |
| `arm_c1` Ep 2.0 | `nanami` | 0.9862 / 100% | 0.0000 / 100% | 0.0505 / 100% | 0.0139 / 100% | 0.0185 / 100% |
| `arm_c1_emo` Ep 2.0 | `mako` | 0.9865 / 100% | 0.0139 / 100% | 0.0200 / 100% | 0.0069 / 100% | 0.0063 / 100% |
| `arm_c1_emo` Ep 2.0 | `lena` | 0.9828 / 100% | 0.0205 / 100% | 0.0200 / 100% | 0.0409 / 100% | 0.0063 / 100% |
| `arm_c1_emo` Ep 2.0 | `nanami` | 0.9861 / 100% | 0.0067 / 83.3% | 0.0505 / 100% | 0.0069 / 100% | 0.0063 / 87.5% |

**How to read the comparison:**
- **`Arm C1+Emo` Ep 2.0** achieves the lowest validation loss overall (`2.3624`, including both offline `dt0=2.3732` and streaming `dt24=2.3620`), the lowest Chinese emotion CER (`0.0063`), and a **+20.6% wider Japanese emotional pitch range** (`emo_ja_f0_std` 54.59 Hz vs 45.26 Hz for `Arm C1`).
- **`Arm C1` Ep 2.0** keeps **100.0% 3-speaker top-1 accuracy** across all 102 probes (including `nanami` in Mandarin, where `Arm C1+Emo` shows 1/6 neutral and 1/8 emotional clips scoring slightly closer to another heroine's centroid) and the lowest neutral Mandarin CER (`0.0044`).
- Both checkpoints have **0/102 runaways**, **0.0 preset speaker drift**, and full `tokenizer.json` + `speech_tokenizer` export.

## Training Details

**Data curation (zero scene leakage):**
- **Source audio:** 8,322 raw 48 kHz mono game voice lines (10.40 h) paired with original `.ks.json` scripts (discarding damaged `.lab` files that corrupted `～` into `。`).
- **Acoustic & script screening (S01 → S02):** Removed clips < 1 s or > 16 s, pure punctuation / non-lexical clips, dual-speaker lines, telephone/muffled bandpass audio (172 clips), sine censorship bleeps (7 clips), **baked-in closed-space bathroom & spirit-world reverb** identified from `.ks.json` stage/loopse tags (134 clips across `mako` and `lena`), monologue echo (94 clips), and dual-ASR mismatches (Qwen3-ASR + Whisper rescue). Result: **7,257 clean 24 kHz clips (9.73 h)** split strictly by `game + scene` into 6,107 train / 562 val / 588 test.
- **Cross-lingual mix (8,717 train / 627 val):**
  - 6,107 target heroine Japanese lines (`mako` 2,351, `lena` 1,756, `nanami` 2,000)
  - 1,279 native Mandarin replay clips (AISHELL-3, 30 auxiliary training-only speakers; +44 val)
  - 513 native English replay clips (LibriTTS-R, 25 auxiliary training-only speakers; +21 val)
  - 506 on-policy CustomVoice preset multilingual instruct replay clips (`ono_anna` 182 JA, `vivian` 154 ZH, `serena` 98 ZH, `ryan` 72 EN)
  - 312 gated in-voice pseudo-Mandarin clips (`mako` 100, `lena` 115, `nanami` 97) synthesized by `Qwen3-TTS-12Hz-1.7B-Base` in each heroine's locked speaker vector and filtered by ASR + identity + accent gates.

**Optimisation & trainer:**
- Full fine-tune (`1.917B` trainable parameters), **fp32 master weights** with bf16 autocast; AdamW, lr `5e-6`, cosine schedule (`min_lr_ratio=0.1`, warmup 3%), weight decay `0.01`, grad clip `1.0`, `sub_talker_weight=0.3`, effective batch 32 (micro-batch 24, 364 steps/epoch, 728 total steps), seed `20261215`.
- Language id on 75% of rows (`p_auto_lang=0.25`); Dual-Track streaming augmentation on 50% of batches (`dual_track_prob=0.5`, `dual_track_max_lead=24`); `instruct_dropout=0.30`.
- Fixed multi-speaker CustomVoice trainer based on [starryark's Qwen3-TTS fixes](https://github.com/starryark/tricolour-tts/blob/main/docs/qwen3-tts-finetuning-fixes.md) (fixes upstream `sft_12hz.py` double label shift, sub-talker frame leakage, missing `text_projection`, and speaker-row weight decay), verified by a 20-case Dual-Track equivalence test suite.
- **Compute:** Single NVIDIA H800 PCIe 80 GB (peak VRAM 31.0 GiB). Each 2-epoch arm trained in **7 min 42 s** (462 s).

## Limitations

- **Automatic metrics vs blind human listening:** The scoreboard above comes from automated ASR (Whisper), speaker-encoder cosine similarity, and F0/RMS prosody checks. Both Ep 2.0 checkpoints are published so you can choose by ear between `Arm C1+Emo` (stronger emotional dynamics) and `Arm C1` (slightly tighter speaker separation on `nanami` Mandarin).
- **Emotion distribution is naturally imbalanced:** Heroine emotion labels were kept at 1× natural occurrence without oversampling to protect timbre purity. Rare categories like `jealous_pouty` (6 clips) or `vulnerable_sad` (7 clips) rely heavily on shared CustomVoice instruction transfer; `tense_serious` has 0 direct `nanami` clips and `jealous_pouty` has 0 direct `lena` clips.
- **English has no in-voice pseudo-data:** English pronunciation relies on the 513 LibriTTS-R native replay clips and 72 `ryan` preset clips, so English timbre can occasionally lean slightly toward neutral/base timbre on unfamiliar words.
- **Speaker-encoder cosine numbers (`~0.985`) are close across female anime voices:** Because Qwen3-TTS's speaker encoder clusters high-pitched female anime voices tightly in raw cosine space, top-1 discrimination among the 3 heroines is more informative than the raw cosine value.
- **All-ages source corpus:** Training audio comes exclusively from all-ages Steam releases; explicit R18 segments are excluded.

## Rights and Responsible Use

This is an unofficial fan project with no affiliation to Yuzusoft (ゆずソフト), NekoNyan, Hikari Field, or the voice cast.

- The characters, source audio, scripts, and all related marks belong to their respective owners.
- **No copyright, performer, publicity, or voice rights are granted** by this repository.
- No game audio, raw datasets, or per-clip transcripts are distributed here; only model weights, aggregate counts, and evaluation summaries.
- **AI disclosure:** In mainland China, AI-generated audio must carry an explicit AI label (《人工智能生成合成内容标识办法》, in force since 2025-09-01). Disclose synthetic audio clearly wherever shared.

Do not use this model to:
- impersonate the voice actors or any real person;
- present synthetic output as official material or mislead listeners;
- harm the image of the characters, creators, or voice cast;
- conduct commercial use, harassment, or defamatory content.

Users are solely responsible for lawful use in their jurisdiction. **Rights holders and cast members may contact the repository owner (Hugging Face: `teemola`) for removal, and the repository will be taken down promptly on request.**

Base model weights derive from Qwen3-TTS (Apache-2.0).

## Acknowledgments & Citation

The fixed Qwen3-TTS multi-speaker trainer, language-id / native-replay / pseudo-Mandarin de-accenting recipe, and CustomVoice instruction-replay methodology build directly on [starryark](https://github.com/starryark)'s open-source `makise-kurisu-tts`, `tricolour-tts`, and `bangdream-tts` projects.

```bibtex
@misc{yuzusoft_qwen3_tts_2026,
  title  = {Yuzusoft character voices (Hitachi Mako, Lena Liechtenauer, Arihara Nanami): a cross-lingual Qwen3-TTS CustomVoice fine-tune},
  author = {teemola},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b}}
}
@article{qwen3tts2026,
  title   = {Qwen3-TTS Technical Report},
  journal = {arXiv preprint arXiv:2601.15621},
  year    = {2026}
}
```
