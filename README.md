# Yuzusoft character-voice TTS (柚子社 / ゆずソフト): 3 heroines in Japanese, Mandarin and English with emotion control on Qwen3-TTS

**English** · [简体中文](README.zh-CN.md)

**Yuzusoft character-voice TTS: 3 voices — Hitachi Mako (常陸茉子 / 常陆茉子) and Lena Liechtenauer (レナ・リヒテナウアー / 蕾娜·列支敦瑙尔) from *Senren * Banka* (千恋*万花), and Arihara Nanami (在原七海) from *RIDDLE JOKER*. They speak Japanese, Mandarin Chinese and English with no reference audio, accept natural-language emotion/style `instruct`, and are aligned for low-latency Dual-Track streaming. Built on `Qwen3-TTS-12Hz-1.7B-CustomVoice`. Unofficial fan project, not affiliated with Yuzusoft (ゆずソフト), NekoNyan, Hikari Field, or the voice cast.**

- **Use it:** `pip install qwen-tts transformers==4.57.3`, load `teemola/yuzusoft-qwen3-tts-1.7b` with `subfolder="arm_c1_emo_checkpoint-step-728"`, and call a voice by its speaker id (`mako`, `lena`, `nanami`) ([example](#use-the-model)).
- **Rules:** Generated audio is synthetic — label it as AI-generated wherever shared. No commercial use and no impersonation of the voice cast or studios. The model is taken down on rights-holder or cast request ([details](#rights-and-responsible-use)).

This repository holds the complete, reproducible pipeline, experiment logs, and cloud environment kit — from raw game voice screening to the trained Epoch-2.0 checkpoints:
- acoustic, script-tag, closed-space reverb, sine-bleep, and dual-ASR curation (`data_pipeline/`);
- two-stage high-purity Japanese emotion annotation across 13 categories (`data_pipeline/s09_freeze_emo_labels.py`, `training_data/emo_instruct_schema.json`);
- fixed multi-speaker `CustomVoice` full fine-tuning with Dual-Track streaming augmentation (`lead <= 24`), preset preservation, and `instruct_dropout=0.30` (`train/train_sft.py`, verified by 20 equivalence tests in `train/test_dual_track_equivalence.py`);
- paired single-variable `Arm C1` vs `Arm C1+Emo` evaluation across 6 checkpoints and 102 multilingual/emotion probes (`eval/EVAL_RESULTS.md`);
- reproducible Docker image, 90-second AutoDL/RunPod `uv` bootstrap, multi-threaded ModelScope downloader, and low-RAM Xet uploader (`docker/`, `docs/environment-backup.md`).

| | |
|---|---|
| **Model** | [teemola/yuzusoft-qwen3-tts-1.7b](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b) — `arm_c1_emo_checkpoint-step-728` (recommended) and `arm_c1_checkpoint-step-728` (no-heroine-instruct baseline) |
| **Model Card** | [`release/MODEL_CARD.md`](release/MODEL_CARD.md) |
| **Results** | [`eval/EVAL_RESULTS.md`](eval/EVAL_RESULTS.md) · [`eval/scoreboard_6ckpts.json`](eval/scoreboard_6ckpts.json) |
| **Fine-tuning Guide** | [Upstream `sft_12hz.py` bug fixes & Dual-Track CustomVoice training](docs/qwen3-tts-finetuning-fixes.md) |
| **Cloud Env Backup** | [AutoDL snapshot, Dockerfile, `uv` bootstrap & low-RAM HF upload](docs/environment-backup.md) |
| **Recipe Lineage** | Built on [starryark](https://github.com/starryark)'s [makise-kurisu-tts](https://github.com/starryark/makise-kurisu-tts), [tricolour-tts](https://github.com/starryark/tricolour-tts), and [bangdream-tts](https://github.com/starryark/bangdream-tts) trainer fixes and de-accenting recipe |

**Voices:**

| `speaker` | Row | Character | 中文名 | Source Title | Clean JA Data (kept / train) | Emo-tagged Train Rows |
|---|---:|---|---|---|---:|---:|
| `mako` | 3020 | 常陸茉子 (Hitachi Mako) | 常陆茉子 | *Senren * Banka* (千恋*万花) | 2,792 clips · 3.62 h (2,351) | 125 |
| `lena` | 3021 | レナ・リヒテナウアー (Lena Liechtenauer) | 蕾娜·列支敦瑙尔 | *Senren * Banka* (千恋*万花) | 2,105 clips · 2.77 h (1,756) | 154 |
| `nanami` | 3022 | 在原七海 (Arihara Nanami) | 在原七海 | *RIDDLE JOKER* | 2,360 clips · 3.34 h (2,000) | 118 |

All 9 upstream `CustomVoice` preset voices (`vivian`, `serena`, `ono_anna`, `ryan`, `uncle_fu`, `aiden`, `sohee`, `eric`, `dylan`) are preserved in the checkpoint with `0.0` weight drift.

## Use the model

```python
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel   # pip install qwen-tts transformers==4.57.3

tts = Qwen3TTSModel.from_pretrained(
    "teemola/yuzusoft-qwen3-tts-1.7b",
    subfolder="arm_c1_emo_checkpoint-step-728",   # or "arm_c1_checkpoint-step-728"
    device_map="cuda",
    dtype=torch.bfloat16,
)

# 1. Japanese with emotion instruction
wavs, sr = tts.generate_custom_voice(
    text="そんなこと言われたら……ちょっと、照れてしまいますよ。",
    speaker="mako",                  # "mako" | "lena" | "nanami"
    language="Japanese",             # "Japanese" | "Chinese" | "English"
    instruct="少し照れながらも、嬉しさを隠せない柔らかな声で話す",
)
sf.write("mako_ja.wav", wavs[0], sr)

# 2. Native-accent Mandarin (no reference audio needed)
wavs, sr = tts.generate_custom_voice(
    text="今天上午九点，我们在车站门口集合，顺便把资料交接一下。",
    speaker="nanami",
    language="Chinese",
    instruct="",
)
sf.write("nanami_zh.wav", wavs[0], sr)
```

From mainland China, set `HF_ENDPOINT=https://hf-mirror.com` before calling `from_pretrained`.

**Usage notes:**
- **Always pass `language`.** Explicit language ids (`p_auto_lang=0.25` during training) keep Mandarin and English free of a Japanese accent.
- **Keep stochastic sampling enabled** (temperature ~0.75–0.9, top-k 50). Greedy decoding makes codec LMs loop.
- **Apple Silicon / MLX:** Both checkpoint folders already contain `tokenizer.json` and `speech_tokenizer/`, ready for direct MLX 8-bit conversion (~2.9 GB) and Dual-Track streaming inference (`lead=16/24`).

## Why this recipe

Standard fine-tuning of Qwen3-TTS on Japanese visual-novel lines runs into four predictable failure modes:

1. **Silent trainer bugs in upstream `sft_12hz.py`:** Double-shifted talker labels, sub-talker frame leakage, missing `text_projection`, and weight decay on speaker embeddings. `train/train_sft.py` fixes all four ([details](docs/qwen3-tts-finetuning-fixes.md)).
2. **Baked-in room acoustics and censorship effects in game audio:** Script-level inspection of `.ks.json` `stage` / `loopse` fields uncovered 134 bathroom and spirit-world lines in *Senren * Banka* with permanently baked closed-space reverb (alongside 172 telephone/muffled lines, 94 monologue echo lines, and 7 sine bleeps). Screening them out before training keeps generated voices dry and close-mic.
3. **Japanese accent leaking into Mandarin and English:** Mixing 6,107 clean Japanese heroine rows with 1,792 native Mandarin/English replay rows (AISHELL-3 + LibriTTS-R across 55 auxiliary training-only speakers), 506 on-policy CustomVoice preset multilingual instruct rows, and 312 gated in-voice pseudo-Mandarin rows keeps Mandarin CER at `0.0044–0.0137` while preserving each heroine's timbre.
4. **Offline-vs-streaming train/inference mismatch:** Training 50% of batches with Dual-Track text-lead layouts (`lead ∈ {0, 1..24}`) aligns the model for real-time incremental streaming without degrading full-prefill quality (`dt24` val loss `2.3620` vs `dt0` `2.3732`).

## Results

Both arms were trained for 2 epochs (728 steps, 7 min 42 s each on 1× NVIDIA H800 80 GB, peak VRAM 31.0 GiB) from identical rows, audio, and seed (`20261215`). All 6 checkpoints (Ep 1.0 / 1.5 / 2.0) were evaluated on the same 102-probe suite:

| Checkpoint | Val Loss ↓ | Val `dt0` / `dt24` ↓ | ZH CER ↓ | EN/Mix CER ↓ | Emo-JA CER ↓ | Emo-ZH CER ↓ | Speaker Cosine ↑ | 3-Spk Top-1 ↑ | Runaways ↓ | Emo-JA F0 std (Hz) ↑ | Preset Drift |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm C1 · Ep 1.0 (364) | 2.385 | 2.396 / 2.385 | **0.0044** | 0.0297 | 0.0116 | 0.0083 | 0.9854 | **100.0%** | 0/102 | 46.25 | 0.0 |
| Arm C1 · Ep 1.5 (546) | 2.371 | 2.382 / 2.371 | 0.0068 | 0.0470 | 0.0229 | 0.0082 | 0.9849 | 97.9% | 0/102 | 41.47 | 0.0 |
| **Arm C1 · Ep 2.0 (728)** | 2.364 | 2.375 / 2.364 | **0.0044** | 0.0368 | **0.0069** | 0.0124 | 0.9852 | **100.0%** | **0/102** | 45.26 | **0.0** |
| Arm C1+Emo · Ep 1.0 (364) | 2.389 | 2.401 / 2.389 | 0.0154 | 0.0322 | 0.0190 | 0.0083 | 0.9854 | 98.9% | 0/102 | 39.49 | 0.0 |
| Arm C1+Emo · Ep 1.5 (546) | 2.370 | 2.381 / 2.370 | 0.0181 | **0.0267** | 0.0129 | **0.0063** | 0.9847 | 99.3% | 0/102 | 40.99 | 0.0 |
| **Arm C1+Emo · Ep 2.0 (728)** | **2.362** | **2.373 / 2.362** | 0.0137 | 0.0302 | 0.0183 | **0.0063** | 0.9843 | 98.1% | **0/102** | **54.59** | **0.0** |

See [`eval/EVAL_RESULTS.md`](eval/EVAL_RESULTS.md) for per-speaker breakdowns across all 5 probe categories, validation curves, and the note explaining orthographic differences on `ja_heldout` raw CER.

## Repository layout

```
.
├── README.md                          # English documentation (this file)
├── README.zh-CN.md                    # Simplified Chinese documentation
├── llms.txt                           # Concise machine-readable repository index
├── CITATION.cff                       # Citation metadata
├── LICENSE                            # Apache-2.0 (code only)
├── release/
│   ├── MODEL_CARD.md                  # Hugging Face root model card
│   ├── MODEL_CARD_arm_c1_emo.md       # Subfolder card for arm_c1_emo_checkpoint-step-728
│   └── MODEL_CARD_arm_c1.md           # Subfolder card for arm_c1_checkpoint-step-728
├── docs/
│   ├── qwen3-tts-finetuning-fixes.md  # 4 upstream bug fixes + CustomVoice & Dual-Track extensions
│   └── environment-backup.md          # AutoDL snapshot, Dockerfile, uv bootstrap & low-RAM HF upload
├── training_data/
│   ├── DATASET_SUMMARY.json           # Aggregate counts, drop stats, splits & mix (no transcripts/audio)
│   └── emo_instruct_schema.json       # 13 Japanese emotion instruction definitions & speaker counts
├── eval/
│   ├── EVAL_RESULTS.md                # Full 6-checkpoint experimental report
│   ├── scoreboard_6ckpts.json         # Machine-readable probe metrics
│   ├── ft_02_train_arm_c1*.json       # Training run metadata & timing reports
│   └── arm_c1*_val_log.jsonl          # Validation loss curves (total / dt0 / dt16 / dt24)
├── data_pipeline/                     # Local acoustic screening, dual-ASR, scene split & emotion freeze
├── train/                             # Fixed trainer, replay/pseudo-ZH builders, codec encoder & eval suite
└── docker/                            # Dockerfile, pinned requirements, bootstrap_autodl.sh, ModelScope/HF tools
```

*No copyrighted game audio, raw datasets, or per-clip transcripts are included in this repository.*

## Reproducing the training environment

Full details in [`docs/environment-backup.md`](docs/environment-backup.md). Quick start on any fresh AutoDL / RunPod CUDA 12.4 instance:

```bash
git clone https://github.com/ChainFoxBot/yuzusoft-tts.git
cd yuzusoft-tts
bash docker/bootstrap_autodl.sh --work ./work
YUZU_WORK=./work bash train/run_autodl_pipeline.sh all
```

To build a portable Docker image (also available as a manual GitHub Actions workflow in `.github/workflows/build-train-image.yml`):

```bash
docker build -t yuzusoft-tts-train:cu124 -f docker/Dockerfile .
```

## Rights and responsible use

This is an unofficial fan project with no affiliation to Yuzusoft (ゆずソフト), NekoNyan, Hikari Field, or the voice cast.

- Code in this repository is licensed under [Apache-2.0](LICENSE).
- The characters, source game audio, scripts, and related marks belong to their respective owners; **no copyright, performer, publicity, or voice rights are granted**.
- Label all synthetic audio as AI-generated (required in mainland China under 《人工智能生成合成内容标识办法》 since 2025-09-01).
- Do not use for commercial purposes, voice-actor impersonation, misleading official attribution, or harm to the characters or cast.
- Rights holders and cast members may contact `teemola` on Hugging Face for immediate model removal.
