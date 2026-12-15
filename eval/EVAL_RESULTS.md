# Evaluation Results: Arm C1 vs Arm C1+Emo (6 Checkpoints)

This record covers the paired single-variable fine-tuning experiment run on 2026-12-15 on a single NVIDIA H800 PCIe 80 GB GPU.

## 1. Experiment Design

Both arms share the **exact same 8,717 training rows, 627 validation rows, speaker vectors, random seed (`20261215`), and hyperparameters**:

- **Base checkpoint:** `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- **Optimisation:** Full fine-tune (`1.917B` trainable params), fp32 master weights + bf16 autocast, AdamW, `lr=5e-6`, cosine decay (`min_lr_ratio=0.1`, warmup 3%), weight decay `0.01`, effective batch `32` (micro-batch `24`, 364 steps/epoch, 728 total steps), `sub_talker_weight=0.3`.
- **Streaming & multilingual controls:** `p_auto_lang=0.25`, `dual_track_prob=0.5`, `dual_track_max_lead=24`, `instruct_dropout=0.30`.
- **Single manipulated variable:**
  - **`Arm C1`:** All 6,107 heroine Japanese rows have `instruct=""`. Only the 506 on-policy preset replay rows (`ono_anna`, `vivian`, `serena`, `ryan`) carry emotion/style instructions.
  - **`Arm C1+Emo`:** 397 strictly vetted heroine Japanese rows (`mako` 125, `lena` 154, `nanami` 118 across 13 emotion categories, Stage-2 probability ≥ 0.65, 1× natural occurrence) carry Japanese `instruct` strings. All other 8,320 rows are byte-for-byte identical.
- **Checkpoints saved per arm:** Ep 1.0 (`step 364`), Ep 1.5 (`step 546`), Ep 2.0 (`step 728`).
- **Wall clock & peak VRAM:** `Arm C1` = 461.7 s (31.01 GiB peak); `Arm C1+Emo` = 462.9 s (31.01 GiB peak).

## 2. Validation Loss Curves (Offline `dt0` vs Streaming `dt16` / `dt24`)

Validation evaluates the held-out 627-clip set (562 zero-scene-overlap Japanese heroine clips + 44 AISHELL-3 ZH + 21 LibriTTS-R EN) under both non-streaming (`dt0`) and Dual-Track streaming (`dt16`, `dt24`) layouts:

| Step (Epoch) | Arm C1 Val Total | Arm C1 `dt0` | Arm C1 `dt24` | Arm C1+Emo Val Total | Arm C1+Emo `dt0` | Arm C1+Emo `dt24` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 (0.275) | 2.4688 | 2.4782 | 2.4689 | 2.4643 | 2.4750 | 2.4642 |
| 200 (0.549) | 2.4222 | 2.4341 | 2.4223 | 2.4243 | 2.4363 | 2.4244 |
| 300 (0.824) | 2.3855 | 2.3971 | 2.3860 | 2.3895 | 2.3986 | 2.3897 |
| 400 (1.099) | 2.3853 | 2.3958 | 2.3854 | 2.3893 | 2.4007 | 2.3888 |
| 500 (1.374) | 2.3760 | 2.3856 | 2.3761 | 2.3814 | 2.3932 | 2.3820 |
| 600 (1.648) | 2.3683 | 2.3795 | 2.3682 | 2.3657 | 2.3764 | 2.3657 |
| 700 (1.923) | 2.3644 | 2.3749 | 2.3644 | **2.3624** | **2.3732** | **2.3620** |

Both arms decrease monotonically through Ep 2.0 with no overfitting inflection, and Dual-Track streaming loss (`dt24`) tracks slightly below offline `dt0` throughout.

## 3. Six-Checkpoint Probe Scoreboard (102 Probes Each, 612 Total Renders)

Each checkpoint is reloaded from saved BF16 weights and verified for:
1. `spk_id` mapping (`mako=3020`, `lena=3021`, `nanami=3022`),
2. `tokenizer.json` + `speech_tokenizer` completeness,
3. Zero preset speaker row drift (`preset_max_drift = 0.0`).

Then 102 probes (34 × 3 heroines: 6 `ja_heldout`, 6 `zh_neutral`, 6 `en_mix`, 8 `emo_ja`, 8 `emo_zh`) are synthesized and scored with `faster-whisper-large-v3-turbo`, `Qwen3-TTS-12Hz-1.7B-Base` speaker encoder, and F0/RMS prosody extractors:

| Checkpoint | `zh_cer` ↓ | `en_cer` ↓ | `emo_ja_cer` ↓ | `emo_zh_cer` ↓ | `ja_heldout` raw CER* | `sim_ja` ↑ | `sim_zh` ↑ | `sim_en` ↑ | 3-Spk Top-1 ↑ | Runaways ↓ | `emo_ja_f0_std` ↑ | `emo_zh_f0_std` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_c1` · 364 (Ep 1.0) | **0.0044** | 0.0297 | 0.0116 | 0.0083 | 0.3915 | 0.9854 | 0.9835 | 0.9869 | **1.0000** | 0 | 46.25 | **52.62** |
| `arm_c1` · 546 (Ep 1.5) | 0.0068 | 0.0470 | 0.0229 | 0.0082 | 0.2688 | 0.9847 | 0.9835 | 0.9854 | 0.9793 | 0 | 41.47 | 48.58 |
| **`arm_c1` · 728 (Ep 2.0)** | **0.0044** | 0.0368 | **0.0069** | 0.0124 | 0.3669 | **0.9859** | 0.9832 | **0.9867** | **1.0000** | **0** | 45.26 | 47.43 |
| `arm_c1_emo` · 364 (Ep 1.0) | 0.0154 | 0.0322 | 0.0190 | 0.0083 | 0.2483 | 0.9857 | **0.9839** | 0.9867 | 0.9889 | 0 | 39.49 | 45.22 |
| `arm_c1_emo` · 546 (Ep 1.5) | 0.0181 | **0.0267** | 0.0129 | **0.0063** | 0.3059 | 0.9851 | 0.9827 | 0.9863 | 0.9926 | 0 | 40.99 | 38.61 |
| **`arm_c1_emo` · 728 (Ep 2.0)** | 0.0137 | 0.0302 | 0.0183 | **0.0063** | **0.2067** | 0.9851 | 0.9828 | 0.9854 | 0.9805 | **0** | **54.59** | 47.85 |

### *Why `ja_heldout` raw surface CER is higher than `emo_ja` CER

Inspecting the actual Whisper hypotheses on `ja_heldout` confirms the inflation is almost entirely **orthographic** (visual-novel spelling vs Whisper's standard kanji/katakana) rather than mispronunciation:
- `ワタシは、有地さんのことが……` → Whisper outputs `私は有地さんのことが…` (katakana vs kanji first-person pronoun)
- `………。暁君` (protagonist's kanji `暁` is read *Satoru* in *RIDDLE JOKER*) → Whisper outputs `サトル君…` (pronunciation is 100% accurate, surface CER = `1.500` on a 2-character reference!)
- `ムラサメちゃん` → `村雨ちゃん`, `１人` → `一人`, `欲しかった` → `ほしかった`.

On standard Japanese prose without game ateji (`emo_ja`), Whisper CER is **0.0069–0.0183**.

## 4. Per-Speaker × Category Breakdown (Ep 2.0 Checkpoints)

### `arm_c1_checkpoint-step-728` (Baseline Ep 2.0)

| Speaker | `ja_heldout` (sim / top1) | `zh_neutral` (cer / sim / top1) | `en_mix` (cer / sim / top1) | `emo_ja` (cer / sim / top1) | `emo_zh` (cer / sim / top1) |
|---|---|---|---|---|---|
| `mako` | 0.9873 / 100.0% | 0.0133 / 0.9841 / 100.0% | 0.0400 / 0.9874 / 100.0% | 0.0000 / 0.9879 / 100.0% | 0.0125 / 0.9864 / 100.0% |
| `lena` | 0.9843 / 100.0% | 0.0000 / 0.9835 / 100.0% | 0.0200 / 0.9868 / 100.0% | 0.0069 / 0.9878 / 100.0% | 0.0063 / 0.9808 / 100.0% |
| `nanami` | 0.9862 / 100.0% | 0.0000 / 0.9820 / 100.0% | 0.0505 / 0.9858 / 100.0% | 0.0139 / 0.9855 / 100.0% | 0.0185 / 0.9827 / 100.0% |

### `arm_c1_emo_checkpoint-step-728` (Emotion-Supervised Ep 2.0)

| Speaker | `ja_heldout` (sim / top1) | `zh_neutral` (cer / sim / top1) | `en_mix` (cer / sim / top1) | `emo_ja` (cer / sim / top1) | `emo_zh` (cer / sim / top1) |
|---|---|---|---|---|---|
| `mako` | 0.9865 / 100.0% | 0.0139 / 0.9833 / 100.0% | 0.0200 / 0.9848 / 100.0% | 0.0069 / 0.9849 / 100.0% | 0.0063 / 0.9849 / 100.0% |
| `lena` | 0.9828 / 100.0% | 0.0205 / 0.9837 / 100.0% | 0.0200 / 0.9855 / 100.0% | 0.0409 / 0.9847 / 100.0% | 0.0063 / 0.9818 / 100.0% |
| `nanami` | 0.9861 / 100.0% | 0.0067 / 0.9814 / 83.3% | 0.0505 / 0.9858 / 100.0% | 0.0069 / 0.9860 / 100.0% | 0.0063 / 0.9815 / 87.5% |

## 5. Selection Summary

Both Ep 2.0 checkpoints were uploaded to `teemola/yuzusoft-qwen3-tts-1.7b`:
- **Default recommendation:** `arm_c1_emo_checkpoint-step-728` — lowest validation loss (`2.3624`), best Chinese emotion CER (`0.0063`), and strongest Japanese emotional F0 dynamics (`54.59 Hz` vs `45.26 Hz`).
- **Paired baseline:** `arm_c1_checkpoint-step-728` — 100.0% 3-speaker top-1 separation across every probe category and lowest neutral Mandarin CER (`0.0044`), retained for direct A/B listening and downstream MLX 8-bit comparison.
