# Fine-tuning Qwen3-TTS: Upstream `sft_12hz.py` Fixes, CustomVoice Preservation, and Dual-Track Streaming Alignment

This project's trainer (`train/train_sft.py`) builds on [starryark](https://github.com/starryark)'s fixed multi-speaker Qwen3-TTS trainer (`makise-kurisu-tts` / `tricolour-tts`) and extends it with **Dual-Track text-lead streaming augmentation** and **`instruct_dropout`** for real-time local agent deployment.

## 1. Four Silent Bugs Fixed Over Upstream `sft_12hz.py`

Upstream `QwenLM/Qwen3-TTS` `finetuning/sft_12hz.py` (`qwen-tts==0.1.1`) fails silently on 1.7B models: nothing crashes and training loss still drops, but output quality degrades. `train/train_sft.py` corrects all four:

| # | Upstream Bug | Failure Mode | Fix in `train/train_sft.py` |
|---|---|---|---|
| 1 | **Double label shift** | Labels are shifted manually AND shifted again inside the causal LM loss, teaching the talker to predict 2 frames ahead. | `--label_alignment fixed` aligns labels exactly 1 step ahead of the input frame. |
| 2 | **Sub-talker frame leakage** | Code predictor receives the hidden state of the frame being predicted instead of the preceding state. | Shifts sub-talker conditioning to match inference-time autoregressive decoding. |
| 3 | **Missing `text_projection`** | Text token embeddings bypass the projection layer expected by the talker. | `--text_projection on` runs the exact inference projection path. |
| 4 | **Speaker embedding decay** | Locked speaker vectors in `codec_embedding` drift under AdamW weight decay. | Zeroes gradient and excludes frozen speaker rows from weight decay; verified at reload (`preset_max_drift = 0.0`). |

## 2. Multi-Speaker CustomVoice & Preset Preservation

Rather than fine-tuning `Qwen3-TTS-12Hz-1.7B-Base`, this project starts from `Qwen3-TTS-12Hz-1.7B-CustomVoice`:

- Target heroines are assigned explicit unused rows (`mako=3020`, `lena=3021`, `nanami=3022`), guarded by range checks in `train/train_sft.py` so they can never collide with upstream presets or special codec tokens.
- Auxiliary native-replay speakers (30 AISHELL-3 Mandarin + 25 LibriTTS-R English) are mapped to training-only rows and stripped cleanly from the exported `config.json` `spk_id` table.
- 506 on-policy preset multilingual instruct clips (`ono_anna`, `vivian`, `serena`, `ryan`) keep the shared instruction-following space calibrated while the 9 preset rows themselves stay frozen.

## 3. Dual-Track Streaming Alignment (`lead <= 24`) & `instruct_dropout`

Real-time conversational TTS engines (such as Swift/MLX Dual-Track streaming) feed text tokens incrementally ahead of codec frames (`lead = 16` or `24` tokens) rather than prefilling the entire utterance up front. Training purely with full-prefill (`non_streaming`) layouts creates a train/inference mismatch that shows up as flat prosody or early stops during streaming.

`train/train_sft.py` resolves this directly during SFT:

- **Mixed Dual-Track sampling (`--dual_track_prob 0.5 --dual_track_max_lead 24`):** 50% of training samples use the standard full-prefill layout (`non_streaming`) and 50% sample a Dual-Track text-lead layout spanning `lead=0`, `lead ∈ [1..15]`, `lead=16`, and `lead=24`.
- **Multi-mode validation logging:** Every 100 steps, validation reports `val_loss` alongside explicit breakdowns for `val_loss_dt0` (offline), `val_loss_dt16`, and `val_loss_dt24` (streaming). On both arms, `dt24` converged cleanly below `dt0` (`2.3620` vs `2.3732` at step 700 on `Arm C1+Emo`).
- **Instruction dropout (`--instruct_dropout 0.30`):** Randomly drops the `instruct` prompt on 30% of instructed rows during training so the model never relies on an instruction being present to maintain character timbre.
- **Tokenizer export:** Every saved checkpoint writes a full `tokenizer.json` alongside `vocab.json` and `merges.txt` so downstream MLX / Swift runtimes load directly without Python repacking.

## 4. Automated Verification

Run the 20-case equivalence and guard suite before any training run:

```bash
python train/test_dual_track_equivalence.py
```

It verifies:
1. Exact `N - L == F` frame alignment across 20 distinct Dual-Track & non-streaming layouts;
2. Mixed-batch forward/backward finite loss and gradient norms;
3. Multi-mode validation keys (`val_loss_dt0`, `val_loss_dt16`, `val_loss_dt24`);
4. Sampling distribution histogram and `instruct_dropout` rate;
5. Negative-control rejection of 5 out-of-range or colliding speaker row assignments.
