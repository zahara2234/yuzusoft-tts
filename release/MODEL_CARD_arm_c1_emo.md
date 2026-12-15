---
base_model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
pipeline_tag: text-to-speech
library_name: qwen-tts
---

# Arm C1+Emo · Epoch 2.0 (`checkpoint-step-728`)

This subfolder contains the **recommended default checkpoint (`Arm C1+Emo`, Epoch 2.0 / step 728)** of [`teemola/yuzusoft-qwen3-tts-1.7b`](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b).

- **Speakers:** `mako` (row 3020, 常陸茉子), `lena` (row 3021, レナ・リヒテナウアー), `nanami` (row 3022, 在原七海) + all 9 upstream CustomVoice presets untouched (`preset_max_drift = 0.0`).
- **Training difference vs `arm_c1_checkpoint-step-728`:** Exact same 8,717 training clips, with **397 strictly vetted Japanese emotion `instruct` annotations** across 13 emotion categories on heroine rows (`instruct_dropout=0.30`, 1× natural occurrence).
- **Key metrics (102-probe suite):** Val loss `2.3624` (lowest of all 6 checkpoints; Dual-Track `dt24=2.3620`), ZH CER `0.0137`, Emo-ZH CER `0.0063`, EN/Mix CER `0.0302`, 3-speaker top-1 `98.1%`, `0/102` runaways, Emo-JA F0 std `54.59 Hz` (+20.6% vs `Arm C1`).
- **Load with:**
  ```python
  Qwen3TTSModel.from_pretrained(
      "teemola/yuzusoft-qwen3-tts-1.7b",
      subfolder="arm_c1_emo_checkpoint-step-728",
      device_map="cuda",
      dtype=torch.bfloat16,
  )
  ```

See the [root model card](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b) for full usage instructions, emotion prompts, evaluation tables, limitations, and rights notice.
