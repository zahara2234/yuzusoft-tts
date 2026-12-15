---
base_model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
pipeline_tag: text-to-speech
library_name: qwen-tts
---

# Arm C1 (No-Heroine-Instruct Baseline) · Epoch 2.0 (`checkpoint-step-728`)

This subfolder contains the **paired baseline checkpoint (`Arm C1`, Epoch 2.0 / step 728)** of [`teemola/yuzusoft-qwen3-tts-1.7b`](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b).

- **Speakers:** `mako` (row 3020, 常陸茉子), `lena` (row 3021, レナ・リヒテナウアー), `nanami` (row 3022, 在原七海) + all 9 upstream CustomVoice presets untouched (`preset_max_drift = 0.0`).
- **Training difference vs `arm_c1_emo_checkpoint-step-728`:** Exact same 8,717 training clips, with empty `instruct=""` on all 6,107 heroine rows. Emotion instruction support transfers zero-shot via the 506 on-policy preset multilingual instruct replay clips.
- **Key metrics (102-probe suite):** Val loss `2.3644` (Dual-Track `dt24=2.3644`), ZH CER `0.0044`, Emo-JA CER `0.0069`, EN/Mix CER `0.0368`, 3-speaker top-1 `100.0%` across all 102 probes, `0/102` runaways, Emo-JA F0 std `45.26 Hz`.
- **Load with:**
  ```python
  Qwen3TTSModel.from_pretrained(
      "teemola/yuzusoft-qwen3-tts-1.7b",
      subfolder="arm_c1_checkpoint-step-728",
      device_map="cuda",
      dtype=torch.bfloat16,
  )
  ```

See the [root model card](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b) for full usage instructions, evaluation tables, limitations, and rights notice.
