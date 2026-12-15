#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Yuzusoft 3-Heroine (mako=3020, lena=3021, nanami=3022) Qwen3-TTS-1.7B Full FT
# AutoDL H800-80GB / A800-80GB End-to-End Orchestrator
#
# Usage:
#   bash run_autodl_pipeline.sh smoke    # Step-0: env check + 10-step throughput/reload smoke (~5 min)
#   bash run_autodl_pipeline.sh prep     # Replay + R-set + Pseudo-ZH + Speaker tables + Content-hashed codes
#   bash run_autodl_pipeline.sh c1       # Arm C1 (CustomVoice Full FT, no heroine instruct)
#   bash run_autodl_pipeline.sh c1_emo   # Arm C1+Emo (Exact same data + 397 strict heroine JA instructs)
#   bash run_autodl_pipeline.sh eval     # Two-stage funnel eval on all checkpoints
#   bash run_autodl_pipeline.sh all      # Full sequence with hard wall-clock budget guard
# ==============================================================================

export YUZU_WORK="${YUZU_WORK:-$(pwd)/work}"
export TRI_POD_WORK="${YUZU_WORK}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${YUZU_WORK}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MAX_WALL_MIN="${MAX_WALL_MIN:-180}"   # Hard 3-hour budget watchdog (~¥25-¥35 on H800)

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${YUZU_WORK}/logs"
mkdir -p "${LOG_DIR}" "${HF_HOME}"

START_TS=$(date +%s)
check_budget() {
  local now=$(date +%s)
  local elapsed=$(( (now - START_TS) / 60 ))
  if [ "${elapsed}" -ge "${MAX_WALL_MIN}" ]; then
    echo "[WATCHDOG] Elapsed ${elapsed}m >= MAX_WALL_MIN=${MAX_WALL_MIN}m -> halting safely!"
    exit 124
  fi
  echo "[WATCHDOG] Elapsed ${elapsed}m / ${MAX_WALL_MIN}m"
}

step_prep() {
  check_budget
  echo "=== [1/4] Native Mandarin (AISHELL-3) + English (LibriTTS-R) Replay ==="
  if [ ! -f "${YUZU_WORK}/replay/replay_rows.jsonl" ]; then
    python "${CODE_DIR}/p05_replay.py" --zh_hours 1.6 --en_hours 0.8 --zh_speakers 30 --en_speakers 25 --seed 0
  fi

  check_budget
  echo "=== [2/4] Locked Speaker Tables (Base speaker_encoder) ==="
  if [ ! -f "${YUZU_WORK}/qwen/speaker_table.pt" ]; then
    python "${CODE_DIR}/y02_make_speaker_tables.py" \
      --work "${YUZU_WORK}" \
      --aux_json "${YUZU_WORK}/replay/aux_speakers.json" \
      --out_target "${YUZU_WORK}/qwen/speaker_table.pt" \
      --out_aux "${YUZU_WORK}/qwen/aux_speaker_table.pt"
  fi

  check_budget
  echo "=== [3/4] Preset Multilingual Instruct Replay (R) + Gated Self-Voice Mandarin (Pseudo-ZH) ==="
  python "${CODE_DIR}/y03_gen_r_and_pseudo_zh.py" \
    --work "${YUZU_WORK}" \
    --speaker_table "${YUZU_WORK}/qwen/speaker_table.pt" \
    --r_per_pair 14 \
    --pseudo_texts_per_spk 190 \
    --pseudo_cap 140 \
    --batch 16

  check_budget
  echo "=== [4/4] Assemble Paired Single-Variable Manifests + Content-Hashed 12Hz Codec Encoding ==="
  python "${CODE_DIR}/y04_assemble_arms.py" --work "${YUZU_WORK}"
  for split in arm_c1_train arm_c1_emo_train val; do
    python "${CODE_DIR}/y01_encode_codes.py" \
      --in "${YUZU_WORK}/manifests/${split}_rows.jsonl" \
      --out "${YUZU_WORK}/qwen/${split}_with_codes.jsonl" \
      --cache "${YUZU_WORK}/qwen/codes_cache.jsonl" \
      --batch 32
  done
}

step_smoke() {
  check_budget
  echo "=== [STEP-0 SMOKE] 120-row 1-epoch throughput + BF16 save/reload + tokenizer.json verification ==="
  python "${CODE_DIR}/train_sft.py" \
    --init_model_path "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" \
    --mode full --full_dtype fp32 --optimizer adamw --lr 5e-6 --weight_decay 0.01 \
    --train_jsonl "${YUZU_WORK}/qwen/arm_c1_emo_train_with_codes.jsonl" \
    --val_jsonl "${YUZU_WORK}/qwen/val_with_codes.jsonl" \
    --max_train_samples 128 --epochs 1 --effective_batch 32 --batch_size auto \
    --speaker_table "${YUZU_WORK}/qwen/speaker_table.pt" \
    --aux_speaker_table "${YUZU_WORK}/qwen/aux_speaker_table.pt" \
    --preset_speakers "vivian,serena,ono_anna,ryan" \
    --expect_speakers "mako,lena,nanami" \
    --spk_row0 3020 --p_auto_lang 0.25 \
    --dual_track_prob 0.5 --dual_track_max_lead 24 --instruct_dropout 0.30 \
    --max_frames 400 --attn sdpa --label_alignment fixed --text_projection on \
    --eval_every 4 --log_every 1 --name smoke_step0
  python "${CODE_DIR}/y05_eval_suite.py" \
    --ckpt "${YUZU_WORK}/runs/smoke_step0/checkpoint-epoch-0" \
    --work "${YUZU_WORK}" \
    --speaker_table "${YUZU_WORK}/qwen/speaker_table.pt" \
    --out "${YUZU_WORK}/eval/smoke_step0" --mode funnel
}

run_arm() {
  local arm_name="$1"
  local train_jsonl="$2"
  check_budget
  echo "=== [TRAIN] ${arm_name} (Full FT fp32 master + bf16 autocast, Dual-Track 50%, save at 1.0/1.5/2.0 ep) ==="
  python "${CODE_DIR}/train_sft.py" \
    --init_model_path "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" \
    --mode full --full_dtype fp32 --optimizer adamw \
    --lr 5e-6 --weight_decay 0.01 --warmup_ratio 0.03 --min_lr_ratio 0.1 \
    --epochs 2 --stop_after 2.0 --save_at "1.0,1.5,2.0" --no_epoch_checkpoints \
    --effective_batch 32 --batch_size auto --grad_clip 1.0 --sub_talker_weight 0.3 \
    --train_jsonl "${train_jsonl}" \
    --val_jsonl "${YUZU_WORK}/qwen/val_with_codes.jsonl" \
    --speaker_table "${YUZU_WORK}/qwen/speaker_table.pt" \
    --aux_speaker_table "${YUZU_WORK}/qwen/aux_speaker_table.pt" \
    --preset_speakers "vivian,serena,ono_anna,ryan" \
    --expect_speakers "mako,lena,nanami" \
    --spk_row0 3020 --p_auto_lang 0.25 \
    --dual_track_prob 0.5 --dual_track_max_lead 24 --instruct_dropout 0.30 \
    --max_frames 400 --attn sdpa --label_alignment fixed --text_projection on \
    --eval_every 100 --log_every 10 --seed 20261215 \
    --name "${arm_name}" 2>&1 | tee "${LOG_DIR}/${arm_name}.log"
}

step_eval() {
  for arm in arm_c1 arm_c1_emo; do
    for ck in "${YUZU_WORK}/runs/${arm}"/checkpoint-step-*; do
      [ -d "${ck}" ] || continue
      check_budget
      bn="$(basename "${ck}")"
      python "${CODE_DIR}/y05_eval_suite.py" \
        --ckpt "${ck}" \
        --work "${YUZU_WORK}" \
        --speaker_table "${YUZU_WORK}/qwen/speaker_table.pt" \
        --out "${YUZU_WORK}/eval/${arm}_${bn}" \
        --mode full
    done
  done
}

case "${1:-}" in
  prep)   step_prep ;;
  smoke)  step_smoke ;;
  c1)     run_arm "arm_c1" "${YUZU_WORK}/qwen/arm_c1_train_with_codes.jsonl" ;;
  c1_emo) run_arm "arm_c1_emo" "${YUZU_WORK}/qwen/arm_c1_emo_train_with_codes.jsonl" ;;
  eval)   step_eval ;;
  all)    step_prep && step_smoke && run_arm "arm_c1" "${YUZU_WORK}/qwen/arm_c1_train_with_codes.jsonl" && run_arm "arm_c1_emo" "${YUZU_WORK}/qwen/arm_c1_emo_train_with_codes.jsonl" && step_eval ;;
  *)      echo "Usage: $0 {prep|smoke|c1|c1_emo|eval|all}"; exit 2 ;;
esac
