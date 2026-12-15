#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command AutoDL / RunPod Training Environment Bootstrap (~90s on AutoDL)
#
# Use this whenever you spin up a fresh AutoDL PyTorch 2.5.1 + CUDA 12.4 instance
# (e.g. official image: PyTorch 2.5.1 / Python 3.12 / CUDA 12.4) without needing
# a saved platform snapshot or custom Docker image.
#
# Usage:
#   bash docker/bootstrap_autodl.sh [--skip-models] [--work ./work]
# ==============================================================================

SKIP_MODELS=0
YUZU_WORK="${YUZU_WORK:-$(pwd)/work}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-models) SKIP_MODELS=1; shift ;;
    --work) YUZU_WORK="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== [1/4] System audio tools (sox / ffmpeg / libsndfile1) ==="
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq sox libsox-fmt-all ffmpeg libsndfile1 rsync >/dev/null || true
fi

echo "=== [2/4] Install uv & pinned Python dependencies (keeping torch 2.5.1+cu124 intact) ==="
PIP_MIRROR="${PIP_MIRROR:-https://mirrors.aliyun.com/pypi/simple/}"
if ! command -v uv >/dev/null 2>&1; then
  pip install -q -i "${PIP_MIRROR}" uv
fi

TORCH_VER="$(python -c 'import torch; print(torch.__version__)')"
echo "Detected PyTorch: ${TORCH_VER}"

# Ensure torchaudio matches installed torch without touching torch
python -c 'import torchaudio' 2>/dev/null || \
  uv pip install --system --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cu124

# Install pinned dependencies with torch constraint so CUDA 12.4 wheel is never overwritten
CONSTR="/tmp/torch-constraints.txt"
printf "torch==%s\ntorchaudio==%s\n" "${TORCH_VER}" "${TORCH_VER}" > "${CONSTR}"

uv pip install --system \
  -i "${PIP_MIRROR}" \
  --extra-index-url https://pypi.org/simple \
  -c "${CONSTR}" \
  -r "${SCRIPT_DIR}/requirements-train.txt"

echo "=== [3/4] Verify imports & Dual-Track equivalence suite ==="
python -c "import torch, torchaudio, transformers, qwen_tts, faster_whisper, librosa, soundfile, pyloudnorm, modelscope, hf_xet; \
print(f'ENV OK | torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__}')"

if [ -f "${REPO_DIR}/train/test_dual_track_equivalence.py" ]; then
  python "${REPO_DIR}/train/test_dual_track_equivalence.py"
fi

if [ "${SKIP_MODELS}" -eq 0 ]; then
  echo "=== [4/4] Download base models via multi-threaded ModelScope downloader ==="
  mkdir -p "${YUZU_WORK}/models"
  python "${SCRIPT_DIR}/download_models_ms.py" --out "${YUZU_WORK}/models"
else
  echo "=== [4/4] Skipped base model download (--skip-models) ==="
fi

echo "BOOTSTRAP_COMPLETE: work=${YUZU_WORK}"
