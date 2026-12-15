# Reproducible Qwen3-TTS-12Hz-1.7B-CustomVoice full fine-tuning image
# Verified on NVIDIA H800 80GB (CUDA 12.4, Python 3.11/3.12, PyTorch 2.5.1+cu124)
#
# Build locally or via GitHub Actions (.github/workflows/build-train-image.yml):
#   docker build -t yuzusoft-tts-train:cu124 -f docker/Dockerfile .
#
# Use on AutoDL / RunPod / Vast.ai:
#   Push to Docker Hub, GHCR, or Aliyun ACR (AutoDL supports pulling custom ACR/DockerHub images).

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_ENABLE_HF_TRANSFER=1

# System audio & utility tools (eliminates SoX/ffmpeg warnings)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    sox \
    libsox-fmt-all \
    libsndfile1 \
    git \
    curl \
    rsync \
    screen \
    tmux \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN pip install --no-cache-dir uv

WORKDIR /workspace/yuzusoft-tts

# Install torchaudio matching exact torch 2.5.1+cu124 BEFORE qwen-tts
RUN uv pip install --system --no-cache \
    torchaudio==2.5.1+cu124 \
    --index-url https://download.pytorch.org/whl/cu124

COPY docker/requirements-train.txt /tmp/requirements-train.txt

# Pin torch/torchaudio with constraints so qwen-tts never replaces CUDA 12.4 torch wheels
RUN printf "torch==2.5.1+cu124\ntorchaudio==2.5.1+cu124\n" > /tmp/torch-constraints.txt && \
    uv pip install --system --no-cache \
    -c /tmp/torch-constraints.txt \
    -r /tmp/requirements-train.txt && \
    python -c "import torch, torchaudio, transformers, qwen_tts, faster_whisper, hf_xet; \
               print('VERIFY OK:', torch.__version__, torchaudio.__version__, transformers.__version__)"

# Copy training scripts & helper utilities into image (no weights, no datasets)
COPY train/ /workspace/yuzusoft-tts/train/
COPY docker/download_models_ms.py /workspace/yuzusoft-tts/docker/download_models_ms.py
COPY docker/upload_hf_lowmem.py /workspace/yuzusoft-tts/docker/upload_hf_lowmem.py

CMD ["/bin/bash"]
