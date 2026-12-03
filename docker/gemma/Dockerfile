FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# ---------------------------------------------------------
# System packages
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    ca-certificates \
    tmux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# ---------------------------------------------------------
# Python virtual environment
# ---------------------------------------------------------
RUN python3 -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------
# PyTorch
# CUDA 12.8
# ---------------------------------------------------------
RUN pip install \
    torch==2.10.0 \
    torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128

# ---------------------------------------------------------
# TorchAO
# ---------------------------------------------------------
RUN pip install \
    torchao==0.16.0

# ---------------------------------------------------------
# Hugging Face / Gemma dependencies
# ---------------------------------------------------------
RUN pip install \
    transformers==5.18.0 \
    accelerate \
    safetensors \
    sentencepiece \
    pillow \
    protobuf \
    huggingface_hub

# ---------------------------------------------------------
# Gemma inference server
# ---------------------------------------------------------
RUN pip install \
    fastapi \
    "uvicorn[standard]" \
    python-multipart
    
    

CMD ["/bin/bash"]
