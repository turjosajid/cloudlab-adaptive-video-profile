#!/bin/bash
set -e

BASE_DIR="/mydata"
VENV_DIR="$BASE_DIR/venv"
HF_CACHE="$BASE_DIR/hf_cache"

echo "=== Starting CloudLab GPU/CPU setup on $(hostname) ==="

sudo apt-get update -y
sudo apt-get install -y \
    python3-venv python3-pip git unzip curl pciutils iproute2 \
    libgl1 libglib2.0-0 ffmpeg

sudo mkdir -p "$BASE_DIR" "$HF_CACHE" "$BASE_DIR/videomme/videos"
sudo chmod -R 777 "$BASE_DIR"

# Detect NVIDIA GPU and install proprietary driver (supports both P100 sm_60 and A30 sm_80)
HAS_GPU=0
if lspci | grep -qi nvidia; then
    HAS_GPU=1
    echo "NVIDIA GPU detected on $(hostname)."
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
        echo "Installing proprietary nvidia-driver-550..."
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-driver-550
        echo "NOTE: Reboot required once on $(hostname) to load the NVIDIA kernel module."
    fi
fi

# Create Python virtual environment in /mydata/venv
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools

# Install PyTorch 2.5.1 (cu124 retains Pascal P100 sm_60 AND Ampere A30 sm_80 kernels)
if [ "$HAS_GPU" -eq 1 ]; then
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
else
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
fi

pip install \
    "transformers>=4.57.0" accelerate qwen-vl-utils datasets huggingface_hub \
    pillow opencv-python-headless numpy scipy \
    fastapi uvicorn python-multipart psutil requests

# Persist HF cache location in /mydata
grep -qxF "export HF_HOME=$HF_CACHE" ~/.bashrc || echo "export HF_HOME=$HF_CACHE" >> ~/.bashrc
grep -qxF "export HF_HOME=$HF_CACHE" "$VENV_DIR/bin/activate" || echo "export HF_HOME=$HF_CACHE" >> "$VENV_DIR/bin/activate"
sudo chmod -R 777 "$VENV_DIR"

# Clone writable repo into /mydata/repo
if [ -n "$REPO_URL" ] && [ ! -d "$BASE_DIR/repo" ]; then
    git clone "$REPO_URL" "$BASE_DIR/repo"
    git config --system --add safe.directory "$BASE_DIR/repo"
    chmod -R 777 "$BASE_DIR/repo"
    git -C "$BASE_DIR/repo" config core.fileMode false
fi

echo "=== Setup complete on $(hostname) ==="