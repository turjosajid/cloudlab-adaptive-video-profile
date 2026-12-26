#!/bin/bash
set -e

ROLE=${1:-worker}
LOGFILE="/tmp/setup.log"
exec > >(tee -a "$LOGFILE") 2>&1

echo "=== Starting CloudLab node setup for role: $ROLE ==="

# 1. Prepare /mydata folders with open permissions
BASE_DIR="/mydata"
if [ ! -d "$BASE_DIR" ]; then
    BASE_DIR="/local"
fi

mkdir -p "$BASE_DIR/hf_cache" "$BASE_DIR/videomme/videos" "$BASE_DIR/clip_cache"
chmod -R 777 "$BASE_DIR"

# 2. Set HF_HOME globally for all SSH logins (not just root)
echo "export HF_HOME=$BASE_DIR/hf_cache" > /etc/profile.d/hf_cache.sh
chmod +x /etc/profile.d/hf_cache.sh
export HF_HOME="$BASE_DIR/hf_cache"

# 3. Install system tools
apt-get update -y
apt-get install -y \
    python3-pip \
    python3-venv \
    ffmpeg \
    iperf3 \
    iproute2 \
    htop \
    git \
    unzip

# 4. Clone your GitHub repo into /mydata/repo so git pull works cleanly
REPO_URL=$(awk -F' = ' '/url = /{print $2; exit}' /local/repository/.git/config || true)
if [ -n "$REPO_URL" ] && [ ! -d "$BASE_DIR/repo" ]; then
    git clone "$REPO_URL" "$BASE_DIR/repo"
    git config --system --add safe.directory "$BASE_DIR/repo"
    chmod -R 777 "$BASE_DIR/repo"
    git -C "$BASE_DIR/repo" config core.fileMode false
fi

# 5. Build Python virtualenv with all Video-MME + VLM + FastAPI packages
VENV_DIR="$BASE_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install \
        numpy \
        opencv-python-headless \
        requests \
        psutil \
        fastapi \
        uvicorn \
        python-multipart \
        pillow \
        num2words \
        accelerate \
        datasets \
        huggingface_hub
    "$VENV_DIR/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    "$VENV_DIR/bin/pip" install "transformers>=4.57.0"
    chmod -R 777 "$VENV_DIR"
fi

echo "=== Setup complete for $ROLE! Virtualenv: $VENV_DIR | Repo: $BASE_DIR/repo ==="