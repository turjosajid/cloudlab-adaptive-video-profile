#!/bin/bash
set -e

ROLE=${1:-worker}
LOGFILE="/tmp/setup.log"
exec > >(tee -a "$LOGFILE") 2>&1

echo "=== Starting CloudLab node setup for role: $ROLE ==="

# 1. Make the extra /mydata directory writable by your user account
if [ -d "/mydata" ]; then
    chmod 777 /mydata
fi

# 2. Install system tools needed for video processing and network experiments
apt-get update -y
apt-get install -y \
    python3-pip \
    python3-venv \
    ffmpeg \
    iperf3 \
    iproute2 \
    htop \
    git

# 3. Create a Python virtual environment on /mydata (or /local if /mydata is disabled)
BASE_DIR="/mydata"
if [ ! -d "$BASE_DIR" ]; then
    BASE_DIR="/local"
fi

VENV_DIR="$BASE_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install numpy opencv-python-headless requests psutil
    chmod -R 777 "$VENV_DIR"
fi

echo "=== Setup complete for $ROLE! Virtualenv located at $VENV_DIR ==="