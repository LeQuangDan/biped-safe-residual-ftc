#!/bin/bash
# One-shot setup on Ubuntu 22.04/24.04: system packages + Python virtual environment in ./venv
set -e
cd "$(dirname "$0")"
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg libgl1 libegl1 libosmesa6
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu || pip install torch
pip install -r requirements.txt
python -c "import torch, mujoco, stable_baselines3; print('OK: torch', torch.__version__, 'mujoco', mujoco.__version__)"
echo "Done. Next: source venv/bin/activate && cd code_sd && python3 view_walk.py"
