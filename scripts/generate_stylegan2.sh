#!/usr/bin/env bash
# Generate StyleGAN2-ADA FFHQ faces (1024, truncation 1) into data/raw/stylegan2/seedNNNN.png.
# Runs in its own environment because the StyleGAN2 CUDA extensions break across torch versions.
# Usage: scripts/generate_stylegan2.sh N [START_SEED]
set -euo pipefail

N=${1:-2000}
START=${2:-0}
ROOT=$(pwd)
REPO=${STYLEGAN_REPO:-third_party/stylegan2-ada-pytorch}
ENV=${STYLEGAN_ENV:-envs/stylegan2}
PYTHON=${STYLEGAN_PYTHON:-python3}
NETWORK=https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl

if [ ! -d "$REPO" ]; then
    git clone --depth 1 https://github.com/NVlabs/stylegan2-ada-pytorch.git "$REPO"
fi
if [ ! -x "$ENV/bin/python" ]; then
    "$PYTHON" -m venv "$ENV"
    "$ENV/bin/pip" install --upgrade pip
    # torch 2.1 + cu118 runs on H100 (sm_90); if the custom ops fail to compile,
    # the repo falls back to its reference implementation with identical outputs.
    "$ENV/bin/pip" install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
    "$ENV/bin/pip" install click requests tqdm ninja numpy==1.26.4 pillow==11.0.0 scipy
fi

END=$((START + N - 1))
mkdir -p "$ROOT/data/raw/stylegan2"
"$ENV/bin/python" "$REPO/generate.py" \
    --outdir="$ROOT/data/raw/stylegan2" \
    --trunc=1 \
    --seeds="$START-$END" \
    --network="$NETWORK"
