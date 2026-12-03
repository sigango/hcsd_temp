#!/usr/bin/env bash
# Generate StyleGAN2-ADA FFHQ faces (1024, truncation 1) into data/raw/stylegan2/seedNNNN.png.
# Runs in its own environment because the StyleGAN2 CUDA extensions break across torch versions.
# Seeds 0..N-1; seeds that already have a file are skipped, so the full run only adds images.
# Writing a 1024 px PNG takes longer than generating it, so the missing seeds are split
# over PROCS processes on the same GPU.
# Usage: scripts/generate_stylegan2.sh N [PROCS]
set -euo pipefail

N=${1:-2000}
PROCS=${2:-4}
ROOT=$(pwd)
OUT="$ROOT/data/raw/stylegan2"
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
mkdir -p "$OUT"

generate() {
    "$ENV/bin/python" "$REPO/generate.py" --outdir="$OUT" --trunc=1 --seeds="$1" --network="$NETWORK"
}

# generate.py accepts either one range "a-b" or a comma-separated list
seed_arg() {
    local first=$1 last=${*: -1}
    if [ $((last - first + 1)) -eq $# ]; then
        printf '%s-%s' "$first" "$last"
    else
        local IFS=,
        printf '%s' "$*"
    fi
}

missing=()
for ((s = 0; s < N; s++)); do
    printf -v name 'seed%04d.png' "$s"
    [ -f "$OUT/$name" ] || missing+=("$s")
done
echo "stylegan2: $((N - ${#missing[@]})) of $N images exist, ${#missing[@]} to generate with $PROCS processes"
[ ${#missing[@]} -eq 0 ] && exit 0

# The first image alone downloads the network and builds the CUDA ops once.
generate "${missing[0]}"
missing=("${missing[@]:1}")

pids=()
if [ ${#missing[@]} -gt 0 ]; then
    per=$(( (${#missing[@]} + PROCS - 1) / PROCS ))
    for ((i = 0; i < ${#missing[@]}; i += per)); do
        generate "$(seed_arg "${missing[@]:i:per}")" &
        pids+=($!)
    done
fi
status=0
for pid in "${pids[@]+"${pids[@]}"}"; do
    wait "$pid" || status=1
done
echo "stylegan2: $(find "$OUT" -name 'seed*.png' | wc -l | tr -d ' ') images in $OUT"
exit $status
