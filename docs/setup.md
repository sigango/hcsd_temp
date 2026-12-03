# Setup

Creates the Python environment so that every machine produces the same JPEG bytes and the same numbers.

## Requirements

- Linux with an NVIDIA GPU for generation, training, and feature extraction (DGX/H100). Analysis also runs on Colab or a laptop CPU.
- Python 3.11 and [uv](https://docs.astral.sh/uv/) (`pip install uv` works as well).
- About 60 GB of disk for the full run: 13 GB of downloads, 10 GB of raw fakes, 2 GB of clean PNGs, 8 GB of evaluation variants, 5 GB of features, and checkpoints.

## Commands

```bash
git clone https://github.com/sigango/hcsd_temp.git
cd hcsd_temp
uv sync                       # creates .venv with the pinned versions
source .venv/bin/activate
python -c "import torch, PIL; print(torch.__version__, PIL.__version__, torch.cuda.is_available())"
```

Without uv:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
```

torch and Pillow are pinned exactly in `pyproject.toml`. A different Pillow build can ship a different libjpeg and change the compressed bytes, which breaks the stored hashes; do not upgrade them during the project.

StyleGAN2-ADA runs in its own environment, created automatically by `scripts/generate_stylegan2.sh` (see [data](data.md)).

## Conventions

- All settings live in `configs/project.yaml`; any command accepts overrides such as `n_per_source=10000` or `workers=32`.
- Every training run writes `config.yaml` and `run_info.json` (git commit, seed, torch, Pillow, and CUDA versions, GPU name) next to its checkpoint.
- `data/raw/` is never edited by hand. Everything downstream is regenerated from it.
- Make targets take `PY=` (default `python`), `N=` (images per source), and `ARGS=` for extra overrides, for example `make data N=10000 ARGS="workers=32"`.

## Runtime

`uv sync` takes 2 to 5 minutes.
