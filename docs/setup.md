# Setup

Creates the Python environment so that every machine produces the same JPEG bytes and the same numbers.

## Requirements

- Linux with an NVIDIA GPU for generation, training, and feature extraction (DGX/H100). Analysis also runs on Colab or a laptop CPU.
- Python 3.11 and [uv](https://docs.astral.sh/uv/) (`pip install uv` works as well).
- About 60 GB of disk for the full run (13 GB of downloads, 10 GB of raw fakes, 2 GB of clean PNGs, 8 GB of evaluation variants, 5 GB of features, and checkpoints), plus about 10 GB for the pilot outputs.
- No large `/dev/shm` is needed: loader workers send uint8 batches through pipes, and normalization runs on the GPU, so the 64 MB default of many containers is enough.
- A local disk for `data/`, such as `/raid` on a DGX. The evaluation variants are about 400k small files, which is slow on a network home directory.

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

- All settings live in `configs/project.yaml`; any command accepts overrides such as `stage=full` or `workers=32`.
- Every training run writes `config.yaml` and `run_info.json` (git commit, seed, torch, Pillow, and CUDA versions, GPU name) next to its checkpoint.
- `data/raw/` is never edited by hand. Everything downstream is regenerated from it.
- `stage` selects the output folders: `pilot` (the default, 2,000 images per source) writes `data/pilot/`, `runs/pilot/`, and `results/pilot/`; `full` (10,000 per source) writes the same folders under `full`. `data/raw/` is shared. A direct `python -m hcsd.<step>` command without `stage=full` reads and writes the pilot folders.
- Make targets take `STAGE=` (`pilot` or `full`), `PY=` (default `python`), `ARGS=` for extra overrides, `TRAIN_ARGS=` for ResNet-50 training overrides such as `model.loader_workers=16`, and `N=` to change the number of images per source of the stage, for example `make data STAGE=full ARGS="workers=32"`.

## Runtime

`uv sync` takes 2 to 5 minutes.
