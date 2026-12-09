# Robustness of face deepfake detectors to JPEG compression

JPEG compression lowers the accuracy of deepfake detectors, but a lower accuracy can have two different causes. Compression may erase the generator traces the detector relies on, or the traces may survive while the scores of compressed images move across a decision threshold that was fixed on uncompressed images. This project measures how much of the drop comes from each cause, per JPEG quality level, for a fine-tuned ResNet-50 and linear probes on frozen CLIP and DINOv2 features.

Real faces come from CelebA-HQ and FFHQ; fake faces are generated with StyleGAN2-ADA (FFHQ), DDPM, and LDM (CelebA-HQ). Real and fake images follow the same processing and the same JPEG function, splits are identity-disjoint, and LDM is held out for cross-generator testing. Every image is scored at every quality level once, and thresholds, metrics, statistics, and figures are recomputed from the stored scores.

## Two steps

The pipeline runs twice. Step 1 is a pilot with 2,000 images per source, which runs every step on real data: generation, processing, the sanity gate, all training settings, scores, statistics, and analysis. Step 2 repeats it with 10,000 images per source (3,000 LDM). Run both on the GPU machine:

```bash
uv sync && source .venv/bin/activate
make pilot ARGS="workers=32"    # step 1: about 2 to 2.5 hours on one H100
make full ARGS="workers=32"     # step 2: about 5 hours on one H100
```

The pilot writes `data/pilot/`, `runs/pilot/`, and `results/pilot/`, the full run the same folders under `full`, and both read the shared `data/raw/`, so the full run only generates the missing images and never reads a pilot feature, score, or result. The pilot numbers are not used in the report: its validation set has about 600 real images, too few for a threshold at 1% FPR.

To run a step piece by piece, every make target takes `STAGE=pilot` (the default) or `STAGE=full`:

```bash
make download generate STAGE=full
make data sanity-baseline sanity STAGE=full ARGS="workers=32"    # stops if a gate fails
make features train-all train-probes STAGE=full
make evaluate metrics stats figures analysis STAGE=full ARGS="workers=32"
make export STAGE=full       # push scores and results for notebooks/colab_results.ipynb
make upload-features STAGE=full   # copy the feature caches to Google Drive for the same notebook
```

## Repository layout

```
configs/            project settings (paths, sources, JPEG grid) and Hydra configs for models and augmentations
src/hcsd/           pipeline code
  download.py       real images and CelebA identity metadata
  generate.py       LDM and DDPM fakes (StyleGAN2 uses scripts/generate_stylegan2.sh)
  audit.py          format and compression history of the raw sources
  preprocess.py     256 px RGB PNG for every source
  manifest.py       identities, near-duplicate removal, identity-disjoint balanced splits
  compress.py       fixed JPEG variants of val and test
  jpeg.py           the single JPEG function and quality estimation from quantization tables
  sanity/           checks that must pass before training
  train.py          ResNet-50 fine-tuning and linear probes
  features.py       frozen-backbone feature cache
  evaluate.py       per-image scores for every variant
  metrics.py        thresholds and metrics per quality level
  stats.py          DeLong, paired bootstrap, Holm
  plots.py          evaluation figures
  analysis/         threshold/ranking decomposition, real x fake quality grid, probes and LEACE,
                    metrics per generator
  export.py         export of scores and results for the Colab notebook
scripts/            StyleGAN2 generation in its own environment
notebooks/          Colab notebook that reruns the analysis after scoring and explains the results
exports/<stage>/    scores, run configs, and results pushed by `make export`
docs/               plan and step-by-step guides
```

Start with [docs/plan.md](docs/plan.md), then follow the guides in order: [setup](docs/setup.md), [data](docs/data.md), [processing](docs/processing.md), [sanity checks](docs/sanity.md), [training](docs/training.md), [evaluation](docs/evaluation.md), and [analysis](docs/analysis.md).
