# Training

Trains the detectors: ResNet-50 fine-tuned end to end, and linear probes on frozen CLIP ViT-L/14 and DINOv2 ViT-L/14 features, each with four JPEG augmentation settings and three seeds.

## Requirements

- Sanity gate passed ([sanity](sanity.md)).
- One or more H100 GPUs. ResNet-50 runs are bound by CPU data loading (PNG decoding and on-the-fly JPEG), so give each run 16 or more loader workers if the job has the cores: `TRAIN_ARGS="model.loader_workers=16"`.

## Augmentation settings

| `aug=` | Training images | Model selection |
|---|---|---|
| `none` | clean PNG only (baseline) | val AUC at PNG |
| `jpeg_random` | with probability 0.5, JPEG at Q drawn from {100, 95, 90, 80, 70, 60, 50, 40, 30} | val AUC at PNG |
| `jpeg_noq40` | same without Q40; testing at Q40 shows whether augmentation interpolates | val AUC at PNG |
| `jpeg_fixed aug.q=Q` | every image at Q (Q must be in the test grid) | val AUC at Q |

Augmentation is applied to both classes with the same probability. The only other augmentations are a random 224 crop at offsets that are multiples of 8 (so the JPEG grid phase matches evaluation) and a horizontal flip.

## Commands

Features first (the probes read them), then the training matrix. Add `STAGE=full` for step 2.

```bash
make features                    # CLIP and DINOv2 features for train/val/test, every variant
make train-baseline              # optional: resnet50 + clip_probe, aug=none, seed 0, to check metrics.jsonl first
make train-all                   # resnet50 x {none, jpeg_random, jpeg_noq40} x seeds 0,1,2, plus jpeg_fixed at Q70 and Q30
make train-probes                # clip_probe and dinov2_probe, same settings
```

Hydra's default launcher runs a multirun sequentially. To use several GPUs, start one command per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m hcsd.train --multirun stage=full model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=0 &
CUDA_VISIBLE_DEVICES=1 python -m hcsd.train --multirun stage=full model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=1 &
CUDA_VISIBLE_DEVICES=2 python -m hcsd.train --multirun stage=full model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=2 &
CUDA_VISIBLE_DEVICES=3 python -m hcsd.train --multirun stage=full model=resnet50 aug=jpeg_fixed aug.q=70,30 seed=0 &
wait
```

A single run:

```bash
python -m hcsd.train stage=full model=resnet50 aug=jpeg_random seed=1 model.epochs=12 model.loader_workers=24
```

## Main options

- `model.epochs`, `model.batch_size`, `model.lr`, `model.weight_decay`, `model.patience` (early stopping on val AUC), `model.loader_workers`.
- `model.pretrained=false` for ResNet-50 from scratch (not used in the main runs).
- `limit_batches=N` caps batches per epoch, for smoke tests only.
- `features.py`: `backbone=clip_vitl14|dinov2_vitl14`, `batch=256`, `loader_workers=16`, `splits=[train]` to refresh one split.

## Outputs

`runs/<stage>/<model>/<aug>/seed<k>/` contains `config.yaml` (resolved config), `run_info.json` (git commit, versions, GPU), `metrics.jsonl` (loss, val AUC, and val balanced accuracy per epoch), `best.pt` and `last.pt` (ResNet-50) or `probe.pt` (probes), and `DONE` when the run finished. Features are written to `data/<stage>/features/<backbone>/<split>/<variant>.npy` (fp16) with `ids.npy`.

## Runtime (one H100, estimated)

| Job | Pilot | Full run |
|---|---|---|
| CLIP ViT-L/14 features, all variants | about 5 min | about 15 min |
| DINOv2 ViT-L/14 features | about 5 min | about 15 min |
| ResNet-50, 10 epochs, one run | about 1.5 min | 4 to 5 min with 8 loader workers, 2 to 3 min with 16 or more |
| 11 ResNet-50 runs (`make train-all`) | 15 to 20 min | 45 to 55 min |
| 22 linear probes (`make train-probes`) | about 10 min | 10 to 20 min |

ResNet-50 runs wait on the CPU, so the number of cores given to the job matters more than the GPU. With four GPUs, the parallel commands above bring the full-run training to about 20 minutes.
