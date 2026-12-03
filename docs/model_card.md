# Model card

One card for the trained detectors; fill in from `results/full/metrics_summary.csv` and the runs' `run_info.json`.

## Models

| Model | Backbone | Trained parameters | Input | Output |
|---|---|---|---|---|
| resnet50 | timm ResNet-50, ImageNet weights | all | 224 px RGB, ImageNet normalization | one logit, > 0 means fake |
| clip_probe | OpenAI CLIP ViT-L/14 image encoder, frozen | linear layer on standardized 768-d features | 224 px RGB, CLIP normalization | one logit |
| dinov2_probe | DINOv2 ViT-L/14, frozen | linear layer on standardized 1024-d features | 224 px RGB, ImageNet normalization | one logit |

## Training

Data: see the dataset card. Augmentation settings `none`, `jpeg_random`, `jpeg_noq40`, `jpeg_fixed` (Q70, Q30), seeds 0, 1, 2. Optimizer AdamW with cosine schedule (ResNet-50: lr 1e-4, 10 epochs, batch 64, bf16; probes: lr 1e-3, batch 1024), early stopping on validation AUC. Exact settings: `runs/full/<model>/<aug>/seed<k>/config.yaml`.

## Intended use and thresholds

Research on the effect of JPEG compression on detector decisions. The decision threshold is fixed on uncompressed validation images at 1% false positive rate; a real-only per-quality threshold (`fpr1_real_q`) is the variant that needs no labeled fakes. Not intended for deciding whether a specific image is fake.

## Results

| Model | Aug | Test set | AUC at PNG | AUC at Q30 | BA at PNG | BA at Q30 | BA at Q30, real-only threshold |
|---|---|---|---|---|---|---|---|

## Limitations

Faces only, aligned and cropped like CelebA-HQ and FFHQ; three generators; Pillow JPEG only (no camera or platform pipelines, no learned codecs).

## Reproduction

`make pilot` and `make full` from a clean clone, with the pinned environment in `pyproject.toml`.
