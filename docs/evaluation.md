# Evaluation

Scores every val and test image under every stored variant for each finished run, then computes thresholds, metrics, paired statistics, and figures from these scores.

## Requirements

Finished runs ([training](training.md)) and the evaluation variants in `data/compressed/`. Scoring needs a GPU for ResNet-50; probes, metrics, statistics, and figures run on CPU.

## Commands

```bash
make evaluate        # runs/*/scores.parquet for every run with a DONE marker (existing files are kept)
make metrics         # results/metrics.parquet and metrics_summary.csv
make stats           # results/stats.parquet
make figures         # results/figures/
```

One run, or a subset of variants:

```bash
python -m hcsd.evaluate run=runs/resnet50/none/seed0 overwrite=true
python -m hcsd.evaluate run=runs/resnet50/none/seed0 "variants=[png,q90,q50,q30]"
```

## Rules

- The same image ids are used for every quality level, and thresholds are chosen on validation data only (see the threshold table in [plan](plan.md)).
- Within-generator results use all real test images and the StyleGAN2 and DDPM test images. Cross-generator results pair the held-out LDM images with the CelebA-HQ real test images. They are always reported separately.
- A claim that one setting is better than another needs the paired test in `stats.parquet` after Holm correction.

## Metrics

Per run, test set (`within`, `cross`), variant, and threshold: ROC-AUC, average precision, balanced accuracy, real accuracy, fake accuracy, precision, recall, confusion counts (`tp`, `fn`, `tn`, `fp`), TPR at 1% FPR, mean and standard deviation of the logits per class, and d' (separation in pooled standard deviations).

Paired statistics (`stats.parquet`): each quality against PNG within a run, each augmentation against `none`, and the real-only threshold correction against the fixed threshold. AUC uses the DeLong test, balanced accuracy a class-stratified paired bootstrap over test images (10,000 resamples, `n_boot=`), and p-values are Holm-corrected within each family.

## Outputs

| Path | Content |
|---|---|
| `runs/<model>/<aug>/seed<k>/scores.parquet` | one logit per image and variant, with label, source, domain, and split |
| `results/metrics.parquet`, `metrics_summary.csv` | all metrics; mean and standard deviation over seeds |
| `results/stats.parquet` | paired tests with confidence intervals and Holm-corrected p-values |
| `results/figures/auc_ba_vs_q_<model>.png` | AUC and balanced accuracy against quality, within (solid) and cross (dashed) |
| `results/figures/train_test_heatmap_resnet50.png` | training augmentation against test quality (AUC) |
| `results/figures/logit_hist_<model>.png` | logit histograms per class at PNG, Q70, and Q30 with the fixed threshold |

## Runtime

ResNet-50 scoring takes about 5 minutes per run on an H100 (13k images x 35 variants); probe scoring takes seconds. Metrics, statistics, and figures take a few minutes on CPU.

## Moving to Colab

Everything after scoring needs only these files, about 6 GB with features:

```
data/manifest.parquet
runs/**/scores.parquet, runs/**/config.yaml
data/features/                     # for hcsd.analysis.probe_leace
configs/
```

Copy them into a clone of the repository on Colab, install with `pip install -e .`, and run the remaining make targets with the same commands.
