# Evaluation

Scores every val and test image under every stored variant for each finished run, then computes thresholds, metrics, paired statistics, and figures from these scores.

## Requirements

Finished runs ([training](training.md)) and the evaluation variants in `data/<stage>/compressed/`. Scoring needs a GPU for ResNet-50; probes, metrics, statistics, and figures run on CPU.

## Commands

```bash
make evaluate        # runs/<stage>/*/scores.parquet for every run with a DONE marker; a run is rescored when its checkpoint or the manifest is newer than its scores
make metrics         # results/<stage>/metrics.parquet and metrics_summary.csv
make stats           # results/<stage>/stats.parquet; prints how many tests per group have Holm-corrected p < 0.05
make figures         # results/<stage>/figures/
```

Add `STAGE=full` for step 2, and `ARGS="workers=32"` to `make evaluate`, whose speed is set by image loading.

One run, or a subset of variants:

```bash
python -m hcsd.evaluate run=runs/pilot/resnet50/none/seed0 overwrite=true
python -m hcsd.evaluate run=runs/pilot/resnet50/none/seed0 "variants=[png,q90,q50,q30]"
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
| `runs/<stage>/<model>/<aug>/seed<k>/scores.parquet` | one logit per image and variant, with label, source, domain, and split |
| `results/<stage>/metrics.parquet`, `metrics_summary.csv` | all metrics; mean and standard deviation over seeds |
| `results/<stage>/stats.parquet` | paired tests with confidence intervals and Holm-corrected p-values |
| `results/<stage>/figures/auc_ba_vs_q_<model>.png` | AUC and balanced accuracy against quality, within (solid) and cross (dashed) |
| `results/<stage>/figures/train_test_heatmap_resnet50.png` | training augmentation against test quality (AUC) |
| `results/<stage>/figures/logit_hist_<model>.png` | logit histograms per class at PNG, Q70, and Q30 with the fixed threshold |

## Runtime

ResNet-50 scoring takes 1.5 to 2 minutes per run for the pilot and 3 to 5 minutes for the full run on an H100 (about 414k image-variant pairs), so 11 runs take 20 to 50 minutes; probe scoring takes seconds. Metrics, statistics (about 1,300 bootstrap tests of 10,000 resamples), and figures take 5 to 15 minutes on CPU.

## Results on Colab

`notebooks/colab_results.ipynb` reruns the analysis after scoring on a Colab CPU and explains every table and figure, with the numbers of the selected stage filled into the text. It reads an export that the GPU machine pushes to git.

On the GPU machine, after `make analysis`:

```bash
make export                  # pilot
make export STAGE=full       # full run
```

`make export` copies the manifest, the `scores.parquet`, `config.yaml`, `run_info.json`, `metrics.jsonl`, and `DONE` of every finished run, and `results/<stage>/` into `exports/<stage>/`, then commits them as `G5 export <stage> results` and pushes. The export is about 40 MB for the pilot and 170 MB for the full run. Images, checkpoints, and feature caches are not exported, so scoring, feature extraction, and `hcsd.analysis.probe_leace` stay on the GPU machine; the notebook reads their outputs from `results/<stage>/`.

On Colab:

1. Open the notebook from Google Drive, or with File > Open notebook > GitHub.
2. Set `STAGE` in the first code cell. For a private repository, add a GitHub token with read access as a Colab secret named `GITHUB_TOKEN`.
3. Run all cells. The notebook mounts Drive, clones the repository into `MyDrive/hcsd/hcsd_temp` (or pulls it on later runs), restores the export with `python -m hcsd.export restore=true`, and reruns `hcsd.metrics`, `hcsd.stats`, `hcsd.plots`, `hcsd.analysis.grid`, and `hcsd.analysis.decomposition`.

Outputs are written to `results/<stage>/` in that Drive folder. `RECOMPUTE = False` only reads the exported tables, and `N_BOOT = 2000` gives a quicker pass through the paired tests, which take most of the runtime (estimated 10 to 20 minutes for the pilot and up to an hour for the full run on a standard Colab CPU).
