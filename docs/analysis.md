# Analysis

Answers the project question from the stored scores and features: how much of the JPEG-induced drop is a threshold shift, whether the evidence survives in the pixels and in the representation, and in which direction compression moves the features.

## Requirements

`results/<stage>/metrics.parquet` ([evaluation](evaluation.md)) and the feature caches in `data/<stage>/features/`. CPU is enough; the ResNet-50 feature extraction in the first command needs a GPU.

## Commands

```bash
make analysis                 # pilot
make analysis STAGE=full      # full run
```

which runs (shown for the pilot; add `stage=full` and use `runs/full/` for the full run):

```bash
python -m hcsd.features backbone=resnet_ckpt run=runs/pilot/resnet50/none/seed0      # features of the clean ResNet-50
python -m hcsd.analysis.probe_leace features=resnet_resnet50_none_seed0
python -m hcsd.analysis.probe_leace features=clip_vitl14
python -m hcsd.analysis.probe_leace features=dinov2_vitl14
python -m hcsd.analysis.grid run=runs/pilot/resnet50/none/seed0
python -m hcsd.analysis.grid run=runs/pilot/clip_probe/none/seed0
python -m hcsd.analysis.decomposition
```

## What each step answers

**Probes and LEACE (`probe_leace`).**
- **Per-Q probes.** A logistic probe trained at each Q on frozen features shows whether the evidence is still linearly readable from that representation at Q.
- **Compression direction.** The mean shift of real (and fake) training features from PNG to Q is compared with the PNG decision direction. The output gives the cosine, its z-score against random directions, the implied logit shift per class, and the cosine between the PNG and per-Q probe weights.
- **LEACE.** The compression concept is erased with LEACE, fitted on real images only, with one class per quality level. The PNG probe is then retrained, and its balanced accuracy at a fixed threshold is compared across Q, against random subspaces of the same rank. If erasing the compression directions keeps the fixed-threshold accuracy up while random erasure does not, the drop came from features moving along those directions.

**Grid (`grid`).**
- **Quality grid.** Balanced accuracy and AUC are computed for every combination of real-image quality and fake-image quality, assembled from stored scores.
- **History and alignment variants.** The output adds fakes with a Q95 history (and both classes with it), plus 1 to 7 px grid shifts at Q90, Q70, and Q30.
- **ANOVA.** An ANOVA on logits with factors label, quality, and pre-compression gives the share of variance of each term.
- **How to read it.** Look at the mean logit of real images across the real-quality axis: it moves only if the model treats compression itself as a sign of a real image.

**Decomposition (`decomposition`).**
- **Split of the drop.** For each model trained without augmentation, the drop in balanced accuracy at each Q is split into operating point, ranking loss, and threshold shift. The operating point plus the threshold shift gives the net threshold shift, the part of the threshold gap added by compression; the drop equals ranking loss plus net threshold shift, and the threshold share is computed from the net term. The reference threshold is `lab_q` (val at Q) for the within set and `oracle` (the test images themselves) for the cross set, whose generator has no val images.
- **Ranking loss for ResNet-50.** The ranking loss is split further with the `jpeg_fixed` ceiling and the per-Q probe on its own features.
- **Real-only correction.** The share recovered by the real-only threshold correction is reported next to the threshold share. Both shares are left empty when the total drop is under 0.02 BA.
- **Score shifts.** The output adds per-class score shifts in PNG standard deviations and d' at each Q.

## Main options

`probe_leace`: `features=<name under data/<stage>/features>`, `random_controls=3`, `leace_max_rows=60000`. `grid`: `run=<run dir>`, `threshold=fpr1|youden`. `decomposition` uses every `aug=none` run in `metrics.parquet`.

## Outputs

| Path | Content |
|---|---|
| `results/<stage>/probes/<features>.parquet` | per-Q probe AUC and balanced accuracy, within and cross |
| `results/<stage>/mechanism/<features>.json` | compression direction against decision direction per Q |
| `results/<stage>/leace/<features>.parquet` | PNG probe after LEACE, random, or no erasure, per Q and threshold |
| `results/<stage>/grid/<model>_<aug>_<seed>/` | `grid_ba.csv`, `grid_auc.csv`, heatmaps, `cells.csv` (history and shift rows), `anova.csv` |
| `results/<stage>/decomposition/decomposition.parquet`, `summary.csv`, `decomposition_<model>.png` | all terms per run, set, base threshold, and Q; stacked-bar figure |

## Runtime

`probe_leace` takes 5 to 15 minutes per feature set on a CPU (2048-d ResNet features are the slowest), `grid` under a minute, and `decomposition` seconds.
