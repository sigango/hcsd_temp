# Project plan

## Question

When JPEG compression lowers the accuracy of a face deepfake detector, how much of the drop is a shifted decision threshold, where the evidence survives and the classes still rank correctly, and how much is evidence that compression removed? For detectors trained on uncompressed images we expect most of the drop at moderate quality to be a threshold shift, with real loss of evidence taking over at low quality. The project measures both parts at every quality level instead of only plotting the accuracy curve.

## Measurements

Every test image is scored once per variant and the scores are stored. All numbers below are recomputed from these scores.

Thresholds (fake when logit > t):

| Name | Fitted on | Role |
|---|---|---|
| `fpr1` | val PNG, 1% of real images above t | main fixed threshold, kept for every Q |
| `youden` | val PNG, maximizes balanced accuracy | fixed threshold used for the decomposition |
| `half` | t = 0 | comparison with other groups |
| `lab_q` | val at the same Q, labeled | ceiling for any threshold-only correction |
| `*_real_q` | val real images at the same Q only | correction without labeled fakes, keeps the PNG false positive rate |
| `oracle` | the test set itself, maximizes balanced accuracy | ranking reference for the cross set in the decomposition; not a reported accuracy |

Decomposition of the drop in balanced accuracy (BA) at quality Q, for a model trained without augmentation:

```
BA_png(t) - BA_q(t) = [BA_png(t) - BA_png(lab)]        operating point (small)
                    + [BA_png(lab) - BA_q(lab)]        ranking loss: classes overlap more at Q
                    + [BA_q(lab) - BA_q(t)]            threshold shift: recoverable by moving t alone
```

The operating point does not depend on Q, and the threshold shift still contains the gap between t and the best threshold that existed at PNG. Their sum, the net threshold shift `[BA_q(lab) - BA_q(t)] - [BA_png(lab) - BA_png(t)]`, is the part of that gap added by compression, so the drop is exactly ranking loss plus net threshold shift. With the Youden base on the within set, t equals lab at PNG and the two forms agree.

For the within set, `lab` is `lab_q`. The cross generator has no val images, so a val threshold would mix the transfer error into the ranking loss; for the cross set, `lab` is the `oracle` threshold, and the ranking loss depends only on the ROC curves.

The ranking loss is split further for ResNet-50 with two ceilings: a model trained only at Q (`aug=jpeg_fixed`) gives what survives in the pixels, and a linear probe trained at Q on the frozen features of the clean model gives what survives in its representation. The differences are pixel loss, representation loss, and head misalignment. For the CLIP and DINOv2 probes the backbone is frozen, so pixel and representation loss stay merged.

The headline number is the threshold share, the net threshold shift divided by `BA_png(t) - BA_q(t)`, per Q and model, with the share recovered by the real-only correction next to it. The share is computed from the terms averaged over seeds and is left empty when the total drop is under 0.02 BA, where the ratio is unstable.

Readouts that separate the two explanations:

- **Per-class score shift.** Both explanations predict that compressed fakes are scored as more real. Only a learned "compression means real" cue predicts that compressed real images move toward real as well. The mean logit shift of each class is reported in units of the PNG standard deviation.
- **Real-only correction.** Moving the threshold with real images alone helps only when real scores move with Q. Its result is therefore informative on its own: Cannas et al. found that real scores barely move under standard JPEG for detectors trained with JPEG augmentation and on JPEG-sourced real images.
- **Real x fake quality grid.** Real and fake test images at different qualities, assembled from stored scores; double-JPEG fakes (Q95 first) and 1 to 7 px grid shifts show whether the model reads the compression history or the 8x8 block grid.
- **Probe at Q versus the ceiling.** A collapsing probe only shows that the clean representation discards the evidence. Erased evidence requires the `jpeg_fixed` model to collapse at the same Q as well.
- **Compression direction.** The mean feature shift of real images from PNG to Q, compared with the decision direction (cosine, projected logit shift, random-direction baseline), and LEACE erasure of the compression concept fitted on real images only, against random subspaces of the same rank.

## Changes from the approved team plan

| Change | Reason |
|---|---|
| Threshold share as the headline number | AUC and balanced accuracy are on different scales, and an ANOVA splits variance, not the drop. |
| Spectral features removed from the metadata check, which is now an exact equality test | High-frequency statistics are where generator fingerprints live, so they should separate real from fake; the check would fail on correct data. |
| Clean vs Q95 detectability reported as a reference number | It shows the cue is learnable, not that the detector uses it. |
| Q95 and Q40 added to the test grid | Q40 is needed to test the no-Q40 augmentation; Q95 is the double-JPEG history. |
| JPEG at 256 px, then a 224 crop at offset 16 instead of a resize | A 0.875 resize after JPEG destroys the 8x8 grid; offset 16 keeps it aligned and makes the grid-shift test meaningful. |
| `jpeg_fixed` runs at Q70 and Q30 | Ceiling needed before concluding that evidence is erased. |
| LEACE fitted on real images with compression labels only | Fitting on real/fake labels would erase the decision direction itself. |
| Thresholds at FPR 1% fixed after scaling to the full data | A pilot val set has about 600 real images, so the threshold would rest on about 6 of them. |
| Chroma subsampling 4:2:0 at every Q, stated in the config | Q100 is not lossless with 4:2:0, which matters for the Q100 results. |

Known limitations to report: LDM and DDPM generate at 256 px, while real images and StyleGAN2 are 1024 px reduced by 4x box averaging, so the resampling history differs within the CelebA-HQ domain; compare the GAN pair with the diffusion pair. LDM is an unseen generator but not an unseen family, since DDPM is in training; a GAN-only training split (`holdout_sources=[ldm,ddpm]`) gives the family-level test. LDM and DDPM were trained on CelebA-HQ and may reproduce training faces; near-duplicates of real images are dropped (pHash, optional CLIP).

## Pipeline and compute

| Stage | Machine | Command | Guide |
|---|---|---|---|
| Download real images and identities | DGX | `make download` | [data](data.md) |
| Generate StyleGAN2, DDPM, LDM fakes | DGX/H100 | `make generate` | [data](data.md) |
| Audit, clean PNG, manifest, eval variants | DGX CPU | `make data` | [processing](processing.md) |
| Sanity gate | DGX | `make sanity-baseline sanity` | [sanity](sanity.md) |
| Feature cache, training | DGX/H100 | `make features train-all train-probes` | [training](training.md) |
| Scores, metrics, statistics, figures | DGX, or Colab from scores | `make evaluate metrics stats figures` | [evaluation](evaluation.md) |
| Decomposition, grid, probes, LEACE | Colab (CPU is enough) | `make analysis` | [analysis](analysis.md) |

The pipeline runs twice, as two steps. Step 1 is a pilot with 2,000 images per source (`make pilot`, about 2 to 2.5 hours on one H100), which runs every row of the table on real data. Step 2 is the full run with 10,000 images per source and 3,000 LDM images (`make full`, about 5 hours on one H100). Each command above takes `STAGE=full` for step 2. The two steps keep separate outputs, and only the full-run numbers go into the report.

## Timeline

| Week | Work |
|---|---|
| 1 | setup, download, generation, audit, processing |
| 2 | sanity gate on the pilot, baseline runs, first quality grid from the baseline scores |
| 3 | full data, feature cache, all training runs, evaluation and statistics |
| 4 | decomposition, grid, probes and LEACE, real-only correction |
| 5 | report, dataset card, model card, clean-machine rerun of `make full` |

## References

- Wang et al., CNN-generated images are surprisingly easy to spot... for now, CVPR 2020 (uncalibrated, two-shot, and oracle-threshold accuracy).
- Grommelt et al., Fake or JPEG? Revealing common biases in generated image detection datasets, ECCV Workshops 2024.
- Cannas et al., Is JPEG AI going to change image forensics?, arXiv 2412.03261 (score shifts of real and fake images under standard JPEG).
- Yang et al., Your AI-generated image detector can secretly achieve SOTA accuracy, if calibrated, AAAI 2026 (post-hoc logit offset).
- Guillaro et al., Quality-aware calibration for AI-generated image detection in the wild, CVPR 2026.
- Rosenfeld et al., Domain-adjusted regression, or: ERM may already learn features sufficient for out-of-distribution generalization, 2022 (probe at the target domain versus full retraining).
- Belrose et al., LEACE: perfect linear concept erasure in closed form, NeurIPS 2023.
- Ojha et al., Towards universal fake image detectors that generalize across generative models, CVPR 2023.
