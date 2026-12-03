# Sanity gate

Checks that the processed data cannot be solved by anything other than image content and that the training code works, before any real training run. Gates must pass; reference checks are recorded for the report.

## Requirements

Processing finished ([processing](processing.md)). One GPU for the short baseline run; the other checks run on CPU in a few minutes.

## Commands

```bash
make sanity-baseline   # ResNet-50, 3 epochs, scored at PNG/90/70/50/30 (runs/<stage>/_sanity/, ignored by later steps)
make sanity            # all checks; exit code 1 if a gate fails
python -m hcsd.sanity.run "only=[split_leakage,jpeg_determinism]"   # a subset
```

The gate runs in both steps (`STAGE=full`, or `stage=full` for the direct command), and `make pilot` and `make full` stop at a failed gate before any training run.

## Checks

| Check | Type | Passes when |
|---|---|---|
| `split_leakage` | gate | no id, SHA-256, identity group, or CelebA identity in two splits; no held-out image in train or val |
| `jpeg_determinism` | gate | compressing twice gives identical bytes, and stored files match their recorded and recomputed hashes |
| `compression_detectability` | reference | AUC of clean vs Q95 among real CelebA-HQ images: shows the compression cue is learnable, not that a detector uses it |
| `source_separability` | reference | AUC of FFHQ vs CelebA-HQ (both real): size of the dataset bias the domain pairing has to absorb |
| `metadata_identity` | gate | all clean PNGs share format, mode, size, and metadata keys; all files of a JPEG variant share the same quantization tables. PNG byte size is reported, not gated, because it follows image content |
| `spectral_fingerprint` | reference | AUC of real vs fake on block-DCT statistics at PNG, Q90, and Q50; expected well above 0.5 because generator fingerprints are high-frequency |
| `shuffled_labels` | gate | a classifier trained on shuffled labels scores within 3 standard errors of AUC 0.5 on the test set |
| `overfit_small` | gate | ResNet-18 reaches 100% training accuracy on 64 images |
| `quick_baseline` | reference | AUC per quality of the 3-epoch ResNet-50; the drop should already be visible |

If a gate fails, fix the data or the code and rerun processing; do not start training.

## Outputs

`results/<stage>/sanity/<check>.json` for every check, and a PASS/FAIL/info line per check on stdout.

## Runtime

`make sanity-baseline` about 5 minutes on an H100 for the pilot and 10 for the full run; `make sanity` 3 to 5 minutes on CPU.
