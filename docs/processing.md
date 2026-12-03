# Processing: audit, clean images, manifest, evaluation variants

Turns the raw sources into one processed dataset in which real and fake images went through exactly the same steps, with identity-disjoint balanced splits and fixed compressed test sets.

## Requirements

`data/raw/` filled as in [data](data.md). CPU only; set `workers` to the number of cores.

## Commands

```bash
make data ARGS="workers=32"               # pilot
make data STAGE=full ARGS="workers=32"    # full run
```

which runs, in order (shown for the pilot; add `stage=full` for the full run):

```bash
python -m hcsd.audit          # format and JPEG history per source
python -m hcsd.preprocess     # 256 px RGB PNG in data/<stage>/clean/ (2,000 or 10,000 per source)
python -m hcsd.manifest       # identities, dedupe, splits -> data/<stage>/manifest.parquet
python -m hcsd.compress       # val/test variants -> data/<stage>/compressed/
```

## What each step does

**Audit.** For 200 files per source: format, size, estimated JPEG quality (read from the quantization tables with the IJG formula), chroma subsampling, whether WebP is lossless, EXIF and ICC presence. Read `results/<stage>/audit/summary.csv` before training: CelebA-HQ carries a JPEG history and the other sources do not, which is why every image later receives the same pre-compression in the double-JPEG test.

**Clean images.** Every image becomes a 256 px RGB PNG with one rule per native size: 1024 px sources are reduced by exact 4x4 box averaging (`Image.reduce`), and 256 px sources are not resampled. The model input is the 224 px crop at offset 16, so no resize ever happens after JPEG and the 8x8 grid of a compressed image is aligned with the crop.

**Manifest.** CelebA-HQ images get their CelebA identity; near-duplicates are found with pHash (Hamming distance at most 6, optionally CLIP cosine above 0.95 with `dedupe.clip=true`), and in each duplicate group a real image is kept, so fakes that reproduce a training face are removed. Splits are 70/15/15 by identity group per source; LDM goes entirely to test. Real and fake counts are then equalized per split and domain.

**Evaluation variants.** For val and test, every image is compressed once with the shared `jpeg()` function (Pillow, 4:2:0 subsampling, `optimize=False`) and stored with its SHA-256:

| Variant | Meaning |
|---|---|
| `q{Q}` for Q in 100, 95, 90, 70, 50, 40, 30 | one compression at Q |
| `pre95_q{Q}` | compressed at 95 first, then at Q |
| `shift{s}_q{Q}` (test, Q in 90, 70, 30, s in 1..7) | same content, 8x8 grid shifted by s px inside the crop |

Training images are never stored compressed; augmentation compresses them on the fly with the same function.

## Main options

`n_per_source`, `holdout_sources`, `split.*`, `jpeg.eval_qualities`, `jpeg.precompress_quality`, `jpeg.shift_qualities`, `dedupe.phash_max_hamming`, `dedupe.clip`, and `workers`, all in `configs/project.yaml`.

## Outputs

| Path | Content |
|---|---|
| `results/<stage>/audit/formats.csv`, `summary.csv` | per-file and per-source audit |
| `data/<stage>/clean/<source>/<id>.png`, `data/<stage>/clean/index.parquet` | clean images with original format, estimated Q, resampling rule, seed, SHA-256 |
| `data/<stage>/manifest.parquet` | one row per image: label, source, family, domain, identity, group, split, dropped reason, pHash, SHA-256 |
| `results/<stage>/data/split_summary.csv`, `dropped.csv`, `eval_sets.json` | counts per split and source, dropped images per reason, size of the within- and cross-generator test sets |
| `data/<stage>/compressed/<variant>/<id>.jpg`, `hashes.parquet` | fixed evaluation variants and their hashes |

## Runtime (32 cores)

Pilot about 5 minutes; full run 10 to 20 minutes, most of it writing files in `compress` (35 variants per test image, about 400k files, slower on a network file system).
