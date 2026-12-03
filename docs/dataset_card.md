# Dataset card

Fill in the numbers from `results/full/audit/summary.csv`, `results/full/data/split_summary.csv`, `results/full/data/dropped.csv`, and `data/full/compressed/hashes.parquet` after the full run.

## Composition

| Source | Label | Domain | Generator / origin | Native format | Images (train / val / test) | Dropped (pHash / CLIP / balance) |
|---|---|---|---|---|---|---|
| celebahq | real | CelebA-HQ | CelebAMask-HQ release | 1024 JPEG, estimated Q: | | |
| ffhq | real | FFHQ | images1024x1024 | 1024 lossless WebP | | |
| stylegan2 | fake | FFHQ | StyleGAN2-ADA ffhq.pkl, truncation 1, seeds 0..N-1 | 1024 PNG | | |
| ddpm | fake | CelebA-HQ | google/ddpm-celebahq-256, DDIM 100 steps, eta 0 | 256 PNG | | |
| ldm | fake (held out) | CelebA-HQ | CompVis/ldm-celebahq-256, 200 steps, eta 0 | 256 PNG | test only: | |

## Processing

- 1024 px sources reduced to 256 px by 4x4 box averaging; 256 px sources not resampled; model input is the 224 px crop at offset 16.
- JPEG: Pillow (version in `run_info.json`), 4:2:0 chroma subsampling, `optimize=False`, qualities 100, 95, 90, 70, 50, 40, 30; double-JPEG variants with Q95 first; grid-shift variants at Q90, Q70, Q30.
- Splits 70/15/15, identity-disjoint for CelebA-HQ (CelebA identities), balanced real/fake per split and domain.
- SHA-256 of every evaluation file in `data/full/compressed/hashes.parquet`.

## Known limitations

- CelebA-HQ originals carry a JPEG history; FFHQ and the fakes do not.
- Resampling history differs within the CelebA-HQ domain (real 1024 reduced 4x, diffusion fakes native 256).
- LDM and DDPM were trained on CelebA-HQ and may reproduce training faces; near-duplicates of real images were removed, others may remain.
- FFHQ has no identity labels, so FFHQ is split per image.

## Licenses

CelebA and CelebA-HQ: non-commercial research use. FFHQ: CC BY-NC-SA 4.0 (NVIDIA). StyleGAN2-ADA weights: NVIDIA Source Code License. The processed data is not redistributed.
