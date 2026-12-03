# Data: download and generation

Fills `data/raw/` with two real sources, three fake sources, and the CelebA identity metadata. Run on the GPU machine; nothing here needs to be downloaded to a laptop.

## Sources

| Source | Label | Domain | Native size | Where it comes from |
|---|---|---|---|---|
| `celebahq` | real | CelebA-HQ | 1024 JPEG | CelebAMask-HQ zip (`liusq/CelebAMask-HQ` on Hugging Face, 3.15 GB) |
| `ffhq` | real | FFHQ | 1024 lossless WebP | `gaunernst/ffhq-1024-wds` on Hugging Face, 1000 images per 1 GB shard |
| `stylegan2` | fake | FFHQ | 1024 PNG | StyleGAN2-ADA `ffhq.pkl`, truncation 1 |
| `ddpm` | fake | CelebA-HQ | 256 PNG | `google/ddpm-celebahq-256` |
| `ldm` | fake, held out | CelebA-HQ | 256 PNG | `CompVis/ldm-celebahq-256` |

Each fake source is paired with the real source its generator was trained on, so the detector cannot separate the classes by face style alone. CelebA identities come from `identity_CelebA.txt` (the file torchvision uses, checked by MD5) and the CelebA-HQ to CelebA mapping inside the CelebAMask-HQ zip. CelebA-HQ originals are JPEG files and FFHQ files are lossless; the audit in [processing](processing.md) records this history.

## Commands

Pilot (`N=2000`) first, then the full run (`N=10000`). Generation skips seeds that already exist, so the full run only adds images.

```bash
make download N=2000             # CelebA-HQ (all 30k), identity files, ceil(N/1000) FFHQ shards
make generate-stylegan2 N=2000   # first run creates envs/stylegan2 and clones the official repo
make generate-ddpm N=2000
make generate-ldm N=2000
```

Spread generation over several GPUs with disjoint seed ranges:

```bash
CUDA_VISIBLE_DEVICES=0 python -m hcsd.generate --model ddpm --n 5000 --start-seed 0 &
CUDA_VISIBLE_DEVICES=1 python -m hcsd.generate --model ddpm --n 5000 --start-seed 5000 &
CUDA_VISIBLE_DEVICES=2 bash scripts/generate_stylegan2.sh 5000 0 &
CUDA_VISIBLE_DEVICES=3 bash scripts/generate_stylegan2.sh 5000 5000 &
wait
```

## Options

- `hcsd.download --only celebahq identity ffhq`: download a subset; `--ffhq-shards K` downloads K x 1000 FFHQ images; `--cache` sets the Hugging Face cache (default `data/downloads/`, delete it after extraction to free 13 GB).
- `hcsd.generate --sampler ddpm`: 1000-step ancestral sampling for DDPM instead of the default 100 DDIM steps (about 10x slower, same network). `--steps` overrides the step count (LDM default 200, as on its model card). `--batch` sets the batch size (64 fits easily on an H100 in fp16).
- LDM is test-only, and the cross-generator test pairs it with the CelebA-HQ real test images (about 1,500 in the full run), so 3,000 LDM images are enough: `make generate-ldm N=3000`.
- If Google Drive refuses `identity_CelebA.txt` (quota), download `Anno/identity_CelebA.txt` from the CelebA page by hand into `data/raw/meta/`. Without it the split falls back to one group per image and the sanity report shows `identity_source: none`.

## Outputs

```
data/raw/celebahq/0.jpg ... 29999.jpg
data/raw/ffhq/00000.webp ...
data/raw/stylegan2/seed0000.png ...
data/raw/ddpm/seed000000.png ...
data/raw/ldm/seed000000.png ...
data/raw/meta/CelebA-HQ-to-CelebA-mapping.txt, identity_CelebA.txt
```

The seed is part of every fake file name and is copied into the manifest, so each fake can be regenerated.

## Runtime (one H100, approximate)

| Step | Pilot (2k) | Full (10k) |
|---|---|---|
| Download | 5 to 15 min | 15 to 40 min, bandwidth bound |
| StyleGAN2 | 5 min | 25 min (longer if the CUDA ops fall back to the reference implementation) |
| DDPM, 100 DDIM steps | 8 min | 40 min |
| LDM, 200 steps | 5 min | 8 min for 3k |
