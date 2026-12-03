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

The pilot (step 1) and the full run (step 2) share `data/raw/`. Generation skips seeds that already exist, so step 2 only adds images.

```bash
make download generate               # pilot: CelebA-HQ (all 30k), identity files, 2 FFHQ shards; 2,000 images per generator
make download generate STAGE=full    # full run: 10 FFHQ shards; 10,000 StyleGAN2 and DDPM, 3,000 LDM
```

`make generate` starts StyleGAN2 in the background (log in `logs/generate_stylegan2_<stage>.log`) while DDPM and then LDM use the GPU. StyleGAN2 spends most of its time writing 1024 px PNG files on the CPU, about 0.3 s per image, so its missing seeds are split over `PROCS=4` processes on the same GPU; one process would need about an hour for 10,000 images. Its first run creates `envs/stylegan2` and clones the official repository. Each generator also runs on its own: `make generate-stylegan2`, `make generate-ddpm`, `make generate-ldm`.

With several GPUs, give each generator its own GPU and split DDPM by seed range:

```bash
CUDA_VISIBLE_DEVICES=0 python -m hcsd.generate --model ddpm --n 5000 --start-seed 0 &
CUDA_VISIBLE_DEVICES=1 python -m hcsd.generate --model ddpm --n 5000 --start-seed 5000 &
CUDA_VISIBLE_DEVICES=2 python -m hcsd.generate --model ldm --n 3000 &
CUDA_VISIBLE_DEVICES=3 bash scripts/generate_stylegan2.sh 10000 8 &
wait
```

## Options

- `hcsd.download --only celebahq identity ffhq`: download a subset; `--ffhq-shards K` downloads K x 1000 FFHQ images; `--cache` sets the Hugging Face cache (default `data/downloads/`, delete it after extraction to free 13 GB).
- `hcsd.generate --sampler ddpm`: 1000-step ancestral sampling for DDPM instead of the default 100 DDIM steps (about 10x slower, same network). `--steps` overrides the step count (LDM default 200, as on its model card). `--batch` sets the batch size (64 fits easily on an H100 in fp16).
- LDM is test-only, and the cross-generator test pairs it with the CelebA-HQ real test images (about 1,500 in the full run), so the full run generates 3,000 LDM images (`N_LDM=3000`) and the pilot 2,000.
- `scripts/generate_stylegan2.sh N PROCS` generates the missing seeds among 0 to N-1 with PROCS processes.
- Google Drive often refuses `identity_CelebA.txt` for up to a day (quota). `make download` then finishes the other sources and stops with an error. Copy the file into `data/raw/meta/` (from the CelebA page, `Anno/identity_CelebA.txt`, or from the Drive link in a browser), check that `md5sum data/raw/meta/identity_CelebA.txt` prints `32bd1bd63d3c78cd57e08160ec5ed1e2`, and rerun the command; finished downloads are skipped. Without the file the split falls back to one group per image and the sanity report shows `identity_source: none`.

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

## Runtime (one H100, estimated)

The full-run column counts only the images added to the pilot. The DDPM pilot time was measured on an H100 SXM with StyleGAN2 running next to it; the other numbers are estimates from model FLOPs and CPU timings.

| Step | Pilot | Full run |
|---|---|---|
| Download | 10 to 20 min | 10 to 15 min (8 more FFHQ shards), bandwidth bound |
| DDPM, 100 DDIM steps | 14 min (0.4 s per image) | 45 to 55 min for 8,000 more |
| LDM, 200 steps | about 10 min | about 5 min for 1,000 more |
| StyleGAN2, 4 processes in the background | about 10 min with the environment setup | about 15 min for 8,000 more |
| `make generate` in total | about 25 min | 50 to 60 min |
