"""Generate fake faces with the pretrained CelebA-HQ 256 diffusion models (LDM and DDPM).

One seed per image, so every file can be regenerated: seed{seed:06d}.png.
Split a large job across GPUs with disjoint --start-seed ranges.
"""

import argparse
import contextlib
from pathlib import Path

import torch
from tqdm import tqdm

MODELS = {"ldm": "CompVis/ldm-celebahq-256", "ddpm": "google/ddpm-celebahq-256"}


def build_pipeline(model: str, sampler: str, device, dtype):
    from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline, LDMPipeline

    if model == "ldm":
        pipe = LDMPipeline.from_pretrained(MODELS["ldm"], torch_dtype=dtype)
    elif sampler == "ddim":
        base = DDPMPipeline.from_pretrained(MODELS["ddpm"], torch_dtype=dtype)
        pipe = DDIMPipeline(unet=base.unet, scheduler=DDIMScheduler.from_config(base.scheduler.config))
    else:
        pipe = DDPMPipeline.from_pretrained(MODELS["ddpm"], torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def sample_ldm(pipe, generators, steps: int, device, autocast) -> list:
    """LDMPipeline.__call__ with eta=0, with only the UNet under autocast.

    The pipeline draws its noise on the CPU in float32 and never casts it to the UNet dtype,
    so it cannot run in fp16; here the scheduler and the VQ decoder stay in float32.
    """
    from diffusers.utils.torch_utils import randn_tensor

    unet, vqvae, scheduler = pipe.unet, pipe.vqvae, pipe.scheduler
    size = unet.config.sample_size
    latents = randn_tensor((len(generators), unet.config.in_channels, size, size), generator=generators)
    latents = latents.to(device) * scheduler.init_noise_sigma
    scheduler.set_timesteps(steps)
    with torch.no_grad():
        for t in scheduler.timesteps:
            with autocast():
                noise = unet(scheduler.scale_model_input(latents, t), t).sample
            latents = scheduler.step(noise.float(), t, latents, eta=0.0).prev_sample
        image = vqvae.decode(latents / vqvae.config.scaling_factor).sample
    image = (image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
    return pipe.numpy_to_pil(image)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=None, help="default: 200 for LDM (model card), 100 DDIM steps for DDPM")
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim", help="DDPM model only; ddpm = 1000-step ancestral")
    p.add_argument("--out", default=None, help="default: data/raw/<model>")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    autocast = contextlib.nullcontext
    if args.model == "ldm":
        dtype = torch.float32
        if device.type == "cuda":
            autocast = lambda: torch.autocast("cuda", dtype=torch.float16)  # noqa: E731
    steps = args.steps or (200 if args.model == "ldm" else (100 if args.sampler == "ddim" else 1000))
    out = Path(args.out or f"data/raw/{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    pipe = build_pipeline(args.model, args.sampler, device, dtype)

    seeds = [s for s in range(args.start_seed, args.start_seed + args.n) if not (out / f"seed{s:06d}.png").exists()]
    for i in tqdm(range(0, len(seeds), args.batch), desc=args.model):
        batch = seeds[i : i + args.batch]
        if args.model == "ldm":
            gens = [torch.Generator().manual_seed(s) for s in batch]
            images = sample_ldm(pipe, gens, steps, device, autocast)
        else:
            gens = [torch.Generator(device=device).manual_seed(s) for s in batch]
            kwargs = {"batch_size": len(batch), "generator": gens, "num_inference_steps": steps, "output_type": "pil"}
            if args.sampler == "ddim":
                kwargs["eta"] = 0.0
            images = pipe(**kwargs).images
        for s, img in zip(batch, images):
            img.save(out / f"seed{s:06d}.png")


if __name__ == "__main__":
    main()
