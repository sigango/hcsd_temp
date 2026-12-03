"""Convert raw images of every source to 256x256 RGB PNG in data/<stage>/clean and index them."""

import re
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from hcsd.config import load_config
from hcsd.jpeg import estimate_quality
from hcsd.utils import sha256_file

EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SEED_RE = re.compile(r"seed(\d+)")


def list_raw(raw_dir: Path) -> list[Path]:
    return sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in EXTS)


def select(files: list[Path], n: int, seed: int) -> list[Path]:
    if len(files) <= n:
        return files
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(files), size=n, replace=False))
    return [files[i] for i in idx]


def to_clean(img: Image.Image, size: int):
    """Resample to `size` with one rule per native size, shared by both classes.

    Integer factors use Image.reduce (exact box average over k x k blocks), so a
    1024 real photo and a 1024 StyleGAN2 image follow the same path. 256 sources
    (LDM, DDPM) are not resampled at all.
    """
    img = img.convert("RGB")
    w, h = img.size
    if w != h:
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        w = s
    if w == size:
        return img, "none"
    if w % size == 0:
        return img.reduce(w // size), f"box{w // size}"
    return img.resize((size, size), Image.LANCZOS), "lanczos"


def process_one(path: Path, source: str, out_dir: Path, size: int) -> dict:
    with Image.open(path) as im:
        fmt, mode, (w, h) = im.format, im.mode, im.size
        est_q, q_err = estimate_quality(im) if fmt == "JPEG" else (None, None)
        sampling = None
        if fmt == "JPEG":
            from PIL import JpegImagePlugin

            sampling = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im))
        clean, resample = to_clean(im, size)
    image_id = f"{source}_{path.stem}"
    target = out_dir / f"{image_id}.png"
    if not target.exists():
        clean.save(target, format="PNG", compress_level=6)
    m = SEED_RE.search(path.stem)
    return {
        "id": image_id,
        "source": source,
        "raw_path": str(path),
        "clean_path": str(target),
        "orig_format": fmt,
        "orig_mode": mode,
        "orig_w": w,
        "orig_h": h,
        "orig_est_q": est_q,
        "orig_q_err": q_err,
        "orig_subsampling": sampling,
        "resample": resample,
        "seed": int(m.group(1)) if m else None,
        "sha256": sha256_file(target),
    }


def main():
    cfg = load_config()
    raw, clean = Path(cfg.paths.raw), Path(cfg.paths.clean)
    rows = []
    for k, (source, meta) in enumerate(cfg.sources.items()):
        src_dir = raw / source
        if not src_dir.exists():
            print(f"skip {source}: {src_dir} does not exist")
            continue
        files = select(list_raw(src_dir), cfg.n_per_source, cfg.seed + k)
        out_dir = clean / source
        out_dir.mkdir(parents=True, exist_ok=True)
        fn = partial(process_one, source=source, out_dir=out_dir, size=cfg.image.clean_size)
        with Pool(cfg.workers) as pool:
            recs = list(tqdm(pool.imap(fn, files, chunksize=16), total=len(files), desc=source))
        for r in recs:
            r.update(label=meta.label, family=meta.family, domain=meta.domain)
        rows += recs
    df = pd.DataFrame(rows)
    clean.mkdir(parents=True, exist_ok=True)
    df.to_parquet(clean / "index.parquet", index=False)
    print(df.groupby("source").agg(n=("id", "size"), resample=("resample", "first"), fmt=("orig_format", "first")))


if __name__ == "__main__":
    main()
