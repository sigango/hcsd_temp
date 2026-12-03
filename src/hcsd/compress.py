"""Write the fixed evaluation variants of val and test once and record their SHA-256.

Variants (all compressed at 256 px, before the 224 crop, with the same jpeg() for both classes):
  q{Q}          one compression at quality Q
  pre{P}_q{Q}   compressed at P first, then at Q (double JPEG history)
  shift{s}_q{Q} test only; image shifted by s px before compression so the 8x8
                grid is misaligned by s px inside the model crop, content unchanged
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from hcsd.config import load_config
from hcsd.jpeg import jpeg, jpeg_bytes
from hcsd.utils import sha256_bytes

SHIFT_SIZE = 248  # 256 - 8, enough room for shifts 0..7 around the 16 px crop offset


def shifted(img: Image.Image, s: int) -> Image.Image:
    return img.crop((s, s, s + SHIFT_SIZE, s + SHIFT_SIZE))


def write_variants(row: dict, out: Path, jcfg: dict) -> list[dict]:
    img = Image.open(row["clean_path"]).convert("RGB")
    kw = {"subsampling": jcfg["subsampling"], "optimize": jcfg["optimize"]}
    jobs = [(f"q{q}", img, q) for q in jcfg["eval_qualities"]]
    pre = jpeg(img, jcfg["precompress_quality"], **kw)
    jobs += [(f"pre{jcfg['precompress_quality']}_q{q}", pre, q) for q in jcfg["eval_qualities"]]
    if row["split"] == "test":
        jobs += [(f"shift{s}_q{q}", shifted(img, s), q) for q in jcfg["shift_qualities"] for s in jcfg["shifts"]]
    recs = []
    for variant, src, q in jobs:
        target = out / variant / f"{row['id']}.jpg"
        if target.exists():
            data = target.read_bytes()
        else:
            data = jpeg_bytes(src, q, **kw)
            target.write_bytes(data)
        recs.append({"id": row["id"], "split": row["split"], "variant": variant, "sha256": sha256_bytes(data), "bytes": len(data)})
    return recs


def main():
    cfg = load_config()
    manifest = pd.read_parquet(cfg.paths.manifest)
    rows = manifest[manifest["split"].isin(["val", "test"])][["id", "split", "clean_path"]].to_dict("records")
    out = Path(cfg.paths.compressed)
    jcfg = {
        "subsampling": cfg.jpeg.subsampling,
        "optimize": cfg.jpeg.optimize,
        "eval_qualities": list(cfg.jpeg.eval_qualities),
        "precompress_quality": cfg.jpeg.precompress_quality,
        "shift_qualities": list(cfg.jpeg.shift_qualities),
        "shifts": list(cfg.jpeg.shifts),
    }
    variants = [f"q{q}" for q in jcfg["eval_qualities"]]
    variants += [f"pre{jcfg['precompress_quality']}_q{q}" for q in jcfg["eval_qualities"]]
    variants += [f"shift{s}_q{q}" for q in jcfg["shift_qualities"] for s in jcfg["shifts"]]
    for v in variants:
        (out / v).mkdir(parents=True, exist_ok=True)
    fn = partial(write_variants, out=out, jcfg=jcfg)
    recs = []
    with Pool(cfg.workers) as pool:
        for r in tqdm(pool.imap(fn, rows, chunksize=8), total=len(rows), desc="compress"):
            recs += r
    pd.DataFrame(recs).to_parquet(out / "hashes.parquet", index=False)
    print(f"{len(recs)} files in {len(variants)} variants")


if __name__ == "__main__":
    main()
