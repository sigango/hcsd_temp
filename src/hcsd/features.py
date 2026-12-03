"""Cache frozen-backbone features for every split and variant.

Train features are computed from the clean PNG compressed on the fly (png and every
augmentation quality); val/test features come from the stored variants, so probes and
the fine-tuned models see exactly the same evaluation bytes.

  python -m hcsd.features backbone=clip_vitl14
  python -m hcsd.features backbone=resnet_ckpt run=runs/pilot/resnet50/none/seed0
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from hcsd.config import eval_variants, load_config
from hcsd.data import EvalDataset, JpegDataset, active
from hcsd.models import FrozenBackbone
from hcsd.utils import get_device, save_json

AUG_QUALITIES = [100, 95, 90, 80, 70, 60, 50, 40, 30]


def feature_dir(cfg, name: str) -> Path:
    return Path(cfg.paths.features) / name


def extract(model, loader, device) -> np.ndarray:
    out = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for x, _, _ in loader:
            out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def load_features(cfg, name: str, split: str, variant: str):
    d = feature_dir(cfg, name) / split
    return np.load(d / f"{variant}.npy"), np.load(d / "ids.npy", allow_pickle=True)


def main():
    cfg = load_config()
    backbone = cfg.get("backbone", "clip_vitl14")
    device = get_device()
    if backbone == "resnet_ckpt":
        run = Path(cfg.run)
        run_cfg = OmegaConf.load(run / "config.yaml")
        model = FrozenBackbone("resnet_ckpt", checkpoint=str(run / "best.pt"), arch=run_cfg.model.arch)
        name = "resnet_" + "_".join(run.parts[-3:])
    else:
        model = FrozenBackbone(backbone, pretrained=cfg.get("pretrained", True))
        name = backbone
    model = model.to(device)
    out = feature_dir(cfg, name)
    batch, workers = int(cfg.get("batch", 256)), int(cfg.get("loader_workers", cfg.workers))
    manifest = pd.read_parquet(cfg.paths.manifest)
    train_qualities = list(cfg.get("train_qualities", AUG_QUALITIES))

    for split in cfg.get("splits", ["train", "val", "test"]):
        df = active(manifest, split, include_holdout=(split == "test"))
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        ids = df["id"].to_numpy(dtype=object)
        if (d / "ids.npy").exists() and not np.array_equal(np.load(d / "ids.npy", allow_pickle=True), ids):
            # the manifest changed since these features were written
            for f in d.glob("*.npy"):
                f.unlink()
        np.save(d / "ids.npy", ids)
        if split == "train":
            jobs = [("png", JpegDataset(df, cfg, None, model.norm))]
            jobs += [(f"q{q}", JpegDataset(df, cfg, q, model.norm)) for q in train_qualities]
        else:
            variants = [v for v in eval_variants(cfg) if split == "test" or not v.startswith("shift")]
            jobs = [(v, EvalDataset(df, cfg, v, model.norm)) for v in variants]
        for variant, ds in tqdm(jobs, desc=f"{name}/{split}"):
            if (d / f"{variant}.npy").exists():
                continue
            loader = DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=device.type == "cuda")
            np.save(d / f"{variant}.npy", extract(model, loader, device))
    save_json({"backbone": name, "dim": model.dim, "norm": model.norm}, out / "info.json")


if __name__ == "__main__":
    main()
