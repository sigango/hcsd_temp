"""Datasets for training (on-the-fly JPEG augmentation) and evaluation (stored variants)."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from hcsd.config import aug_qualities, parse_variant
from hcsd.jpeg import jpeg

NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


def collate(batch):
    """Stack (uint8 HWC image, label, index) samples into numpy arrays.

    Workers return numpy instead of tensors: tensors are passed through /dev/shm, which is
    64 MB in many containers, while numpy batches are pickled through a pipe.
    """
    images, labels, idx = zip(*batch)
    return np.stack(images), np.asarray(labels), np.asarray(idx)


def make_loader(ds, batch_size: int, workers: int, shuffle=False, drop_last=False, persistent=False) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=workers,
                      collate_fn=collate, persistent_workers=persistent and workers > 0)


def to_device(x: np.ndarray, norm: str, device) -> torch.Tensor:
    """uint8 NHWC batch -> normalized float32 NCHW tensor on device (channels-last memory)."""
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in NORMS[norm])
    x = torch.from_numpy(x).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - mean) / std


def variant_path(cfg, row, variant: str) -> Path:
    if variant == "png":
        return Path(row["clean_path"])
    return Path(cfg.paths.compressed) / variant / f"{row['id']}.jpg"


def crop_offset(cfg, variant: str) -> int:
    # shift variants are stored as 248 px images shifted by s, see compress.py
    return cfg.image.crop_offset - parse_variant(variant)["shift"]


def center_crop(img: Image.Image, offset: int, size: int) -> Image.Image:
    return img.crop((offset, offset, offset + size, offset + size))


def active(manifest: pd.DataFrame, split: str, include_holdout: bool = False) -> pd.DataFrame:
    df = manifest[(manifest["split"] == split) & (manifest["dropped"] == "")]
    if not include_holdout:
        df = df[~df["holdout"]]
    return df.reset_index(drop=True)


class EvalDataset(Dataset):
    """Stored variant of each image, center crop at the aligned offset."""

    def __init__(self, df: pd.DataFrame, cfg, variant: str):
        self.rows = df.to_dict("records")
        self.cfg, self.variant = cfg, variant
        self.offset = crop_offset(cfg, variant)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(variant_path(self.cfg, row, self.variant)).convert("RGB")
        img = center_crop(img, self.offset, self.cfg.image.crop)
        return np.asarray(img), row["label"], i


class JpegDataset(Dataset):
    """Clean PNG compressed on the fly at a fixed quality (None = PNG), aligned center crop."""

    def __init__(self, df: pd.DataFrame, cfg, quality):
        self.rows = df.to_dict("records")
        self.cfg, self.quality = cfg, quality

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(row["clean_path"]).convert("RGB")
        if self.quality is not None:
            img = jpeg(img, self.quality, self.cfg.jpeg.subsampling, self.cfg.jpeg.optimize)
        img = center_crop(img, self.cfg.image.crop_offset, self.cfg.image.crop)
        return np.asarray(img), row["label"], i


class TrainDataset(Dataset):
    """JPEG augmentation with the same probability for both classes, then a grid-aligned random crop and flip."""

    def __init__(self, df: pd.DataFrame, cfg, aug, shuffle_labels: bool = False):
        self.rows = df.to_dict("records")
        self.labels = np.array([r["label"] for r in self.rows])
        if shuffle_labels:
            self.labels = np.random.default_rng(0).permutation(self.labels)
        self.cfg, self.aug = cfg, aug
        self.qualities = aug_qualities(aug)
        # offsets are multiples of 8 so training crops keep the same JPEG grid phase as evaluation
        self.offsets = list(range(0, cfg.image.clean_size - cfg.image.crop + 1, 8))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(row["clean_path"]).convert("RGB")
        if self.qualities and torch.rand(1).item() < self.aug.p:
            q = self.qualities[torch.randint(len(self.qualities), (1,)).item()]
            img = jpeg(img, q, self.cfg.jpeg.subsampling, self.cfg.jpeg.optimize)
        ox = self.offsets[torch.randint(len(self.offsets), (1,)).item()]
        oy = self.offsets[torch.randint(len(self.offsets), (1,)).item()]
        img = img.crop((ox, oy, ox + self.cfg.image.crop, oy + self.cfg.image.crop))
        if torch.rand(1).item() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return np.asarray(img), int(self.labels[i]), i
