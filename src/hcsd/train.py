"""Train one detector configuration (Hydra).

  python -m hcsd.train model=resnet50 aug=none seed=0
  python -m hcsd.train --multirun model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=0,1,2
  python -m hcsd.train model=clip_probe aug=jpeg_random      # needs cached features (hcsd.features)
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from hcsd.config import aug_qualities
from hcsd.data import EvalDataset, TrainDataset, active
from hcsd.models import LinearProbe, build_classifier
from hcsd.utils import get_device, run_info, save_json, set_seed


def balanced_accuracy(labels, logits, threshold=0.0) -> float:
    pred = logits > threshold
    return 0.5 * (pred[labels == 1].mean() + (~pred[labels == 0]).mean())


def log(run_dir: Path, rec: dict) -> None:
    print(json.dumps(rec))
    with open(run_dir / "metrics.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


@torch.no_grad()
def predict(model, loader, device, limit=None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for step, (x, y, _) in enumerate(loader):
        if limit is not None and step >= limit:
            break
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().reshape(-1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def train_finetune(cfg, run_dir: Path, device) -> None:
    manifest = pd.read_parquet(cfg.paths.manifest)
    train_df, val_df = active(manifest, "train"), active(manifest, "val")
    m = cfg.model
    model = build_classifier(m.arch, m.pretrained).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    workers = int(m.loader_workers)
    train_ds = TrainDataset(train_df, cfg, cfg.aug, m.norm, shuffle_labels=cfg.shuffle_labels)
    loader = DataLoader(train_ds, batch_size=m.batch_size, shuffle=True, num_workers=workers, drop_last=True,
                        pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    val_loader = DataLoader(EvalDataset(val_df, cfg, cfg.aug.select_variant, m.norm), batch_size=2 * m.batch_size,
                            num_workers=workers, pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=m.lr, weight_decay=m.weight_decay)
    steps = m.epochs * (len(loader) if cfg.limit_batches is None else min(len(loader), cfg.limit_batches))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    loss_fn = nn.BCEWithLogitsLoss()
    best, bad = -np.inf, 0
    for epoch in range(m.epochs):
        model.train()
        losses = []
        for step, (x, y, _) in enumerate(loader):
            if cfg.limit_batches is not None and step >= cfg.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).squeeze(1).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        logits, labels = predict(model, val_loader, device, cfg.limit_batches)
        auc = roc_auc_score(labels, logits) if len(np.unique(labels)) == 2 else float("nan")
        log(run_dir, {"epoch": epoch, "loss": float(np.mean(losses)), "val_auc": auc,
                      "val_ba0": float(balanced_accuracy(labels, logits)), "select": cfg.aug.select_variant})
        torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "last.pt")
        if auc > best:
            best, bad = auc, 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best.pt")
        else:
            bad += 1
            if bad >= m.patience:
                break


def train_probe(cfg, run_dir: Path, device) -> None:
    from hcsd.features import load_features

    m = cfg.model
    manifest = pd.read_parquet(cfg.paths.manifest).set_index("id")
    x_png, ids = load_features(cfg, m.backbone, "train", "png")
    y = torch.tensor(manifest.loc[ids, "label"].to_numpy(), dtype=torch.float32)
    variants = ["png"] + [f"q{q}" for q in aug_qualities(cfg.aug)]
    feats = torch.from_numpy(np.stack([x_png] + [load_features(cfg, m.backbone, "train", v)[0] for v in variants[1:]]))
    x_val, ids_val = load_features(cfg, m.backbone, "val", cfg.aug.select_variant)
    keep = ~manifest.loc[ids_val, "holdout"].to_numpy()
    x_val, y_val = torch.from_numpy(x_val[keep]).float(), manifest.loc[ids_val[keep], "label"].to_numpy()
    if cfg.shuffle_labels:
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))]

    ref = torch.from_numpy(x_png).float()
    probe = LinearProbe(ref.shape[1], ref.mean(0), ref.std(0).clamp_min(1e-6)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=m.lr, weight_decay=m.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    p_aug = float(cfg.aug.p)
    best, bad, best_state = -np.inf, 0, None
    n = len(y)
    for epoch in range(m.epochs):
        probe.train()
        perm = torch.randperm(n)
        losses = []
        for start in range(0, n, m.batch_size):
            idx = perm[start : start + m.batch_size]
            if len(variants) > 1 and p_aug > 0:
                use_aug = torch.rand(len(idx)) < p_aug
                choice = torch.where(use_aug, torch.randint(1, len(variants), (len(idx),)), torch.zeros(len(idx), dtype=torch.long))
            else:
                choice = torch.zeros(len(idx), dtype=torch.long)
            f = feats[choice, idx].float().to(device)
            loss = loss_fn(probe(f), y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        probe.eval()
        with torch.no_grad():
            logits = probe(x_val.to(device)).cpu().numpy()
        auc = roc_auc_score(y_val, logits)
        log(run_dir, {"epoch": epoch, "loss": float(np.mean(losses)), "val_auc": auc,
                      "val_ba0": float(balanced_accuracy(y_val, logits)), "select": cfg.aug.select_variant})
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
        else:
            bad += 1
            if bad >= m.patience:
                break
    torch.save({"model": best_state, "backbone": m.backbone, "dim": ref.shape[1]}, run_dir / "probe.pt")


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    set_seed(cfg.seed)
    device = get_device()
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    save_json(run_info(OmegaConf.to_container(cfg, resolve=True)), run_dir / "run_info.json")
    if cfg.model.kind == "finetune":
        train_finetune(cfg, run_dir, device)
    else:
        train_probe(cfg, run_dir, device)
    (run_dir / "DONE").touch()


if __name__ == "__main__":
    main()
