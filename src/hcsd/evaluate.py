"""Score every val/test image under every stored variant for one run or all runs.

  python -m hcsd.evaluate run=runs/pilot/resnet50/none/seed0
  python -m hcsd.evaluate                       # every finished run under paths.runs

Writes <run>/scores.parquet with one logit per (image, variant). Thresholds, metrics
and every figure are recomputed from these files; models are not run again.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from hcsd.config import eval_variants, load_config, parse_variant
from hcsd.data import EvalDataset, active
from hcsd.models import LinearProbe, build_classifier
from hcsd.utils import get_device

META = ["id", "label", "source", "family", "domain", "holdout"]


def finished_runs(root: Path) -> list[Path]:
    """Runs with a DONE marker; folders starting with "_" (sanity runs) are skipped."""
    runs = [p.parent for p in root.rglob("DONE")]
    return sorted(r for r in runs if not any(part.startswith("_") for part in r.relative_to(root).parts))


def score_finetune(run: Path, run_cfg, cfg, manifest, device, variants) -> pd.DataFrame:
    model = build_classifier(run_cfg.model.arch, pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    frames = []
    for split in ("val", "test"):
        df = active(manifest, split, include_holdout=(split == "test"))
        for v in variants:
            if v.startswith("shift") and split != "test":
                continue
            loader = DataLoader(EvalDataset(df, cfg, v, run_cfg.model.norm), batch_size=256,
                                num_workers=int(cfg.workers), pin_memory=device.type == "cuda")
            out = []
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for x, _, _ in tqdm(loader, desc=f"{split}/{v}", leave=False):
                    out.append(model(x.to(device, non_blocking=True)).float().reshape(-1).cpu().numpy())
            frames.append(df[META].assign(split=split, variant=v, logit=np.concatenate(out)))
    return pd.concat(frames, ignore_index=True)


def score_probe(run: Path, cfg, manifest, device, variants) -> pd.DataFrame:
    from hcsd.features import load_features

    state = torch.load(run / "probe.pt", map_location="cpu", weights_only=True)
    probe = LinearProbe(state["dim"], torch.zeros(state["dim"]), torch.ones(state["dim"]))
    probe.load_state_dict(state["model"])
    probe = probe.to(device).eval()
    meta = manifest.set_index("id")
    frames = []
    for split in ("val", "test"):
        for v in variants:
            if v.startswith("shift") and split != "test":
                continue
            x, ids = load_features(cfg, state["backbone"], split, v)
            with torch.no_grad():
                logit = probe(torch.from_numpy(x).to(device)).cpu().numpy()
            df = meta.loc[ids].reset_index()[META]
            frames.append(df.assign(split=split, variant=v, logit=logit))
    return pd.concat(frames, ignore_index=True)


def evaluate_run(run: Path, cfg, manifest, device) -> None:
    run_cfg = OmegaConf.load(run / "config.yaml")
    variants = cfg.get("variants") or eval_variants(cfg)
    if run_cfg.model.kind == "finetune":
        scores = score_finetune(run, run_cfg, cfg, manifest, device, variants)
    else:
        scores = score_probe(run, cfg, manifest, device, variants)
    parts = pd.DataFrame([parse_variant(v) for v in scores["variant"].unique()])
    scores = scores.merge(parts, on="variant", how="left")
    scores["run"] = str(run)
    scores["model"] = run_cfg.model.name
    scores["aug"] = run_cfg.aug.name
    scores["seed"] = int(run_cfg.seed)
    scores.to_parquet(run / "scores.parquet", index=False)
    print(f"{run}: {len(scores)} scores")


def up_to_date(run: Path, manifest_path: Path) -> bool:
    """Scores exist and are newer than the checkpoint and the manifest."""
    scores = run / "scores.parquet"
    ckpts = [run / f for f in ("best.pt", "probe.pt") if (run / f).exists()]
    if not scores.exists() or not ckpts:
        return False
    newest = max([manifest_path.stat().st_mtime] + [c.stat().st_mtime for c in ckpts])
    return scores.stat().st_mtime > newest


def main():
    cfg = load_config()
    manifest = pd.read_parquet(cfg.paths.manifest)
    device = get_device()
    runs = [Path(cfg.run)] if cfg.get("run") else finished_runs(Path(cfg.paths.runs))
    for run in runs:
        if not cfg.get("overwrite", False) and up_to_date(run, Path(cfg.paths.manifest)):
            continue
        evaluate_run(run, cfg, manifest, device)


if __name__ == "__main__":
    main()
