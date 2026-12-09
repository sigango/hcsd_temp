"""Metrics per generator: each fake source against the real test images of its own domain.

The within set pools StyleGAN2 (FFHQ domain) and DDPM (CelebA-HQ domain), and the cross set holds
LDM. Here each fake source is paired with the real test images of its domain and scored with the
same validation thresholds as hcsd.metrics, so the real accuracy of a set is that of one real
source. Writes results/<stage>/generators/: generators.parquet (all rows of hcsd.metrics.run_metrics,
with eval_set = fake source), summary.csv, and auc_fake_acc_vs_q_<model>.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcsd.config import load_config
from hcsd.evaluate import finished_runs
from hcsd.metrics import run_metrics
from hcsd.plots import plain, q_label, q_order

AUGS = {"none": "-", "jpeg_random": "--"}


def source_sets(manifest: pd.DataFrame) -> dict[str, pd.Index]:
    """Test ids per fake source: its fakes and the real test images of the same domain."""
    test = manifest[(manifest["split"] == "test") & (manifest["dropped"] == "")]
    real = test[test["label"] == 0]
    sets = {}
    for source, fakes in test[test["label"] == 1].groupby("source"):
        paired = real[real["domain"].isin(fakes["domain"].unique())]
        sets[source] = pd.Index(pd.concat([paired, fakes])["id"])
    return sets


def plot(gen: pd.DataFrame, cfg, out: Path) -> None:
    order = q_order(cfg)
    m = plain(gen)
    m = m[(m["threshold"] == "fpr1") & m["aug"].isin(list(AUGS))]
    sources = sorted(m["eval_set"].unique())
    colors = dict(zip(sources, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    x = np.arange(len(order))
    for model, part in m.groupby("model"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for (source, aug), a in part.groupby(["eval_set", "aug"]):
            s = a.groupby("variant")[["auc", "fake_acc"]].mean().reindex(order)
            for ax, col in zip(axes, ("auc", "fake_acc")):
                ax.plot(x, s[col], ls=AUGS[aug], marker="o", ms=3, color=colors[source], label=f"{source} ({aug})")
        for ax, title in zip(axes, ("ROC-AUC against the real images of the same domain",
                                    "Fake accuracy (val-PNG threshold, FPR 1%)")):
            ax.set_xticks(x, [q_label(v) for v in order])
            ax.set_xlabel("JPEG quality of test images")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"{model}: per generator, no augmentation (solid) and jpeg_random (dashed), mean over seeds")
        fig.tight_layout()
        fig.savefig(out / f"auc_fake_acc_vs_q_{model}.png", dpi=150)
        plt.close(fig)


def main():
    cfg = load_config()
    manifest = pd.read_parquet(cfg.paths.manifest)
    sets = source_sets(manifest)
    frames = [run_metrics(pd.read_parquet(run / "scores.parquet"), sets)
              for run in finished_runs(Path(cfg.paths.runs)) if (run / "scores.parquet").exists()]
    if not frames:
        raise SystemExit(f"no scored runs in {cfg.paths.runs}")
    gen = pd.concat(frames, ignore_index=True)
    out = Path(cfg.paths.results) / "generators"
    out.mkdir(parents=True, exist_ok=True)
    gen.to_parquet(out / "generators.parquet", index=False)
    keys = ["model", "aug", "eval_set", "variant", "threshold"]
    summary = gen.groupby(keys)[["auc", "ba", "fake_acc", "real_acc", "precision", "dprime"]].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    plot(gen, cfg, out)
    view = plain(gen)
    view = view[(view["threshold"] == "fpr1") & (view["aug"] == "none")]
    table = view.groupby(["model", "eval_set", "variant"])[["auc", "fake_acc"]].mean().unstack("variant")
    order = [v for v in q_order(cfg) if v in table["auc"].columns]
    print("AUC, no augmentation\n" + table["auc"][order].round(3).to_string())
    print(f"tables and figures in {out}")


if __name__ == "__main__":
    main()
