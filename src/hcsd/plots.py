"""Evaluation figures from results/<stage>/metrics.parquet and the runs' scores.parquet."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcsd.config import load_config
from hcsd.evaluate import finished_runs
from hcsd.metrics import base_thresholds


def q_order(cfg) -> list[str]:
    return ["png"] + [f"q{q}" for q in sorted(cfg.jpeg.eval_qualities, reverse=True)]


def q_label(v: str) -> str:
    return "PNG" if v == "png" else v[1:]


def plain(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics[metrics["pre_q"].isna() & (metrics["shift"] == 0)]


def auc_ba_vs_q(metrics, cfg, out: Path) -> None:
    order = q_order(cfg)
    m = plain(metrics)
    m = m[m["threshold"] == "fpr1"]
    for model, part in m.groupby("model"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for aug, a in part.groupby("aug"):
            for set_name, style in (("within", "-"), ("cross", "--")):
                s = a[a["eval_set"] == set_name].groupby("variant")[["auc", "ba"]].agg(["mean", "std"]).reindex(order)
                if s.dropna(how="all").empty:
                    continue
                x = np.arange(len(order))
                for ax, col in zip(axes, ("auc", "ba")):
                    ax.errorbar(x, s[(col, "mean")], yerr=s[(col, "std")], ls=style, marker="o", ms=3,
                                label=f"{aug} ({set_name})", capsize=2)
        for ax, title in zip(axes, ("ROC-AUC", "Balanced accuracy (val-PNG threshold, FPR 1%)")):
            ax.set_xticks(range(len(order)), [q_label(v) for v in order])
            ax.set_xlabel("JPEG quality of test images")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7, loc="lower left")
        fig.suptitle(model)
        fig.tight_layout()
        fig.savefig(out / f"auc_ba_vs_q_{model}.png", dpi=150)
        plt.close(fig)


def train_test_heatmap(metrics, cfg, out: Path, model="resnet50") -> None:
    order = q_order(cfg)
    m = plain(metrics)
    m = m[(m["model"] == model) & (m["threshold"] == "fpr1") & (m["eval_set"] == "within")]
    if m.empty:
        return
    table = m.groupby(["aug", "variant"])["auc"].mean().unstack().reindex(columns=order)
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(order), 0.9 + 0.5 * len(table)))
    im = ax.imshow(table.to_numpy(), vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < 0.8 else "k")
    ax.set_xticks(range(len(order)), [q_label(v) for v in order])
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlabel("test quality")
    ax.set_ylabel("training augmentation")
    fig.colorbar(im, ax=ax, label="ROC-AUC")
    fig.tight_layout()
    fig.savefig(out / f"train_test_heatmap_{model}.png", dpi=150)
    plt.close(fig)


def logit_histograms(cfg, out: Path, variants=("png", "q70", "q30")) -> None:
    for run in finished_runs(Path(cfg.paths.runs)):
        path = run / "scores.parquet"
        if not path.exists() or not run.name.endswith("seed0") or run.parent.name != "none":
            continue
        s = pd.read_parquet(path)
        val = s[(s["split"] == "val") & (~s["holdout"])]
        t = base_thresholds(val)[0]["fpr1"]
        test = s[(s["split"] == "test") & (~s["holdout"])]
        fig, axes = plt.subplots(1, len(variants), figsize=(4 * len(variants), 3), sharey=True)
        bins = np.linspace(test["logit"].quantile(0.005), test["logit"].quantile(0.995), 60)
        for ax, v in zip(axes, variants):
            cur = test[test["variant"] == v]
            ax.hist(cur.loc[cur["label"] == 0, "logit"], bins=bins, alpha=0.6, label="real", density=True)
            ax.hist(cur.loc[cur["label"] == 1, "logit"], bins=bins, alpha=0.6, label="fake", density=True)
            ax.axvline(t, color="k", ls="--", lw=1)
            ax.set_title(q_label(v))
        axes[0].legend()
        fig.suptitle(f"{s['model'].iat[0]} / {s['aug'].iat[0]}: test logits, dashed = val-PNG threshold")
        fig.tight_layout()
        fig.savefig(out / f"logit_hist_{s['model'].iat[0]}.png", dpi=150)
        plt.close(fig)


def main():
    cfg = load_config()
    metrics = pd.read_parquet(Path(cfg.paths.results) / "metrics.parquet")
    out = Path(cfg.paths.results) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    auc_ba_vs_q(metrics, cfg, out)
    train_test_heatmap(metrics, cfg, out)
    logit_histograms(cfg, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
