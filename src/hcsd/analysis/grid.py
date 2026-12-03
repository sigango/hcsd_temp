"""Q_real x Q_fake grid, double-JPEG and grid-shift readouts, and an ANOVA on logits.

Each image's logit depends only on its own variant, so every grid cell is assembled from
scores.parquet without running the model again.

  python -m hcsd.analysis.grid run=runs/pilot/resnet50/none/seed0
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from statsmodels.stats.anova import anova_lm

from hcsd.config import load_config
from hcsd.manifest import eval_sets
from hcsd.metrics import base_thresholds, rates


def cell(real: pd.Series, fake: pd.Series, t: float) -> dict:
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    s = np.r_[real.to_numpy(), fake.to_numpy()]
    return {"auc": roc_auc_score(y, s), **rates(y, s, t), "mu_real": real.mean(), "mu_fake": fake.mean()}


def heatmap(table: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(table.to_numpy(), vmin=0.5, vmax=1.0, cmap="viridis")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="w" if table.iat[i, j] < 0.8 else "k")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel("quality of fake test images")
    ax.set_ylabel("quality of real test images")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    run = Path(cfg.run)
    scores = pd.read_parquet(run / "scores.parquet")
    manifest = pd.read_parquet(cfg.paths.manifest)
    within = eval_sets(manifest, cfg.holdout_sources)["within"]
    val = scores[(scores["split"] == "val") & (~scores["holdout"])]
    t = base_thresholds(val)[0][cfg.get("threshold", "fpr1")]
    test = scores[(scores["split"] == "test") & scores["id"].isin(within)]
    logit = test.pivot_table(index="id", columns="variant", values="logit")
    label = test.groupby("id")["label"].first().loc[logit.index]
    real, fake = logit[label == 0], logit[label == 1]

    qs = sorted(cfg.jpeg.eval_qualities, reverse=True)
    names = ["png"] + [f"q{q}" for q in qs]
    pre = cfg.jpeg.precompress_quality
    rows = []
    for vr in names:
        for vf in names:
            rows.append({"kind": "grid", "real": vr, "fake": vf, **cell(real[vr], fake[vf], t)})
    for q in qs:
        # fakes given the same JPEG history that real photos carry, then the quality ladder
        rows.append({"kind": "fake_precompressed", "real": f"q{q}", "fake": f"pre{pre}_q{q}",
                     **cell(real[f"q{q}"], fake[f"pre{pre}_q{q}"], t)})
        rows.append({"kind": "both_precompressed", "real": f"pre{pre}_q{q}", "fake": f"pre{pre}_q{q}",
                     **cell(real[f"pre{pre}_q{q}"], fake[f"pre{pre}_q{q}"], t)})
    for q in cfg.jpeg.shift_qualities:
        for s in [0] + list(cfg.jpeg.shifts):
            v = f"q{q}" if s == 0 else f"shift{s}_q{q}"
            if v in logit:
                rows.append({"kind": "grid_shift", "real": v, "fake": v, "shift": s, "q": q, **cell(real[v], fake[v], t)})
    res = pd.DataFrame(rows)
    out = Path(cfg.paths.results) / "grid" / "_".join(run.parts[-3:])
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "cells.csv", index=False)
    g = res[res["kind"] == "grid"]
    label_of = lambda v: "PNG" if v == "png" else v[1:]
    for metric in ("ba", "auc"):
        table = g.pivot(index="real", columns="fake", values=metric).loc[names, names]
        table.index, table.columns = [label_of(v) for v in names], [label_of(v) for v in names]
        table.to_csv(out / f"grid_{metric}.csv")
        heatmap(table, f"{run.parts[-3]} / {run.parts[-2]}: {metric.upper()}", out / f"grid_{metric}.png")

    long = test[test["variant"].isin([f"q{q}" for q in qs] + [f"pre{pre}_q{q}" for q in qs])].copy()
    long["q"] = long["variant"].str.extract(r"q(\d+)$")[0].astype(int)
    long["pre"] = long["variant"].str.startswith("pre").astype(int)
    fit = smf.ols("logit ~ C(label) * C(q) * C(pre)", data=long).fit()
    table = anova_lm(fit, typ=2)
    table["eta_sq"] = table["sum_sq"] / table["sum_sq"].sum()
    table.to_csv(out / "anova.csv")
    print(g.pivot(index="real", columns="fake", values="ba").loc[names, names].round(3).to_string())
    print(table[["sum_sq", "eta_sq", "PR(>F)"]].round(4).to_string())


if __name__ == "__main__":
    main()
