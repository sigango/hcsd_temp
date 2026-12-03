"""Thresholds and per-variant metrics for every scored run; writes results/<stage>/metrics.parquet.

Thresholds (prediction is fake when logit > t):
  fpr1          val PNG, 1% of real images above t; fixed for every Q (main result)
  youden        val PNG, maximizes balanced accuracy; fixed for every Q
  half          t = 0 (probability 0.5), for comparison with other groups
  lab_q         val at the same Q, maximizes balanced accuracy; uses fake labels at Q,
                so it is the ceiling for any threshold-only correction
  fpr1_real_q   val real images at the same Q only, keeps the val PNG FPR of fpr1;
  youden_real_q   the correction that needs no labeled fakes (alpha(Q) = t_real_q - t)
  oracle        the evaluated test set itself, maximizes balanced accuracy; it depends only on the
                ROC curve, so it is the ranking reference for the cross set, whose generator has
                no val images (never used to report a detector's accuracy)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from hcsd.config import load_config, parse_variant
from hcsd.evaluate import finished_runs
from hcsd.manifest import eval_sets


def fpr_threshold(real_scores: np.ndarray, fpr: float) -> float:
    return float(np.quantile(real_scores, 1.0 - fpr, method="higher"))


def youden_threshold(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    k = int(np.argmax(tpr - fpr))
    if not np.isfinite(thr[k]):
        return float(np.max(s))
    # roc_curve predicts positive for s >= thr; step just below so that s > t is the same rule.
    # The step is taken in the scores' precision: NumPy casts t to float32 when it compares it
    # with float32 scores, which would undo a float64 step.
    dtype = np.asarray(s).dtype if np.issubdtype(np.asarray(s).dtype, np.floating) else np.dtype(np.float64)
    return float(np.nextafter(dtype.type(thr[k]), dtype.type(-np.inf)))


def rates(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = s > t
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {"threshold_value": t, "ba": 0.5 * (tpr + tnr), "fake_acc": tpr, "real_acc": tnr,
            "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tpr, "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def score_stats(y: np.ndarray, s: np.ndarray) -> dict:
    r, f = s[y == 0], s[y == 1]
    pooled = np.sqrt(0.5 * (r.var() + f.var()))
    both = len(np.unique(y)) == 2
    return {
        "auc": roc_auc_score(y, s) if both else np.nan,
        "ap": average_precision_score(y, s) if both else np.nan,
        "tpr_at_1fpr": float((f > fpr_threshold(r, 0.01)).mean()) if both else np.nan,
        "mu_real": r.mean(), "mu_fake": f.mean(), "sd_real": r.std(), "sd_fake": f.std(),
        "dprime": (f.mean() - r.mean()) / pooled if both and pooled > 0 else np.nan,
        "n_real": len(r), "n_fake": len(f),
    }


def base_thresholds(val: pd.DataFrame) -> dict:
    png = val[val["variant"] == "png"]
    y, s = png["label"].to_numpy(), png["logit"].to_numpy()
    t = {"fpr1": fpr_threshold(s[y == 0], 0.01), "youden": youden_threshold(y, s), "half": 0.0}
    fpr0 = {k: float((s[y == 0] > v).mean()) for k, v in t.items()}
    return t, fpr0


def q_thresholds(val: pd.DataFrame, variant: str, fpr0: dict) -> dict:
    """Per-variant thresholds from val; shift variants reuse the aligned variant at the same Q."""
    parts = parse_variant(variant)
    v = variant if (val["variant"] == variant).any() else (f"q{parts['q']}" if parts["q"] else "png")
    cur = val[val["variant"] == v]
    y, s = cur["label"].to_numpy(), cur["logit"].to_numpy()
    real = s[y == 0]
    return {
        "lab_q": youden_threshold(y, s),
        "fpr1_real_q": fpr_threshold(real, max(fpr0["fpr1"], 1e-6)),
        "youden_real_q": fpr_threshold(real, max(fpr0["youden"], 1e-6)),
    }


def run_metrics(scores: pd.DataFrame, sets: dict) -> pd.DataFrame:
    val = scores[(scores["split"] == "val") & (~scores["holdout"])]
    test = scores[scores["split"] == "test"]
    base, fpr0 = base_thresholds(val)
    meta = scores.iloc[0][["run", "model", "aug", "seed"]].to_dict()
    rows = []
    for variant, cur in test.groupby("variant"):
        thresholds = {**base, **q_thresholds(val, variant, fpr0)}
        parts = parse_variant(variant)
        for set_name, ids in sets.items():
            sub = cur[cur["id"].isin(ids)]
            if sub.empty:
                continue
            y, s = sub["label"].to_numpy(), sub["logit"].to_numpy()
            common = {**meta, **parts, "eval_set": set_name, **score_stats(y, s)}
            oracle = {"oracle": youden_threshold(y, s)} if len(np.unique(y)) == 2 else {}
            for name, t in {**thresholds, **oracle}.items():
                rows.append({**common, "threshold": name, **rates(y, s, t)})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    manifest = pd.read_parquet(cfg.paths.manifest)
    sets = eval_sets(manifest, cfg.holdout_sources)
    frames = []
    for run in finished_runs(Path(cfg.paths.runs)):
        path = run / "scores.parquet"
        if path.exists():
            frames.append(run_metrics(pd.read_parquet(path), sets))
    metrics = pd.concat(frames, ignore_index=True)
    out = Path(cfg.paths.results)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_parquet(out / "metrics.parquet", index=False)
    keys = ["model", "aug", "eval_set", "variant", "threshold"]
    summary = metrics.groupby(keys)[["auc", "ba", "fake_acc", "real_acc", "tpr_at_1fpr", "dprime"]].agg(["mean", "std"])
    summary.to_csv(out / "metrics_summary.csv")
    view = metrics[(metrics["threshold"] == "fpr1") & (metrics["pre_q"].isna()) & (metrics["shift"] == 0)]
    print(view.groupby(["model", "aug", "eval_set", "variant"])[["auc", "ba", "fake_acc", "real_acc"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
