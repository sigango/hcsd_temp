"""Does the evidence survive compression in a frozen representation, and does compression push along the decision direction?

  python -m hcsd.analysis.probe_leace features=clip_vitl14
  python -m hcsd.analysis.probe_leace features=resnet_resnet50_none_seed0

Writes results/<stage>/probes/<features>.parquet   per-Q probes (trained at Q) and the PNG probe tested at Q
       results/<stage>/mechanism/<features>.json   compression direction vs decision direction
       results/<stage>/leace/<features>.parquet    PNG probe after erasing the compression concept, with a random control
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from hcsd.config import load_config
from hcsd.features import load_features
from hcsd.manifest import eval_sets
from hcsd.metrics import fpr_threshold, rates, youden_threshold
from hcsd.utils import save_json


def standardize(x, mean, std):
    return (x.astype(np.float32) - mean) / std


def fit_probe(x_tr, y_tr, x_va, y_va, cs=(0.01, 0.1, 1.0)):
    """Logistic probe with C chosen on val AUC."""
    best, best_auc = None, -np.inf
    for c in cs:
        clf = LogisticRegression(C=c, max_iter=3000)
        clf.fit(x_tr, y_tr)
        auc = roc_auc_score(y_va, clf.decision_function(x_va))
        if auc > best_auc:
            best, best_auc = clf, auc
    return best


class Leace:
    """Closed-form LEACE eraser (Belrose et al., 2023): removes all linearly available concept information."""

    def __init__(self, x: np.ndarray, z: np.ndarray, rank: int | None = None, rng=None):
        x = x.astype(np.float64)
        self.mu = x.mean(0)
        xc = x - self.mu
        cov = xc.T @ xc / len(x)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.clip(evals, evals.max() * 1e-6, None)
        self.w = (evecs / np.sqrt(evals)) @ evecs.T
        self.w_inv = (evecs * np.sqrt(evals)) @ evecs.T
        if rng is None:
            zc = z - z.mean(0)
            a = self.w @ (xc.T @ zc / len(x))
            u, s, _ = np.linalg.svd(a, full_matrices=False)
            u = u[:, s > s.max() * 1e-6]
        else:
            u, _ = np.linalg.qr(rng.standard_normal((x.shape[1], rank)))
        self.rank = u.shape[1]
        self.proj = self.w_inv @ (u @ u.T) @ self.w

    def __call__(self, x):
        x = x.astype(np.float64)
        return (x - (x - self.mu) @ self.proj.T).astype(np.float32)


def evaluate_png_probe(tag, train, val, test, sets, labels, qvars, rows):
    """Train on PNG, fix thresholds on val PNG, test at every Q."""
    clf = fit_probe(train["png"], labels["train"], val["png"], labels["val"])
    s_val = clf.decision_function(val["png"])
    t_fpr1 = fpr_threshold(s_val[labels["val"] == 0], 0.01)
    t_you = youden_threshold(labels["val"], s_val)
    for v in ["png"] + qvars:
        s = clf.decision_function(test[v])
        for set_name, mask in sets.items():
            y = labels["test"][mask]
            for name, t in (("fpr1", t_fpr1), ("youden", t_you)):
                rows.append({"erasure": tag, "variant": v, "eval_set": set_name, "threshold": name,
                             "auc": roc_auc_score(y, s[mask]), **rates(y, s[mask], t)})
    return clf


def main():
    cfg = load_config()
    name = cfg.get("features", "clip_vitl14")
    manifest = pd.read_parquet(cfg.paths.manifest).set_index("id")
    qvars = [f"q{q}" for q in cfg.jpeg.eval_qualities]
    variants = ["png"] + qvars

    raw = {split: {} for split in ("train", "val", "test")}
    ids = {}
    for split in raw:
        for v in variants:
            raw[split][v], ids[split] = load_features(cfg, name, split, v)
    labels = {split: manifest.loc[ids[split], "label"].to_numpy() for split in raw}
    mean = raw["train"]["png"].astype(np.float32).mean(0)
    std = raw["train"]["png"].astype(np.float32).std(0) + 1e-6
    feats = {split: {v: standardize(x, mean, std) for v, x in d.items()} for split, d in raw.items()}
    sets_ids = eval_sets(manifest.reset_index(), cfg.holdout_sources)
    sets = {k: np.isin(ids["test"], v) for k, v in sets_ids.items()}
    keep_val = ~manifest.loc[ids["val"], "holdout"].to_numpy()

    # Per-Q probes: is the evidence still linearly readable from this representation at Q?
    probe_rows, coefs = [], {}
    for v in variants:
        clf = fit_probe(feats["train"][v], labels["train"], feats["val"][v][keep_val], labels["val"][keep_val])
        coefs[v] = clf.coef_.ravel()
        s_val = clf.decision_function(feats["val"][v][keep_val])
        t_lab = youden_threshold(labels["val"][keep_val], s_val)
        s = clf.decision_function(feats["test"][v])
        for set_name, mask in sets.items():
            y = labels["test"][mask]
            probe_rows.append({"features": name, "variant": v, "q": None if v == "png" else int(v[1:]),
                               "eval_set": set_name, "probe": "trained_at_q", "auc": roc_auc_score(y, s[mask]),
                               "ba_lab": rates(y, s[mask], t_lab)["ba"],
                               "ba_oracle": rates(y, s[mask], youden_threshold(y, s[mask]))["ba"]})
    out = Path(cfg.paths.results)
    (out / "probes").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(probe_rows).to_parquet(out / "probes" / f"{name}.parquet", index=False)

    # Compression direction among real (and fake) training images vs the PNG decision direction.
    w = coefs["png"] / np.linalg.norm(coefs["png"])
    d = len(w)
    real, fake = labels["train"] == 0, labels["train"] == 1
    mech = {"features": name, "dim": d, "random_cos_sd": 1 / np.sqrt(d), "per_q": {}}
    for v in qvars:
        dr = feats["train"][v][real].mean(0) - feats["train"]["png"][real].mean(0)
        df_ = feats["train"][v][fake].mean(0) - feats["train"]["png"][fake].mean(0)
        wq = coefs[v] / np.linalg.norm(coefs[v])
        mech["per_q"][v] = {
            "cos_real_shift_w": float(dr @ w / np.linalg.norm(dr)),
            "cos_fake_shift_w": float(df_ @ w / np.linalg.norm(df_)),
            "z_real_vs_random": float(dr @ w / np.linalg.norm(dr) * np.sqrt(d)),
            "logit_shift_real": float(dr @ coefs["png"]),
            "logit_shift_fake": float(df_ @ coefs["png"]),
            "cos_w_png_w_q": float(w @ wq),
        }
    save_json(mech, out / "mechanism" / f"{name}.json")

    # LEACE: erase the compression concept, fitted on real training images only, so the
    # real/fake labels never enter the eraser; a random subspace of the same rank is the control.
    xr = np.concatenate([feats["train"][v][real] for v in variants])
    z = np.repeat(np.eye(len(variants)), real.sum(), axis=0)
    rng = np.random.default_rng(cfg.seed)
    max_rows = int(cfg.get("leace_max_rows", 60000))
    if len(xr) > max_rows:
        pick = rng.choice(len(xr), size=max_rows, replace=False)
        xr, z = xr[pick], z[pick]
    eraser = Leace(xr, z)
    controls = [Leace(xr, z, rank=eraser.rank, rng=rng) for _ in range(int(cfg.get("random_controls", 3)))]
    val_keep = {v: x[keep_val] for v, x in feats["val"].items()}
    lv = {**labels, "val": labels["val"][keep_val]}
    rows = []
    evaluate_png_probe("none", feats["train"], val_keep, feats["test"], sets, lv, qvars, rows)
    erase = lambda e, d_: {v: e(x) for v, x in d_.items()}
    evaluate_png_probe("leace", erase(eraser, feats["train"]), erase(eraser, val_keep), erase(eraser, feats["test"]), sets, lv, qvars, rows)
    for k, c in enumerate(controls):
        evaluate_png_probe(f"random{k}", erase(c, feats["train"]), erase(c, val_keep), erase(c, feats["test"]), sets, lv, qvars, rows)
    leace = pd.DataFrame(rows).assign(features=name, rank=eraser.rank)
    (out / "leace").mkdir(parents=True, exist_ok=True)
    leace.to_parquet(out / "leace" / f"{name}.parquet", index=False)
    view = leace[(leace["eval_set"] == "within") & (leace["threshold"] == "fpr1")]
    view = view.assign(erasure=view["erasure"].str.replace(r"random\d+", "random", regex=True))
    print(view.groupby(["erasure", "variant"])["ba"].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
