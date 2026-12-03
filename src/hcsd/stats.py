"""Paired tests on the same test images: DeLong for AUC, paired bootstrap for balanced accuracy, Holm correction.

Families written to results/<stage>/stats.parquet:
  aug_vs_none    each augmentation against aug=none, same model, seed and variant
  q_vs_png       each quality against PNG, same run
  real_q_vs_fixed  the real-only threshold correction against the fixed fpr1 threshold
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from hcsd.config import load_config
from hcsd.evaluate import finished_runs
from hcsd.manifest import eval_sets
from hcsd.metrics import base_thresholds, q_thresholds


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray):
    """Paired DeLong test (Sun and Xu, 2014). Returns (auc_a, auc_b, z, p)."""
    m, n = (y == 1).sum(), (y == 0).sum()
    aucs, v10, v01 = [], [], []
    for s in (s_a, s_b):
        p, q = s[y == 1], s[y == 0]
        tx, ty, tz = _midrank(p), _midrank(q), _midrank(np.concatenate([p, q]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 0:
        return aucs[0], aucs[1], 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * st.norm.sf(abs(z)))


def bootstrap_ba(y, pred_a, pred_b, n_boot=10000, seed=0, chunk=500):
    """Paired, class-stratified bootstrap of BA(a) - BA(b). Returns (diff, lo, hi, p)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def ba(pred, ip, ineg):
        return 0.5 * (pred[ip].mean(-1) + (~pred[ineg]).mean(-1))

    diffs = []
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        ip = rng.choice(pos, size=(k, len(pos)))
        ineg = rng.choice(neg, size=(k, len(neg)))
        diffs.append(ba(pred_a, ip, ineg) - ba(pred_b, ip, ineg))
    diffs = np.concatenate(diffs)
    obs = ba(pred_a, pos[None], neg[None])[0] - ba(pred_b, pos[None], neg[None])[0]
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(obs), float(lo), float(hi), float(min(p, 1.0))


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def paired(a: pd.DataFrame, b: pd.DataFrame):
    m = a[["id", "label", "logit"]].merge(b[["id", "logit"]], on="id", suffixes=("_a", "_b"))
    return m["label"].to_numpy(), m["logit_a"].to_numpy(), m["logit_b"].to_numpy()


def main():
    cfg = load_config()
    n_boot = int(cfg.get("n_boot", 10000))
    manifest = pd.read_parquet(cfg.paths.manifest)
    sets = eval_sets(manifest, cfg.holdout_sources)
    runs = {}
    for run in finished_runs(Path(cfg.paths.runs)):
        if (run / "scores.parquet").exists():
            s = pd.read_parquet(run / "scores.parquet")
            runs[(s["model"].iat[0], s["aug"].iat[0], int(s["seed"].iat[0]))] = s
    variants = [f"q{q}" for q in cfg.jpeg.eval_qualities]
    rows = []
    for (model, aug, seed), s in runs.items():
        val = s[(s["split"] == "val") & (~s["holdout"])]
        base, fpr0 = base_thresholds(val)
        t = base["fpr1"]
        for set_name, ids in sets.items():
            test = s[(s["split"] == "test") & s["id"].isin(ids)]
            png = test[test["variant"] == "png"]
            for v in variants:
                cur = test[test["variant"] == v]
                key = {"model": model, "aug": aug, "seed": seed, "eval_set": set_name, "variant": v}
                y, a, b = paired(cur, png)
                auc_a, auc_b, z, p_auc = delong(y, a, b)
                d, lo, hi, p_ba = bootstrap_ba(y, a > t, b > t, n_boot)
                rows.append({**key, "family": "q_vs_png", "auc_a": auc_a, "auc_b": auc_b, "z": z, "p_auc": p_auc,
                             "ba_diff": d, "ba_lo": lo, "ba_hi": hi, "p_ba": p_ba})
                tq = q_thresholds(val, v, fpr0)["fpr1_real_q"]
                y, a = cur["label"].to_numpy(), cur["logit"].to_numpy()
                d, lo, hi, p_ba = bootstrap_ba(y, a > tq, a > t, n_boot)
                rows.append({**key, "family": "real_q_vs_fixed", "ba_diff": d, "ba_lo": lo, "ba_hi": hi, "p_ba": p_ba})
                if aug != "none" and (model, "none", seed) in runs:
                    ref = runs[(model, "none", seed)]
                    ref_val = ref[(ref["split"] == "val") & (~ref["holdout"])]
                    t_ref = base_thresholds(ref_val)[0]["fpr1"]
                    ref_cur = ref[(ref["split"] == "test") & ref["id"].isin(ids) & (ref["variant"] == v)]
                    y, a, b = paired(cur, ref_cur)
                    auc_a, auc_b, z, p_auc = delong(y, a, b)
                    d, lo, hi, p_ba = bootstrap_ba(y, a > t, b > t_ref, n_boot)
                    rows.append({**key, "family": "aug_vs_none", "auc_a": auc_a, "auc_b": auc_b, "z": z,
                                 "p_auc": p_auc, "ba_diff": d, "ba_lo": lo, "ba_hi": hi, "p_ba": p_ba})
    out = pd.DataFrame(rows)
    for col in ("p_auc", "p_ba"):
        out[col + "_holm"] = np.nan
        for fam, idx in out.groupby("family").groups.items():
            vals = out.loc[idx, col]
            ok = vals.notna()
            if ok.any():
                out.loc[vals[ok].index, col + "_holm"] = holm(vals[ok].to_numpy())
    path = Path(cfg.paths.results) / "stats.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    # count significant tests per group; a mean of p-values over Q, sets, and seeds means nothing
    sig = out.assign(sig_ba=out["p_ba_holm"] < 0.05, sig_auc=out["p_auc_holm"] < 0.05)
    view = sig.groupby(["family", "model", "aug", "eval_set"]).agg(
        tests=("ba_diff", "size"), mean_ba_diff=("ba_diff", "mean"), sig_ba=("sig_ba", "sum"),
        sig_auc=("sig_auc", "sum"))
    # real_q_vs_fixed compares thresholds on the same scores, so it has no AUC test
    view["sig_auc"] = view["sig_auc"].astype("Int64").where(
        view.index.get_level_values("family") != "real_q_vs_fixed")
    print("number of tests with Holm-corrected p < 0.05")
    print(view.round(4).to_string())


if __name__ == "__main__":
    main()
