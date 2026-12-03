"""Split the JPEG-induced drop in balanced accuracy into threshold shift and lost ranking, per Q.

For a model trained without augmentation, with base threshold b chosen on val PNG:

  BA_png(b) - BA_q(b) =  [BA_png(b) - BA_png(lab)]      operating point (small, <= 0 for b = youden)
                       + [BA_png(lab) - BA_q(lab)]      ranking loss: the classes overlap more at Q
                       + [BA_q(lab) - BA_q(b)]          threshold shift: recoverable by moving t alone

The operating point does not depend on Q, and the threshold shift still contains the gap to
lab that b already had at PNG. Their sum, the net threshold shift
[BA_q(lab) - BA_q(b)] - [BA_png(lab) - BA_png(b)], is the part of the gap that compression
added, so the drop is exactly ranking loss + net threshold shift, and the threshold share is
net threshold shift / drop. With b = youden on the within set, b = lab at PNG and both forms agree.

lab = BA-optimal threshold on val at the same Q (`lab_q`) for the within set. The cross
generator has no val images, so a val threshold mixes the transfer error into the ranking loss;
there lab is the BA-optimal threshold on the test images themselves (`oracle`). The cross ranking
loss then depends only on the ROC curves, and its threshold shift is the most that moving t could
recover. The ranking loss is split further with two ceilings, when the runs exist:

  ranking loss = [BA_png(lab) - BA_ceiling(q)]          pixel loss: not recoverable even by training at Q
               + [BA_ceiling(q) - BA_probe(q)]          representation loss: the clean backbone discards it
               + [BA_probe(q) - BA_q(lab)]              head misalignment: a new linear head at Q recovers it

BA_ceiling comes from the jpeg_fixed run at q (fallback: jpeg_random), BA_probe from a
linear probe trained at q on this model's frozen features (hcsd.analysis.probe_leace).
Levels are reported as measured; when they are not ordered, a term can be negative.
Shares of the total drop are left empty when the drop is under MIN_DROP, where the ratio is unstable.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcsd.config import load_config

MIN_DROP = 0.02
LAB = {"within": "lab_q", "cross": "oracle"}


def ba(m: pd.DataFrame, run, eval_set, variant, threshold) -> float:
    r = m[(m["run"] == run) & (m["eval_set"] == eval_set) & (m["variant"] == variant) & (m["threshold"] == threshold)]
    return float(r["ba"].iat[0]) if len(r) else np.nan


def ceiling(m, model, seed, eval_set, variant):
    for aug in (f"jpeg_fixed_{variant}", "jpeg_random"):
        r = m[(m["model"] == model) & (m["aug"] == aug) & (m["seed"] == seed) & (m["eval_set"] == eval_set)
              & (m["variant"] == variant) & (m["threshold"] == LAB[eval_set])]
        if len(r):
            return float(r["ba"].iat[0]), aug
    return np.nan, None


def probe_level(results: Path, model, seed, eval_set, variant, backbone):
    name = f"resnet_{model}_none_seed{seed}" if backbone is None else backbone
    path = results / "probes" / f"{name}.parquet"
    if not path.exists():
        return np.nan
    p = pd.read_parquet(path)
    col = "ba_lab" if eval_set == "within" else "ba_oracle"
    r = p[(p["eval_set"] == eval_set) & (p["variant"] == variant)]
    # probes written before ba_oracle existed have no cross level
    return float(r[col].iat[0]) if len(r) and col in r else np.nan


def main():
    cfg = load_config()
    results = Path(cfg.paths.results)
    m = pd.read_parquet(results / "metrics.parquet")
    m = m[m["pre_q"].isna() & (m["shift"] == 0)]
    backbones = {"clip_probe": "clip_vitl14", "dinov2_probe": "dinov2_vitl14"}
    qvars = [f"q{q}" for q in cfg.jpeg.eval_qualities]
    rows = []
    for run, part in m[m["aug"] == "none"].groupby("run"):
        model, seed = part["model"].iat[0], int(part["seed"].iat[0])
        for eval_set in ("within", "cross"):
            png = part[(part["eval_set"] == eval_set) & (part["variant"] == "png") & (part["threshold"] == "fpr1")]
            if png.empty:
                continue
            lab = LAB[eval_set]
            for base in ("youden", "fpr1"):
                ba_png_b, ba_png_lab = ba(m, run, eval_set, "png", base), ba(m, run, eval_set, "png", lab)
                for v in qvars:
                    cur = part[(part["eval_set"] == eval_set) & (part["variant"] == v) & (part["threshold"] == base)]
                    if cur.empty:
                        continue
                    ba_q_b, ba_q_lab = ba(m, run, eval_set, v, base), ba(m, run, eval_set, v, lab)
                    ba_q_real = ba(m, run, eval_set, v, f"{base}_real_q")
                    # a frozen backbone has no fine-tuned ceiling, so pixel and representation loss stay merged
                    ceil, ceil_src = (np.nan, None) if model in backbones else ceiling(m, model, seed, eval_set, v)
                    prb = probe_level(results, model, seed, eval_set, v, backbones.get(model))
                    total = ba_png_b - ba_q_b
                    sd0 = np.sqrt(0.5 * (png["sd_real"].iat[0] ** 2 + png["sd_fake"].iat[0] ** 2))
                    c = cur.iloc[0]
                    rows.append({
                        "run": run, "model": model, "seed": seed, "eval_set": eval_set, "base": base, "lab": lab,
                        "variant": v,
                        "q": int(v[1:]), "ba_png": ba_png_b, "ba_q": ba_q_b, "ba_png_lab": ba_png_lab, "ba_q_lab": ba_q_lab,
                        "ba_q_real": ba_q_real, "ba_probe": prb, "ba_ceiling": ceil, "ceiling_from": ceil_src,
                        "total_drop": total,
                        "operating_point": ba_png_b - ba_png_lab,
                        "ranking_loss": ba_png_lab - ba_q_lab,
                        "threshold_shift": ba_q_lab - ba_q_b,
                        "net_threshold_shift": (ba_q_lab - ba_q_b) - (ba_png_lab - ba_png_b),
                        "pixel_loss": ba_png_lab - ceil,
                        "representation_loss": ceil - prb,
                        "head_misalignment": prb - ba_q_lab,
                        "real_only_gain": ba_q_real - ba_q_b,
                        "share_threshold": ((ba_q_lab - ba_q_b) - (ba_png_lab - ba_png_b)) / total
                        if total >= MIN_DROP else np.nan,
                        "share_real_only": (ba_q_real - ba_q_b) / total if total >= MIN_DROP else np.nan,
                        "shift_real_sd": (c["mu_real"] - png["mu_real"].iat[0]) / sd0,
                        "shift_fake_sd": (c["mu_fake"] - png["mu_fake"].iat[0]) / sd0,
                        "dprime_png": png["dprime"].iat[0], "dprime_q": c["dprime"],
                        "auc_png": png["auc"].iat[0], "auc_q": c["auc"],
                    })
    df = pd.DataFrame(rows)
    out = results / "decomposition"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "decomposition.parquet", index=False)
    keys = ["model", "eval_set", "base", "q"]
    cols = ["total_drop", "operating_point", "ranking_loss", "threshold_shift", "net_threshold_shift",
            "real_only_gain", "shift_real_sd", "shift_fake_sd", "dprime_q"]
    summary = df.groupby(keys)[cols].mean().sort_index(level=3, ascending=False)
    # share of the mean terms over seeds, not the mean of per-seed ratios
    share = (summary["net_threshold_shift"] / summary["total_drop"]).where(summary["total_drop"] >= MIN_DROP)
    summary.insert(cols.index("real_only_gain") + 1, "share_threshold", share)
    summary.to_csv(out / "summary.csv")
    print(summary.round(3).to_string())
    plot(df, out)


def plot(df: pd.DataFrame, out: Path) -> None:
    terms = ["net_threshold_shift", "head_misalignment", "representation_loss", "pixel_loss"]
    sub = df[(df["eval_set"] == "within") & (df["base"] == "youden")]
    for model, part in sub.groupby("model"):
        g = part.groupby("q")[terms + ["ranking_loss", "total_drop"]].mean().sort_index(ascending=False)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        x = np.arange(len(g))
        split = g[terms[1:]].fillna(0).sum(axis=1).to_numpy()
        parts = [(t.replace("_", " "), g[t].fillna(0).to_numpy(), None) for t in terms if g[t].notna().any()]
        parts.append(("ranking loss, not split", g["ranking_loss"].fillna(0).to_numpy() - split, "0.7"))
        # positive terms stack up from zero and negative terms down, so bars stay readable
        up, down = np.zeros(len(g)), np.zeros(len(g))
        for label, vals, color in parts:
            base = np.where(vals >= 0, up, down)
            ax.bar(x, vals, bottom=base, label=label, color=color)
            up += np.clip(vals, 0, None)
            down += np.clip(vals, None, 0)
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(x, g["total_drop"], "k_", ms=20, mew=2, label="total drop")
        ax.set_xticks(x, g.index)
        ax.set_xlabel("JPEG quality")
        ax.set_ylabel("drop in balanced accuracy")
        ax.set_title(f"{model}: where the drop comes from (val-PNG Youden threshold)")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"decomposition_{model}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
