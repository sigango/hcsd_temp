"""Sanity gate before training. Checks marked gate=True must pass; the others are recorded as reference numbers.

  python -m hcsd.sanity.run                       # all checks
  python -m hcsd.sanity.run only=[split_leakage,jpeg_determinism]

Each check writes results/<stage>/sanity/<name>.json. Exit code 1 if any gate fails.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hcsd.config import load_config
from hcsd.data import center_crop
from hcsd.jpeg import jpeg, jpeg_bytes
from hcsd.utils import save_json, sha256_bytes, sha256_file


def block_dct_features(img: Image.Image) -> np.ndarray:
    """Mean |DCT| per 8x8 frequency on luma plus chroma high-pass energy (66 values).

    Cheap and blind to semantics: it sees block artifacts and high-frequency fingerprints.
    """
    ycc = np.asarray(img.convert("YCbCr"), dtype=np.float32)
    y = ycc[..., 0]
    h, w = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    coef = np.abs(dctn(blocks, axes=(-2, -1), norm="ortho")).mean(axis=(0, 1)).ravel()
    chroma = [np.abs(np.diff(ycc[..., c], axis=1)).mean() for c in (1, 2)]
    return np.log1p(np.r_[coef, chroma])


def quick_auc(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(xtr, ytr)
    return float(roc_auc_score(yte, clf.decision_function(xte)))


def crop(cfg, img):
    return center_crop(img, cfg.image.crop_offset, cfg.image.crop)


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df.sample(n=min(n, len(df)), random_state=seed)


def split_leakage(cfg, m) -> dict:
    used = m[m["split"].isin(["train", "val", "test"])]
    out = {}
    for col in ("id", "sha256", "group"):
        out[f"{col}_shared_across_splits"] = int((used.groupby(col)["split"].nunique() > 1).sum())
    hq = used[used["identity"].notna()]
    out["identity_shared_across_splits"] = int((hq.groupby("identity")["split"].nunique() > 1).sum())
    out["holdout_in_train_or_val"] = int((used["holdout"] & used["split"].isin(["train", "val"])).sum())
    out["identity_source"] = sorted(m["identity_source"].unique().tolist())
    passed = all(v == 0 for k, v in out.items() if isinstance(v, int))
    return {"gate": True, "passed": passed, **out}


def jpeg_determinism(cfg, m) -> dict:
    rows = sample(m[m["split"] == "test"], 20, cfg.seed)
    same_twice = all(
        jpeg_bytes(Image.open(r.clean_path), 70) == jpeg_bytes(Image.open(r.clean_path), 70) for r in rows.itertuples()
    )
    hashes_path = Path(cfg.paths.compressed) / "hashes.parquet"
    stored_ok, checked = True, 0
    if hashes_path.exists():
        h = pd.read_parquet(hashes_path)
        h = h[h["id"].isin(rows["id"]) & (h["variant"] == "q70")]
        for r in h.itertuples():
            path = Path(cfg.paths.compressed) / r.variant / f"{r.id}.jpg"
            clean = Image.open(m.set_index("id").loc[r.id, "clean_path"])
            recomputed = sha256_bytes(jpeg_bytes(clean, 70, cfg.jpeg.subsampling, cfg.jpeg.optimize))
            stored_ok &= sha256_file(path) == r.sha256 == recomputed
            checked += 1
    return {"gate": True, "passed": bool(same_twice and stored_ok and checked > 0),
            "same_bytes_twice": same_twice, "stored_match_recomputed": stored_ok, "files_checked": checked}


def compression_detectability(cfg, m) -> dict:
    """Clean vs Q95 among real CelebA-HQ images: shows the compression cue is learnable at all.

    A high AUC here does not show that a deepfake detector uses the cue; that is read off
    the trained detectors (per-class logit shifts, the Q_real x Q_fake grid).
    """
    rows = sample(m[(m["source"] == "celebahq") & (m["split"] == "train")], 600, cfg.seed)
    feats, labels = [], []
    for r in rows.itertuples():
        img = Image.open(r.clean_path).convert("RGB")
        feats += [block_dct_features(crop(cfg, img)), block_dct_features(crop(cfg, jpeg(img, 95)))]
        labels += [0, 1]
    return {"gate": False, "auc_clean_vs_q95": quick_auc(np.array(feats), np.array(labels))}


def source_separability(cfg, m) -> dict:
    """FFHQ vs CelebA-HQ (both real): size of the dataset bias the domain pairing has to absorb."""
    rows = pd.concat([sample(m[(m["source"] == s) & (m["split"] == "train")], 600, cfg.seed) for s in ("ffhq", "celebahq")])
    x = np.array([block_dct_features(crop(cfg, Image.open(p).convert("RGB"))) for p in rows["clean_path"]])
    y = (rows["source"] == "celebahq").to_numpy().astype(int)
    return {"gate": False, "auc_ffhq_vs_celebahq": quick_auc(x, y)}


def metadata_identity(cfg, m) -> dict:
    """Everything a model could read besides pixels must be identical across classes."""
    used = m[m["split"].isin(["train", "val", "test"])]
    rows = sample(used, 400, cfg.seed)
    props = []
    for r in rows.itertuples():
        with Image.open(r.clean_path) as im:
            props.append((im.format, im.mode, im.size, tuple(sorted(k for k in im.info if k != "dpi"))))
    clean_identical = len(set(props)) == 1
    tables_identical, checked = True, 0
    for variant in ("q90", "q30"):
        seen = set()
        for r in sample(used[used["split"] == "test"], 100, cfg.seed).itertuples():
            path = Path(cfg.paths.compressed) / variant / f"{r.id}.jpg"
            if path.exists():
                with Image.open(path) as im:
                    seen.add((im.size, str(sorted(im.quantization.items()))))
                checked += 1
        tables_identical &= len(seen) <= 1
    sizes = np.array([Path(p).stat().st_size for p in rows["clean_path"]])
    png_size_auc = float(roc_auc_score(rows["label"], sizes)) if rows["label"].nunique() == 2 else np.nan
    return {"gate": True, "passed": bool(clean_identical and tables_identical and checked > 0),
            "clean_png_identical": clean_identical, "quant_tables_identical_per_variant": tables_identical,
            "jpeg_files_checked": checked,
            # PNG byte size follows image content, so it is a reference number, not a gate
            "png_bytes_auc_reference": png_size_auc}


def spectral_fingerprint(cfg, m) -> dict:
    """Real vs fake on block-DCT statistics: how strong the high-frequency fingerprint is (expected well above 0.5)."""
    used = m[(m["split"] == "train") & (~m["holdout"])]
    rows = pd.concat([sample(used[used["label"] == c], 800, cfg.seed) for c in (0, 1)])
    x = np.array([block_dct_features(crop(cfg, Image.open(p).convert("RGB"))) for p in rows["clean_path"]])
    out = {"gate": False, "auc_real_vs_fake": quick_auc(x, rows["label"].to_numpy())}
    for q in (90, 50):
        xq = np.array([block_dct_features(crop(cfg, jpeg(Image.open(p).convert("RGB"), q))) for p in rows["clean_path"]])
        out[f"auc_real_vs_fake_q{q}"] = quick_auc(xq, rows["label"].to_numpy())
    return out


def shuffled_labels(cfg, m) -> dict:
    """Train on shuffled labels, test on true labels: AUC must stay near 0.5, otherwise labels leak."""
    tr = sample(m[(m["split"] == "train") & (~m["holdout"])], 1500, cfg.seed)
    te = sample(m[(m["split"] == "test") & (~m["holdout"])], 1000, cfg.seed)
    feat = lambda df: np.array([block_dct_features(crop(cfg, Image.open(p).convert("RGB"))) for p in df["clean_path"]])
    ytr = np.random.default_rng(cfg.seed).permutation(tr["label"].to_numpy())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(feat(tr), ytr)
    auc = float(roc_auc_score(te["label"], clf.decision_function(feat(te))))
    n0, n1 = (te["label"] == 0).sum(), (te["label"] == 1).sum()
    se = float(np.sqrt((n0 + n1 + 1) / (12 * n0 * n1)))  # SE of AUC under no signal (Hanley and McNeil)
    return {"gate": True, "passed": abs(auc - 0.5) < 3 * se, "test_auc": auc, "null_se": se, "n_test": len(te)}


def overfit_small(cfg, m) -> dict:
    """64 fixed training images without augmentation: the training loop must reach 100% train accuracy."""
    import torch

    from hcsd.data import EvalDataset, make_loader, to_device
    from hcsd.models import build_classifier
    from hcsd.utils import get_device, set_seed

    s = cfg.get("sanity", {})
    set_seed(cfg.seed)
    device = get_device()
    rows = sample(m[(m["split"] == "train") & (~m["holdout"])], 64, cfg.seed)
    ds = EvalDataset(rows, cfg, "png")
    model = build_classifier(s.get("overfit_arch", "resnet18"), pretrained=s.get("overfit_pretrained", True)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    steps, step = int(s.get("overfit_steps", 200)), 0
    while step < steps:
        for x, y, _ in make_loader(ds, 16, 0, shuffle=True):
            loss = loss_fn(model(to_device(x, "imagenet", device)).squeeze(1), torch.from_numpy(y).float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y, _ in make_loader(ds, 64, 0):
            correct += ((model(to_device(x, "imagenet", device)).squeeze(1) > 0).cpu().numpy() == y).sum().item()
    acc = correct / len(rows)
    return {"gate": True, "passed": acc == 1.0, "train_acc": acc, "final_loss": float(loss.item()), "steps": steps}


def quick_baseline(cfg, m) -> dict:
    """Short ResNet-50 run (make sanity-baseline): the drop with Q should already be visible."""
    path = Path(cfg.paths.runs) / "_sanity" / "resnet50_3ep" / "scores.parquet"
    if not path.exists():
        return {"gate": False, "skipped": "run `make sanity-baseline` first"}
    s = pd.read_parquet(path)
    test = s[(s["split"] == "test") & (~s["holdout"]) & s["pre_q"].isna() & (s["shift"] == 0)]
    out = {"gate": False}
    for v, part in test.groupby("variant"):
        out[f"auc_{v}"] = float(roc_auc_score(part["label"], part["logit"]))
    return out


CHECKS = [split_leakage, jpeg_determinism, compression_detectability, source_separability,
          metadata_identity, spectral_fingerprint, shuffled_labels, overfit_small, quick_baseline]


def main():
    cfg = load_config()
    m = pd.read_parquet(cfg.paths.manifest)
    only = set(cfg.get("only") or [c.__name__ for c in CHECKS])
    out = Path(cfg.paths.results) / "sanity"
    failed = []
    for check in CHECKS:
        if check.__name__ not in only:
            continue
        res = check(cfg, m)
        save_json(res, out / f"{check.__name__}.json")
        status = ("PASS" if res["passed"] else "FAIL") if res.get("gate") else "info"
        print(f"[{status}] {check.__name__}: { {k: v for k, v in res.items() if k not in ('gate', 'passed')} }")
        if res.get("gate") and not res["passed"]:
            failed.append(check.__name__)
    if failed:
        print("failed gates:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
