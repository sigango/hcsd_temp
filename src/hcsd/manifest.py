"""Build data/<stage>/manifest.parquet: identities, near-duplicate removal, identity-disjoint balanced splits."""

import json
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from hcsd.config import load_config

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(path: str) -> str:
    with Image.open(path) as im:
        return str(imagehash.phash(im))


def celebahq_identities(meta_dir: Path) -> dict | None:
    """Map CelebA-HQ index (file stem) to CelebA identity via the CelebAMask-HQ mapping."""
    mapping, ident = meta_dir / "CelebA-HQ-to-CelebA-mapping.txt", meta_dir / "identity_CelebA.txt"
    if not (mapping.exists() and ident.exists()):
        return None
    m = pd.read_csv(mapping, sep=r"\s+")
    ids = pd.read_csv(ident, sep=r"\s+", header=None, names=["orig_file", "identity"])
    m = m.merge(ids, on="orig_file", how="left")
    return dict(zip(m["idx"].astype(int), m["identity"].astype(int)))


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def phash_pairs(hashes: list[str], max_dist: int, chunk: int = 256):
    """All index pairs (i < j) with Hamming distance <= max_dist."""
    h = np.array([int(x, 16) for x in hashes], dtype=np.uint64)
    hb = h.view(np.uint8).reshape(-1, 8)
    pairs = []
    for start in range(0, len(h), chunk):
        block = hb[start : start + chunk]
        dist = POPCOUNT[block[:, None, :] ^ hb[None, :, :]].sum(-1)
        ii, jj = np.nonzero(dist <= max_dist)
        ii = ii + start
        keep = ii < jj
        pairs += list(zip(ii[keep], jj[keep]))
    return pairs


def clip_pairs(paths: list[str], cfg) -> list[tuple[int, int]]:
    import open_clip
    import torch

    from hcsd.utils import get_device

    device = get_device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.dedupe.clip_model, pretrained=cfg.dedupe.clip_pretrained, device=device
    )
    model.eval()
    embs = []
    with torch.no_grad():
        for start in range(0, len(paths), 256):
            batch = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[start : start + 256]])
            e = model.encode_image(batch.to(device)).float()
            embs.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    e = torch.cat(embs)
    pairs = []
    for start in range(0, len(e), 1024):
        sim = e[start : start + 1024] @ e.T
        ii, jj = torch.nonzero(sim > cfg.dedupe.clip_max_cosine, as_tuple=True)
        ii = ii + start
        keep = ii < jj
        pairs += list(zip(ii[keep].tolist(), jj[keep].tolist()))
    return pairs


def drop_duplicates(df: pd.DataFrame, pairs, reason: str) -> pd.DataFrame:
    """In each near-duplicate group keep one image, preferring a real one; fakes close to a real are memorized."""
    uf = UnionFind(len(df))
    for i, j in pairs:
        uf.union(int(i), int(j))
    roots = np.array([uf.find(i) for i in range(len(df))])
    df = df.assign(_root=roots)
    order = df.sort_values(["label", "id"])  # reals (label 0) first
    keep = set(order.groupby("_root").head(1).index)
    mask = (~df.index.isin(keep)) & (df["dropped"] == "")
    df.loc[mask, "dropped"] = reason
    return df.drop(columns="_root")


def assign_splits(df: pd.DataFrame, cfg) -> pd.DataFrame:
    df["split"] = "unused"
    fractions = [("train", cfg.split.train), ("val", cfg.split.val), ("test", cfg.split.test)]
    for k, (source, part) in enumerate(df[df["dropped"] == ""].groupby("source")):
        if source in cfg.holdout_sources:
            df.loc[part.index, "split"] = "test"
            continue
        groups = part["group"].unique()
        rng = np.random.default_rng(cfg.seed + 101 * k)
        rng.shuffle(groups)
        sizes = part.groupby("group").size().loc[groups].to_numpy()
        edges = np.cumsum([f for _, f in fractions]) / sum(f for _, f in fractions) * sizes.sum()
        cum = np.cumsum(sizes) - sizes / 2
        names = np.array([name for name, _ in fractions])[np.searchsorted(edges, cum, side="right").clip(0, 2)]
        split_of = dict(zip(groups, names))
        df.loc[part.index, "split"] = part["group"].map(split_of)
    return df


def balance(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Equal real and fake counts per (split, domain) among the non-holdout sources."""
    rng = np.random.default_rng(cfg.seed)
    active = (df["dropped"] == "") & (~df["holdout"])
    for (split, domain), part in df[active & df["split"].isin(["train", "val", "test"])].groupby(["split", "domain"]):
        real, fake = part[part["label"] == 0], part[part["label"] == 1]
        n = min(len(real), len(fake))
        for cls in (real, fake):
            if len(cls) > n:
                extra = rng.choice(cls.index.to_numpy(), size=len(cls) - n, replace=False)
                df.loc[extra, "dropped"] = "balance"
    return df


def eval_sets(manifest: pd.DataFrame, holdout_sources) -> dict[str, pd.Index]:
    """Test ids for within-generator and cross-generator evaluation.

    Cross-generator pairs the held-out fakes with the real test images of the same
    domain; balanced accuracy and AUC do not need equal class counts.
    """
    test = manifest[(manifest["split"] == "test") & (manifest["dropped"] == "")]
    within = test[~test["holdout"]]
    hold = test[test["holdout"]]
    domains = hold["domain"].unique()
    cross = pd.concat([test[(test["label"] == 0) & test["domain"].isin(domains)], hold])
    return {"within": pd.Index(within["id"]), "cross": pd.Index(cross["id"])}


def main():
    cfg = load_config()
    index = pd.read_parquet(Path(cfg.paths.clean) / "index.parquet")
    df = index.copy().reset_index(drop=True)
    df["holdout"] = df["source"].isin(list(cfg.holdout_sources))
    df["dropped"] = ""

    with Pool(cfg.workers) as pool:
        df["phash"] = pool.map(phash, df["clean_path"], chunksize=64)

    ident = celebahq_identities(Path(cfg.paths.raw) / "meta")
    df["identity"] = pd.NA
    is_hq = df["source"] == "celebahq"
    if ident is None:
        print("warning: CelebA identity files missing; CelebA-HQ is split per image, not per identity")
        df["identity_source"] = "none"
    else:
        df.loc[is_hq, "identity"] = [ident.get(int(Path(p).stem)) for p in df.loc[is_hq, "raw_path"]]
        df["identity_source"] = np.where(is_hq, "celeba", "none")
    df["identity"] = df["identity"].astype("Int64")
    df["group"] = np.where(df["identity"].notna(), "celeba_" + df["identity"].astype(str), df["id"])

    df = drop_duplicates(df, phash_pairs(df["phash"].tolist(), cfg.dedupe.phash_max_hamming), "phash_dup")
    if cfg.dedupe.clip:
        df = drop_duplicates(df, clip_pairs(df["clean_path"].tolist(), cfg), "clip_dup")

    df = assign_splits(df, cfg)
    df = balance(df, cfg)
    df.loc[df["dropped"] != "", "split"] = "unused"

    out = Path(cfg.paths.manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "label", "source", "family", "domain", "holdout", "identity", "identity_source", "group",
            "seed", "orig_format", "orig_est_q", "resample", "phash", "sha256", "split", "dropped",
            "clean_path", "raw_path"]
    df[cols].to_parquet(out, index=False)

    summary = df.pivot_table(index="source", columns="split", values="id", aggfunc="count", fill_value=0)
    dropped = df[df["dropped"] != ""].groupby(["source", "dropped"]).size().unstack(fill_value=0)
    res = Path(cfg.paths.results) / "data"
    res.mkdir(parents=True, exist_ok=True)
    summary.to_csv(res / "split_summary.csv")
    dropped.to_csv(res / "dropped.csv")
    sets = eval_sets(df, cfg.holdout_sources)
    (res / "eval_sets.json").write_text(json.dumps({k: len(v) for k, v in sets.items()}))
    print(summary.to_string())
    print(dropped.to_string() if len(dropped) else "no images dropped")


if __name__ == "__main__":
    main()
