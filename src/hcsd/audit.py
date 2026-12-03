"""Audit file format and compression history of a sample of raw images per source."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin

from hcsd.config import load_config
from hcsd.jpeg import estimate_quality
from hcsd.preprocess import list_raw


def audit_file(path: Path) -> dict:
    with Image.open(path) as im:
        rec = {
            "file": path.name,
            "format": im.format,
            "mode": im.mode,
            "width": im.size[0],
            "height": im.size[1],
            "bytes": path.stat().st_size,
            "has_exif": bool(im.info.get("exif")),
            "has_icc": bool(im.info.get("icc_profile")),
            "est_q": None,
            "q_err": None,
            "subsampling": None,
            "webp_lossless": None,
        }
        if im.format == "JPEG":
            rec["est_q"], rec["q_err"] = estimate_quality(im)
            rec["subsampling"] = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im))
        if im.format == "WEBP":
            rec["webp_lossless"] = path.read_bytes()[12:16] == b"VP8L"
    return rec


def main():
    cfg = load_config()
    n = int(cfg.get("audit_n", 200))
    raw = Path(cfg.paths.raw)
    rows = []
    for source in cfg.sources:
        src = raw / source
        if not src.exists():
            continue
        files = list_raw(src)
        rng = np.random.default_rng(cfg.seed)
        pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
        for i in sorted(pick):
            rows.append({"source": source, **audit_file(files[i])})
    df = pd.DataFrame(rows)
    out = Path(cfg.paths.results) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "formats.csv", index=False)
    summary = df.groupby("source").agg(
        n=("file", "size"),
        formats=("format", lambda s: ",".join(sorted(s.dropna().unique()))),
        size=("width", lambda s: ",".join(map(str, sorted(s.unique())))),
        est_q_median=("est_q", "median"),
        est_q_min=("est_q", "min"),
        non_ijg_tables=("q_err", lambda s: int((s.fillna(0) > 0).sum())),
        subsampling=("subsampling", lambda s: ",".join(sorted(s.dropna().unique()))),
        webp_lossless=("webp_lossless", lambda s: ",".join(map(str, sorted(s.dropna().unique())))),
        kb_median=("bytes", lambda s: round(s.median() / 1024, 1)),
    )
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
