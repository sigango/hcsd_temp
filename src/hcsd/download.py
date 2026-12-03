"""Download the real-image sources and the CelebA identity metadata into data/raw."""

import argparse
import hashlib
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

CELEBAHQ_REPO = "liusq/CelebAMask-HQ"          # official CelebAMask-HQ zip: 30k CelebA-HQ JPEGs + mapping
CELEBAHQ_FILE = "CelebAMask-HQ.zip"
FFHQ_REPO = "gaunernst/ffhq-1024-wds"          # images1024x1024 as lossless WebP, 1000 per shard
IDENTITY_GDRIVE_ID = "1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS"   # same file torchvision.datasets.CelebA uses
IDENTITY_MD5 = "32bd1bd63d3c78cd57e08160ec5ed1e2"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_celebahq(raw: Path, cache: Path) -> None:
    out = raw / "celebahq"
    meta = raw / "meta"
    out.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    if len(list(out.glob("*.jpg"))) >= 30000 and (meta / "CelebA-HQ-to-CelebA-mapping.txt").exists():
        print("celebahq: already present")
        return
    zpath = hf_hub_download(CELEBAHQ_REPO, CELEBAHQ_FILE, repo_type="dataset", cache_dir=cache)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith("CelebA-HQ-to-CelebA-mapping.txt"):
                (meta / "CelebA-HQ-to-CelebA-mapping.txt").write_bytes(z.read(name))
            elif "/CelebA-HQ-img/" in name and name.endswith(".jpg"):
                target = out / Path(name).name
                if not target.exists():
                    with z.open(name) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    print(f"celebahq: {len(list(out.glob('*.jpg')))} images")


def download_identity(raw: Path) -> bool:
    """Fetch identity_CelebA.txt from Google Drive; False if it is refused or corrupt."""
    target = raw / "meta" / "identity_CelebA.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and md5(target) == IDENTITY_MD5:
        print("identity: already present")
        return True
    import gdown

    try:
        gdown.download(id=IDENTITY_GDRIVE_ID, output=str(target), quiet=False)
    except Exception as e:  # Google Drive refuses popular files for up to 24 h
        print(f"identity: Google Drive refused the download ({type(e).__name__})")
    if target.exists() and md5(target) == IDENTITY_MD5:
        return True
    target.unlink(missing_ok=True)
    return False


def download_ffhq(raw: Path, cache: Path, shards: int) -> None:
    out = raw / "ffhq"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(shards):
        name = f"{i * 1000:05d}.tar"
        tpath = hf_hub_download(FFHQ_REPO, name, repo_type="dataset", cache_dir=cache)
        with tarfile.open(tpath) as t:
            for m in t.getmembers():
                target = out / Path(m.name).name
                if m.isfile() and not target.exists():
                    with t.extractfile(m) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        print(f"ffhq: shard {name} done")
    print(f"ffhq: {len(list(out.glob('*.webp')))} images")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--cache", default="data/downloads", help="Hugging Face download cache")
    p.add_argument("--ffhq-shards", type=int, default=10, help="1000 images per shard; 10 covers the full run")
    p.add_argument("--only", nargs="*", default=["celebahq", "identity", "ffhq"])
    args = p.parse_args()
    raw, cache = Path(args.raw), Path(args.cache)
    if "celebahq" in args.only:
        download_celebahq(raw, cache)
    if "ffhq" in args.only:
        download_ffhq(raw, cache, args.ffhq_shards)
    # last, so a Drive refusal does not block the other sources
    if "identity" in args.only and not download_identity(raw):
        sys.exit(
            f"identity_CelebA.txt is missing. Copy it into {raw / 'meta'}/ (MD5 {IDENTITY_MD5}), "
            "taken from the CelebA page (Anno/identity_CelebA.txt) or from "
            f"https://drive.google.com/uc?id={IDENTITY_GDRIVE_ID} in a browser, or retry later; "
            "then rerun the command."
        )


if __name__ == "__main__":
    main()
