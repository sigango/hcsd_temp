"""Download the real-image sources and the CelebA identity metadata into data/raw."""

import argparse
import hashlib
import shutil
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


def download_identity(raw: Path) -> None:
    target = raw / "meta" / "identity_CelebA.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and md5(target) == IDENTITY_MD5:
        print("identity: already present")
        return
    import gdown

    gdown.download(id=IDENTITY_GDRIVE_ID, output=str(target), quiet=False)
    if md5(target) != IDENTITY_MD5:
        raise RuntimeError(
            "identity_CelebA.txt checksum mismatch. Google Drive may have hit its quota; "
            "download it manually from the CelebA page (Anno/identity_CelebA.txt) into data/raw/meta/."
        )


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
    if "identity" in args.only:
        download_identity(raw)
    if "ffhq" in args.only:
        download_ffhq(raw, cache, args.ffhq_shards)


if __name__ == "__main__":
    main()
