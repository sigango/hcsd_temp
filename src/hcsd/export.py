"""Copy what the analysis after scoring needs into exports/<stage>/, small enough to push to git.

Exported: the manifest; scores.parquet, config.yaml, run_info.json, metrics.jsonl, and DONE of
every finished run; and results/<stage>/ (tables, figures, and the probe and LEACE outputs).
Not exported: images, checkpoints, and feature caches (`make upload-features` copies the
feature caches to Google Drive). Scoring and feature extraction therefore run only on the GPU
machine; the steps after scoring run from an export (notebooks/colab_results.ipynb), and
hcsd.analysis.probe_leace also reads the feature caches from Drive.

Files keep their repository paths under exports/<stage>/; `restore=true` copies them back.
Options: export_dir=exports, max_file_mb=50 (larger result files are skipped; GitHub rejects
files over 100 MB).
"""

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from hcsd.config import load_config
from hcsd.evaluate import finished_runs

RUN_FILES = ("config.yaml", "run_info.json", "metrics.jsonl", "DONE")


def rel(path: Path) -> Path:
    """Path relative to the repository root, which is the working directory."""
    return path.resolve().relative_to(Path.cwd().resolve())


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def export(cfg, root: Path, max_mb: float) -> None:
    manifest = Path(cfg.paths.manifest)
    runs = finished_runs(Path(cfg.paths.runs))
    if not manifest.exists() or not runs:
        raise SystemExit(f"nothing to export: need {manifest} and finished runs in {cfg.paths.runs}")
    if root.exists():
        shutil.rmtree(root)  # runs removed since the last export must not linger
    (root / rel(manifest)).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest, root / rel(manifest))
    scored = 0
    for run in runs:
        dst = root / rel(run)
        dst.mkdir(parents=True, exist_ok=True)
        for name in RUN_FILES:
            if (run / name).exists():
                shutil.copy2(run / name, dst / name)
        if (run / "scores.parquet").exists():
            # zstd stores the scores about 20% smaller than the default codec
            pd.read_parquet(run / "scores.parquet").to_parquet(dst / "scores.parquet", compression="zstd", index=False)
            scored += 1
    skipped = []
    for f in sorted(p for p in Path(cfg.paths.results).rglob("*") if p.is_file()):
        if f.stat().st_size > max_mb * 2**20:
            skipped.append(str(rel(f)))
            continue
        (root / rel(f)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, root / rel(f))
    files = [p for p in root.rglob("*") if p.is_file()]
    size_mb = sum(p.stat().st_size for p in files) / 2**20
    info = {"stage": cfg.stage, "commit": git_commit(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runs": [str(rel(r)) for r in runs], "scored_runs": scored, "files": len(files) + 1,
            "size_mb": round(size_mb, 1), "skipped": skipped}
    (root / "EXPORT.json").write_text(json.dumps(info, indent=2))
    print(f"exported {len(runs)} runs ({scored} scored), {len(files) + 1} files, {size_mb:.1f} MB to {root}")
    for f in skipped:
        print(f"skipped (over {max_mb:g} MB): {f}")


def restore(root: Path) -> None:
    if not (root / "EXPORT.json").exists():
        raise SystemExit(f"{root}/EXPORT.json not found: run `make export` on the GPU machine and pull")
    for f in root.rglob("*"):
        if f.is_file() and f.name != "EXPORT.json":
            dst = f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    info = json.loads((root / "EXPORT.json").read_text())
    print(f"restored {info['files'] - 1} files of the {info['stage']} export "
          f"(commit {info['commit'][:12]}, {info['created']})")


def main():
    cfg = load_config()
    root = Path(cfg.get("export_dir", "exports")) / cfg.stage
    if cfg.get("restore", False):
        restore(root)
    else:
        export(cfg, root, float(cfg.get("max_file_mb", 50)))


if __name__ == "__main__":
    main()
