import hashlib
import json
import platform
import random
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_info(config=None) -> dict:
    """Provenance stored next to every run: code version, library versions, hardware."""
    import PIL

    info = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_hash(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    if config is not None:
        info["config"] = config
    return info


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def get_device():
    """CUDA if available, else CPU. MPS is opt-in (HCSD_DEVICE=mps): training diverged on it."""
    import os

    import torch

    if os.environ.get("HCSD_DEVICE"):
        return torch.device(os.environ["HCSD_DEVICE"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
