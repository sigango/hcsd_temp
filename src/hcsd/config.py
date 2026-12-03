import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULT_CONFIG = Path("configs/project.yaml")


def load_config(argv=None, path=DEFAULT_CONFIG) -> DictConfig:
    """Load the project config and apply `key=value` overrides from the command line."""
    argv = sys.argv[1:] if argv is None else argv
    cfg = OmegaConf.load(path)
    overrides = [a for a in argv if "=" in a]
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def eval_variants(cfg) -> list[str]:
    """Names of the stored evaluation variants, PNG first."""
    qs = list(cfg.jpeg.eval_qualities)
    pre = cfg.jpeg.precompress_quality
    names = ["png"] + [f"q{q}" for q in qs] + [f"pre{pre}_q{q}" for q in qs]
    names += [f"shift{s}_q{q}" for q in cfg.jpeg.shift_qualities for s in cfg.jpeg.shifts]
    return names


def parse_variant(name: str) -> dict:
    """Split a variant name such as `pre95_q70` or `shift3_q30` into its parts."""
    out = {"variant": name, "q": None, "pre_q": None, "shift": 0}
    if name == "png":
        return out
    for part in name.split("_"):
        if part.startswith("pre"):
            out["pre_q"] = int(part[3:])
        elif part.startswith("shift"):
            out["shift"] = int(part[5:])
        elif part.startswith("q"):
            out["q"] = int(part[1:])
    return out


def aug_qualities(aug) -> list[int]:
    """Qualities an augmentation config samples from; jpeg_fixed uses its single q."""
    if aug.get("p", 0) <= 0:
        return []
    if aug.get("qualities"):
        return [int(q) for q in aug.qualities]
    return [int(aug.q)]
