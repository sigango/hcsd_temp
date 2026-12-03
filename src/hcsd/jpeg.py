"""The single JPEG function used for both classes, and quality estimation from quantization tables."""

import io

import numpy as np
from PIL import Image

# IJG base tables (ITU-T T.81, Annex K), natural order.
LUMA_BASE = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
])
CHROMA_BASE = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
] + [99] * 32)


def jpeg_bytes(img: Image.Image, quality: int, subsampling: str = "4:2:0", optimize: bool = False) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality), subsampling=subsampling, optimize=optimize)
    return buf.getvalue()


def jpeg(img: Image.Image, quality: int, subsampling: str = "4:2:0", optimize: bool = False) -> Image.Image:
    """Compress and decode in memory. Every image of every class goes through this function."""
    out = Image.open(io.BytesIO(jpeg_bytes(img, quality, subsampling, optimize)))
    out.load()
    return out.convert("RGB")


def ijg_table(base: np.ndarray, quality: int) -> np.ndarray:
    """Quantization table libjpeg writes for `quality` (jcparam.c, integer arithmetic)."""
    quality = min(max(int(quality), 1), 100)
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return np.clip((base * scale + 50) // 100, 1, 255)


_SORTED = {q: (np.sort(ijg_table(LUMA_BASE, q)), np.sort(ijg_table(CHROMA_BASE, q))) for q in range(1, 101)}


def estimate_quality(img: Image.Image):
    """Return (quality, error) for a decoded JPEG, or (None, None) for other formats.

    Tables are compared after sorting, so the result does not depend on whether
    Pillow reports them in zigzag or natural order. A non-zero error means the
    encoder did not use scaled IJG tables (cameras, some editors).
    """
    tables = getattr(img, "quantization", None)
    if not tables:
        return None, None
    luma = np.sort(np.asarray(tables[0]))
    chroma = np.sort(np.asarray(tables[1])) if 1 in tables else None
    best_q, best_err = None, np.inf
    for q, (ref_l, ref_c) in _SORTED.items():
        err = np.abs(luma - ref_l).mean()
        if chroma is not None:
            err = 0.5 * (err + np.abs(chroma - ref_c).mean())
        if err < best_err:
            best_q, best_err = q, err
    return best_q, float(best_err)
