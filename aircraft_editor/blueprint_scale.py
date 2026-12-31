"""Scale a blueprint image from a real dimension of the object.

The measuring step is Samuel's ``scale_views.py``: find the drawing's ink extent in pixels
(ignoring specks, labels and thin tick marks), then pixels per metre follow from the real
span, length or height. The editor does not resample the image; it stores the resulting
``meters_per_pixel`` so every view sits in the scene at one common, true scale.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

DIMENSIONS = ("span", "length", "height", "width", "vertical")


def measure_extent(img, threshold: int = 128, min_blob: float = 0.002, margin: int = 3) -> Tuple[int, int, int, int]:
    """(x0, x1, y0, y1) of the main drawing in pixels, inclusive.

    ``threshold``: grey level below which a pixel counts as ink. ``min_blob``: ink blobs smaller
    than this fraction of the largest blob are ignored. ``margin``: the extent is trimmed where
    fewer than this many ink pixels sit in a row or column, which drops thin tick marks."""
    ink = np.array(img.convert("L")) < threshold
    try:
        from scipy import ndimage
    except ImportError:  # pragma: no cover - scipy is a requirement
        ndimage = None
    if ndimage is not None:
        labels, n = ndimage.label(ink, structure=np.ones((3, 3)))
        if n > 0:
            sizes = ndimage.sum(ink, labels, range(1, n + 1))
            keep = np.where(sizes >= sizes.max() * min_blob)[0] + 1
            ink = np.isin(labels, keep)
    cols = ink.sum(axis=0)
    rows = ink.sum(axis=1)

    def span(profile):
        idx = np.where(profile >= margin)[0]
        if idx.size == 0:
            idx = np.where(profile > 0)[0]
        if idx.size == 0:
            raise ValueError("no drawing found in the image; try a different ink threshold")
        return int(idx[0]), int(idx[-1])

    x0, x1 = span(cols)
    y0, y1 = span(rows)
    return x0, x1, y0, y1


def axis_for(view: str, dim: str) -> str:
    """Image axis ('x' or 'y') that a named real dimension runs along.

    span: horizontal. height: vertical. length: horizontal in a side view, vertical in a top
    view (nose up or down). width / vertical: the raw horizontal / vertical extent."""
    dim = dim.lower()
    if dim in ("span", "width", "horizontal"):
        return "x"
    if dim in ("height", "vertical"):
        return "y"
    if dim == "length":
        return "y" if view in ("top", "bottom", "plan") else "x"
    raise ValueError(f"unknown dimension '{dim}'")


def measure_file(path: Path, threshold: int = 128, min_blob: float = 0.002, margin: int = 3) -> Dict:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        x0, x1, y0, y1 = measure_extent(im, threshold, min_blob, margin)
        return {"box": [x0, y0, x1, y1], "width_px": x1 - x0 + 1, "height_px": y1 - y0 + 1, "image_size": list(im.size)}
