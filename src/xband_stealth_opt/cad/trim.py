"""Exact trim loops of a face, sampled for inside / outside tests in (u, v)."""

from __future__ import annotations

from typing import List

import numpy as np

__all__ = ["trim_polygons", "inside_trim", "domain"]


def domain(patch):
    """(u0, u1, v0, v1) of the patch parameter rectangle."""
    return (float(patch.knots_u[0]), float(patch.knots_u[-1]), float(patch.knots_v[0]), float(patch.knots_v[-1]))


def trim_polygons(patch, samples_per_edge: int = 64) -> List[np.ndarray]:
    """Every trim loop as a dense (n, 2) polygon in (u, v). Needs OCP."""
    polys = []
    for wire in getattr(patch, "wires", None) or []:
        pts = []
        for tc in wire:
            c = tc.to_occ()
            ts = np.linspace(c.FirstParameter(), c.LastParameter(), samples_per_edge)
            if tc.reversed:
                ts = ts[::-1]
            for t in ts[:-1]:
                q = c.Value(float(t))
                pts.append((q.X(), q.Y()))
        if pts:
            polys.append(np.asarray(pts))
    return polys


def inside_trim(patch, u, v, polys=None) -> np.ndarray:
    """Even-odd test of points (u, v) (any matching shapes) against the trim
    loops. Untrimmed (natural) faces: inside the parameter rectangle."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    u0, u1, v0, v1 = domain(patch)
    box = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    if getattr(patch, "natural", True) or not getattr(patch, "wires", None):
        return box
    if polys is None:
        polys = trim_polygons(patch)
    if not polys:
        return box
    inside = np.zeros(u.shape, dtype=bool)
    for P in polys:
        x0, y0 = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for a0, b0, a1, b1 in zip(x0, y0, x1, y1):
            cond = (b0 > v) != (b1 > v)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = a0 + (v - b0) * (a1 - a0) / (b1 - b0)
            inside ^= cond & (u < xc)
    return inside
