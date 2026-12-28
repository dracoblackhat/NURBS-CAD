"""Body axes of an aircraft model: where the nose, the left wing and "up" point.

All shaping rules are written in body coordinates (x towards the nose, y along
the span, z up, y = 0 the symmetry plane), so they work for any orientation of
the imported CAD file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

__all__ = ["BodyFrame", "detect_frame", "axis_vector", "body_groups", "tag_bodies"]

Axis = Union[str, Sequence[float], None]


def axis_vector(a: Axis) -> Optional[np.ndarray]:
    """"+x", "-z", ... or a 3-vector; "auto" / None gives None."""
    if a is None or (isinstance(a, str) and a.lower() == "auto"):
        return None
    if isinstance(a, str):
        s = a.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        v = np.zeros(3)
        v["xyz".index(s[-1])] = sign
        return v
    v = np.asarray(a, float)
    return v / np.linalg.norm(v)


@dataclass
class BodyFrame:
    R: np.ndarray  # (3, 3) rows: nose, span (left wing) and up unit vectors in model coordinates
    origin: np.ndarray  # (3,) a point on the symmetry plane

    @property
    def nose(self) -> np.ndarray:
        return self.R[0]

    @property
    def span(self) -> np.ndarray:
        return self.R[1]

    @property
    def up(self) -> np.ndarray:
        return self.R[2]

    def to_body(self, X):
        return (X - self.origin) @ self.R.T

    def to_model(self, B):
        return B @ self.R + self.origin

    def rotate_to_model(self, V):
        return V @ self.R

    def mirror(self, X):
        """Mirror model-space points in the symmetry plane."""
        d = (np.asarray(X) - self.origin) @ self.R[1]
        return X - 2.0 * d[..., None] * self.R[1]


def _mirror_error(P: np.ndarray, axis: int, centre: float) -> float:
    """Mean distance from mirrored points to the cloud, relative to its size."""
    from scipy.spatial import cKDTree

    Q = P.copy()
    Q[:, axis] = 2 * centre - Q[:, axis]
    d, _ = cKDTree(P).query(Q)
    return float(d.mean() / max(np.ptp(P, axis=0).max(), 1e-300))


def detect_frame(points: np.ndarray, nose: Axis = None, up: Axis = None) -> BodyFrame:
    """Body axes from a point cloud of the skin (control points are fine).

    Unless given, the span axis is the coordinate axis the cloud mirrors best
    in, the longer of the other two is the length axis, the nose is the end
    farther from the widest station, and up is the side on which the cloud
    reaches farther from the widest station (the fin). The signs are a
    heuristic: pass ``nose`` / ``up`` (e.g. "-z", "+y") to be sure.
    """
    P = np.asarray(points, float)
    lo, hi = P.min(0), P.max(0)
    mid = 0.5 * (lo + hi)
    n_vec, u_vec = axis_vector(nose), axis_vector(up)

    if n_vec is not None and u_vec is not None:
        s_vec = np.cross(u_vec, n_vec)
    else:
        errs = [_mirror_error(P, a, mid[a]) for a in range(3)]
        taken = [int(np.argmax(np.abs(v))) for v in (n_vec, u_vec) if v is not None]
        for a in taken:
            errs[a] = np.inf
        s_ax = int(np.argmin(errs))
        rest = [a for a in range(3) if a != s_ax]
        if n_vec is None and u_vec is None:
            n_ax, u_ax = sorted(rest, key=lambda a: -(hi[a] - lo[a]))
        elif n_vec is None:
            n_ax = [a for a in rest if a != taken[0]][0]
            u_ax = taken[0]
        else:
            n_ax = taken[0]
            u_ax = [a for a in rest if a != taken[0]][0]
        # widest station: where the points reach the largest |span| coordinate
        far = np.abs(P[:, s_ax] - mid[s_ax]) > 0.8 * np.abs(P[:, s_ax] - mid[s_ax]).max()
        wide = P[far].mean(0)
        if n_vec is None:
            n_vec = np.zeros(3)
            n_vec[n_ax] = 1.0 if (hi[n_ax] - wide[n_ax]) > (wide[n_ax] - lo[n_ax]) else -1.0
        if u_vec is None:
            u_vec = np.zeros(3)
            u_vec[u_ax] = 1.0 if (hi[u_ax] - wide[u_ax]) > (wide[u_ax] - lo[u_ax]) else -1.0
        s_vec = np.cross(u_vec, n_vec)
    R = np.stack([n_vec, s_vec, u_vec])
    origin = mid.copy()
    origin -= R[1] * ((origin - mid) @ R[1])  # symmetry plane through the box centre
    return BodyFrame(R, origin)


def body_groups(patches, tol: float = 1e-7) -> np.ndarray:
    """Index of the connected body of every patch (patches sharing control points)."""
    from ..cad.nurbs import shared_control_point_groups

    parent = list(range(len(patches)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for g in shared_control_point_groups(patches, tol):
        a = find(g[0][0])
        for k, _, _ in g[1:]:
            parent[find(k)] = a
    roots = [find(i) for i in range(len(patches))]
    order = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    return np.array([order[r] for r in roots])


def tag_bodies(model, frame: BodyFrame) -> list:
    """Guess "fuselage" / "wing" / "tail" / "store" for every patch from the shape of the
    connected body it belongs to (the longest body is the fuselage, thin flat bodies are
    wings or tailplanes, thin upright ones are fins, anything else is a store). A single-skin model comes out as all
    "fuselage"; give tags in the config for those."""
    patches = model.patches
    groups = np.asarray(model.bodies) if getattr(model, "bodies", None) is not None else body_groups(patches)
    boxes = {}
    for g in np.unique(groups):
        B = np.concatenate([frame.to_body(p.ctrlpts.reshape(-1, 3)) for p, gg in zip(patches, groups) if gg == g])
        boxes[g] = (B.min(0), B.max(0))
    size = {g: hi - lo for g, (lo, hi) in boxes.items()}
    fus = max(size, key=lambda g: size[g][0])  # the longest body
    tags = {}
    for g, d in size.items():
        if g == fus:
            tags[g] = "fuselage"
        elif min(d[1], d[2]) > 0.25 * max(d[1], d[2]):  # not a thin surface: a store, rail or pod
            tags[g] = "store"
        elif d[1] >= d[2]:  # wider than tall: a wing or tailplane
            tags[g] = "wing"
        else:
            tags[g] = "tail"
    return [tags[g] for g in groups]
