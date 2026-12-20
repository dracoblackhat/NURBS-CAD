"""Cartesian voxel grid, signed distance from closed meshes, iso-surface export."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class VoxelGrid:
    """Voxel centres sit at ``origin + index * spacing``."""

    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    shape: tuple[int, int, int]

    @property
    def cell_volume(self) -> float:
        return self.spacing[0] * self.spacing[1] * self.spacing[2]

    @property
    def h(self) -> float:
        return self.cell_volume ** (1 / 3)

    def axis(self, a: int) -> np.ndarray:
        return self.origin[a] + self.spacing[a] * np.arange(self.shape[a])

    def coords(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Broadcastable X, Y, Z centre coordinates."""
        return (self.axis(0)[:, None, None], self.axis(1)[None, :, None],
                self.axis(2)[None, None, :])

    def sample(self, field: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of ``field`` at points (n,3)."""
        idx = ((np.asarray(pts, float) - self.origin) / self.spacing).T
        return ndimage.map_coordinates(field, idx, order=1, mode="nearest")

    def to_dict(self) -> dict:
        return {"origin": list(self.origin), "spacing": list(self.spacing),
                "shape": list(self.shape)}


def make_grid(lo, hi, max_voxels: int, z_refinement: float = 1.0, pad: int = 3) -> VoxelGrid:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    size = hi - lo
    # hx = hy = h, hz = h / z_refinement, after padding fits max_voxels
    h = (float(np.prod(size)) * z_refinement / max_voxels) ** (1 / 3)
    for _ in range(60):
        sp = np.array([h, h, h / z_refinement])
        n = np.ceil(size / sp).astype(int) + 1 + 2 * pad
        if int(np.prod(n)) <= max_voxels:
            break
        h *= 1.02
    centre = 0.5 * (lo + hi)
    origin = centre - 0.5 * (n - 1) * sp
    return VoxelGrid(tuple(float(round(v, 12)) for v in origin),
                     tuple(float(round(v, 12)) for v in sp), tuple(int(v) for v in n))


# ---- signed distance ----------------------------------------------------------
def _inside_parity(grid: VoxelGrid, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Inside test by counting mesh crossings along +z through every voxel column."""
    nx, ny, nz = grid.shape
    hx, hy, hz = grid.spacing
    # shift the mesh a hair so no column centre lies exactly on a triangle edge
    P = V + np.array([0.37e-6 * hx, 0.61e-6 * hy, 0.0])
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    lo = np.minimum(np.minimum(A, B), C)
    hi = np.maximum(np.maximum(A, B), C)
    ix0 = np.clip(np.ceil((lo[:, 0] - grid.origin[0]) / hx).astype(np.int64), 0, nx)
    ix1 = np.clip(np.floor((hi[:, 0] - grid.origin[0]) / hx).astype(np.int64), -1, nx - 1)
    iy0 = np.clip(np.ceil((lo[:, 1] - grid.origin[1]) / hy).astype(np.int64), 0, ny)
    iy1 = np.clip(np.floor((hi[:, 1] - grid.origin[1]) / hy).astype(np.int64), -1, ny - 1)
    cx = np.maximum(ix1 - ix0 + 1, 0)
    cy = np.maximum(iy1 - iy0 + 1, 0)
    cnt = cx * cy
    counts = np.zeros(nx * ny * (nz + 1), dtype=np.int64)
    order = np.nonzero(cnt)[0]
    csum = np.cumsum(cnt[order])
    start = 0
    budget = 4_000_000
    while start < len(order):
        base = csum[start - 1] if start else 0
        stop = int(np.searchsorted(csum, base + budget, side="right"))
        stop = max(stop, start + 1)
        sel = order[start:stop]
        c = cnt[sel]
        tri = np.repeat(sel, c)
        first = np.repeat(np.cumsum(c) - c, c)
        local = np.arange(int(c.sum())) - first
        cyt = cy[tri]
        ix = ix0[tri] + local // cyt
        iy = iy0[tri] + local % cyt
        px = grid.origin[0] + ix * hx
        py = grid.origin[1] + iy * hy
        a, b, cc = A[tri], B[tri], C[tri]
        e1x, e1y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        e2x, e2y = cc[:, 0] - a[:, 0], cc[:, 1] - a[:, 1]
        det = e1x * e2y - e1y * e2x
        ok = np.abs(det) > 1e-30
        det = np.where(ok, det, 1.0)
        dx, dy = px - a[:, 0], py - a[:, 1]
        u = (dx * e2y - dy * e2x) / det
        v = (e1x * dy - e1y * dx) / det
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + v[hit] * (cc[hit, 2] - a[hit, 2])
        k = np.clip(np.floor((z - grid.origin[2]) / hz).astype(np.int64) + 1, 0, nz)
        flat = (ix[hit] * ny + iy[hit]) * (nz + 1) + k
        counts += np.bincount(flat, minlength=counts.size)
        start = stop
    below = np.cumsum(counts.reshape(nx, ny, nz + 1), axis=2)[:, :, :nz]
    return (below & 1).astype(bool)


def _surface_samples(V: np.ndarray, F: np.ndarray, step: float):
    """Points on every triangle no further apart than ``step``, with their triangle index."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nu = np.clip(np.ceil(np.linalg.norm(B - A, axis=1) / step).astype(int), 1, 256)
    nv = np.clip(np.ceil(np.linalg.norm(C - A, axis=1) / step).astype(int), 1, 256)
    pts, tri = [], []
    key = nu * 1000 + nv
    for k in np.unique(key):
        sel = np.nonzero(key == k)[0]
        ku, kv = int(k) // 1000, int(k) % 1000
        i, j = np.meshgrid(np.arange(ku + 1) / ku, np.arange(kv + 1) / kv, indexing="ij")
        keep = i + j <= 1 + 1e-9
        u, v = i[keep], j[keep]
        a, b, c = A[sel][:, None], B[sel][:, None], C[sel][:, None]
        q = a + u[None, :, None] * (b - a) + v[None, :, None] * (c - a)
        pts.append(q.reshape(-1, 3))
        tri.append(np.repeat(sel, len(u)))
    # every triangle also owns its centroid, so each one is a candidate near itself
    pts.append((A + B + C) / 3)
    tri.append(np.arange(len(F)))
    return np.vstack(pts), np.concatenate(tri)


def _point_triangle_distance(P, A, B, C) -> np.ndarray:
    """Exact distance from points P to triangles ABC (row-wise)."""
    ab, ac, ap = B - A, C - A, P - A
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-300
    denom = va + vb + vc
    v = vb / np.where(np.abs(denom) > eps, denom, 1.0)
    w = vc / np.where(np.abs(denom) > eps, denom, 1.0)
    Q = A + v[:, None] * ab + w[:, None] * ac                      # face region
    def put(mask, pts):
        Q[mask] = pts[mask]
    t = d1 / np.where(np.abs(d1 - d3) > eps, d1 - d3, 1.0)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + t[:, None] * ab)    # edge AB
    t = d2 / np.where(np.abs(d2 - d6) > eps, d2 - d6, 1.0)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + t[:, None] * ac)    # edge AC
    e = (d4 - d3) + (d5 - d6)
    t = (d4 - d3) / np.where(np.abs(e) > eps, e, 1.0)
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), B + t[:, None] * (C - B))  # edge BC
    put((d1 <= 0) & (d2 <= 0), A)
    put((d3 >= 0) & (d4 <= d3), B)
    put((d6 >= 0) & (d5 <= d6), C)
    return np.linalg.norm(P - Q, axis=1)


def mesh_sdf(grid: VoxelGrid, V: np.ndarray, F: np.ndarray,
             band: float | None = None, step: float | None = None) -> np.ndarray:
    """Signed distance (negative inside) from one closed mesh at every voxel centre.

    Within ``band`` of the surface the distance is exact to the triangles;
    further away it is the voxel distance transform (good to about a voxel).
    """
    # zero-area triangles (loft apexes) carry no surface and break the closest-point test
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    F = F[area > 1e-12 * max(float(area.max()), 1e-300)]
    inside = _inside_parity(grid, V, F)
    edge = np.zeros(grid.shape, bool)
    for a in range(3):
        d = np.diff(inside.astype(np.int8), axis=a) != 0
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        edge[tuple(lo)] |= d
        edge[tuple(hi)] |= d
    if not edge.any():
        return np.full(grid.shape, 1e9)
    dist = ndimage.distance_transform_edt(~edge, sampling=grid.spacing)
    near = np.ones(grid.shape, bool) if band is None else dist <= band + 2 * max(grid.spacing)
    X, Y, Z = grid.coords()
    idx = np.nonzero(near)
    pts = np.column_stack([np.broadcast_to(X, grid.shape)[idx],
                           np.broadcast_to(Y, grid.shape)[idx],
                           np.broadcast_to(Z, grid.shape)[idx]])
    samples, tri = _surface_samples(V, F, step or min(grid.spacing))
    k = min(8, len(samples))
    _, nn = cKDTree(samples).query(pts, k=k, workers=-1)
    nn = nn.reshape(len(pts), k)
    best = np.full(len(pts), np.inf)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    for c in range(k):
        t = tri[nn[:, c]]
        best = np.minimum(best, _point_triangle_distance(pts, A[t], B[t], C[t]))
    dist[idx] = best
    return np.where(inside, -dist, dist)


def points_sdf(meshes, P: np.ndarray, step: float) -> np.ndarray:
    """Signed distance of arbitrary points to the union of closed, outward-oriented meshes.

    Exact to the triangles; the sign comes from the normal of the closest triangle.
    """
    out = np.full(len(P), np.inf)
    for V, F in meshes:
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(B - A, C - A)
        area = np.linalg.norm(n, axis=1)
        keep = area > 1e-12 * max(float(area.max()), 1e-300)
        F, A, B, C, n = F[keep], A[keep], B[keep], C[keep], n[keep]
        if np.einsum("ij,ij->i", A, np.cross(B, C)).sum() < 0:     # inward-oriented mesh
            n = -n
        samples, tri = _surface_samples(V, F, step)
        k = min(8, len(samples))
        _, nn = cKDTree(samples).query(P, k=k, workers=-1)
        nn = nn.reshape(len(P), k)
        best = np.full(len(P), np.inf)
        best_t = np.zeros(len(P), np.int64)
        for c in range(k):
            t = tri[nn[:, c]]
            d = _point_triangle_distance(P, A[t], B[t], C[t])
            upd = d < best
            best[upd], best_t[upd] = d[upd], t[upd]
        centroid = (A[best_t] + B[best_t] + C[best_t]) / 3
        side = np.einsum("ij,ij->i", P - centroid, n[best_t])
        out = np.minimum(out, np.where(side < 0, -best, best))
    return out


def union_sdf(grid: VoxelGrid, meshes, band: float | None = None,
              step: float | None = None) -> np.ndarray:
    """min over solids: exact outside, never deeper than the truth inside."""
    out = None
    for V, F in meshes:
        d = mesh_sdf(grid, V, F, band, step)
        out = d if out is None else np.minimum(out, d)
    return out


def mesh_bounds(meshes) -> tuple[np.ndarray, np.ndarray]:
    lo = np.min([m[0].min(axis=0) for m in meshes], axis=0)
    hi = np.max([m[0].max(axis=0) for m in meshes], axis=0)
    return lo, hi


def interface_width(grid: VoxelGrid, phi: np.ndarray) -> np.ndarray:
    """Voxel extent along the gradient of ``phi``; the smoothing width for occupancy."""
    g = np.gradient(phi, *grid.spacing)
    norm = np.sqrt(g[0]**2 + g[1]**2 + g[2]**2) + 1e-12
    return sum(np.abs(g[a]) / norm * grid.spacing[a] for a in range(3))


def occupancy(psi: np.ndarray, width) -> np.ndarray:
    """Fraction of each voxel inside the level set psi <= 0."""
    return np.clip(0.5 - psi / width, 0.0, 1.0)


def outside_distance(grid: VoxelGrid, psi: np.ndarray) -> np.ndarray:
    """Distance-like field of the body psi <= 0: psi inside, Euclidean distance outside."""
    body = psi <= 0
    if not body.any():
        return np.full(psi.shape, 1e9)
    d = ndimage.distance_transform_edt(~body, sampling=grid.spacing) - 0.5 * grid.h
    return np.where(body, psi, np.maximum(d, 0.0))


# ---- iso-surface and STL ------------------------------------------------------
def isosurface(grid: VoxelGrid, psi: np.ndarray):
    """Triangle mesh of psi = 0, or None when the body is empty."""
    from skimage import measure
    if not (psi.min() < 0 < psi.max()):
        return None
    v, f, _, _ = measure.marching_cubes(psi, level=0.0, spacing=grid.spacing,
                                        gradient_direction="ascent")
    return v + np.asarray(grid.origin), f.astype(np.int64)


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)


def write_stl(path: str | Path, V: np.ndarray, F: np.ndarray, name: str = "") -> None:
    """Binary STL in metres."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = n
    rec["v"] = np.stack([a, b, c], axis=1)
    with open(path, "wb") as fh:
        fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        fh.write(np.uint32(len(F)).tobytes())
        fh.write(rec.tobytes())
