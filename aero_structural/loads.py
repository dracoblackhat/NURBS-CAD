"""Aerodynamic surface loads and their transfer to a structural mesh."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class SurfaceLoad:
    """Per-face aerodynamic loading of the wetted surface (SI, gauge pressure).

    ``area_vectors`` point into the body, so the pressure force on a face is
    ``p * area_vector`` and the friction force is ``tau * area``.
    """
    centres: np.ndarray
    area_vectors: np.ndarray
    p: np.ndarray
    tau: np.ndarray
    radius: np.ndarray | None = None        # reach of each face from its centre (for the wetted-surface test)

    @property
    def areas(self):
        return np.linalg.norm(self.area_vectors, axis=1)

    @classmethod
    def from_case(cls, case_dir: str) -> "SurfaceLoad":
        """Read the sampled surface of a finished OpenFOAM case (half models are mirrored about y = 0)."""
        import json
        import os
        from .openfoam.post import read_surface
        surf = read_surface(case_dir)
        with open(os.path.join(case_dir, "case.json")) as f:
            meta = json.load(f)
        c, sf, p, tau = surf["centres"], surf["area_vectors"], surf["p"], surf["tau"]
        if meta["symmetry"]:
            m = np.array([1.0, -1.0, 1.0])
            c, sf, p, tau = np.vstack([c, c * m]), np.vstack([sf, sf * m]), np.concatenate([p, p]), np.vstack([tau, tau * m])
        return cls(c, sf, p, tau)

    @classmethod
    def from_surface(cls, surf: dict, symmetry: bool = False) -> "SurfaceLoad":
        """From a surface dict (``openfoam.post.read_surface`` or ``panel.panel_solve``)."""
        c, sf, p, tau = surf["centres"], surf["area_vectors"], surf["p"], surf["tau"]
        radius = None
        if "tri_cell" in surf:
            d = np.linalg.norm(surf["points"][surf["triangles"]] - c[surf["tri_cell"]][:, None, :], axis=2).max(1)
            radius = np.zeros(len(c))
            np.maximum.at(radius, surf["tri_cell"], d)
        if symmetry:
            m = np.array([1.0, -1.0, 1.0])
            c, sf, p, tau = np.vstack([c, c * m]), np.vstack([sf, sf * m]), np.concatenate([p, p]), np.vstack([tau, tau * m])
            radius = None if radius is None else np.concatenate([radius, radius])
        return cls(c, sf, p, tau, radius)

    @classmethod
    def uniform(cls, geom, pressure: float) -> "SurfaceLoad":
        """Uniform external pressure on the tessellated geometry (for checks and hand load cases)."""
        v = geom.vertices[geom.triangles]
        n = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        return cls(v.mean(1), -n, np.full(len(n), float(pressure)), np.zeros((len(n), 3)))

    @classmethod
    def from_function(cls, geom, fn) -> "SurfaceLoad":
        """``fn(centres, outward_normals) -> gauge pressure`` on the tessellated geometry."""
        v = geom.vertices[geom.triangles]
        n = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        a = np.linalg.norm(n, axis=1)
        keep = a > 0
        c = v.mean(1)[keep]
        return cls(c, -n[keep], np.asarray(fn(c, n[keep] / a[keep, None]), float), np.zeros((keep.sum(), 3)))

    def scaled(self, factor: float) -> "SurfaceLoad":
        return SurfaceLoad(self.centres, self.area_vectors, self.p * factor, self.tau * factor, self.radius)

    def resultant(self, origin=(0.0, 0.0, 0.0)) -> dict:
        f = self.p[:, None] * self.area_vectors + self.tau * self.areas[:, None]
        return {"force": f.sum(0), "moment": np.cross(self.centres - np.asarray(origin), f).sum(0)}


_QP = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])


def map_to_shell(load: SurfaceLoad, nodes: np.ndarray, tris: np.ndarray, tolerance: float | None = None,
                 conserve: bool = True, method: str = "nearest", neighbors: int = 16) -> tuple[np.ndarray, dict]:
    """Nodal forces (n_nodes, 3) on a triangle shell mesh from a surface load.

    The load is sampled at three quadrature points of each structural triangle
    from the nearest aerodynamic face (``method="nearest"``, KD-tree) or by local linear-kernel
    radial basis interpolation over the ``neighbors`` nearest faces (``method="rbf"``).  Triangles farther than ``tolerance``
    from the wetted surface (internal structure) stay unloaded.  With
    ``conserve`` the mapped forces get a small least-squares correction so their
    resultant force and moment equal the aerodynamic ones exactly.
    """
    X = nodes[tris]
    nrm = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(2 * area, 1e-300)[:, None]
    if method not in ("nearest", "rbf"):
        raise ValueError("method must be nearest or rbf")
    tree = cKDTree(load.centres)
    rbf = None
    if method == "rbf":
        from scipy.interpolate import RBFInterpolator
        scale = float(np.linalg.norm(load.centres.max(0) - load.centres.min(0))) or 1.0
        rbf = RBFInterpolator(load.centres / scale, np.column_stack([load.p, load.tau]),
                              neighbors=min(neighbors, len(load.p)), kernel="linear", degree=0)
    la = load.areas
    unit_in = load.area_vectors / np.maximum(la, 1e-300)[:, None]
    F = np.zeros((len(nodes), 3))
    loaded = np.zeros(len(tris), bool)
    max_d = 0.0
    for lam in _QP:
        pt = np.einsum("i,eij->ej", lam, X)
        d, idx = tree.query(pt)
        reach_all = load.radius if load.radius is not None else np.sqrt(la)
        reach = np.maximum(reach_all[idx], np.percentile(reach_all, 90))
        tol = tolerance if tolerance is not None else 3.0 * reach + 0.5 * np.sqrt(area)
        ok = d <= tol
        sign = np.sign(np.einsum("ij,ij->i", nrm, unit_in[idx]))
        sign[sign == 0] = 1.0
        if rbf is not None:
            val = rbf(pt / scale)
            # keep the interpolant inside the local data range (no overshoot at shocks and edges)
            _, nb = tree.query(pt, k=min(neighbors, len(load.p)))
            nb = nb.reshape(len(pt), -1)
            pq = np.clip(val[:, 0], load.p[nb].min(1), load.p[nb].max(1))
            tq = np.clip(val[:, 1:], load.tau[nb].min(1), load.tau[nb].max(1))
        else:
            pq, tq = load.p[idx], load.tau[idx]
        trac = pq[:, None] * nrm * sign[:, None] + tq
        trac[~ok] = 0.0
        loaded |= ok
        max_d = max(max_d, float(d[ok].max()) if ok.any() else 0.0)
        fq = trac * (area / 3.0)[:, None]
        for a in range(3):
            np.add.at(F, tris[:, a], fq * lam[a])
    o = nodes.mean(0)
    target = load.resultant(o)
    got_f, got_m = F.sum(0), np.cross(nodes - o, F).sum(0)
    fscale = float((np.abs(load.p) * la).sum() + (np.linalg.norm(load.tau, axis=1) * la).sum()) or 1.0
    lscale = float(np.linalg.norm(nodes.max(0) - nodes.min(0)))
    info = {"method": method, "loaded_fraction": float(area[loaded].sum() / area.sum()), "max_distance": max_d,
            "aero_force": target["force"], "mapped_force": got_f,
            "force_error": float(np.linalg.norm(got_f - target["force"]) / fscale),
            "moment_error": float(np.linalg.norm(got_m - target["moment"]) / (fscale * lscale))}
    if conserve and loaded.any():
        # minimum-norm nodal correction dF = w * (a + b x r) on loaded nodes restoring force and moment
        w = np.zeros(len(nodes))
        for a in range(3):
            np.add.at(w, tris[loaded, a], area[loaded] / 3.0)
        r = nodes - o
        A = np.zeros((6, 6))
        A[:3, :3] = np.eye(3) * w.sum()
        S = np.zeros((3, 3))                       # sum w [r]x
        rx = np.zeros((len(nodes), 3, 3))
        rx[:, 0, 1], rx[:, 0, 2], rx[:, 1, 0], rx[:, 1, 2], rx[:, 2, 0], rx[:, 2, 1] = \
            -r[:, 2], r[:, 1], r[:, 2], -r[:, 0], -r[:, 1], r[:, 0]
        S = np.einsum("n,nij->ij", w, rx)
        A[:3, 3:] = -S
        A[3:, :3] = S
        A[3:, 3:] = -np.einsum("n,nij,njk->ik", w, rx, rx)
        rhs = np.concatenate([target["force"] - got_f, target["moment"] - got_m])
        ab = np.linalg.lstsq(A, rhs, rcond=None)[0]
        F = F + w[:, None] * (ab[:3] + np.cross(ab[3:], r))
        info["corrected"] = True
    return F, info
