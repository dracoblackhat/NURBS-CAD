"""Fallback aerodynamic solver used when OpenFOAM is not installed (CI, laptops).

A constant-strength source panel method (Hess-Smith) on a coarse surface
triangulation gives the non-lifting potential-flow pressure distribution; a
Karman-Tsien correction accounts for compressibility and flat-plate friction
scaled with the local edge velocity gives wall shear.

It is a stand-in, not a substitute: no lift, no separation, no base, induced or
wave drag.  The result has the same layout as the OpenFOAM post-processing so
everything downstream (load mapping, stress, export) runs unchanged.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .conditions import FlightCondition
from .estimate import drag_estimate, skin_friction
from .geometry import Geometry

_SUB = None


def _subdivide_weights(level: int = 2):
    """Barycentric centroids of a triangle split into 4**level equal sub-triangles."""
    tris = [np.eye(3)]
    for _ in range(level):
        nxt = []
        for t in tris:
            a, b, c = t
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            nxt += [np.array([a, ab, ca]), np.array([ab, b, bc]), np.array([ca, bc, c]), np.array([ab, bc, ca])]
        tris = nxt
    return np.array([t.mean(0) for t in tris])


def _decimate(vertices, triangles, target: int):
    """Vertex-clustering decimation to roughly ``target`` triangles."""
    v = vertices[triangles]
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
    h = math.sqrt(area / (0.45 * target))
    for _ in range(8):
        key = np.floor(vertices / h).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        nv = inv.max() + 1
        pos = np.zeros((nv, 3))
        cnt = np.zeros(nv)
        np.add.at(pos, inv, vertices)
        np.add.at(cnt, inv, 1.0)
        pos /= cnt[:, None]
        t = inv[triangles]
        keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        t = t[keep]
        if len(t) <= 1.3 * target:
            break
        h *= math.sqrt(len(t) / target)
    return pos, t, np.nonzero(keep)[0]


def panel_mesh(geom: Geometry, max_panels: int = 2500):
    """Coarse outward-oriented triangulation with a patch index per panel."""
    gv = geom.vertices[geom.triangles]
    gc = gv.mean(1)
    gn, ga = geom.tri_normals_areas()
    nodes = None
    if geom.shape is not None:
        # coarse OCC tessellation: conformal across faces and robust on thin lifting surfaces
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        from .geometry import tessellate
        lo, hi = geom.bbox
        defl = 2e-3 * float(np.linalg.norm(hi - lo))
        best = None
        for _ in range(8):
            shape = BRepBuilderAPI_Copy(geom.shape, True, False).Shape()
            cand = tessellate(shape, defl, angular=0.35)
            if best is None or abs(len(cand[1]) - max_panels) < abs(len(best[1]) - max_panels):
                best = cand
            ratio = len(cand[1]) / max_panels
            if 0.6 <= ratio <= 1.3:
                break
            defl *= min(max(ratio, 0.4), 2.5) ** 1.0
        nodes, tris = best[0], best[1]
    if nodes is None or len(tris) > 2.5 * max_panels:
        if len(geom.triangles) > 2.5 * max_panels:
            nodes, tris, _ = _decimate(geom.vertices, geom.triangles, max_panels)
        else:
            nodes, tris = geom.vertices, geom.triangles.copy()
    v = nodes[tris]
    c = v.mean(1)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    good = np.linalg.norm(n, axis=1) > 0
    tris, c, n = tris[good], c[good], n[good]
    _, idx = cKDTree(gc[ga > 0]).query(c)
    flip = np.einsum("ij,ij->i", n, gn[ga > 0][idx]) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return nodes, tris, geom.tri_patch[ga > 0][idx]


def source_panel_velocities(nodes, tris, u_inf):
    """Surface velocity at the panel centroids for a non-lifting body in uniform flow."""
    global _SUB
    if _SUB is None:
        _SUB = (_subdivide_weights(2), _subdivide_weights(4))
    X = nodes[tris].astype(np.float64)
    c = X.mean(1)
    nrm = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= (2 * area)[:, None]
    N = len(tris)
    size = np.sqrt(area)
    # far field: point source of strength area at the centroid
    V = np.empty((N, N, 3), np.float32)
    for i0 in range(0, N, 512):
        r = c[i0:i0 + 512, None, :] - c[None, :, :]
        d3 = np.maximum(np.einsum("ijk,ijk->ij", r, r), 1e-30) ** 1.5
        V[i0:i0 + 512] = r * (area[None, :] / (4 * math.pi * d3))[:, :, None]
    # near field: 16 sub-panel point sources
    tree = cKDTree(c)
    pairs = tree.query_ball_point(c, 5.0 * size.max() if N < 50 else np.minimum(5.0 * size, 5.0 * np.median(size) * 3))
    ii = np.concatenate([np.full(len(p), i) for i, p in enumerate(pairs)])
    jj = np.concatenate([np.asarray(p, int) for p in pairs])
    sel = (ii != jj) & (np.linalg.norm(c[ii] - c[jj], axis=1) < 5.0 * size[jj])
    ii, jj = ii[sel], jj[sel]
    dist = np.linalg.norm(c[ii] - c[jj], axis=1)
    for sub, mask, chunk in ((_SUB[0], dist >= 2.0 * size[jj], 200000), (_SUB[1], dist < 2.0 * size[jj], 20000)):
        ia, jb = ii[mask], jj[mask]
        for s0 in range(0, len(ia), chunk):
            a, b = ia[s0:s0 + chunk], jb[s0:s0 + chunk]
            q = np.einsum("sk,pkd->psd", sub, X[b])                   # (pairs, sub-panels, 3)
            r = c[a][:, None, :] - q
            d3 = np.maximum(np.einsum("psd,psd->ps", r, r), 1e-30) ** 1.5
            V[a, b] = (r / d3[:, :, None]).sum(1) * (area[b] / (len(sub) * 4 * math.pi))[:, None]
    V[np.arange(N), np.arange(N)] = 0.5 * nrm                          # self: sigma/2 along the normal
    A = np.einsum("ijk,ik->ij", V, nrm.astype(np.float32)).astype(np.float64)
    sigma = np.linalg.solve(A, -(nrm @ u_inf))
    vel = u_inf[None, :] + np.einsum("ijk,j->ik", V, sigma.astype(np.float32)).astype(np.float64)
    vel -= np.einsum("ij,ij->i", vel, nrm)[:, None] * nrm              # tangential part
    return vel, nrm, area, c


def panel_solve(geom: Geometry, cond: FlightCondition, reference_area: float | None = None,
                reference_length: float | None = None, cofr=None, max_panels: int = 2500) -> tuple[dict, dict]:
    """Returns (summary, surface) in the layout of ``openfoam.post.summarise`` / ``read_surface``."""
    nodes, tris, patch = panel_mesh(geom, max_panels)
    u = cond.u_inf
    vel, nrm, area, cen = source_panel_velocities(nodes, tris, u)
    vmag = np.linalg.norm(vel, axis=1)
    clip = np.minimum(1.0, 2.5 * cond.velocity / np.maximum(vmag, 1e-12))   # badly resolved thin edges
    vel, vmag = vel * clip[:, None], vmag * clip
    cp0 = 1.0 - (vmag / cond.velocity) ** 2
    warnings = ["Fallback panel solver (OpenFOAM not used): non-lifting potential flow with flat-plate friction. "
                "No lift, separation, base, induced or wave drag; pressure drag is zero by construction."]
    m = cond.mach
    if m > 0.7:
        warnings.append(f"Mach {m:.2f} is beyond the compressibility correction; pressures are evaluated at Mach 0.7.")
        m = 0.7
    beta = math.sqrt(1 - m * m)
    cp = cp0 / (beta + (m * m / (1 + beta)) * cp0 / 2.0)               # Karman-Tsien
    if cond.mach > 0.05:
        cp = np.maximum(cp, -1.0 / (0.7 * cond.mach ** 2))             # vacuum limit
    ref = geom.reference(reference_area, reference_length, cofr)
    cf = skin_friction(cond.reynolds(geom.length), cond.mach)
    tau = (cf * cond.q * (vmag / cond.velocity) ** 2 / np.maximum(vmag, 1e-12))[:, None] * vel
    sf = -nrm * area[:, None]
    # potential flow has no net pressure force (d'Alembert); remove the discretisation residue with the
    # smallest smooth change cp += a . n
    resid = (cp[:, None] * sf).sum(0)
    a_fix = np.linalg.solve(np.einsum("i,ij,ik->jk", area, nrm, nrm), resid)
    cp = cp + nrm @ a_fix
    p = cp * cond.q
    surface = {"points": nodes, "triangles": tris, "tri_cell": np.arange(len(tris)), "centres": cen,
               "area_vectors": sf, "areas": area, "p": p, "tau": tau, "cp": cp, "yPlus": None, "T": None,
               "patch": patch, "path": None, "q": cond.q}
    fp = (p[:, None] * sf)
    fv = tau * area[:, None]
    d, l = cond.drag_dir, cond.lift_dir
    qs = cond.q * ref["area"]
    tot = (fp + fv).sum(0)
    mom = np.cross(cen - np.asarray(ref["cofr"]), fp + fv).sum(0)
    est = drag_estimate(geom, cond, ref["area"])
    form_drag = (est["form_factor"] - 1.0) * float(fv.sum(0) @ d)       # handbook form-drag allowance
    summary = {
        "solver": "panel", "fallback": True, "iterations": 1, "completed": True, "converged": True,
        "Cd": float(tot @ d) / qs + form_drag / qs, "Cl": float(tot @ l) / qs, "Cs": float(tot @ cond.side_dir) / qs,
        "CmPitch": float(mom[1]) / (qs * ref["length"]),
        "Cd_pressure": float(fp.sum(0) @ d) / qs + form_drag / qs, "Cd_viscous": float(fv.sum(0) @ d) / qs,
        "Cd_std": 0.0, "Cd_drift": 0.0,
        "force": tot.tolist(), "force_pressure": fp.sum(0).tolist(), "force_viscous": fv.sum(0).tolist(),
        "moment": mom.tolist(), "drag": float(tot @ d) + form_drag, "drag_pressure": float(fp.sum(0) @ d) + form_drag,
        "drag_viscous": float(fv.sum(0) @ d), "form_drag_allowance": form_drag,
        "reference": ref, "q": cond.q, "mesh": {"cells": int(len(tris)), "mesh_ok": True, "panels": int(len(tris))},
        "final_residuals": {}, "cp_min": float(cp.min()), "cp_max": float(cp.max()), "warnings": warnings,
        "estimate": est,
    }
    if len(geom.patch_names) > 1:
        summary["patches"] = {}
        for i, name in enumerate(geom.patch_names):
            s = patch == i
            f = (fp + fv)[s].sum(0)
            summary["patches"][name] = {"drag": float(f @ d), "drag_pressure": float(fp[s].sum(0) @ d),
                                        "drag_viscous": float(fv[s].sum(0) @ d), "lift": float(f @ l),
                                        "Cd": float(f @ d) / qs, "Cl": float(f @ l) / qs}
    return summary, surface
