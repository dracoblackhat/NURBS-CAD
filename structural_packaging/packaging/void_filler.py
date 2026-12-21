"""Stage 6: expand conformal subsystems into the voids of the optimised frame.

After stage 5 the rib and spar webs are struts with pockets between them.
This stage, per conformal subsystem with ``max_expansion > 1``:

1. builds a fine voxel grid around the stage-2 body and marks the free space:
   inside the inner mould line by the wall clearance, clear of every other
   subsystem, and at least the subsystem's clearance away from the optimised
   struts and the mounts. The same test against the solid baseline webs gives
   the *newly opened* voids, i.e. the space only the pockets made reachable;
2. grows every cell of the body outward through the free space in geodesic
   layers (a layer is one voxel of travel along a free path, so a cell passes
   a web only through a pocket that is wide enough for it plus clearance);
3. picks the number of layers per cell that maximises the total contained
   volume while the CG at every constrained fill state stays in the tolerance
   box, with the optimised frame mass in place of the baseline frame, and each
   cell capped at ``max_expansion`` times its stage-2 volume.

Exports ``expanded_systems.step`` (every subsystem: exact solids for rigid
items, faceted solids for conformal ones), one STL per expanded body and
``void_fill_report.json``.

CLI:  python -m structural_packaging.packaging.void_filler config.json --out out/
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..cad import normal_frame as nf
from ..geometry import voxel
from ..geometry.voxel import VoxelGrid
from ..reconstruct.brep import pocket_loops
from ..schemas import PipelineConfig
from ..slicer.cartesian_slice import SlicePlan
from .conformal_packer import PackingResult, _extra_wall

FORMAT, VERSION = "nurbs-cad.void-fill", 1
_CROSS = ndimage.generate_binary_structure(3, 1)


# ---- structure as a distance function ---------------------------------------------
class Structure:
    """Distance from points to the baseline and to the optimised rib/spar frame."""

    def __init__(self, cfg: PipelineConfig, plan: SlicePlan, fields: dict, mount_shapes: list):
        from matplotlib.path import Path as MplPath
        ts = cfg.topopt
        self.plates = []
        for plate in plan.plates:
            if not plate.pieces:
                continue
            base = plate.material <= 0
            opt = base.copy()
            if plate.id in fields:
                U, V = np.meshgrid(plate.u, plate.v, indexing="ij")
                G = np.column_stack([U.ravel(), V.ravel()])
                res = plate.u[1] - plate.u[0]
                for lp in pocket_loops(plate, fields[plate.id], ts.min_pocket_area,
                                       ts.taubin_iterations):
                    lo, hi = lp.min(axis=0), lp.max(axis=0)
                    i0 = max(int((lo[0] - plate.u[0]) / res), 0)
                    i1 = min(int((hi[0] - plate.u[0]) / res) + 2, len(plate.u))
                    j0 = max(int((lo[1] - plate.v[0]) / res), 0)
                    j1 = min(int((hi[1] - plate.v[0]) / res) + 2, len(plate.v))
                    if i1 <= i0 or j1 <= j0:
                        continue
                    sub = np.column_stack([U[i0:i1, j0:j1].ravel(), V[i0:i1, j0:j1].ravel()])
                    inside = MplPath(lp).contains_points(sub).reshape(i1 - i0, j1 - j0)
                    opt[i0:i1, j0:j1] &= ~inside
                del G
            res = plate.u[1] - plate.u[0]
            self.plates.append({
                "plate": plate,
                "base": ndimage.distance_transform_edt(~base) * res,
                "opt": ndimage.distance_transform_edt(~opt) * res,
                "removed_area": float((base & ~opt).sum() * res * res),
            })
        pts = [nf._surface_points(s, 0.008) for s in mount_shapes]
        pts = [p for p in pts if len(p)]
        self.mount_tree = None
        if pts:
            from scipy.spatial import cKDTree
            self.mount_tree = cKDTree(np.vstack(pts))

    @property
    def removed_volume(self) -> float:
        return sum(p["removed_area"] * p["plate"].thickness for p in self.plates)

    def distance(self, P: np.ndarray, which: str, reach: float) -> np.ndarray:
        """Distance (capped at ``reach``) from points (n, 3) to the structure."""
        out = np.full(len(P), reach)
        for rec in self.plates:
            plate = rec["plate"]
            w = np.abs(P[:, plate.axis] - plate.station) - plate.thickness / 2
            idx = np.nonzero(w < reach)[0]
            if len(idx) == 0:
                continue
            res = plate.u[1] - plate.u[0]
            d2 = ndimage.map_coordinates(
                rec[which], [(P[idx, plate.iu] - plate.u[0]) / res,
                             (P[idx, 2] - plate.v[0]) / res], order=1, cval=10 * reach)
            out[idx] = np.minimum(out[idx], np.hypot(np.maximum(w[idx], 0.0), d2))
        if self.mount_tree is not None:
            d, _ = self.mount_tree.query(P, distance_upper_bound=reach)
            out = np.minimum(out, d)
        return out


# ---- one subsystem -------------------------------------------------------------------
def _local_grid(cfg, packing: PackingResult, name: str, lo_oml, hi_oml) -> VoxelGrid | None:
    vf = cfg.void_fill
    body = packing.psi[name] < 0
    if not body.any():
        return None
    g = packing.grid
    ijk = np.argwhere(body)
    lo = np.array(g.origin) + ijk.min(axis=0) * np.array(g.spacing) - vf.reach
    hi = np.array(g.origin) + ijk.max(axis=0) * np.array(g.spacing) + vf.reach
    lo, hi = np.maximum(lo, lo_oml), np.minimum(hi, hi_oml)
    h = vf.voxel
    while np.prod(np.ceil((hi - lo) / h) + 5) > vf.max_voxels:
        h *= 1.1
    n = np.ceil((hi - lo) / h).astype(int) + 5
    return VoxelGrid(tuple(lo - 2 * h), (h, h, h), tuple(int(v) for v in n))


def _grow_cells(body0: np.ndarray, allowed: np.ndarray, layers: int):
    """Label the cells of ``body0`` and grow them through ``allowed``, layer by layer."""
    lab, n = ndimage.label(body0)
    if n:
        sizes = ndimage.sum_labels(body0, lab, np.arange(1, n + 1))
        small = np.nonzero(sizes < 0.02 * sizes.max())[0] + 1
        lab[np.isin(lab, small)] = 0                 # resampling crumbs
        lab, n = ndimage.label(lab > 0)
    lab = lab.astype(np.int16)
    level = np.zeros(lab.shape, np.int16)
    for L in range(1, layers + 1):
        near = ndimage.maximum_filter(lab, footprint=_CROSS, mode="constant")
        new = allowed & (lab == 0) & (near > 0)
        if not new.any():
            break
        lab[new] = near[new]
        level[new] = L
    return lab, level, n


def expand_item(cfg: PipelineConfig, packing: PackingResult, plan: SlicePlan,
                structure: Structure, item, obstacles: list) -> dict | None:
    """Free space and growth layers of one conformal subsystem.

    ``obstacles`` are (grid, mask, clearance) of bodies expanded earlier.
    """
    vf = cfg.void_fill
    lo_oml, hi_oml = voxel.mesh_bounds(plan.meshes)
    grid = _local_grid(cfg, packing, item.name, lo_oml, hi_oml)
    if grid is None:
        return None
    h = grid.spacing[0]
    X, Y, Z = grid.coords()
    shape = grid.shape
    P = np.column_stack([np.broadcast_to(a, shape).ravel() for a in (X, Y, Z)])
    clr = item.min_wall_clearance + item.min_service_clearance
    wall = item.min_wall_clearance + _extra_wall(item)

    # exact near the mould line, where the wall clearance is decided
    phi = voxel.union_sdf(grid, plan.meshes, band=wall + cfg.grid.skin_thickness + 3 * h,
                          step=2 * h) + cfg.grid.skin_thickness
    inside = (phi + wall <= 0)
    inside[[0, 1, -1, -2], :, :] = False
    inside[:, [0, 1, -1, -2], :] = False
    inside[:, :, [0, 1, -1, -2]] = False
    psi = packing.grid.sample(packing.psi[item.name].astype(float), P).reshape(shape)
    body0 = (psi < 0) & (phi + wall <= h)

    free = inside.copy()
    for ko in plan.keepouts:
        if ko.name == item.name:
            continue
        idx = np.nonzero(free.ravel())[0]
        d = ko.distance(P[idx])
        blocked = idx[d < max(ko.clearance, clr) + 0.5 * h]
        free.ravel()[blocked] = False
    for ogrid, omask, oclr in obstacles:
        idx = np.nonzero(free.ravel())[0]
        near = ogrid.sample(ndimage.distance_transform_edt(~omask) * ogrid.spacing[0], P[idx])
        inside_o = ((P[idx] >= np.array(ogrid.origin)) &
                    (P[idx] <= np.array(ogrid.origin)
                     + np.array(ogrid.spacing) * (np.array(ogrid.shape) - 1))).all(axis=1)
        free.ravel()[idx[inside_o & (near < max(oclr, clr) + 0.5 * h)]] = False

    idx = np.nonzero(free.ravel())[0]
    reach = clr + 2 * h
    d_opt = structure.distance(P[idx], "opt", reach)
    d_base = structure.distance(P[idx], "base", reach)
    free_opt = np.zeros(shape, bool)
    free_base = np.zeros(shape, bool)
    free_opt.ravel()[idx[d_opt >= clr + 0.5 * h]] = True
    free_base.ravel()[idx[d_base >= clr + 0.5 * h]] = True

    layers = int(math.ceil(vf.reach / h))
    lab, level, ncell = _grow_cells(body0, free_opt | body0, layers)
    lab_b, level_b, _ = _grow_cells(body0, free_base | body0, layers)

    # keep the clearance between different cells of the growth
    if ncell > 1:
        gap = max(clr, h)
        for k in range(1, ncell + 1):
            other = (lab > 0) & (lab != k)
            if not other.any():
                continue
            near = ndimage.distance_transform_edt(~other) * h < gap
            lab[(lab == k) & (level > 0) & near] = 0
    level[lab == 0] = 0
    return {"item": item, "grid": grid, "lab": lab, "level": level, "cells": ncell,
            "clearance": clr, "body0": body0, "layers": layers,
            "free_opt": free_opt, "free_base": free_base,
            "reach_base": (lab_b > 0), "phi": phi}


def _curves(ex: dict) -> list[dict]:
    """Per cell: volume and first moment against the number of layers kept."""
    grid, lab, level = ex["grid"], ex["lab"], ex["level"]
    dV = grid.cell_volume
    X, Y, Z = (np.broadcast_to(a, grid.shape) for a in grid.coords())
    cap = ex["item"].max_expansion
    # voxel volumes are scaled so that the unexpanded body equals its stage-2 volume
    v0 = float(((lab > 0) & (level == 0)).sum() * dV)
    scale = ex["item"].target_volume / v0 if v0 > 0 else 1.0
    dV *= scale
    out = []
    for k in range(1, ex["cells"] + 1):
        m = lab == k
        lv = level[m]
        n = int(lv.max()) + 1 if lv.size else 1
        vol = np.bincount(lv, minlength=n).astype(float) * dV
        mom = np.stack([np.bincount(lv, weights=c[m], minlength=n) * dV for c in (X, Y, Z)],
                       axis=1)
        V, M = np.cumsum(vol), np.cumsum(mom, axis=0)
        ok = np.nonzero(V <= cap * V[0] * (1 + 1e-9))[0]
        top = int(ok.max()) if len(ok) else 0
        out.append({"V": V[:top + 1], "M": M[:top + 1], "max_level": top,
                    "available": float(V[-1])})
    return out


# ---- CG-constrained choice of layers ---------------------------------------------------
def _cg_states(cfg, frame_report: dict, optimized: dict | None) -> list[dict]:
    """Stage-3 mass states with the optimised frame swapped in for the baseline frame."""
    base_m = frame_report["geometry"]["mass"]
    base_c = np.array(frame_report["geometry"]["cg"])
    states = []
    for s in frame_report["cg"]["states"]:
        m, mc = s["mass"], s["mass"] * np.array(s["cg"])
        if optimized is not None:
            om, oc = optimized["geometry"]["mass"], np.array(optimized["geometry"]["cg"])
            mc = mc - base_m * base_c + om * oc
            m = m - base_m + om
        states.append({"fill": s["fill"], "constrained": s["constrained"], "mass": m, "moment": mc})
    return states


def _evaluate(levels, cells, states, target, tol):
    """Total added volume, and per state the CG and its violation of the box."""
    dV = 0.0
    out = []
    add = []
    for (item, cur), L in zip(cells, levels):
        v = cur["V"][L] - cur["V"][0]
        dV += v
        add.append((item, v, cur["M"][L] - cur["M"][0]))
    worst = 0.0
    for s in states:
        m, mc = s["mass"], s["moment"].copy()
        for item, v, mom in add:
            rho = item.content_mass(s["fill"]) / item.target_volume
            m += rho * v
            mc += rho * mom
        cg = mc / m
        err = cg - target
        viol = float(np.max(np.abs(err) / tol))
        if s["constrained"]:
            worst = max(worst, viol)
        out.append({"fill": s["fill"], "constrained": s["constrained"], "mass": float(m),
                    "cg": cg.tolist(), "cg_error": err.tolist(),
                    "within_tolerance": bool(viol <= 1.0)})
    return dV, worst, out


def _choose_levels(cfg, cells, states) -> tuple[list[int], dict]:
    from scipy.optimize import differential_evolution
    target, tol = np.asarray(cfg.cg.cg_target), np.asarray(cfg.cg.tolerance)
    limit = cfg.void_fill.cg_margin
    top = [c["max_level"] for _, c in cells]
    full = _evaluate(top, cells, states, target, tol)
    zero = _evaluate([0] * len(cells), cells, states, target, tol)
    info = {"evaluations": 2, "method": "all cells at their cap"}
    if full[1] <= max(limit, zero[1]) or sum(top) == 0:
        return top, info
    vmax = max(full[0], 1e-12)
    floor = max(limit, zero[1])                     # cannot do better than not expanding

    def cost(x):
        lv = [int(round(v)) for v in x]
        dV, worst, _ = _evaluate(lv, cells, states, target, tol)
        return -dV / vmax + 50.0 * max(worst - floor, 0.0)

    res = differential_evolution(cost, [(0, t) for t in top], seed=cfg.seed, maxiter=200,
                                 popsize=20, tol=1e-8, polish=False, init="sobol",
                                 updating="immediate")
    lv = [int(round(v)) for v in res.x]
    # greedy clean-up: add layers while the CG allows it
    improved = True
    while improved:
        improved = False
        for k in range(len(lv)):
            if lv[k] < top[k]:
                trial = lv.copy()
                trial[k] += 1
                if _evaluate(trial, cells, states, target, tol)[1] <= floor:
                    lv, improved = trial, True
    info = {"evaluations": int(res.nfev), "method": "differential evolution + greedy fill"}
    if _evaluate(lv, cells, states, target, tol)[1] > floor:
        lv = [0] * len(cells)
        info["method"] = "no feasible expansion"
    return lv, info


# ---- solids -----------------------------------------------------------------------------
def _smooth_field(mask: np.ndarray, h: float) -> np.ndarray:
    sdf = (ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)) * h
    return ndimage.gaussian_filter(sdf, 0.7) + 0.25 * h


def _faceted_solid(V: np.ndarray, F: np.ndarray):
    """Closed triangle mesh (metres) -> OpenCascade solid(s) with one planar face per triangle."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeShapeOnMesh, BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_Sewing)
    from OCP.gp import gp_Pnt
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    tri = Poly_Triangulation(len(V), len(F), False)
    for i, p in enumerate(V * nf.MM):
        tri.SetNode(i + 1, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    for i, f in enumerate(F + 1):
        tri.SetTriangle(i + 1, Poly_Triangle(int(f[0]), int(f[1]), int(f[2])))
    mk = BRepBuilderAPI_MakeShapeOnMesh(tri)
    mk.Build()
    sew = BRepBuilderAPI_Sewing(1e-4)
    sew.Add(mk.Shape())
    sew.Perform()
    solids = []
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    while ex.More():
        solid = BRepBuilderAPI_MakeSolid(nf._static(TopoDS, "Shell")(ex.Current())).Solid()
        if nf._props(solid)["volume"] < 0:
            solid = nf._static(TopoDS, "Solid")(solid.Reversed())
        solids.append(solid)
        ex.Next()
    return solids


def _closed(shape) -> dict:
    """Validity and open edges of every solid (degenerate edges of spheres do not count)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    solids = nf._solids(shape)
    free = 0
    for sol in solids:
        m = nf._ancestor_map()
        nf._static(TopExp, "MapShapesAndAncestors")(sol, TopAbs_EDGE, TopAbs_FACE, m)
        for i in range(1, m.Extent() + 1):
            edge = nf._static(TopoDS, "Edge")(m.FindKey(i))
            if nf._static(BRep_Tool, "Degenerated")(edge):
                continue
            if m.FindFromIndex(i).Extent() < 2 and not \
                    nf._static(BRep_Tool, "IsClosed")(edge, nf._static(TopoDS, "Face")(
                        m.FindFromIndex(i).First())):
                free += 1
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    return {"solids": len(solids), "valid": valid, "free_edges": free,
            "watertight": valid and free == 0 and len(solids) > 0}


def _rigid_solid(env, centre):
    """Exact solid of a rigid envelope."""
    c = np.asarray(centre, float)
    if env.shape == "box":
        half = np.asarray(env.size) / 2
        return nf._box(c - half, c + half)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    a = "xyz".index(env.axis)
    r = env.diameter / 2
    if env.end_caps != "hemispherical":
        base = c.copy()
        base[a] -= env.length / 2
        return nf._cylinder(base, a, r, env.length)
    straight = env.length - env.diameter
    parts = []
    base = c.copy()
    base[a] -= straight / 2
    if straight > 1e-9:
        parts.append(nf._cylinder(base, a, r, straight))
    for sgn in (-1, 1):
        q = c.copy()
        q[a] += sgn * straight / 2
        parts.append(BRepPrimAPI_MakeSphere(nf._pnt(q), r * nf.MM).Shape())
    return nf._unify(nf._bool("fuse", parts[0], parts[1:])) if len(parts) > 1 else parts[0]


def _mesh_of(grid: VoxelGrid, mask: np.ndarray, coarse: int = 1):
    fld = _smooth_field(mask, grid.spacing[0])
    if coarse > 1:
        fld = fld[::coarse, ::coarse, ::coarse]
        grid = VoxelGrid(grid.origin, tuple(s * coarse for s in grid.spacing), fld.shape)
    fld[[0, -1], :, :] = np.maximum(fld[[0, -1], :, :], grid.spacing[0])
    fld[:, [0, -1], :] = np.maximum(fld[:, [0, -1], :], grid.spacing[0])
    fld[:, :, [0, -1]] = np.maximum(fld[:, :, [0, -1]], grid.spacing[0])
    return voxel.isosurface(grid, fld)


# ---- driver -----------------------------------------------------------------------------
def fill_voids(cfg: PipelineConfig, packing: PackingResult, frame: dict, fields: dict,
               optimized: dict | None = None, out_dir: str | Path | None = None) -> dict:
    """Expand the conformal subsystems. ``frame`` is the stage-3 result, ``fields`` the
    stage-5 densities, ``optimized`` the stage-5 reconstruction report (frame mass and CG)."""
    plan = frame["plan"]
    structure = Structure(cfg, plan, fields, frame.get("mount_shapes", []))
    expandable = [s for s in cfg.ordered_subsystems()
                  if not s.is_rigid and s.max_expansion > 1 and s.name in packing.psi]
    expansions, obstacles, warnings = [], [], []
    for item in expandable:
        ex = expand_item(cfg, packing, plan, structure, item, obstacles)
        if ex is None or ex["cells"] == 0:
            warnings.append(f"{item.name}: no stage-2 body found, not expanded")
            continue
        ex["curves"] = _curves(ex)
        expansions.append(ex)
        # later items stay clear of everything this one could take
        obstacles.append((ex["grid"], ex["lab"] > 0, ex["clearance"]))

    cells = [(ex["item"], cur) for ex in expansions for cur in ex["curves"]]
    states0 = _cg_states(cfg, frame["report"], optimized)
    target, tol = np.asarray(cfg.cg.cg_target), np.asarray(cfg.cg.tolerance)
    levels, solver = _choose_levels(cfg, cells, states0) if cells else ([], {"method": "none"})
    dV, worst, states = _evaluate(levels, cells, states0, target, tol) if cells else \
        (0.0, 0.0, _evaluate([], [], states0, target, tol)[2])
    before = _evaluate([0] * len(cells), cells, states0, target, tol)

    items, k = [], 0
    for ex in expansions:
        item, grid = ex["item"], ex["grid"]
        h, dv = grid.spacing[0], grid.cell_volume
        lv = levels[k:k + ex["cells"]]
        k += ex["cells"]
        keep = np.zeros(grid.shape, bool)
        cell_recs = []
        for c, (L, cur) in enumerate(zip(lv, ex["curves"]), start=1):
            keep |= (ex["lab"] == c) & (ex["level"] <= L)
            cell_recs.append({
                "cell": c, "layers": int(L), "layers_available": int(cur["max_level"]),
                "volume_before": float(cur["V"][0]), "volume_after": float(cur["V"][L]),
                "centroid_after": (cur["M"][L] / cur["V"][L]).tolist(),
                "free_volume_reachable": cur["available"]})
        ex["keep"] = keep
        grown = keep & ~ex["body0"]
        opened = ex["free_opt"] & ~ex["free_base"]
        v0 = float(sum(c["volume_before"] for c in cell_recs))
        v1 = float(sum(c["volume_after"] for c in cell_recs))
        idx = np.argwhere(grown)
        Pg = np.array(grid.origin) + idx * h
        gap = float(structure.distance(Pg, "opt", 1.0).min()) if len(Pg) else None
        items.append({
            "name": item.name, "kind": item.kind, "cells": cell_recs,
            "voxel": h, "clearance": ex["clearance"], "max_expansion": item.max_expansion,
            "volume_before": v0, "volume_after": v1,
            "expansion": 1.0 + (v1 - v0) / v0 if v0 > 0 else 1.0,
            "content_mass_gain_full": float(item.content_mass(1.0) / item.target_volume
                                            * (v1 - v0)),
            "opened_void_volume": float(opened.sum() * dv),
            "growth_in_opened_voids": float((grown & ~ex["reach_base"]).sum() * dv),
            "growth_through_pockets": bool((grown & ~ex["reach_base"]).any()),
            "min_gap_to_structure": gap,
            "max_outside_wall_offset": float(max((ex["phi"][grown]).max()
                                                 + item.min_wall_clearance, 0.0))
            if grown.any() else 0.0,
            "ok": bool((gap is None or gap >= ex["clearance"])
                       and v1 <= item.max_expansion * v0 * (1 + 1e-6)),
        })

    limit = max(cfg.void_fill.cg_margin, before[1])
    cg_ok = worst <= 1.0
    if before[1] > 1.0:
        warnings.append("CG is outside the tolerance box with the optimised frame before any "
                        "expansion; expansion was limited to what does not worsen it")
    total0 = sum(i["volume_before"] for i in items)
    total1 = sum(i["volume_after"] for i in items)
    report = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(), "units": "SI (STEP file in millimetres)",
        "frame": "x aft, y starboard, z up",
        "ok": bool(cg_ok and all(i["ok"] for i in items)),
        "expanded_subsystems": [i["name"] for i in items if i["volume_after"] > i["volume_before"]],
        "web_material_removed": structure.removed_volume,
        "volume_before": total0, "volume_after": total1,
        "volume_gain": total1 - total0,
        "volume_gain_fraction": (total1 - total0) / total0 if total0 > 0 else 0.0,
        "frame_mass": {"baseline": frame["report"]["geometry"]["mass"],
                       "optimised": optimized["geometry"]["mass"] if optimized else None},
        "cg": {"target": target.tolist(), "tolerance": tol.tolist(),
               "margin_used": limit, "ok": bool(cg_ok), "worst_fraction_of_tolerance": worst,
               "states_before": before[2], "states": states, "solver": solver},
        "subsystems": items,
        "notes": [
            "added contents are taken as evenly filled; dry mass is unchanged",
            "volumes are scaled so that the unexpanded body equals its stage-2 volume",
        ],
        "warnings": warnings,
    }
    result = {"report": report, "expansions": expansions}
    if out_dir is not None:
        result["shape"] = _export(cfg, packing, expansions, report, Path(out_dir))
    return result


def _export(cfg, packing: PackingResult, expansions: list, report: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    solids, files, step_items = [], {}, []
    done = set()
    for ex in expansions:
        name = ex["item"].name
        done.add(name)
        mesh = _mesh_of(ex["grid"], ex["keep"])
        if mesh is not None:
            voxel.write_stl(out / f"{name}_expanded.stl", *mesh, name)
            files[name] = f"{name}_expanded.stl"
        coarse = _mesh_of(ex["grid"], ex["keep"], cfg.void_fill.step_decimation)
        if coarse is not None:
            s = _faceted_solid(*coarse)
            solids += s
            step_items.append({"name": name, "representation": "faceted", "solids": len(s),
                               "triangles": int(len(coarse[1]))})
    for sub in packing.report["subsystems"]:
        name = sub["name"]
        if name in done:
            continue
        item = cfg.subsystem(name)
        if "position" in sub:
            solids.append(_rigid_solid(item.envelope, sub["position"]))
            step_items.append({"name": name, "representation": "exact", "solids": 1})
        elif name in packing.psi:
            g = packing.grid
            mesh = voxel.isosurface(g, packing.psi[name].astype(float))
            if mesh is not None:
                s = _faceted_solid(*mesh)
                solids += s
                step_items.append({"name": name, "representation": "faceted",
                                   "solids": len(s), "triangles": int(len(mesh[1]))})
    shape = nf._compound(solids)
    nf.write_step(shape, out / "expanded_systems.step")
    wt = _closed(shape)
    report["step"] = {"file": "expanded_systems.step", "items": step_items, **wt}
    report["ok"] = bool(report["ok"] and wt["watertight"])
    report["files"] = {"step": "expanded_systems.step", "report": "void_fill_report.json",
                       "meshes": files}
    try:
        _preview(expansions, report, out / "expanded_systems.png")
        report["files"]["preview"] = "expanded_systems.png"
    except ImportError:
        pass
    (out / "void_fill_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return shape


def _preview(expansions: list, report: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not expansions:
        return
    fig, axes = plt.subplots(len(expansions), 1, figsize=(12, 6 * len(expansions)),
                             squeeze=False)
    for ax, ex in zip(axes[:, 0], expansions):
        g = ex["grid"]
        before = ex["body0"].any(axis=2)
        after = ex["keep"].any(axis=2)
        blocked = ~(ex["free_opt"] | ex["body0"]).any(axis=2)
        img = np.zeros(before.shape + (3,)) + 1.0
        img[blocked] = (0.82, 0.82, 0.82)
        img[after] = (0.95, 0.55, 0.15)
        img[before] = (0.20, 0.45, 0.75)
        ext = [g.origin[1], g.origin[1] + g.spacing[1] * g.shape[1],
               g.origin[0] + g.spacing[0] * g.shape[0], g.origin[0]]
        ax.imshow(img, extent=ext, interpolation="nearest")
        rec = next(i for i in report["subsystems"] if i["name"] == ex["item"].name)
        ax.set_title(f"{rec['name']}: {1e3 * rec['volume_before']:.1f} -> "
                     f"{1e3 * rec['volume_after']:.1f} litres (x{rec['expansion']:.3f}); "
                     "blue: stage 2, orange: expansion, grey: no free space at any height")
        ax.set_xlabel("y [m]")
        ax.set_ylabel("x [m]")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    import argparse
    from ..reconstruct.brep import prepare_optimized
    ap = argparse.ArgumentParser(description="Post-optimisation void filling (stage 6)")
    ap.add_argument("config")
    ap.add_argument("--out", default="void_fill_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    ctx = prepare_optimized(cfg, Path(a.config).parent, a.out, verbose=True)
    rep = fill_voids(cfg, ctx["packing"], ctx["frame"], ctx["fields"], ctx["optimized"],
                     out_dir=a.out)["report"]
    print(f"{'ok' if rep['ok'] else 'CHECK FAILED'}: contained volume "
          f"{1e3 * rep['volume_before']:.1f} -> {1e3 * rep['volume_after']:.1f} litres "
          f"(+{100 * rep['volume_gain_fraction']:.1f}%), CG at "
          f"{100 * rep['cg']['worst_fraction_of_tolerance']:.0f}% of the tolerance box; "
          f"output in {a.out}")
    for i in rep["subsystems"]:
        print(f"  {i['name']:<16} x{i['expansion']:.3f}  opened voids "
              f"{1e3 * i['opened_void_volume']:.2f} l, growth in them "
              f"{1e3 * i['growth_in_opened_voids']:.2f} l, gap to struts "
              f"{i['min_gap_to_structure']}")
    for w in rep["warnings"]:
        print("  warning:", w)
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
