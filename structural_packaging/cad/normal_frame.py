"""Stage 3b: baseline normal rib/spar frame as BREP, with subsystem mounts.

Plates come from the slicer as polygons with holes and are extruded to their
thickness.  Mounts are added where subsystems meet the structure:

* cradle     saddle under a rigid tank or a duct, on every plate its axis crosses
* hardpoint  two rails between neighbouring plates with four drilled bosses,
             under every other rigid box
* clevis     two lug plates with a pin bore and a root bar to the nearest plate,
             at the end of every actuator

Everything is fused into watertight solids and written to
``baseline_ribs_spars.step`` (millimetres, body frame).  The verification JSON
repeats the CG check with the real frame mass and checks clearances and
containment on the finished solid.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..geometry import voxel
from ..packaging.conformal_packer import PackingResult, _is_path_duct, pack
from ..schemas import PipelineConfig
from ..schemas.subsystems import Actuator, BoxEnvelope
from ..slicer.cartesian_slice import Keepout, Plate, SlicePlan, _trace, slice_structure

MM = 1000.0
FORMAT = "nurbs-cad.packaging-verification"
VERSION = 1


def _static(cls, name):
    # OCP spells static methods "Name_s" up to 7.8 and "Name" from 7.9 on
    return getattr(cls, name + "_s", None) or getattr(cls, name)


def _shape_list():
    try:                                      # OCP up to 7.8
        from OCP.TopTools import TopTools_ListOfShape as L
    except ImportError:                       # OCP 7.9+ / 8
        from OCP.collections import List_TopoDS_Shape as L
    return L()


def _ancestor_map():
    try:
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape as M
    except ImportError:
        from OCP.collections import (
            IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as M)
    return M()


# ---- OCC helpers (model units: millimetres) -----------------------------------
def _pnt(p):
    from OCP.gp import gp_Pnt
    return gp_Pnt(float(p[0]) * MM, float(p[1]) * MM, float(p[2]) * MM)


def _wire(pts3d):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    mk = BRepBuilderAPI_MakePolygon()
    for p in pts3d:
        mk.Add(_pnt(p))
    mk.Close()
    return mk.Wire()


def _prism(plate: Plate, outer, holes, width: float):
    """Extrude an in-plane polygon with holes symmetrically about the plate plane."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    mf = BRepBuilderAPI_MakeFace(_wire(plate.to3d(outer, -width / 2)), True)
    for h in holes:
        mf.Add(_wire(plate.to3d(h, -width / 2)))
    vec = [0.0, 0.0, 0.0]
    vec[plate.axis] = width * MM
    return BRepPrimAPI_MakePrism(mf.Face(), gp_Vec(*vec)).Shape()


def _box(lo, hi):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    return BRepPrimAPI_MakeBox(_pnt(np.minimum(lo, hi)), _pnt(np.maximum(lo, hi))).Shape()


def _cylinder(base, axis: int, radius: float, height: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir
    d = [0.0, 0.0, 0.0]
    d[axis] = 1.0
    return BRepPrimAPI_MakeCylinder(gp_Ax2(_pnt(base), gp_Dir(*d)), radius * MM,
                                    height * MM).Shape()


def _bool(op: str, a, tools: list):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    la, lt = _shape_list(), _shape_list()
    la.Append(a)
    for t in tools:
        lt.Append(t)
    algo = BRepAlgoAPI_Fuse() if op == "fuse" else BRepAlgoAPI_Cut()
    algo.SetArguments(la)
    algo.SetTools(lt)
    algo.SetFuzzyValue(1e-4)
    algo.SetRunParallel(False)
    algo.Build()
    if not algo.IsDone():
        raise RuntimeError(f"boolean {op} failed")
    return algo.Shape()


def _unify(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()


def _solids(shape) -> list:
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    out, ex = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _compound(shapes: list):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def _props(shape) -> dict:
    """Volume (m^3), centroid (m) and unit-density inertia about the centroid (m^5)."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    _static(BRepGProp, "VolumeProperties")(shape, g)
    c = g.CentreOfMass()
    m = g.MatrixOfInertia()
    inertia = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]) / MM**5
    return {"volume": g.Mass() / MM**3, "centroid": np.array([c.X(), c.Y(), c.Z()]) / MM,
            "inertia": inertia}


def _watertight(shape) -> dict:
    """Validity, and free (single-face) edges, of every solid."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    solids = _solids(shape)
    free = 0
    for s in solids:
        m = _ancestor_map()
        _static(TopExp, "MapShapesAndAncestors")(s, TopAbs_EDGE, TopAbs_FACE, m)
        free += sum(1 for i in range(1, m.Extent() + 1) if m.FindFromIndex(i).Extent() < 2)
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    return {"solids": len(solids), "valid": valid, "free_edges": free,
            "watertight": valid and free == 0 and len(solids) > 0}


def _tessellate(shape, deflection: float = 0.5):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, False)
    vs, fs, n = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        loc = TopLoc_Location()
        tri = _static(BRep_Tool, "Triangulation")(_static(TopoDS, "Face")(ex.Current()), loc)
        if tri is not None:
            tr = loc.Transformation()
            vs.append(np.array([tri.Node(i + 1).Transformed(tr).Coord()
                                for i in range(tri.NbNodes())]))
            fs.append(np.array([tri.Triangle(i + 1).Get()
                                for i in range(tri.NbTriangles())]) - 1 + n)
            n += len(vs[-1])
        ex.Next()
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(vs) / MM, np.vstack(fs)


def write_step(shape, path: str | Path) -> None:
    import os
    import sys
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    _static(Interface_Static, "SetCVal")("write.step.unit", "MM")
    w = STEPControl_Writer()
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)                              # the writer prints transfer statistics
    try:
        w.Transfer(shape, STEPControl_AsIs)
        status = w.Write(str(path))
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)
    if int(status) != 1:
        raise RuntimeError(f"could not write {path}")


# ---- mounts ---------------------------------------------------------------------
def _long_axis(ko: Keepout) -> int:
    item = ko.item
    if _is_path_duct(item):
        d = np.abs(np.subtract(item.outlet, item.inlet))
        return int(np.argmax(d[:2]))
    env = item.envelope
    if isinstance(env, BoxEnvelope):
        return int(np.argmax(env.size[:2]))
    return {"x": 0, "y": 1, "z": 2}[env.axis]


def _cradles(cfg, plan: SlicePlan) -> tuple[list, list]:
    """Saddles in the plates a tank or duct passes through."""
    st = cfg.slicing
    shapes, owners, records = [], [], []
    cosa = math.cos(math.radians(st.cradle_half_angle_deg))
    for ko in plan.keepouts:
        item = ko.item
        tank_like = (ko.kind == "rigid" and not isinstance(item.envelope, BoxEnvelope)) \
            or _is_path_duct(item)
        if not tank_like:
            continue
        axis = _long_axis(ko)
        if axis > 1:
            continue
        made = 0
        for plate in plan.family(axis):
            d = plate.dist.get(ko.name)
            if d is None or not (d <= 0).any():
                continue
            iu, iv = np.nonzero(d <= 0)
            cu, cv = plate.u[iu].mean(), plate.v[iv].mean()
            U, V = np.meshgrid(plate.u, plate.v, indexing="ij")
            r = np.hypot(U - cu, V - cv)
            reach = ko.clearance + plate.thickness / 2 + 2 * plan.resolution
            f = np.maximum.reduce([-d, d - reach, plate.phi, cosa * r - (cv - V)])
            for other in plan.keepouts:
                if other is not ko and other.name in plate.dist:
                    f = np.maximum(f, other.clearance - plate.dist[other.name])
            # the saddle must reach plate material to be carried
            touch = (f <= 0) & (plate.material <= plan.resolution)
            if not touch.any():
                continue
            for outer, holes in _trace(f, plate.u, plate.v, 0.3 * plan.resolution,
                                       (0.5 * st.cradle_width) ** 2):
                shapes.append(_prism(plate, outer, holes, st.cradle_width))
                owners.append(ko.name)
                made += 1
                records.append({"type": "cradle", "subsystem": ko.name, "plate": plate.id,
                                "position": plate.to3d(np.array([[cu, cv]]))[0].tolist(),
                                "attached": True})
        if made == 0:
            records.append({"type": "cradle", "subsystem": ko.name, "attached": False,
                            "reason": "no plate with material crosses the body"})
    return shapes, owners, records


def _free_path(plan: SlicePlan, packing: PackingResult, own: Keepout, pts: np.ndarray) -> bool:
    """Points are inside the inner mould line and clear of every other subsystem."""
    if (packing.grid.sample(packing.phi_inner.astype(float), pts) > 0).any():
        return False
    for ko in plan.keepouts:
        if ko is not own and (ko.distance(pts) < ko.item.min_wall_clearance).any():
            return False
    return True


def _plate_hit(plate: Plate, p: np.ndarray, margin: float) -> bool:
    return plate.has_material(p[plate.iu], p[2], margin)


def _bracket(plan: SlicePlan, axis: int, lo: float, hi: float):
    """Nearest plates of one family below ``lo`` and above ``hi``."""
    fam = sorted(plan.family(axis), key=lambda p: p.station)
    below = [p for p in fam if p.station <= lo]
    above = [p for p in fam if p.station >= hi]
    return (below[-1] if below else None), (above[0] if above else None)


def _hardpoints(cfg, plan: SlicePlan, packing: PackingResult) -> tuple[list, list]:
    """Rails between two plates with four drilled bosses, under each rigid box."""
    st = cfg.slicing
    shapes, owners, records = [], [], []
    for ko in plan.keepouts:
        item = ko.item
        if ko.kind != "rigid" or isinstance(item, Actuator) \
                or not isinstance(item.envelope, BoxEnvelope):
            continue
        c, h = ko.centre, ko.shape.half
        standoff = max(item.min_wall_clearance, 0.002)
        z_top = c[2] - h[2] - standoff
        z_mid = z_top - st.rail_height / 2
        done = False
        for axis in sorted((0, 1), key=lambda a: -h[a]):       # rails along the long side
            other = 1 - axis
            p0, p1 = _bracket(plan, axis, c[axis] - h[axis], c[axis] + h[axis])
            if p0 is None or p1 is None:
                continue
            rails = []
            for s in (-1.0, 1.0):
                q = c.copy()
                q[other] += s * 0.6 * h[other]
                q[2] = z_mid
                n = max(3, int((p1.station - p0.station) / plan.resolution))
                pts = np.repeat(q[None], n, axis=0)
                pts[:, axis] = np.linspace(p0.station, p1.station, n)
                ok = (_plate_hit(p0, q, st.rail_height / 2)
                      and _plate_hit(p1, q, st.rail_height / 2)
                      and _free_path(plan, packing, ko, pts))
                rails.append((q, ok))
            if not all(ok for _, ok in rails):
                continue
            points, lines = [], []
            for q, _ in rails:
                a, b = q.copy(), q.copy()
                a[axis], b[axis] = p0.station, p1.station
                lines.append([a.tolist(), b.tolist()])
                lo, hi = q.copy(), q.copy()
                lo[axis], hi[axis] = p0.station - p0.thickness / 2, p1.station + p1.thickness / 2
                lo[other] -= st.rail_width / 2
                hi[other] += st.rail_width / 2
                lo[2], hi[2] = z_top - st.rail_height, z_top
                part = _box(lo, hi)
                bosses, holes = [], []
                for s in (-1.0, 1.0):
                    b = q.copy()
                    b[axis] = c[axis] + s * 0.7 * h[axis]
                    b[2] = z_top
                    bosses.append(_cylinder(b, 2, 0.8 * st.rail_width, standoff))
                    b2 = b.copy()
                    b2[2] = z_top - st.rail_height - 1e-3
                    holes.append(_cylinder(b2, 2, st.fastener_diameter / 2,
                                           st.rail_height + standoff + 2e-3))
                    points.append([b[0], b[1], z_top + standoff])
                shapes.append(_bool("cut", _bool("fuse", part, bosses), holes))
                owners.append(ko.name)
            records.append({"type": "hardpoint", "subsystem": ko.name,
                            "plates": [p0.id, p1.id], "rail_axis": "xy"[axis],
                            "points": points, "rails": lines,
                            "fastener_diameter": st.fastener_diameter,
                            "attached": True})
            done = True
            break
        if not done:
            records.append({"type": "hardpoint", "subsystem": ko.name, "attached": False,
                            "reason": "no clear rail path between two plates"})
    return shapes, owners, records


def _clevises(cfg, plan: SlicePlan, packing: PackingResult) -> tuple[list, list]:
    """Clevis (two lugs, pin bore, root bar to the nearest plate) for each actuator."""
    st = cfg.slicing
    shapes, owners, records = [], [], []
    for ko in plan.keepouts:
        item = ko.item
        if not isinstance(item, Actuator) or ko.kind != "rigid":
            continue
        c, h = ko.centre, ko.shape.half
        axis = int(np.argmax(h[:2]))
        side = 1 - axis
        # react at the end away from the control-surface anchor
        sign = -1.0
        if item.anchor is not None and item.anchor[axis] < c[axis]:
            sign = 1.0
        gap = max(item.min_wall_clearance, 0.001)
        tl = st.lug_thickness
        R = max(1.25 * h[2], 0.008)
        pin = c.copy()
        pin[axis] += sign * h[axis]
        done = False
        for direction in (sign, -sign):
            pin_d = c.copy()
            pin_d[axis] += direction * h[axis]
            lo_s, hi_s = pin_d[axis], pin_d[axis]
            p0, p1 = _bracket(plan, axis, lo_s - R - gap, hi_s + R + gap)
            target = p1 if direction > 0 else p0
            if target is None:
                continue
            q = pin_d.copy()
            n = max(3, int(abs(target.station - q[axis]) / plan.resolution))
            pts = np.repeat(q[None], n, axis=0)
            pts[:, axis] = np.linspace(q[axis] + direction * (R + gap), target.station, n)
            if not (_plate_hit(target, q, R * 0.5) and _free_path(plan, packing, ko, pts)):
                continue
            half_w = h[side] + gap + tl
            # root bar from behind the lugs to the plate
            lo, hi = q.copy(), q.copy()
            a0 = q[axis] + direction * (R + gap)
            a1 = target.station + direction * target.thickness / 2
            lo[axis], hi[axis] = min(a0, a1), max(a0, a1)
            lo[side], hi[side] = q[side] - half_w, q[side] + half_w
            lo[2], hi[2] = q[2] - R, q[2] + R
            parts = [_box(lo, hi)]
            for s in (-1.0, 1.0):
                base = q.copy()
                base[side] += s * (h[side] + gap) + (0.0 if s > 0 else -tl)
                parts.append(_cylinder(base, side, R, tl))
                lo, hi = q.copy(), q.copy()
                lo[axis], hi[axis] = sorted((q[axis], a0 + direction * 1e-4))
                lo[side], hi[side] = base[side], base[side] + tl
                lo[2], hi[2] = q[2] - R, q[2] + R
                parts.append(_box(lo, hi))
            bore = q.copy()
            bore[side] -= half_w + 1e-3
            body = _bool("fuse", parts[0], parts[1:])
            shapes.append(_bool("cut", body, [_cylinder(bore, side, 0.4 * R,
                                                        2 * half_w + 2e-3)]))
            owners.append(ko.name)
            root_end = q.copy()
            root_end[axis] = target.station
            records.append({"type": "clevis", "subsystem": ko.name, "plate": target.id,
                            "pin": q.tolist(), "root_line": [q.tolist(), root_end.tolist()], "pin_axis": "xy"[side], "pin_diameter": 0.8 * R,
                            "lug_radius": R, "attached": True})
            done = True
            break
        if not done:
            records.append({"type": "clevis", "subsystem": ko.name, "attached": False,
                            "reason": "no clear path from the actuator end to a plate"})
    return shapes, owners, records


# ---- assembly and verification ------------------------------------------------
def _combine(parts: list[tuple[float, np.ndarray, np.ndarray]]):
    """Sum (mass, cg, inertia about own cg) terms; negative mass removes a term."""
    m = sum(p[0] for p in parts)
    cg = sum(p[0] * np.asarray(p[1]) for p in parts) / m
    inertia = np.zeros((3, 3))
    for mass, c, I in parts:
        d = np.asarray(c) - cg
        inertia += np.asarray(I) + mass * (d @ d * np.eye(3) - np.outer(d, d))
    return m, cg, inertia


def _surface_points(shape, step: float) -> np.ndarray:
    V, F = _tessellate(shape)
    if len(F) == 0:
        return V
    pts, _ = voxel._surface_samples(V, F, step)
    return pts


def build_frame(cfg: PipelineConfig, packing: PackingResult, plan: SlicePlan | None = None,
                base_dir=None, out_dir: str | Path | None = None) -> dict:
    """Build the baseline frame, verify it, and export STEP + JSON when ``out_dir`` is set."""
    plan = plan or slice_structure(cfg, packing, base_dir)
    st = cfg.slicing
    plate_shapes = [_prism(pl, pc.outer, pc.holes, pl.thickness)
                    for pl in plan.plates for pc in pl.pieces]
    if not plate_shapes:
        raise ValueError("no rib or spar plate has material; check grid spacing and clearances")
    cradles, own_c, rec_c = _cradles(cfg, plan)
    hard, own_h, rec_h = _hardpoints(cfg, plan, packing)
    clev, own_l, rec_l = _clevises(cfg, plan, packing)
    mounts = cradles + hard + clev
    mount_owner = own_c + own_h + own_l
    mount_type = ["cradle"] * len(cradles) + ["hardpoint"] * len(hard) + ["clevis"] * len(clev)

    fused = False
    plates_only = _compound(plate_shapes)
    assembly = _compound(plate_shapes + mounts)
    if st.fuse:
        try:
            plates_only = _unify(_bool("fuse", plate_shapes[0], plate_shapes[1:])) \
                if len(plate_shapes) > 1 else plate_shapes[0]
            assembly = _unify(_bool("fuse", plates_only, mounts)) if mounts else plates_only
            fused = True
        except Exception:                               # keep the unfused compound
            plates_only = _compound(plate_shapes)
            assembly = _compound(plate_shapes + mounts)

    rho = cfg.material.density
    pr = _props(assembly)
    frame = (rho * pr["volume"], pr["centroid"], rho * pr["inertia"])
    wt = _watertight(assembly)
    solids = _solids(assembly)
    vols = sorted((_props(s)["volume"] for s in solids), reverse=True)

    # ---- clearance and containment on the finished geometry
    tol = plan.resolution
    P = _surface_points(plates_only, 0.02)
    clearances = []
    for ko in plan.keepouts:
        gap = float(ko.distance(P).min()) if len(P) else math.inf
        clearances.append({"subsystem": ko.name, "required": ko.clearance, "gap": gap,
                           "ok": gap >= ko.clearance - tol})
    # exact distance of the plates to the outer mould line: at least the skin thickness
    depth = -voxel.points_sdf(plan.meshes, P, 4 * plan.resolution) if len(P) else np.ones(1)
    skin = cfg.grid.skin_thickness
    containment = {"skin_thickness": skin, "min_depth_below_oml": float(depth.min()),
                   "max_outside_inner_mould_line": float(max(skin - depth.min(), 0.0)),
                   "ok": bool(depth.min() >= skin - 0.25 * plan.resolution)}
    mount_checks = []
    for shape, owner, kind in zip(mounts, mount_owner, mount_type):
        Pm = _surface_points(shape, 0.01)
        for ko in plan.keepouts:
            gap = float(ko.distance(Pm).min())
            # a mount touches its own subsystem and keeps the wall clearance to the others
            limit = -tol if ko.name == owner else ko.item.min_wall_clearance - tol
            if gap < limit:
                mount_checks.append({"mount_type": kind, "subsystem": owner, "near": ko.name,
                                     "gap": gap, "ok": False})
    mounts_ok = all(r["attached"] for r in rec_c + rec_h + rec_l) and not mount_checks

    # ---- CG with the real frame in place of the stage-2 web estimate
    target, tolv = np.asarray(cfg.cg.cg_target), np.asarray(cfg.cg.tolerance)
    est = packing.report.get("structure_estimate")
    states = []
    for s in packing.report["states"]:
        parts = [(s["mass"], np.array(s["cg"]), np.array(s["inertia_cg"])), frame]
        if est is not None:
            w = est["webs"]
            parts.append((-w["mass"], np.array(w["cg"]), -np.array(w["inertia_cg"])))
        m, cg, inertia = _combine(parts)
        err = cg - target
        states.append({"fill": s["fill"], "constrained": s["constrained"], "mass": m,
                       "cg": cg.tolist(), "cg_error": err.tolist(),
                       "inertia_cg": inertia.tolist(),
                       "within_tolerance": bool((np.abs(err) <= tolv).all()),
                       "stage2_cg": s["cg"], "cg_shift": (cg - np.array(s["cg"])).tolist()})
    cg_ok = all(s["within_tolerance"] for s in states if s["constrained"])

    warnings = []
    for pl in plan.plates:
        for r in pl.removed:
            warnings.append(f"{pl.id}: section removed, {r['reason']} "
                            f"(cut by {', '.join(r['cut_by'])})")
    for r in rec_c + rec_h + rec_l:
        if not r["attached"]:
            warnings.append(f"{r['type']} for {r['subsystem']}: {r['reason']}")
    if not fused and st.fuse:
        warnings.append("boolean fuse failed; exported as a compound of overlapping solids")
    if not cg_ok:
        warnings.append("CG leaves the tolerance box with the real frame mass; "
                        "rerun the packer or move a fixed mass")

    roles: dict[str, int] = {}
    for pl in plan.plates:
        for pc in pl.pieces:
            roles[pc.role] = roles.get(pc.role, 0) + 1
    report = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "packing_fingerprint": packing.report["config_fingerprint"],
        "units": "SI (STEP file in millimetres)", "frame": "x aft, y starboard, z up",
        "ok": bool(wt["watertight"] and cg_ok and containment["ok"] and mounts_ok
                   and all(c["ok"] for c in clearances)
                   and packing.report["checks"]["ok"]),
        "geometry": {**wt, "fused": fused, "solid_volumes": vols,
                     "volume": pr["volume"], "mass": frame[0], "cg": pr["centroid"].tolist(),
                     "inertia_cg": frame[2].tolist(), "material": cfg.material.name},
        "layout": {"rib_plane": cfg.grid.rib_plane.upper(),
                   "ribs": sum(1 for p in plan.plates if p.family == "rib" and p.pieces),
                   "spars": sum(1 for p in plan.plates if p.family == "spar" and p.pieces),
                   "piece_roles": roles},
        "cg": {"target": target.tolist(), "tolerance": tolv.tolist(), "ok": cg_ok,
               "frame_mass": frame[0],
               "stage2_web_estimate": est["webs"]["mass"] if est else None, "states": states},
        "clearances": {"resolution": tol, "structure_to_subsystems": clearances,
                       "mount_conflicts": mount_checks,
                       "packing": packing.report["checks"]},
        "containment": containment,
        "mounts": rec_c + rec_h + rec_l,
        "plates": [p.summary() for p in plan.plates],
        "warnings": warnings,
    }
    result = {"report": report, "shape": assembly, "plan": plan, "plates_shape": plates_only,
              "mount_shapes": mounts}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_step(assembly, out / "baseline_ribs_spars.step")
        report["files"] = {"step": "baseline_ribs_spars.step",
                           "verification": "packaging_verification.json"}
        try:
            _preview(result, packing, out / "baseline_ribs_spars.png")
            report["files"]["preview"] = "baseline_ribs_spars.png"
        except ImportError:
            pass
        (out / "packaging_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return result


def _preview(result: dict, packing: PackingResult, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    V, F = _tessellate(result["shape"])
    fig = plt.figure(figsize=(13, 8))
    ax = fig.add_subplot(111, projection="3d")
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    shade = 0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.55, 0.7]))
    base = np.array([0.56, 0.68, 0.80])
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(shade[:, None] * base, 0, 1),
                                         edgecolor="none"))
    cmap = plt.get_cmap("tab10")
    for i, (name, m) in enumerate(packing.meshes.items()):
        if m.get("body") is not None:
            v, f = m["body"]
            ax.add_collection3d(Poly3DCollection(v[f][::3], facecolor=cmap(i % 10), alpha=0.35,
                                                 edgecolor="none"))
    lo, hi = V.min(axis=0), V.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.7)
    ax.view_init(elev=32, azim=-125)
    ax.set_axis_off()
    rep = result["report"]
    ax.set_title(f"{rep['name']}: baseline ribs and spars, {rep['geometry']['mass']:.1f} kg, "
                 f"{rep['geometry']['solids']} solid(s)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Cartesian slicing and rib/spar frame (stage 3)")
    ap.add_argument("config")
    ap.add_argument("--packing", help="stage-2 output directory; the packer runs if omitted")
    ap.add_argument("--out", default="frame_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    base = Path(a.config).parent
    if a.packing and (Path(a.packing) / "packing_result.json").is_file():
        packing = PackingResult.load(a.packing)
        if packing.report["config_fingerprint"] != cfg.fingerprint():
            print("packing directory belongs to a different config; rerun the packer")
            return 1
    else:
        packing = pack(cfg, base_dir=base, out_dir=a.packing or a.out)
    rep = build_frame(cfg, packing, base_dir=base, out_dir=a.out)["report"]
    g = rep["geometry"]
    print(f"{'ok' if rep['ok'] else 'CHECK FAILED'}: {rep['layout']['ribs']} ribs, "
          f"{rep['layout']['spars']} spars, {g['solids']} solid(s), "
          f"watertight {g['watertight']}, {g['mass']:.2f} kg; output in {a.out}")
    for w in rep["warnings"]:
        print("  warning:", w)
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
