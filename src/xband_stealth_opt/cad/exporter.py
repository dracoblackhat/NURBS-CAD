"""Patches back to a sewn watertight B-Rep solid and STEP, plus G0/G1/G2 continuity checks."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.BRepTools import BRepTools
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.gp import gp_Dir, gp_Pnt, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Wire
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from .nurbs import CadModel, NurbsPatch, _count, _volume


def _build_face(p: NurbsPatch, tol: float):
    surf = p.to_occ()
    if p.natural or not p.wires:
        face = BRepBuilderAPI_MakeFace(surf, tol).Face()
    else:
        bb = BRep_Builder()
        face = TopoDS_Face()
        bb.MakeFace(face, surf, tol)
        for trims in p.wires:
            wire = TopoDS_Wire()
            bb.MakeWire(wire)
            for tc in trims:
                c2 = tc.to_occ()
                edge = BRepBuilderAPI_MakeEdge(c2, surf, c2.FirstParameter(), c2.LastParameter()).Edge()
                if tc.degenerated:
                    bb.Degenerated(edge, True)
                if tc.reversed:
                    edge.Reverse()
                bb.Add(wire, edge)
            bb.Add(face, wire)
        BRepLib.BuildCurves3d_s(face)
        fix = ShapeFix_Face(face)
        fix.Perform()
        face = fix.Face()
    if p.reversed:
        face.Reverse()
    return face


def build_shape(patches: Sequence[NurbsPatch], tol: float = 1e-6, make_solid: bool = True) -> TopoDS_Shape:
    """Rebuild a B-Rep from NURBS patches: faces -> sewn shell -> solid."""
    faces = [_build_face(p, tol) for p in patches]
    sew = BRepBuilderAPI_Sewing(max(tol * 100, 1e-5))
    for f in faces:
        sew.Add(f)
    sew.Perform()
    sewn = sew.SewedShape()

    if not make_solid:
        return sewn
    shells = []
    exp = TopExp_Explorer(sewn, TopAbs_SHELL)
    while exp.More():
        shells.append(TopoDS.Shell_s(exp.Current()))
        exp.Next()
    # closed single faces (e.g. a periodic fuselage skin) are not put in a shell by the sewing
    exp = TopExp_Explorer(sewn, TopAbs_FACE, TopAbs_SHELL)
    while exp.More():
        from OCP.TopoDS import TopoDS_Shell

        bb, sh = BRep_Builder(), TopoDS_Shell()
        bb.MakeShell(sh)
        bb.Add(sh, exp.Current())
        sh.Closed(True)
        shells.append(sh)
        exp.Next()
    ms = BRepBuilderAPI_MakeSolid()
    for sh in shells:
        ms.Add(sh)
    solid = ms.Solid()
    fix = ShapeFix_Solid(solid)
    fix.Perform()
    shape = fix.Shape()
    if _volume(shape) < 0:  # inside-out
        shape.Reverse()
    if len(shells) > 1 and not is_watertight(shape):
        # the shells are separate (possibly overlapping) bodies, not an outer
        # shell with voids: one solid per shell, gathered in a compound
        from OCP.TopoDS import TopoDS_Compound

        bb, comp = BRep_Builder(), TopoDS_Compound()
        bb.MakeCompound(comp)
        for sh in shells:
            fix = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(sh).Solid())
            fix.Perform()
            sd = fix.Shape()
            if _volume(sd) < 0:
                sd.Reverse()
            bb.Add(comp, sd)
        if is_watertight(comp):
            return comp
    return shape


def fuse_solids(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Boolean union of the solids of a compound into one solid. Returns the
    input unchanged when there is a single solid or the union is not a valid
    closed solid (the compound of closed solids is still watertight)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.TopAbs import TopAbs_SOLID

    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(exp.Current())
        exp.Next()
    if len(solids) < 2:
        return shape
    # a shell sewn from faces can come out inside-out (negative volume): turn it before the union
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    solids = [s.Reversed() if _volume(s) < 0 else s for s in solids]
    comp = TopoDS_Compound()
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    for s in solids:
        bb.Add(comp, s)
    shape = comp
    vols = [abs(_volume(s)) for s in solids]
    lo, hi = max(vols) * (1.0 - 1e-6), sum(vols) * (1.0 + 1e-6)

    def union(fuzzy: float):
        from OCP.TopTools import TopTools_ListOfShape

        out = solids[0]
        for s in solids[1:]:
            if fuzzy > 0:
                op = BRepAlgoAPI_Fuse()
                args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
                args.Append(out)
                tools.Append(s)
                op.SetArguments(args)
                op.SetTools(tools)
                op.SetFuzzyValue(fuzzy)
            else:
                op = BRepAlgoAPI_Fuse(out, s)
            op.Build()
            if not op.IsDone():
                return None
            out = op.Shape()
        # a union can be no smaller than its largest part and no larger than the sum of the parts;
        # OpenCascade sometimes returns a closed but wrong solid for near-tangent bodies
        if not is_watertight(out) or not lo <= _volume(out) <= hi:
            return None
        return out

    size = float(np.cbrt(sum(vols)))
    for fuzzy in (0.0, 1e-6 * size, 1e-4 * size):
        out = union(fuzzy)
        if out is not None:
            return out
    return shape


def export_step(
    model_or_patches,
    path: str,
    tol: float = 1e-6,
    schema: str = "AP214IS",
    require_watertight: bool = True,
    fuse: bool = True,
) -> TopoDS_Shape:
    """Write NURBS patches (or a CadModel) to a STEP file as a closed solid.

    ``schema``: "AP214IS" (default, widest compatibility incl. nTop) or
    "AP242DIS". Raises if the result is not watertight and
    ``require_watertight`` is set. With ``fuse`` overlapping closed bodies
    (fuselage, wing, tails built as separate shells) are united into one solid.
    """
    patches = model_or_patches.patches if isinstance(model_or_patches, CadModel) else model_or_patches
    bodies = getattr(model_or_patches, "bodies", None)
    if bodies is not None and len(set(bodies)) > 1 and len(bodies) == len(patches):
        # sew every closed body on its own: faces of different bodies that happen to touch
        # (a fin root on a wing surface) must not be stitched to each other
        from OCP.TopoDS import TopoDS_Compound

        bb, shape = BRep_Builder(), TopoDS_Compound()
        bb.MakeCompound(shape)
        for b in dict.fromkeys(bodies):
            bb.Add(shape, build_shape([p for p, q in zip(patches, bodies) if q == b], tol=tol))
    else:
        shape = build_shape(patches, tol=tol)
    if fuse:
        shape = fuse_solids(shape)
    if require_watertight and not is_watertight(shape):
        raise RuntimeError("Rebuilt shape is not watertight; check shared boundary control points")
    write_step_shape(shape, path, schema=schema)
    return shape


def write_step_shape(shape: TopoDS_Shape, path: str, schema: str = "AP214IS") -> None:
    """Write an already built B-Rep to a STEP file (mm)."""
    Interface_Static.SetCVal_s("write.step.schema", schema)
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(path) != IFSelect_RetDone:
        raise IOError(f"Failed to write {path}")




def is_watertight(shape: TopoDS_Shape) -> bool:
    """Valid B-Rep with every non-degenerate edge shared by exactly two face uses
    (seam edges count twice on their own face)."""
    if not BRepCheck_Analyzer(shape).IsValid():
        return False
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    for i in range(1, emap.Extent() + 1):
        e = TopoDS.Edge_s(emap.FindKey(i))
        if BRep_Tool.Degenerated_s(e):
            continue
        if emap.FindFromIndex(i).Size() != 2:
            return False
    return _count(shape, TopAbs_SOLID) >= 1 or _count(shape, TopAbs_SHELL) >= 1


def _surface_props(surf, u, v):
    pr = GeomLProp_SLProps(surf, u, v, 2, 1e-9)
    if not pr.IsNormalDefined():
        return None
    n = pr.Normal()
    n = np.array([n.X(), n.Y(), n.Z()])
    if not pr.IsCurvatureDefined():
        return n, None
    if pr.IsUmbilic():
        k = pr.MeanCurvature()
        return n, (k, k, None, None)
    D1, D2 = gp_Dir(), gp_Dir()
    pr.CurvatureDirections(D1, D2)
    return n, (
        pr.MaxCurvature(),
        pr.MinCurvature(),
        np.array([D1.X(), D1.Y(), D1.Z()]),
        np.array([D2.X(), D2.Y(), D2.Z()]),
    )


def _normal_curvature(props, n_ref, d):
    n, k = props
    if k is None:
        return None
    sgn = 1.0 if np.dot(n, n_ref) >= 0 else -1.0
    k1, k2, e1, e2 = k
    if e1 is None:
        return sgn * k1
    return sgn * (k1 * np.dot(d, e1) ** 2 + k2 * np.dot(d, e2) ** 2)


def check_continuity(shape: TopoDS_Shape, n_samples: int = 15, pole_offset: float = 1e-5) -> dict:
    """Measure G0/G1/G2 quality of a B-Rep without tessellating it.

    Across every edge shared by two different faces: positional gap, normal
    angle (deg) and the largest normal-curvature jump over three tangent
    directions (fully determines the second fundamental form, so zero jump
    = G2). Seam edges of periodic surfaces are continuous by construction
    and are reported separately. Around degenerate (pole) edges the spread
    of normals and curvatures sampled on a small ring is reported.
    """
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    res = dict(max_gap=0.0, max_normal_deg=0.0, max_curv_jump=0.0, max_rel_curv_jump=0.0,
               n_shared_edges=0, n_seam_edges=0, n_pole_edges=0,
               pole_max_normal_spread_deg=0.0, pole_rel_curv_spread=0.0)
    for i in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge_s(emap.FindKey(i))
        faces = list(emap.FindFromIndex(i))
        face0 = TopoDS.Face_s(faces[0])
        if BRep_Tool.Degenerated_s(edge):
            res["n_pole_edges"] += 1
            _pole_stats(face0, edge, res, pole_offset)
            continue
        uniq = []
        for f in faces:
            if not any(f.IsSame(g) for g in uniq):
                uniq.append(f)
        if len(uniq) < 2:
            res["n_seam_edges"] += 1
            continue
        res["n_shared_edges"] += 1
        fa, fb = TopoDS.Face_s(uniq[0]), TopoDS.Face_s(uniq[1])
        sa, sb = BRep_Tool.Surface_s(fa), BRep_Tool.Surface_s(fb)
        c = BRepAdaptor_Curve(edge)
        for t in np.linspace(c.FirstParameter(), c.LastParameter(), n_samples + 2)[1:-1]:
            p, tan = gp_Pnt(), gp_Vec()
            c.D1(t, p, tan)
            pa = GeomAPI_ProjectPointOnSurf(p, sa)
            pb = GeomAPI_ProjectPointOnSurf(p, sb)
            if pa.NbPoints() == 0 or pb.NbPoints() == 0:
                continue
            ua, va = pa.LowerDistanceParameters()
            ub, vb = pb.LowerDistanceParameters()
            res["max_gap"] = max(res["max_gap"], pa.Point(1).Distance(pb.Point(1)))
            A, B = _surface_props(sa, ua, va), _surface_props(sb, ub, vb)
            if A is None or B is None:
                continue
            na = A[0] * (-1 if fa.Orientation() == TopAbs_REVERSED else 1)
            nb = B[0] * (-1 if fb.Orientation() == TopAbs_REVERSED else 1)
            ang = math.degrees(math.acos(np.clip(abs(np.dot(na, nb)), -1, 1)))
            res["max_normal_deg"] = max(res["max_normal_deg"], ang)
            T = np.array([tan.X(), tan.Y(), tan.Z()])
            T /= np.linalg.norm(T) + 1e-300
            X = np.cross(na, T)
            for d in (T, X, (T + X) / math.sqrt(2)):
                ka = _normal_curvature((na, A[1]), na, d)
                kb = _normal_curvature((nb if np.dot(na, nb) >= 0 else -nb, B[1]), na, d)
                if ka is None or kb is None:
                    continue
                jump = abs(ka - kb)
                res["max_curv_jump"] = max(res["max_curv_jump"], jump)
                res["max_rel_curv_jump"] = max(
                    res["max_rel_curv_jump"], jump / max(abs(ka), abs(kb), 1e-9)
                )
    res["G0"] = res["max_gap"] < 1e-5
    res["G1"] = res["G0"] and res["max_normal_deg"] < 0.1 and res["pole_max_normal_spread_deg"] < 0.1
    res["G2"] = res["G1"] and res["max_rel_curv_jump"] < 0.05 and res["pole_rel_curv_spread"] < 0.1
    return res


def _pole_stats(face, edge, res, offset):
    surf = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    c2 = BRepAdaptor_Curve2d(edge, face)
    p = c2.Value(0.5 * (c2.FirstParameter() + c2.LastParameter()))
    # move into the face from the degenerate boundary
    if abs(p.Y() - v0) < abs(p.Y() - v1) and abs(p.Y() - v0) < 1e-9 + abs(p.X() - u0):
        uvs = [(u, v0 + offset * (v1 - v0)) for u in np.linspace(u0, u1, 24, endpoint=False)]
    elif abs(p.Y() - v1) < 1e-9 * (1 + abs(v1)) or abs(p.Y() - v1) < abs(p.Y() - v0):
        uvs = [(u, v1 - offset * (v1 - v0)) for u in np.linspace(u0, u1, 24, endpoint=False)]
    elif abs(p.X() - u0) < abs(p.X() - u1):
        uvs = [(u0 + offset * (u1 - u0), v) for v in np.linspace(v0, v1, 24, endpoint=False)]
    else:
        uvs = [(u1 - offset * (u1 - u0), v) for v in np.linspace(v0, v1, 24, endpoint=False)]
    normals, means = [], []
    for u, v in uvs:
        pr = GeomLProp_SLProps(surf, u, v, 2, 1e-9)
        if not pr.IsNormalDefined():
            continue
        n = pr.Normal()
        normals.append([n.X(), n.Y(), n.Z()])
        if pr.IsCurvatureDefined():
            means.append((pr.MeanCurvature(), pr.GaussianCurvature()))
    if len(normals) < 2:
        return
    N = np.array(normals)
    nm = N.mean(axis=0)
    nm /= np.linalg.norm(nm)
    spread = math.degrees(math.acos(np.clip(np.min(N @ nm), -1, 1)))
    res["pole_max_normal_spread_deg"] = max(res["pole_max_normal_spread_deg"], spread)
    if means:
        H = np.array([m[0] for m in means])
        rel = np.ptp(np.abs(H)) / max(np.abs(H).max(), 1e-9)
        res["pole_rel_curv_spread"] = max(res["pole_rel_curv_spread"], rel)
