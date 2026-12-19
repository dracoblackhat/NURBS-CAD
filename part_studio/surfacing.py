"""Surface and 3D-curve features.  Surfaces and curves are ordinary bodies (non-solid), so
they can be selected, patterned, trimmed, knit and finally thickened or sewn into solids."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
                                BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing)
from OCP.BRepFill import BRepFill
from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling, BRepOffsetAPI_MakeOffsetShape, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepProj import BRepProj_Projection
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.Geom import Geom_BezierCurve
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_C0, GeomAbs_G1, GeomAbs_G2, GeomAbs_Intersection
from OCP.GeomFill import GeomFill_BSplineCurves, GeomFill_CurvedStyle, GeomFill_StretchStyle
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_WIRE
from OCP.TopoDS import TopoDS

from . import kernel as k
from .features import Ctx, _as_solid, _boolean, _build, _op, _wire_bspline, feature
from .geometry import connect_wire
from .state import FeatureError, _axis


def _add_surface(ctx, shape, name=None, given=None):
    if not k.faces(shape):
        raise FeatureError("feature produced no surface")
    bid = ctx.state.add_body(ctx.fid, shape, name or f"Surface {len(ctx.state.bodies) + 1}")
    ctx.state.name_faces(shape, ctx.fid, given)
    return bid


def _add_curve(ctx, shape, name=None):
    if not k.edges(shape):
        raise FeatureError("feature produced no curve")
    return ctx.state.add_body(ctx.fid, shape, name or f"Curve {len(ctx.state.bodies) + 1}")


def _faces_of(ctx, sel):
    """Faces from a face selector or whole surface bodies."""
    st = ctx.state
    if isinstance(sel, dict) and "bodies" in sel:
        return [f for b in st.select(sel["bodies"], "body") for f in k.faces(st.bodies[b])]
    if isinstance(sel, str) and sel in st.bodies:
        return k.faces(st.bodies[sel])
    if isinstance(sel, list) and sel and all(isinstance(x, str) and x in st.bodies for x in sel):
        return [f for b in sel for f in k.faces(st.bodies[b])]
    return st.select(sel, "face")


def _sew(shapes, tol=1e-4):
    sew = BRepBuilderAPI_Sewing(tol)
    for s in shapes:
        sew.Add(s)
    sew.Perform()
    return sew.SewedShape()


# ---------------------------------------------------------------------- surfaces from curves
@feature("surface_extrude")
def feat_surface_extrude(ctx, p):
    """Extrude open or closed curves into a surface."""
    wire = ctx.path(p.get("profile"))
    if p.get("direction") is not None:
        d = ctx.axis(p["direction"])[1]
    else:
        ref = p.get("profile")
        sid = ref if isinstance(ref, str) else ref.get("sketch")
        d = ctx.sketch(sid).plane.normal
    dist = ctx.L(p.get("depth"), "depth")
    base = wire
    if ctx.B(p.get("symmetric", False)):
        base = k.transform(wire, k.translation(-d * dist / 2))
    mk = BRepPrimAPI_MakePrism(base, k.vec(d * dist))
    return {"bodies": [_add_surface(ctx, _build(mk, "surface extrude"), p.get("body_name"))]}


@feature("surface_loft")
def feat_surface_loft(ctx, p):
    """Lofted surface through open or closed section curves."""
    refs = p.get("profiles") or []
    if len(refs) < 2:
        raise FeatureError("loft needs at least two profile curves")
    mk = BRepOffsetAPI_ThruSections(False, ctx.B(p.get("ruled", False)), 1e-6)
    for r in refs:
        mk.AddWire(ctx.path(r))
    mk.CheckCompatibility(True)
    return {"bodies": [_add_surface(ctx, _build(mk, "surface loft"), p.get("body_name"))]}


@feature("ruled_surface")
def feat_ruled_surface(ctx, p):
    """Ruled surface between two curves, or from curves along a direction."""
    if p.get("curve2") is not None:
        w1, w2 = ctx.path(p.get("curve1")), ctx.path(p["curve2"])
        e1, e2 = k.edges(w1), k.edges(w2)
        try:
            shape = BRepFill.Face_s(e1[0], e2[0]) if len(e1) == 1 and len(e2) == 1 else BRepFill.Shell_s(w1, w2)
        except Exception as e:
            raise FeatureError("ruled surface failed") from e
    else:
        w1 = ctx.path(p.get("curve1"))
        d = ctx.axis(p.get("direction"))[1] * ctx.L(p.get("distance"), "distance")
        shape = _build(BRepPrimAPI_MakePrism(w1, k.vec(d)), "ruled surface")
    return {"bodies": [_add_surface(ctx, shape, p.get("body_name"))]}


@feature("boundary_surface")
def feat_boundary_surface(ctx, p):
    """Surface spanning boundary curves: two curves in one direction, optionally closed off
    by two curves in the cross direction (a four-sided patch that interpolates all four)."""
    d1 = [ctx.path(r) for r in (p.get("curves") or [])]
    d2 = [ctx.path(r) for r in (p.get("cross_curves") or [])]
    if len(d1) < 2:
        raise FeatureError("boundary surface needs at least two curves")
    if d2:
        if len(d1) != 2 or len(d2) != 2:
            raise FeatureError("with cross curves, give exactly two curves in each direction")
        cs = [_wire_bspline(w) for w in (d1[0], d2[0], d1[1], d2[1])]
        style = GeomFill_CurvedStyle if p.get("style") == "curved" else GeomFill_StretchStyle
        try:
            fill = GeomFill_BSplineCurves(cs[0], cs[1], cs[2], cs[3], style)
            shape = BRepBuilderAPI_MakeFace(fill.Surface(), 1e-6).Face()
        except Exception as e:
            raise FeatureError("boundary curves must meet at their ends to form a closed four-sided loop") from e
    else:
        mk = BRepOffsetAPI_ThruSections(False, False, 1e-6)
        for w in d1:
            mk.AddWire(w)
        mk.CheckCompatibility(True)
        shape = _build(mk, "boundary surface")
    return {"bodies": [_add_surface(ctx, shape, p.get("body_name"))]}


_CONT = {"position": GeomAbs_C0, "g0": GeomAbs_C0, "tangent": GeomAbs_G1, "g1": GeomAbs_G1,
         "curvature": GeomAbs_G2, "g2": GeomAbs_G2}


@feature("fill_surface")
def feat_fill_surface(ctx, p):
    """N-sided patch inside a closed loop of edges, optionally tangent / curvature continuous
    to the neighbouring faces and pulled through interior points."""
    st = ctx.state
    cont = _CONT.get(str(p.get("continuity", "position")).lower())
    if cont is None:
        raise FeatureError(f"unknown continuity '{p.get('continuity')}'")
    ref = p.get("boundary")
    from_body = not (isinstance(ref, (str, dict)) and (isinstance(ref, str) and ref in st.sketches
                                                       or isinstance(ref, dict) and "sketch" in ref))
    edges = k.edges(ctx.path(ref)) if not from_body else st.select(ref, "edge")
    if not edges:
        raise FeatureError("fill surface needs boundary edges")
    mk = BRepOffsetAPI_MakeFilling(3, 15, 2, False, 1e-5, 1e-4, 1e-2, 0.1, 8, 9)
    for e in edges:
        support = None
        if cont != GeomAbs_C0 and from_body:
            bid = st.body_of(e)
            adj = k.edge_face_map(st.bodies[bid]).get(k.Key(e), []) if bid else []
            support = adj[0] if adj else None
        if support is not None:
            mk.Add(e, support, cont, True)
        else:
            mk.Add(e, GeomAbs_C0, True)
    for pt in p.get("through_points") or []:
        mk.Add(k.pnt(ctx.vec(pt)))
    shape = _build(mk, "fill surface")
    if not mk.IsDone():
        raise FeatureError("fill surface failed (the boundary must be a closed loop)")
    return {"bodies": [_add_surface(ctx, shape, p.get("body_name"))],
            "max_gap": float(mk.G0Error()), "max_tangent_error_deg": math.degrees(float(mk.G1Error()))}


@feature("offset_surface")
def feat_offset_surface(ctx, p):
    """Offset copy of faces or surface bodies along their normals."""
    faces = _faces_of(ctx, p.get("faces"))
    d = ctx.L(p.get("distance"), "distance")
    src = faces[0] if len(faces) == 1 else _sew(faces)
    if abs(d) < 1e-12:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        return {"bodies": [_add_surface(ctx, BRepBuilderAPI_Copy(src).Shape(), p.get("body_name"))]}
    mk = BRepOffsetAPI_MakeOffsetShape()
    try:
        mk.PerformByJoin(src, d, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection)
        ok = mk.IsDone()
    except Exception:
        ok = False
    if not ok:
        mk = BRepOffsetAPI_MakeOffsetShape()
        mk.PerformBySimple(src, d)
        if not mk.IsDone():
            raise FeatureError("offset failed (distance larger than the surface's curvature radius?)")
    return {"bodies": [_add_surface(ctx, mk.Shape(), p.get("body_name"))]}


def thicken_shape(src, t1, t2=0.0):
    """Solid between the surface offset by -t2 and +t1."""
    def one(shape, t):
        mo = BRepOffset_MakeOffset()
        mo.Initialize(shape, float(t), 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection, True)
        try:
            mo.MakeOffsetShape()
        except Exception as e:
            raise FeatureError("thicken failed (thickness larger than the curvature radius?)") from e
        if not mo.IsDone():
            raise FeatureError("thicken failed (thickness larger than the curvature radius?)")
        return _as_solid(mo.Shape())
    parts = [one(src, t) for t in (t1, -t2) if abs(t) > 1e-12]
    if not parts:
        raise FeatureError("thickness must be non-zero")
    if len(parts) == 1:
        out = parts[0]
    else:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        out, _ = k.unify(_boolean(BRepAlgoAPI_Fuse, [parts[0]], [parts[1]]).Shape())
        out = _as_solid(out)
    if k.volume(out) < 0:
        out = out.Reversed()
    if not k.is_valid(out):
        raise FeatureError("thicken produced an invalid solid")
    return out


@feature("thicken")
def feat_thicken(ctx, p):
    """Turn faces / surface bodies into a solid of given thickness."""
    faces = _faces_of(ctx, p.get("faces"))
    t1 = ctx.L(p.get("thickness"), "thickness")
    t2 = ctx.L(p.get("thickness2", 0), "second thickness")
    if ctx.B(p.get("flip", False)):
        t1, t2 = -t1 if t2 == 0 else t2, 0 if t2 == 0 else t1
    src = faces[0] if len(faces) == 1 else _sew(faces)
    tool = thicken_shape(src, t1, t2)
    made = ctx.apply_tool(tool, _op(p), p.get("scope"), body_name=p.get("body_name"))
    if not ctx.B(p.get("keep_surface", True)):
        sel = p.get("faces")
        for b in ([sel] if isinstance(sel, str) else sel if isinstance(sel, list) else []):
            if isinstance(b, str) and b in ctx.state.bodies and not ctx.state.is_solid(b):
                ctx.state.remove_body(b)
    return {"bodies": made}


# ---------------------------------------------------------------------- trim / knit
def _pieces(shape, tools=()):
    """Groups of faces connected through shared edges, not counting edges that lie on a cutting tool."""
    fs = k.faces(shape)
    owner = {}
    tool = k.compound(tools) if tools else None
    for i, f in enumerate(fs):
        for e in k.edges(f):
            owner.setdefault(k.Key(e), []).append(i)
    if tool is not None:
        for key in list(owner):
            if len(owner[key]) > 1 and all(k.distance(k.vertex(q), tool) < 1e-5 for q in k.edge_points(key.shape, 3)):
                del owner[key]
    parent = list(range(len(fs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for ids in owner.values():
        for j in ids[1:]:
            parent[find(j)] = find(ids[0])
    groups = {}
    for i, f in enumerate(fs):
        groups.setdefault(find(i), []).append(f)
    return list(groups.values())


def _split(shape, tools):
    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(k.tlist([shape]))
    sp.SetTools(k.tlist(tools))
    sp.Build()
    if not sp.IsDone():
        raise FeatureError("trim failed")
    return sp


def _pick(ctx, pieces, keep, remove, what):
    def nearest(pt):
        v = k.vertex(ctx.vec(pt))
        return min(range(len(pieces)), key=lambda i: k.distance(v, k.compound(pieces[i])))
    if keep:
        ids = {nearest(pt) for pt in keep}
    elif remove:
        ids = set(range(len(pieces))) - {nearest(pt) for pt in remove}
    else:
        raise FeatureError(f"trim: say which pieces of {what} to keep (keep points) or remove")
    return [pieces[i] for i in sorted(ids)]


@feature("trim")
def feat_trim(ctx, p):
    """Trim surface bodies with a tool (surface, solid or plane); keep the pieces nearest `keep` points."""
    st = ctx.state
    targets = st.select(p.get("targets"), "body")
    tool_ref = p.get("tool")
    if isinstance(tool_ref, (str, list)) and all(t in st.bodies for t in ([tool_ref] if isinstance(tool_ref, str) else tool_ref)):
        tools = [st.bodies[t] for t in ([tool_ref] if isinstance(tool_ref, str) else tool_ref)]
    else:
        pl = ctx.plane(tool_ref)
        tools = [k.big_plane_face(pl.origin, pl.normal, 1e4)]
    for bid in targets:
        sp = _split(st.bodies[bid], tools)
        pieces = _pieces(sp.Shape(), tools)
        if len(pieces) < 2:
            raise FeatureError(f"the tool does not cut '{bid}' into pieces")
        kept = _pick(ctx, pieces, p.get("keep"), p.get("remove"), bid)
        faces = [f for g in kept for f in g]
        new = faces[0] if len(faces) == 1 else _sew(faces)
        st.rebuild([bid], [(bid, new)], ctx.fid, [sp])
    return {"bodies": targets}


@feature("mutual_trim")
def feat_mutual_trim(ctx, p):
    """Two surfaces trim each other along their intersection; the kept pieces are knit together."""
    st = ctx.state
    ids = st.select(p.get("surfaces"), "body")
    if len(ids) != 2:
        raise FeatureError("mutual trim needs exactly two surface bodies")
    a, b = st.bodies[ids[0]], st.bodies[ids[1]]
    spa, spb = _split(a, [b]), _split(b, [a])
    pa, pb = _pieces(spa.Shape(), [b]), _pieces(spb.Shape(), [a])
    if len(pa) < 2 or len(pb) < 2:
        raise FeatureError("the surfaces do not cut through each other")
    keep, remove = p.get("keep") or [], p.get("remove") or []
    allp = pa + pb

    def choose(pts):
        out = set()
        for pt in pts:
            v = k.vertex(ctx.vec(pt))
            out.add(min(range(len(allp)), key=lambda i: k.distance(v, k.compound(allp[i]))))
        return out
    if keep:
        chosen = choose(keep)
    elif remove:
        chosen = set(range(len(allp))) - choose(remove)
    else:
        raise FeatureError("mutual trim: give points on the pieces to keep (or to remove)")
    ka = [f for i in sorted(chosen) if i < len(pa) for f in allp[i]]
    kb = [f for i in sorted(chosen) if i >= len(pa) for f in allp[i]]
    if not ka or not kb:
        raise FeatureError("mutual trim must keep at least one piece of each surface")
    if ctx.B(p.get("knit", True)):
        new = _sew(ka + kb)
        st.rebuild(ids, [(ids[0], new)], ctx.fid, [spa, spb])
        return {"bodies": [ids[0]]}
    st.rebuild([ids[0]], [(ids[0], ka[0] if len(ka) == 1 else _sew(ka))], ctx.fid, [spa])
    st.rebuild([ids[1]], [(ids[1], kb[0] if len(kb) == 1 else _sew(kb))], ctx.fid, [spb])
    return {"bodies": ids}


@feature("knit")
def feat_knit(ctx, p):
    """Sew surface bodies into one; a watertight result becomes a solid when make_solid is on."""
    st = ctx.state
    ids = st.select(p.get("surfaces"), "body")
    tol = ctx.L(p.get("tolerance", 1e-4), "tolerance")
    sew = BRepBuilderAPI_Sewing(tol)
    for i in ids:
        sew.Add(st.bodies[i])
    sew.Perform()
    shape = sew.SewedShape()
    free = sew.NbFreeEdges()
    solid = False
    if ctx.B(p.get("make_solid", True)) and free == 0:
        shells = k.subshapes(shape, TopAbs_SHELL)
        if len(shells) == 1:
            s = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
            s = s.Reversed() if k.volume(s) < 0 else s
            if k.is_valid(s):
                shape, solid = s, True

    class _H:      # sewing reports modified sub-shapes one at a time
        def Modified(self, s):
            m = sew.ModifiedSubShape(s) if sew.IsModifiedSubShape(s) else (sew.Modified(s) if sew.IsModified(s) else None)
            return [m] if m is not None and not m.IsSame(s) else []

        def IsDeleted(self, s):
            return False
    st.rebuild(ids, [(ids[0], shape)], ctx.fid, [_H()])
    return {"bodies": [ids[0]], "free_edges": int(free), "solid": solid}


# ---------------------------------------------------------------------- 3D curves
@feature("projected_curve")
def feat_projected_curve(ctx, p):
    """3D curve: either a sketch curve projected onto faces, or the curve that looks like
    sketch A from one side and sketch B from another (intersection of their extrusions)."""
    if p.get("curve2") is not None:
        def sheet(ref):
            sid = ref if isinstance(ref, str) else ref["sketch"]
            n = ctx.sketch(sid).plane.normal
            w = ctx.path(ref)
            base = k.transform(w, k.translation(-n * 1e4))
            return BRepPrimAPI_MakePrism(base, k.vec(n * 2e4)).Shape()
        sec = BRepAlgoAPI_Section(sheet(p.get("curve")), sheet(p["curve2"]))
        sec.Build()
        es = k.edges(sec.Shape()) if sec.IsDone() else []
        if not es:
            raise FeatureError("the two sketch curves do not produce a common 3D curve")
        try:
            shape = connect_wire(es)
        except k.KernelError:
            shape = k.compound(es)
        return {"bodies": [_add_curve(ctx, shape, p.get("body_name"))]}
    wire = ctx.path(p.get("curve"))
    faces = _faces_of(ctx, p.get("faces"))
    target = faces[0] if len(faces) == 1 else k.compound(faces)
    if p.get("direction") is not None:
        d = ctx.axis(p["direction"])[1]
    else:
        ref = p.get("curve")
        d = -ctx.sketch(ref if isinstance(ref, str) else ref["sketch"]).plane.normal
    proj = BRepProj_Projection(wire, target, k.gdir(d))
    wires = []
    while proj.More():
        wires.append(proj.Current())
        proj.Next()
    if not wires:
        raise FeatureError("the curve does not project onto the selected faces")
    start = k.center(wire)
    if not ctx.B(p.get("all", False)) and len(wires) > 1:       # nearest hit along the direction
        wires = [min(wires, key=lambda w: float((k.center(w) - start) @ d) if float((k.center(w) - start) @ d) > -1e-9 else 1e18)]
    shape = wires[0] if len(wires) == 1 else k.compound(wires)
    return {"bodies": [_add_curve(ctx, shape, p.get("body_name"))]}


def _curve_end(ctx, ref):
    """-> (point, unit tangent leaving the curve, curvature vector) at a curve end or a bare point."""
    if isinstance(ref, dict) and "point" in ref and "edge" not in ref and "curve" not in ref:
        t = k.unit(_axis(ref["tangent"])) if ref.get("tangent") is not None else None
        return ctx.vec(ref["point"]), t, np.zeros(3)
    if isinstance(ref, dict) and ("curve" in ref or "edge" in ref):
        if "curve" in ref:
            es = k.edges(ctx.path(ref["curve"]))
        else:
            es = ctx.state.select(ref["edge"], "edge")
        near = ctx.vec(ref["near"]) if ref.get("near") is not None else None
        best = None
        for e in es:
            c = BRepAdaptor_Curve(e)
            for u, sgn in ((c.FirstParameter(), -1.0), (c.LastParameter(), 1.0)):
                pt, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
                c.D2(u, pt, d1, d2)
                P, D1, D2 = k.arr(pt), k.arr(d1), k.arr(d2)
                score = np.linalg.norm(P - near) if near is not None else (0.0 if ref.get("end", "end") == ("end" if sgn > 0 else "start") else 1.0)
                if best is None or score < best[0]:
                    sp = np.linalg.norm(D1)
                    T = D1 / sp
                    kap = (D2 - T * float(D2 @ T)) / sp ** 2          # curvature vector
                    best = (score, P, T * sgn, kap)
        if best is None:
            raise FeatureError("bridging curve: end reference has no curve")
        return best[1], best[2], best[3]
    raise FeatureError(f"bad bridging-curve end {ref!r}")


@feature("bridging_curve")
def feat_bridging_curve(ctx, p):
    """Smooth 3D curve joining two curve ends (or points) with position, tangent or curvature match."""
    P0, T0, K0 = _curve_end(ctx, p.get("start"))
    P1, T1, K1 = _curve_end(ctx, p.get("end"))
    cont = str(p.get("continuity", "tangent")).lower()
    chord = float(np.linalg.norm(P1 - P0))
    if chord < 1e-9:
        raise FeatureError("bridging curve ends coincide")
    m0 = chord * float(ex_number(ctx, p.get("magnitude_start", 1.0))) / 3.0 * 1.0
    m1 = chord * float(ex_number(ctx, p.get("magnitude_end", 1.0))) / 3.0 * 1.0
    if cont in ("position", "g0") or T0 is None or T1 is None:
        poles = [P0, P1]
    elif cont in ("tangent", "g1"):
        poles = [P0, P0 + T0 * m0, P1 + T1 * m1, P1]            # T1 points out of its curve, i.e. back at us
    elif cont in ("curvature", "g2"):
        # quintic Bezier: B''(0) = 20 (b2 - 2 b1 + b0), |B'(0)| = 5 |b1 - b0|
        a0, a1 = m0 * 3 / 5, m1 * 3 / 5
        b1, b4 = P0 + T0 * a0, P1 + T1 * a1
        b2 = 2 * b1 - P0 + K0 * (25 * a0 ** 2) / 20
        b3 = 2 * b4 - P1 + K1 * (25 * a1 ** 2) / 20
        poles = [P0, b1, b2, b3, b4, P1]
    else:
        raise FeatureError(f"unknown continuity '{cont}'")
    arr_ = TColgp_Array1OfPnt(1, len(poles))
    for i, q in enumerate(poles):
        arr_.SetValue(i + 1, k.pnt(q))
    edge = BRepBuilderAPI_MakeEdge(Geom_BezierCurve(arr_)).Edge()
    return {"bodies": [_add_curve(ctx, BRepBuilderAPI_MakeWire(edge).Wire(), p.get("body_name"))],
            "length": k.length_of(edge)}


def ex_number(ctx, v):
    from . import expressions as ex
    try:
        return ex.number(v, ctx.state.variables)
    except ex.ExpressionError as e:
        raise FeatureError(str(e)) from e
