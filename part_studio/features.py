"""Feature implementations.  Each feature is a function ``(ctx, params) -> info dict | None``
that mutates ``ctx.state``.  Parameters are plain JSON; any numeric parameter may be an
expression string referring to variables (``"#width / 2"``)."""
from __future__ import annotations

import io
import math

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import (BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Defeaturing, BRepAlgoAPI_Fuse)
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
from OCP.BRepOffsetAPI import (BRepOffsetAPI_DraftAngle, BRepOffsetAPI_MakePipe, BRepOffsetAPI_MakePipeShell,
                               BRepOffsetAPI_MakeThickSolid, BRepOffsetAPI_ThruSections)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
from OCP.BRepAdaptor import BRepAdaptor_CompCurve, BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.Geom import Geom_CylindricalSurface
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Shape

from . import expressions as ex
from . import kernel as k
from .geometry import Plane, SketchGeometry, connect_wire, standard_plane
from .sketch import Sketch
from .state import FeatureError, History, State, ToolRecord, _axis

REGISTRY: dict = {}


def feature(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


class Ctx:
    def __init__(self, state: State, fid: str):
        self.state = state
        self.fid = fid

    # value helpers --------------------------------------------------------
    def L(self, v, what="length"):
        if v is None:
            raise FeatureError(f"missing {what}")
        try:
            return ex.length(v, self.state.variables)
        except ex.ExpressionError as e:
            raise FeatureError(f"{what}: {e}") from e

    def A(self, v, what="angle"):
        if v is None:
            raise FeatureError(f"missing {what}")
        try:
            return ex.angle(v, self.state.variables)
        except ex.ExpressionError as e:
            raise FeatureError(f"{what}: {e}") from e

    def I(self, v, what="count"):
        try:
            return ex.integer(v, self.state.variables)
        except ex.ExpressionError as e:
            raise FeatureError(f"{what}: {e}") from e

    def B(self, v):
        try:
            return ex.boolean(v, self.state.variables)
        except ex.ExpressionError as e:
            raise FeatureError(str(e)) from e

    def vec(self, v):
        return np.array([self.L(c) for c in v], float)

    # reference helpers ----------------------------------------------------
    def sketch(self, sid) -> SketchGeometry:
        g = self.state.sketches.get(sid)
        if g is None:
            raise FeatureError(f"sketch '{sid}' not found (missing, suppressed or failed)")
        return g

    def plane(self, ref) -> Plane:
        st = self.state
        if isinstance(ref, str):
            p = standard_plane(ref)
            if p is not None:
                return p
            if ref in st.planes:
                return st.planes[ref]
            if ref in st.sketches:
                return st.sketches[ref].plane
        if isinstance(ref, dict) and "normal" in ref and "origin" in ref:
            pl = Plane.from_normal(self.vec(ref["origin"]), ref["normal"])
            if "x" in ref:      # explicit frame: sketch origin at the given point
                pl = Plane(self.vec(ref["origin"]), np.asarray(ref["x"], float), pl.normal)
            return pl
        fs = st.select(ref, "face", allow_empty=True) if isinstance(ref, (str, dict, list)) else []
        if len(fs) == 1:
            o, n = k.face_plane(fs[0])
            return Plane.from_normal(o, n)
        raise FeatureError(f"cannot resolve plane {ref!r}")

    def axis(self, ref):
        """(origin, unit direction) from an axis name, dict, sketch line, straight edge or cylinder face."""
        st = self.state
        if isinstance(ref, str) and ref.strip().lower().lstrip("+-") in ("x", "y", "z"):
            return np.zeros(3), _axis(ref)
        if isinstance(ref, dict) and "direction" in ref:
            return self.vec(ref.get("origin", (0, 0, 0))), k.unit(_axis(ref["direction"]))
        if isinstance(ref, dict) and "sketch" in ref and "line" in ref:
            g = self.sketch(ref["sketch"])
            e = g.sketch.entities.get(ref["line"])
            if not e or e["type"] != "line":
                raise FeatureError(f"'{ref['line']}' is not a sketch line")
            a, b = g.plane.to3d(e["x1"], e["y1"]), g.plane.to3d(e["x2"], e["y2"])
            return a, k.unit(b - a)
        if isinstance(ref, dict) and "normal_of" in ref:
            pl = self.plane(ref["normal_of"])
            return pl.origin, pl.normal
        if isinstance(ref, dict) and ref.get("type") == "face" or (isinstance(ref, str) and ref.startswith("face:")):
            f = st.select(ref, "face")[0]
            if k.surface_type(f) == "plane":
                o, n = k.face_plane(f)
                return o, n
            o, d, _ = k.face_axis(f)
            return o, k.unit(d)
        es = st.select(ref, "edge", allow_empty=True)
        if len(es) >= 1:
            e = es[0]
            if k.curve_type(e) == "circle":
                from OCP.BRepAdaptor import BRepAdaptor_Curve
                c = BRepAdaptor_Curve(e).Circle()
                return k.arr(c.Location()), k.arr(c.Axis().Direction())
            p = k.edge_points(e)
            return p[0], k.edge_dir(e)
        raise FeatureError(f"cannot resolve axis {ref!r}")

    def profile(self, ref):
        """-> (faces, plane normal, SketchGeometry | None)"""
        if isinstance(ref, str):
            ref = {"sketch": ref}
        if not isinstance(ref, dict):
            raise FeatureError("missing profile")
        if "sketch" in ref:
            g = self.sketch(ref["sketch"])
            try:
                fs = g.regions(ref.get("regions", "auto"), ref.get("entities"))
            except k.KernelError as e:
                raise FeatureError(str(e)) from e
            return fs, g.plane.normal, g
        if "faces" in ref:
            fs = self.state.select(ref["faces"], "face")
            return fs, k.face_normal(fs[0]), None
        raise FeatureError(f"bad profile {ref!r}")

    def path(self, ref):
        if isinstance(ref, str) and ref in self.state.bodies and ref not in self.state.sketches:
            try:
                return connect_wire(k.edges(self.state.bodies[ref]))
            except k.KernelError as e:
                raise FeatureError(str(e)) from e
        if isinstance(ref, str):
            ref = {"sketch": ref}
        if isinstance(ref, dict) and "sketch" in ref:
            try:
                return self.sketch(ref["sketch"]).wire(ref.get("entities"))
            except k.KernelError as e:
                raise FeatureError(str(e)) from e
        es = self.state.select(ref.get("edges", ref) if isinstance(ref, dict) else ref, "edge")
        try:
            return connect_wire(es)
        except k.KernelError as e:
            raise FeatureError(str(e)) from e

    def scope(self, sel) -> list:
        if sel is None:
            return self.state.solid_ids()
        return [b for b in self.state.select(sel, "body") if self.state.is_solid(b)]

    # boolean application --------------------------------------------------
    def apply_tool(self, tool, operation: str, scope=None, names: dict | None = None, record=True, body_name=None):
        """Combine a tool solid with the model: new | add | remove | intersect."""
        st, fid = self.state, self.fid
        names = dict(names or {})
        if record:
            st.tools.setdefault(fid, []).append(ToolRecord(tool, operation, scope, names))
        tool_solids = k.solids(tool)
        if not tool_solids:
            raise FeatureError("feature produced no solid")
        if any(k.volume(s) < 0 for s in tool_solids):
            tool = k.compound([s.Reversed() if k.volume(s) < 0 else s for s in tool_solids])
            tool_solids = k.solids(tool)
        targets = self.scope(scope)
        if operation == "add":
            targets = [t for t in targets if k.distance(st.bodies[t], tool) < 1e-6]
            if not targets:
                operation = "new"
        if operation == "new":
            made = []
            for s in tool_solids:
                bid = st.add_body(fid, s, body_name)
                st.name_faces(s, fid, {key: nm for key, nm in names.items()})
                made.append(bid)
            return made
        if operation == "add":
            mk = _boolean(BRepAlgoAPI_Fuse, [st.bodies[t] for t in targets], [tool])
            shape, uh = k.unify(mk.Shape())
            sol = sorted(k.solids(shape), key=k.volume, reverse=True)
            if not sol:
                raise FeatureError("union produced no solid")
            new = [(targets[0], sol[0])] + [(st.new_body_id(targets[0]), s) for s in sol[1:]]
            st.rebuild(targets, new, fid, [mk, uh], names)
            return [targets[0]]
        if operation in ("remove", "intersect"):
            if not targets:
                raise FeatureError(f"nothing to {operation}: no solid bodies in scope")
            cls = BRepAlgoAPI_Cut if operation == "remove" else BRepAlgoAPI_Common
            touched = []
            for t in targets:
                if operation == "remove" and k.distance(st.bodies[t], tool) > 1e-6:
                    continue
                mk = _boolean(cls, [st.bodies[t]], [tool])
                sol = sorted(k.solids(mk.Shape()), key=k.volume, reverse=True)
                sol = [s for s in sol if k.volume(s) > 1e-9]
                if operation == "remove" and len(sol) == 1 and abs(k.volume(sol[0]) - k.volume(st.bodies[t])) < 1e-9:
                    continue
                touched.append(t)
                new = [(t, sol[0])] if sol else []
                for s in sol[1:]:
                    new.append((st.new_body_id(t), s))
                    st.bodies[new[-1][0]] = s            # reserve id
                    st.body_names[new[-1][0]] = st.body_names.get(t, t)
                st.rebuild([t], new, fid, [mk], names)
            if not touched and operation == "remove":
                raise FeatureError("the cut does not intersect any body")
            return touched
        raise FeatureError(f"unknown operation '{operation}'")


def _boolean(cls, args, tools):
    mk = cls()
    mk.SetArguments(k.tlist(args))
    mk.SetTools(k.tlist(tools))
    mk.SetRunParallel(False)
    mk.Build()
    if not mk.IsDone():
        raise FeatureError("boolean operation failed")
    return mk


def _op(p, default="new"):
    op = p.get("operation", default)
    if op not in ("new", "add", "remove", "intersect"):
        raise FeatureError(f"unknown operation '{op}'")
    return op


def _side_names(ctx, mk, faces, g, role="side"):
    """Name faces generated from profile edges after the sketch entity that drew them."""
    names, count = {}, {}
    for f in faces:
        for e in k.edges(f):
            try:
                gen = list(mk.Generated(e))
            except Exception:
                gen = []
            ent = g.entity_of(e) if g is not None else None
            for s in gen:
                if s.ShapeType().name != "TopAbs_FACE":
                    continue
                base = f"{ctx.fid}.{role}.{ent}" if ent else f"{ctx.fid}.{role}"
                count[base] = count.get(base, 0) + 1
                key = k.Key(s)
                if key not in names:
                    names[key] = base
    return names


def _cap_names(ctx, mk, face, names, first="start", last="end"):
    for role, getter in ((first, "FirstShape"), (last, "LastShape")):
        try:
            s = getattr(mk, getter)(face)
        except Exception:
            continue
        if s is not None and not s.IsNull():
            for f in k.faces(s):
                names.setdefault(k.Key(f), f"{ctx.fid}.{role}")


# ====================================================================== reference geometry
@feature("variable")
def feat_variable(ctx, p):
    name = p.get("name")
    if not name or not str(name).replace("_", "a").isalnum() or str(name)[0].isdigit():
        raise FeatureError(f"bad variable name {name!r}")
    try:
        v = ex.evaluate(p.get("value"), ctx.state.variables)
    except ex.ExpressionError as e:
        raise FeatureError(f"#{name}: {e}") from e
    kind = p.get("kind")
    if isinstance(v, ex.Quantity) and v.dim == (0, 0):
        if kind == "length":
            v = ex.Quantity(v.value, 1, 0)
        elif kind == "angle":
            v = ex.Quantity(math.radians(v.value), 0, 1)
    ctx.state.variables[name] = v
    return {"value": ex.describe(v) if isinstance(v, ex.Quantity) else v}


@feature("plane")
def feat_plane(ctx, p):
    kind = p.get("kind", "offset")
    if kind == "offset":
        pl = ctx.plane(p.get("base", "top")).offset(ctx.L(p.get("offset", 0), "offset"))
    elif kind == "point_normal":
        pl = Plane.from_normal(ctx.vec(p["point"]), _axis(p["normal"]))
    elif kind == "three_points":
        a, b, c = [ctx.vec(q) for q in p["points"]]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            raise FeatureError("the three points are collinear")
        pl = Plane(a, b - a, n)
    elif kind == "angle":
        base = ctx.plane(p.get("base", "top"))
        o, d = ctx.axis(p["axis"])
        t = k.rotation(o, d, ctx.A(p.get("angle", 0)))
        rot = lambda v, w=0: k.arr((gp_Pnt(*v).Transformed(t)) if w else gp_Vec(*v).Transformed(t))
        pl = Plane(rot(base.origin, 1), rot(base.x), rot(base.normal))
    else:
        raise FeatureError(f"unknown plane kind '{kind}'")
    ctx.state.planes[ctx.fid] = pl
    return {"origin": pl.origin.tolist(), "normal": pl.normal.tolist()}


@feature("sketch")
def feat_sketch(ctx, p):
    pl = ctx.plane(p.get("plane", "top"))
    ents = dict(p.get("entities") or {})
    cons = list(p.get("constraints") or [])
    # projected model edges (e.g. of neighbouring parts when editing in context) come in as
    # fixed sketch geometry that dimensions and constraints can refer to
    as_profile = set(p.get("projection_profiles") or [])
    for eid, sel in (p.get("projections") or {}).items():
        es = ctx.state.select(sel, "edge")
        if len(es) != 1:
            raise FeatureError(f"projection '{eid}' must pick exactly one edge (got {len(es)})")
        ent = _project_edge(es[0], pl)
        if eid not in as_profile:
            ent["construction"] = True
        ents[eid] = ent
        cons.append({"type": "fix", "refs": [eid]})
    sk = Sketch(ents, cons)
    try:
        res = sk.solve(ctx.state.variables)
    except (ex.ExpressionError, ValueError) as e:
        raise FeatureError(str(e)) from e
    if not res.converged:
        bad = ", ".join(f"#{i} {sk.constraints[i]['type']}" for i in res.failing[:6])
        raise FeatureError(f"sketch constraints conflict (unsatisfied: {bad})")
    try:
        ctx.state.sketches[ctx.fid] = SketchGeometry(sk, pl)
    except k.KernelError as e:
        raise FeatureError(str(e)) from e
    return {"solve": res.as_dict(), "solved_entities": sk.entities}


def _project_edge(e, pl) -> dict:
    """Project a straight or circular model edge onto a sketch plane -> sketch entity."""
    kind = k.curve_type(e)
    if kind == "line":
        a, b = k.edge_points(e)
        (x1, y1), (x2, y2) = pl.to2d(a), pl.to2d(b)
        if math.hypot(x2 - x1, y2 - y1) < 1e-9:
            return {"type": "point", "x": x1, "y": y1}
        return {"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2}
    if kind == "circle":
        c = BRepAdaptor_Curve(e)
        ci = c.Circle()
        if abs(abs(float(k.arr(ci.Axis().Direction()) @ pl.normal)) - 1) > 1e-6:
            raise FeatureError("only circles parallel to the sketch plane can be projected")
        cx, cy = pl.to2d(k.arr(ci.Location()))
        if abs(c.LastParameter() - c.FirstParameter() - 2 * math.pi) < 1e-9:
            return {"type": "circle", "cx": cx, "cy": cy, "r": ci.Radius()}
        pts = [pl.to2d(q) for q in k.edge_points(e, 3)]
        ccw = ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[1][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[1][0])) > 0
        s, t = (pts[0], pts[2]) if ccw else (pts[2], pts[0])
        return {"type": "arc", "cx": cx, "cy": cy, "x1": s[0], "y1": s[1], "x2": t[0], "y2": t[1]}
    raise FeatureError("only straight and circular edges can be projected into a sketch")


@feature("context")
def feat_context(ctx, p):
    """Reference geometry from an assembly: neighbouring components at their assembled position,
    expressed in this part's coordinates.  Selectable and usable as boolean tools, but never
    part of this studio's output.  Written by Assembly.update_context()."""
    made = []
    for name, brep in (p.get("bodies") or {}).items():
        shape = TopoDS_Shape()
        BRepTools.Read_s(shape, io.BytesIO(brep.encode()), BRep_Builder())
        if shape.IsNull():
            raise FeatureError(f"context body '{name}' is unreadable")
        bid = f"{ctx.fid}_{name}"
        if bid in ctx.state.bodies:
            raise FeatureError(f"body id '{bid}' is taken")
        ctx.state.bodies[bid] = shape
        ctx.state.body_names[bid] = f"{name} (context)"
        ctx.state.refs.add(bid)
        ctx.state.name_faces(shape, bid)
        made.append(bid)
    return {"references": made, "assembly": p.get("assembly"), "instance": p.get("instance")}


@feature("import")
def feat_import(ctx, p):
    try:
        if p.get("brep"):
            shape = TopoDS_Shape()
            BRepTools.Read_s(shape, io.BytesIO(p["brep"].encode()), BRep_Builder())
            if shape.IsNull():
                raise FeatureError("embedded geometry is unreadable")
        elif p.get("path"):
            from . import exchange
            try:
                shape = exchange.load_shape(p["path"])
            except exchange.ExchangeError as e:
                raise FeatureError(str(e)) from e
        else:
            raise FeatureError("import needs a path or embedded geometry")
    except k.KernelError as e:
        raise FeatureError(str(e)) from e
    sol = k.solids(shape)
    made = []
    if sol:
        for s in sol:
            made.append(ctx.state.add_body(ctx.fid, s, p.get("name")))
            ctx.state.name_faces(s, ctx.fid)
    else:
        made.append(ctx.state.add_body(ctx.fid, shape, p.get("name")))
        ctx.state.name_faces(shape, ctx.fid)
    return {"bodies": made}


# ====================================================================== sketch-based solids
def _through_length(ctx, origin):
    shapes = [ctx.state.bodies[b] for b in ctx.state.solid_ids()]
    if not shapes:
        return 1000.0
    lo, hi = k.bbox(k.compound(shapes))
    far = max(np.linalg.norm(c - origin) for c in (lo, hi))
    return float(np.linalg.norm(hi - lo) + far + 10.0)


@feature("extrude")
def feat_extrude(ctx, p):
    faces, n, g = ctx.profile(p.get("profile"))
    op = _op(p)
    end = p.get("end", "blind")
    sign = -1.0 if ctx.B(p.get("flip", False)) else 1.0
    if end == "blind":
        d = ctx.L(p.get("depth"), "depth")
        if d <= 0:
            raise FeatureError("depth must be positive")
        a, b = 0.0, sign * d
        if p.get("depth2") is not None:
            a = -sign * ctx.L(p["depth2"], "second depth")
    elif end == "symmetric":
        d = ctx.L(p.get("depth"), "depth")
        if d <= 0:
            raise FeatureError("depth must be positive")
        a, b = -d / 2, d / 2
    elif end in ("through_all", "through_all_both"):
        Lg = _through_length(ctx, k.center(faces[0]))
        a, b = (-Lg, Lg) if end == "through_all_both" else (0.0, sign * Lg)
    else:
        raise FeatureError(f"unknown end condition '{end}'")
    names, solids = {}, []
    for f in faces:
        base = k.transform(f, k.translation(n * a)) if abs(a) > 1e-12 else f
        mk = BRepPrimAPI_MakePrism(base, k.vec(n * (b - a)))
        mk.Build()
        if not mk.IsDone():
            raise FeatureError("extrude failed")
        _cap_names(ctx, mk, base, names)
        names.update({kk: v for kk, v in _side_names(ctx, mk, [base], g).items() if kk not in names})
        solids += k.solids(mk.Shape())
    tool = solids[0] if len(solids) == 1 else k.compound(solids)
    return {"bodies": ctx.apply_tool(tool, op, p.get("scope"), names, body_name=p.get("body_name"))}


@feature("revolve")
def feat_revolve(ctx, p):
    faces, n, g = ctx.profile(p.get("profile"))
    o, d = ctx.axis(p.get("axis"))
    ang = ctx.A(p.get("angle", 360))
    if ang <= 0 or ang > 2 * math.pi + 1e-9:
        raise FeatureError("revolve angle must be within (0, 360] degrees")
    full = ang > 2 * math.pi - 1e-9
    names, solids = {}, []
    for f in faces:
        base = f
        if ctx.B(p.get("symmetric", False)) and not full:
            base = k.transform(f, k.rotation(o, d, -ang / 2))
        ax = gp_Ax1(k.pnt(o), k.gdir(d))
        try:
            mk = BRepPrimAPI_MakeRevol(base, ax, True) if full else BRepPrimAPI_MakeRevol(base, ax, ang, True)
            mk.Build()
        except Exception as e:
            raise FeatureError("revolve failed (does the profile cross the axis?)") from e
        if not mk.IsDone():
            raise FeatureError("revolve failed")
        if not full:
            _cap_names(ctx, mk, base, names)
        names.update({kk: v for kk, v in _side_names(ctx, mk, [base], g).items() if kk not in names})
        solids += k.solids(mk.Shape())
    if not solids or any(abs(k.volume(s)) < 1e-9 for s in solids):
        raise FeatureError("revolve produced no volume (does the profile cross the axis?)")
    tool = solids[0] if len(solids) == 1 else k.compound(solids)
    return {"bodies": ctx.apply_tool(tool, _op(p), p.get("scope"), names, body_name=p.get("body_name"))}


@feature("sweep")
def feat_sweep(ctx, p):
    faces, n, g = ctx.profile(p.get("profile"))
    path = ctx.path(p.get("path"))
    names, solids = {}, []
    for f in faces:
        try:
            mk = BRepOffsetAPI_MakePipe(path, f)
            mk.Build()
        except Exception as e:
            raise FeatureError("sweep failed") from e
        if not mk.IsDone():
            raise FeatureError("sweep failed")
        for role, sh in (("start", mk.FirstShape()), ("end", mk.LastShape())):
            if sh is not None and not sh.IsNull():
                for ff in k.faces(sh):
                    names.setdefault(k.Key(ff), f"{ctx.fid}.{role}")
        solids += k.solids(mk.Shape())
    if not solids:
        raise FeatureError("sweep produced no solid (the profile must be closed)")
    tool = solids[0] if len(solids) == 1 else k.compound(solids)
    return {"bodies": ctx.apply_tool(tool, _op(p), p.get("scope"), names, body_name=p.get("body_name"))}


def _loft_section(ctx, ref):
    """-> ("wire", wire) | ("vertex", vertex)"""
    if isinstance(ref, dict) and "point" in ref:
        if "sketch" in ref:
            return "vertex", k.vertex(ctx.sketch(ref["sketch"]).point3d(ref["point"]))
        return "vertex", k.vertex(ctx.vec(ref["point"]))
    faces, _, _ = ctx.profile(ref)
    if len(faces) != 1:
        raise FeatureError("each loft profile must be a single closed region")
    return "wire", BRepTools.OuterWire_s(faces[0])


def _wire_bspline(wire):
    """One C0 B-spline curve running along a wire."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.BRep import BRep_Tool
    cc = GeomConvert_CompCurveToBSplineCurve()
    exp = BRepTools_WireExplorer(wire)
    n = 0
    while exp.More():
        e = exp.Current()
        ad = BRepAdaptor_Curve(e)
        f, l = ad.FirstParameter(), ad.LastParameter()
        crv = BRep_Tool.Curve_s(e, 0.0, 1.0)
        seg = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(crv, f, l))
        if e.Orientation() == TopAbs_REVERSED:
            seg.Reverse()
        if not cc.Add(seg, 1e-5, True, False):
            raise FeatureError("could not join profile curves for the loft")
        n += 1
        exp.Next()
    if n == 0:
        raise FeatureError("empty loft curve")
    return cc.BSplineCurve()


def _curve_area_vector(c, n=64):
    a, b = c.FirstParameter(), c.LastParameter()
    pts = [k.arr(c.Value(a + (b - a) * i / n)) for i in range(n)]
    v = np.zeros(3)
    for p0, p1 in zip(pts, pts[1:] + pts[:1]):
        v += np.cross(p0, p1)
    return v


def _closed_segment(c, u0, u1):
    """Part of a closed B-spline from u0 forward to u1 (wrapping through the seam if needed)."""
    from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
    a, b = c.FirstParameter(), c.LastParameter()
    eps = 1e-9 * (b - a)
    if u1 > u0 + eps:
        return GeomConvert.SplitBSplineCurve_s(c, u0, u1, 1e-7, True)
    cc = GeomConvert_CompCurveToBSplineCurve()
    if b - u0 > eps:
        cc.Add(GeomConvert.SplitBSplineCurve_s(c, u0, b, 1e-7, True), 1e-5, True, False)
    if u1 - a > eps:
        cc.Add(GeomConvert.SplitBSplineCurve_s(c, a, u1, 1e-7, True), 1e-5, True, False)
    return cc.BSplineCurve()


def _guided_loft(ctx, faces, guide_wires):
    """Loft between two closed profiles whose surface follows every guide curve exactly:
    one Coons patch per span between neighbouring guides, sewn with the end caps."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.GeomFill import GeomFill_BSplineCurves, GeomFill_StretchStyle
    c1 = _wire_bspline(BRepTools.OuterWire_s(faces[0]))
    c2 = _wire_bspline(BRepTools.OuterWire_s(faces[1]))
    if float(_curve_area_vector(c1) @ _curve_area_vector(c2)) < 0:
        c2.Reverse()
    rails = []
    for w in guide_wires:
        g = _wire_bspline(w)
        ends = [g.Value(g.FirstParameter()), g.Value(g.LastParameter())]

        def proj(c, pt):
            pr = GeomAPI_ProjectPointOnCurve(pt, c)
            if pr.NbPoints() == 0:
                return None, 1e9
            return pr.LowerDistanceParameter(), pr.LowerDistance()
        (ua, da), (ub, db) = proj(c1, ends[0]), proj(c2, ends[1])
        if max(da, db) > 1e-4:
            (ua, da), (ub, db) = proj(c1, ends[1]), proj(c2, ends[0])
            g.Reverse()
        if max(da, db) > 1e-4:
            raise FeatureError("each guide curve must start on the first profile and end on the last")
        rails.append((ua, ub, g))
    rails.sort(key=lambda r: r[0])
    sew = BRepBuilderAPI_Sewing(1e-4)
    n = len(rails)
    for i in range(n):
        ua0, ub0, g0 = rails[i]
        ua1, ub1, g1 = rails[(i + 1) % n]
        bottom = _closed_segment(c1, ua0, ua1)
        top = _closed_segment(c2, ub0, ub1)
        try:
            fill = GeomFill_BSplineCurves(bottom, g1, top, g0, GeomFill_StretchStyle)
            sew.Add(BRepBuilderAPI_MakeFace(fill.Surface(), 1e-6).Face())
        except Exception as e:
            raise FeatureError("guided loft failed (guides must meet the profiles in the same order)") from e
    sew.Add(faces[0])
    sew.Add(faces[1])
    sew.Perform()
    shells = k.subshapes(sew.SewedShape(), TopAbs_SHELL)
    if len(shells) != 1:
        raise FeatureError("guided loft did not close into a solid")
    solid = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
    solid = solid.Reversed() if k.volume(solid) < 0 else solid
    solid = k.fix(solid)
    if not k.is_valid(solid) or not k.solids(solid):
        raise FeatureError("guided loft produced an invalid solid")
    return k.solids(solid)[0]


@feature("loft")
def feat_loft(ctx, p):
    refs = p.get("profiles") or []
    if len(refs) < 2:
        raise FeatureError("loft needs at least two profiles")
    guides = p.get("guides") or []
    names = {}
    if guides:
        if len(refs) != 2:
            raise FeatureError("guide curves are supported between two profiles in this version")
        faces = []
        for r in refs:
            fs, _, _ = ctx.profile(r)
            if len(fs) != 1:
                raise FeatureError("each loft profile must be a single closed region")
            faces.append(fs[0])
        tool = _guided_loft(ctx, faces, [ctx.path(g) for g in guides])
        return {"bodies": ctx.apply_tool(tool, _op(p), p.get("scope"), names, body_name=p.get("body_name"))}
    secs = [_loft_section(ctx, r) for r in refs]
    if p.get("path") is not None:
        # centre-line loft: sections are carried along the path
        ps = BRepOffsetAPI_MakePipeShell(ctx.path(p["path"]))
        for kind, s in secs:
            ps.Add(s, False, False)
        try:
            ps.Build()
            ok = ps.IsDone() and ps.MakeSolid()
        except Exception as e:
            raise FeatureError("loft along path failed") from e
        if not ok:
            raise FeatureError("loft along path failed (the path must pass through every profile plane)")
        shape = ps.Shape()
        mk = ps
    else:
        mk = BRepOffsetAPI_ThruSections(True, ctx.B(p.get("ruled", False)), 1e-6)
        for kind, s in secs:
            mk.AddWire(s) if kind == "wire" else mk.AddVertex(s)
        mk.CheckCompatibility(True)
        try:
            mk.Build()
        except Exception as e:
            raise FeatureError("loft failed") from e
        if not mk.IsDone():
            raise FeatureError("loft failed")
        shape = mk.Shape()
    for role, getter in (("start", "FirstShape"), ("end", "LastShape")):
        try:
            sh = getattr(mk, getter)()
            if sh is not None and not sh.IsNull():
                for f in k.faces(sh):
                    names.setdefault(k.Key(f), f"{ctx.fid}.{role}")
        except Exception:
            pass
    sol = k.solids(shape)
    if not sol:
        raise FeatureError("loft produced no solid")
    tool = sol[0] if len(sol) == 1 else k.compound(sol)
    return {"bodies": ctx.apply_tool(tool, _op(p), p.get("scope"), names, body_name=p.get("body_name"))}


@feature("rib")
def feat_rib(ctx, p):
    """Rib from an open sketch profile: thickened normal to the sketch plane and extended
    in-plane until it meets the part."""
    ref = p.get("profile")
    ref = {"sketch": ref} if isinstance(ref, str) else ref
    g = ctx.sketch(ref["sketch"])
    t = ctx.L(p.get("thickness"), "thickness")
    if t <= 0:
        raise FeatureError("thickness must be positive")
    targets = ctx.scope(p.get("scope"))
    if not targets:
        raise FeatureError("rib needs a solid body to attach to")
    ents = g.profile_edges(ref.get("entities"))
    lines = [g.sketch.entities[i] for i in ents if g.sketch.entities[i]["type"] == "line"]
    if len(lines) != len(ents) or not lines:
        raise FeatureError("rib profile must be made of straight sketch lines")
    made = []
    for bid in targets:
        body = ctx.state.bodies[bid]
        lo, hi = k.bbox(body)
        big = float(np.linalg.norm(hi - lo)) * 2 + 10
        pieces = []
        for e in lines:
            a2, b2 = np.array([e["x1"], e["y1"]]), np.array([e["x2"], e["y2"]])
            u = (b2 - a2) / np.linalg.norm(b2 - a2)
            perp = np.array([-u[1], u[0]])
            mid2 = (a2 + b2) / 2
            # fill toward the side where the part is
            choices = [1.0, -1.0] if not ctx.B(p.get("flip", False)) else [-1.0, 1.0]
            best = None
            for s in choices:
                a3, b3 = g.plane.to3d(*(a2 - u * big)), g.plane.to3d(*(b2 + u * big))
                c3, d3 = g.plane.to3d(*(b2 + u * big + perp * s * big)), g.plane.to3d(*(a2 - u * big + perp * s * big))
                poly = BRepBuilderAPI_MakePolygon(k.pnt(a3), k.pnt(b3), k.pnt(c3), k.pnt(d3), True).Wire()
                face = BRepBuilderAPI_MakeFace(g.plane.gp(), poly, True).Face()
                face = k.transform(face, k.translation(-g.plane.normal * t / 2))
                slab = BRepPrimAPI_MakePrism(face, k.vec(g.plane.normal * t)).Shape()
                rest = _boolean(BRepAlgoAPI_Cut, [slab], [body]).Shape()
                probe = g.plane.to3d(*(mid2 + perp * s * 1e-4))
                for sol in k.solids(rest):
                    if k.contains(sol, probe, 1e-6):
                        lo2, hi2 = k.bbox(sol)
                        if float(np.linalg.norm(hi2 - lo2)) < big * 0.9:      # bounded by the part
                            best = sol
                        break
                if best is not None:
                    break
            if best is None:
                raise FeatureError("rib profile does not reach the part on both ends")
            pieces.append(best)
        tool = pieces[0] if len(pieces) == 1 else k.compound(pieces)
        made += ctx.apply_tool(tool, "add", [bid])
    return {"bodies": made}


# ====================================================================== holes
#           tap   close normal loose cbore cbore_depth csink
ISO_METRIC = {
    "M2":   (1.6,  2.2,  2.4,  2.6,  4.4,  2.0,  4.4),
    "M2.5": (2.05, 2.7,  2.9,  3.1,  5.5,  2.5,  5.5),
    "M3":   (2.5,  3.2,  3.4,  3.6,  6.5,  3.0,  6.72),
    "M4":   (3.3,  4.3,  4.5,  4.8,  8.0,  4.0,  8.96),
    "M5":   (4.2,  5.3,  5.5,  5.8,  10.0, 5.0,  11.2),
    "M6":   (5.0,  6.4,  6.6,  7.0,  11.0, 6.0,  13.44),
    "M8":   (6.8,  8.4,  9.0,  10.0, 15.0, 8.0,  17.92),
    "M10":  (8.5,  10.5, 11.0, 12.0, 18.0, 10.0, 22.4),
    "M12":  (10.2, 13.0, 13.5, 14.5, 20.0, 12.0, 26.88),
    "M16":  (14.0, 17.0, 17.5, 18.5, 26.0, 16.0, 33.6),
    "M20":  (17.5, 21.0, 22.0, 24.0, 33.0, 20.0, 40.32),
}
_FIT = {"tapped": 0, "close": 1, "normal": 2, "loose": 3}


def _hole_tool(p0, d, spec):
    """Revolved hole cutter starting at p0, pointing along d."""
    u = np.cross(d, [1.0, 0, 0])
    if np.linalg.norm(u) < 0.3:
        u = np.cross(d, [0, 1.0, 0])
    u = k.unit(u)
    R, depth = spec["diameter"] / 2, spec["depth"]
    prof = [(0.0, -spec.get("lead", 0.0)), (None, -spec.get("lead", 0.0))]
    if spec["style"] == "counterbore":
        Rc, dc = spec["cbore_diameter"] / 2, spec["cbore_depth"]
        if Rc <= R or dc <= 0 or dc >= depth:
            raise FeatureError("counterbore must be wider than the hole and shallower than its depth")
        prof[1] = (Rc, prof[1][1])
        prof += [(Rc, dc), (R, dc)]
    elif spec["style"] == "countersink":
        Rs, half = spec["csink_diameter"] / 2, spec["csink_angle"] / 2
        if Rs <= R:
            raise FeatureError("countersink must be wider than the hole")
        zc = (Rs - R) / math.tan(half)
        if zc >= depth:
            raise FeatureError("countersink is deeper than the hole")
        prof[1] = (Rs, prof[1][1])
        if spec.get("lead", 0.0) > 0:
            prof.append((Rs, 0.0))
        prof.append((R, zc))
    else:
        prof[1] = (R, prof[1][1])
    prof.append((R, depth))
    tip = spec.get("tip_angle")
    prof.append((0.0, depth + (R / math.tan(tip / 2) if tip else 0.0)))
    mp = BRepBuilderAPI_MakePolygon()
    for r, z in prof:
        mp.Add(k.pnt(p0 + u * r + d * z))
    mp.Close()
    face = BRepBuilderAPI_MakeFace(mp.Wire(), True).Face()
    sol = BRepPrimAPI_MakeRevol(face, gp_Ax1(k.pnt(p0), k.gdir(d)), True).Shape()
    s = k.solids(sol)[0]
    return s.Reversed() if k.volume(s) < 0 else s


@feature("hole")
def feat_hole(ctx, p):
    loc = p.get("location")
    loc = {"sketch": loc} if isinstance(loc, str) else loc
    if not isinstance(loc, dict):
        raise FeatureError("hole needs a location (sketch points)")
    if "sketch" in loc:
        g = ctx.sketch(loc["sketch"])
        pts = g.points(loc.get("points"))
        d = -g.plane.normal
    else:
        pts = [ctx.vec(q) for q in loc["points"]]
        d = k.unit(_axis(loc.get("direction", "-z")))
    if ctx.B(p.get("flip", False)):
        d = -d
    if not pts:
        raise FeatureError("hole location has no points")
    style = p.get("style", "simple")
    if style not in ("simple", "counterbore", "countersink"):
        raise FeatureError(f"unknown hole style '{style}'")
    spec = {"style": style}
    std = p.get("standard")
    if std:
        size = str(p.get("size", "")).upper()
        if str(std).upper() not in ("ISO", "ISO_METRIC", "METRIC") or size not in ISO_METRIC:
            raise FeatureError(f"unknown hole standard/size {std} {p.get('size')}")
        row = ISO_METRIC[size]
        fit = p.get("fit", "normal")
        if fit not in _FIT:
            raise FeatureError(f"unknown fit '{fit}'")
        spec["diameter"] = row[_FIT[fit]]
        spec["cbore_diameter"], spec["cbore_depth"], spec["csink_diameter"] = row[4], row[5], row[6]
    if p.get("diameter") is not None:
        spec["diameter"] = ctx.L(p["diameter"], "diameter")
    if "diameter" not in spec or spec["diameter"] <= 0:
        raise FeatureError("hole needs a positive diameter or a standard size")
    through = p.get("end", "blind") == "through"
    if style == "counterbore":
        if p.get("cbore_diameter") is not None:
            spec["cbore_diameter"] = ctx.L(p["cbore_diameter"], "counterbore diameter")
        if p.get("cbore_depth") is not None:
            spec["cbore_depth"] = ctx.L(p["cbore_depth"], "counterbore depth")
        if "cbore_diameter" not in spec:
            raise FeatureError("counterbore needs a diameter and depth")
    if style == "countersink":
        if p.get("csink_diameter") is not None:
            spec["csink_diameter"] = ctx.L(p["csink_diameter"], "countersink diameter")
        if "csink_diameter" not in spec:
            raise FeatureError("countersink needs a diameter")
        spec["csink_angle"] = ctx.A(p.get("csink_angle", 90), "countersink angle")
    spec["lead"] = 0.0
    tools = []
    for pt in pts:
        s = dict(spec)
        if through:
            s["depth"] = _through_length(ctx, pt)
            s["tip_angle"] = None
        else:
            s["depth"] = ctx.L(p.get("depth"), "depth")
            if s["depth"] <= 0:
                raise FeatureError("depth must be positive")
            tip = p.get("tip_angle", 118)
            s["tip_angle"] = None if tip in (None, 0, "flat") else ctx.A(tip, "tip angle")
        tools.append(_hole_tool(pt, d, s))
    tool = tools[0] if len(tools) == 1 else k.compound(tools)
    names = {}
    for i, t in enumerate(tools):
        for f in k.faces(t):
            st = k.surface_type(f)
            role = {"cylinder": "bore", "cone": "cone", "plane": "floor"}.get(st, "f")
            names[k.Key(f)] = f"{ctx.fid}.{i + 1}.{role}"
    touched = ctx.apply_tool(tool, "remove", p.get("scope"), names)
    return {"bodies": touched, "diameter": spec["diameter"], "count": len(pts)}


# ====================================================================== dress-up features
def _group_by_body(ctx, shapes):
    out = {}
    for s in shapes:
        bid = ctx.state.body_of(s)
        if bid is None:
            raise FeatureError("selection is not part of a body")
        out.setdefault(bid, []).append(s)
    return out


def _edges_param(ctx, p):
    es = []
    if p.get("edges") is not None:
        es += ctx.state.select(p["edges"], "edge")
    if p.get("faces") is not None:
        seen = {k.Key(e) for e in es}
        for f in ctx.state.select(p["faces"], "face"):
            for e in k.edges(f):
                if k.Key(e) not in seen:
                    seen.add(k.Key(e)); es.append(e)
    if not es:
        raise FeatureError("no edges selected")
    return es


def _build(mk, what):
    try:
        mk.Build()
    except Exception as e:
        raise FeatureError(f"{what} failed (value too large for the geometry?)") from e
    if not mk.IsDone():
        raise FeatureError(f"{what} failed (value too large for the geometry?)")
    return mk.Shape()


@feature("fillet")
def feat_fillet(ctx, p):
    mode = p.get("mode", "constant")
    st = ctx.state
    if mode == "full_round":
        center = st.select(p.get("center"), "face")[0]
        s1 = {k.Key(e) for f in st.select(p.get("side1"), "face") for e in k.edges(f)}
        s2 = {k.Key(e) for f in st.select(p.get("side2"), "face") for e in k.edges(f)}
        e1 = [e for e in k.edges(center) if k.Key(e) in s1]
        e2 = [e for e in k.edges(center) if k.Key(e) in s2]
        if not e1 or not e2:
            raise FeatureError("full-round fillet: side faces must each share an edge with the centre face")
        w = k.distance(k.compound(e1), k.compound(e2))
        if w < 1e-6:
            raise FeatureError("full-round fillet: side faces meet")
        bid = st.body_of(center)
        last = None
        for r in (w / 2, w / 2 * (1 - 1e-4), w / 2 * (1 - 1e-3)):
            try:
                mk = BRepFilletAPI_MakeFillet(st.bodies[bid])
                for e in e1 + e2:
                    mk.Add(r, e)
                shape = _build(mk, "full-round fillet")
                if k.is_valid(shape):
                    st.rebuild([bid], [(bid, shape)], ctx.fid, [mk])
                    return {"radius": r}
            except FeatureError as e:
                last = e
        raise last or FeatureError("full-round fillet failed")
    edges = _edges_param(ctx, p)
    for bid, es in _group_by_body(ctx, edges).items():
        mk = BRepFilletAPI_MakeFillet(st.bodies[bid])
        if mode == "constant":
            r = ctx.L(p.get("radius"), "radius")
            if r <= 0:
                raise FeatureError("radius must be positive")
            for e in es:
                mk.Add(r, e)
        elif mode == "variable":
            r1, r2 = ctx.L(p.get("start_radius"), "start radius"), ctx.L(p.get("end_radius"), "end radius")
            if r1 <= 0 or r2 <= 0:
                raise FeatureError("radii must be positive")
            for e in es:
                mk.Add(r1, r2, e)
        else:
            raise FeatureError(f"unknown fillet mode '{mode}'")
        shape = _build(mk, "fillet")
        st.rebuild([bid], [(bid, shape)], ctx.fid, [mk])
    return {"edges": len(edges)}


@feature("chamfer")
def feat_chamfer(ctx, p):
    st = ctx.state
    mode = p.get("mode", "equal")
    edges = _edges_param(ctx, p)
    for bid, es in _group_by_body(ctx, edges).items():
        shape0 = st.bodies[bid]
        efm = k.edge_face_map(shape0)
        mk = BRepFilletAPI_MakeChamfer(shape0)
        ref_faces = {k.Key(f) for f in st.select(p["reference_face"], "face")} if p.get("reference_face") else set()
        for e in es:
            adj = efm.get(k.Key(e), [])
            face = next((f for f in adj if k.Key(f) in ref_faces), adj[0] if adj else None)
            if mode == "equal":
                mk.Add(ctx.L(p.get("distance"), "distance"), e)
            elif mode == "two_distances":
                mk.Add(ctx.L(p.get("distance"), "distance"), ctx.L(p.get("distance2"), "second distance"), e, face)
            elif mode == "distance_angle":
                mk.AddDA(ctx.L(p.get("distance"), "distance"), ctx.A(p.get("angle", 45)), e, face)
            else:
                raise FeatureError(f"unknown chamfer mode '{mode}'")
        shape = _build(mk, "chamfer")
        st.rebuild([bid], [(bid, shape)], ctx.fid, [mk])
    return {"edges": len(edges)}


@feature("shell")
def feat_shell(ctx, p):
    st = ctx.state
    t = ctx.L(p.get("thickness"), "thickness")
    if t <= 0:
        raise FeatureError("thickness must be positive")
    faces = st.select(p.get("faces"), "face", allow_empty=True)
    groups = _group_by_body(ctx, faces) if faces else {b: [] for b in ctx.scope(p.get("scope"))}
    for bid, fs in groups.items():
        mk = BRepOffsetAPI_MakeThickSolid()
        off = t if ctx.B(p.get("outward", False)) else -t
        mk.MakeThickSolidByJoin(st.bodies[bid], k.tlist(fs), off, 1e-6, BRepOffset_Skin, False, False,
                                GeomAbs_Intersection)
        shape = _build(mk, "shell")
        hist = [mk]
        if not fs:
            # no face removed: the kernel returns the offset solid, the closed hollow part is
            # the difference between it and the original
            other = k.solids(shape)
            if not other:
                raise FeatureError("shell failed (thickness too large?)")
            pair = ([st.bodies[bid]], other) if off < 0 else (other, [st.bodies[bid]])
            cut = _boolean(BRepAlgoAPI_Cut, *pair)
            shape, hist = cut.Shape(), [cut]
        sol = k.solids(shape)
        if not sol or not k.is_valid(shape):
            raise FeatureError("shell failed (thickness too large?)")
        st.rebuild([bid], [(bid, sol[0] if len(sol) == 1 else shape)], ctx.fid, hist)
    return {"bodies": list(groups)}


@feature("draft")
def feat_draft(ctx, p):
    st = ctx.state
    ang = ctx.A(p.get("angle"), "draft angle")
    pl = ctx.plane(p.get("neutral_plane"))
    pull = -pl.normal if ctx.B(p.get("flip", False)) else pl.normal
    faces = st.select(p.get("faces"), "face")
    for bid, fs in _group_by_body(ctx, faces).items():
        mk = BRepOffsetAPI_DraftAngle(st.bodies[bid])
        for f in fs:
            mk.Add(f, k.gdir(pull), ang, pl.gp(), True)
            if not mk.AddDone():
                raise FeatureError("this face cannot be drafted about the neutral plane")
        shape = _build(mk, "draft")
        st.rebuild([bid], [(bid, shape)], ctx.fid, [mk])
    return {"faces": len(faces)}


@feature("boolean")
def feat_boolean(ctx, p):
    st = ctx.state
    op = p.get("operation", "union")
    tools = st.select(p.get("tools"), "body")
    if op == "union":
        ids = tools + [t for t in st.select(p.get("targets"), "body", allow_empty=True) if t not in tools]
        if len(ids) < 2:
            raise FeatureError("union needs at least two bodies")
        mk = _boolean(BRepAlgoAPI_Fuse, [st.bodies[ids[0]]], [st.bodies[i] for i in ids[1:]])
        shape, uh = k.unify(mk.Shape())
        sol = sorted(k.solids(shape), key=k.volume, reverse=True)
        keep = [i for i in ids if i in sorted(ids, key=list(st.bodies).index)[:1]] or ids[:1]
        first = sorted(ids, key=list(st.bodies).index)[0]
        new = [(first, sol[0])] + [(st.new_body_id(first), s) for s in sol[1:]]
        st.rebuild(ids, new, ctx.fid, [mk, uh])
        return {"bodies": [first]}
    if op not in ("subtract", "intersect"):
        raise FeatureError(f"unknown boolean operation '{op}'")
    targets = [t for t in st.select(p.get("targets"), "body") if t not in tools]
    if not targets:
        raise FeatureError("boolean needs target bodies distinct from the tools")
    tool = k.compound([st.bodies[t] for t in tools]) if len(tools) > 1 else st.bodies[tools[0]]
    names = {k.Key(f): st.names[k.Key(f)] for t in tools for f in k.faces(st.bodies[t]) if k.Key(f) in st.names}
    keep = ctx.B(p.get("keep_tools", False))
    if not keep:
        for t in tools:
            if t not in st.refs:               # context references are never consumed
                st.remove_body(t)
    touched = ctx.apply_tool(tool, "remove" if op == "subtract" else "intersect", targets, names, record=False)
    return {"bodies": touched}


# ====================================================================== patterns
def _linear_transforms(ctx, p):
    def one(dref, dist, count):
        _, d = ctx.axis(dref)
        s = ctx.L(dist, "spacing")
        n = ctx.I(count)
        if n < 1:
            raise FeatureError("instance count must be at least 1")
        return [d * s * i for i in range(n)]
    v1 = one(p.get("direction"), p.get("distance"), p.get("count", 2))
    v2 = one(p["direction2"], p.get("distance2"), p.get("count2", 2)) if p.get("direction2") is not None else [np.zeros(3)]
    out = []
    for a in v1:
        for b in v2:
            if np.linalg.norm(a + b) > 1e-12:
                out.append(k.translation(a + b))
    return out


def _circular_transforms(ctx, p):
    o, d = ctx.axis(p.get("axis"))
    n = ctx.I(p.get("count", 2))
    if n < 1:
        raise FeatureError("instance count must be at least 1")
    total = ctx.A(p.get("angle", 360))
    full = abs(abs(total) - 2 * math.pi) < 1e-9
    step = total / n if (full or not ctx.B(p.get("equal_spacing", True))) else (total / (n - 1) if n > 1 else 0.0)
    if p.get("angle_between") is not None:
        step = ctx.A(p["angle_between"])
    return [k.rotation(o, d, step * i) for i in range(1, n)]


def _curve_transforms(ctx, p):
    wire = ctx.path(p.get("path"))
    n = ctx.I(p.get("count", 2))
    if n < 2:
        raise FeatureError("curve pattern needs at least 2 instances")
    c = BRepAdaptor_CompCurve(wire, True)
    ua = GCPnts_UniformAbscissa(c, n, 1e-7)
    if not ua.IsDone():
        raise FeatureError("could not space instances along the path")
    align = p.get("orientation", "tangent") == "tangent"
    p0, t0 = gp_Pnt(), gp_Vec()
    c.D1(ua.Parameter(1), p0, t0)
    out = []
    for i in range(2, n + 1):
        pi, ti = gp_Pnt(), gp_Vec()
        c.D1(ua.Parameter(i), pi, ti)
        t = gp_Trsf()
        if align:
            a, b = k.unit(k.arr(t0)), k.unit(k.arr(ti))
            ax = np.cross(a, b)
            if np.linalg.norm(ax) > 1e-9:
                t.SetRotation(gp_Ax1(p0, k.gdir(ax)), math.atan2(np.linalg.norm(ax), float(a @ b)))
        mv = gp_Trsf()
        mv.SetTranslation(gp_Vec(p0, pi))
        out.append(mv.Multiplied(t))
    return out


def _apply_pattern(ctx, p, trsfs):
    st = ctx.state
    if not trsfs:
        raise FeatureError("pattern has no instances")
    if p.get("features") is not None:
        fids = p["features"] if isinstance(p["features"], list) else [p["features"]]
        n = 0
        for f in fids:
            recs = st.tools.get(f)
            if not recs:
                raise FeatureError(f"feature '{f}' cannot be patterned (it adds or removes no material)")
            for rec in list(recs):
                for i, t in enumerate(trsfs):
                    mk = BRepBuilderAPI_Transform(rec.shape, t, True)
                    names = {}
                    for key, nm in rec.names.items():
                        for m in mk.Modified(key.shape):
                            names[k.Key(m)] = f"{nm}@{ctx.fid}.{i + 1}"
                    op = rec.operation
                    try:
                        ctx.apply_tool(mk.Shape(), op, rec.scope if op != "new" else None, names, record=True)
                    except FeatureError as e:
                        if "does not intersect" not in str(e):
                            raise
                    n += 1
        return {"instances": n}
    bodies = st.select(p.get("bodies"), "body")
    op = p.get("operation", "new")
    made = []
    for bid in bodies:
        src = st.bodies[bid]
        for i, t in enumerate(trsfs):
            mk = BRepBuilderAPI_Transform(src, t, True)
            names = {}
            for f in k.faces(src):
                nm = st.names.get(k.Key(f))
                for m in mk.Modified(f):
                    if nm:
                        names[k.Key(m)] = f"{nm}@{ctx.fid}.{i + 1}"
            if not st.is_solid(bid):
                nb = st.add_body(ctx.fid, mk.Shape(), st.body_names.get(bid))
                st.name_faces(mk.Shape(), ctx.fid, names)
                made.append(nb)
            else:
                made += ctx.apply_tool(mk.Shape(), "add" if op == "add" else "new", p.get("scope"), names,
                                       record=False, body_name=st.body_names.get(bid))
    return {"bodies": made}


@feature("linear_pattern")
def feat_linear_pattern(ctx, p):
    return _apply_pattern(ctx, p, _linear_transforms(ctx, p))


@feature("circular_pattern")
def feat_circular_pattern(ctx, p):
    return _apply_pattern(ctx, p, _circular_transforms(ctx, p))


@feature("curve_pattern")
def feat_curve_pattern(ctx, p):
    return _apply_pattern(ctx, p, _curve_transforms(ctx, p))


@feature("mirror")
def feat_mirror(ctx, p):
    pl = ctx.plane(p.get("plane"))
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(k.pnt(pl.origin), k.gdir(pl.normal)))
    return _apply_pattern(ctx, p, [t])


@feature("transform")
def feat_transform(ctx, p):
    st = ctx.state
    t = gp_Trsf()
    if p.get("translate") is not None:
        t = k.translation(ctx.vec(p["translate"]))
    if p.get("axis") is not None:
        o, d = ctx.axis(p["axis"])
        t = t.Multiplied(k.rotation(o, d, ctx.A(p.get("angle", 0))))
    for bid in st.select(p.get("bodies"), "body"):
        mk = BRepBuilderAPI_Transform(st.bodies[bid], t, True)
        st.rebuild([bid], [(bid, mk.Shape())], ctx.fid, [mk])
    return None


@feature("delete_body")
def feat_delete_body(ctx, p):
    for bid in ctx.state.select(p.get("bodies"), "body"):
        ctx.state.remove_body(bid)


# ====================================================================== direct editing
def _as_solid(shape):
    sol = k.solids(shape)
    if sol:
        return sol[0] if len(sol) == 1 else shape
    if shape.ShapeType() == TopAbs_SHELL:
        s = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shape)).Solid()
        return s.Reversed() if k.volume(s) < 0 else s
    shells = k.subshapes(shape, TopAbs_SHELL)
    if shells:
        s = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
        return s.Reversed() if k.volume(s) < 0 else s
    raise FeatureError("direct edit did not produce a closed body")


def _offset_faces(shape, offsets: list):
    """Offset individual faces along their normals; neighbours are extended or trimmed."""
    mo = BRepOffset_MakeOffset()
    mo.Initialize(shape, 0.0, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection, False)
    for f, d in offsets:
        mo.SetOffsetOnFace(f, float(d))
    try:
        mo.MakeOffsetShape()
    except Exception as e:
        raise FeatureError("face could not be moved (neighbouring faces cannot follow)") from e
    if not mo.IsDone():
        raise FeatureError("face could not be moved (neighbouring faces cannot follow)")
    out = _as_solid(mo.Shape())
    if not k.is_valid(out) or k.volume(out) <= 0:
        raise FeatureError("moving the face produced an invalid body")
    return out, mo


def _defeature(shape, faces):
    d = BRepAlgoAPI_Defeaturing()
    d.SetShape(shape)
    for f in faces:
        d.AddFaceToRemove(f)
    d.SetRunParallel(False)
    try:
        d.Build()
    except Exception as e:
        raise FeatureError("faces could not be removed (neighbours cannot close the gap)") from e
    if not d.IsDone():
        raise FeatureError("faces could not be removed (neighbours cannot close the gap)")
    out = d.Shape()
    remaining = {k.Key(f) for f in k.faces(out)}
    if any(k.Key(f) in remaining for f in faces):
        raise FeatureError("faces could not be removed (neighbours cannot close the gap)")
    return out, d


def _move_by_volume(shape, faces, trsf):
    """Move a hole / pocket / boss: heal the faces away, then re-apply the moved volume."""
    base, _ = _defeature(shape, faces)
    removed = _boolean(BRepAlgoAPI_Cut, [base], [shape]).Shape()
    added = _boolean(BRepAlgoAPI_Cut, [shape], [base]).Shape()
    out = base
    if k.solids(removed) and k.volume(removed) > 1e-9:
        out = _boolean(BRepAlgoAPI_Cut, [out], [k.transform(removed, trsf)]).Shape()
    if k.solids(added) and k.volume(added) > 1e-9:
        out = _boolean(BRepAlgoAPI_Fuse, [out], [k.transform(added, trsf)]).Shape()
        out, _ = k.unify(out)
    return _as_solid(out)


def _replace_with_plane(shape, face, origin, normal):
    """Re-seat a face onto a plane: extend the neighbours past it, then trim."""
    o_old, n_old = k.face_plane(face) if k.surface_type(face) == "plane" else (k.center(face), k.face_normal(face))
    m = k.unit(normal)
    if float(m @ n_old) < 0:
        m = -m
    if float(m @ n_old) < 1e-3:
        raise FeatureError("the new plane is perpendicular to the face")
    need = 0.0
    for v in k.vertices(face):
        pv = k.center(v)
        need = max(need, float((origin - pv) @ m) / float(n_old @ m))
    work, hist = shape, []
    if need > 1e-9:
        work, mo = _offset_faces(shape, [(face, need * 1.25 + 1.0)])
        hist.append(mo)
    big = k.big_plane_face(origin, m, 1e4)
    hs = BRepPrimAPI_MakeHalfSpace(big, k.pnt(origin + m * 1.0)).Solid()
    mk = _boolean(BRepAlgoAPI_Cut, [work], [hs])
    hist.append(mk)
    out = _as_solid(mk.Shape())
    if k.volume(out) <= 1e-9:
        raise FeatureError("replacing the face removes the whole body")
    return out, hist


@feature("move_face")
def feat_move_face(ctx, p):
    st = ctx.state
    faces = st.select(p.get("faces"), "face")
    mode = p.get("mode", "translate")
    for bid, fs in _group_by_body(ctx, faces).items():
        shape = st.bodies[bid]
        planar = all(k.surface_type(f) == "plane" for f in fs)
        extra, hist = {}, []
        if mode == "offset":
            d = ctx.L(p.get("distance"), "distance")
            new, mo = _offset_faces(shape, [(f, d) for f in fs])
            hist = [mo]
        elif mode == "translate":
            if p.get("vector") is not None:
                v = ctx.vec(p["vector"])
            else:
                v = ctx.axis(p.get("direction"))[1] * ctx.L(p.get("distance"), "distance")
            if planar:
                offs = [(f, float(v @ k.face_plane(f)[1])) for f in fs]
                offs = [(f, d) for f, d in offs if abs(d) > 1e-9]
                if not offs:
                    raise FeatureError("translation is parallel to the face; nothing moves")
                new, mo = _offset_faces(shape, offs)
                hist = [mo]
            else:
                t = k.translation(v)
                new = _move_by_volume(shape, fs, t)
                extra = {k.Key(k.transform(f, t)): st.names.get(k.Key(f)) for f in fs if st.names.get(k.Key(f))}
        elif mode == "rotate":
            o, d = ctx.axis(p.get("axis"))
            t = k.rotation(o, d, ctx.A(p.get("angle"), "angle"))
            if planar:
                new = shape
                for f in fs:
                    fo, fn = k.face_plane(f)
                    no = k.arr(k.pnt(fo).Transformed(t))
                    nn = k.arr(k.vec(fn).Transformed(t))
                    cur = f
                    if new is not shape:
                        cur = next((c for c in k.faces(new) if k.Key(c) == k.Key(f)), None)
                        if cur is None:
                            raise FeatureError("rotate one face at a time when they share edges")
                    new, h = _replace_with_plane(new, cur, no, nn)
                    hist += h
            else:
                new = _move_by_volume(shape, fs, t)
                extra = {k.Key(k.transform(f, t)): st.names.get(k.Key(f)) for f in fs if st.names.get(k.Key(f))}
        else:
            raise FeatureError(f"unknown move mode '{mode}'")
        if not k.is_valid(new):
            raise FeatureError("moving the face produced an invalid body")
        st.rebuild([bid], [(bid, new)], ctx.fid, hist, extra)
    return {"faces": len(faces)}


@feature("replace_face")
def feat_replace_face(ctx, p):
    st = ctx.state
    faces = st.select(p.get("faces"), "face")
    off = ctx.L(p.get("offset", 0), "offset")
    tgt = p.get("target")
    try:
        pl = ctx.plane(tgt)
    except (FeatureError, k.KernelError):
        raise FeatureError("replace face: the target must be a plane or planar face in this version")
    origin = pl.origin + pl.normal * off
    for bid, fs in _group_by_body(ctx, faces).items():
        new, hist = st.bodies[bid], []
        for f in fs:
            cur = f if new is st.bodies[bid] else next((c for c in k.faces(new) if k.Key(c) == k.Key(f)), None)
            if cur is None:
                raise FeatureError("replace one face at a time when they share edges")
            new, h = _replace_with_plane(new, cur, origin, pl.normal)
            hist += h
        if not k.is_valid(new):
            raise FeatureError("replacing the face produced an invalid body")
        st.rebuild([bid], [(bid, new)], ctx.fid, hist)
    return {"faces": len(faces)}


@feature("delete_face")
def feat_delete_face(ctx, p):
    st = ctx.state
    faces = st.select(p.get("faces"), "face")
    for bid, fs in _group_by_body(ctx, faces).items():
        new, d = _defeature(st.bodies[bid], fs)
        new = _as_solid(new)
        hist = []
        try:
            hist = [d.History()]
        except Exception:
            pass
        st.rebuild([bid], [(bid, new)], ctx.fid, hist)
    return {"faces": len(faces)}


@feature("modify_fillet")
def feat_modify_fillet(ctx, p):
    """Change the radius of (or remove) existing fillet faces, e.g. on imported geometry."""
    st = ctx.state
    faces = st.select(p.get("faces"), "face")
    remove = p.get("radius") is None or ctx.B(p.get("remove", False))
    for bid, fs in _group_by_body(ctx, faces).items():
        shape = st.bodies[bid]
        efm = k.edge_face_map(shape)
        fkeys = {k.Key(f) for f in fs}
        pairs = []       # neighbour pairs bridged by a fillet face
        for f in fs:
            nb = []
            for e in k.edges(f):
                for g in efm.get(k.Key(e), []):
                    if k.Key(g) not in fkeys and all(k.Key(g) != k.Key(x) for x in nb):
                        nb.append(g)
            for i in range(len(nb)):
                for j in range(i + 1, len(nb)):
                    ei = {k.Key(e) for e in k.edges(nb[i])}
                    if not any(k.Key(e) in ei for e in k.edges(nb[j])):
                        pairs.append((nb[i], nb[j]))
        base, d = _defeature(shape, fs)
        base = _as_solid(base)
        try:
            dh = History(d.History())
        except Exception:
            dh = History(d)
        st.rebuild([bid], [(bid, base)], ctx.fid, [dh])
        if remove:
            continue
        r = ctx.L(p.get("radius"), "radius")
        if r <= 0:
            raise FeatureError("radius must be positive")

        def image(f):
            mods = dh.modified(f)
            return mods if mods else [f]
        present = {k.Key(f) for f in k.faces(base)}
        sharp = []
        for a, b in pairs:
            for ia in image(a):
                for ib in image(b):
                    if k.Key(ia) not in present or k.Key(ib) not in present:
                        continue
                    eb = {k.Key(e) for e in k.edges(ib)}
                    for e in k.edges(ia):
                        if k.Key(e) in eb and all(k.Key(e) != k.Key(x) for x in sharp):
                            sharp.append(e)
        if not sharp:
            raise FeatureError("could not recover the sharp edge under the fillet")
        mk = BRepFilletAPI_MakeFillet(base)
        for e in sharp:
            mk.Add(r, e)
        new = _build(mk, "fillet")
        st.rebuild([bid], [(bid, new)], ctx.fid, [mk])
    return {"faces": len(faces)}
