"""Sheet metal.  The model is kept as flat walls joined by bends, all drawn in one flat
coordinate system.  The folded solid and the flat pattern are both generated from that
single description on every regeneration, so they can never disagree.

Bend allowance: BA = angle * (inner_radius + K * thickness), K being the neutral-fibre factor.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools
from OCP.GC import GC_MakeArcOfCircle
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Circ, gp_Pln, gp_Pnt, gp_Trsf
from OCP.TopAbs import TopAbs_IN, TopAbs_ON

from . import kernel as k
from .features import Ctx, _boolean, _through_length, feature
from .state import FeatureError


@dataclass
class Wall:
    id: str
    face: object                 # planar face at z = 0 in flat coordinates
    trsf: gp_Trsf                # flat (x, y, z in [0, t]) -> folded model space
    kind: str = "wall"           # wall | flange | hem


@dataclass
class Bend:
    id: str
    parent: str
    child: str
    a: np.ndarray                # bend start line end points on the parent edge (flat 2D)
    b: np.ndarray
    d: np.ndarray                # unit 2D direction leaving the parent
    angle: float
    radius: float
    up: bool
    k_factor: float
    allowance: float


@dataclass
class SheetModel:
    id: str
    thickness: float
    radius: float
    k_factor: float
    corner_relief: dict
    walls: dict = field(default_factory=dict)
    bends: list = field(default_factory=list)

    def clone(self):
        return SheetModel(self.id, self.thickness, self.radius, self.k_factor, dict(self.corner_relief),
                          {i: copy.copy(w) for i, w in self.walls.items()}, list(self.bends))


# ---------------------------------------------------------------------- 2D helpers (flat space)
def _p3(p, z=0.0):
    return gp_Pnt(float(p[0]), float(p[1]), float(z))


_FLAT = gp_Pln(gp_Ax3())


def _poly_face(pts):
    mp = BRepBuilderAPI_MakePolygon()
    for p in pts:
        mp.Add(_p3(p))
    mp.Close()
    f = BRepBuilderAPI_MakeFace(_FLAT, mp.Wire(), True).Face()
    return f if k.face_normal(f)[2] > 0 else BRepBuilderAPI_MakeFace(_FLAT, k.wires(f.Reversed())[0], True).Face()


def _circle_face(c, r):
    e = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(_p3(c), k.gdir((0, 0, 1))), float(r))).Edge()
    return BRepBuilderAPI_MakeFace(_FLAT, BRepBuilderAPI_MakeWire(e).Wire(), True).Face()


def _in_face(face, p) -> bool:
    return BRepClass_FaceClassifier(face, _p3(p), 1e-7).State() == TopAbs_IN


def _cut2d(face, tools):
    out = _boolean(BRepAlgoAPI_Cut, [face], tools).Shape()
    fs = k.faces(out)
    if not fs:
        raise FeatureError("the cut removes a whole sheet-metal wall")
    return max(fs, key=k.area) if len(fs) > 1 else fs[0]


def _boundary_edges(face):
    """Straight outer-boundary edges of a wall: [(a, b, outward d, edge)]."""
    out = []
    for e in k.edges(BRepTools.OuterWire_s(face)):
        if k.curve_type(e) != "line":
            continue
        p = k.edge_points(e)
        a, b = p[0][:2], p[1][:2]
        u = (b - a) / np.linalg.norm(b - a)
        d = np.array([u[1], -u[0]])
        mid = (a + b) / 2
        h = max(1e-4, 1e-4 * float(np.linalg.norm(b - a)))
        if _in_face(face, mid + d * h):
            d = -d
        out.append((a, b, d, e))
    return out


# ---------------------------------------------------------------------- build folded + flat
def _relieved_faces(model: SheetModel) -> dict:
    """Wall faces with automatic corner reliefs applied where two bends meet at a wall corner."""
    faces = {wid: w.face for wid, w in model.walls.items()}
    cr = model.corner_relief or {}
    kind = cr.get("type", "none")
    if kind == "none":
        return faces
    by_parent = {}
    for bd in model.bends:
        by_parent.setdefault(bd.parent, []).append(bd)
    for wid, bends in by_parent.items():
        corners = []
        for i in range(len(bends)):
            for j in range(i + 1, len(bends)):
                for p in (bends[i].a, bends[i].b):
                    for q in (bends[j].a, bends[j].b):
                        if np.linalg.norm(p - q) < 1e-6 and abs(float(bends[i].d @ bends[j].d)) < 0.999:
                            corners.append((p, max(bends[i].radius, bends[j].radius)))
        tools = []
        for c, r in corners:
            size = cr.get("size") or 2.0 * (model.thickness + r)
            if kind == "circular":
                tools.append(_circle_face(c, size / 2))
            else:
                h = size / 2
                tools.append(_poly_face([c + (-h, -h), c + (h, -h), c + (h, h), c + (-h, h)]))
        if tools:
            faces[wid] = _cut2d(faces[wid], tools)
    return faces


def _bend_solid(model: SheetModel, bd: Bend):
    """Bend region in the parent's flat frame: the edge cross-section revolved about the bend axis."""
    t = model.thickness
    rect = BRepBuilderAPI_MakePolygon(_p3(bd.a, 0), _p3(bd.b, 0), _p3(bd.b, t), _p3(bd.a, t), True).Wire()
    face = BRepBuilderAPI_MakeFace(rect, True).Face()
    ax, ang = _bend_axis(model, bd)
    s = BRepPrimAPI_MakeRevol(face, ax, ang, True).Shape()
    sol = k.solids(s)[0]
    return sol.Reversed() if k.volume(sol) < 0 else sol


def _bend_axis(model, bd):
    w = np.cross(np.array([bd.d[0], bd.d[1], 0.0]), [0, 0, 1.0])          # rotation about w lifts d toward +z
    z = model.thickness + bd.radius if bd.up else -bd.radius
    return gp_Ax1(_p3(bd.a, z), k.gdir(w)), (bd.angle if bd.up else -bd.angle)


def build_folded(model: SheetModel):
    """-> (solid, {Key(face): name}) with wall faces named <wall>.top / <wall>.bottom."""
    t = model.thickness
    faces = _relieved_faces(model)
    parts = []
    for wid, w in model.walls.items():
        prism = BRepPrimAPI_MakePrism(faces[wid], k.vec((0, 0, t))).Shape()
        parts.append(k.transform(prism, w.trsf))
    for bd in model.bends:
        parts.append(k.transform(_bend_solid(model, bd), model.walls[bd.parent].trsf))
    if len(parts) == 1:
        shape = parts[0]
    else:
        fu = BRepAlgoAPI_Fuse()
        fu.SetArguments(k.tlist(parts[:1]))
        fu.SetTools(k.tlist(parts[1:]))
        fu.SetFuzzyValue(1e-6)
        fu.Build()
        if not fu.IsDone():
            raise FeatureError("could not assemble the folded sheet-metal part")
        shape, _ = k.unify(fu.Shape())
    sol = k.solids(shape)
    if len(sol) != 1:
        raise FeatureError("sheet-metal walls collide or are disconnected")
    solid = sol[0]
    names = {}
    for f in k.faces(solid):
        if k.surface_type(f) != "plane":
            continue
        c = k.point_on_face(f)
        for wid, w in model.walls.items():
            q = k.arr(k.pnt(c).Transformed(w.trsf.Inverted()))
            side = "bottom" if abs(q[2]) < 1e-6 else ("top" if abs(q[2] - t) < 1e-6 else None)
            if side and BRepClass_FaceClassifier(faces[wid], _p3(q), 1e-6).State() in (TopAbs_IN, TopAbs_ON):
                nrm = k.arr(k.vec(k.face_normal(f)).Transformed(w.trsf.Inverted()))
                if abs(abs(nrm[2]) - 1) < 1e-6:
                    names[k.Key(f)] = f"{wid}.{side}"
                    break
    return solid, names


def build_flat(model: SheetModel) -> dict:
    """Flat pattern: outline face, bend lines and totals, in flat coordinates (mm)."""
    faces = _relieved_faces(model)
    parts = list(faces.values())
    lines = []
    for bd in model.bends:
        ba = bd.allowance
        parts.append(_poly_face([bd.a, bd.b, bd.b + bd.d * ba, bd.a + bd.d * ba]))
        lines.append({"id": bd.id, "from_wall": bd.parent, "to_wall": bd.child,
                      "start": (bd.a + bd.d * ba / 2).tolist(), "end": (bd.b + bd.d * ba / 2).tolist(),
                      "tangent_lines": [[bd.a.tolist(), bd.b.tolist()],
                                        [(bd.a + bd.d * ba).tolist(), (bd.b + bd.d * ba).tolist()]],
                      "angle_deg": math.degrees(bd.angle), "direction": "up" if bd.up else "down",
                      "inner_radius": bd.radius, "k_factor": bd.k_factor, "bend_allowance": ba,
                      "bend_deduction": 2 * (bd.radius + model.thickness) * math.tan(min(bd.angle, math.pi / 2) / 2) - ba
                      if bd.angle <= math.pi / 2 + 1e-9 else None,
                      "length": float(np.linalg.norm(bd.b - bd.a))})
    total = sum(k.area(f) for f in parts)
    if len(parts) == 1:
        shape = parts[0]
    else:
        fu = BRepAlgoAPI_Fuse()
        fu.SetArguments(k.tlist(parts[:1]))
        fu.SetTools(k.tlist(parts[1:]))
        fu.Build()
        shape, _ = k.unify(fu.Shape())
    area = k.area(shape)
    lo, hi = k.bbox(shape)
    loops = []
    for f in k.faces(shape):
        outer = BRepTools.OuterWire_s(f)
        for w in k.wires(f):
            segs = []
            for e in k.edges(w):
                c = BRepAdaptor_Curve(e)
                kind = k.curve_type(e)
                if kind == "line":
                    p = k.edge_points(e)
                    segs.append({"type": "line", "points": [p[0][:2].tolist(), p[1][:2].tolist()]})
                elif kind == "circle":
                    ci = c.Circle()
                    cen = k.arr(ci.Location())[:2].tolist()
                    a0, a1 = c.FirstParameter(), c.LastParameter()
                    pts = k.edge_points(e, 3)
                    full = abs(a1 - a0 - 2 * math.pi) < 1e-9
                    ang = [math.degrees(math.atan2(q[1] - cen[1], q[0] - cen[0])) for q in pts]
                    ccw = ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[1][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[1][0])) > 0
                    segs.append({"type": "circle" if full else "arc", "center": cen, "radius": ci.Radius(),
                                 "start_angle": ang[0] if ccw else ang[2], "end_angle": ang[2] if ccw else ang[0]})
                else:
                    segs.append({"type": "polyline", "points": [q[:2].tolist() for q in k.edge_points(e, 33)]})
            loops.append({"outer": bool(w.IsSame(outer)), "segments": segs})
    return {"model": model.id, "shape": shape, "area": area, "overlap": bool(total - area > 1e-6),
            "size": [float(hi[0] - lo[0]), float(hi[1] - lo[1])], "origin": [float(lo[0]), float(lo[1])],
            "thickness": model.thickness, "bend_lines": lines, "loops": loops}


def write_dxf(flat: dict, path: str):
    """Minimal DXF (R12): OUTLINE, BEND_UP and BEND_DOWN layers."""
    out = ["0", "SECTION", "2", "ENTITIES"]

    def line(p, q, layer):
        out.extend(["0", "LINE", "8", layer, "10", f"{p[0]:.6f}", "20", f"{p[1]:.6f}", "30", "0.0",
                    "11", f"{q[0]:.6f}", "21", f"{q[1]:.6f}", "31", "0.0"])
    for loop in flat["loops"]:
        for s in loop["segments"]:
            if s["type"] == "line":
                line(s["points"][0], s["points"][1], "OUTLINE")
            elif s["type"] == "circle":
                out.extend(["0", "CIRCLE", "8", "OUTLINE", "10", f"{s['center'][0]:.6f}", "20", f"{s['center'][1]:.6f}",
                            "30", "0.0", "40", f"{s['radius']:.6f}"])
            elif s["type"] == "arc":
                out.extend(["0", "ARC", "8", "OUTLINE", "10", f"{s['center'][0]:.6f}", "20", f"{s['center'][1]:.6f}",
                            "30", "0.0", "40", f"{s['radius']:.6f}", "50", f"{s['start_angle']:.6f}",
                            "51", f"{s['end_angle']:.6f}"])
            else:
                for p, q in zip(s["points"], s["points"][1:]):
                    line(p, q, "OUTLINE")
    for b in flat["bend_lines"]:
        line(b["start"], b["end"], "BEND_UP" if b["direction"] == "up" else "BEND_DOWN")
    out.extend(["0", "ENDSEC", "0", "EOF"])
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return str(path)


# ---------------------------------------------------------------------- features
def _commit(ctx, model: SheetModel, new=False):
    st = ctx.state
    solid, names = build_folded(model)
    if not k.is_valid(solid):
        raise FeatureError("sheet-metal part is not a valid solid (do flanges collide?)")
    flat = build_flat(model)
    if flat["overlap"]:
        raise FeatureError("flat pattern overlaps itself; shorten or re-order the flanges")
    st.sheets[model.id] = model
    if new:
        st.bodies[model.id] = solid
        st.body_names[model.id] = f"Sheet metal {len(st.sheets)}"
        st.name_faces(solid, ctx.fid, names)
    else:
        st.rebuild([model.id], [(model.id, solid)], ctx.fid, [], names)
    return {"model": model.id, "flat_area": flat["area"], "flat_size": flat["size"], "volume": k.volume(solid),
            "bends": len(model.bends)}


def _model(ctx, p) -> SheetModel:
    st = ctx.state
    mid = p.get("model")
    if mid is None:
        if len(st.sheets) != 1:
            raise FeatureError("say which sheet-metal model this applies to")
        mid = next(iter(st.sheets))
    if mid not in st.sheets or mid not in st.bodies:
        raise FeatureError(f"no sheet-metal model '{mid}'")
    return st.sheets[mid].clone()


@feature("sheet_metal")
def feat_sheet_metal(ctx, p):
    """Base wall from a closed sketch profile.  Sets thickness, default bend radius and K-factor."""
    faces, n, g = ctx.profile(p.get("profile"))
    if len(faces) != 1 or g is None:
        raise FeatureError("the sheet-metal base needs one closed sketch region")
    t = ctx.L(p.get("thickness"), "thickness")
    r = ctx.L(p.get("bend_radius", t), "bend radius")
    kf = ctx.B(False) or float(_num(ctx, p.get("k_factor", 0.44)))
    if t <= 0 or r <= 0 or not 0 <= kf <= 1:
        raise FeatureError("thickness and bend radius must be positive and the K-factor within 0..1")
    pl = g.plane
    origin = pl.origin - pl.normal * t if ctx.B(p.get("flip", False)) else pl.origin
    place = gp_Trsf()
    place.SetDisplacement(gp_Ax3(), gp_Ax3(k.pnt(origin), k.gdir(pl.normal), k.gdir(pl.x)))
    flat_face = k.faces(k.transform(faces[0], place.Inverted()))[0]
    if ctx.B(p.get("flip", False)):
        flat_face = k.faces(k.transform(flat_face, k.translation((0, 0, -k.center(flat_face)[2]))))[0]
    cr = p.get("corner_relief", {"type": "circular"})
    cr = {"type": cr} if isinstance(cr, str) else dict(cr)
    if cr.get("type") not in ("none", "circular", "square"):
        raise FeatureError(f"unknown corner relief '{cr.get('type')}'")
    if cr.get("size") is not None:
        cr["size"] = ctx.L(cr["size"], "corner relief size")
    if ctx.fid in ctx.state.bodies:
        raise FeatureError(f"body id '{ctx.fid}' is taken")
    model = SheetModel(ctx.fid, t, r, kf, cr, {ctx.fid: Wall(ctx.fid, flat_face, place)}, [])
    return _commit(ctx, model, new=True)


def _num(ctx, v):
    from . import expressions as ex
    try:
        return ex.number(v, ctx.state.variables)
    except ex.ExpressionError as e:
        raise FeatureError(str(e)) from e


def _locate_edges(ctx, model: SheetModel, ref) -> list:
    """-> [(wall id, a, b, d)] for edge references on the folded body or explicit wall picks."""
    refs = ref if isinstance(ref, list) and not (ref and isinstance(ref[0], (int, float))) else [ref]
    out = []
    t = model.thickness
    for r in refs:
        if isinstance(r, dict) and "wall" in r:
            w = model.walls.get(r["wall"])
            if w is None:
                raise FeatureError(f"no sheet-metal wall '{r['wall']}'")
            cands = _boundary_edges(w.face)
            if "flat_point" in r:
                q = np.array([ctx.L(c) for c in r["flat_point"]], float)
            elif "near" in r:
                q = k.arr(k.pnt(ctx.vec(r["near"])).Transformed(w.trsf.Inverted()))[:2]
            else:
                raise FeatureError("wall edge pick needs 'near' or 'flat_point'")
            a, b, d, e = min(cands, key=lambda c: k.distance(k.vertex((q[0], q[1], 0)), c[3]))
            out.append((w.id, a, b, d))
            continue
        for e3 in ctx.state.select(r, "edge"):
            pts = k.edge_points(e3)
            hit = None
            for w in model.walls.values():
                inv = w.trsf.Inverted()
                q = [k.arr(k.pnt(pp).Transformed(inv)) for pp in pts]
                if not all(abs(v[2]) < 1e-6 or abs(v[2] - t) < 1e-6 for v in q):
                    continue
                for a, b, d, e in _boundary_edges(w.face):
                    if all(k.distance(k.vertex((v[0], v[1], 0)), e) < 1e-6 for v in q):
                        hit = (w.id, a, b, d)
                        break
                if hit:
                    break
            if hit is None:
                raise FeatureError("selected edge is not a straight outer edge of a sheet-metal wall")
            if not any(h[0] == hit[0] and np.allclose(h[1], hit[1]) and np.allclose(h[2], hit[2]) for h in out):
                out.append(hit)
    if not out:
        raise FeatureError("no sheet-metal edges selected")
    return out


def _add_flange(ctx, model, wid, a, b, d, length, angle, radius, up, kf, off1, off2, relief, child_id, kind):
    t = model.thickness
    u = (b - a) / np.linalg.norm(b - a)
    width = float(np.linalg.norm(b - a))
    if off1 < 0 or off2 < 0 or off1 + off2 >= width - 1e-9:
        raise FeatureError("flange offsets leave no width")
    a2, b2 = a + u * off1, b - u * off2
    ba = angle * (radius + kf * t)
    parent = model.walls[wid]
    # bend reliefs beside a flange that stops short of the edge end
    rtype = relief.get("type", "rectangular")
    if rtype != "none":
        rw, rd = relief.get("width", t), relief.get("depth", t)
        tools = []
        for end, sgn, off in ((a2, -1.0, off1), (b2, 1.0, off2)):
            if off <= 1e-9:
                continue
            w_ = min(rw, off)
            p0, p1 = end, end + u * sgn * w_
            if rtype == "obround":
                tools.append(_poly_face([p0 + d * 1e-3, p1 + d * 1e-3, p1 - d * (rd - w_ / 2), p0 - d * (rd - w_ / 2)])
                             if rd > w_ / 2 else _poly_face([p0 + d * 1e-3, p1 + d * 1e-3, p1 - d * 1e-3, p0 - d * 1e-3]))
                tools.append(_circle_face((p0 + p1) / 2 - d * max(rd - w_ / 2, 0.0), w_ / 2))
            else:
                tools.append(_poly_face([p0 + d * 1e-3, p1 + d * 1e-3, p1 - d * rd, p0 - d * rd]))
        if tools:
            parent.face = _cut2d(parent.face, tools)
    child_face = _poly_face([a2 + d * ba, b2 + d * ba, b2 + d * (ba + length), a2 + d * (ba + length)])
    bd = Bend(child_id, wid, child_id, a2, b2, d, angle, radius, up, kf, ba)
    ax, ang = _bend_axis(model, bd)
    rot = gp_Trsf()
    rot.SetRotation(ax, ang)
    shift = k.translation((-d[0] * ba, -d[1] * ba, 0.0))
    model.walls[child_id] = Wall(child_id, child_face, parent.trsf.Multiplied(rot.Multiplied(shift)), kind)
    model.bends.append(bd)
    outer = radius + t
    return {"wall": child_id, "bend_allowance": ba, "width": float(np.linalg.norm(b2 - a2)),
            "outside_height": outer + length if abs(angle - math.pi / 2) < 1e-9 else None}


def _flange_like(ctx, p, kind):
    model = _model(ctx, p)
    t = model.thickness
    length = ctx.L(p.get("length"), "length")
    if length <= 0:
        raise FeatureError("length must be positive")
    kf = float(_num(ctx, p["k_factor"])) if p.get("k_factor") is not None else model.k_factor
    up = str(p.get("direction", "up")).lower() != "down"
    if kind == "hem":
        angle = math.pi
        style = p.get("style", "open")
        if style == "open":
            gap = ctx.L(p.get("gap", t), "gap")
        elif style == "closed":
            gap = 0.02 * t
        else:
            raise FeatureError(f"unknown hem style '{style}'")
        if gap <= 0:
            raise FeatureError("hem gap must be positive")
        radius = gap / 2
    else:
        angle = ctx.A(p.get("angle", 90), "angle")
        if not 1e-6 < angle < math.pi - 1e-6:
            raise FeatureError("flange angle must be between 0 and 180 degrees (use a hem for 180)")
        radius = ctx.L(p["bend_radius"], "bend radius") if p.get("bend_radius") is not None else model.radius
        if radius <= 0:
            raise FeatureError("bend radius must be positive")
    relief = p.get("relief", {})
    relief = {"type": relief} if isinstance(relief, str) else dict(relief)
    if relief.get("type", "rectangular") not in ("none", "rectangular", "obround"):
        raise FeatureError(f"unknown bend relief '{relief.get('type')}'")
    for key in ("width", "depth"):
        if relief.get(key) is not None:
            relief[key] = ctx.L(relief[key], f"relief {key}")
    off1 = ctx.L(p.get("offset_start", 0), "offset")
    off2 = ctx.L(p.get("offset_end", 0), "offset")
    picks = _locate_edges(ctx, model, p.get("edges"))
    info = []
    for i, (wid, a, b, d) in enumerate(picks):
        cid = ctx.fid if len(picks) == 1 else f"{ctx.fid}_{i + 1}"
        if cid in model.walls:
            raise FeatureError(f"wall id '{cid}' already exists")
        info.append(_add_flange(ctx, model, wid, a, b, d, length, angle, radius, up, kf, off1, off2, relief, cid, kind))
    out = _commit(ctx, model)
    out["flanges"] = info
    return out


@feature("flange")
def feat_flange(ctx, p):
    """Edge flange: bend + wall on straight edges of existing walls."""
    return _flange_like(ctx, p, "flange")


@feature("hem")
def feat_hem(ctx, p):
    """Hem: the edge folded 180 degrees back on itself (open with a gap, or closed)."""
    return _flange_like(ctx, p, "hem")


@feature("sheet_metal_cut")
def feat_sheet_metal_cut(ctx, p):
    """Cut a sketch profile through the sheet, normal to each wall it hits.  The cut is applied
    to the walls themselves, so it shows in the folded part and the flat pattern alike."""
    model = _model(ctx, p)
    faces, n, g = ctx.profile(p.get("profile"))
    Lg = _through_length(ctx, k.center(faces[0]))
    tools = []
    for f in faces:
        base = k.transform(f, k.translation(-n * Lg))
        tools += k.solids(BRepPrimAPI_MakePrism(base, k.vec(n * 2 * Lg)).Shape())
    tool = tools[0] if len(tools) == 1 else k.compound(tools)
    only = p.get("walls")
    hit = 0
    t = model.thickness
    for wid, w in model.walls.items():
        if only and wid not in only:
            continue
        local = k.transform(tool, w.trsf.Inverted())
        mid = k.transform(w.face, k.translation((0, 0, t / 2)))
        if k.distance(mid, local) > 1e-7:
            continue
        res = _boolean(BRepAlgoAPI_Cut, [mid], [local]).Shape()
        fs = k.faces(res)
        if not fs:
            raise FeatureError(f"the cut removes wall '{wid}' entirely")
        if abs(sum(k.area(x) for x in fs) - k.area(w.face)) < 1e-9:
            continue
        if len(fs) > 1:
            raise FeatureError(f"the cut splits wall '{wid}' in two")
        w.face = k.faces(k.transform(fs[0], k.translation((0, 0, -t / 2))))[0]
        hit += 1
    if not hit:
        raise FeatureError("the cut profile does not hit any sheet-metal wall")
    out = _commit(ctx, model)
    out["walls_cut"] = hit
    return out
