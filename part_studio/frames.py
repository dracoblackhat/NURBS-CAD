"""Frames and weldments: structural profiles routed along sketch lines, 3D polylines or model
edges, with mitred / coped corners, gussets, end caps and a cut list.  Every member is its
own body, so a frame is an ordinary multi-body Part Studio."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe
from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace, BRepPrimAPI_MakePrism
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Pln, gp_Pnt, gp_Trsf

from . import kernel as k
from .features import Ctx, _boolean, feature
from .state import FeatureError, _axis

_XY = gp_Pln(gp_Ax3())


def _poly(pts):
    mp = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        mp.Add(gp_Pnt(float(x), float(y), 0.0))
    mp.Close()
    return BRepBuilderAPI_MakeFace(_XY, mp.Wire(), True).Face()


def _disc(r):
    e = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), k.gdir((0, 0, 1))), float(r))).Edge()
    return BRepBuilderAPI_MakeFace(_XY, BRepBuilderAPI_MakeWire(e).Wire(), True).Face()


def _rect(w, h):
    return _poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])


def _minus(a, b):
    fs = k.faces(_boolean(BRepAlgoAPI_Cut, [a], [b]).Shape())
    if len(fs) != 1:
        raise FeatureError("profile wall is thicker than the section")
    return fs[0]


def profile_face(ctx: Ctx, spec) -> tuple:
    """-> (face in the XY plane about the origin, label, bounding radius)"""
    if isinstance(spec, str):
        spec = {"sketch": spec}
    if not isinstance(spec, dict):
        raise FeatureError("frame needs a profile")
    g = lambda key, default=None: ctx.L(spec[key], key) if spec.get(key) is not None else default
    fmt = lambda v: f"{v:g}"
    t = spec.get("type")
    if "sketch" in spec:
        faces, n, sg = ctx.profile(spec)
        if len(faces) != 1:
            raise FeatureError("a custom frame profile must be one closed region")
        pl = sg.plane
        place = gp_Trsf()
        place.SetDisplacement(gp_Ax3(), gp_Ax3(k.pnt(pl.origin), k.gdir(pl.normal), k.gdir(pl.x)))
        face = k.faces(k.transform(faces[0], place.Inverted()))[0]
        label = spec.get("label", f"custom {spec['sketch']}")
    elif t in ("square_tube", "rect_tube"):
        w = g("size") if t == "square_tube" else g("width")
        h = w if t == "square_tube" else g("height")
        wall = g("wall")
        if not w or not h or not wall:
            raise FeatureError(f"{t} needs size (or width and height) and wall")
        face = _minus(_rect(w, h), _rect(w - 2 * wall, h - 2 * wall))
        label = f"{'SHS' if w == h else 'RHS'} {fmt(w)}x{fmt(h)}x{fmt(wall)}"
    elif t == "round_tube":
        d, wall = g("diameter"), g("wall")
        if not d or not wall or wall >= d / 2:
            raise FeatureError("round_tube needs diameter and a wall thinner than its radius")
        face = _minus(_disc(d / 2), _disc(d / 2 - wall))
        label = f"CHS {fmt(d)}x{fmt(wall)}"
    elif t == "round_bar":
        d = g("diameter")
        face, label = _disc(d / 2), f"Round bar {fmt(d)}"
    elif t in ("flat", "square_bar"):
        w = g("width") or g("size")
        h = g("height") or g("thickness") or w
        face, label = _rect(w, h), f"Flat {fmt(w)}x{fmt(h)}"
    elif t == "angle":
        w, h, th = g("width"), g("height", g("width")), g("thickness")
        face = _poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, -h / 2 + th), (-w / 2 + th, -h / 2 + th),
                      (-w / 2 + th, h / 2), (-w / 2, h / 2)])
        label = f"L {fmt(w)}x{fmt(h)}x{fmt(th)}"
    elif t == "channel":
        w, h, th = g("width"), g("height"), g("thickness")
        face = _poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, -h / 2 + th), (-w / 2 + th, -h / 2 + th),
                      (-w / 2 + th, h / 2 - th), (w / 2, h / 2 - th), (w / 2, h / 2), (-w / 2, h / 2)])
        label = f"U {fmt(h)}x{fmt(w)}x{fmt(th)}"
    elif t == "i_beam":
        w, h, web, fl = g("width"), g("height"), g("web"), g("flange")
        face = _poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, -h / 2 + fl), (web / 2, -h / 2 + fl),
                      (web / 2, h / 2 - fl), (w / 2, h / 2 - fl), (w / 2, h / 2), (-w / 2, h / 2),
                      (-w / 2, h / 2 - fl), (-web / 2, h / 2 - fl), (-web / 2, -h / 2 + fl), (-w / 2, -h / 2 + fl)])
        label = f"I {fmt(h)}x{fmt(w)}x{fmt(web)}/{fmt(fl)}"
    else:
        raise FeatureError(f"unknown frame profile '{t}'")
    lo, hi = k.bbox(face)
    radius = float(max(np.linalg.norm(lo[:2]), np.linalg.norm(hi[:2]), np.linalg.norm([lo[0], hi[1]]),
                       np.linalg.norm([hi[0], lo[1]])))
    return face, label, radius


def _segments(ctx: Ctx, ref) -> list:
    """-> [{"kind": "line"|"arc", "a", "b", "edge", "up"}] from sketches, 3D polylines or edges."""
    out = []
    refs = ref if isinstance(ref, list) else [ref]
    for r in refs:
        up = None
        if isinstance(r, dict) and ("segments" in r or "polyline" in r):
            pairs = [(ctx.vec(a), ctx.vec(b)) for a, b in r.get("segments", [])]
            pts = [ctx.vec(q) for q in r.get("polyline", [])]
            pairs += list(zip(pts, pts[1:]))
            edges = [BRepBuilderAPI_MakeEdge(k.pnt(a), k.pnt(b)).Edge() for a, b in pairs if np.linalg.norm(a - b) > 1e-9]
        elif isinstance(r, str) and r in ctx.state.sketches or isinstance(r, dict) and "sketch" in r:
            sid = r if isinstance(r, str) else r["sketch"]
            g = ctx.sketch(sid)
            edges = list(g.profile_edges(r.get("entities") if isinstance(r, dict) else None).values())
            up = g.plane.normal
        else:
            edges = ctx.state.select(r, "edge")
        for e in edges:
            kind = k.curve_type(e)
            if kind not in ("line", "circle"):
                raise FeatureError("frame paths must be straight lines or circular arcs")
            p = k.edge_points(e)
            out.append({"kind": "line" if kind == "line" else "arc", "a": p[0], "b": p[1], "edge": e, "up": up})
    if not out:
        raise FeatureError("frame has no path segments")
    return out


def _place(face, origin, direction, up, rotation):
    """Put the XY profile at `origin`, its normal along `direction`, its Y along `up`."""
    z = k.unit(direction)
    ref = up if up is not None else np.array([0, 0, 1.0])
    y = ref - z * float(ref @ z)
    if np.linalg.norm(y) < 1e-6:
        ref = np.array([1.0, 0, 0])
        y = ref - z * float(ref @ z)
    y = k.unit(y)
    x = np.cross(y, z)
    t = gp_Trsf()
    t.SetDisplacement(gp_Ax3(), gp_Ax3(k.pnt(origin), k.gdir(z), k.gdir(x)))
    if abs(rotation) > 1e-12:
        t = k.rotation(origin, z, rotation).Multiplied(t)
    return k.transform(face, t)


def _half_space(point, normal):
    """Solid half-space on the side `normal` points to."""
    big = k.big_plane_face(point, normal, 1e5)
    return BRepPrimAPI_MakeHalfSpace(big, k.pnt(np.asarray(point) + k.unit(normal))).Solid()


@feature("frame")
def feat_frame(ctx, p):
    st = ctx.state
    face, label, R = profile_face(ctx, p.get("profile"))
    segs = _segments(ctx, p.get("path"))
    corner = p.get("corner", "miter")
    if corner not in ("miter", "butt"):
        raise FeatureError(f"unknown corner type '{corner}'")
    rot = ctx.A(p.get("rotation", 0), "rotation")
    tol = 1e-6
    # joints: which segment ends meet
    ends = [(i, 0, s["a"]) for i, s in enumerate(segs)] + [(i, 1, s["b"]) for i, s in enumerate(segs)]
    joints = []
    for i, e, pt in ends:
        for j in joints:
            if np.linalg.norm(j["p"] - pt) < tol:
                j["m"].append((i, e))
                break
        else:
            joints.append({"p": pt, "m": [(i, e)]})

    def away(i, e):
        s = segs[i]
        if s["kind"] == "line":
            d = k.unit(s["b"] - s["a"])
            return d if e == 0 else -d
        c = BRepAdaptor_Curve(s["edge"])
        from OCP.gp import gp_Vec
        pt, tv = gp_Pnt(), gp_Vec()
        c.D1(c.FirstParameter() if e == 0 else c.LastParameter(), pt, tv)
        d = k.unit(k.arr(tv))
        return d if e == 0 else -d

    # per member-end treatment
    ext = {(i, e): 0.0 for i, e, _ in ends}
    cuts = {i: [] for i in range(len(segs))}          # ("plane", point, normal) | ("cope", [member ids])
    angles = {(i, e): 0.0 for i, e, _ in ends}
    notes = {(i, e): "square" for i, e, _ in ends}
    for j in joints:
        m = sorted(j["m"])
        if len(m) < 2:
            continue
        if len(m) == 2 and all(segs[i]["kind"] == "line" for i, _ in m):
            (i1, e1), (i2, e2) = m
            u1, u2 = away(i1, e1), away(i2, e2)
            cosphi = float(np.clip(u1 @ u2, -1, 1))
            phi = math.acos(cosphi)
            if phi < 1e-6:
                raise FeatureError("two frame segments overlap")
            if corner == "miter" or abs(phi - math.pi) < 1e-9:
                x = R / math.tan(phi / 2) if phi < math.pi - 1e-9 else 0.0
                n = k.unit(u1 - u2)
                for (i, e), sgn in (((i1, e1), -1.0), ((i2, e2), 1.0)):
                    ext[(i, e)] = x
                    if x > 0:
                        cuts[i].append(("plane", j["p"], n * sgn))
                        angles[(i, e)] = 90.0 - math.degrees(phi) / 2
                        notes[(i, e)] = "miter"
                continue
        if any(segs[i]["kind"] == "arc" for i, _ in m):
            continue                                  # tangent arc joints need no trimming
        # butt / multi-member joints: earlier members run through, later ones are coped onto them
        for n_, (i, e) in enumerate(m):
            reach = 0.0                               # far side of the other members' sections
            for (q, qe) in m:
                if (q, qe) == (i, e):
                    continue
                lo, hi = k.bbox(_place(face, j["p"], away(q, qe), segs[q]["up"], rot))
                for cx in (lo[0], hi[0]):
                    for cy in (lo[1], hi[1]):
                        for cz in (lo[2], hi[2]):
                            reach = max(reach, float((np.array([cx, cy, cz]) - j["p"]) @ (-away(i, e))))
            ext[(i, e)] = reach
            if n_ > 0:
                cuts[i].append(("cope", [q for q, _ in m[:n_]]))
                notes[(i, e)] = "cope"
            else:
                notes[(i, e)] = "run-through"

    raw = {}
    for i, s in enumerate(segs):
        if s["kind"] == "line":
            d = k.unit(s["b"] - s["a"])
            start = s["a"] - d * ext[(i, 0)]
            length = float(np.linalg.norm(s["b"] - s["a"])) + ext[(i, 0)] + ext[(i, 1)]
            prof = _place(face, start, d, s["up"], rot)
            raw[i] = BRepPrimAPI_MakePrism(prof, k.vec(d * length)).Shape()
        else:
            d = away(i, 0)
            prof = _place(face, s["a"], d, s["up"], rot)
            mk = BRepOffsetAPI_MakePipe(BRepBuilderAPI_MakeWire(s["edge"]).Wire(), prof)
            mk.Build()
            if not mk.IsDone():
                raise FeatureError("could not sweep the profile along an arc segment")
            raw[i] = mk.Shape()
    made, records = [], []
    final = {}
    for i, s in enumerate(segs):
        shape = raw[i]
        for c in cuts[i]:
            if c[0] == "plane":
                shape = _boolean(BRepAlgoAPI_Cut, [shape], [_half_space(c[1], c[2])]).Shape()
            else:
                # cope against the outer envelope of the earlier members
                tools = [_envelope(final.get(q, raw[q])) for q in c[1]]
                shape = _boolean(BRepAlgoAPI_Cut, [shape], tools).Shape()
        sol = [x for x in k.solids(shape) if k.volume(x) > 1e-9]
        if not sol:
            raise FeatureError("a frame member is trimmed away completely")
        if len(sol) > 1:      # keep the piece on the member's own segment
            mid = (s["a"] + s["b"]) / 2
            sol = [min(sol, key=lambda x: k.distance(k.vertex(mid), x))]
        final[i] = sol[0]
    for i, s in enumerate(segs):
        bid = st.add_body(f"{ctx.fid}_m{i + 1}", final[i], f"{label} #{i + 1}")
        st.name_faces(final[i], bid)
        made.append(bid)
        rec = {"kind": "member", "body": bid, "profile": label, "segment": s["kind"],
               "axis": k.unit(s["b"] - s["a"]).tolist() if s["kind"] == "line" else None,
               "path_length": k.length_of(s["edge"]),
               "ends": [notes[(i, 0)], notes[(i, 1)]], "end_angles": [angles[(i, 0)], angles[(i, 1)]]}
        records.append(rec)
    st.frames[ctx.fid] = records
    return {"bodies": made, "members": len(made), "profile": label}


def _envelope(solid):
    """Solid with internal voids filled (outer skin of a tube), so copes follow the outside."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepClass3d import BRepClass3d
    try:
        s = k.solids(solid)[0]
        outer = BRepClass3d.OuterShell_s(s)
        # a prismatic tube has one shell; fill it by rebuilding faces from outer wires only
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
        sew = BRepBuilderAPI_Sewing(1e-6)
        hole_edges = set()
        for f in k.faces(outer):
            ow = BRepTools.OuterWire_s(f)
            for w in k.wires(f):
                if not w.IsSame(ow):
                    hole_edges |= {k.Key(e) for e in k.edges(w)}
        n = 0
        for f in k.faces(outer):
            ow = BRepTools.OuterWire_s(f)
            if any(k.Key(e) in hole_edges for e in k.edges(ow)) and len(k.wires(f)) == 1:
                continue                                  # inner wall of the tube
            if k.surface_type(f) == "plane" and len(k.wires(f)) > 1:
                o, nrm = k.face_plane(f)
                f = BRepBuilderAPI_MakeFace(gp_Pln(k.pnt(o), k.gdir(nrm)), ow, True).Face()
            sew.Add(f)
            n += 1
        sew.Perform()
        from OCP.TopAbs import TopAbs_SHELL
        shells = k.subshapes(sew.SewedShape(), TopAbs_SHELL)
        if len(shells) == 1 and sew.NbFreeEdges() == 0:
            out = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
            out = out.Reversed() if k.volume(out) < 0 else out
            if k.is_valid(out) and k.volume(out) >= k.volume(s) - 1e-9:
                return out
    except Exception:
        pass
    return solid


@feature("gusset")
def feat_gusset(ctx, p):
    """Triangular plate welded into the corner between two planar faces."""
    st = ctx.state
    f1 = st.select(p.get("face1"), "face")[0]
    f2 = st.select(p.get("face2"), "face")[0]
    (o1, n1), (o2, n2) = k.face_plane(f1), k.face_plane(f2)
    l = np.cross(n1, n2)
    if np.linalg.norm(l) < 1e-6:
        raise FeatureError("gusset faces are parallel")
    l = k.unit(l)
    # a point on the intersection line of the two planes
    A = np.array([n1, n2, l])
    P = np.linalg.solve(A, np.array([float(n1 @ o1), float(n2 @ o2), 0.0]))
    pos = (float((k.center(f1) - P) @ l) + float((k.center(f2) - P) @ l)) / 2 + ctx.L(p.get("offset", 0), "offset")
    O = P + l * pos
    a = np.cross(l, n1); a = a if float(a @ n2) > 0 else -a
    b = np.cross(l, n2); b = b if float(b @ n1) > 0 else -b
    s1 = ctx.L(p.get("size1", p.get("size")), "size")
    s2 = ctx.L(p.get("size2", p.get("size")), "size")
    th = ctx.L(p.get("thickness"), "thickness")
    if min(s1, s2, th) <= 0:
        raise FeatureError("gusset size and thickness must be positive")
    base = O - l * th / 2
    wire = BRepBuilderAPI_MakePolygon(k.pnt(base), k.pnt(base + a * s1), k.pnt(base + b * s2), True).Wire()
    solid = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire, True).Face(), k.vec(l * th)).Shape()
    solid = k.solids(solid)[0]
    solid = solid.Reversed() if k.volume(solid) < 0 else solid
    bid = st.add_body(ctx.fid, solid, "Gusset")
    st.name_faces(solid, ctx.fid)
    st.frames[ctx.fid] = [{"kind": "plate", "body": bid, "profile": f"Gusset plate {th:g}", "size": [s1, s2, th]}]
    return {"bodies": [bid]}


@feature("end_cap")
def feat_end_cap(ctx, p):
    """Plates closing the open ends of tube members."""
    st = ctx.state
    th = ctx.L(p.get("thickness"), "thickness")
    if th <= 0:
        raise FeatureError("thickness must be positive")
    made, recs = [], []
    for f in st.select(p.get("faces"), "face"):
        if k.surface_type(f) != "plane":
            raise FeatureError("end caps go on planar end faces")
        o, n = k.face_plane(f)
        outer = BRepTools.OuterWire_s(f)
        plate = BRepBuilderAPI_MakeFace(gp_Pln(k.pnt(o), k.gdir(n)), outer, True).Face()
        solid = k.solids(BRepPrimAPI_MakePrism(plate, k.vec(n * th)).Shape())[0]
        solid = solid.Reversed() if k.volume(solid) < 0 else solid
        bid = st.add_body(ctx.fid, solid, "End cap")
        st.name_faces(solid, bid)
        made.append(bid)
        recs.append({"kind": "plate", "body": bid, "profile": f"End cap plate {th:g}", "area": k.area(plate)})
    st.frames[ctx.fid] = recs
    return {"bodies": made}


def _member_length(shape, axis):
    v = np.array([k.center(x) for x in k.vertices(shape)])
    s = v @ np.asarray(axis)
    return float(s.max() - s.min())


def cut_list(state) -> list:
    """Bill of cut stock: identical members grouped, with cut length (longest point to longest
    point along the member), end treatment and totals.  Reads current geometry, so later
    cuts and trims are reflected."""
    groups = {}
    for fid, recs in state.frames.items():
        for r in recs:
            if r["body"] not in state.bodies:
                continue
            shape = state.bodies[r["body"]]
            if r["kind"] == "member":
                length = _member_length(shape, r["axis"]) if r["axis"] is not None else r["path_length"]
                ang = tuple(sorted(round(a, 3) for a in r["end_angles"]))
                key = ("member", r["profile"], round(length, 3), ang, tuple(sorted(r["ends"])))
                desc = {"item": r["profile"], "kind": "member", "length": round(length, 3),
                        "end_angles_deg": list(ang), "ends": sorted(r["ends"]), "curved": r["segment"] == "arc"}
            else:
                lo, hi = k.bbox(shape)
                key = ("plate", r["profile"], round(k.volume(shape), 3))
                desc = {"item": r["profile"], "kind": "plate", "volume": round(k.volume(shape), 3)}
            g = groups.setdefault(key, {**desc, "quantity": 0, "bodies": []})
            g["quantity"] += 1
            g["bodies"].append(r["body"])
    rows = sorted(groups.values(), key=lambda g: (g["kind"], g["item"], -g.get("length", 0)))
    for g in rows:
        if g["kind"] == "member":
            g["total_length"] = round(g["length"] * g["quantity"], 3)
    return rows
