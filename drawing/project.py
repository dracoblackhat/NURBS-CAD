"""Model -> 2D geometry: hidden-line projection, section cuts and hole detection (OpenCascade)."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_REVERSED

from part_studio import kernel as k

# name -> (direction towards the viewer, sheet-right direction); model Z is up
ORIENTATIONS = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "back": ((0, 1, 0), (-1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "iso": ((1, -1, 1), (1, 1, 0)),
    "isometric": ((1, -1, 1), (1, 1, 0)),
    "iso_back": ((-1, 1, 1), (-1, -1, 0)),
    "dimetric": ((1, -1, 0.5), (1, 1, 0)),
    "trimetric": ((0.8, -1, 0.5), (1, 0.8, 0)),
}


class Frame:
    """View axes: ``n`` towards the viewer, ``x`` to the right, ``y`` up."""

    def __init__(self, n, x):
        self.n = k.unit(np.asarray(n, float))
        x = np.asarray(x, float)
        self.x = k.unit(x - self.n * (x @ self.n))
        self.y = np.cross(self.n, self.x)

    @classmethod
    def named(cls, name) -> "Frame":
        if isinstance(name, Frame):
            return name
        if isinstance(name, dict):
            return cls(name["n"], name["x"])
        if name not in ORIENTATIONS:
            raise ValueError(f"unknown view orientation '{name}' (use one of {sorted(ORIENTATIONS)} or {{'n': .., 'x': ..}})")
        return cls(*ORIENTATIONS[name])

    def project(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.stack([p @ self.x, p @ self.y], axis=-1)

    def depth(self, p) -> float:
        return np.asarray(p, float) @ self.n

    def lift(self, uv, depth=0.0) -> np.ndarray:
        return uv[0] * self.x + uv[1] * self.y + depth * self.n

    def to_dict(self):
        return {"n": [float(v) for v in self.n], "x": [float(v) for v in self.x]}


def fit_circle(pts, tol):
    """(cx, cy, r) if the polyline lies on a circle, else None."""
    pts = np.asarray(pts, float)
    if len(pts) < 5:
        return None
    a, b, c = pts[0], pts[len(pts) // 2], pts[len(pts) // 4]
    m = np.array([b - a, c - a]) * 2
    if abs(np.linalg.det(m)) < 1e-12:
        return None
    ctr = np.linalg.solve(m, [b @ b - a @ a, c @ c - a @ a])
    r = np.linalg.norm(pts - ctr, axis=1)
    if np.ptp(r) > tol:
        return None
    return float(ctr[0]), float(ctr[1]), float(r.mean())


def _sample(edge, defl):
    c = BRepAdaptor_Curve(edge)
    if c.GetType() == GeomAbs_Line:
        ps = [c.Value(c.FirstParameter()), c.Value(c.LastParameter())]
    else:
        d = GCPnts_QuasiUniformDeflection(c, defl)
        if not d.IsDone() or d.NbPoints() < 2:
            return None
        ps = [d.Value(i) for i in range(1, d.NbPoints() + 1)]
    return np.array([[p.X(), p.Y()] for p in ps])


def hidden_line(shape, frame: Frame, hidden=False, tangent=False, defl=None) -> list:
    """Project ``shape``; returns [{"style": "visible" | "hidden", "pts": (n, 2), "circle": (cx, cy, r) | None,
    "closed": bool}] in view coordinates (model units)."""
    lo, hi = k.bbox(shape)
    size = float(np.linalg.norm(hi - lo)) or 1.0
    defl = defl or size * 2e-4
    algo = HLRBRep_Algo()
    algo.Add(shape)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), k.gdir(frame.n), k.gdir(frame.x))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    groups = [("visible", h.VCompound()), ("visible", h.OutLineVCompound())]
    if tangent:
        groups.append(("visible", h.Rg1LineVCompound()))
    if hidden:
        groups += [("hidden", h.HCompound()), ("hidden", h.OutLineHCompound())]
    out = []
    for style, comp in groups:
        if comp is None or comp.IsNull():
            continue
        BRepLib.BuildCurves3d_s(comp)
        for e in k.edges(comp):
            pts = _sample(e, defl)
            if pts is None or (len(pts) == 2 and np.linalg.norm(pts[1] - pts[0]) < 1e-9):
                continue
            circ = fit_circle(pts, max(defl * 0.5, 1e-6)) if len(pts) > 4 else None
            closed = bool(np.linalg.norm(pts[0] - pts[-1]) < 1e-7 and len(pts) > 2)
            out.append({"style": style, "pts": pts, "circle": circ, "closed": closed})
    return out


def cut_by_plane(shape, origin, normal):
    """Remove the material on the +normal side.  Returns (remaining shape, [section faces])."""
    face = k.big_plane_face(origin, normal)
    half = BRepPrimAPI_MakeHalfSpace(face, k.pnt(np.asarray(origin, float) + np.asarray(normal, float))).Solid()
    cut = BRepAlgoAPI_Cut(shape, half)
    if not cut.IsDone():
        raise k.KernelError("section cut failed")
    sec = []
    for solid in (k.solids(shape) or [shape]):
        com = BRepAlgoAPI_Common(solid, face)
        if com.IsDone():
            sec.append(k.faces(com.Shape()))
    return cut.Shape(), sec


def face_loops(face, frame: Frame, defl) -> list:
    """Boundary loops of a face as closed 2D polygons."""
    loops = []
    for w in k.wires(face):
        pts = []
        ex = BRepTools_WireExplorer(w, face)
        while ex.More():
            e = ex.Current()
            c = BRepAdaptor_Curve(e)
            if c.GetType() == GeomAbs_Line:
                ts = [c.FirstParameter(), c.LastParameter()]
            else:
                d = GCPnts_QuasiUniformDeflection(c, defl)
                ts = [d.Parameter(i) for i in range(1, d.NbPoints() + 1)] if d.IsDone() else []
            seg = [k.arr(c.Value(t)) for t in ts]
            if e.Orientation() == TopAbs_REVERSED:
                seg.reverse()
            pts += seg[:-1]
            ex.Next()
        if len(pts) >= 3:
            loops.append(frame.project(np.array(pts)))
    return loops


def hatch(loops, spacing, angle_deg=45.0) -> list:
    """Even-odd hatch of a polygon set: list of 2-point segments."""
    if not loops:
        return []
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    rl = [l @ rot.T for l in loops]
    ys = np.concatenate([l[:, 1] for l in rl])
    out = []
    y0 = math.floor(ys.min() / spacing) * spacing + spacing * 0.5
    for y in np.arange(y0, ys.max(), spacing):
        xs = []
        for l in rl:
            p, q = l, np.roll(l, -1, axis=0)
            m = (p[:, 1] <= y) != (q[:, 1] <= y)
            if m.any():
                t = (y - p[m, 1]) / (q[m, 1] - p[m, 1])
                xs += list(p[m, 0] + t * (q[m, 0] - p[m, 0]))
        xs.sort()
        for x1, x2 in zip(xs[0::2], xs[1::2]):
            if x2 - x1 > 1e-9:
                out.append(np.array([[x1, y], [x2, y]]) @ rot)
    return out


def clip_to_circle(pts, centre, radius) -> list:
    """Parts of a polyline inside a circle."""
    pts = np.asarray(pts, float)
    c = np.asarray(centre, float)
    out, cur = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        A = d @ d
        if A < 1e-18:
            continue
        B = 2 * (a - c) @ d
        C = (a - c) @ (a - c) - radius * radius
        disc = B * B - 4 * A * C
        if disc <= 0:
            if cur:
                out.append(np.array(cur)); cur = []
            continue
        s = math.sqrt(disc)
        t0, t1 = max(0.0, (-B - s) / (2 * A)), min(1.0, (-B + s) / (2 * A))
        if t1 - t0 <= 1e-12:
            if cur:
                out.append(np.array(cur)); cur = []
            continue
        p0, p1 = a + t0 * d, a + t1 * d
        if cur and np.linalg.norm(cur[-1] - p0) < 1e-9:
            cur.append(p1)
        else:
            if cur:
                out.append(np.array(cur))
            cur = [p0, p1]
        if t1 < 1.0:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return [o for o in out if len(o) >= 2]


def find_holes(shape, frame: Frame, tol=1e-6) -> list:
    """Round holes whose axis is normal to the view.

    Returns [{"at": (u, v), "steps": [{"diameter", "depth", "top"}], "through": bool, "far_side": bool}] with the
    steps ordered from the viewer's side (a counterbore is two steps); ``far_side`` marks a blind hole that opens on
    the face away from the viewer."""
    cyl = []
    for body in (k.solids(shape) or [shape]):
        for f in k.faces(body):
            s = BRepAdaptor_Surface(f)
            if s.GetType() != GeomAbs_Cylinder:
                continue
            c = s.Cylinder()
            axis, loc, r = k.arr(c.Axis().Direction()), k.arr(c.Axis().Location()), c.Radius()
            if abs(abs(axis @ frame.n) - 1) > 1e-6:
                continue
            umin, umax, vmin, vmax = BRepTools.UVBounds_s(f)
            um, vm = (umin + umax) / 2, (vmin + vmax) / 2
            p = k.arr(s.Value(um, vm))
            radial = p - loc - axis * ((p - loc) @ axis)
            if k.face_normal(f, (um, vm)) @ radial > 0:      # normal points away from the axis: a boss, not a hole
                continue
            ends = sorted(frame.depth(k.arr(s.Value(um, v))) for v in (vmin, vmax))
            cyl.append({"uv": frame.project(loc), "r": r, "lo": ends[0], "hi": ends[1], "span": umax - umin, "body": body,
                        "loc": loc})
    holes = []
    for c in cyl:
        for h in holes:
            if np.linalg.norm(h["uv"] - c["uv"]) < 1e-5 and h["body"].IsSame(c["body"]):
                h["cyl"].append(c)
                break
        else:
            holes.append({"uv": c["uv"], "body": c["body"], "cyl": [c]})
    out = []
    for h in holes:
        steps = {}
        for c in h["cyl"]:
            key = round(c["r"], 6)
            st = steps.setdefault(key, {"r": c["r"], "lo": c["lo"], "hi": c["hi"], "span": 0.0})
            st["lo"], st["hi"], st["span"] = min(st["lo"], c["lo"]), max(st["hi"], c["hi"]), st["span"] + c["span"]
        steps = [s for s in steps.values() if s["span"] > 2 * math.pi - 1e-4]
        if not steps:
            continue
        steps.sort(key=lambda s: -s["hi"])
        lo, hi = min(s["lo"] for s in steps), max(s["hi"] for s in steps)
        eps = max(1e-3, 1e-4 * steps[0]["r"])
        open_far = not k.contains(h["body"], frame.lift(h["uv"], lo - eps))
        open_near = not k.contains(h["body"], frame.lift(h["uv"], hi + eps))
        if not (open_far or open_near):
            continue                                                  # closed cavity
        out.append({"at": (float(h["uv"][0]), float(h["uv"][1])), "through": bool(open_far and open_near),
                    "far_side": bool(open_far and not open_near),
                    "steps": [{"diameter": float(2 * s["r"]), "depth": float(s["hi"] - s["lo"]), "top": float(s["hi"])} for s in steps]})
    out.sort(key=lambda h: (round(h["at"][0], 6), round(h["at"][1], 6)))
    return out
