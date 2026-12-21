"""Sketch planes and conversion of solved sketches into kernel wires / regions."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepTools import BRepTools
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import gp_Ax2, gp_Circ, gp_Pln, gp_Ax3
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_ON
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_HSequenceOfShape

from . import kernel as k
from .sketch import Sketch


@dataclass
class Plane:
    origin: np.ndarray
    x: np.ndarray
    normal: np.ndarray

    def __post_init__(self):
        self.origin = np.asarray(self.origin, float)
        self.normal = k.unit(self.normal)
        x = np.asarray(self.x, float)
        x = x - self.normal * float(x @ self.normal)
        self.x = k.unit(x)

    @property
    def y(self):
        return np.cross(self.normal, self.x)

    def to3d(self, x, y):
        return self.origin + self.x * x + self.y * y

    def to2d(self, p):
        d = np.asarray(p, float) - self.origin
        return float(d @ self.x), float(d @ self.y)

    def offset(self, d):
        return Plane(self.origin + self.normal * d, self.x, self.normal)

    def gp(self):
        return gp_Pln(gp_Ax3(k.pnt(self.origin), k.gdir(self.normal), k.gdir(self.x)))

    @staticmethod
    def from_normal(point, normal):
        """Plane through `point`; origin = world origin projected onto it, x from a stable world axis."""
        n = k.unit(normal)
        point = np.asarray(point, float)
        origin = n * float(point @ n)
        for ax in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
            x = ax - n * float(ax @ n)
            if np.linalg.norm(x) > 0.3:
                return Plane(origin, x, n)
        raise k.KernelError("bad plane normal")


STANDARD_PLANES = {
    "top": ((0, 0, 0), (1, 0, 0), (0, 0, 1)), "xy": ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
    "front": ((0, 0, 0), (1, 0, 0), (0, -1, 0)), "xz": ((0, 0, 0), (1, 0, 0), (0, -1, 0)),
    "right": ((0, 0, 0), (0, 1, 0), (1, 0, 0)), "yz": ((0, 0, 0), (0, 1, 0), (1, 0, 0)),
}


def standard_plane(name: str) -> Plane | None:
    v = STANDARD_PLANES.get(str(name).lower())
    return Plane(*[np.array(a, float) for a in v]) if v else None


class SketchGeometry:
    """A solved sketch placed on a plane, with kernel edges per entity."""

    def __init__(self, sketch: Sketch, plane: Plane):
        self.sketch = sketch
        self.plane = plane
        self.edges: dict[str, object] = {}
        for id, e in sketch.entities.items():
            ed = self._edge(e)
            if ed is not None:
                self.edges[id] = ed

    def _edge(self, e):
        P = self.plane
        t = e["type"]
        if t == "line":
            a, b = P.to3d(e["x1"], e["y1"]), P.to3d(e["x2"], e["y2"])
            if np.linalg.norm(a - b) < 1e-9:
                return None
            return BRepBuilderAPI_MakeEdge(k.pnt(a), k.pnt(b)).Edge()
        if t == "circle":
            if e["r"] <= 1e-9:
                raise k.KernelError("circle radius must be positive")
            ax = gp_Ax2(k.pnt(P.to3d(e["cx"], e["cy"])), k.gdir(P.normal), k.gdir(P.x))
            return BRepBuilderAPI_MakeEdge(gp_Circ(ax, float(e["r"]))).Edge()
        if t == "arc":
            r = math.hypot(e["x1"] - e["cx"], e["y1"] - e["cy"])
            if r <= 1e-9:
                return None
            ax = gp_Ax2(k.pnt(P.to3d(e["cx"], e["cy"])), k.gdir(P.normal), k.gdir(P.x))
            a0 = math.atan2(e["y1"] - e["cy"], e["x1"] - e["cx"])
            a1 = math.atan2(e["y2"] - e["cy"], e["x2"] - e["cx"])
            if a1 <= a0 + 1e-12:
                a1 += 2 * math.pi
            return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(gp_Circ(ax, r), a0, a1, True).Value()).Edge()
        if t == "spline":
            pts = e["points"]
            if len(pts) < 2:
                return None
            closed = len(pts) > 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-9
            use = pts[:-1] if closed else pts
            h = TColgp_HArray1OfPnt(1, len(use))
            for i, p in enumerate(use):
                h.SetValue(i + 1, k.pnt(P.to3d(p[0], p[1])))
            it = GeomAPI_Interpolate(h, closed, 1e-7)
            it.Perform()
            if not it.IsDone():
                raise k.KernelError("spline interpolation failed")
            return BRepBuilderAPI_MakeEdge(it.Curve()).Edge()
        return None   # points carry no edge

    # -------------------------------------------------------------- lookups
    def point3d(self, ref: str) -> np.ndarray:
        return self.plane.to3d(*self.sketch.point_xy(ref))

    def points(self, refs=None) -> list[np.ndarray]:
        if refs is None:
            refs = [i for i, e in self.sketch.entities.items() if e["type"] == "point" and not e.get("construction")]
        return [self.point3d(r) for r in refs]

    def profile_edges(self, ids=None) -> dict:
        if ids is not None:
            missing = [i for i in ids if i not in self.edges]
            if missing:
                raise k.KernelError(f"sketch has no curve '{missing[0]}'")
            return {i: self.edges[i] for i in ids}
        return {i: e for i, e in self.edges.items() if not self.sketch.entities[i].get("construction")}

    def entity_of(self, edge) -> str | None:
        """Sketch entity a (possibly split) kernel edge lies on."""
        mid = k.vertex(k.edge_mid(edge))
        best, bd = None, 1e-5
        for id, e in self.edges.items():
            d = k.distance(mid, e)
            if d < bd:
                best, bd = id, d
        return best

    # -------------------------------------------------------------- wires (open or closed paths)
    def wire(self, ids=None):
        es = list(self.profile_edges(ids).values())
        if not es:
            raise k.KernelError("no sketch curves for a path")
        return connect_wire(es)

    # -------------------------------------------------------------- closed regions
    def regions(self, mode="auto", ids=None) -> list:
        """Faces bounded by the sketch curves.

        mode "auto": nested loops alternate solid / hole; "all": every enclosed area;
        a list of [x, y] sketch points: the minimal regions containing those points.
        """
        es = list(self.profile_edges(ids).values())
        if not es:
            raise k.KernelError("sketch has no profile curves")
        lo, hi = k.bbox(k.compound(es))
        pts2 = [self.plane.to2d(c) for c in _corners(lo, hi)]
        xs, ys = [p[0] for p in pts2], [p[1] for p in pts2]
        m = 0.1 * max(max(xs) - min(xs), max(ys) - min(ys)) + 10.0
        big = BRepBuilderAPI_MakeFace(self.plane.gp(), min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m).Face()
        border = [k.Key(e) for e in k.edges(big)]
        sp = BRepAlgoAPI_Splitter()
        sp.SetArguments(k.tlist([big]))
        sp.SetTools(k.tlist(es))
        sp.Build()
        if not sp.IsDone():
            raise k.KernelError("could not compute sketch regions")
        minimal = []
        for f in k.faces(sp.Shape()):
            outer = BRepTools.OuterWire_s(f)
            # the unbounded remainder still carries the border edges (or their images)
            touches = False
            for e in k.edges(outer):
                p = self.plane.to2d(k.edge_mid(e))
                if (abs(p[0] - (min(xs) - m)) < 1e-6 or abs(p[0] - (max(xs) + m)) < 1e-6
                        or abs(p[1] - (min(ys) - m)) < 1e-6 or abs(p[1] - (max(ys) + m)) < 1e-6):
                    touches = True
                    break
            if touches:
                continue
            mk = BRepBuilderAPI_MakeFace(self.plane.gp(), outer, True)
            for w in k.wires(f):
                if w.IsSame(outer) or not BRep_Tool.IsClosed_s(w):
                    continue
                mk.Add(TopoDS.Wire_s(w.Reversed()) if _wire_ccw(w, self.plane) else w)
            face = mk.Face()
            filled = BRepBuilderAPI_MakeFace(self.plane.gp(), outer, True).Face()
            minimal.append((face, filled))
        if not minimal:
            raise k.KernelError("sketch has no closed region")
        if mode == "all":
            chosen = [f for f, _ in minimal]
        elif mode == "auto" or mode is None:
            chosen = []
            for f, _ in minimal:
                p = k.point_on_face(f)
                depth = sum(1 for _, g in minimal if _in_face(g, p))
                if depth % 2 == 1:
                    chosen.append(f)
        else:
            chosen = []
            for xy in mode:
                p = self.plane.to3d(float(xy[0]), float(xy[1]))
                hit = [f for f, _ in minimal if _in_face(f, p)]
                if not hit:
                    raise k.KernelError(f"no sketch region at ({xy[0]}, {xy[1]})")
                for f in hit:
                    if not any(f.IsSame(c) for c in chosen):
                        chosen.append(f)
        if not chosen:
            raise k.KernelError("sketch has no closed region")
        return merge_faces(chosen)


def _corners(lo, hi):
    return [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def _in_face(face, p) -> bool:
    c = BRepClass_FaceClassifier(face, k.pnt(p), 1e-7)
    return c.State() in (TopAbs_IN, TopAbs_ON)


def _wire_ccw(w, plane: Plane) -> bool:
    """Signed area of a planar wire in plane coordinates > 0."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_REVERSED
    pts = []
    ex = BRepTools_WireExplorer(TopoDS.Wire_s(w))
    while ex.More():
        e = ex.Current()
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        ts = [a + (b - a) * i / 16 for i in range(16)]
        if e.Orientation() == TopAbs_REVERSED:
            ts = [b - (b - a) * i / 16 for i in range(16)]
        pts += [plane.to2d(k.arr(c.Value(t))) for t in ts]
        ex.Next()
    s = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        s += x0 * y1 - x1 * y0
    return s > 0


def merge_faces(fs: list) -> list:
    """Union coplanar faces into the fewest faces."""
    if len(fs) <= 1:
        return list(fs)
    fu = BRepAlgoAPI_Fuse()
    fu.SetArguments(k.tlist(fs[:1]))
    fu.SetTools(k.tlist(fs[1:]))
    fu.Build()
    if not fu.IsDone():
        raise k.KernelError("could not merge sketch regions")
    shape, _ = k.unify(fu.Shape())
    return k.faces(shape)


def connect_wire(es: list):
    """Join edges (any order) into a single wire."""
    seq = TopTools_HSequenceOfShape()
    for e in es:
        seq.Append(e)
    out = TopTools_HSequenceOfShape()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(seq, 1e-6, False, out)
    if out.Length() == 0:
        raise k.KernelError("could not connect curves into a path")
    if out.Length() > 1:
        raise k.KernelError("path curves are not connected end to end")
    return TopoDS.Wire_s(out.Value(1))
