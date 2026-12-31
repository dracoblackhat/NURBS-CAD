"""Small OpenCascade (OCP) helpers shared by the compiler, resolver and exporters."""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Transform,
)
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.GProp import GProp_GProps
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TColStd import TColStd_HArray1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec


def faces(shape: TopoDS_Shape) -> List[TopoDS_Face]:
    """Faces in ``TopExp_Explorer(shape, TopAbs_FACE)`` order: the order every reader in
    this project (``cad_io.extract_patches``, xband, aero_structural) indexes faces by."""
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(TopoDS.Face_s(exp.Current()))
        exp.Next()
    return out


def solids(shape: TopoDS_Shape) -> list:
    out, exp = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        out.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    return out


def compound(shapes: Iterable[TopoDS_Shape]) -> TopoDS_Compound:
    b, c = BRep_Builder(), TopoDS_Compound()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def shape_list(shapes: Iterable[TopoDS_Shape]) -> TopTools_ListOfShape:
    lst = TopTools_ListOfShape()
    for s in shapes:
        lst.Append(s)
    return lst


def list_items(lst) -> list:
    return [s for s in lst]


class ShapeDict:
    """dict keyed by TopoDS_Shape identity (same TShape and location, any orientation)."""

    def __init__(self):
        self._d: dict = {}

    def set(self, shape, value):
        bucket = self._d.setdefault(hash(shape), [])
        for i, (s, _) in enumerate(bucket):
            if s.IsSame(shape):
                bucket[i] = (shape, value)
                return
        bucket.append((shape, value))

    def get(self, shape, default=None):
        for s, v in self._d.get(hash(shape), ()):
            if s.IsSame(shape):
                return v
        return default

    def __contains__(self, shape):
        return self.get(shape, _MISSING) is not _MISSING


_MISSING = object()


def area(shape) -> float:
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return g.Mass()


def volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


def face_props(face) -> tuple:
    """(centroid (3,), area) of a face."""
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    c = g.CentreOfMass()
    return np.array([c.X(), c.Y(), c.Z()]), g.Mass()


def bbox(shape, tight: bool = False) -> tuple:
    b = Bnd_Box()
    if tight:
        BRepBndLib.AddOptimal_s(shape, b, False, False)
    else:
        BRepBndLib.Add_s(shape, b)
    if b.IsVoid():
        return np.zeros(3), np.zeros(3)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def face_point_normal(face) -> tuple:
    """A point inside the face (on its surface) and the outward normal there."""
    ad = BRepAdaptor_Surface(face, True)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    best = None
    grid = [(0.5, 0.5), (0.35, 0.6), (0.6, 0.35), (0.25, 0.25), (0.75, 0.75), (0.5, 0.03), (0.03, 0.5), (0.97, 0.5),
            (0.5, 0.97)] + [((i + 0.5) / 7, (j + 0.5) / 7) for i in range(7) for j in range(7)]
    for fu, fv in grid:
        u, v = u0 + fu * (u1 - u0), v0 + fv * (v1 - v0)
        if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-9).State() == TopAbs_IN:
            best = (u, v)
            break
    if best is None:  # thin or oddly trimmed face: take the middle of a mesh triangle
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.TopLoc import TopLoc_Location as _Loc

        loc = _Loc()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            BRepMesh_IncrementalMesh(face, 0.01, True, 0.5, False)
            tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0 and tri.HasUVNodes():
            i, j, k = tri.Triangle((tri.NbTriangles() + 1) // 2).Get()
            uv = [tri.UVNode(n) for n in (i, j, k)]
            best = (sum(q.X() for q in uv) / 3.0, sum(q.Y() for q in uv) / 3.0)
        else:
            best = (0.5 * (u0 + u1), 0.5 * (v0 + v1))
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    ad.D1(best[0], best[1], p, du, dv)
    n = du.Crossed(dv)
    nv = np.array([n.X(), n.Y(), n.Z()])
    ln = np.linalg.norm(nv)
    nv = nv / ln if ln > 1e-14 else np.array([0.0, 0.0, 1.0])
    if face.Orientation() == TopAbs_REVERSED:
        nv = -nv
    return np.array([p.X(), p.Y(), p.Z()]), nv


def trsf_from_matrix(M: np.ndarray) -> gp_Trsf:
    t = gp_Trsf()
    t.SetValues(*[float(v) for v in M[:3, :].reshape(-1)])
    return t


def moved(shape, M: np.ndarray):
    """Rigidly placed copy sharing geometry; face order is unchanged."""
    return shape.Moved(TopLoc_Location(trsf_from_matrix(M)))


def mirrored_y(shape) -> tuple:
    """Mirror across the plane y = 0. Returns (shape, builder); ``builder.ModifiedShape(face)``
    maps every original face to its mirror image."""
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
    b = BRepBuilderAPI_Transform(shape, t, True)
    # A mirrored plane / cylinder has a left-handed frame, which STEP cannot express: readers
    # rebuild such faces with a different trimmed area. Exact B-spline form has no handedness.
    nc = BRepBuilderAPI_NurbsConvert(b.Shape(), False)
    return nc.Shape(), _Chain(b, nc)


class _Chain:
    """ModifiedShape through two successive modifiers."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def ModifiedShape(self, s):
        return self.second.ModifiedShape(self.first.ModifiedShape(s))


def scaled(shape, k: float):
    t = gp_Trsf()
    t.SetScale(gp_Pnt(0, 0, 0), float(k))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def vertex(p):
    return BRepBuilderAPI_MakeVertex(gp_Pnt(float(p[0]), float(p[1]), float(p[2]))).Vertex()


def distance(a, b) -> tuple:
    """(distance, point on a, point on b)."""
    d = BRepExtrema_DistShapeShape(a, b)
    if not d.IsDone() or d.NbSolution() < 1:
        return float("inf"), None, None
    pa, pb = d.PointOnShape1(1), d.PointOnShape2(1)
    return d.Value(), np.array([pa.X(), pa.Y(), pa.Z()]), np.array([pb.X(), pb.Y(), pb.Z()])


def chord_params(pts: np.ndarray, closed: bool = False) -> np.ndarray:
    """Chord-length parameters; with ``closed`` one more value closes the loop."""
    p = np.vstack([pts, pts[:1]]) if closed else pts
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    d = np.maximum(d, 1e-9)
    return np.concatenate([[0.0], np.cumsum(d)])


def interpolate(pts: np.ndarray, params: Optional[Sequence[float]] = None, periodic: bool = False):
    """C2 cubic B-spline through the points (Geom_BSplineCurve)."""
    n = len(pts)
    arr = TColgp_HArray1OfPnt(1, n)
    for i, p in enumerate(pts, start=1):
        arr.SetValue(i, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    if params is None:
        it = GeomAPI_Interpolate(arr, periodic, 1e-9)
    else:
        par = TColStd_HArray1OfReal(1, len(params))
        for i, u in enumerate(params, start=1):
            par.SetValue(i, float(u))
        it = GeomAPI_Interpolate(arr, par, periodic, 1e-9)
    it.Perform()
    if not it.IsDone():
        raise RuntimeError("spline interpolation failed")
    return it.Curve()


def edge(curve, u0: Optional[float] = None, u1: Optional[float] = None):
    mk = BRepBuilderAPI_MakeEdge(curve) if u0 is None else BRepBuilderAPI_MakeEdge(curve, float(u0), float(u1))
    if not mk.IsDone():
        raise RuntimeError("edge construction failed")
    return mk.Edge()


def segment(a, b):
    mk = BRepBuilderAPI_MakeEdge(gp_Pnt(*map(float, a)), gp_Pnt(*map(float, b)))
    if not mk.IsDone():
        raise RuntimeError("degenerate segment")
    return mk.Edge()


def wire(edges: Sequence[Any]):
    mk = BRepBuilderAPI_MakeWire()
    for e in edges:
        mk.Add(e)
    if not mk.IsDone():
        raise RuntimeError("wire construction failed (edges do not connect)")
    return mk.Wire()
