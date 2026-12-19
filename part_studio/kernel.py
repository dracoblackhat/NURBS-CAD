"""Thin helpers over OpenCascade (OCP).  Everything kernel-specific lives here or in
features.py so the document model stays kernel-agnostic."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from OCP.BOPAlgo import BOPAlgo_Builder
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
                                BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire,
                                BRepBuilderAPI_Transform)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.GeomAbs import (GeomAbs_BSplineSurface, GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder,
                         GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus)
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import (TopAbs_COMPOUND, TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED,
                        TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.TopTools import (TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape,
                          TopTools_ListOfShape)

TOL = 1e-6


class KernelError(RuntimeError):
    pass


# ---------------------------------------------------------------- basic conversions
def pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def vec(v) -> gp_Vec:
    return gp_Vec(float(v[0]), float(v[1]), float(v[2]))


def gdir(v) -> gp_Dir:
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


def arr(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise KernelError("zero-length direction")
    return v / n


# ---------------------------------------------------------------- topology iteration
_CAST = {TopAbs_FACE: TopoDS.Face_s, TopAbs_EDGE: TopoDS.Edge_s, TopAbs_VERTEX: TopoDS.Vertex_s,
         TopAbs_SOLID: TopoDS.Solid_s, TopAbs_WIRE: TopoDS.Wire_s, TopAbs_SHELL: TopoDS.Shell_s}


def subshapes(shape: TopoDS_Shape, kind) -> list:
    """Unique sub-shapes of a kind, in a stable order."""
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return [_CAST[kind](m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def faces(s): return subshapes(s, TopAbs_FACE)
def edges(s): return subshapes(s, TopAbs_EDGE)
def vertices(s): return subshapes(s, TopAbs_VERTEX)
def solids(s): return subshapes(s, TopAbs_SOLID)
def wires(s): return subshapes(s, TopAbs_WIRE)


def compound(shapes: Iterable[TopoDS_Shape]) -> TopoDS_Compound:
    c = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def tlist(shapes: Iterable[TopoDS_Shape]) -> TopTools_ListOfShape:
    l = TopTools_ListOfShape()
    for s in shapes:
        l.Append(s)
    return l


def from_tlist(l) -> list:
    return list(l)


def edge_face_map(shape) -> dict:
    """edge -> [faces] adjacency, keyed by shape hash wrapper."""
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    out = {}
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        out[Key(e)] = [TopoDS.Face_s(f) for f in m.FindFromIndex(i)]
    return out


class Key:
    """Hashable identity of a TopoDS shape (same TShape + location, any orientation)."""
    __slots__ = ("shape", "_h")

    def __init__(self, shape):
        self.shape = shape
        self._h = hash(shape)

    def __hash__(self):
        return self._h

    def __eq__(self, o):
        return self.shape.IsSame(o.shape)


# ---------------------------------------------------------------- properties
def volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


def area(shape) -> float:
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return g.Mass()


def length_of(shape) -> float:
    g = GProp_GProps()
    BRepGProp.LinearProperties_s(shape, g)
    return g.Mass()


def center(shape) -> np.ndarray:
    g = GProp_GProps()
    t = shape.ShapeType()
    if t == TopAbs_VERTEX:
        return arr(BRep_Tool.Pnt_s(TopoDS.Vertex_s(shape)))
    if t in (TopAbs_EDGE, TopAbs_WIRE):
        BRepGProp.LinearProperties_s(shape, g)
    elif t in (TopAbs_FACE, TopAbs_SHELL):
        BRepGProp.SurfaceProperties_s(shape, g)
    else:
        BRepGProp.VolumeProperties_s(shape, g)
        if abs(g.Mass()) < 1e-12:
            BRepGProp.SurfaceProperties_s(shape, g)
    return arr(g.CentreOfMass())


def bbox(shape) -> tuple[np.ndarray, np.ndarray]:
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    if b.IsVoid():
        return np.zeros(3), np.zeros(3)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def is_valid(shape) -> bool:
    return BRepCheck_Analyzer(shape).IsValid()


def surface_type(face) -> str:
    t = BRepAdaptor_Surface(face).GetType()
    return {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone",
            GeomAbs_Sphere: "sphere", GeomAbs_Torus: "torus",
            GeomAbs_BSplineSurface: "bspline"}.get(t, "other")


def curve_type(edge) -> str:
    t = BRepAdaptor_Curve(edge).GetType()
    return {GeomAbs_Line: "line", GeomAbs_Circle: "circle"}.get(t, "other")


def face_normal(face, uv=None) -> np.ndarray:
    """Outward normal (accounts for face orientation) at mid-UV or given uv."""
    s = BRepAdaptor_Surface(face)
    if uv is None:
        uv = ((s.FirstUParameter() + s.LastUParameter()) / 2, (s.FirstVParameter() + s.LastVParameter()) / 2)
    p = gp_Pnt(); d1u = gp_Vec(); d1v = gp_Vec()
    s.D1(uv[0], uv[1], p, d1u, d1v)
    n = d1u.Crossed(d1v)
    if n.Magnitude() < 1e-14:
        raise KernelError("degenerate normal")
    n = unit(arr(n))
    return -n if face.Orientation() == TopAbs_REVERSED else n


def face_plane(face):
    """(origin, normal) of a planar face, normal pointing out of the solid."""
    s = BRepAdaptor_Surface(face)
    if s.GetType() != GeomAbs_Plane:
        raise KernelError("face is not planar")
    pl = s.Plane()
    n = arr(pl.Axis().Direction())
    if (face.Orientation() == TopAbs_REVERSED) != (not pl.Direct()):
        n = -n
    return center(face), n


def face_axis(face):
    """(point, direction, radius) of a cylindrical face."""
    s = BRepAdaptor_Surface(face)
    if s.GetType() != GeomAbs_Cylinder:
        raise KernelError("face is not cylindrical")
    c = s.Cylinder()
    return arr(c.Axis().Location()), arr(c.Axis().Direction()), c.Radius()


def point_on_face(face) -> np.ndarray:
    """A point strictly inside the face."""
    s = BRepAdaptor_Surface(face)
    cls = BRepTopAdaptor_FClass2d(face, 1e-9)
    u0, u1, v0, v1 = s.FirstUParameter(), s.LastUParameter(), s.FirstVParameter(), s.LastVParameter()
    for n in (2, 3, 5, 9, 17, 33):
        for i in range(1, n):
            for j in range(1, n):
                u = u0 + (u1 - u0) * i / n
                v = v0 + (v1 - v0) * j / n
                if cls.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                    return arr(s.Value(u, v))
    return center(face)


def edge_points(edge, n=2) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    a, b = c.FirstParameter(), c.LastParameter()
    return np.array([arr(c.Value(a + (b - a) * i / (n - 1))) for i in range(n)])


def edge_mid(edge) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    return arr(c.Value((c.FirstParameter() + c.LastParameter()) / 2))


def edge_dir(edge) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    if c.GetType() != GeomAbs_Line:
        raise KernelError("edge is not straight")
    p = edge_points(edge)
    return unit(p[1] - p[0])


def distance(a, b) -> float:
    d = BRepExtrema_DistShapeShape(a, b)
    if not d.IsDone():
        raise KernelError("distance computation failed")
    return d.Value()


def vertex(p):
    return BRepBuilderAPI_MakeVertex(pnt(p)).Vertex()


def contains(solid, p, tol=1e-7) -> bool:
    c = BRepClass3d_SolidClassifier(solid, pnt(p), tol)
    return c.State() in (TopAbs_IN, TopAbs_ON)


# ---------------------------------------------------------------- construction
def transform(shape, trsf: gp_Trsf, copy=True):
    return BRepBuilderAPI_Transform(shape, trsf, copy).Shape()


def translation(v) -> gp_Trsf:
    t = gp_Trsf()
    t.SetTranslation(vec(v))
    return t


def rotation(origin, axis, ang) -> gp_Trsf:
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(pnt(origin), gdir(axis)), float(ang))
    return t


def big_plane_face(origin, normal, size=1e5):
    pl = gp_Pln(pnt(origin), gdir(normal))
    return BRepBuilderAPI_MakeFace(pl, -size, size, -size, size).Face()


def fix(shape):
    f = ShapeFix_Shape(shape)
    f.Perform()
    return f.Shape()


def unify(shape):
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape(), u.History()


# ---------------------------------------------------------------- tessellation / exchange
def tessellate(shape, lin_defl=0.1, ang_defl=0.3):
    """Per-face triangle meshes: list of (vertices Nx3, triangles Mx3, normals-consistent)."""
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
    out = []
    for f in faces(shape):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            out.append((np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
            continue
        tr = loc.Transformation()
        v = np.array([arr(tri.Node(i).Transformed(tr)) for i in range(1, tri.NbNodes() + 1)])
        t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=int) - 1
        if f.Orientation() == TopAbs_REVERSED and len(t):
            t = t[:, ::-1]
        out.append((v, t))
    return out


def write_step(shapes: Sequence[TopoDS_Shape], path: str, names: Sequence[str] | None = None):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    for s in shapes:
        w.Transfer(s, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise KernelError(f"could not write {path}")


def read_cad(path: str) -> TopoDS_Shape:
    """Read STEP / IGES / BREP into one shape."""
    from OCP.IFSelect import IFSelect_RetDone
    p = str(path).lower()
    if p.endswith((".step", ".stp")):
        from OCP.STEPControl import STEPControl_Reader
        r = STEPControl_Reader()
    elif p.endswith((".iges", ".igs")):
        from OCP.IGESControl import IGESControl_Reader
        r = IGESControl_Reader()
    elif p.endswith((".brep", ".brp")):
        from OCP.BRepTools import BRepTools
        s = TopoDS_Shape()
        if not BRepTools.Read_s(s, str(path), BRep_Builder()):
            raise KernelError(f"could not read {path}")
        return s
    else:
        raise KernelError("unsupported CAD format (use STEP, IGES or BREP)")
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise KernelError(f"could not read {path}")
    r.TransferRoots()
    return r.OneShape()
