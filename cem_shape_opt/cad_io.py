"""Smooth CAD ingestion and export for NURBS-CAD.

Reads STEP / IGES B-Rep models (or builds a default parametric smooth NURBS
shell), extracts the exact NURBS surface data of every face (control points,
weights, knot vectors, degrees, periodicity, UV trimming curves) without any
tessellation, and writes modified control points back to a watertight solid
in a STEP file.

Geometry kernel: OpenCascade via OCP (the binding shipped with cadquery).
geomdl (NURBS-Python) is optional and only used by ``NurbsPatch.to_geomdl``.

Typical use::

    model = load_cad("part.step")            # or load_cad(None) -> default shell
    x, layout = pack_control_points(model)   # flat (N, 3) array for the optimiser
    x_new = optimiser(x)
    model2 = unpack_control_points(model, x_new, layout)
    export_step(model2, "part_opt.step")
    print(check_continuity(load_cad("part_opt.step").shape))
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_BSplineSurface
from OCP.Geom2d import Geom2d_BSplineCurve, Geom2d_TrimmedCurve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.GeomConvert import GeomConvert
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
from OCP.TColgp import TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Wire
from OCP.gp import gp_Dir, gp_Pnt, gp_Pnt2d, gp_Vec

__all__ = [
    "NurbsPatch",
    "TrimCurve",
    "CadModel",
    "load_cad",
    "read_shape",
    "extract_patches",
    "make_default_shell",
    "build_shape",
    "export_step",
    "write_step_shape",
    "pack_control_points",
    "unpack_control_points",
    "shared_control_point_groups",
    "sync_shared_control_points",
    "is_watertight",
    "check_continuity",
]


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------


@dataclass
class TrimCurve:
    """Exact 2D B-spline trimming curve (one edge of a face wire) in the
    face's (u, v) parameter space."""

    degree: int
    poles: np.ndarray  # (n, 2)
    weights: np.ndarray  # (n,)
    knots: np.ndarray  # unique knots
    mults: np.ndarray  # multiplicities
    periodic: bool
    reversed: bool  # edge orientation inside the wire
    degenerated: bool  # edge collapses to a point in 3D (pole)

    def to_occ(self) -> Geom2d_BSplineCurve:
        n = len(self.poles)
        P = TColgp_Array1OfPnt2d(1, n)
        W = TColStd_Array1OfReal(1, n)
        for i, (p, w) in enumerate(zip(self.poles, self.weights), start=1):
            P.SetValue(i, gp_Pnt2d(float(p[0]), float(p[1])))
            W.SetValue(i, float(w))
        return Geom2d_BSplineCurve(
            P, W, _arr1_real(self.knots), _arr1_int(self.mults), int(self.degree), bool(self.periodic)
        )


@dataclass
class NurbsPatch:
    """Exact NURBS surface of one B-Rep face.

    Knots are stored OpenCascade-style (unique values + multiplicities) so that
    periodic surfaces stay periodic (and therefore C^(p-1) across their seam)
    while control points are moved. ``knotvector_u`` / ``knotvector_v`` give
    the flat (geomdl / textbook) form.
    """

    degree_u: int
    degree_v: int
    ctrlpts: np.ndarray  # (nu, nv, 3) Cartesian control points
    weights: np.ndarray  # (nu, nv)
    knots_u: np.ndarray
    knots_v: np.ndarray
    mults_u: np.ndarray
    mults_v: np.ndarray
    periodic_u: bool = False
    periodic_v: bool = False
    reversed: bool = False  # face orientation relative to surface normal
    natural: bool = True  # face uses the full surface domain (no trimming)
    wires: List[List[TrimCurve]] = field(default_factory=list)  # [outer, inner...]
    face_index: int = -1

    # -- convenience -------------------------------------------------------
    @property
    def shape(self) -> Tuple[int, int]:
        return self.ctrlpts.shape[:2]

    @property
    def rational(self) -> bool:
        return not np.allclose(self.weights, self.weights.flat[0])

    @property
    def knotvector_u(self) -> np.ndarray:
        return np.repeat(self.knots_u, self.mults_u)

    @property
    def knotvector_v(self) -> np.ndarray:
        return np.repeat(self.knots_v, self.mults_v)

    @property
    def is_bezier(self) -> bool:
        return (
            not self.periodic_u
            and not self.periodic_v
            and len(self.knots_u) == 2
            and len(self.knots_v) == 2
        )

    def homogeneous(self) -> np.ndarray:
        """(nu, nv, 4) weighted control points [w*x, w*y, w*z, w]."""
        w = self.weights[..., None]
        return np.concatenate([self.ctrlpts * w, w], axis=-1)

    def copy(self) -> "NurbsPatch":
        return copy.deepcopy(self)

    # -- OCC conversion ----------------------------------------------------
    def to_occ(self) -> Geom_BSplineSurface:
        nu, nv = self.shape
        P = TColgp_Array2OfPnt(1, nu, 1, nv)
        W = TColStd_Array2OfReal(1, nu, 1, nv)
        for i in range(nu):
            for j in range(nv):
                x, y, z = (float(c) for c in self.ctrlpts[i, j])
                P.SetValue(i + 1, j + 1, gp_Pnt(x, y, z))
                W.SetValue(i + 1, j + 1, float(self.weights[i, j]))
        return Geom_BSplineSurface(
            P,
            W,
            _arr1_real(self.knots_u),
            _arr1_real(self.knots_v),
            _arr1_int(self.mults_u),
            _arr1_int(self.mults_v),
            int(self.degree_u),
            int(self.degree_v),
            bool(self.periodic_u),
            bool(self.periodic_v),
        )

    @classmethod
    def from_occ(cls, surf: Geom_BSplineSurface, **kw) -> "NurbsPatch":
        nu, nv = surf.NbUPoles(), surf.NbVPoles()
        cp = np.empty((nu, nv, 3))
        w = np.empty((nu, nv))
        for i in range(nu):
            for j in range(nv):
                p = surf.Pole(i + 1, j + 1)
                cp[i, j] = (p.X(), p.Y(), p.Z())
                w[i, j] = surf.Weight(i + 1, j + 1)
        ku = np.array([surf.UKnot(i) for i in range(1, surf.NbUKnots() + 1)])
        kv = np.array([surf.VKnot(i) for i in range(1, surf.NbVKnots() + 1)])
        mu = np.array([surf.UMultiplicity(i) for i in range(1, surf.NbUKnots() + 1)], dtype=int)
        mv = np.array([surf.VMultiplicity(i) for i in range(1, surf.NbVKnots() + 1)], dtype=int)
        return cls(
            degree_u=surf.UDegree(),
            degree_v=surf.VDegree(),
            ctrlpts=cp,
            weights=w,
            knots_u=ku,
            knots_v=kv,
            mults_u=mu,
            mults_v=mv,
            periodic_u=surf.IsUPeriodic(),
            periodic_v=surf.IsVPeriodic(),
            **kw,
        )

    def unperiodized(self) -> "NurbsPatch":
        """Equivalent clamped (non-periodic) representation, e.g. for geomdl."""
        s = self.to_occ()
        u0, u1, v0, v1 = s.Bounds()
        if s.IsUPeriodic():
            s.SetUNotPeriodic()
        if s.IsVPeriodic():
            s.SetVNotPeriodic()
        s.Segment(u0, u1, v0, v1)  # clamp (end knots with multiplicity p+1)
        return NurbsPatch.from_occ(
            s, reversed=self.reversed, natural=self.natural, wires=self.wires, face_index=self.face_index
        )

    def to_geomdl(self):
        """geomdl ``NURBS.Surface`` (requires geomdl). Periodic surfaces are
        clamped first; trimming curves are not transferred."""
        from geomdl import NURBS

        p = self.unperiodized()
        s = NURBS.Surface()
        s.degree_u, s.degree_v = p.degree_u, p.degree_v
        nu, nv = p.shape
        s.ctrlpts_size_u, s.ctrlpts_size_v = nu, nv
        s.ctrlptsw = p.homogeneous().reshape(-1, 4).tolist()
        s.knotvector_u = p.knotvector_u.tolist()
        s.knotvector_v = p.knotvector_v.tolist()
        return s

    def evaluate(self, u: float, v: float) -> np.ndarray:
        p = self.to_occ().Value(float(u), float(v))
        return np.array([p.X(), p.Y(), p.Z()])


@dataclass
class CadModel:
    patches: List[NurbsPatch]
    shape: Optional[TopoDS_Shape] = None  # original B-Rep (for reference)
    source: Optional[str] = None


# --------------------------------------------------------------------------
# Small OCC helpers
# --------------------------------------------------------------------------


def _arr1_real(vals) -> TColStd_Array1OfReal:
    a = TColStd_Array1OfReal(1, len(vals))
    for i, v in enumerate(vals, start=1):
        a.SetValue(i, float(v))
    return a


def _arr1_int(vals) -> TColStd_Array1OfInteger:
    a = TColStd_Array1OfInteger(1, len(vals))
    for i, v in enumerate(vals, start=1):
        a.SetValue(i, int(v))
    return a


def _faces(shape: TopoDS_Shape):
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        yield TopoDS.Face_s(exp.Current())
        exp.Next()


def _count(shape: TopoDS_Shape, kind) -> int:
    n, exp = 0, TopExp_Explorer(shape, kind)
    while exp.More():
        n += 1
        exp.Next()
    return n


def _area(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return props.Mass()


def _volume(shape: TopoDS_Shape, eps: float = 1e-9) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, eps)
    return props.Mass()


def _to_bspline_surface(face) -> Geom_BSplineSurface:
    surf = BRep_Tool.Surface_s(face)  # location already applied
    if isinstance(surf, Geom_BSplineSurface):
        return surf.Copy()
    # Bezier, trimmed, offset or analytic surfaces: exact conversion
    return GeomConvert.SurfaceToBSplineSurface_s(surf)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_shape(path: str) -> TopoDS_Shape:
    """Read a STEP (.step/.stp) or IGES (.iges/.igs) file into a B-Rep shape."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".step", ".stp"):
        reader = STEPControl_Reader()
    elif ext in (".iges", ".igs"):
        reader = IGESControl_Reader()
    else:
        raise ValueError(f"Unsupported CAD format: {ext}")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise IOError(f"Failed to read {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise IOError(f"No geometry transferred from {path}")
    return shape


def _extract_trim(face, edge) -> TrimCurve:
    c2 = BRepAdaptor_Curve2d(edge, face)
    f, l = c2.FirstParameter(), c2.LastParameter()
    curve = BRep_Tool.CurveOnSurface_s(edge, face, f, l)
    if isinstance(curve, Geom2d_BSplineCurve):
        bs = curve.Copy()
        if abs(bs.FirstParameter() - f) > 1e-12 or abs(bs.LastParameter() - l) > 1e-12:
            if bs.IsPeriodic():
                bs.SetNotPeriodic()
            bs.Segment(f, l)
    else:
        bs = Geom2dConvert.CurveToBSplineCurve_s(Geom2d_TrimmedCurve(curve, f, l))
    n = bs.NbPoles()
    poles = np.array([[bs.Pole(i).X(), bs.Pole(i).Y()] for i in range(1, n + 1)])
    weights = np.array([bs.Weight(i) for i in range(1, n + 1)])
    knots = np.array([bs.Knot(i) for i in range(1, bs.NbKnots() + 1)])
    mults = np.array([bs.Multiplicity(i) for i in range(1, bs.NbKnots() + 1)], dtype=int)
    return TrimCurve(
        degree=bs.Degree(),
        poles=poles,
        weights=weights,
        knots=knots,
        mults=mults,
        periodic=bs.IsPeriodic(),
        reversed=edge.Orientation() == TopAbs_REVERSED,
        degenerated=BRep_Tool.Degenerated_s(edge),
    )


def _is_natural(face, surf: Geom_BSplineSurface) -> bool:
    nw = 0
    exp = TopExp_Explorer(face, TopAbs_WIRE)
    while exp.More():
        nw += 1
        exp.Next()
    if nw != 1:
        return False
    full = BRepBuilderAPI_MakeFace(surf, 1e-7).Face()
    a_face, a_full = _area(face), _area(full)
    return abs(a_face - a_full) <= 1e-6 * max(a_full, 1e-12)


def extract_patches(shape: TopoDS_Shape, convert_analytic: bool = True) -> List[NurbsPatch]:
    """Extract the exact NURBS definition of every face of ``shape``.

    Analytic faces (planes, cylinders, cones, spheres, tori, revolved /
    extruded surfaces) are converted to their exact rational B-spline form.
    No tessellation is performed at any point.
    """
    if convert_analytic:
        shape = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    patches = []
    for k, face in enumerate(_faces(shape)):
        surf = _to_bspline_surface(face)
        natural = _is_natural(face, surf)
        wires = []
        outer = BRepTools.OuterWire_s(face)
        wexp = TopExp_Explorer(face, TopAbs_WIRE)
        ordered = []
        while wexp.More():
            w = TopoDS.Wire_s(wexp.Current())
            (ordered.insert(0, w) if w.IsSame(outer) else ordered.append(w))
            wexp.Next()
        for w in ordered:
            trims = []
            we = BRepTools_WireExplorer(w, face)
            while we.More():
                trims.append(_extract_trim(face, we.Current()))
                we.Next()
            wires.append(trims)
        patches.append(
            NurbsPatch.from_occ(
                surf,
                reversed=face.Orientation() == TopAbs_REVERSED,
                natural=natural,
                wires=wires,
                face_index=k,
            )
        )
    return patches


def load_cad(path: Optional[str] = None, reskin: Union[bool, dict] = False, **default_kw) -> CadModel:
    """Load a STEP/IGES file (or a GLB/glTF mesh, which is fitted with smooth
    NURBS using the :mod:`mesh_import` defaults), or build the default smooth
    shell when ``path`` is None. Extra keyword arguments go to :func:`make_default_shell`.

    ``reskin``: for STEP/IGES, replace the model's own faces by smooth fitted
    skins (:func:`mesh_import.cad_to_skin`); a dict passes fit options, e.g.
    ``reskin={"mode": "envelope"}``."""
    if path is None:
        patches = make_default_shell(**default_kw)
        return CadModel(patches=patches, shape=build_shape(patches), source="default_shell")
    if os.path.splitext(str(path))[1].lower() in (".glb", ".gltf"):
        # triangle mesh: re-surface with fitted smooth NURBS (see mesh_import)
        from .mesh_import import build_solids, fit_mesh, read_gltf

        patches, _ = fit_mesh(*read_gltf(path))
        return CadModel(patches=patches, shape=build_solids(patches)[0], source=path)
    if reskin:
        from .mesh_import import build_solids, cad_to_skin

        patches, _ = cad_to_skin(path, **(reskin if isinstance(reskin, dict) else {}))
        return CadModel(patches=patches, shape=build_solids(patches)[0], source=path)
    shape = read_shape(path)
    return CadModel(patches=extract_patches(shape), shape=shape, source=path)


# --------------------------------------------------------------------------
# Default parametric smooth enclosure
# --------------------------------------------------------------------------


def make_default_shell(
    length: float = 2.0,
    width: float = 1.0,
    height: float = 0.5,
    squareness: float = 2.5,
    n_around: int = 16,
    n_along: int = 11,
    degree: int = 3,
) -> List[NurbsPatch]:
    """Closed, smooth, single-patch NURBS enclosure (sphere topology).

    * u (around the body): periodic B-spline of ``degree`` -> C^(degree-1)
      everywhere, no seam discontinuity.
    * v (nose to tail): clamped B-spline; rows 0 and -1 collapse to the nose
      and tail poles. Row 1 / -2 lie in the plane through the pole normal to
      the body axis, so the tangent plane is continuous at both poles.
    * Cross-sections are superellipses (``squareness`` = 2 is an ellipse,
      larger values give flatter sides), scaled along x by an elliptic profile.
    """
    assert n_around >= degree + 1 and n_along >= degree + 1
    L, a, b = length, width / 2.0, height / 2.0
    e = 2.0 / squareness

    theta = 2 * np.pi * np.arange(n_around) / n_around
    # Station parameters along the axis, Chebyshev-like clustering at the ends
    t = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, n_along)))
    x = L * t
    r = np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, None))
    # pole-adjacent rows: same x as the pole -> flat tangent plane at the pole
    x[1], x[-2] = x[0], x[-1]
    r[1] = r[-2] = 0.5 * np.sqrt(1 - (2 * t[2] - 1) ** 2)

    # Rows 0-2 (and mirror) fix position, tangent plane and curvature at the
    # poles: they use elliptic sections so the apex curvature is single-valued
    # (G2 at the pole). Squareness blends in smoothly towards the mid-body.
    w = np.sin(np.pi * t) ** 2
    w[:3] = 0.0
    w[-3:] = 0.0
    cp = np.empty((n_around, n_along, 3))
    for j in range(n_along):
        ej = 1.0 + (e - 1.0) * w[j]
        cy = np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** ej
        cz = np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** ej
        cp[:, j, 0] = x[j]
        cp[:, j, 1] = a * r[j] * cy
        cp[:, j, 2] = b * r[j] * cz

    # periodic knots in u: uniform, all simple
    ku = np.arange(n_around + 1, dtype=float) / n_around
    mu = np.ones(n_around + 1, dtype=int)
    # clamped uniform knots in v
    nk = n_along - degree + 1
    kv = np.linspace(0, 1, nk)
    mv = np.ones(nk, dtype=int)
    mv[0] = mv[-1] = degree + 1

    return [
        NurbsPatch(
            degree_u=degree,
            degree_v=degree,
            ctrlpts=cp,
            weights=np.ones((n_around, n_along)),
            knots_u=ku,
            knots_v=kv,
            mults_u=mu,
            mults_v=mv,
            periodic_u=True,
            periodic_v=False,
            natural=True,
            face_index=0,
        )
    ]


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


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
    if not shells:  # single closed face: sewing returns the face itself
        from OCP.TopoDS import TopoDS_Shell

        bb, sh = BRep_Builder(), TopoDS_Shell()
        bb.MakeShell(sh)
        for f in _faces(sewn):
            bb.Add(sh, f)
        sh.Closed(True)
        shells = [sh]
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


def export_step(
    model_or_patches,
    path: str,
    tol: float = 1e-6,
    schema: str = "AP214IS",
    require_watertight: bool = True,
) -> TopoDS_Shape:
    """Write NURBS patches (or a CadModel) to a STEP file as a closed solid.

    ``schema``: "AP214IS" (default, widest compatibility incl. nTop) or
    "AP242DIS". Raises if the result is not watertight and
    ``require_watertight`` is set.
    """
    patches = model_or_patches.patches if isinstance(model_or_patches, CadModel) else model_or_patches
    shape = build_shape(patches, tol=tol)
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


# --------------------------------------------------------------------------
# Optimiser interface
# --------------------------------------------------------------------------


def pack_control_points(model_or_patches) -> Tuple[np.ndarray, list]:
    """Flatten all control points into one (N, 3) array (e.g. for JAX)."""
    patches = model_or_patches.patches if isinstance(model_or_patches, CadModel) else model_or_patches
    layout, chunks, off = [], [], 0
    for p in patches:
        n = p.ctrlpts.shape[0] * p.ctrlpts.shape[1]
        layout.append((off, p.ctrlpts.shape[:2]))
        chunks.append(p.ctrlpts.reshape(-1, 3))
        off += n
    return np.concatenate(chunks, axis=0), layout


def unpack_control_points(model_or_patches, x, layout, sync_shared: bool = True):
    """Inverse of :func:`pack_control_points`; returns new patches/model.

    With ``sync_shared`` the control points that coincided across patch
    boundaries in the input are averaged so neighbouring faces still meet.
    """
    is_model = isinstance(model_or_patches, CadModel)
    patches = model_or_patches.patches if is_model else model_or_patches
    x = np.asarray(x, dtype=float)
    new = []
    for p, (off, (nu, nv)) in zip(patches, layout):
        q = p.copy()
        q.ctrlpts = x[off : off + nu * nv].reshape(nu, nv, 3).copy()
        new.append(q)
    if sync_shared and len(patches) > 1:
        groups = shared_control_point_groups(patches)
        new = sync_shared_control_points(new, groups)
    if is_model:
        return CadModel(patches=new, shape=None, source=model_or_patches.source)
    return new


def shared_control_point_groups(patches: Sequence[NurbsPatch], tol: float = 1e-7) -> List[List[Tuple[int, int, int]]]:
    """Groups of (patch, i, j) boundary control points that coincide across
    different patches. Moving each group together keeps C0 between patches
    whose shared edge is a common control-point row."""
    pts, ids = [], []
    for k, p in enumerate(patches):
        nu, nv = p.shape
        for i in range(nu):
            for j in range(nv):
                if p.periodic_u and p.periodic_v:
                    continue
                on_bnd = (not p.periodic_u and i in (0, nu - 1)) or (not p.periodic_v and j in (0, nv - 1))
                if on_bnd:
                    pts.append(p.ctrlpts[i, j])
                    ids.append((k, i, j))
    if not pts:
        return []
    pts = np.asarray(pts)
    scale = max(np.ptp(pts, axis=0).max(), 1.0)
    keys = np.round(pts / (tol * scale)).astype(np.int64)
    buckets = {}
    for key, ident in zip(map(tuple, keys), ids):
        buckets.setdefault(key, []).append(ident)
    return [g for g in buckets.values() if len({k for k, _, _ in g}) > 1]


def sync_shared_control_points(patches, groups):
    for g in groups:
        mean = np.mean([patches[k].ctrlpts[i, j] for k, i, j in g], axis=0)
        for k, i, j in g:
            patches[k].ctrlpts[i, j] = mean
    return patches


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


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
