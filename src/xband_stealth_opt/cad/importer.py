"""STEP / IGES import to exact NURBS patches, the default smooth shell, and sharp
feature-edge extraction (leading edges, trailing edges, chines) for PTD."""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_NurbsConvert,
)
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.Geom import Geom_BSplineSurface
from OCP.Geom2d import Geom2d_BSplineCurve, Geom2d_TrimmedCurve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape

from .nurbs import CadModel, NurbsPatch, TrimCurve, _area, _faces, _to_bspline_surface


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
        first=float(bs.FirstParameter()),
        last=float(bs.LastParameter()),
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
        patch = NurbsPatch.from_occ(
            surf,
            reversed=face.Orientation() == TopAbs_REVERSED,
            natural=natural,
            wires=wires,
            face_index=k,
        )
        if not natural and len(wires) == 1 and _covers_whole_surface(patch):
            patch.natural = True
        patches.append(patch)
    return patches


def _covers_whole_surface(patch) -> bool:
    """A closed (periodic, pole to pole) face whose only wire walks the seam encloses no area in
    (u, v), so the usual loop test would trim everything away although the face is the whole
    surface. A loop without area cannot bound a part of the surface, so such a face is taken whole."""
    from .trim import domain, trim_polygons

    polys = trim_polygons(patch)
    if len(polys) != 1:
        return False
    x, y = polys[0][:, 0], polys[0][:, 1]
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    u0, u1, v0, v1 = domain(patch)
    return bool(area <= 1e-9 * (u1 - u0) * (v1 - v0))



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
# Entry points
# --------------------------------------------------------------------------


def load_cad(path: Optional[str] = None, **default_kw) -> CadModel:
    """Load a STEP / IGES file as exact NURBS patches, or build the default
    smooth shell when ``path`` is None (extra keywords go to
    :func:`make_default_shell`)."""
    from .exporter import build_shape

    if path is None:
        patches = make_default_shell(**default_kw)
        return CadModel(patches=patches, shape=build_shape(patches), source="default_shell")
    shape = read_shape(str(path))
    return CadModel(patches=extract_patches(shape), shape=shape, source=str(path))


def model_from_shape(shape: TopoDS_Shape, source: str = "shape") -> CadModel:
    """Exact NURBS patches (with trim loops) of an in-memory OpenCascade shape,
    e.g. a CadQuery / build123d solid: ``model_from_shape(wp.val().wrapped)``."""
    return CadModel(patches=extract_patches(shape), shape=shape, source=source)
