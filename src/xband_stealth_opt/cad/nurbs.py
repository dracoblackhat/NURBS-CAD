"""Exact NURBS patch containers, OpenCascade conversion and control-point packing.

Ported from ``cem_shape_opt.cad_io``. No tessellation anywhere: a patch holds the
control points, weights, knots and exact UV trim loops of one B-Rep face.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.Geom import Geom_BSplineSurface
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.GeomConvert import GeomConvert
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.GProp import GProp_GProps
from OCP.TColgp import TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape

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
    first: float = 0.0  # parameter range of the curve
    last: float = 1.0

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
    tags: Optional[List[str]] = None  # per patch: "fuselage", "wing", "tail", ... (None = not tagged)
    bodies: Optional[List[int]] = None  # per patch: index of the closed body it belongs to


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
        return CadModel(patches=new, shape=None, source=model_or_patches.source,
                        tags=model_or_patches.tags, bodies=model_or_patches.bodies)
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


