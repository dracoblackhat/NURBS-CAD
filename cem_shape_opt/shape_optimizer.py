"""Smooth, differentiable RCS shape optimiser for NURBS models.

Readjusts the outer-surface control points of a :class:`cad_io.CadModel` to
reduce Physical-Optics backscatter / bistatic scatter over user-defined
frequency and angle sectors, while

* never intruding into internal keep-in volumes (electronics, mounts,
  structural clearances), and
* keeping the surface fair and G2 (no ripples, curvature-continuous across
  patch boundaries and at degenerate poles).

Gradients come from ``jax.value_and_grad`` through the exact NURBS evaluation
and the PO integral of :mod:`cem_shape_opt.curved_cem`; the optimiser is
a SciPy quasi-Newton method fed by one jitted reverse-mode sweep per
evaluation: L-BFGS-B (box bounds = maximum displacement, augmented Lagrangian
for the keep-ins) or SLSQP (keep-ins and exact-C2 edges as true constraints
with ``jax.jacrev`` Jacobians). See :func:`optimize_shape` (``method=``) and
:func:`rcs_value_and_grad` for the raw control-point sensitivity dJ/dP.

Design parameterisations (both linear in the design vector, x = x0 + M z)
-------------------------------------------------------------------------
* :class:`FFDParam` (default): trivariate cubic B-spline Free-Form
  Deformation lattice around the body. The deformation is a C2 map of space,
  so coincident control points (shared patch edges, collapsed poles) move
  together and smoothness is inherited. Control points in the three rows
  nearest a degenerate pole move with the *affine* part of the FFD at the
  pole, which keeps the tangent plane and curvature at the pole exact (G2).
* :class:`DirectParam`: one variable per (group of coincident) control
  point(s), along the surface normal (``mode="normal"``) or free in xyz.
  Pole rows are frozen by default (exact G2 at poles).

Regularisation
--------------
* ``fair``: thin-plate bending energy of the displacement field,
  int |d2(S - S0)|^2 du dv, relative to that of the initial surface.
  Penalises ripples / curvature changes inside every patch.
* ``g1`` / ``g2``: across every shared patch edge, the normal-angle and
  normal-curvature jumps (three tangent directions -> full second
  fundamental form) are sampled exactly in JAX; increases over the initial
  model are penalised. Inside a patch G2 is automatic (B-spline degree >= 3,
  simple knots).

Keep-in volumes
---------------
Closed-form ``jax.numpy`` SDFs: :class:`KeepInSphere`, :class:`KeepInBox`
(oriented), :class:`KeepInCylinder`, :class:`KeepInCapsule`, and
:class:`KeepInUnion` (hard or smooth union of any of them). Arbitrary
internal parts: :func:`keep_in_from_cad` samples the part's STEP once into
an oriented point cloud (:class:`KeepInCloud`, signed plane distance to the
k nearest points with smooth blending) or a union of spheres
(:class:`KeepInPoints`); no CAD kernel call inside the loop. Every surface sample point must stay at
signed distance >= ``clearance`` outside every keep-in. With
``ensure_feasible=True`` (default) the final design is pulled back along the
straight path from the (feasible) start until a denser check grid is clear,
so the returned shape never intrudes, whatever the optimiser did.

Units: control points, keep-ins, clearance and ``max_disp`` are in model
units (mm for STEP/IGES); ``length_scale`` converts to metres for the EM.
"""

from __future__ import annotations

import csv
import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.optimize
from scipy.interpolate import BSpline

from . import curved_cem as cc  # enables x64
from .cad_io import CadModel, NurbsPatch, pack_control_points, unpack_control_points
from .visibility import RadarProfile, StealthGoal  # re-exported for optimize_shape(visibility_goals=...)

import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)

__all__ = [
    "Sector",
    "KeepInSphere",
    "KeepInBox",
    "KeepInCylinder",
    "KeepInPoints",
    "KeepInCapsule",
    "KeepInUnion",
    "KeepInCloud",
    "sample_cad_cloud",
    "keep_in_from_cad",
    "FFDParam",
    "DirectParam",
    "ShapeObjective",
    "ShapeOptResult",
    "optimize_shape",
    "rcs_value_and_grad",
    "ConstrainedParam",
    "evaluate_sectors",
    "StealthGoal",
    "RadarProfile",
    "optimize_design",
    "verify_with_mom",
    "MOM_FINETUNE_MAX_UNKNOWNS",
]

MOM_FINETUNE_MAX_UNKNOWNS = 400  # reverse-mode AD through the dense MoM solve: about 10 GB at this size

_POL = {"H": 0, "V": 1}


# --------------------------------------------------------------------------
# Threat sectors
# --------------------------------------------------------------------------


@dataclass
class Sector:
    """Frequency x angle sector over which scattering is to be reduced.

    ``az`` / ``el`` in degrees (curved_cem convention). With ``meshgrid``
    (default) 1-D ``az`` and ``el`` span a full grid; otherwise they are
    broadcast pairwise. ``bistatic=(inc_az, inc_el)`` fixes the transmitter
    and treats (az, el) as receiver directions; default is monostatic.

    ``aggregate``: ``"mean"`` minimises 10 log10(mean sigma) (energy over
    the sector); ``"max"`` minimises a soft maximum of the dBsm values with
    temperature ``softmax_db`` (suppresses the worst lobe/spike).
    """

    freqs: Sequence[float]
    az: Sequence[float]
    el: Sequence[float] = (0.0,)
    pols: Tuple[str, ...] = ("HH", "VV")
    weight: float = 1.0
    aggregate: str = "mean"
    softmax_db: float = 3.0
    meshgrid: bool = True
    bistatic: Optional[Tuple[float, float]] = None
    name: str = ""
    # surface material: None = PEC; a materials.Stack / preset string, or one
    # per patch -> the objective uses the impedance PO solver (po_ibc)
    material: object = None

    def angles(self):
        az = np.atleast_1d(np.asarray(self.az, float))
        el = np.atleast_1d(np.asarray(self.el, float))
        if self.meshgrid:
            az, el = np.meshgrid(az, el, indexing="ij")
        az, el = np.broadcast_arrays(az, el)
        return az.ravel(), el.ravel()

    def pol_index(self):
        return np.array([[_POL[p[0].upper()], _POL[p[1].upper()]] for p in self.pols], int)


def _sector_vectors(s: Sector):
    az, el = s.angles()
    so = cc.direction(az, el)
    eo = cc.pol_basis(az, el)
    if s.bistatic is None:
        return -so, so, eo, eo
    A = az.size
    ki = -jnp.broadcast_to(cc.direction(*s.bistatic), (A, 3))
    ei = jnp.broadcast_to(cc.pol_basis(*s.bistatic), (A, 2, 3))
    return ki, so, ei, eo


_SECTOR_MATERIAL = object()


def _sector_sigma(geom, s: Sector, vecs, shadow_width, max_elements, material=_SECTOR_MATERIAL):
    """sigma (F, A, P) [m^2] for the sector's polarisations. ``material``
    overrides the sector's own (e.g. a stack with traced thicknesses)."""
    ki, so, ei, eo = vecs
    if material is _SECTOR_MATERIAL:
        material = getattr(s, "material", None)
    if material is None:
        I = cc.po_scattering(geom, np.asarray(s.freqs, float), ki, so, ei, eo, shadow_width, max_elements)
    else:
        from .po_ibc import po_ibc_scattering

        I = po_ibc_scattering(geom, np.asarray(s.freqs, float), ki, so, ei, eo, material,
                              shadow_width=shadow_width, max_elements=max_elements)
    sig = cc._sigma(I, np.asarray(s.freqs, float))  # (F, A, 2, 2)
    pi = s.pol_index()
    return sig[..., pi[:, 0], pi[:, 1]]


def _aggregate_db(sig, s: Sector, floor=1e-30):
    if s.aggregate == "mean":
        return 10.0 * jnp.log10(jnp.maximum(jnp.mean(sig), floor))
    if s.aggregate == "max":
        db = 10.0 * jnp.log10(jnp.maximum(sig, floor)).ravel()
        t = s.softmax_db
        return t * (jax.scipy.special.logsumexp(db / t) - math.log(db.size))
    raise ValueError(f"unknown aggregate {s.aggregate!r}")


# --------------------------------------------------------------------------
# Keep-in volumes (signed distance, negative inside, model units)
# --------------------------------------------------------------------------


def _safe_norm(v):
    """Euclidean norm along the last axis with a zero (not NaN) gradient at
    v = 0, e.g. for samples inside a box or on a cylinder axis."""
    s = jnp.sum(v * v, axis=-1)
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


@dataclass
class KeepInSphere:
    center: Sequence[float]
    radius: float

    def sdf(self, r):
        return _safe_norm(r - jnp.asarray(self.center, float)) - self.radius


@dataclass
class KeepInBox:
    """Oriented box. ``rotation`` (3x3) columns are the box axes in model
    coordinates (identity = axis-aligned)."""

    center: Sequence[float]
    half_size: Sequence[float]
    rotation: Optional[np.ndarray] = None

    def sdf(self, r):
        R = jnp.eye(3) if self.rotation is None else jnp.asarray(self.rotation, float)
        q = jnp.abs((r - jnp.asarray(self.center, float)) @ R) - jnp.asarray(self.half_size, float)
        outside = _safe_norm(jnp.maximum(q, 0.0))
        return outside + jnp.minimum(jnp.max(q, axis=-1), 0.0)


@dataclass
class KeepInCylinder:
    p0: Sequence[float]
    p1: Sequence[float]
    radius: float

    def sdf(self, r):
        a, b = jnp.asarray(self.p0, float), jnp.asarray(self.p1, float)
        ax = b - a
        h = jnp.linalg.norm(ax)
        ax = ax / h
        t = (r - a) @ ax
        radial = _safe_norm(r - a - t[..., None] * ax) - self.radius
        axial = jnp.abs(t - 0.5 * h) - 0.5 * h
        q = jnp.stack([radial, axial], -1)
        return _safe_norm(jnp.maximum(q, 0.0)) + jnp.minimum(jnp.max(q, -1), 0.0)


@dataclass
class KeepInPoints:
    """Union of spheres of ``radius`` around ``points`` (N, 3): a generic
    keep-in for arbitrary component geometry. Use a radius at least the
    point spacing so the union is closed."""

    points: np.ndarray
    radius: float
    chunk: int = 4096

    def sdf(self, r):
        P = jnp.asarray(self.points, float)
        r2 = jnp.sum(r * r, -1)[:, None]
        best = jnp.full(r.shape[0], jnp.inf)
        for i in range(0, P.shape[0], self.chunk):
            p = P[i : i + self.chunk]
            d2 = r2 - 2.0 * r @ p.T + jnp.sum(p * p, -1)[None, :]
            best = jnp.minimum(best, jnp.min(d2, axis=1))
        return jnp.sqrt(jnp.maximum(best, 1e-300)) - self.radius


@dataclass
class KeepInCapsule:
    """Cylinder from ``p0`` to ``p1`` with hemispherical ends (exact SDF)."""

    p0: Sequence[float]
    p1: Sequence[float]
    radius: float

    def sdf(self, r):
        a, b = jnp.asarray(self.p0, float), jnp.asarray(self.p1, float)
        ab = b - a
        t = jnp.clip(((r - a) @ ab) / jnp.sum(ab * ab), 0.0, 1.0)
        d = r - a - t[..., None] * ab
        return _safe_norm(d) - self.radius


@dataclass
class KeepInUnion:
    """Union of keep-ins as one volume. ``blend`` > 0 (model units) gives a
    smooth union, -blend * logsumexp(-d_i / blend): fillets the creases
    between members so the SDF gradient is continuous everywhere. It lies
    at most blend * log(n_members) inside the exact union (conservative).
    ``blend`` = 0 is the exact (hard min) union."""

    members: Sequence
    blend: float = 0.0

    def sdf(self, r):
        d = jnp.stack([m.sdf(r) for m in self.members])
        if self.blend <= 0:
            return jnp.min(d, axis=0)
        return -self.blend * jax.scipy.special.logsumexp(-d / self.blend, axis=0)


@dataclass
class KeepInCloud:
    """Keep-in from an oriented point cloud of an arbitrary internal part:
    surface points ``points`` (N, 3) with outward unit ``normals`` (N, 3),
    sampled once before optimisation (:func:`keep_in_from_cad`). No CAD
    kernel call inside the loop.

    d(r) = sum_j w_j (r - q_j) . n_j with
    w = softmax(-|r - q_j|^2 / (2 tau^2)), tau = ``smooth`` * ``spacing``.
    The soft weights (gradient of a logsumexp smooth minimum over the
    point distances) remove the gradient jumps of a hard nearest-point
    lookup when the nearest neighbour switches.

    Neighbour search: the cloud is split once into kd-tree leaves of
    ``leaf_size`` points; each query blends over the points of its
    ``n_leaves`` nearest leaves (about 200 candidates instead of the whole
    cloud). ``k`` optionally restricts the blend to the k nearest of those
    (``k`` = 1 is the hard nearest-point plane distance).

    Exact on flat faces, error O(spacing^2 * curvature) on curved ones. Off
    sharp convex edges / corners it reads up to ~30 % / ~40 % closer than
    the true distance (safe side). Meant for the clearance band near the part; far away only
    the sign and rough size matter.
    """

    points: np.ndarray
    normals: np.ndarray
    spacing: float
    k: Optional[int] = None
    smooth: float = 0.7
    leaf_size: int = 32
    n_leaves: int = 6
    chunk: int = 8192

    def __post_init__(self):
        # balanced kd-tree leaves (median splits), built once in NumPy
        P = np.asarray(self.points, float)
        leaves = [np.arange(len(P))]
        while max(len(l) for l in leaves) > self.leaf_size:
            nxt = []
            for l in leaves:
                if len(l) <= self.leaf_size:
                    nxt.append(l)
                    continue
                ax = int(np.argmax(np.ptp(P[l], axis=0)))
                o = l[np.argsort(P[l, ax], kind="stable")]
                nxt += [o[: len(o) // 2], o[len(o) // 2 :]]
            leaves = nxt
        L = max(len(l) for l in leaves)
        self._leaf_idx = np.stack([np.concatenate([l, np.full(L - len(l), l[0])]) for l in leaves])
        self._leaf_pad = np.stack([np.arange(L) >= len(l) for l in leaves])
        self._centres = np.stack([P[l].mean(0) for l in leaves])

    def sdf(self, r):
        Q = jnp.asarray(self.points, float)
        Nrm = jnp.asarray(self.normals, float)
        C = jnp.asarray(self._centres)
        c2 = jnp.sum(C * C, -1)
        leaf_idx, leaf_pad = jnp.asarray(self._leaf_idx), jnp.asarray(self._leaf_pad)
        m = int(min(self.n_leaves, C.shape[0]))
        tau2 = (self.smooth * self.spacing) ** 2
        k = self.k

        def one_chunk(rc):
            # coarse: nearest leaves by centre (selection only, no gradient)
            dc2 = jnp.sum(rc * rc, -1)[:, None] - 2.0 * rc @ C.T + c2[None, :]
            _, li = jax.lax.top_k(-jax.lax.stop_gradient(dc2), m)
            idx = leaf_idx[li].reshape(rc.shape[0], -1)  # (R, m * L) candidates
            pad = leaf_pad[li].reshape(rc.shape[0], -1)
            diff = rc[:, None, :] - Q[idx]
            dist2 = jnp.where(pad, jnp.inf, jnp.sum(diff * diff, -1))
            plane = jnp.sum(diff * Nrm[idx], -1)
            if k is not None and k < dist2.shape[1]:
                _, kk = jax.lax.top_k(-jax.lax.stop_gradient(dist2), k)
                dist2 = jnp.take_along_axis(dist2, kk, axis=1)
                plane = jnp.take_along_axis(plane, kk, axis=1)
            dmin = jax.lax.stop_gradient(jnp.min(dist2, -1, keepdims=True))
            w = jax.nn.softmax(-(dist2 - dmin) / (2.0 * tau2), axis=-1)
            return jnp.sum(w * plane, -1)

        r = jnp.asarray(r)
        n = r.shape[0]
        if n <= self.chunk:
            return one_chunk(r)
        pad = (-n) % self.chunk
        rp = jnp.concatenate([r, jnp.zeros((pad, 3), r.dtype)]) if pad else r
        return jax.lax.map(one_chunk, rp.reshape(-1, self.chunk, 3)).reshape(-1)[:n]


def sample_cad_cloud(path_or_model, spacing: float):
    """Sample the surface of a CAD part (STEP/IGES path or CadModel) about
    every ``spacing`` model units. Returns (points (N, 3), outward unit
    normals (N, 3)). Runs the CAD kernel once, outside any optimisation."""
    from .cad_io import load_cad

    model = load_cad(path_or_model) if isinstance(path_or_model, str) else path_or_model
    pts, nrm = [], []
    for p in model.patches:
        u, v = _uniform_params(p, 8)
        S = _eval_np_grid(p, u, v)
        Lu = np.linalg.norm(np.diff(S, axis=0), axis=-1).sum(0).max() if S.shape[0] > 1 else 0.0
        Lv = np.linalg.norm(np.diff(S, axis=1), axis=-1).sum(1).max() if S.shape[1] > 1 else 0.0
        ku, kv = np.asarray(p.knots_u, float), np.asarray(p.knots_v, float)
        nu = int(np.clip(math.ceil(Lu / spacing), 2, 2000))
        nv = int(np.clip(math.ceil(Lv / spacing), 2, 2000))
        u = ku[0] + (np.arange(nu) + 0.5) * (ku[-1] - ku[0]) / nu
        v = kv[0] + (np.arange(nv) + 0.5) * (kv[-1] - kv[0]) / nv
        Bu = _basis_derivs(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, u)
        Bv = _basis_derivs(p.knots_v, p.mults_v, p.degree_v, p.periodic_v, v)
        w = np.asarray(p.weights, float)[..., None]
        e = lambda a, b, X: np.einsum("ai,bj,ijc->abc", a, b, X)
        Pw = p.ctrlpts * w
        W, Wu, Wv = e(Bu[0], Bv[0], w), e(Bu[1], Bv[0], w), e(Bu[0], Bv[1], w)
        S = e(Bu[0], Bv[0], Pw) / W
        Su = (e(Bu[1], Bv[0], Pw) - Wu * S) / W
        Sv = (e(Bu[0], Bv[1], Pw) - Wv * S) / W
        n = np.cross(Su, Sv)
        ln = np.linalg.norm(n, axis=-1)
        keep = ln > 1e-12 * max(ln.max(), 1e-300)
        if not getattr(p, "natural", True) and getattr(p, "wires", None):
            keep &= cc._trim_mask(p, u, v) > 0.5
        n = n / np.maximum(ln, 1e-300)[..., None] * (-1.0 if p.reversed else 1.0)
        pts.append(S[keep])
        nrm.append(n[keep])
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    # face orientation of a valid solid already points out; guard against
    # shells written inside-out
    if np.sum((pts - pts.mean(0)) * nrm) < 0:
        nrm = -nrm
    return pts, nrm


def keep_in_from_cad(path_or_model, spacing: float, radius: Optional[float] = None, kind: str = "cloud",
                     k: Optional[int] = None, smooth: float = 0.7):
    """Keep-in for an arbitrary internal part (STEP/IGES path or CadModel),
    sampled once every ~``spacing`` model units.

    ``kind="cloud"`` (default): :class:`KeepInCloud`, signed plane distance
    to the nearest oriented surface points with smooth blending (``k``).
    ``kind="spheres"``: :class:`KeepInPoints`, union of spheres of
    ``radius`` (default ``spacing``) around the samples; inflates the part
    by about the radius.
    """
    pts, nrm = sample_cad_cloud(path_or_model, spacing)
    if kind == "cloud":
        return KeepInCloud(pts, nrm, float(spacing), k=k, smooth=smooth)
    if kind == "spheres":
        return KeepInPoints(pts, spacing if radius is None else radius)
    raise ValueError("kind must be 'cloud' or 'spheres'")


def _keep_in_sdf(keep_ins, r):
    return jnp.min(jnp.stack([k.sdf(r) for k in keep_ins]), axis=0)


# --------------------------------------------------------------------------
# B-spline bases with second derivatives (NumPy, tabulated once)
# --------------------------------------------------------------------------


def _basis_derivs(knots, mults, p, periodic, t):
    """(N, dN, d2N), each (len(t), n_poles), OCC-style knots, periodic or
    clamped; same pole numbering as curved_cem._direction_basis."""
    knots = np.asarray(knots, float)
    mults = np.asarray(mults, int)
    t = np.asarray(t, float)
    if not periodic:
        flat = np.repeat(knots, mults)
        n = len(flat) - p - 1
        B = BSpline(flat, np.eye(n), p, extrapolate=True)
        tt = np.clip(t, flat[p], flat[n])
        return B(tt), B(tt, 1), B(tt, 2)
    T = knots[-1] - knots[0]
    flat = np.repeat(knots[:-1], mults[:-1])
    n = len(flat)
    j = np.arange(-p, n + p + 1)
    tau = flat[j % n] + T * np.floor_divide(j, n)
    B = BSpline(tau, np.eye(n + p), p, extrapolate=True)
    tt = np.clip(t, knots[0], knots[-1])
    cols = (np.arange(-p, n) + p - int(mults[0]) + 1) % n
    outs = []
    for d in range(3):
        E = B(tt, d)
        M = np.zeros((len(t), n))
        np.add.at(M.T, cols, E.T)
        outs.append(M)
    return tuple(outs)


def _uniform_params(patch, n_per_span):
    """Midpoint samples, ``n_per_span`` per knot span, in u and v."""
    def one(knots):
        k = np.asarray(knots, float)
        return np.concatenate([a + (np.arange(n_per_span) + 0.5) * (b - a) / n_per_span for a, b in zip(k[:-1], k[1:])])

    return one(patch.knots_u), one(patch.knots_v)


def _eval_np_grid(patch, u, v):
    Nu, _, _ = _basis_derivs(patch.knots_u, patch.mults_u, patch.degree_u, patch.periodic_u, u)
    Nv, _, _ = _basis_derivs(patch.knots_v, patch.mults_v, patch.degree_v, patch.periodic_v, v)
    w = patch.weights
    A = np.einsum("ai,bj,ijc->abc", Nu, Nv, patch.ctrlpts * w[..., None])
    W = (Nu @ w @ Nv.T)[..., None]
    return A / W


# --------------------------------------------------------------------------
# JAX surface evaluation with second derivatives
# --------------------------------------------------------------------------


@dataclass
class _GridPatch:
    """Tensor sample grid on one patch."""

    B: Tuple[np.ndarray, ...]  # Nu, dNu, d2Nu, Nv, dNv, d2Nv
    weights: np.ndarray
    offset: int
    shape: Tuple[int, int]
    reversed: bool
    mask: np.ndarray  # (Qu, Qv) 1 = sample on the face
    area: np.ndarray  # (Qu, Qv) parameter-cell area (for integrals)


@dataclass
class _PointSet:
    """Scattered (u, v) samples on one patch."""

    B: Tuple[np.ndarray, ...]  # per-point Nu, dNu, d2Nu (Q, nu); Nv, dNv, d2Nv (Q, nv)
    weights: np.ndarray
    offset: int
    shape: Tuple[int, int]
    reversed: bool


def _make_grid(patches, offsets, n_per_span, include_ends=False):
    """Uniform midpoint grid, ``n_per_span`` samples per knot span in u and
    v. ``include_ends`` adds samples exactly on the patch boundaries of
    non-periodic directions (zero integration weight), so nothing between
    the last midpoint and a patch edge goes unsampled."""
    out = []
    for p, off in zip(patches, offsets):
        u, v = _uniform_params(p, n_per_span)
        du = np.repeat(np.diff(np.asarray(p.knots_u, float)) / n_per_span, n_per_span)
        dv = np.repeat(np.diff(np.asarray(p.knots_v, float)) / n_per_span, n_per_span)
        if include_ends and not p.periodic_u:
            u = np.concatenate([[p.knots_u[0]], u, [p.knots_u[-1]]])
            du = np.concatenate([[0.0], du, [0.0]])
        if include_ends and not p.periodic_v:
            v = np.concatenate([[p.knots_v[0]], v, [p.knots_v[-1]]])
            dv = np.concatenate([[0.0], dv, [0.0]])
        Bu = _basis_derivs(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, u)
        Bv = _basis_derivs(p.knots_v, p.mults_v, p.degree_v, p.periodic_v, v)
        mask = np.ones((len(u), len(v)))
        if not getattr(p, "natural", True) and getattr(p, "wires", None):
            mask = cc._trim_mask(p, u, v)
        out.append(_GridPatch(Bu + Bv, np.asarray(p.weights, float), off, p.ctrlpts.shape[:2],
                              bool(p.reversed), mask, np.outer(du, dv)))
    return out


def _rational_derivs(P, w, Nu, dNu, d2Nu, Nv, dNv, d2Nv, ein, second=True):
    """S, Su, Sv[, Suu, Suv, Svv] of a rational surface. ``ein`` contracts
    (basis_u, basis_v, Pw) for a tensor grid or a point set."""
    Pw = P * w[..., None]
    wexp = w[..., None]
    A = ein(Nu, Nv, Pw)
    Au, Av = ein(dNu, Nv, Pw), ein(Nu, dNv, Pw)
    W = ein(Nu, Nv, wexp)
    Wu, Wv = ein(dNu, Nv, wexp), ein(Nu, dNv, wexp)
    S = A / W
    Su = (Au - Wu * S) / W
    Sv = (Av - Wv * S) / W
    if not second:
        return S, Su, Sv
    Auu, Auv, Avv = ein(d2Nu, Nv, Pw), ein(dNu, dNv, Pw), ein(Nu, d2Nv, Pw)
    Wuu, Wuv, Wvv = ein(d2Nu, Nv, wexp), ein(dNu, dNv, wexp), ein(Nu, d2Nv, wexp)
    Suu = (Auu - 2 * Wu * Su - Wuu * S) / W
    Svv = (Avv - 2 * Wv * Sv - Wvv * S) / W
    Suv = (Auv - Wu * Sv - Wv * Su - Wuv * S) / W
    return S, Su, Sv, Suu, Suv, Svv


def _ein_grid(Bu, Bv, X):
    return jnp.einsum("ai,bj,ijc->abc", Bu, Bv, X)


def _ein_pts(Bu, Bv, X):
    return jnp.einsum("qi,qj,ijc->qc", Bu, Bv, X)


def _patch_ctrl(x, off, shape):
    nu, nv = shape
    return x[off : off + nu * nv].reshape(nu, nv, 3)


def _grid_eval(x, g: _GridPatch, second=True):
    P = _patch_ctrl(x, g.offset, g.shape)
    B = [jnp.asarray(b) for b in g.B]
    return _rational_derivs(P, jnp.asarray(g.weights), B[0], B[1], B[2], B[3], B[4], B[5], _ein_grid, second)


def _pts_eval(x, ps: _PointSet, second=True):
    P = _patch_ctrl(x, ps.offset, ps.shape)
    B = [jnp.asarray(b) for b in ps.B]
    return _rational_derivs(P, jnp.asarray(ps.weights), B[0], B[1], B[2], B[3], B[4], B[5], _ein_pts, second)


def _unit_normal(Su, Sv, rev):
    c = jnp.cross(Su, Sv)
    n = c / jnp.maximum(jnp.linalg.norm(c, axis=-1, keepdims=True), 1e-300)
    return -n if rev else n


# --------------------------------------------------------------------------
# Topology: coincident control points, poles, shared edges
# --------------------------------------------------------------------------


def _coincident_groups(x0, tol_rel=1e-7):
    """group id (N,) such that control points at the same location share it."""
    scale = max(float(np.ptp(x0, axis=0).max()), 1e-12)
    keys = np.round(x0 / (tol_rel * scale)).astype(np.int64)
    _, gid = np.unique(keys, axis=0, return_inverse=True)
    return gid.ravel()


def _sides(p: NurbsPatch, off: int):
    """Boundary sides of a patch: (name, flat CP indices along the side,
    flat indices of the next two inward rows, along-edge direction 'u'/'v')."""
    nu, nv = p.ctrlpts.shape[:2]
    idx = off + np.arange(nu * nv).reshape(nu, nv)
    out = []
    if not p.periodic_u:
        out.append(("u0", idx[0, :], idx[1:3, :], "v"))
        out.append(("u1", idx[-1, :], idx[-2:-4:-1, :], "v"))
    if not p.periodic_v:
        out.append(("v0", idx[:, 0], idx[:, 1:3].T, "u"))
        out.append(("v1", idx[:, -1], idx[:, -2:-4:-1].T, "u"))
    return out


@dataclass
class _Topology:
    gid: np.ndarray
    poles: List[dict]  # {pole: idx, rows: (2, m) idx}
    edges: List[dict]  # matched shared sides


def _analyse_topology(patches, offsets, x0) -> _Topology:
    gid = _coincident_groups(x0)
    poles, sides = [], []
    for k, (p, off) in enumerate(zip(patches, offsets)):
        for name, line, rows, along in _sides(p, off):
            if len(set(gid[line])) == 1:
                poles.append(dict(patch=k, side=name, pole=int(line[0]), rows=rows))
            else:
                sides.append(dict(patch=k, side=name, line=line, along=along, key=tuple(gid[line])))
    edges, used = [], set()
    for a in range(len(sides)):
        if a in used:
            continue
        for b in range(a + 1, len(sides)):
            if b in used:
                continue
            A, B = sides[a], sides[b]
            if A["patch"] == B["patch"] and A["side"] == B["side"]:
                continue
            if A["key"] == B["key"]:
                flip = False
            elif A["key"] == B["key"][::-1]:
                flip = True
            else:
                continue
            edges.append(dict(a=A, b=B, flip=flip))
            used.update((a, b))
            break
    return _Topology(gid, poles, edges)


def _edge_pointsets(patches, offsets, edges, n_samples):
    """Matched scattered sample points on both sides of every shared edge."""
    out = []
    for e in edges:
        pts = []
        ns = max(n_samples, 2 * len(e["a"]["line"]) + 4)
        for key, flip in (("a", False), ("b", e["flip"])):
            s = e[key]
            p = patches[s["patch"]]
            ku, kv = np.asarray(p.knots_u, float), np.asarray(p.knots_v, float)
            f = (np.arange(ns) + 0.5) / ns
            if flip:
                f = 1.0 - f
            if s["along"] == "v":
                v = kv[0] + f * (kv[-1] - kv[0])
                u = np.full_like(v, ku[0] if s["side"] == "u0" else ku[-1])
            else:
                u = ku[0] + f * (ku[-1] - ku[0])
                v = np.full_like(u, kv[0] if s["side"] == "v0" else kv[-1])
            Bu = _basis_derivs(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, u)
            Bv = _basis_derivs(p.knots_v, p.mults_v, p.degree_v, p.periodic_v, v)
            pts.append(_PointSet(Bu + Bv, np.asarray(p.weights, float), offsets[s["patch"]],
                                 p.ctrlpts.shape[:2], bool(p.reversed)))
        ka = patches[e["a"]["patch"]]
        kb = patches[e["b"]["patch"]]
        ea = ka.knots_v if e["a"]["along"] == "v" else ka.knots_u
        eb = kb.knots_v if e["b"]["along"] == "v" else kb.knots_u
        na = (np.asarray(ea) - ea[0]) / (ea[-1] - ea[0])
        nb = (np.asarray(eb) - eb[0]) / (eb[-1] - eb[0])
        if e["flip"]:
            nb = 1.0 - nb[::-1]
        if len(na) != len(nb) or not np.allclose(na, nb, atol=1e-6):
            warnings.warn("shared edge with different knot spacing: G1/G2 samples are matched by "
                          "normalised parameter and may be offset along the edge")
        out.append((pts[0], pts[1], e["a"]["along"]))
    return out


# --------------------------------------------------------------------------
# Parameterisations
# --------------------------------------------------------------------------


class _LinearParam:
    """x = x0 + M(z). Subclasses set n, x0, lower, upper and implement
    ``delta(z)`` (JAX)."""

    n: int
    x0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def x_of(self, z):
        return jnp.asarray(self.x0) + self.delta(z)

    def delta(self, z):  # pragma: no cover - abstract
        raise NotImplementedError


class DirectParam(_LinearParam):
    """Direct control-point design variables.

    mode="normal": one scalar per free group of coincident control points,
    moving along the averaged outward surface normal at its Greville point.
    mode="xyz": three per group. ``direction`` limits normal moves to
    "both", "outward" (only add material) or "inward".

    ``freeze_pole_rows`` rows next to each collapsed pole are fixed (with
    the pole) so position, tangent plane and curvature at poles are exactly
    preserved. ``freeze`` is an optional (N,) bool mask of further fixed
    control points. Coincident points always move together.
    """

    def __init__(self, model, mode="normal", max_disp=None, direction="both",
                 freeze_pole_rows: int = 2, freeze: Optional[np.ndarray] = None):
        patches = getattr(model, "patches", model)
        x0, layout = pack_control_points(patches)
        self.x0, self.layout, self.mode = x0, layout, mode
        offsets = [o for o, _ in layout]
        topo = _analyse_topology(patches, offsets, x0)
        frozen = np.zeros(len(x0), bool) if freeze is None else np.asarray(freeze, bool).copy()
        for pl in topo.poles:
            frozen[pl["pole"]] = True
            frozen[pl["rows"][: max(freeze_pole_rows, 0)].ravel()] = True
        gid = topo.gid
        frozen_g = np.zeros(gid.max() + 1, bool)
        np.logical_or.at(frozen_g, gid, frozen)
        free_groups = np.flatnonzero(~frozen_g)
        var_of_group = -np.ones(gid.max() + 1, int)
        var_of_group[free_groups] = np.arange(len(free_groups))
        self.var = var_of_group[gid]  # (N,) -1 = fixed
        ng = len(free_groups)
        if max_disp is None:
            max_disp = 0.1 * float(np.ptp(x0, axis=0).max())
        self.max_disp = float(max_disp)
        if mode == "normal":
            nrm = _greville_normals(patches, offsets)
            gn = np.zeros((gid.max() + 1, 3))
            np.add.at(gn, gid, nrm)
            gn /= np.maximum(np.linalg.norm(gn, axis=-1, keepdims=True), 1e-300)
            self.dirs = gn[gid]
            self.n = ng
            lo = {"both": -1.0, "outward": 0.0, "inward": -1.0}[direction]
            hi = {"both": 1.0, "outward": 1.0, "inward": 0.0}[direction]
            self.lower, self.upper = np.full(ng, lo), np.full(ng, hi)
        elif mode == "xyz":
            self.n = 3 * ng
            self.lower, self.upper = -np.ones(self.n), np.ones(self.n)
        else:
            raise ValueError(mode)

    def delta(self, z):
        z = jnp.asarray(z) * self.max_disp
        fixed = self.var < 0
        idx = np.where(fixed, 0, self.var)
        if self.mode == "normal":
            zz = jnp.where(jnp.asarray(fixed), 0.0, z[idx])
            return zz[:, None] * jnp.asarray(self.dirs)
        Z = z.reshape(-1, 3)
        return jnp.where(jnp.asarray(fixed)[:, None], 0.0, Z[idx])


def _greville_normals(patches, offsets):
    out = np.zeros((sum(p.ctrlpts.shape[0] * p.ctrlpts.shape[1] for p in patches), 3))
    for p, off in zip(patches, offsets):
        nu, nv = p.ctrlpts.shape[:2]
        gu = _greville(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, nu)
        gv = _greville(p.knots_v, p.mults_v, p.degree_v, p.periodic_v, nv)
        Bu = _basis_derivs(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, gu)
        Bv = _basis_derivs(p.knots_v, p.mults_v, p.degree_v, p.periodic_v, gv)
        w = p.weights
        Pw = p.ctrlpts * w[..., None]
        e = lambda a, b, X: np.einsum("ai,bj,ijc->abc", a, b, X)
        A, Au, Av = e(Bu[0], Bv[0], Pw), e(Bu[1], Bv[0], Pw), e(Bu[0], Bv[1], Pw)
        W, Wu, Wv = (e(Bu[0], Bv[0], w[..., None]), e(Bu[1], Bv[0], w[..., None]), e(Bu[0], Bv[1], w[..., None]))
        S = A / W
        n = np.cross((Au - Wu * S) / W, (Av - Wv * S) / W)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)
        if p.reversed:
            n = -n
        out[off : off + nu * nv] = n.reshape(-1, 3)
    return out


def _greville(knots, mults, p, periodic, n):
    """Parameter where each pole's basis function peaks (Greville-like),
    nudged off the domain ends (degenerate boundaries)."""
    k = np.asarray(knots, float)
    eps = 1e-4 * (k[-1] - k[0])
    t = np.linspace(k[0] + eps, k[-1] - eps, 64 * n + 1)
    N, _, _ = _basis_derivs(knots, mults, p, periodic, t)
    return t[np.argmax(N, axis=0)]


class FFDParam(_LinearParam):
    """Trivariate cubic B-spline Free-Form Deformation.

    ``lattice`` = number of lattice control points per axis (x, y, z) over
    the model's bounding box padded by ``pad`` (fraction). ``axes`` selects
    which displacement components are designed (default all three).
    ``fixed_layers`` freezes that many outer lattice layers (deformation then
    fades to zero near the box faces). ``max_disp`` bounds each lattice
    displacement (model units, default 10 % of the box size).

    Rows next to a collapsed pole use the affine (first-order) part of the
    FFD at the pole, so tangent plane and curvature at the pole stay exactly
    continuous (affine images of C2 surfaces are C2).
    """

    def __init__(self, model, lattice=(6, 5, 5), degree=3, pad=0.1, axes=(0, 1, 2),
                 fixed_layers: int = 0, max_disp=None, pole_rows: int = 2):
        patches = getattr(model, "patches", model)
        x0, layout = pack_control_points(patches)
        self.x0, self.layout = x0, layout
        offsets = [o for o, _ in layout]
        topo = _analyse_topology(patches, offsets, x0)
        lo, hi = x0.min(0), x0.max(0)
        ext = np.maximum(hi - lo, 1e-9 * max(np.ptp(x0), 1.0))
        lo, hi = lo - pad * ext, hi + pad * ext
        self.box = (lo, hi)
        size = hi - lo
        lattice = tuple(int(n) for n in lattice)
        degs = [min(degree, n - 1) for n in lattice]
        bases, dbases = [], []
        for d in range(3):
            n, p = lattice[d], degs[d]
            knots = np.concatenate([np.zeros(p), np.linspace(0, 1, n - p + 1), np.ones(p)])
            spl = BSpline(knots, np.eye(n), p, extrapolate=True)
            s = np.clip((x0[:, d] - lo[d]) / size[d], 0, 1)
            bases.append(spl(s))
            dbases.append(spl(s, 1) / size[d])
        Bx, By, Bz = bases
        B = np.einsum("ni,nj,nk->nijk", Bx, By, Bz).reshape(len(x0), -1)
        # affine pole lock: B_l(y) ~ B_l(y0) + grad B_l(y0) . (y - y0)
        for pl in topo.poles:
            i0 = pl["pole"]
            G = np.stack([
                np.einsum("i,j,k->ijk", dbases[0][i0], By[i0], Bz[i0]).ravel(),
                np.einsum("i,j,k->ijk", Bx[i0], dbases[1][i0], Bz[i0]).ravel(),
                np.einsum("i,j,k->ijk", Bx[i0], By[i0], dbases[2][i0]).ravel(),
            ])  # (3, L)
            for r in pl["rows"][:pole_rows].ravel():
                B[r] = B[i0] + (x0[r] - x0[i0]) @ G
        # coincident points: identical rows (pole-locked row wins)
        locked = np.zeros(len(x0), bool)
        for pl in topo.poles:
            locked[pl["rows"][:pole_rows].ravel()] = True
        gid = topo.gid
        for g in np.unique(gid[locked]):
            members = np.flatnonzero(gid == g)
            src = members[locked[members]][0]
            B[members] = B[src]
        self.lattice = lattice
        L = int(np.prod(lattice))
        free = np.ones(lattice, bool)
        if fixed_layers > 0:
            f = fixed_layers
            free[:f], free[-f:] = False, False
            free[:, :f], free[:, -f:] = False, False
            free[:, :, :f], free[:, :, -f:] = False, False
        self.free_lattice = np.flatnonzero(free.ravel())
        self.axes = tuple(axes)
        self.B = B[:, self.free_lattice]
        self.n = len(self.free_lattice) * len(self.axes)
        self.max_disp = float(0.1 * size.max() if max_disp is None else max_disp)
        self.lower, self.upper = -np.ones(self.n), np.ones(self.n)
        self.L = L

    def delta(self, z):
        Z = (jnp.asarray(z) * self.max_disp).reshape(len(self.free_lattice), len(self.axes))
        D = jnp.zeros((len(self.free_lattice), 3)).at[:, jnp.asarray(self.axes)].set(Z)
        return jnp.asarray(self.B) @ D

    def lattice_points(self, z=None):
        """Lattice control points (nx, ny, nz, 3) (deformed if z is given)."""
        lo, hi = self.box
        g = [np.linspace(lo[d], hi[d], self.lattice[d]) for d in range(3)]
        P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        if z is not None:
            Z = np.asarray(z).reshape(len(self.free_lattice), len(self.axes)) * self.max_disp
            P[self.free_lattice[:, None], np.asarray(self.axes)[None, :]] += Z
        return P.reshape(*self.lattice, 3)


class ConstrainedParam(_LinearParam):
    """Restricts a linear parameterisation to the null space of linear
    equality constraints G z = 0: z = Z y with Z orthonormal. Used to make
    shared patch edges that start out parametrically C2 stay exactly C2
    (hence G2). The base box bounds become a stiff penalty (``soft_bounds``)."""

    def __init__(self, base: _LinearParam, G: np.ndarray, rtol: float = 1e-9):
        self.base = base
        self.x0, self.layout = base.x0, base.layout
        if G.size:
            U, sv, Vt = np.linalg.svd(G, full_matrices=True)
            rank = int(np.sum(sv > rtol * max(sv.max(), 1e-300)))
            self.Z = Vt[rank:].T
        else:
            self.Z = np.eye(base.n)
        self.n = self.Z.shape[1]
        self.soft_bounds = (np.asarray(base.lower, float), np.asarray(base.upper, float))
        lim = float(np.max(np.abs(np.concatenate(self.soft_bounds))))
        self.lower, self.upper = -np.full(self.n, lim), np.full(self.n, lim)
        self.max_disp = getattr(base, "max_disp", None)

    def base_z(self, y):
        return jnp.asarray(self.Z) @ jnp.asarray(y)

    def delta(self, y):
        return self.base.delta(self.base_z(y))


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------


class ShapeObjective:
    """Assembles RCS, regularisation and keep-in terms as JAX functions of
    the normalised design vector z (L-BFGS-B variables in [lower, upper])."""

    def __init__(self, model, sectors: Sequence[Sector], param: _LinearParam,
                 keep_ins=(), clearance=0.0, length_scale=1.0,
                 w_fair=1.0, w_g1=1e4, w_g2=10.0,
                 quad_order=6, cell_size=0.5, shadow_width=0.02, max_elements=2**23,
                 constraint_samples_per_span=16, edge_samples=16, fair_samples_per_span=4,
                 sampling_margin=True, w_volume=0.0,
                 optimize_thickness=False, thickness_bounds=None, max_total_thickness=None, w_thickness=0.0,
                 visibility_goals=(), w_visibility=1.0, w_rcs=1.0, solver="po", mom_kw=None):
        self.patches = list(getattr(model, "patches", model))
        self.model = model
        self.sectors = list(sectors)
        self.param = param
        self.goals = list(visibility_goals or ())
        self.w_visibility, self.w_rcs, self.w_thickness = float(w_visibility), float(w_rcs), float(w_thickness)
        self._setup_materials(optimize_thickness, thickness_bounds, max_total_thickness)
        self.keep_ins = list(keep_ins)
        self.clearance = float(clearance)
        self.length_scale = float(length_scale)
        self.w_fair, self.w_g1, self.w_g2 = float(w_fair), float(w_g1), float(w_g2)
        self.shadow_width = float(shadow_width)
        self.max_elements = int(max_elements)
        x0 = param.x0
        offsets = [o for o, _ in param.layout]
        self.Lref = float(np.linalg.norm(np.ptp(x0, axis=0)))

        f_max = max(float(np.max(s.freqs)) for s in self.sectors)
        self.quad = cc.build_quadrature(self.patches, f_max, order=quad_order, cell_size=cell_size,
                                        length_scale=length_scale)
        self.vecs = [_sector_vectors(s) for s in self.sectors]
        self.solver = str(solver or "po").lower().replace("_", "-")
        self.solver = {"mom": "mom-ibc", "auto": "po", "po-ibc": "po", "po-pec": "po"}.get(self.solver, self.solver)
        if self.solver not in ("po", "mom-ibc"):
            raise ValueError("solver must be 'po' / 'po-ibc' or 'mom-ibc'")
        self.mom = self.mom_mesh = None
        if self.solver == "mom-ibc":
            self._setup_mom(f_max, mom_kw)

        # fairness grid + initial bending energy
        self.fair_grid = _make_grid(self.patches, offsets, fair_samples_per_span)
        self.fair_ref = float(self._bending(jnp.asarray(x0), None)) or 1.0

        # keep-in grid and dense check grid
        # Keep-in SDF sampling: dense uniform (u, v) grids including the patch
        # edges, independent of the (sparser, edge-avoiding) Gauss-Legendre
        # quadrature nodes of the PO integral.
        self.constraint_samples_per_span = int(constraint_samples_per_span)
        self.cgrid = _make_grid(self.patches, offsets, constraint_samples_per_span, include_ends=True)
        self.check_grid = _make_grid(self.patches, offsets, 3 * constraint_samples_per_span, include_ends=True)
        self.cscale = max(self.clearance, 1e-3 * self.Lref)
        self.w_volume = float(w_volume)
        self.vol0 = float(self.volume(jnp.asarray(x0))) or 1.0
        # The optimiser only sees the surface at the sample points. A keep-in
        # corner between two samples can be closer than either sample says, so
        # the optimisation grid uses a clearance padded by the worst case for
        # the initial sample spacing s: sqrt(c^2 + (s/2)^2) - c.
        self.clear_opt = self.clearance
        self.sample_spacing = 0.0
        if self.keep_ins and sampling_margin:
            sp = 0.0
            for g in self.cgrid:
                S = np.asarray(_grid_eval(jnp.asarray(x0), g, second=False)[0])
                du = np.linalg.norm(np.diff(S, axis=0), axis=-1).max() if S.shape[0] > 1 else 0.0
                dv = np.linalg.norm(np.diff(S, axis=1), axis=-1).max() if S.shape[1] > 1 else 0.0
                sp = max(sp, math.hypot(du, dv))
            self.clear_opt = math.hypot(self.clearance, 0.5 * sp)
            self.sample_spacing = sp

        # shared edges
        topo = _analyse_topology(self.patches, offsets, x0)
        self.topology = topo
        self.edge_sets = _edge_pointsets(self.patches, offsets, topo.edges, edge_samples)
        self.c2_edges = []
        if self.edge_sets:
            m1, m2 = self._edge_metrics(jnp.asarray(x0))
            self.g1_0, self.g2_0 = np.asarray(m1), np.asarray(m2)
        else:
            self.g1_0 = self.g2_0 = None
        self.rcs0 = np.asarray(self.sector_db(param.x_of(jnp.zeros(param.n))))

    # -- materials / coating thickness design variables --------------------
    def _setup_materials(self, optimize_thickness, bounds, max_total):
        """Resolve every sector's material once, find the distinct stacks and
        lay their slab thicknesses out as extra design variables."""
        from . import materials as mat

        cache: Dict[object, object] = {}

        def one(m):
            key = m if isinstance(m, str) else id(m)
            if key not in cache:
                cache[key] = (m, mat.as_stack(m))  # keep m alive so id() stays unique
            return cache[key][1]

        self.sector_mats = []
        for s in self.sectors:
            m = getattr(s, "material", None)
            self.sector_mats.append(None if m is None else [one(a) for a in m]
                                    if isinstance(m, (list, tuple)) else one(m))
        uniq: Dict[int, object] = {}
        for m in self.sector_mats:
            for st in (m if isinstance(m, list) else [m]):
                if st is not None:
                    uniq.setdefault(id(st), st)
        self.stacks = list(uniq.values())
        self.t_slices: Dict[int, slice] = {}
        self.t_names: List[str] = []
        t0, i = [], 0
        for st in self.stacks:
            slabs = [l for l in st.layers if l.material is not None]
            if slabs:
                self.t_slices[id(st)] = slice(i, i + len(slabs))
                i += len(slabs)
                t0 += [float(l.thickness) for l in slabs]
                self.t_names += [f"{st.name}/{k}:{l.name or l.material.name}" for k, l in enumerate(slabs)]
        self.t_all0 = np.asarray(t0, float)
        self.nt = 0
        if not optimize_thickness:
            return
        if not t0:
            raise ValueError("optimize_thickness needs a Sector.material with at least one slab layer "
                             "(PEC / pure sheet stacks have no thickness to optimise)")
        self.nt = len(t0)
        self.t0 = self.t_all0
        if bounds is None:
            lo, hi = 0.2 * self.t0, 3.0 * self.t0
        else:
            lo = np.array(np.broadcast_to(np.asarray(bounds[0], float), self.t0.shape))
            hi = np.array(np.broadcast_to(np.asarray(bounds[1], float), self.t0.shape))
        if np.any(lo < 0) or np.any(lo > hi):
            raise ValueError("thickness_bounds must satisfy 0 <= lower <= upper [m]")
        if np.any(self.t0 < lo - 1e-15) or np.any(self.t0 > hi + 1e-15):
            raise ValueError("thickness_bounds must contain the starting layer thicknesses")
        self.t_lo, self.t_hi = lo, hi
        span = hi - lo
        self.t_span = np.where(span > 0, span, 1.0)
        # design variable w: t = t0 + span * w
        self.tw_lower = np.where(span > 0, (lo - self.t0) / self.t_span, 0.0)
        self.tw_upper = np.where(span > 0, (hi - self.t0) / self.t_span, 0.0)
        self.t_total_max = None
        if max_total is not None:
            mt = np.broadcast_to(np.asarray(max_total, float), (len(self.t_slices),))
            self.t_total_max = {k: float(v) for k, v in zip(self.t_slices, mt)}

    def _setup_mom(self, f_max, mom_kw):
        from . import mom_ibc

        kw = dict(mom_kw or {})
        solver_kw = dict(kw.pop("solver_kw", {}) or {})
        m0 = self.sector_mats[0]
        for m in self.sector_mats[1:]:
            same = (m is m0) or (isinstance(m, list) and isinstance(m0, list) and len(m) == len(m0)
                                 and all(a is b for a, b in zip(m, m0)))
            if not same:
                raise ValueError("solver='mom-ibc' needs the same material on every sector")
        self.mom_mesh = mom_ibc.build_mesh(self.patches, f_max, length_scale=self.length_scale, **kw)
        self.mom = mom_ibc.MoMSolver(self.mom_mesh, m0, **solver_kw)
        logger.info("MoM-IBC objective: %s", self.mom_mesh.summary())

    @property
    def nz(self) -> int:
        """Number of shape design variables (the rest are thicknesses)."""
        return int(self.param.n)

    @property
    def n_design(self) -> int:
        return self.nz + self.nt

    def x_of(self, z):
        """Packed control points for the (shape part of the) design vector."""
        return self.param.x_of(z[: self.nz])

    def t_of(self, z):
        """Slab thicknesses [m] for the design vector (None if not optimised)."""
        if not self.nt:
            return None
        return jnp.asarray(self.t0) + jnp.asarray(self.t_span) * z[self.nz:]

    def stacks_with(self, t):
        """The distinct material stacks with the thickness vector ``t`` [m]."""
        return [st.with_thicknesses(t[self.t_slices[id(st)]]) if id(st) in self.t_slices else st
                for st in self.stacks]

    def _sector_materials(self, t):
        if t is None:
            return self.sector_mats
        new = {id(st): n for st, n in zip(self.stacks, self.stacks_with(t))}
        return [None if m is None else [new[id(a)] for a in m] if isinstance(m, list) else new[id(m)]
                for m in self.sector_mats]

    def thickness_terms(self, t):
        """(relative total-thickness change, max-total-thickness violation^2)."""
        rel = jnp.sum(t) / float(np.sum(self.t0)) - 1.0
        over = 0.0
        if self.t_total_max:
            for key, lim in self.t_total_max.items():
                over = over + jnp.maximum(jnp.sum(t[self.t_slices[key]]) / lim - 1.0, 0.0) ** 2
        return rel, over

    # -- terms -------------------------------------------------------------
    def sector_sigmas(self, x, t=None, shadow_width=None):
        """List of sigma (F, A, P) [m^2], one per sector, for control points
        ``x`` and (optionally) slab thicknesses ``t``."""
        sw = self.shadow_width if shadow_width is None else shadow_width
        if self.mom is not None:
            coef = self.mom_mesh.coef_of(x)
            static = self.mom.static_parts(coef)
            th = None if t is None else [t[self.t_slices[id(st)]] if id(st) in self.t_slices else None
                                         for st in self.mom.stacks]
            out = []
            for s, (ki, so, ei, eo) in zip(self.sectors, self.vecs):
                f = np.asarray(s.freqs, float)
                sig = cc._sigma(self.mom.scatter_jax(coef, f, ki, so, ei, eo, thicknesses=th, static=static), f)
                pi = s.pol_index()
                out.append(sig[..., pi[:, 0], pi[:, 1]])
            return out
        geom = cc.surface_geometry(x, self.quad)
        return [_sector_sigma(geom, s, v, sw, self.max_elements, m)
                for s, v, m in zip(self.sectors, self.vecs, self._sector_materials(t))]

    def sector_db(self, x, shadow_width=None, t=None):
        return jnp.stack([_aggregate_db(sig, s)
                          for sig, s in zip(self.sector_sigmas(x, t, shadow_width), self.sectors)])

    def visibility_penalty(self, sigmas):
        """Sum of the stealth-goal penalties [dB^2] over the sectors each
        goal applies to (mean over those sectors)."""
        tot = 0.0
        for g in self.goals:
            idx = [i for i in range(len(self.sectors)) if g.applies_to(i)]
            if not idx:
                continue
            pen = 0.0
            for i in idx:
                pen = pen + g.penalty(sigmas[i], np.asarray(self.sectors[i].freqs, float))
            tot = tot + g.weight * pen / len(idx)
        return tot

    def _bending(self, x, x0):
        tot = 0.0
        for g in self.fair_grid:
            _, _, _, Suu, Suv, Svv = _grid_eval(x, g)
            if x0 is not None:
                _, _, _, Suu0, Suv0, Svv0 = _grid_eval(x0, g)
                Suu, Suv, Svv = Suu - Suu0, Suv - Suv0, Svv - Svv0
            e = jnp.sum(Suu**2, -1) + 2 * jnp.sum(Suv**2, -1) + jnp.sum(Svv**2, -1)
            tot = tot + jnp.sum(e * jnp.asarray(g.area * g.mask))
        return tot

    def fairness(self, x):
        return self._bending(x, jnp.asarray(self.param.x0)) / self.fair_ref

    def _edge_metrics(self, x, only=None):
        """Per-sample |nA x nB|^2 and (L * curvature jump)^2 (max over three
        tangent directions) on all shared edges."""
        g1s, g2s = [], []
        for pa, pb, along in (self.edge_sets if only is None else [self.edge_sets[i] for i in only]):
            A = _pts_eval(x, pa)
            B = _pts_eval(x, pb)
            nA = _unit_normal(A[1], A[2], pa.reversed)
            nB = _unit_normal(B[1], B[2], pb.reversed)
            g1s.append(jnp.sum(jnp.cross(nA, nB) ** 2, -1))
            T = A[2] if along == "v" else A[1]
            T = T / jnp.linalg.norm(T, axis=-1, keepdims=True)
            X = jnp.cross(nA, T)
            sgn = jnp.sign(jnp.sum(nA * nB, -1))[:, None]
            jumps = []
            for d in (T, X, (T + X) / math.sqrt(2.0)):
                jumps.append(_normal_curv(A, nA, d) - _normal_curv(B, nB * sgn, d))
            jumps = jnp.stack(jumps, -1) * self.Lref
            g2s.append(jnp.max(jumps**2, -1))
        return jnp.concatenate(g1s), jnp.concatenate(g2s)

    def seam_constraints(self, x, g1_tol_deg=0.1, g2_tol=0.05):
        """Strict seam continuity as inequalities (>= 0 feasible), two per
        shared edge that is not already held exactly C2:
        1 - mean(excess sin^2 normal angle) / sin^2(g1_tol_deg) and
        1 - mean(excess (Lref * curvature jump)^2) / g2_tol^2, where excess
        is the increase over the initial model at each edge sample."""
        held = {i for i, _ in self.c2_edges}
        out, off = [], 0
        t1, t2 = math.sin(math.radians(g1_tol_deg)) ** 2, g2_tol**2
        for i, (pa, _, _) in enumerate(self.edge_sets):
            n = pa.B[0].shape[0]
            if i not in held:
                m1, m2 = self._edge_metrics(x, only=[i])
                e1 = jnp.mean(jnp.maximum(m1 - jnp.asarray(self.g1_0[off : off + n]), 0.0))
                e2 = jnp.mean(jnp.maximum(m2 - jnp.asarray(self.g2_0[off : off + n]), 0.0))
                out += [1.0 - e1 / t1, 1.0 - e2 / t2]
            off += n
        return jnp.stack(out) if out else jnp.zeros((0,))

    def volume(self, x):
        """Enclosed volume (model units^3) by the divergence theorem,
        (1/3) sum r . (r_u x r_v) du dv on the constraint grid."""
        V = 0.0
        for g in self.cgrid:
            S, Su, Sv = _grid_eval(x, g, second=False)
            f = jnp.sum(S * jnp.cross(Su, Sv), -1) * jnp.asarray(g.area * g.mask)
            V = V + (-1.0 if g.reversed else 1.0) * jnp.sum(f)
        return V / 3.0

    def volume_ratio(self, x):
        return self.volume(x) / self.vol0 - 1.0

    def c2_edge_residual(self, x, edges=None):
        """Linear residual [S_A - S_B, dA - a dB, ddA - a^2 ddB] (cross-edge
        derivatives) at the samples of the edges that are parametrically C2
        in the initial model (``self.c2_edges``)."""
        edges = self.c2_edges if edges is None else edges
        out = []
        for i, alpha in edges:
            pa, pb, along = self.edge_sets[i]
            A, B = _pts_eval(x, pa), _pts_eval(x, pb)
            c = 1 if along == "v" else 2  # cross-edge first derivative index
            cc2 = 3 if along == "v" else 5
            out += [A[0] - B[0], A[c] - alpha * B[c], (A[cc2] - alpha**2 * B[cc2]) / max(abs(alpha), 1e-300)]
        if not out:
            return jnp.zeros((0,))
        return jnp.concatenate([o.ravel() for o in out])

    def _detect_c2_edges(self, tol=1e-6):
        x0 = jnp.asarray(self.param.x0)
        found = []
        for i, (pa, pb, along) in enumerate(self.edge_sets):
            A, B = _pts_eval(x0, pa), _pts_eval(x0, pb)
            c, c2 = (1, 3) if along == "v" else (2, 5)
            dA, dB = np.asarray(A[c]), np.asarray(B[c])
            alpha = float(np.sum(dA * dB) / max(np.sum(dB * dB), 1e-300))
            scale1 = np.linalg.norm(dA) + 1e-300
            scale2 = np.linalg.norm(np.asarray(A[c2])) + np.linalg.norm(dA) / self.Lref + 1e-300
            r1 = np.linalg.norm(dA - alpha * dB) / scale1
            r2 = np.linalg.norm(np.asarray(A[c2]) - alpha**2 * np.asarray(B[c2])) / scale2
            if r1 < tol and r2 < 1e3 * tol:
                found.append((i, alpha))
        return found

    def continuity(self, x):
        if not self.edge_sets:
            return 0.0, 0.0
        m1, m2 = self._edge_metrics(x)
        p1 = jnp.mean(jnp.maximum(m1 - jnp.asarray(self.g1_0), 0.0))
        p2 = jnp.mean(jnp.maximum(m2 - jnp.asarray(self.g2_0), 0.0))
        return p1, p2

    def keep_in_h(self, x, grid=None):
        """Normalised constraint values h = (clearance - sdf) / scale on the
        sample grid; feasible where h <= 0 (masked samples give -1)."""
        c = self.clear_opt if grid is None else self.clearance
        grid = self.cgrid if grid is None else grid
        hs = []
        for g in grid:
            S = _grid_eval(x, g, second=False)[0].reshape(-1, 3)
            h = (c - _keep_in_sdf(self.keep_ins, S)) / self.cscale
            hs.append(jnp.where(jnp.asarray(g.mask.ravel()) > 0.5, h, -1.0))
        return jnp.concatenate(hs)

    def min_clearance(self, x, dense=True):
        """Smallest signed distance from the surface samples to any keep-in
        (model units)."""
        if not self.keep_ins:
            return float("inf")
        h = self.keep_in_h(jnp.asarray(x), self.check_grid if dense else list(self.cgrid))
        return float(self.clearance - jnp.max(h) * self.cscale)

    # -- assembled loss ----------------------------------------------------
    def terms(self, z):
        x = self.x_of(z)
        t = self.t_of(z)
        sigmas = self.sector_sigmas(x, t)
        rcs = jnp.stack([_aggregate_db(sig, s) for sig, s in zip(sigmas, self.sectors)]) - jnp.asarray(self.rcs0)
        w = jnp.asarray([s.weight for s in self.sectors])
        out = dict(rcs=jnp.sum(w * rcs) / jnp.sum(w), sector_db=rcs, fair=self.fairness(x))
        out["vis"] = self.visibility_penalty(sigmas) if self.goals else 0.0
        if self.nt:
            out["thickness"] = t
            out["dthick"], out["_tover"] = self.thickness_terms(t)
        out["g1"], out["g2"] = self.continuity(x)
        # constraint monitors (model units / relative), logged every iteration
        if self.keep_ins:
            out["_h"] = self.keep_in_h(x)  # reused by the augmented-Lagrangian loss
            out["viol"] = jnp.max(jnp.maximum(out["_h"], 0.0)) * self.cscale
        else:
            out["viol"] = 0.0
        out["dvol"] = self.volume_ratio(x)
        return x, out

    def objective(self, z):
        """Scalar objective without keep-in terms: weighted sector dB change
        + fairness + G1/G2 penalties. Pure jax.numpy from z to the scalar."""
        x, t = self.terms(z)
        L = self.w_rcs * t["rcs"] + self.w_fair * t["fair"] + self.w_g1 * t["g1"] + self.w_g2 * t["g2"]
        if self.goals:
            L = L + self.w_visibility * t["vis"]
        if self.nt:
            L = L + self.w_thickness * t["dthick"] + 1e4 * t.pop("_tover")
        if self.w_volume > 0:
            L = L + self.w_volume * self.volume_ratio(x) ** 2
        sb = getattr(self.param, "soft_bounds", None)
        if sb is not None:
            zb = self.param.base_z(z[: self.nz])
            L = L + 1e3 * jnp.sum(jnp.maximum(zb - sb[1], 0.0) ** 2 + jnp.maximum(sb[0] - zb, 0.0) ** 2)
        return L, (x, t)

    def loss(self, z, lam, mu):
        """Augmented-Lagrangian loss used with L-BFGS-B."""
        L, (x, t) = self.objective(z)
        if self.keep_ins:
            h = t.pop("_h")
            L = L + jnp.sum(jnp.maximum(lam + mu * h, 0.0) ** 2 - lam**2) / (2.0 * mu)
        return L, t

    def keep_in_ks(self, x, rho=200.0):
        """One smooth constraint value per keep-in volume: the
        Kreisselmeier-Steinhauser (log-sum-exp) upper bound of
        max_i h_i over the surface samples, h = (clearance - sdf) / scale.
        Feasible where <= 0; conservative by at most log(n_samples) / rho."""
        S, m = [], []
        for g in self.cgrid:
            S.append(_grid_eval(x, g, second=False)[0].reshape(-1, 3))
            m.append(jnp.asarray(g.mask.ravel()) > 0.5)
        S, m = jnp.concatenate(S), jnp.concatenate(m)
        out = []
        for k in self.keep_ins:
            h = jnp.where(m, (self.clear_opt - k.sdf(S)) / self.cscale, -jnp.inf)
            out.append(jax.scipy.special.logsumexp(rho * h) / rho)
        return jnp.stack(out)

    # -- jitted reverse-mode AD entry points --------------------------------
    def make_value_and_grad(self):
        """``f(z, lam, mu) -> ((loss, terms), dloss/dz)``: one jitted forward
        + one reverse sweep through parameterisation, NURBS evaluation,
        normals, Jacobians, PO quadrature and loss."""
        return jax.jit(jax.value_and_grad(self.loss, has_aux=True))

    def make_objective_and_grad(self):
        """Jitted ``f(z) -> ((objective, terms), grad)`` (no keep-in terms)."""
        def f(z):
            L, (_, t) = self.objective(z)
            t.pop("_h", None)
            return L, t

        return jax.jit(jax.value_and_grad(f, has_aux=True))

    def make_constraints_and_jac(self, rho=200.0):
        """Jitted ``c(z) -> (c, dc/dz)`` with c = -KS >= 0 per keep-in
        (reverse mode, one sweep per keep-in volume)."""
        def c(z):
            v = -self.keep_in_ks(self.x_of(z), rho)
            return v, v

        def both(z):
            J, v = jax.jacrev(c, has_aux=True)(z)
            return v, J

        return jax.jit(both)


def _normal_curv(D, n, d):
    """Normal curvature of surface derivs D=(S,Su,Sv,Suu,Suv,Svv) along unit
    3D tangent d, measured with normal n."""
    _, Su, Sv, Suu, Suv, Svv = D
    E, F, G = jnp.sum(Su * Su, -1), jnp.sum(Su * Sv, -1), jnp.sum(Sv * Sv, -1)
    bu, bv = jnp.sum(Su * d, -1), jnp.sum(Sv * d, -1)
    det = E * G - F * F
    a = (G * bu - F * bv) / det
    b = (E * bv - F * bu) / det
    Ln, Mn, Nn = jnp.sum(Suu * n, -1), jnp.sum(Suv * n, -1), jnp.sum(Svv * n, -1)
    I = E * a * a + 2 * F * a * b + G * b * b
    return (Ln * a * a + 2 * Mn * a * b + Nn * b * b) / I


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


@dataclass
class ShapeOptResult:
    model: object  # optimised CadModel / patch list
    x0: np.ndarray
    x: np.ndarray
    z: np.ndarray
    sector_db_before: np.ndarray  # hard-shadow PO, aggregate dB per sector
    sector_db_after: np.ndarray
    min_clearance_before: float
    min_clearance_after: float
    fairness: float
    g1: float
    g2: float
    feasibility_scale: float  # 1 = optimiser result used unchanged
    history: List[dict] = field(default_factory=list)
    scipy_results: List[object] = field(default_factory=list)
    method: str = "L-BFGS-B"
    volume_change: float = 0.0  # V/V0 - 1
    iterations: List[dict] = field(default_factory=list)  # per quasi-Newton step
    al_log: List[dict] = field(default_factory=list)  # augmented-Lagrangian outer stages
    initial_feasible: bool = True  # start shape met the keep-in clearance
    step_path: Optional[str] = None
    # joint coating optimisation (optimize_thickness=True); thicknesses in metres
    thickness_names: List[str] = field(default_factory=list)  # "stack/index:material" per slab layer
    thicknesses_before: Optional[np.ndarray] = None
    thicknesses: Optional[np.ndarray] = None
    stacks: List[object] = field(default_factory=list)  # the distinct material stacks, optimised
    sector_materials: List[object] = field(default_factory=list)  # per sector: Stack / list of Stacks / None
    # stealth goals: one dict per goal with before / after margin and R_max
    visibility: List[dict] = field(default_factory=list)
    solver: str = "po"
    # MoM-IBC fine-tuning stage (mom_finetune_iters > 0): n_dof, skipped / reason, MoM sector dB before / after
    finetune: Optional[dict] = None
    # MoM-IBC verification pass (verify_mom=True): full-wave sector dB and goal reports, start vs final design
    mom_verification: Optional[dict] = None

    @property
    def reduction_db(self) -> np.ndarray:
        return self.sector_db_before - self.sector_db_after

    def export_step(self, path, **kw):
        from .cad_io import export_step

        return export_step(self.model, path, **kw)


def evaluate_sectors(model, sectors, length_scale=1.0, x=None, quad=None, order=6, cell_size=0.5,
                     max_elements=2**23):
    """Hard-shadow PO aggregate dB per sector (the reporting metric)."""
    patches = getattr(model, "patches", model)
    if x is None:
        x, _ = pack_control_points(patches)
    if quad is None:
        f_max = max(float(np.max(s.freqs)) for s in sectors)
        quad = cc.build_quadrature(patches, f_max, order=order, cell_size=cell_size, length_scale=length_scale)
    geom = cc.surface_geometry(jnp.asarray(x), quad)
    return np.array([
        float(_aggregate_db(_sector_sigma(geom, s, _sector_vectors(s), 0.0, max_elements), s)) for s in sectors
    ])


def rcs_value_and_grad(model, sectors: Sequence[Sector], length_scale: float = 1.0,
                       shadow_width: float = 0.02, quad=None, order: int = 6, cell_size: float = 0.5,
                       max_elements: int = 2**23):
    """Jitted ``f(P) -> (J, dJ/dP)`` for the packed control points P (N, 3).

    J is the weighted mean of the sector aggregates in dBsm. The whole path
    P -> r(u,v), n(u,v), |r_u x r_v| -> PO Gauss-Legendre quadrature -> J is
    jax.numpy, so dJ/dP is the exact reverse-mode sensitivity from a single
    backward pass. Returns ``(f, P0)``.
    """
    patches = getattr(model, "patches", model)
    P0, _ = pack_control_points(patches)
    if quad is None:
        f_max = max(float(np.max(s.freqs)) for s in sectors)
        quad = cc.build_quadrature(patches, f_max, order=order, cell_size=cell_size, length_scale=length_scale)
    vecs = [_sector_vectors(s) for s in sectors]
    w = jnp.asarray([s.weight for s in sectors])

    def J(P):
        geom = cc.surface_geometry(P, quad)
        db = jnp.stack([_aggregate_db(_sector_sigma(geom, s, v, shadow_width, max_elements), s)
                        for s, v in zip(sectors, vecs)])
        return jnp.sum(w * db) / jnp.sum(w)

    f = jax.jit(jax.value_and_grad(J))
    f.loss = jax.jit(J)  # the plain scalar loss, e.g. for jax.test_util.check_grads
    return f, P0


class _IterLog:
    """Per-iteration convergence log shared by both backends.

    ``record`` is called at every function evaluation, ``step`` once per
    accepted quasi-Newton iterate (SciPy callback). Each step logs the
    iteration count, objective, ||grad J|| (w.r.t. the normalised design
    vector), the keep-in constraint violation (model units, against the
    padded clearance of the optimisation grid) and the relative volume
    error, to ``logging`` (INFO), stdout if ``verbose``, and ``log_path``
    (CSV) if given."""

    FIELDS = ("iter", "stage", "evals", "objective", "grad_norm", "constraint_violation",
              "volume_error", "rcs_db", "fair", "g1", "g2", "t")

    def __init__(self, t0, callback=None, verbose=False, log_path=None):
        self.t0, self.callback, self.verbose, self.log_path = t0, callback, verbose, log_path
        self.history: List[dict] = []
        self.iterations: List[dict] = []
        self._by_z: Dict[bytes, dict] = {}
        if log_path:
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def record(self, zz, stage, L, t, g):
        rec = dict(stage=stage, loss=float(L), objective=float(L), grad_norm=float(np.linalg.norm(g)),
                   constraint_violation=float(t["viol"]), volume_error=float(t["dvol"]),
                   rcs_db=float(t["rcs"]), fair=float(t["fair"]), g1=float(t["g1"]), g2=float(t["g2"]),
                   t=time.time() - self.t0, visibility=float(t.get("vis", 0.0)))
        if "thickness" in t:
            rec["thickness"] = np.asarray(t["thickness"], float)
        self.history.append(rec)
        if len(self._by_z) > 256:
            self._by_z.clear()
        self._by_z[np.asarray(zz).tobytes()] = rec
        return rec

    def step(self, zz):
        if not self.history:
            return
        rec = self._by_z.get(np.asarray(zz).tobytes(), self.history[-1])
        it = dict(rec, iter=len(self.iterations) + 1, evals=len(self.history))
        self.iterations.append(it)
        msg = (f"it {it['iter']:4d} [stage {it['stage']}]  J {it['objective']:+.5f}  |grad J| {it['grad_norm']:.3e}  "
               f"viol {it['constraint_violation']:.3e}  dV/V {it['volume_error']:+.2e}  "
               f"rcs {it['rcs_db']:+.3f} dB  fair {it['fair']:.2e}  {it['t']:.1f}s")
        if it.get("visibility"):
            msg += f"  vis {it['visibility']:.3e}"
        if "thickness" in it:
            msg += "  t(mm) " + " ".join(f"{1e3 * v:.3f}" for v in it["thickness"])
        logger.info(msg)
        if self.verbose:
            print(msg)
        if self.log_path:
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([it[k] for k in self.FIELDS])
        if self.callback is not None:
            self.callback(it)


def optimize_shape(
    model,
    sectors: Sequence[Sector],
    param: Union[str, _LinearParam] = "ffd",
    keep_ins: Sequence = (),
    clearance: float = 0.0,
    length_scale: float = 1.0,
    max_iter: int = 100,
    method: str = "L-BFGS-B",
    al_iters: int = 6,
    mu0: float = 10.0,
    feas_tol: float = 1e-3,
    violation_tol: Optional[float] = None,
    mu_growth: float = 10.0,
    mu_max: float = 1e6,
    constraint_samples_per_span: int = 16,
    require_feasible_start: bool = False,
    sufficient_decrease: float = 0.25,
    inner_gtol: float = 1e-5,
    ensure_feasible: bool = True,
    w_fair: float = 1.0,
    w_g1: float = 1e4,
    w_g2: float = 10.0,
    shadow_width: float = 0.02,
    quad_order: int = 6,
    cell_size: float = 0.5,
    max_elements: int = 2**23,
    step_frac: float = 0.05,
    exact_c2_edges: bool = True,
    ks_rho: float = 200.0,
    fair_max: Optional[float] = None,
    fix_volume: bool = False,
    w_volume: Optional[float] = None,
    strict_seams: bool = True,
    seam_g1_tol_deg: float = 0.1,
    seam_g2_tol: float = 0.05,
    disp_bounds: Optional[Tuple] = None,
    ftol: float = 1e-7,
    param_kw: Optional[dict] = None,
    callback: Optional[Callable[[dict], None]] = None,
    verbose: bool = False,
    log_path: Optional[str] = None,
    export_path: Optional[str] = None,
    optimize_thickness: bool = False,
    thickness_bounds: Optional[Tuple] = None,
    max_total_thickness=None,
    w_thickness: float = 0.0,
    material=None,
    visibility_goals: Sequence = (),
    w_visibility: float = 1.0,
    w_rcs: float = 1.0,
    solver: str = "po",
    mom_kw: Optional[dict] = None,
    verify_mom: bool = False,
    mom_finetune_iters: int = 0,
    mom_finetune_max_unknowns: int = MOM_FINETUNE_MAX_UNKNOWNS,
    mom_finetune_kw: Optional[dict] = None,
) -> ShapeOptResult:
    """Minimise weighted sector backscatter (dB, relative to the start) of a
    NURBS model subject to keep-in clearance and smoothness.

    ``param``: "ffd", "direct" (normal offsets), "direct_xyz", or a
    :class:`FFDParam` / :class:`DirectParam` instance (``param_kw`` is
    passed to the constructor for string choices).
    ``method``: SciPy quasi-Newton driver, both fed by one jitted
    ``jax.value_and_grad`` (reverse-mode AD) call per evaluation:

    * ``"L-BFGS-B"`` (default): limited-memory BFGS with box bounds;
      keep-ins through an augmented Lagrangian (``al_iters`` stages,
      ``max_iter`` split over them); exact-C2 edges through a null-space
      reparameterisation. Scales to thousands of design variables.
    * ``"SLSQP"``: dense SQP with true constraints: box bounds, one
      KS-aggregated inequality per keep-in volume (``ks_rho``), linear
      equalities for exact-C2 edges, and optionally ``fair_max`` (hard cap
      on the bending-energy ratio). Constraint Jacobians come from
      ``jax.jacrev``. Best below ~1000 design variables.

    Augmented Lagrangian (L-BFGS-B with keep-ins). With
    g_i = (c_min - d_i) / s at every surface sample (d_i signed distance to
    the keep-ins, s = max(clearance, 1e-3 * model size) a fixed scale that
    makes mu dimensionless), each outer stage minimises

        L_A = J_rcs + J_smooth + 1/(2 mu) sum_i (max(0, lam_i + mu g_i)^2 - lam_i^2)

    with lam, mu fixed (inner L-BFGS-B, at most max_iter / ``al_iters``
    iterations, projected-gradient tolerance ``inner_gtol``). Then
    v_max = max_i max(0, c_min - d_i) is measured in model units:
    v_max <= ``violation_tol`` (default ``feas_tol`` * s) with a converged
    inner solve stops; v_max <= ``sufficient_decrease`` * previous v_max
    updates lam_i <- max(0, lam_i + mu g_i) and keeps mu; otherwise
    mu <- min(``mu_growth`` * mu, ``mu_max``) and lam is kept (at the cap
    the multipliers are updated instead). ``mu0`` starts mu, lam starts
    at 0. The stages are in ``result.al_log``.

    Keep-in sampling: the SDF is evaluated on a uniform (u, v) grid of
    ``constraint_samples_per_span`` samples per knot span plus the patch
    edges (not on the PO quadrature nodes), the clearance is padded for the
    sample spacing, and the result is re-checked on a 3x denser grid. The
    start shape is checked first: if it violates the clearance a warning is
    issued (``require_feasible_start=True`` raises instead) and
    ``result.initial_feasible`` is False.

    ``fix_volume``: hold the enclosed volume. SLSQP: nonlinear equality
    V/V0 - 1 = 0. L-BFGS-B: penalty ``w_volume`` * (V/V0 - 1)^2 (default
    1e5 when ``fix_volume``). ``strict_seams`` (SLSQP): shared edges that
    are not parametrically C2 (those are held exactly) get G1/G2 inequality
    constraints: mean normal-angle growth <= ``seam_g1_tol_deg`` and mean
    curvature-jump growth x Lref <= ``seam_g2_tol``. L-BFGS-B folds the same
    quantities into the objective with ``w_g1`` / ``w_g2``.
    ``disp_bounds`` = (lo, hi): box bounds on the design displacements in
    model units (scalars or one value per design variable), tightening the
    parameterisation's own +-max_disp. For ``DirectParam(mode="normal")``
    lo/hi are inward/outward limits of each control point.
    Convergence log: every quasi-Newton iteration records iteration count,
    objective, ||grad J||, constraint violation and volume error in
    ``result.iterations`` (also sent to ``logging`` at INFO, printed with
    ``verbose``, written as CSV to ``log_path``, and passed to
    ``callback``). ``result.history`` has the same fields per function
    evaluation (line-search trials included).

    Joint shape + coating optimisation (``optimize_thickness=True``): the
    slab thicknesses of every distinct material stack used by the sectors
    (``Sector.material``, or ``material=`` to set one stack / one per patch
    on all sectors) join the control-point variables in the same design
    vector, [z_shape, w] with t = t0 + (hi - lo) w, and both get their
    gradient from the same reverse sweep through the TMM reflection
    coefficients and the PO-IBC integral (or the MoM-IBC solve).
    ``thickness_bounds`` = (lo, hi) in metres, scalars or one value per
    slab layer in ``result.thickness_names`` order (default 0.2x .. 3x the
    start; lo = hi freezes a layer). ``max_total_thickness`` [m] (scalar or
    one per stack) caps the summed slab thickness of a stack (stiff
    penalty); ``w_thickness`` adds w * (sum t / sum t0 - 1) to the objective
    to trade RCS against coating weight. Results: ``result.thicknesses``,
    ``result.stacks`` (optimised :class:`materials.Stack` objects) and
    ``result.sector_materials``.

    Visibility goals: ``visibility_goals`` is a list of
    :class:`visibility.StealthGoal` ("undetected by this radar at R >= 150
    km", or a custom sigma_goal(R) curve). Their penalties [dB^2] are added
    as ``w_visibility`` * sum; ``w_rcs`` scales the plain RCS-reduction term
    (0 = optimise only until the goals are met, plus smoothness). Before /
    after margins and maximum detection ranges are in ``result.visibility``.

    ``solver``: "po" (default; PEC PO or PO-IBC per ``Sector.material``) or
    "mom-ibc": the objective and its gradient come from the differentiable
    curvilinear MoM-IBC solve (``mom_kw``: :func:`mom_ibc.build_mesh`
    keywords plus ``solver_kw`` for :class:`mom_ibc.MoMSolver`). Reverse
    mode through the dense solve is memory hungry (hundreds of unknowns on
    CPU); the mesh topology is frozen, so keep displacements below about a
    cell. Before / after figures then also use MoM-IBC.

    MoM-IBC fine-tuning (``mom_finetune_iters`` > 0): after the PO / PO-IBC
    run, a second stage of that many iterations restarts from the result
    with the MoM-IBC objective (same goals, bounds and keep-ins; control
    point moves limited to half a MoM cell unless ``mom_finetune_kw``
    overrides ``param_kw`` / other arguments). It only runs when the MoM
    mesh has at most ``mom_finetune_max_unknowns`` (default 400) unknowns;
    above that a ``ResourceWarning`` with the estimated memory is issued and
    the stage is skipped (``result.finetune["skipped"]``).

    MoM-IBC verification (``verify_mom=True``): the start and the final
    design (shape + coating) are re-solved full wave (forward solves only,
    so the normal MoM size limit applies, ``mom_kw``). The sector levels and
    the stealth-goal reports (excess, status, R_max) from those solves,
    which include creeping waves and edge diffraction, are in
    ``result.mom_verification``.

    Returns a :class:`ShapeOptResult`. The optimised control points are
    written back into the NURBS patches (``result.model``);
    ``export_path`` (or ``result.export_step(path)``) rebuilds the B-Rep
    and writes the STEP file.
    """
    patches = list(getattr(model, "patches", model))
    param_spec = param if isinstance(param, str) else "ffd"
    if material is not None:
        from dataclasses import replace as _replace

        from .solvers import resolve_material

        material = resolve_material(material, len(patches))
        sectors = [_replace(s, material=material) for s in sectors]
    if isinstance(param, str):
        kw = dict(param_kw or {})
        if param == "ffd":
            param = FFDParam(patches, **kw)
        elif param == "direct":
            param = DirectParam(patches, mode="normal", **kw)
        elif param == "direct_xyz":
            param = DirectParam(patches, mode="xyz", **kw)
        else:
            raise ValueError(param)
    if disp_bounds is not None:
        lo = np.broadcast_to(np.asarray(disp_bounds[0], float) / param.max_disp, (param.n,))
        hi = np.broadcast_to(np.asarray(disp_bounds[1], float) / param.max_disp, (param.n,))
        if np.any(lo > hi):
            raise ValueError("disp_bounds: lower bound above upper bound")
        param.lower, param.upper = np.maximum(param.lower, lo), np.minimum(param.upper, hi)
        if np.any(param.lower > 0) or np.any(param.upper < 0):
            raise ValueError("disp_bounds must contain zero displacement (the starting shape)")
    is_slsqp = method.lower() == "slsqp"
    if w_volume is None:
        w_volume = 1e5 if (fix_volume and not is_slsqp) else 0.0
    obj = ShapeObjective(patches, sectors, param, keep_ins, clearance, length_scale, w_fair, w_g1, w_g2,
                         quad_order, cell_size, shadow_width, max_elements, w_volume=w_volume,
                         constraint_samples_per_span=constraint_samples_per_span,
                         optimize_thickness=optimize_thickness, thickness_bounds=thickness_bounds,
                         max_total_thickness=max_total_thickness, w_thickness=w_thickness,
                         visibility_goals=visibility_goals, w_visibility=w_visibility, w_rcs=w_rcs,
                         solver=solver, mom_kw=mom_kw)
    # initial feasibility: a start that already clears the keep-ins converges
    # far faster than one the optimiser first has to push out of them
    clear0 = obj.min_clearance(jnp.asarray(param.x0))
    initial_feasible = (not obj.keep_ins) or clear0 >= obj.clearance - 1e-9 * obj.Lref
    if obj.keep_ins:
        logger.info("keep-in sampling: %d samples/span (spacing <= %.3g), check grid %d/span; "
                    "initial min clearance %.4g (required %.4g)", obj.constraint_samples_per_span,
                    obj.sample_spacing, 3 * obj.constraint_samples_per_span, clear0, obj.clearance)
    if not initial_feasible:
        msg = (f"initial shape violates the keep-in clearance: min clearance {clear0:.4g} < required "
               f"{obj.clearance:.4g} (model units; negative = intersecting). Expect slow convergence and no "
               f"feasibility guarantee; enlarge the start shape or shrink the keep-in / clearance.")
        if require_feasible_start:
            raise ValueError(msg)
        warnings.warn(msg)
    method = {"l-bfgs-b": "L-BFGS-B", "lbfgsb": "L-BFGS-B", "slsqp": "SLSQP"}.get(method.lower())
    if method is None:
        raise ValueError("method must be 'L-BFGS-B' or 'SLSQP'")
    obj.c2_edges = obj._detect_c2_edges() if exact_c2_edges else []
    lin_bounds = None
    if obj.c2_edges:
        base = param
        G = np.asarray(jax.jacfwd(lambda zz: obj.c2_edge_residual(base.x_of(zz)))(jnp.zeros(base.n)))
        param = ConstrainedParam(base, G)
        obj.param = param
        if method == "SLSQP":
            # SLSQP keeps the base box bounds exactly, as linear inequalities
            # lower <= Z y <= upper, instead of the stiff penalty.
            lin_bounds = (param.Z, *param.soft_bounds)
            param.soft_bounds = None
            param.lower, param.upper = -np.full(param.n, np.inf), np.full(param.n, np.inf)
        if verbose:
            print(f"exact C2 on {len(obj.c2_edges)} shared edge(s): {base.n} -> {param.n} design variables")
    t0 = time.time()
    vg = obj.make_value_and_grad()
    h_fn = jax.jit(obj.keep_in_h) if obj.keep_ins else None
    x0j = jnp.asarray(param.x0)
    # L-BFGS-B takes a unit first step; measure the design in units of
    # ``step_frac`` * max_disp so that step stays a gentle move.
    k = 1.0 / float(step_frac)
    z = np.zeros(obj.n_design)
    bounds = list(zip(param.lower * k, param.upper * k))
    t_bounds = None
    if obj.nt:
        t_bounds = (obj.tw_lower * k, obj.tw_upper * k)
        bounds += list(zip(*t_bounds))
        if verbose:
            print(f"joint optimisation: {param.n} shape + {obj.nt} layer-thickness variables "
                  f"({', '.join(obj.t_names)})")
    n_h = int(obj.keep_in_h(x0j).shape[0]) if obj.keep_ins else 1
    lam = jnp.zeros(n_h)
    mu = min(float(mu0), float(mu_max))
    al_log: List[dict] = []
    v_tol = float(violation_tol) if violation_tol is not None else feas_tol * obj.cscale
    log = _IterLog(t0, callback, verbose, log_path)
    history, results = log.history, []
    stages = al_iters if obj.keep_ins else 1
    if method == "SLSQP":
        stages = 0
        extra = dict(fix_volume=fix_volume, seams=(seam_g1_tol_deg, seam_g2_tol) if strict_seams else None)
        z = _run_slsqp(obj, param, k, bounds, lin_bounds, max_iter, ks_rho, fair_max, ftol,
                       log, results, extra, t_bounds)
    per_stage = max(1, int(math.ceil(max_iter / max(stages, 1))))
    prev_viol = np.inf

    for stage in range(stages):
        def fun(zz):
            (L, t), g = vg(jnp.asarray(zz) / k, lam, mu)
            g = np.asarray(g, dtype=float)
            log.record(zz, stage, L, t, g)
            return float(L), g / k

        # 1. inner solve: lambda, mu fixed; L-BFGS-B until the projected
        #    gradient converges (or the stage's iteration budget runs out)
        res = scipy.optimize.minimize(fun, z, jac=True, method="L-BFGS-B", bounds=bounds, callback=log.step,
                                      options=dict(maxiter=per_stage, maxcor=20, gtol=inner_gtol))
        results.append(res)
        z = np.asarray(res.x)
        if not obj.keep_ins:
            z = z / k
            break
        # 2. max violation v_max = max_i max(0, g_i), g = c_min - d (model units)
        h = h_fn(obj.x_of(jnp.asarray(z) / k))
        v_max = float(jnp.max(jnp.maximum(h, 0.0))) * obj.cscale
        rec = dict(stage=stage, v_max=v_max, mu=mu, lam_max=float(jnp.max(lam)), inner_iters=int(res.nit),
                   inner_converged=bool(res.success), n_active=int(jnp.sum(lam + mu * h > 0)))
        if v_max <= v_tol and res.success:
            rec["action"] = "converged"
        elif v_max <= sufficient_decrease * prev_viol or v_max <= v_tol:
            # 3a. violation dropped well: shift the boundary, same stiffness
            lam = jnp.maximum(lam + mu * h, 0.0)
            rec["action"] = "update_multipliers"
        elif mu >= mu_max:
            # stalled at the stiffness cap: a larger mu would only wreck the
            # conditioning of the line search, so move the multipliers instead
            lam = jnp.maximum(lam + mu * h, 0.0)
            rec["action"] = "update_multipliers_mu_capped"
        else:
            # 3b. stalled: stiffen the penalty (capped), multipliers unchanged
            mu = min(mu * mu_growth, mu_max)
            rec["action"] = "increase_mu"
        al_log.append(rec)
        msg = (f"AL outer {stage}: v_max {v_max:.3e}  mu {rec['mu']:g}  max lambda {rec['lam_max']:.3e}  "
               f"active {rec['n_active']}  inner its {rec['inner_iters']}  -> {rec['action']}")
        logger.info(msg)
        if verbose:
            print(msg)
        if rec["action"] == "converged":
            break
        prev_viol = v_max
    if obj.keep_ins and method != "SLSQP":
        z = z / k

    # never intrude: pull back towards the (feasible) start if needed
    scale = 1.0
    nz = obj.nz
    if obj.keep_ins and ensure_feasible:
        def ok(s):
            return obj.min_clearance(param.x_of(jnp.asarray(z[:nz] * s))) >= obj.clearance - 1e-9 * obj.Lref

        if not ok(1.0):
            if initial_feasible:
                a, b = 0.0, 1.0
                for _ in range(30):
                    m = 0.5 * (a + b)
                    a, b = (m, b) if ok(m) else (a, m)
                scale = a
                z = np.concatenate([z[:nz] * scale, z[nz:]])  # thicknesses are not pulled back

    x = np.asarray(obj.x_of(jnp.asarray(z)))
    _, t = obj.terms(jnp.asarray(z))
    t_fin = None if not obj.nt else np.clip(np.asarray(obj.t_of(jnp.asarray(z)), float), obj.t_lo, obj.t_hi)
    z = z[:nz]
    if isinstance(param, ConstrainedParam):
        z = np.asarray(param.base_z(z))  # report in the base parameterisation
    # reporting metric: hard-shadow PO (or MoM-IBC), start vs final shape and coating
    sig0 = [np.asarray(a) for a in obj.sector_sigmas(jnp.asarray(param.x0), None, 0.0)]
    sig1 = [np.asarray(a) for a in obj.sector_sigmas(jnp.asarray(x), None if t_fin is None else jnp.asarray(t_fin),
                                                    0.0)]
    before = np.array([float(_aggregate_db(a, s)) for a, s in zip(sig0, obj.sectors)])
    after = np.array([float(_aggregate_db(a, s)) for a, s in zip(sig1, obj.sectors)])
    new_model = unpack_control_points(model, x, param.layout)
    out = ShapeOptResult(
        model=new_model, x0=param.x0, x=x, z=z,
        sector_db_before=before, sector_db_after=after,
        min_clearance_before=clear0, min_clearance_after=obj.min_clearance(jnp.asarray(x)),
        fairness=float(t["fair"]), g1=float(t["g1"]), g2=float(t["g2"]),
        feasibility_scale=scale, history=history, scipy_results=results, method=method,
        volume_change=float(obj.volume_ratio(jnp.asarray(x))), iterations=log.iterations, al_log=al_log,
        initial_feasible=bool(initial_feasible), solver=obj.solver,
    )
    if obj.nt:
        out.thickness_names, out.thicknesses_before, out.thicknesses = list(obj.t_names), obj.t0.copy(), t_fin
        out.stacks = [st.with_thicknesses([float(v) for v in t_fin[obj.t_slices[id(st)]]])
                      if id(st) in obj.t_slices else st for st in obj.stacks]
        new = {id(a): b for a, b in zip(obj.stacks, out.stacks)}
        out.sector_materials = [None if m is None else [new[id(a)] for a in m] if isinstance(m, list)
                                else new[id(m)] for m in obj.sector_mats]
    else:
        out.thickness_names, out.stacks, out.sector_materials = list(obj.t_names), list(obj.stacks), obj.sector_mats
        if len(obj.t_all0):
            out.thicknesses_before = out.thicknesses = obj.t_all0.copy()
    out.visibility = _goal_reports(obj, sig0, sig1)
    if mom_finetune_iters and obj.solver != "mom-ibc":
        ft = dict(
            keep_ins=keep_ins, clearance=clearance, length_scale=length_scale, method=method, w_fair=w_fair,
            w_g1=w_g1, w_g2=w_g2, visibility_goals=visibility_goals, w_visibility=w_visibility, w_rcs=w_rcs,
            optimize_thickness=optimize_thickness, max_total_thickness=max_total_thickness, w_thickness=w_thickness,
            thickness_bounds=(obj.t_lo, obj.t_hi) if obj.nt else None, param=param_spec,
            param_kw=dict(param_kw or {}), mom_kw=mom_kw, callback=callback, verbose=verbose,
            constraint_samples_per_span=constraint_samples_per_span, ensure_feasible=ensure_feasible)
        ft.update(mom_finetune_kw or {})
        _mom_finetune(out, obj, sectors, int(mom_finetune_iters), int(mom_finetune_max_unknowns), ft)
    if verify_mom:
        out.mom_verification = verify_with_mom(model, out.model, obj.sectors, obj.sector_mats, out.sector_materials,
                                               length_scale=length_scale, mom_kw=mom_kw, goals=obj.goals)
    if export_path:
        out.export_step(export_path)
        out.step_path = str(export_path)
        logger.info("optimised control points written to %s", export_path)
    return out


def _goal_reports(obj, sig0, sig1) -> List[dict]:
    """Before / after status of every stealth goal: worst excess over the
    limit [dB] (<= 0 = met; for a radar goal the worst detection margin +
    margin_db) and, for radar goals, the worst-aspect maximum detection
    range in m / km / NM."""
    from . import visibility as vis

    out = []
    for g in obj.goals:
        idx = [i for i in range(len(obj.sectors)) if g.applies_to(i)]
        rec = dict(goal=g.describe(), sectors=idx)
        for tag, sigs in (("before", sig0), ("after", sig1)):
            ex, rmax = -np.inf, 0.0
            for i in idx:
                f = np.asarray(obj.sectors[i].freqs, float)
                ex = max(ex, g.worst_excess_db(sigs[i], f))
                if g.radar is not None:
                    s = sigs[i].reshape(len(f), -1)
                    s = s.mean(1) if g.aggregate == "mean" else s.max(1)
                    kw = dict(wavelength=g.radar.wavelength) if g.use_radar_frequency else dict(freqs=f)
                    if g.rx_range is not None:  # receiver range limit for the goal's transmitter range
                        kw["tx_range_m"] = float(g.ranges_m.min())
                    rmax = max(rmax, float(np.max(np.asarray(vis.max_detection_range(s, g.radar, **kw)))))
            rec[f"excess_db_{tag}"] = float(ex)
            rec[f"met_{tag}"] = bool(ex <= 0.0)
            if g.radar is not None:
                rec[f"status_{tag}"] = str(vis.classify(ex - g.margin_db, float(g.radar.marginal_db)))
                rec[f"rmax_m_{tag}"] = rmax
                rec[f"rmax_km_{tag}"] = rmax / 1e3
                rec[f"rmax_nm_{tag}"] = rmax / vis.NAUTICAL_MILE
        out.append(rec)
    return out


def optimize_design(*args, **kwargs) -> ShapeOptResult:
    """Alias of :func:`optimize_shape` (joint NURBS control point + layer
    thickness design optimisation)."""
    return optimize_shape(*args, **kwargs)


optimize_design.__doc__ = (optimize_design.__doc__ or "") + "\n\n" + (optimize_shape.__doc__ or "")


def _mom_memory_gb(n_dof: int) -> float:
    """Rough peak memory of one reverse-mode sweep through the MoM-IBC
    assembly + dense solve (measured: about 11 GB at 432 unknowns)."""
    return 11.0 * (n_dof / 432.0) ** 2


def _same_material(a, b) -> bool:
    return (a is b) or (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                        and all(x is y for x, y in zip(a, b)))


def _mom_finetune(out: ShapeOptResult, obj, sectors, iters, max_unknowns, kw):
    """Second stage with the MoM-IBC objective, in place on ``out``."""
    from dataclasses import replace as _replace

    from . import mom_ibc

    mk = dict(kw.get("mom_kw") or {})
    mk.pop("solver_kw", None)
    f_max = max(float(np.max(s.freqs)) for s in obj.sectors)
    new_patches = list(getattr(out.model, "patches", out.model))
    mesh = mom_ibc.build_mesh(new_patches, f_max, length_scale=obj.length_scale, **mk)
    n = mesh.n_dof
    out.finetune = dict(n_dof=n, max_unknowns=max_unknowns, skipped=False, memory_gb=_mom_memory_gb(n))
    if n > max_unknowns:
        msg = (f"MoM-IBC fine-tuning skipped: the mesh has {n} unknowns, above the cap of {max_unknowns}. "
               f"Reverse-mode gradients through the dense MoM solve would need about {_mom_memory_gb(n):.0f} GB "
               f"of RAM (about {_mom_memory_gb(max_unknowns):.0f} GB at the cap). Lower the frequency or "
               "mom_kw['cells_per_wavelength'], or raise mom_finetune_max_unknowns if the memory is available. "
               "The PO-IBC result is returned unchanged.")
        warnings.warn(msg, ResourceWarning, stacklevel=3)
        logger.info(msg)
        out.finetune.update(skipped=True, reason=msg)
        return
    sec2 = [_replace(s, material=m) for s, m in zip(obj.sectors, out.sector_materials)]
    pkw = dict(kw.pop("param_kw") or {})
    pkw["max_disp"] = min(float(pkw.get("max_disp", np.inf)), 0.5 * mesh.cell_size / obj.length_scale)
    r2 = optimize_shape(out.model, sec2, max_iter=iters, solver="mom-ibc", param_kw=pkw, **kw)
    out.finetune.update(iterations=len(r2.iterations), sector_db_before=r2.sector_db_before,
                        sector_db_after=r2.sector_db_after, visibility=r2.visibility,
                        max_move=float(np.abs(r2.x - r2.x0).max()), thicknesses_before=out.thicknesses,
                        accepted=True)
    if not np.sum(r2.sector_db_after) < np.sum(r2.sector_db_before) and not any(
            v["excess_db_after"] < v["excess_db_before"] for v in r2.visibility):
        out.finetune["accepted"] = False  # no full-wave gain: keep the first-stage design
        return
    # adopt the fine-tuned design; headline figures stay in the first-stage (PO) metric
    t2 = r2.thicknesses if obj.nt else None
    sig1 = [np.asarray(a) for a in obj.sector_sigmas(jnp.asarray(r2.x), None if t2 is None else jnp.asarray(t2), 0.0)]
    sig0 = [np.asarray(a) for a in obj.sector_sigmas(jnp.asarray(out.x0), None, 0.0)]
    out.model, out.x = r2.model, r2.x
    out.sector_db_after = np.array([float(_aggregate_db(a, s)) for a, s in zip(sig1, obj.sectors)])
    out.visibility = _goal_reports(obj, sig0, sig1)
    out.min_clearance_after = r2.min_clearance_after
    out.volume_change = float(obj.volume_ratio(jnp.asarray(r2.x)))
    out.history += [dict(h, stage=f"mom-{h['stage']}") for h in r2.history]
    out.iterations += [dict(h, stage=f"mom-{h['stage']}") for h in r2.iterations]
    out.scipy_results += r2.scipy_results
    if obj.nt:
        out.thicknesses, out.stacks, out.sector_materials = r2.thicknesses, r2.stacks, r2.sector_materials


def verify_with_mom(model_before, model_after, sectors, materials_before=None, materials_after=None,
                    length_scale: float = 1.0, mom_kw: Optional[dict] = None, goals: Sequence = ()) -> dict:
    """Full-wave (MoM-IBC) check of a start and a final design.

    ``sectors`` give frequencies / angles / polarisations; the materials
    default to each sector's own (one material for all sectors:
    a stack, or a list with one stack per patch). Forward solves only.
    Returns ``dict(solver, n_dof, sector_db_before, sector_db_after,
    reduction_db, sigma_before, sigma_after, visibility)`` where
    ``visibility`` holds the stealth-goal reports (excess over the limit,
    status, R_max in m / km / NM) computed from the MoM-IBC RCS. If the
    problem is too large for the MoM solver the dict has ``error`` instead
    and a ``ResourceWarning`` is issued."""
    from types import SimpleNamespace

    from . import mom_ibc

    sectors = list(sectors)
    mb = [getattr(s, "material", None) for s in sectors] if materials_before is None else list(materials_before)
    ma = mb if materials_after is None else list(materials_after)
    for mats in (mb, ma):
        if any(not _same_material(m, mats[0]) for m in mats[1:]):
            raise ValueError("MoM-IBC verification needs the same material on every sector")
    kw = dict(mom_kw or {})
    solver_kw = dict(kw.pop("solver_kw", {}) or {})
    f_max = max(float(np.max(s.freqs)) for s in sectors)
    vecs = [_sector_vectors(s) for s in sectors]

    def solve(model, material):
        patches = list(getattr(model, "patches", model))
        mesh = mom_ibc.build_mesh(patches, f_max, length_scale=length_scale, **kw)
        sol = mom_ibc.MoMSolver(mesh, material, **solver_kw)
        sig = []
        for s, (ki, so_, ei, eo) in zip(sectors, vecs):
            f = np.asarray(s.freqs, float)
            I = sol.scatter(f, np.asarray(ki), np.asarray(so_), np.asarray(ei), np.asarray(eo))
            pi = s.pol_index()
            sig.append(np.asarray(cc._sigma(jnp.asarray(I), f))[..., pi[:, 0], pi[:, 1]])
        return sig, mesh.n_dof

    try:
        sig0, n0 = solve(model_before, mb[0])
        sig1, n1 = solve(model_after, ma[0])
    except MemoryError as e:
        msg = f"MoM-IBC verification skipped: {e}"
        warnings.warn(msg, ResourceWarning, stacklevel=2)
        logger.info(msg)
        return dict(solver="mom-ibc", error=str(e))
    before = np.array([float(_aggregate_db(a, s)) for a, s in zip(sig0, sectors)])
    after = np.array([float(_aggregate_db(a, s)) for a, s in zip(sig1, sectors)])
    ns = SimpleNamespace(goals=list(goals), sectors=sectors)
    return dict(solver="mom-ibc", n_dof=max(n0, n1), sector_db_before=before, sector_db_after=after,
                reduction_db=before - after, sigma_before=sig0, sigma_after=sig1,
                visibility=_goal_reports(ns, sig0, sig1))


def _run_slsqp(obj, param, k, bounds, lin_bounds, max_iter, ks_rho, fair_max, ftol,
               log, results, extra, t_bounds=None):
    """SLSQP on the scaled design zz = k z with AD gradients/Jacobians."""
    og = obj.make_objective_and_grad()

    def fun(zz):
        (L, t), g = og(jnp.asarray(zz) / k)
        g = np.asarray(g, dtype=float)
        log.record(zz, 0, L, t, g)
        return float(L), g / k

    cons = []
    if lin_bounds is not None:
        Z, lo, hi = lin_bounds
        A = np.concatenate([-Z, Z])
        b = np.concatenate([hi, -lo]) * k
        if t_bounds is not None:  # thickness box as extra rows: lo_t <= zz_t <= hi_t
            nt = len(t_bounds[0])
            A = np.block([[A, np.zeros((A.shape[0], nt))],
                          [np.zeros((nt, A.shape[1])), -np.eye(nt)],
                          [np.zeros((nt, A.shape[1])), np.eye(nt)]])
            b = np.concatenate([b, t_bounds[1], -t_bounds[0]])
        fin = np.isfinite(b)
        A, b = A[fin], b[fin]
        cons.append(dict(type="ineq", fun=lambda zz: b + A @ zz, jac=lambda zz: A))
        bounds = None
    if obj.keep_ins:
        cj = obj.make_constraints_and_jac(ks_rho)
        cache = {}

        def both(zz):
            key = zz.tobytes()
            if cache.get("key") != key:
                v, J = cj(jnp.asarray(zz) / k)
                cache.update(key=key, v=np.asarray(v, float), J=np.asarray(J, float) / k)
            return cache

        cons.append(dict(type="ineq", fun=lambda zz: both(zz)["v"], jac=lambda zz: both(zz)["J"]))
    def add_ad_constraint(kind, c):
        """Vector constraint c(z) with its exact reverse-mode Jacobian."""
        def both(z):
            J, v = jax.jacrev(lambda zz: (c(zz),) * 2, has_aux=True)(z)
            return v, J

        jit, memo = jax.jit(both), {}

        def get(zz):
            key = zz.tobytes()
            if memo.get("key") != key:
                v, J = jit(jnp.asarray(zz) / k)
                memo.update(key=key, v=np.atleast_1d(np.asarray(v, float)),
                            J=np.atleast_2d(np.asarray(J, float)) / k)
            return memo

        cons.append(dict(type=kind, fun=lambda zz: get(zz)["v"], jac=lambda zz: get(zz)["J"]))

    if extra.get("fix_volume"):
        add_ad_constraint("eq", lambda z: jnp.atleast_1d(obj.volume_ratio(obj.x_of(z))))
    if extra.get("seams") and len(obj.edge_sets) > len(obj.c2_edges):
        t1, t2 = extra["seams"]
        add_ad_constraint("ineq", lambda z: obj.seam_constraints(obj.x_of(z), t1, t2))
    if fair_max is not None:
        fg = jax.jit(jax.value_and_grad(lambda z: fair_max - obj.fairness(obj.x_of(z))))
        cons.append(dict(type="ineq", fun=lambda zz: float(fg(jnp.asarray(zz) / k)[0]),
                         jac=lambda zz: np.asarray(fg(jnp.asarray(zz) / k)[1], float) / k))

    res = scipy.optimize.minimize(fun, np.zeros(obj.n_design), jac=True, method="SLSQP", bounds=bounds,
                                  constraints=cons, callback=log.step, options=dict(maxiter=max_iter, ftol=ftol))
    results.append(res)
    return np.asarray(res.x) / k
