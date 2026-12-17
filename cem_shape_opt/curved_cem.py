"""Curved-surface Physical Optics (PO) scattering solver for NURBS patches.

Everything is evaluated on the exact NURBS / Bezier surfaces from
:mod:`cem_shape_opt.cad_io`; there is no faceting.

Pipeline
--------
1. :func:`build_quadrature` (NumPy, once per geometry topology / max frequency)
   splits every patch into knot spans, subdivides each span so that one cell is
   at most ``cell_size`` wavelengths long at ``f_max``, and places an
   ``order`` x ``order`` Gauss-Legendre rule in every cell. The B-spline basis
   functions and their first derivatives are tabulated at the nodes. Trimmed
   faces get a 0/1 mask from their exact trim loops.
2. :func:`surface_geometry` (JAX, differentiable w.r.t. control points)
   evaluates S(u,v), dS/du, dS/dv analytically (rational quotient rule), the
   unit normal n = S_u x S_v / |S_u x S_v| and the area Jacobian
   |S_u x S_v| at every node.
3. :func:`po_scattering` (JAX) integrates the PO current J = 2 n x H_inc over
   the illuminated surface with the far-field phase kernel and returns the
   complex scattering amplitudes for all polarisation pairs.

Conventions
-----------
* Time convention exp(+j w t); incident wave exp(-j k k_i . r).
* Angles: azimuth ``az`` in the x-y plane from +x towards +y, elevation ``el``
  from the x-y plane towards +z, both in degrees. r_hat(az, el) is the
  direction *towards the radar / receiver*.
* Polarisation basis at each direction: H = phi_hat (horizontal),
  V = d r_hat / d el (vertical). Results carry a (receive, transmit) 2x2
  matrix, index 0 = H, 1 = V, so ``sigma[..., 1, 1]`` is VV and
  ``sigma[..., 0, 1]`` is HV (receive H, transmit V).
* Lengths: control points are multiplied by ``length_scale`` to get metres.
  Geometry read from STEP/IGES through OpenCascade is in millimetres, so use
  ``length_scale=1e-3`` for those.
* Normals must point out of the body (into the medium the wave comes from).
  Face orientation (``NurbsPatch.reversed``) is honoured;
  :func:`signed_volume` checks it for closed bodies.

RCS:  sigma_pq = (k^2 / pi) |I_pq|^2 with
I_pq = sum_nodes dS * lit * e_r^p . (n x (k_i x e_i^q)) exp(j k (s - k_i) . r).

PO limitations (by construction): no edge diffraction (PTD), no creeping
waves, no multiple bounces, and shadowing is the local n . k_i test only
(no occlusion of one part of the body by another).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

import jax

if os.environ.get("NURBS_CAD_X64", "1") != "0":
    # RCS nulls are deep (tens of dB below the peak) and phases reach
    # thousands of radians at 18 GHz on metre-sized bodies: float32 is not
    # enough. Set NURBS_CAD_X64=0 before import to opt out.
    jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

C0 = 299_792_458.0  # m/s

__all__ = [
    "PatchQuad",
    "Quadrature",
    "SurfaceGeometry",
    "RCSResult",
    "bspline_basis",
    "patch_basis_data",
    "build_quadrature",
    "surface_geometry",
    "signed_volume",
    "total_area",
    "direction",
    "pol_basis",
    "po_scattering",
    "monostatic_rcs",
    "bistatic_rcs",
    "make_monostatic_fn",
    "to_dbsm",
    "C0",
]


# --------------------------------------------------------------------------
# B-spline basis (NumPy, tabulated once)
# --------------------------------------------------------------------------


def bspline_basis(knots: np.ndarray, p: int, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dense basis matrix and its derivative.

    ``knots`` is a flat knot vector of length n + p + 1. Returns ``N`` and
    ``dN`` of shape (len(t), n) with N[a, i] = N_{i,p}(t_a).
    (Piegl & Tiller A2.1 / A2.3, vectorised over evaluation points.)
    """
    U = np.asarray(knots, dtype=float)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = len(U) - p - 1
    # span index: U[s] <= t < U[s+1], restricted to the valid range [p, n-1]
    s = np.searchsorted(U, t, side="right") - 1
    s = np.clip(s, p, n - 1)

    Q = len(t)
    # ndu[a, j, r] following A2.3 (triangular table)
    ndu = np.zeros((Q, p + 1, p + 1))
    ndu[:, 0, 0] = 1.0
    left = np.zeros((Q, p + 1))
    right = np.zeros((Q, p + 1))
    for j in range(1, p + 1):
        left[:, j] = t - U[s + 1 - j]
        right[:, j] = U[s + j] - t
        saved = np.zeros(Q)
        for r in range(j):
            ndu[:, j, r] = right[:, r + 1] + left[:, j - r]  # lower triangle: knot differences
            with np.errstate(divide="ignore", invalid="ignore"):
                temp = np.where(ndu[:, j, r] != 0, ndu[:, r, j - 1] / ndu[:, j, r], 0.0)
            ndu[:, r, j] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        ndu[:, j, j] = saved

    vals = ndu[:, :, p]  # N_{s-p+r, p}, r = 0..p
    # first derivative: N'_{i,p} = p (N_{i,p-1}/(U_{i+p}-U_i) - N_{i+1,p-1}/(U_{i+p+1}-U_{i+1}))
    ders = np.zeros((Q, p + 1))
    if p > 0:
        lower = ndu[:, :p, p - 1]  # N_{s-p+1+r, p-1}, r = 0..p-1
        for r in range(p + 1):
            i = s - p + r
            acc = np.zeros(Q)
            if r >= 1:  # N_{i, p-1} = lower[r-1]
                d = U[i + p] - U[i]
                with np.errstate(divide="ignore", invalid="ignore"):
                    acc += np.where(d != 0, lower[:, r - 1] / d, 0.0)
            if r <= p - 1:  # N_{i+1, p-1} = lower[r]
                d = U[i + p + 1] - U[i + 1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    acc -= np.where(d != 0, lower[:, r] / d, 0.0)
            ders[:, r] = p * acc

    N = np.zeros((Q, n))
    dN = np.zeros((Q, n))
    rows = np.repeat(np.arange(Q), p + 1)
    cols = (s[:, None] - p + np.arange(p + 1)[None, :]).ravel()
    np.add.at(N, (rows, cols), vals.ravel())
    np.add.at(dN, (rows, cols), ders.ravel())
    return N, dN


def _direction_basis(knots, mults, p, periodic, t):
    """Basis (Q, n_poles) for one parametric direction of an OCC-style
    B-spline (unique knots + multiplicities), periodic or not."""
    knots = np.asarray(knots, dtype=float)
    mults = np.asarray(mults, dtype=int)
    if not periodic:
        return bspline_basis(np.repeat(knots, mults), p, t)
    # Periodic: unwrap to an open knot vector of n + 2p + 1 knots whose
    # n + p basis functions map onto poles i mod n.
    T = knots[-1] - knots[0]
    flat = np.repeat(knots[:-1], mults[:-1])  # one period, length n
    n = len(flat)
    # Extended knots tau_j = flat[j mod n] + T floor(j / n), j = -p .. n + p.
    # Basis i (i = -p .. n-1) multiplies pole (i + p - m0 + 1) mod n, with m0
    # the multiplicity of the first knot (OCC's pole numbering; verified
    # against Geom_BSplineSurface.Value in the tests).
    j = np.arange(-p, n + p + 1)
    tau = flat[j % n] + T * np.floor_divide(j, n)
    N_ext, dN_ext = bspline_basis(tau, p, t)
    cols = (np.arange(-p, n) + p - int(mults[0]) + 1) % n
    N = np.zeros((len(t), n))
    dN = np.zeros((len(t), n))
    np.add.at(N.T, cols, N_ext.T)
    np.add.at(dN.T, cols, dN_ext.T)
    return N, dN


def _gauss_legendre(order: int):
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (x + 1.0), 0.5 * w  # on [0, 1]



# --------------------------------------------------------------------------
# Quadrature
# --------------------------------------------------------------------------


@dataclass
class PatchQuad:
    """Tabulated data for one patch (NumPy arrays, constant during
    optimisation as long as knots, weights and trims do not change)."""

    Nu: np.ndarray  # (Qu, nu)
    dNu: np.ndarray
    Nv: np.ndarray  # (Qv, nv)
    dNv: np.ndarray
    wq: np.ndarray  # (Qu, Qv) Gauss weight * parameter cell size * trim mask
    weights: np.ndarray  # (nu, nv) NURBS weights
    offset: int  # into the packed (N, 3) control point array
    shape: Tuple[int, int]
    reversed: bool
    u_nodes: np.ndarray
    v_nodes: np.ndarray


@dataclass
class Quadrature:
    patches: List[PatchQuad]
    f_max: float
    order: int
    cell_size: float
    length_scale: float

    @property
    def n_points(self) -> int:
        return int(sum(q.wq.size for q in self.patches))


def patch_basis_data(patch, u: np.ndarray, v: np.ndarray):
    """(Nu, dNu, Nv, dNv) of ``patch`` at parameter values u, v."""
    Nu, dNu = _direction_basis(patch.knots_u, patch.mults_u, patch.degree_u, patch.periodic_u, u)
    Nv, dNv = _direction_basis(patch.knots_v, patch.mults_v, patch.degree_v, patch.periodic_v, v)
    return Nu, dNu, Nv, dNv


def _eval_np(patch, Nu, dNu, Nv, dNv):
    """NumPy surface point and tangents on a tensor grid."""
    w = patch.weights
    Pw = patch.ctrlpts * w[..., None]
    A = np.einsum("ai,bj,ijc->abc", Nu, Nv, Pw)
    Au = np.einsum("ai,bj,ijc->abc", dNu, Nv, Pw)
    Av = np.einsum("ai,bj,ijc->abc", Nu, dNv, Pw)
    W = (Nu @ w @ Nv.T)[..., None]
    Wu = (dNu @ w @ Nv.T)[..., None]
    Wv = (Nu @ w @ dNv.T)[..., None]
    S = A / W
    return S, (Au - Wu * S) / W, (Av - Wv * S) / W


def _span_lengths(patch, length_scale, samples=9):
    """Max physical length (metres) of every u-span and v-span."""
    ku = np.asarray(patch.knots_u, float)
    kv = np.asarray(patch.knots_v, float)
    gu = np.concatenate([np.linspace(a, b, samples)[:-1] for a, b in zip(ku[:-1], ku[1:])] + [ku[-1:]])
    gv = np.concatenate([np.linspace(a, b, samples)[:-1] for a, b in zip(kv[:-1], kv[1:])] + [kv[-1:]])
    # keep strictly inside the domain end for the open-interval basis
    gu = np.clip(gu, ku[0], ku[-1] - 1e-12 * (ku[-1] - ku[0]))
    gv = np.clip(gv, kv[0], kv[-1] - 1e-12 * (kv[-1] - kv[0]))
    Nu, dNu, Nv, dNv = patch_basis_data(patch, gu, gv)
    S, _, _ = _eval_np(patch, Nu, dNu, Nv, dNv)
    S = S * length_scale
    du = np.linalg.norm(np.diff(S, axis=0), axis=-1)  # (Gu-1, Gv)
    dv = np.linalg.norm(np.diff(S, axis=1), axis=-1)  # (Gu, Gv-1)
    m = samples - 1
    Lu = du.reshape(len(ku) - 1, m, -1).sum(1).max(-1)
    Lv = dv.reshape(dv.shape[0], len(kv) - 1, m).sum(-1).max(0)
    return Lu, Lv


def _nodes_1d(knots, lengths, h, order):
    xg, wg = _gauss_legendre(order)
    nodes, wts = [], []
    for a, b, L in zip(knots[:-1], knots[1:], lengths):
        if b <= a:
            continue
        m = max(1, int(np.ceil(L / h - 1e-9)))
        edges = np.linspace(a, b, m + 1)
        for c0, c1 in zip(edges[:-1], edges[1:]):
            nodes.append(c0 + (c1 - c0) * xg)
            wts.append((c1 - c0) * wg)
    return np.concatenate(nodes), np.concatenate(wts)


def _trim_mask(patch, u, v, samples_per_edge=64):
    """Even-odd point-in-polygon test of the (u, v) grid against the exact
    trim loops, sampled densely. Requires OCP (trims only come from OCC)."""
    polys = []
    for wire in patch.wires:
        pts = []
        for tc in wire:
            c = tc.to_occ()
            t0, t1 = c.FirstParameter(), c.LastParameter()
            ts = np.linspace(t0, t1, samples_per_edge)
            if tc.reversed:
                ts = ts[::-1]
            for t in ts[:-1]:
                q = c.Value(float(t))
                pts.append((q.X(), q.Y()))
        if pts:
            polys.append(np.asarray(pts))
    if not polys:
        return np.ones((len(u), len(v)))
    U, V = np.meshgrid(u, v, indexing="ij")
    inside = np.zeros(U.shape, dtype=bool)
    for P in polys:
        x0, y0 = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for a0, b0, a1, b1 in zip(x0, y0, x1, y1):
            cond = (b0 > V) != (b1 > V)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = a0 + (V - b0) * (a1 - a0) / (b1 - b0)
            inside ^= cond & (U < xc)
    return inside.astype(float)


def estimate_quadrature_points(model_or_patches, f_max: float, order: int = 6, cell_size: float = 0.5,
                               length_scale: float = 1.0) -> int:
    """Number of quadrature nodes :func:`build_quadrature` would create, without
    allocating them (cheap: only samples span lengths). Use it to refuse runs
    that will not fit in memory; memory scales linearly with this count."""
    patches = getattr(model_or_patches, "patches", model_or_patches)
    h = cell_size * C0 / float(f_max)
    total = 0
    for p in patches:
        Lu, Lv = _span_lengths(p, length_scale)
        nu = sum(max(1, int(np.ceil(L / h - 1e-9))) for L in Lu) * order
        nv = sum(max(1, int(np.ceil(L / h - 1e-9))) for L in Lv) * order
        total += nu * nv
    return int(total)


def build_quadrature(
    model_or_patches,
    f_max: float,
    order: int = 6,
    cell_size: float = 0.5,
    length_scale: float = 1.0,
) -> Quadrature:
    """Tabulate Gauss-Legendre quadrature on every patch.

    Each knot span is cut into cells no longer than ``cell_size`` wavelengths
    at ``f_max`` (measured on the current geometry); each cell gets an
    ``order`` x ``order`` Gauss-Legendre rule. Defaults (6 nodes per half
    wavelength) converge the monostatic PO integral to well below 0.1 dB.
    Rebuild if control points move by a large fraction of a cell.
    """
    patches = getattr(model_or_patches, "patches", model_or_patches)
    lam = C0 / float(f_max)
    h = cell_size * lam
    out, off = [], 0
    for p in patches:
        nu, nv = p.ctrlpts.shape[:2]
        Lu, Lv = _span_lengths(p, length_scale)
        u, wu = _nodes_1d(np.asarray(p.knots_u, float), Lu, h, order)
        v, wv = _nodes_1d(np.asarray(p.knots_v, float), Lv, h, order)
        Nu, dNu, Nv, dNv = patch_basis_data(p, u, v)
        wq = np.outer(wu, wv)
        if not getattr(p, "natural", True) and getattr(p, "wires", None):
            wq = wq * _trim_mask(p, u, v)
        out.append(
            PatchQuad(
                Nu=Nu, dNu=dNu, Nv=Nv, dNv=dNv, wq=wq,
                weights=np.asarray(p.weights, float),
                offset=off, shape=(nu, nv), reversed=bool(p.reversed),
                u_nodes=u, v_nodes=v,
            )
        )
        off += nu * nv
    return Quadrature(out, float(f_max), order, cell_size, float(length_scale))


# --------------------------------------------------------------------------
# Differentiable surface evaluation (JAX)
# --------------------------------------------------------------------------


@dataclass
class SurfaceGeometry:
    r: jnp.ndarray  # (P, 3) node positions [m]
    n: jnp.ndarray  # (P, 3) outward unit normals
    dS: jnp.ndarray  # (P,) area weights [m^2] (Jacobian * Gauss weight * trim mask)
    Su: Optional[jnp.ndarray] = None
    Sv: Optional[jnp.ndarray] = None


jax.tree_util.register_dataclass(SurfaceGeometry, data_fields=["r", "n", "dS", "Su", "Sv"], meta_fields=[])


def _ctrl_from(x, pq: PatchQuad):
    nu, nv = pq.shape
    return x[pq.offset : pq.offset + nu * nv].reshape(nu, nv, 3)


def surface_geometry(x, quad: Quadrature, return_tangents: bool = False) -> SurfaceGeometry:
    """Exact S, analytic tangents, unit normals and area Jacobians at every
    quadrature node. ``x`` is the packed (N, 3) control point array from
    :func:`cad_io.pack_control_points` (JAX-differentiable)."""
    x = jnp.asarray(x)
    rs, ns, dss, sus, svs = [], [], [], [], []
    for pq in quad.patches:
        P = _ctrl_from(x, pq)
        w = jnp.asarray(pq.weights)
        Pw = P * w[..., None]
        Nu, dNu, Nv, dNv = (jnp.asarray(a) for a in (pq.Nu, pq.dNu, pq.Nv, pq.dNv))
        A = jnp.einsum("ai,bj,ijc->abc", Nu, Nv, Pw)
        Au = jnp.einsum("ai,bj,ijc->abc", dNu, Nv, Pw)
        Av = jnp.einsum("ai,bj,ijc->abc", Nu, dNv, Pw)
        W = (Nu @ w @ Nv.T)[..., None]
        Wu = (dNu @ w @ Nv.T)[..., None]
        Wv = (Nu @ w @ dNv.T)[..., None]
        S = A / W
        Su = (Au - Wu * S) / W
        Sv = (Av - Wv * S) / W
        c = jnp.cross(Su, Sv)
        J = jnp.linalg.norm(c, axis=-1)
        n = c / jnp.maximum(J, 1e-300)[..., None]
        if pq.reversed:
            n = -n
        L = quad.length_scale
        rs.append((S * L).reshape(-1, 3))
        ns.append(n.reshape(-1, 3))
        dss.append((J * L * L * jnp.asarray(pq.wq)).reshape(-1))
        if return_tangents:
            sus.append((Su * L).reshape(-1, 3))
            svs.append((Sv * L).reshape(-1, 3))
    g = SurfaceGeometry(jnp.concatenate(rs), jnp.concatenate(ns), jnp.concatenate(dss))
    if return_tangents:
        g.Su, g.Sv = jnp.concatenate(sus), jnp.concatenate(svs)
    return g


def total_area(geom: SurfaceGeometry):
    return jnp.sum(geom.dS)


def signed_volume(geom: SurfaceGeometry):
    """(1/3) sum r . n dS. Positive for a closed body with outward normals."""
    return jnp.sum(jnp.sum(geom.r * geom.n, -1) * geom.dS) / 3.0


# --------------------------------------------------------------------------
# Angles and polarisation
# --------------------------------------------------------------------------


def direction(az_deg, el_deg):
    """Unit vector r_hat(az, el) towards the observer, shape (..., 3)."""
    az = jnp.deg2rad(jnp.asarray(az_deg, dtype=float))
    el = jnp.deg2rad(jnp.asarray(el_deg, dtype=float))
    return jnp.stack([jnp.cos(el) * jnp.cos(az), jnp.cos(el) * jnp.sin(az), jnp.sin(el)], -1)


def pol_basis(az_deg, el_deg):
    """(..., 2, 3) polarisation unit vectors [H, V] at direction (az, el)."""
    az = jnp.deg2rad(jnp.asarray(az_deg, dtype=float))
    el = jnp.deg2rad(jnp.asarray(el_deg, dtype=float))
    H = jnp.stack([-jnp.sin(az), jnp.cos(az), jnp.zeros_like(az)], -1)
    V = jnp.stack([-jnp.sin(el) * jnp.cos(az), -jnp.sin(el) * jnp.sin(az), jnp.cos(el)], -1)
    return jnp.stack([H, V], -2)


# --------------------------------------------------------------------------
# PO radiation integral
# --------------------------------------------------------------------------


def po_scattering(
    geom: SurfaceGeometry,
    freqs,
    k_inc,
    s_obs,
    e_inc,
    e_obs,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
):
    """Complex PO scattering amplitudes.

    Parameters
    ----------
    freqs : (F,) Hz
    k_inc : (A, 3) propagation direction of the incident wave
    s_obs : (A, 3) observation direction
    e_inc : (A, 2, 3) transmit polarisation vectors (perpendicular to k_inc)
    e_obs : (A, 2, 3) receive polarisation vectors (perpendicular to s_obs)
    shadow_width : 0 -> hard lit/shadow switch on n . k_inc < 0. > 0 -> smooth
        sigmoid of width ``shadow_width`` in cos(angle), useful for gradients
        that see the shadow boundary move.
    max_elements : peak number of complex phase terms held at once
        (angles x frequencies x nodes per batch); bounds memory
        (2**23 ~ 130 MB plus temporaries).

    Returns ``I`` of shape (F, A, 2, 2) [receive, transmit] such that
    sigma = (k^2 / pi) |I|^2.
    """
    freqs = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
    k = 2 * jnp.pi * freqs / C0
    r, n, dS = geom.r, geom.n, geom.dS

    def one(args):
        ki, so, ei, eo = args
        nk = n @ ki  # (P,)  n . k_i  (< 0 on the lit side)
        if shadow_width > 0:
            lit = jax.nn.sigmoid(-nk / shadow_width)
        else:
            lit = (nk < 0).astype(r.dtype)
        wgt = dS * lit
        ne = n @ ei.T  # (P, 2)  n . e_i^q
        phase = r @ (so - ki)  # (P,)
        G = jnp.concatenate([wgt[:, None] * ne, (wgt * nk)[:, None]], axis=1)  # (P, 3)

        def per_freq(kk):
            return jnp.exp(1j * kk * phase) @ G  # (3,)

        T = jax.lax.map(per_freq, k, batch_size=fb)  # (F, 3)
        T1, T0 = T[:, :2], T[:, 2]
        er_k = eo @ ki  # (2,)
        er_ei = eo @ ei.T  # (2, 2)
        # e_r . (n x (k_i x e_i)) = (e_r . k_i)(n . e_i) - (e_r . e_i)(n . k_i)
        return er_k[None, :, None] * T1[:, None, :] - er_ei[None] * T0[:, None, None]

    P, F = r.shape[0], k.shape[0]
    fb = int(min(F, max(1, max_elements // P)))
    ab = int(max(1, max_elements // (P * fb)))
    I = jax.lax.map(one, (k_inc, s_obs, e_inc, e_obs), batch_size=ab)  # (A, F, 2, 2)
    return jnp.moveaxis(I, 0, 1)


def _sigma(I, freqs):
    k = 2 * jnp.pi * jnp.atleast_1d(jnp.asarray(freqs, dtype=float)) / C0
    return (k**2 / jnp.pi)[(...,) + (None,) * (I.ndim - 1)] * jnp.abs(I) ** 2


def to_dbsm(sigma, floor: float = 1e-30):
    return 10.0 * jnp.log10(jnp.maximum(sigma, floor))


# --------------------------------------------------------------------------
# High-level sweeps
# --------------------------------------------------------------------------


@dataclass
class RCSResult:
    freqs: np.ndarray  # (F,)
    az: np.ndarray  # angle arrays as given (broadcast shape G)
    el: np.ndarray
    sigma: np.ndarray  # (F, *G, 2, 2) m^2, [receive, transmit], 0 = H, 1 = V
    mode: str = "monostatic"
    inc_az: Optional[float] = None
    inc_el: Optional[float] = None

    @property
    def dbsm(self) -> np.ndarray:
        return np.asarray(to_dbsm(self.sigma))

    def pol(self, name: str) -> np.ndarray:
        """sigma for 'HH', 'VV', 'HV' or 'VH' (receive, transmit), m^2."""
        idx = {"H": 0, "V": 1}
        return self.sigma[..., idx[name[0].upper()], idx[name[1].upper()]]

    def pol_dbsm(self, name: str) -> np.ndarray:
        return np.asarray(to_dbsm(self.pol(name)))


def _prepare(model_or_x, quad, x):
    if x is None:
        from .cad_io import pack_control_points

        x, _ = pack_control_points(model_or_x)
    return surface_geometry(x, quad)


def _grid(az, el):
    az, el = np.broadcast_arrays(np.asarray(az, float), np.asarray(el, float))
    return az, el


def monostatic_rcs(
    model,
    freqs,
    az,
    el,
    quad: Optional[Quadrature] = None,
    x=None,
    length_scale: float = 1.0,
    order: int = 6,
    cell_size: float = 0.5,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
) -> RCSResult:
    """Monostatic RCS over frequencies x angles.

    ``az`` and ``el`` broadcast against each other (use ``np.meshgrid`` for
    a full az/el map). Builds the quadrature for max(freqs) unless ``quad``
    is passed.
    """
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if quad is None:
        quad = build_quadrature(model, freqs.max(), order=order, cell_size=cell_size, length_scale=length_scale)
    geom = _prepare(model, quad, x)
    az, el = _grid(az, el)
    rhat = direction(az.ravel(), el.ravel())
    e = pol_basis(az.ravel(), el.ravel())
    I = po_scattering(geom, freqs, -rhat, rhat, e, e, shadow_width, max_elements)
    sig = np.asarray(_sigma(I, freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "monostatic")


def bistatic_rcs(
    model,
    freqs,
    inc_az: float,
    inc_el: float,
    az,
    el,
    quad: Optional[Quadrature] = None,
    x=None,
    length_scale: float = 1.0,
    order: int = 6,
    cell_size: float = 0.5,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
) -> RCSResult:
    """Bistatic RCS: transmitter fixed at (inc_az, inc_el), receiver swept
    over (az, el)."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if quad is None:
        quad = build_quadrature(model, freqs.max(), order=order, cell_size=cell_size, length_scale=length_scale)
    geom = _prepare(model, quad, x)
    az, el = _grid(az, el)
    A = az.size
    ki = -jnp.broadcast_to(direction(inc_az, inc_el), (A, 3))
    ei = jnp.broadcast_to(pol_basis(inc_az, inc_el), (A, 2, 3))
    so = direction(az.ravel(), el.ravel())
    eo = pol_basis(az.ravel(), el.ravel())
    I = po_scattering(geom, freqs, ki, so, ei, eo, shadow_width, max_elements)
    sig = np.asarray(_sigma(I, freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "bistatic", float(inc_az), float(inc_el))


def make_monostatic_fn(
    quad: Quadrature,
    freqs,
    az,
    el,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
):
    """Return a jittable ``f(x) -> sigma (F, A, 2, 2)`` [m^2] of the packed
    control points, for gradient-based shape optimisation, e.g.
    ``jax.grad(lambda x: jnp.mean(f(x)))``."""
    freqs = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
    az, el = _grid(az, el)
    rhat = direction(az.ravel(), el.ravel())
    e = pol_basis(az.ravel(), el.ravel())

    def f(x):
        geom = surface_geometry(x, quad)
        I = po_scattering(geom, freqs, -rhat, rhat, e, e, shadow_width, max_elements)
        return _sigma(I, freqs)

    return f
