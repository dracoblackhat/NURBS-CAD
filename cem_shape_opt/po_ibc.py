"""Impedance Physical Optics (PO-IBC) on exact NURBS patches.

Same quadrature, geometry and conventions as :mod:`curved_cem`, but the
surface is a material stack (:mod:`materials`) instead of a perfect
conductor. At every illuminated node the incident wave is split into its
local TE / TM parts with respect to the plane of incidence (n, k_i), each
is reflected with the stack's R_TE(theta, w) / R_TM(theta, w) at the local
incidence angle, and the equivalent currents of the total tangential field

    J =  n x H_tot = sum_pol (1 - R_pol) n x H_inc^pol
    M = -n x E_tot = -sum_pol (1 + R_pol) n x E_inc^pol

are radiated to the far field (electric and magnetic currents). With
R = -1 this is identical to the PEC solver in :mod:`curved_cem`.

    I_pq = 1/2 sum dS lit exp(j k (s - k_i) . r) [ G0 - R_TM G1 - R_TE G2 ]
    sigma_pq = (k^2 / pi) |I_pq|^2

R is tabulated once per frequency on a cos(theta) grid by the transfer
matrix method and interpolated per node, so coatings cost about 3x a PEC
sweep. Everything is differentiable w.r.t. control points *and* material
parameters / layer thicknesses.

Limits: same as PO (no edge diffraction, creeping waves, multi-bounce,
inter-part occlusion) plus the locally-planar-stack assumption (radius of
curvature >> coating thickness and wavelength in the coating). Energy
transmitted through a free-space-backed skin into the body is dropped.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

import jax
import jax.numpy as jnp

from . import curved_cem as cc
from . import materials as mat
from .curved_cem import C0, Quadrature, RCSResult, SurfaceGeometry

__all__ = [
    "node_material_ids",
    "po_ibc_scattering",
    "monostatic_rcs",
    "bistatic_rcs",
    "make_monostatic_fn",
    "make_scatter_fn",
    "make_joint_fn",
    "joint_value_and_grad",
]


def _stack_list(stack):
    """-> (list of stacks, per_patch flag)."""
    if isinstance(stack, (list, tuple)):
        return [mat.as_stack(s) for s in stack], True
    return [mat.as_stack(stack)], False


def node_material_ids(quad: Quadrature, patch_material: Optional[Sequence[int]] = None) -> np.ndarray:
    """Material index of every quadrature node. ``patch_material[i]`` is the
    stack index of patch i (default: patch i uses stack i)."""
    ids = []
    for i, pq in enumerate(quad.patches):
        m = i if patch_material is None else int(patch_material[i])
        ids.append(np.full(pq.wq.size, m, dtype=np.int32))
    return np.concatenate(ids)


def po_ibc_scattering(
    geom: SurfaceGeometry,
    freqs,
    k_inc,
    s_obs,
    e_inc,
    e_obs,
    stack=None,
    mat_id=None,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
    n_angles: int = 257,
):
    """Complex PO-IBC scattering amplitudes ``I`` (F, A, 2, 2) [receive,
    transmit] with sigma = (k^2 / pi) |I|^2. Arguments as
    :func:`curved_cem.po_scattering`, plus

    stack : a :class:`materials.Stack` / preset string, or a list of them
        with ``mat_id`` (P,) giving the stack index of every node (default:
        one stack per patch, in patch order).
    n_angles : size of the cos(theta) table for R_TE / R_TM.
    """
    stacks, _ = _stack_list(stack)
    freqs = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
    k = 2 * jnp.pi * freqs / C0
    r, n, dS = geom.r, geom.n, geom.dS
    P, F, T = r.shape[0], k.shape[0], int(n_angles)

    r_te, r_tm = mat.reflection_table(stacks, freqs, T)  # (M, F, T)
    tab_te = jnp.moveaxis(r_te, 1, 0).reshape(F, -1)  # (F, M * T)
    tab_tm = jnp.moveaxis(r_tm, 1, 0).reshape(F, -1)
    if len(stacks) == 1:
        base = jnp.zeros((P,), dtype=jnp.int32)
    else:
        if mat_id is None:  # one stack per patch
            mat_id = geom.pid
            if mat_id is None:
                raise ValueError("several stacks need mat_id (or a geometry from surface_geometry)")
        base = jnp.asarray(mat_id, dtype=jnp.int32) * T

    fb = int(min(F, max(1, max_elements // (3 * P))))
    ab = int(max(1, max_elements // (P * max(3 * fb, 24))))

    def one(args):
        ki, so, ei, eo = args
        nk = n @ ki  # (P,)  < 0 on the lit side
        if shadow_width > 0:
            lit = jax.nn.sigmoid(-nk / shadow_width)
        else:
            lit = (nk < 0).astype(r.dtype)
        wgt = dS * lit
        c = jnp.clip(-nk, 0.0, 1.0)  # cos(theta_i)
        t = jnp.cross(ki[None, :], n)  # (P, 3), |t| = sin(theta_i), TE direction
        inv = 1.0 / jnp.maximum(jnp.sum(t * t, -1), 1e-12)
        hr = jnp.cross(so[None, :], eo)  # (2, 3)  s x e_r

        ne = n @ ei.T  # (P, 2)
        er_k = eo @ ki  # (2,)
        er_ei = eo @ ei.T  # (2, 2) [rx, tx]
        A = er_k[None, :, None] * ne[:, None, :] - er_ei[None] * nk[:, None, None]
        X = jnp.cross(ei[None, :, :], hr[:, None, :])  # (rx, tx, 3)  e_i x h_r
        Cm = jnp.einsum("pc,rtc->prt", n, X)  # h_r . (n x e_i)
        et = t @ ei.T  # (P, 2) tx
        ert = t @ eo.T  # (P, 2) rx
        hk = (ki[None, :] + c[:, None] * n) @ hr.T  # (P, 2) rx:  h_r . k_tan
        G2 = (c[:, None] * ert + hk)[:, :, None] * et[:, None, :] * inv[:, None, None]
        G0 = A - Cm
        G1 = A + Cm - G2
        w3 = wgt[:, None]
        G0, G1, G2 = (w3 * G.reshape(P, 4) for G in (G0, G1, G2))

        x = c * (T - 1)
        i0 = jnp.clip(jnp.floor(x), 0, T - 2).astype(jnp.int32)
        w = x - i0
        i0 = i0 + base
        phase = r @ (so - ki)

        def per_freq(a):
            kk, tte, ttm = a
            ph = jnp.exp(1j * kk * phase)
            rte = tte[i0] * (1 - w) + tte[i0 + 1] * w
            rtm = ttm[i0] * (1 - w) + ttm[i0 + 1] * w
            return 0.5 * (ph @ G0 - (ph * rtm) @ G1 - (ph * rte) @ G2)  # (4,)

        return jax.lax.map(per_freq, (k, tab_te, tab_tm), batch_size=fb).reshape(F, 2, 2)

    I = jax.lax.map(one, (k_inc, s_obs, e_inc, e_obs), batch_size=ab)  # (A, F, 2, 2)
    return jnp.moveaxis(I, 0, 1)


def _mat_ids(quad, stack, patch_material):
    stacks, per_patch = _stack_list(stack)
    if len(stacks) == 1:
        return stacks[0], None
    if patch_material is None and len(stacks) != len(quad.patches):
        raise ValueError(f"{len(stacks)} stacks given for {len(quad.patches)} patches; pass one stack, one per "
                         "patch, or patch_material")
    return stacks, node_material_ids(quad, patch_material)


def monostatic_rcs(
    model,
    freqs,
    az,
    el,
    stack=None,
    quad: Optional[Quadrature] = None,
    x=None,
    length_scale: float = 1.0,
    order: int = 6,
    cell_size: float = 0.5,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
    patch_material: Optional[Sequence[int]] = None,
    n_angles: int = 257,
) -> RCSResult:
    """Monostatic PO-IBC RCS; like :func:`curved_cem.monostatic_rcs` with a
    material ``stack`` (or one stack per patch)."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if quad is None:
        quad = cc.build_quadrature(model, freqs.max(), order=order, cell_size=cell_size, length_scale=length_scale)
    geom = cc._prepare(model, quad, x)
    stacks, ids = _mat_ids(quad, stack, patch_material)
    az, el = cc._grid(az, el)
    rhat = cc.direction(az.ravel(), el.ravel())
    e = cc.pol_basis(az.ravel(), el.ravel())
    I = po_ibc_scattering(geom, freqs, -rhat, rhat, e, e, stacks, ids, shadow_width, max_elements, n_angles)
    sig = np.asarray(cc._sigma(I, freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "monostatic")


def bistatic_rcs(
    model,
    freqs,
    inc_az: float,
    inc_el: float,
    az,
    el,
    stack=None,
    quad: Optional[Quadrature] = None,
    x=None,
    length_scale: float = 1.0,
    order: int = 6,
    cell_size: float = 0.5,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
    patch_material: Optional[Sequence[int]] = None,
    n_angles: int = 257,
) -> RCSResult:
    """Bistatic PO-IBC RCS (transmitter fixed, receiver swept)."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if quad is None:
        quad = cc.build_quadrature(model, freqs.max(), order=order, cell_size=cell_size, length_scale=length_scale)
    geom = cc._prepare(model, quad, x)
    stacks, ids = _mat_ids(quad, stack, patch_material)
    az, el = cc._grid(az, el)
    A = az.size
    ki = -jnp.broadcast_to(cc.direction(inc_az, inc_el), (A, 3))
    ei = jnp.broadcast_to(cc.pol_basis(inc_az, inc_el), (A, 2, 3))
    so = cc.direction(az.ravel(), el.ravel())
    eo = cc.pol_basis(az.ravel(), el.ravel())
    I = po_ibc_scattering(geom, freqs, ki, so, ei, eo, stacks, ids, shadow_width, max_elements, n_angles)
    sig = np.asarray(cc._sigma(I, freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "bistatic", float(inc_az), float(inc_el))


def make_scatter_fn(quad: Quadrature, stack, patch_material: Optional[Sequence[int]] = None, n_angles: int = 257):
    """Drop-in replacement for :func:`curved_cem.po_scattering` bound to a
    material stack: ``f(geom, freqs, k_inc, s_obs, e_inc, e_obs,
    shadow_width, max_elements) -> I``. Used by the shape optimiser."""
    stacks, ids = _mat_ids(quad, stack, patch_material)

    def scatter(geom, freqs, k_inc, s_obs, e_inc, e_obs, shadow_width=0.0, max_elements=2**23):
        return po_ibc_scattering(geom, freqs, k_inc, s_obs, e_inc, e_obs, stacks, ids, shadow_width,
                                 max_elements, n_angles)

    return scatter


def make_monostatic_fn(
    quad: Quadrature,
    freqs,
    az,
    el,
    stack=None,
    shadow_width: float = 0.0,
    max_elements: int = 2**23,
    patch_material: Optional[Sequence[int]] = None,
    n_angles: int = 257,
):
    """Jittable ``f(x) -> sigma (F, A, 2, 2)`` of the packed control points
    for gradient-based shape optimisation of a coated body. To differentiate
    w.r.t. the coating instead, call :func:`po_ibc_scattering` with a stack
    built inside the differentiated function."""
    freqs = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
    az, el = cc._grid(az, el)
    rhat = cc.direction(az.ravel(), el.ravel())
    e = cc.pol_basis(az.ravel(), el.ravel())
    scatter = make_scatter_fn(quad, stack, patch_material, n_angles)

    def f(x):
        geom = cc.surface_geometry(x, quad)
        return cc._sigma(scatter(geom, freqs, -rhat, rhat, e, e, shadow_width, max_elements), freqs)

    return f


# --------------------------------------------------------------------------
# Joint geometry + coating optimisation
# --------------------------------------------------------------------------


def make_joint_fn(
    quad: Quadrature,
    freqs,
    az,
    el,
    stack,
    shadow_width: float = 0.02,
    max_elements: int = 2**23,
    n_angles: int = 257,
    bistatic=None,
):
    """Pure-JAX ``f(x, t) -> sigma (F, A, 2, 2)`` of the packed control
    points ``x`` (N, 3) *and* the slab thicknesses ``t`` [m] of ``stack``
    (outside-in, resistive sheets skipped). Jittable and differentiable in
    both arguments."""
    template = mat.as_stack(stack)
    freqs = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
    az, el = cc._grid(az, el)
    so = cc.direction(az.ravel(), el.ravel())
    eo = cc.pol_basis(az.ravel(), el.ravel())
    if bistatic is None:
        ki, ei = -so, eo
    else:
        ki = -jnp.broadcast_to(cc.direction(*bistatic), so.shape)
        ei = jnp.broadcast_to(cc.pol_basis(*bistatic), eo.shape)

    def f(x, t):
        geom = cc.surface_geometry(x, quad)
        st = template.with_thicknesses(t)
        I = po_ibc_scattering(geom, freqs, ki, so, ei, eo, st, None, shadow_width, max_elements, n_angles)
        return cc._sigma(I, freqs)

    return f


def joint_value_and_grad(
    quad: Quadrature,
    freqs,
    az,
    el,
    stack,
    pols: Sequence[str] = ("HH", "VV"),
    **kw,
):
    """``@jax.jit``-compiled ``vg(x, t) -> (J, (dJ/dx, dJ/dt))`` with
    J = 10 log10(mean sigma) [dBsm] over frequencies x angles x ``pols``.
    Feed it to SciPy L-BFGS-B / SLSQP to move the NURBS control points and
    the layer thicknesses in the same step. Returns ``(vg, t0)`` where
    ``t0`` are the stack's current slab thicknesses."""
    f = make_joint_fn(quad, freqs, az, el, stack, **kw)
    idx = {"H": 0, "V": 1}
    pi_ = np.array([[idx[p[0].upper()], idx[p[1].upper()]] for p in pols])

    def J(x, t):
        s = f(x, t)[..., pi_[:, 0], pi_[:, 1]]
        return 10.0 * jnp.log10(jnp.maximum(jnp.mean(s), 1e-30))

    t0 = np.array([float(l.thickness) for l in mat.as_stack(stack).layers if l.material is not None])
    return jax.jit(jax.value_and_grad(J, argnums=(0, 1))), t0
