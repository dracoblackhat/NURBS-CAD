"""Physical Optics radiation integral on exact NURBS surface nodes.

Perfect conductor
-----------------
PO current J = 2 n x H_inc on the lit side. With unit-amplitude incidence the
complex scattering amplitude for receive polarisation p and transmit q is

    I_pq = sum_nodes dS * lit * vis * e_r^p . (n x (k_i x e_i^q)) * exp(j k (s - k_i) . r)

and sigma_pq = (k^2 / pi) |I_pq|^2.

Surface impedance (RAM zones, coatings)
---------------------------------------
The incident wave is split into its local TE / TM parts with respect to the
plane of incidence (n, k_i); each is reflected with R_TE(theta, w) /
R_TM(theta, w) of the zone's layer stack (equivalently its surface impedance
Z_s(w)), and the electric and magnetic currents of the total tangential field
are radiated:

    I_pq = 1/2 sum dS lit vis exp(j k (s - k_i) . r) [ G0 - R_TM G1 - R_TE G2 ]

With R = -1 this is identical to the perfect-conductor expression.

Everything is differentiable with respect to the node positions and normals
(and therefore the control points). ``vis`` is the occlusion mask from
:mod:`visibility` and is treated as a constant.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from .. import _config  # noqa: F401
from ..cad.evaluate import eval_grid  # noqa: E402

__all__ = ["Nodes", "MaterialTable", "nodes_from_grid", "po_amplitudes", "sigma_from_amplitudes", "soft_step"]


class Nodes(NamedTuple):
    r: jnp.ndarray  # (P, 3) [m]
    n: jnp.ndarray  # (P, 3) outward unit normal
    dS: jnp.ndarray  # (P,) area weight [m^2] (0 on padding and trimmed-away nodes)
    pid: jnp.ndarray  # (P,) patch index
    two_sided: jnp.ndarray  # (P,) bool: open sheet, scatters from whichever side faces the radar
    taper: Optional[jnp.ndarray] = None  # (P,) 0..1 edge-taper weight (1 at a treated edge), None = no taper


class MaterialTable(NamedTuple):
    """Reflection coefficients of every surface zone, tabulated per frequency
    on a uniform cos(theta) grid (from :func:`materials.reflection_table`)."""

    r_te: jnp.ndarray  # (F, M * n_theta) complex
    r_tm: jnp.ndarray  # (F, M * n_theta)
    zone: jnp.ndarray  # (n_patches,) material index of every patch
    n_theta: int
    edge_eta: Optional[jnp.ndarray] = None  # (F,) normalised surface impedance at a tapered edge


def nodes_from_grid(x, w, grid, two_sided_patch, scale: float, second: bool = False):
    """Evaluate a batch of tiles. Returns ``(Nodes, SurfacePoints)`` with all
    fields flattened to (P, ...), P = tiles * Tu * Tv."""
    g = jax.vmap(lambda iu, bu, iv, bv, sg: eval_grid(x, w, iu, bu, iv, bv, sg, scale, second))(
        grid.iu, grid.bu, grid.iv, grid.bv, grid.sign
    )
    B, Tu, Tv = grid.wq.shape
    P = B * Tu * Tv
    flat = type(g)(*[None if f is None else f.reshape((P,) + f.shape[3:]) for f in g])
    pid = jnp.repeat(grid.pid, Tu * Tv)
    nodes = Nodes(flat.r, flat.n, (g.J * grid.wq).reshape(P), pid, two_sided_patch[pid])
    return nodes, flat


def soft_step(v, width: float):
    """Lit / shadow switch on ``v`` (> 0 = lit). ``width`` 0: hard step. ``width`` > 0: a smooth (C1) ramp that is
    exactly 0 below ``-3 width`` and exactly 1 above ``+3 width``."""
    if width > 0:
        t = jnp.clip(v / (6.0 * width) + 0.5, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    return (v > 1e-12).astype(v.dtype)  # exactly grazing counts as unlit (not left to rounding)


def _facing(nodes: Nodes, ki, shadow_width: float):
    """Normal turned towards the radar for open sheets, n . k_i and the lit weight."""
    nk = nodes.n @ ki
    flip = jnp.where(nodes.two_sided & (nk > 0), -1.0, 1.0)
    n = nodes.n * flip[:, None]
    nk = nk * flip
    if shadow_width > 0:
        lit = soft_step(-nk, shadow_width)
    else:
        lit = (nk < -1e-12).astype(nk.dtype)
    return n, nk, lit


def po_amplitudes(
    nodes: Nodes,
    k,
    k_inc,
    s_obs,
    e_inc,
    e_obs,
    vis=None,
    material: Optional[MaterialTable] = None,
    shadow_width: float = 0.0,
):
    """Complex amplitudes ``I`` (F, A, 2, 2) [receive, transmit].

    ``k`` (F,) wavenumbers, ``k_inc`` / ``s_obs`` (A, 3), ``e_inc`` / ``e_obs``
    (A, 2, 3), ``vis`` (A, P) occlusion mask or None. ``material`` None means
    perfect conductor everywhere.
    """
    r, dS = nodes.r, nodes.dS
    A = k_inc.shape[0]
    if vis is None:
        vis = jnp.ones((A, 1))

    if material is None:

        def one(ki, so, ei, eo, v):
            n, nk, lit = _facing(nodes, ki, shadow_width)
            wgt = dS * lit * v
            ne = n @ ei.T  # (P, 2)
            G = jnp.concatenate([wgt[:, None] * ne, (wgt * nk)[:, None]], axis=1)  # (P, 3)
            E = jnp.exp(1j * k[:, None] * (r @ (so - ki))[None, :])  # (F, P)
            T = E @ G  # (F, 3)
            er_k = eo @ ki  # (2,)
            er_ei = eo @ ei.T  # (2, 2)
            # e_r . (n x (k_i x e_i)) = (e_r . k_i)(n . e_i) - (e_r . e_i)(n . k_i)
            return er_k[None, :, None] * T[:, None, :2] - er_ei[None] * T[:, 2][:, None, None]

    else:
        Tn = material.n_theta
        base = material.zone[nodes.pid] * Tn

        def one(ki, so, ei, eo, v):
            n, nk, lit = _facing(nodes, ki, shadow_width)
            P = r.shape[0]
            wgt = dS * lit * v
            c = jnp.clip(-nk, 0.0, 1.0)  # cos(theta_i)
            t = jnp.cross(ki[None, :], n)  # |t| = sin(theta_i), TE direction
            inv = 1.0 / jnp.maximum(jnp.sum(t * t, -1), 1e-12)
            hr = jnp.cross(so[None, :], eo)  # (2, 3)  s x e_r
            ne = n @ ei.T
            er_k = eo @ ki
            er_ei = eo @ ei.T
            Aa = er_k[None, :, None] * ne[:, None, :] - er_ei[None] * nk[:, None, None]
            X = jnp.cross(ei[None, :, :], hr[:, None, :])  # (rx, tx, 3)
            Cm = jnp.einsum("pc,rtc->prt", n, X)
            et = t @ ei.T
            ert = t @ eo.T
            hk = (ki[None, :] + c[:, None] * n) @ hr.T
            G2 = (c[:, None] * ert + hk)[:, :, None] * et[:, None, :] * inv[:, None, None]
            G0 = Aa - Cm
            G1 = Aa + Cm - G2
            w3 = wgt[:, None]
            G0, G1, G2 = (w3 * G.reshape(P, 4) for G in (G0, G1, G2))
            xi = c * (Tn - 1)
            i0 = jnp.clip(jnp.floor(xi), 0, Tn - 2).astype(jnp.int32)
            wi = xi - i0
            i0 = i0 + base
            E = jnp.exp(1j * k[:, None] * (r @ (so - ki))[None, :])  # (F, P)
            rte = material.r_te[:, i0] * (1 - wi) + material.r_te[:, i0 + 1] * wi  # (F, P)
            rtm = material.r_tm[:, i0] * (1 - wi) + material.r_tm[:, i0 + 1] * wi
            if nodes.taper is not None and material.edge_eta is not None:
                # impedance taper: eta = eta_edge * s falls from the edge value (s = 1) to the
                # face's own boundary condition (s = 0)
                s = nodes.taper[None, :]
                eta = material.edge_eta[:, None] * s
                cc = c[None, :]
                rte = (eta * cc - 1.0) / (eta * cc + 1.0) + (rte + 1.0) * (1.0 - s)
                rtm = (eta - cc) / (eta + cc + 1e-12) + (rtm + 1.0) * (1.0 - s)
            out = 0.5 * (E @ G0 - (E * rtm) @ G1 - (E * rte) @ G2)  # (F, 4)
            return out.reshape(-1, 2, 2)

    I = jax.vmap(one)(k_inc, s_obs, e_inc, e_obs, jnp.broadcast_to(vis, (A, vis.shape[-1])))
    return jnp.moveaxis(I, 0, 1)


def sigma_from_amplitudes(I, freqs):
    """sigma = (k^2 / pi) |I|^2 [m^2]; ``I`` has the frequency axis first."""
    k = 2 * jnp.pi * jnp.asarray(freqs, dtype=float) / _config.C0
    return (k**2 / jnp.pi).reshape((-1,) + (1,) * (I.ndim - 1)) * jnp.abs(I) ** 2
