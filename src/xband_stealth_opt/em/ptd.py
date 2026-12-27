"""Edge diffraction: Physical Theory of Diffraction (PTD) fringe term.

Physical Optics gets the field of a sharp edge wrong because the true surface
current near the edge is not the PO current. Ufimtsev's remedy is to add the
field of the difference (the "fringe" current), which radiates like a line
source on the edge with diffraction coefficients

    f1 = f - f0,   g1 = g - g0

where f, g are the exact wedge coefficients (Sommerfeld / Keller) for the
electric vector parallel and perpendicular to the edge, and f0, g0 are what
Physical Optics already produced for the lit faces. For a wedge of exterior
angle alpha = n pi, source at phi0 and observer at phi measured from face 1:

    f, g = (sin(pi/n) / n) [ 1 / (cos(pi/n) - cos((phi - phi0)/n))
                             -/+ 1 / (cos(pi/n) - cos((phi + phi0)/n)) ]
    face 1 lit (phi0 < pi):         f0 += sin(phi0) / (cos(phi) + cos(phi0))
                                    g0 -= sin(phi)  / (cos(phi) + cos(phi0))
    face 2 lit (phi0 > alpha - pi): the same with phi -> alpha - phi, phi0 -> alpha - phi0

The poles of f, g at the reflection and shadow boundaries are cancelled by
those of f0, g0, so f1, g1 stay finite everywhere.

In the amplitude convention of :mod:`po` (sigma = k^2 / pi |I|^2) an edge
element dl with unit tangent t contributes

    dI_pq = (j dl / (k sin(b_i) sin(b_s))) [ f1 (e_i^q . t)(e_r^p . t)
              + g1 ((k_i x e_i^q) . t)((s x e_r^p) . t) ] exp(j k (s - k_i) . r)

with b_i, b_s the angles the incident and scattered directions make with the
edge. This is exact first-order PTD for backscatter and on the Keller cone;
off the cone (general bistatic) it is the usual equivalent-current
approximation. A straight edge of length L seen broadside gives
sigma = L^2 |f|^2 / pi (or |g|^2), which the tests check.

Not modelled: second-order diffraction (edge to edge), corner (vertex)
diffraction, and surface-impedance edges (coefficients are for a perfect conductor).
"""

from __future__ import annotations

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from .. import _config  # noqa: F401

__all__ = ["wedge_coefficients", "fringe_coefficients", "ptd_amplitudes"]

_NUDGE = 1e-5


def _away_from_boundaries(phi, phi0, alpha):
    """Shift the source angle a hair off the reflection / shadow boundaries,
    where f and f0 are individually singular (their difference is not)."""
    for q in (phi + phi0 - jnp.pi, phi + phi0 - (2 * alpha - jnp.pi), phi - phi0 - jnp.pi, phi - phi0 + jnp.pi):
        phi0 = jnp.where(jnp.abs(q) < _NUDGE, phi0 + 2 * _NUDGE * jnp.where(q >= 0, 1.0, -1.0), phi0)
    return phi0


def wedge_coefficients(phi, phi0, alpha):
    """Exact (Keller) wedge diffraction coefficients ``f`` (E parallel to the
    edge, soft) and ``g`` (E perpendicular, hard)."""
    n = alpha / jnp.pi
    c = jnp.cos(jnp.pi / n)
    s = jnp.sin(jnp.pi / n) / n
    a = 1.0 / (c - jnp.cos((phi - phi0) / n))
    b = 1.0 / (c - jnp.cos((phi + phi0) / n))
    return s * (a - b), s * (a + b)


def _po_coefficients(phi, phi0, alpha):
    lit1 = phi0 < jnp.pi
    lit2 = phi0 > alpha - jnp.pi
    d1 = jnp.cos(phi) + jnp.cos(phi0)
    d2 = jnp.cos(alpha - phi) + jnp.cos(alpha - phi0)
    f0 = jnp.where(lit1, jnp.sin(phi0) / d1, 0.0) + jnp.where(lit2, jnp.sin(alpha - phi0) / d2, 0.0)
    g0 = -jnp.where(lit1, jnp.sin(phi) / d1, 0.0) - jnp.where(lit2, jnp.sin(alpha - phi) / d2, 0.0)
    return f0, g0


def fringe_coefficients(phi, phi0, alpha):
    """PTD fringe coefficients ``f1 = f - f0`` and ``g1 = g - g0`` (finite everywhere)."""
    phi0 = _away_from_boundaries(phi, phi0, alpha)
    f, g = wedge_coefficients(phi, phi0, alpha)
    f0, g0 = _po_coefficients(phi, phi0, alpha)
    return f - f0, g - g0


def ptd_amplitudes(frames, k, k_inc, s_obs, e_inc, e_obs, vis=None, min_sin: float = 0.05):
    """Fringe amplitudes ``I`` (F, A, 2, 2) of all edge points.

    ``frames`` is the dict of :func:`xband_stealth_opt.cad.edges.edge_frames`;
    ``vis`` (A, K) optional occlusion mask of the edge points.
    """
    r, t, b1, n1, alpha, dl = (frames[key] for key in ("r", "t", "b1", "n1", "alpha", "dl"))
    A = k_inc.shape[0]
    if vis is None:
        vis = jnp.ones((A, 1))
    two_pi = 2 * jnp.pi

    def one(ki, so, ei, eo, v):
        si = -ki  # towards the source
        phi0 = jnp.mod(jnp.arctan2(n1 @ si, b1 @ si), two_pi)
        phi = jnp.mod(jnp.arctan2(n1 @ so, b1 @ so), two_pi)
        outside = (phi0 > 0) & (phi0 < alpha) & (phi > 0) & (phi < alpha)
        # keep the angles inside the wedge exterior so the coefficients stay finite where masked
        phi0c = jnp.clip(phi0, 1e-6, alpha - 1e-6)
        phic = jnp.clip(phi, 1e-6, alpha - 1e-6)
        f1, g1 = fringe_coefficients(phic, phi0c, alpha)
        sbi = jnp.sqrt(jnp.maximum(1.0 - (t @ ki) ** 2, 0.0))
        sbs = jnp.sqrt(jnp.maximum(1.0 - (t @ so) ** 2, 0.0))
        amp = dl * v * outside / jnp.maximum(sbi * sbs, min_sin**2)
        et_i = t @ ei.T  # (K, 2) tx
        et_r = t @ eo.T  # (K, 2) rx
        ht_i = t @ jnp.cross(ki[None, :], ei).T  # (K, 2)  (k_i x e_i) . t
        ht_r = t @ jnp.cross(so[None, :], eo).T  # (K, 2)  (s x e_r) . t
        C = (amp * f1)[:, None, None] * et_r[:, :, None] * et_i[:, None, :] + (amp * g1)[:, None, None] * ht_r[
            :, :, None
        ] * ht_i[:, None, :]  # (K, rx, tx)
        E = jnp.exp(1j * k[:, None] * (r @ (so - ki))[None, :])  # (F, K)
        return (1j / k)[:, None] * (E @ C.reshape(-1, 4))  # (F, 4)

    I = jax.vmap(one)(k_inc, s_obs, e_inc, e_obs, jnp.broadcast_to(vis, (A, vis.shape[-1])))
    return jnp.moveaxis(I, 0, 1).reshape(k.shape[0], A, 2, 2)
