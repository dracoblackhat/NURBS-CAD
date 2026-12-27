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
approximation. The lit / shadow weights of the two faces are the same ones
the surface term uses, so the subtraction stays consistent when they are
smoothed for optimisation. A straight edge of length L seen broadside gives
sigma = L^2 |f|^2 / pi (or |g|^2), which the tests check.

Not modelled: second-order diffraction (edge to edge), corner (vertex)
diffraction, and surface-impedance edges (coefficients are for a perfect conductor).
"""

from __future__ import annotations

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from .. import _config  # noqa: F401
from .po import soft_step  # noqa: E402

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


def _po_coefficients(phi, phi0, alpha, lit1=None, lit2=None):
    """What Physical Optics already radiates from the two faces. ``lit1`` /
    ``lit2`` are the (possibly smooth) lit weights of the faces; default hard."""
    if lit1 is None:
        lit1 = (phi0 < jnp.pi).astype(phi0.dtype)
    if lit2 is None:
        lit2 = (phi0 > alpha - jnp.pi).astype(phi0.dtype)
    # Each face term uses angles measured from that face and held inside its
    # front half-space [0, pi] (nearest end). A face seen from behind then
    # contributes nothing, and no spurious "specular from behind" pole appears
    # while its lit weight is being smoothed through grazing incidence.
    two_pi = 2 * jnp.pi

    def front(a):
        a = jnp.mod(a, two_pi)
        return jnp.where(a <= jnp.pi, a, jnp.where(a < 1.5 * jnp.pi, jnp.pi, 0.0))

    p1, q1 = front(phi0), front(phi)
    p2, q2 = front(alpha - phi0), front(alpha - phi)

    def safe(d):
        return jnp.where(jnp.abs(d) < 1e-9, 1e-9, d)

    d1 = safe(jnp.cos(q1) + jnp.cos(p1))
    d2 = safe(jnp.cos(q2) + jnp.cos(p2))
    f0 = lit1 * jnp.sin(p1) / d1 + lit2 * jnp.sin(p2) / d2
    g0 = -lit1 * jnp.sin(q1) / d1 - lit2 * jnp.sin(q2) / d2
    return f0, g0


def fringe_coefficients(phi, phi0, alpha, lit1=None, lit2=None):
    """PTD fringe coefficients ``f1 = f - f0`` and ``g1 = g - g0`` (finite everywhere)."""
    phi0 = _away_from_boundaries(phi, phi0, alpha)
    # the exact coefficients only exist in the wedge exterior: hold them at the nearest face beyond it
    def hold(a):
        return jnp.where(a <= alpha, a, jnp.where(a - alpha < 2 * jnp.pi - a, alpha, 0.0))

    f, g = wedge_coefficients(hold(phi), hold(phi0), alpha)
    f0, g0 = _po_coefficients(phi, phi0, alpha, lit1, lit2)
    return f - f0, g - g0


def ptd_amplitudes(frames, k, k_inc, s_obs, e_inc, e_obs, vis=None, shadow_width: float = 0.0, min_sin: float = 0.05):
    """Fringe amplitudes ``I`` (F, A, 2, 2) of all edge points.

    ``frames`` is the dict of :func:`xband_stealth_opt.cad.edges.edge_frames`;
    ``vis`` (A, K) optional occlusion mask of the edge points. ``shadow_width``
    > 0 smooths the lit / shadow switches with the same ramp as the surface term, so
    the sum stays differentiable when an edge passes through grazing incidence.
    """
    r, t, b1, n1, n2, alpha, dl = (frames[key] for key in ("r", "t", "b1", "n1", "n2", "alpha", "dl"))

    free = frames["free"]

    def step(v):
        return soft_step(v, shadow_width)

    A = k_inc.shape[0]
    if vis is None:
        vis = jnp.ones((A, 1))
    two_pi = 2 * jnp.pi

    def one(ki, so, ei, eo, v):
        si = -ki  # towards the source
        phi0 = jnp.mod(jnp.arctan2(n1 @ si, b1 @ si), two_pi)
        phi = jnp.mod(jnp.arctan2(n1 @ so, b1 @ so), two_pi)
        # Lit weights from the direction projected into the plane across the edge (unit length there):
        # they must be exactly 1 at each face's specular direction, where the pole of f is cancelled by
        # that of f0, also when the wave travels almost along the edge and n . s itself is small.
        ti = jnp.sqrt((n1 @ si) ** 2 + (b1 @ si) ** 2 + 1e-24)
        to = jnp.sqrt((n1 @ so) ** 2 + (b1 @ so) ** 2 + 1e-24)
        l1, l2 = step((n1 @ si) / ti), step((n2 @ si) / ti)
        # a direction is in the wedge exterior unless it is behind both faces
        outside = (1.0 - (1.0 - l1) * (1.0 - l2)) * (1.0 - (1.0 - step((n1 @ so) / to)) * (1.0 - step((n2 @ so) / to)))
        outside = jnp.where(free, 1.0, outside)  # a free rim is exposed from every direction
        f1, g1 = fringe_coefficients(phi, phi0, alpha, l1, l2)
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
