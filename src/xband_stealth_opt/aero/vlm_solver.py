"""Vortex lattice method in JAX (conceptual-design aerodynamics).

Each lifting surface is given by its leading- and trailing-edge points at a
row of span stations. The mean surface between them is panelled; every panel
carries a horseshoe vortex (bound leg on its quarter-chord line, trailing legs
straight aft) and a control point at three-quarter chord. Subsonic
compressibility uses the Prandtl-Glauert (Goethert) rule.

Body axes: x towards the nose, y along the span, z up. Angle of attack
``alpha`` is positive nose up.

What it gives: lift, induced drag (Trefftz plane), pitching moment, and from
two angles of attack the lift slope and the neutral point. What it does not
model: thickness, camber of the section (the mean surface is flat between the
edges), viscous effects, fuselage lift, transonic or supersonic flow.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp

from .. import _config  # noqa: F401

__all__ = ["Lattice", "make_lattice", "merge", "solve", "polar", "planform"]


class Lattice(NamedTuple):
    a: jnp.ndarray  # (P, 3) bound-vortex start
    b: jnp.ndarray  # (P, 3) bound-vortex end
    c: jnp.ndarray  # (P, 3) control point
    n: jnp.ndarray  # (P, 3) unit normal at the control point
    strip: jnp.ndarray  # (P,) int, global strip index
    te_a: jnp.ndarray  # (S, 3) trailing-edge ends of every strip
    te_b: jnp.ndarray  # (S, 3)


def make_lattice(le, te, n_chord: int = 4) -> Lattice:
    """Panels of one surface. ``le`` / ``te``: (S + 1, 3) edge points at the span
    stations, ordered along the span so that (station direction) x (aft) points
    to the side the normal should take (left to right for a wing gives +z)."""
    le, te = jnp.asarray(le), jnp.asarray(te)
    S = le.shape[0] - 1
    k = jnp.arange(n_chord + 1) / n_chord
    grid = le[:, None, :] + (te - le)[:, None, :] * k[None, :, None]  # (S + 1, nc + 1, 3)
    p00, p01 = grid[:-1, :-1], grid[:-1, 1:]  # inboard: front, back
    p10, p11 = grid[1:, :-1], grid[1:, 1:]
    a = p00 + 0.25 * (p01 - p00)
    b = p10 + 0.25 * (p11 - p10)
    c = 0.5 * ((p00 + 0.75 * (p01 - p00)) + (p10 + 0.75 * (p11 - p10)))
    nrm = jnp.cross(p11 - p00, p01 - p10)  # diagonals
    nrm = nrm / jnp.sqrt(jnp.sum(nrm * nrm, -1, keepdims=True) + 1e-300)
    strip = jnp.repeat(jnp.arange(S), n_chord)
    return Lattice(a.reshape(-1, 3), b.reshape(-1, 3), c.reshape(-1, 3), nrm.reshape(-1, 3), strip, te[:-1], te[1:])


def merge(lattices: Sequence[Lattice]) -> Lattice:
    off, strips = 0, []
    for lat in lattices:
        strips.append(lat.strip + off)
        off += lat.te_a.shape[0]
    cat = lambda i: jnp.concatenate([lat[i] for lat in lattices])  # noqa: E731
    return Lattice(cat(0), cat(1), cat(2), cat(3), jnp.concatenate(strips), cat(5), cat(6))


def _horseshoe(p, a, b, d, eps):
    """Velocity at ``p`` (..., 3) of unit horseshoes with bound legs a -> b and
    trailing legs along the unit vector ``d`` (downstream)."""
    ra, rb = p - a, p - b
    na = jnp.sqrt(jnp.sum(ra * ra, -1) + eps)
    nb = jnp.sqrt(jnp.sum(rb * rb, -1) + eps)
    bound = jnp.cross(ra, rb) * ((1 / na + 1 / nb) / (na * nb + jnp.sum(ra * rb, -1) + eps))[..., None]
    ta = jnp.cross(ra, d) / ((na - ra @ d + eps) * na)[..., None]
    tb = jnp.cross(rb, d) / ((nb - rb @ d + eps) * nb)[..., None]
    return (bound + ta - tb) / (4 * jnp.pi)


def solve(lat: Lattice, alpha, mach: float = 0.0, sref: float = 1.0, cref: float = 1.0, xref=(0.0, 0.0, 0.0)):
    """Lift, induced-drag and pitching-moment coefficients at ``alpha`` [rad].

    ``Cm`` is about ``xref`` (positive nose up), referenced to ``sref * cref``.
    """
    beta = jnp.sqrt(1.0 - jnp.minimum(mach, 0.95) ** 2)
    stretch = jnp.array([1.0 / beta, 1.0, 1.0])  # Goethert: x / beta
    a, b, c = lat.a * stretch, lat.b * stretch, lat.c * stretch
    # normals of the stretched surface: (n_x * beta, n_y, n_z) up to length
    n = lat.n * jnp.array([beta, 1.0, 1.0])
    n = n / jnp.sqrt(jnp.sum(n * n, -1, keepdims=True))
    d = jnp.array([-1.0, 0.0, 0.0])  # trailing legs straight aft
    size = jnp.sqrt(jnp.max(jnp.sum((b - a) ** 2, -1)))
    eps = (1e-7 * size) ** 2
    v = _horseshoe(c[:, None, :], a[None, :, :], b[None, :, :], d, eps)  # (P, P, 3)
    aic = jnp.sum(v * n[:, None, :], -1)
    u = jnp.stack([-jnp.cos(alpha), 0.0, jnp.sin(alpha)])
    gamma = jnp.linalg.solve(aic, -(n @ u))
    # Kutta-Joukowski with the free stream: force per unit (rho U^2)
    f = gamma[:, None] * jnp.cross(u, b - a)
    lift_dir = jnp.stack([jnp.sin(alpha), 0.0, jnp.cos(alpha)])
    cl = 2.0 * jnp.sum(f @ lift_dir) / sref
    mid = 0.5 * (a + b) - jnp.asarray(xref, float) * stretch
    # pitching moment about +y would be nose DOWN for x forward, z up; flip the sign
    m = jnp.cross(mid, f)[:, 1]
    cm = -2.0 * jnp.sum(m) / (sref * cref) * beta  # undo the x stretch of the arm
    # induced drag in the Trefftz plane: strip circulations and their wake traces
    S = lat.te_a.shape[0]
    g = jax.ops.segment_sum(gamma, lat.strip, num_segments=S)
    ya, yb = lat.te_a[:, 1:], lat.te_b[:, 1:]  # (S, 2) wake trace ends in the (y, z) plane
    ym = 0.5 * (ya + yb)
    seg = yb - ya
    nw = jnp.stack([-seg[:, 1], seg[:, 0]], 1)  # normal * length (rotated by +90 deg)

    def line(q, p):  # 2-D vortex of unit strength (about +x) at p, velocity at q
        r = q - p
        r2 = jnp.sum(r * r, -1) + eps
        return jnp.stack([-r[..., 1], r[..., 0]], -1) / (2 * jnp.pi * r2[..., None])

    # strip j sheds +g_j at its a-end and -g_j at its b-end (legs go downstream along -x)
    w = line(ym[:, None, :], ya[None, :, :]) - line(ym[:, None, :], yb[None, :, :])
    wn = jnp.sum(w * nw[:, None, :], -1) @ g
    cdi = jnp.sum(g * wn) / sref
    # Forces of the stretched incompressible problem referenced to the true area are already the
    # compressible coefficients (CL' = beta CL on S' = S / beta).
    return dict(CL=cl, CDi=cdi, Cm=cm, gamma=gamma)


def polar(lat: Lattice, mach: float, sref: float, cref: float, xref, alpha1: float = 0.05):
    """Linear aerodynamics from two angles of attack: ``CL0``, ``CLa`` [1/rad],
    ``Cm0``, ``Cma`` and the neutral point ``x_np`` (body x, nose positive)."""
    r0 = solve(lat, 0.0, mach, sref, cref, xref)
    r1 = solve(lat, alpha1, mach, sref, cref, xref)
    cla = (r1["CL"] - r0["CL"]) / alpha1
    cma = (r1["Cm"] - r0["Cm"]) / alpha1
    x_np = jnp.asarray(xref, float)[0] + cref * cma / cla  # Cm_a < 0 puts the neutral point aft (smaller x)
    return dict(CL0=r0["CL"], CLa=cla, Cm0=r0["Cm"], Cma=cma, x_np=x_np)


def planform(le, te):
    """Projected area, span, mean aerodynamic chord and its leading-edge x of one surface."""
    le, te = jnp.asarray(le), jnp.asarray(te)
    chord = le[:, 0] - te[:, 0]
    dy = jnp.sqrt(jnp.sum((le[1:, 1:] - le[:-1, 1:]) ** 2, -1))
    c0, c1 = chord[:-1], chord[1:]
    area = jnp.sum(0.5 * (c0 + c1) * dy)
    mac = jnp.sum((c0**2 + c0 * c1 + c1**2) / 3.0 * dy) / area
    x0, x1 = le[:-1, 0], le[1:, 0]
    x_le = jnp.sum((x0 * (2 * c0 + c1) + x1 * (c0 + 2 * c1)) / 6.0 * dy) / area
    span = jnp.sum(dy)
    return dict(area=area, span=span, mac=mac, x_le_mac=x_le)
