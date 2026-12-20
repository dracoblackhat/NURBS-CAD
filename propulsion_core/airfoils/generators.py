"""Differentiable parametric blade-section generators (pure JAX, float64).

Every generator is a ``NamedTuple`` of plain numbers, so it is a JAX pytree:
it can be passed through ``jax.jit``, ``jax.grad`` and ``jax.jacfwd`` whole.

    g = DCAGenerator(kappa1=55.0, kappa2=40.0, tc=0.05)
    upper, lower = g.coordinates(121)                  # (n, 2) each, nose -> tail
    jac = jax.jacfwd(lambda g: g.coordinates(121)[0])(g)

Conventions
-----------
* Angles in degrees, measured from the axial direction x; y is tangential.
  ``kappa1`` / ``kappa2`` are the blade (metal) angles at inlet and outlet in
  the package frame (compressor rotors positive, stators and turbine rotors
  mirrored). Lengths are in the unit of ``chord``.
* ``coordinates(n)`` returns ``(upper, lower)``. Both run from the nose point
  to the tail point and share those two points exactly, so the outline
  ``upper + reversed(lower)`` is closed and watertight. ``upper`` is the side
  to the left of the camber line walked nose to tail: the suction side when
  ``kappa1 > kappa2``, the pressure side otherwise.
* The nose point is at the origin.
* The leading edge is a circle (DCA, MCA, turbine), a circle or ellipse in the
  thickness law (CDA) or the native round nose of the 65-series form; the
  trailing edge always has a finite radius ``r_te``.

Generators
----------
NACA65Generator          65-series thickness on the a = 1.0 mean line; Lieblein rules
CDAGenerator             Bernstein suction/pressure sides on a front-loaded Bezier camber line
DCAGenerator             exact circular-arc surfaces tangent to the edge circles
MCAGenerator             two circular arcs per surface (NASA / OpenMCAD blade-element angles)
TurbineCascadeGenerator  11-parameter Pritchard-style turbine profile with throat matching
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .sections import _X65, _Y65, NACA65_LE_RADIUS

jax.config.update("jax_enable_x64", True)

RAD = math.pi / 180.0


# ------------------------------------------------------------------ helpers
def _dir(a):
    """Unit vector at heading ``a`` [rad] from the axial direction."""
    return jnp.stack([jnp.cos(a), jnp.sin(a)], -1)


def _nrm(a):
    """Left normal of the heading ``a`` [rad]."""
    return jnp.stack([-jnp.sin(a), jnp.cos(a)], -1)


def _left(v):
    return jnp.stack([-v[..., 1], v[..., 0]], -1)


def _unit(v):
    return v / jnp.sqrt(jnp.sum(v * v, -1, keepdims=True))


def _ssqrt(x):
    """sqrt with a zero (not infinite) gradient at and below zero."""
    ok = x > 1e-300
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)


def _cos_space(n: int) -> np.ndarray:
    """Cosine spacing on [0, 1] (clustered at both edges); static."""
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / (n - 1)))


def _sinc(x):
    return jnp.sinc(x / jnp.pi)


def _arc_pts(a, b, q, t):
    """Points of the circular arc from ``a`` to ``b`` with signed curvature ``q``.

    ``q > 0`` turns clockwise (bulges to the left of a -> b). Written with the
    sagitta so that it stays exact and differentiable through ``q = 0``."""
    d = b - a
    ln = jnp.sqrt(jnp.sum(d * d))
    m = _left(d) / ln
    h = q * ln
    w = h * ln * t * (1.0 - t) / (jnp.sqrt(1.0 - (h * (t - 0.5)) ** 2) + jnp.sqrt(1.0 - 0.25 * h * h))
    return a + t[:, None] * d + w[:, None] * m


def _edge_arc(e, r, heading, a0, a1, n):
    """``n`` points on the edge circle (centre ``e``, radius ``r``) between the
    local angles ``a0`` and ``a1``, measured from the camber heading."""
    a = a0 + (a1 - a0) * jnp.linspace(0.0, 1.0, n)
    return e + r * (jnp.cos(a)[:, None] * _dir(heading) + jnp.sin(a)[:, None] * _nrm(heading))


def _local_angle(t, e, heading):
    v = t - e
    return jnp.arctan2(jnp.sum(v * _nrm(heading)), jnp.sum(v * _dir(heading)))


def _side(e1, r1, h1, e2, r2, h2, t1, t2, body, n_edge, upper: bool):
    """Nose arc + body + tail arc for one side. ``body`` runs from the tangent
    point ``t1`` on the leading-edge circle to ``t2`` on the trailing-edge circle."""
    a1 = _local_angle(t1, e1, h1)
    a2 = _local_angle(t2, e2, h2)
    start = jnp.pi if upper else -jnp.pi
    le = _edge_arc(e1, r1, h1, start, a1, n_edge)
    te = _edge_arc(e2, r2, h2, a2, 0.0, n_edge)
    return jnp.concatenate([le[:-1], body, te[1:]], 0)


def _finish(upper, lower, origin):
    """Shift the nose to the origin and make the shared end points identical."""
    upper = upper - origin
    lower = lower - origin
    lower = lower.at[0].set(upper[0]).at[-1].set(upper[-1])
    return upper, lower


def _bernstein(n: int, u) -> jnp.ndarray:
    """Bernstein basis of degree ``n`` at ``u``: shape (len(u), n + 1)."""
    k = np.arange(n + 1)
    c = np.array([math.comb(n, int(i)) for i in k], float)
    u = jnp.asarray(u)[:, None]
    return c * u ** k * (1.0 - u) ** (n - k)


def _bezier3(p0, p1, p2, p3, u):
    u = u[:, None]
    return ((1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3)


def _bezier3_d(p0, p1, p2, p3, u):
    u = u[:, None]
    return 3 * ((1 - u) ** 2 * (p1 - p0) + 2 * (1 - u) * u * (p2 - p1) + u ** 2 * (p3 - p2))


def _handle(dist, turning, tension=1.0):
    """Bezier handle length that reproduces a circular arc of this turning."""
    q = jnp.clip(jnp.abs(turning), 0.0, 3.0) / 4.0
    return tension * dist / (3.0 * jnp.cos(q) ** 2)


# ------------------------------------------------- Lieblein incidence / deviation
def lieblein(beta1, beta2, solidity, tc=0.10, k_sh=1.0, family: str = "naca65"):
    """Design incidence, deviation and camber from flow angles (degrees).

    Lieblein's low-speed cascade correlations (NASA SP-36, ch. VI) in Aungier's
    curve-fit form. ``beta1``/``beta2`` are the inlet and outlet flow angles in
    the package frame (signed); the result is signed the same way.
    ``k_sh``: shape factor, 1.0 for the 65-series, 0.7 for double circular arc.

    Returns a dict of JAX scalars: incidence, deviation, camber, kappa1, kappa2
    (blade angles), i0, d0, n, m."""
    beta1 = jnp.asarray(beta1, float)
    beta2 = jnp.asarray(beta2, float)
    sg = jnp.where(beta1 - beta2 >= 0, 1.0, -1.0)
    b1 = jnp.clip(jnp.abs(beta1), 0.0, 70.0)
    turn = sg * (beta1 - beta2)
    s = jnp.asarray(solidity, float)
    tc = jnp.asarray(tc, float)
    b1s = jnp.maximum(b1, 1e-9)                                       # keeps the power laws differentiable
    # zero-camber incidence of the 10 % thick 65-series and its slope with camber
    p = 0.914 + s ** 3 / 160.0
    i0_10 = b1s ** p / (5.0 + 46.0 * jnp.exp(-2.3 * s)) - 0.1 * s ** 3 * jnp.exp((b1 - 70.0) / 4.0)
    n = 0.025 * s - 0.06 - (b1s / 90.0) ** (1.0 + 1.2 * s) / (1.5 + 0.43 * s)
    k_ti = (10.0 * tc) ** (0.28 / (0.1 + tc ** 0.3))
    i0 = k_sh * k_ti * i0_10
    # zero-camber deviation and its slope
    d0_10 = 0.01 * s * b1 + (0.74 * s ** 1.9 + 3.0 * s) * (b1s / 90.0) ** (1.67 + 1.09 * s)
    x = b1 / 100.0
    m1 = (0.249 + 0.074 * x - 0.132 * x ** 2 + 0.316 * x ** 3) if family == "dca" \
        else (0.17 - 0.0333 * x + 0.333 * x ** 2)
    b = 0.9625 - 0.17 * x - 0.85 * x ** 3
    m = m1 / s ** b
    k_td = 6.25 * tc + 37.5 * tc ** 2
    d0 = k_sh * k_td * d0_10
    camber = jnp.maximum((turn - i0 + d0) / (1.0 - m + n), 0.0)
    inc = i0 + n * camber
    dev = d0 + m * camber
    k1 = beta1 - sg * inc
    k2 = beta2 - sg * dev
    return dict(incidence=sg * inc, deviation=sg * dev, camber=sg * camber, kappa1=k1, kappa2=k2,
                i0=i0, d0=d0, n=n, m=m)


# ================================================================ NACA 65
def _naca65_table(x: np.ndarray) -> np.ndarray:
    """65-010 half thickness at the static stations ``x`` (fractions of chord)."""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.sqrt(_X65), _Y65)(np.sqrt(np.clip(x, 0.0, 1.0)))


class NACA65Generator(NamedTuple):
    """NACA 65-series compressor blade or stator section.

    65-010 basic thickness form scaled to ``tc`` on the a = 1.0 mean line. The
    mean line's design lift coefficient follows from the camber angle through
    the equivalent circular arc, ``tan(camber / 4) = 0.1103 Cl0``; the blade
    angles ``kappa1``/``kappa2`` are those of that arc and the stagger is their
    mean. ``from_flow`` sets them from flow angles with Lieblein's rules.
    The cusped 65-series tail is opened to a round edge of radius ``r_te``."""
    kappa1: Any = 45.0
    kappa2: Any = 25.0
    tc: Any = 0.10
    chord: Any = 1.0
    r_te: Any = 0.008                 # trailing-edge radius / chord

    family = "naca65"

    @classmethod
    def from_flow(cls, beta1, beta2, solidity=1.0, tc=0.10, chord=1.0, r_te=0.008):
        """Blade angles from flow angles with Lieblein's design incidence and deviation."""
        d = lieblein(beta1, beta2, solidity, tc, 1.0, "naca65")
        return cls(d["kappa1"], d["kappa2"], tc, chord, r_te)

    @property
    def cl0(self):
        """Isolated-aerofoil design lift coefficient of the mean line."""
        return jnp.tan((self.kappa1 - self.kappa2) * RAD / 4.0) / 0.1103

    def _thickness(self, x: np.ndarray):
        y65 = jnp.asarray(_naca65_table(x))
        xj = jnp.asarray(x)
        k = (0.5 * self.tc - 0.4 * self.r_te) / 0.04996
        for _ in range(2):                                    # hit tc exactly on this grid
            i = jax.lax.stop_gradient(jnp.argmax(k * y65 + self.r_te * xj))
            k = (0.5 * self.tc - self.r_te * xj[i]) / y65[i]
        body = k * y65 + self.r_te * xj
        d = (1.0 - xj) / jnp.maximum(self.r_te, 1e-12)        # distance from the tail in edge radii
        g = jnp.where(d < 1.0, _ssqrt(1.0 - (1.0 - d) ** 2), 1.0)
        return body * g, k

    def coordinates(self, n: int = 121):
        x = _cos_space(n)
        yt, _ = self._thickness(x)
        xj = jnp.asarray(x)
        cl = self.cl0
        xl = jax.scipy.special.xlogy
        yc = -cl / (4.0 * jnp.pi) * (xl(1.0 - xj, 1.0 - xj) + xl(xj, xj))
        xs = jnp.clip(xj, 0.005, 0.995)                       # the a = 1.0 slope is singular at the ends
        phi = jnp.arctan(cl / (4.0 * jnp.pi) * jnp.log((1.0 - xs) / xs))
        st = 0.5 * (self.kappa1 + self.kappa2) * RAD
        ex, ey = _dir(st), _nrm(st)
        def to(xx, yy):
            return self.chord * (xx[:, None] * ex + yy[:, None] * ey)
        upper = to(xj - yt * jnp.sin(phi), yc + yt * jnp.cos(phi))
        lower = to(xj + yt * jnp.sin(phi), yc - yt * jnp.cos(phi))
        return _finish(upper, lower, upper[0])

    def info(self):
        k = (0.5 * self.tc - 0.4 * self.r_te) / 0.04996
        return dict(family="naca65", chord=self.chord, stagger=0.5 * (self.kappa1 + self.kappa2),
                    camber=self.kappa1 - self.kappa2, cl0=self.cl0, r_le=NACA65_LE_RADIUS * k * k * self.chord,
                    r_te=self.r_te * self.chord, le_shape="65-series nose")


# ==================================================================== CDA
class CDAGenerator(NamedTuple):
    """Controlled-diffusion aerofoil.

    The camber line is a cubic Bezier leaving at ``kappa1`` and arriving at
    ``kappa2``; ``front_loading`` > 0.5 puts more of the turning in the front
    part, which places the suction peak forward and leaves a long, steadily
    decelerating rear suction surface. The suction and pressure sides are
    offsets from it with *independent* Bernstein polynomials:

        t_side(u) = sqrt(u (1 - u)) * sum_i A_side[i] B_i(u)

    The square-root class function gives a round nose and a round tail; the
    first and last coefficients are fixed by ``r_le`` and ``r_te`` (the nose is
    an ellipse-like arc with that radius of curvature), and ``suction`` /
    ``pressure`` hold the interior coefficients (in chord units). Use
    ``design`` for coefficients from a thickness ratio and its position."""
    kappa1: Any = 45.0
    kappa2: Any = 15.0
    suction: Any = (0.035, 0.040, 0.030, 0.022, 0.016)
    pressure: Any = (0.035, 0.040, 0.030, 0.022, 0.016)
    chord: Any = 1.0
    r_le: Any = 0.012                 # / chord
    r_te: Any = 0.006                 # / chord
    front_loading: Any = 0.62
    stagger: Any = None               # None: follows the loading

    family = "cda"

    @classmethod
    def design(cls, kappa1, kappa2, tc=0.07, x_tmax=0.36, chord=1.0, r_le=None, r_te=0.006,
               front_loading=0.62, order: int = 6, suction_share=0.5, n: int = 161):
        """Coefficients for a maximum thickness ``tc`` near ``x_tmax``.

        ``suction_share``: part of the thickness laid on the suction side
        (0.5 = symmetric about the camber line)."""
        r_le = 0.9 * tc * tc if r_le is None else r_le
        g0 = cls(kappa1, kappa2, jnp.zeros(order - 1), jnp.zeros(order - 1), chord, r_le, r_te, front_loading)
        u = jnp.asarray(_cos_space(n))
        bern = _bernstein(order, u)
        cls_f = jnp.sqrt(u * (1 - u))
        a0, an = g0._edge_coefficients()
        edge = cls_f * (bern[:, 0] * a0 + bern[:, -1] * an)                 # per unit chord
        um, vm = 1.0 - 2.0 * x_tmax, 2.0 * x_tmax * (1.0 - x_tmax)
        lam = um / (2.0 * vm - um * um)
        xi = jnp.arange(1, order) / order
        w = 1.0 + lam * (1.0 - 2.0 * xi)
        inner = cls_f * (bern[:, 1:-1] @ w)
        k = 0.5 * tc / jnp.max(inner)
        for _ in range(3):
            i = jax.lax.stop_gradient(jnp.argmax(edge + k * inner))
            k = (0.5 * tc - edge[i]) / inner[i]
        coef = k * w
        return cls(kappa1, kappa2, 2.0 * suction_share * coef, 2.0 * (1.0 - suction_share) * coef, chord,
                   r_le, r_te, front_loading)

    @classmethod
    def from_flow(cls, beta1, beta2, solidity=1.2, tc=0.07, **kw):
        """Blade angles from flow angles (Lieblein rules, 65-series shape factor)."""
        d = lieblein(beta1, beta2, solidity, tc, 1.0, "naca65")
        return cls.design(d["kappa1"], d["kappa2"], tc, **kw)

    # camber line
    def _stagger(self):
        if self.stagger is not None:
            return self.stagger * RAD
        return ((1.0 - self.front_loading) * self.kappa1 + self.front_loading * self.kappa2) * RAD

    def _camber_poles(self):
        k1, k2 = self.kappa1 * RAD, self.kappa2 * RAD
        p0 = jnp.zeros(2)
        p3 = self.chord * _dir(self._stagger())
        h = _handle(self.chord, k1 - k2)
        p1 = p0 + 2.0 * (1.0 - self.front_loading) * h * _dir(k1)
        p2 = p3 - 2.0 * self.front_loading * h * _dir(k2)
        return p0, p1, p2, p3

    def _edge_coefficients(self):
        """First and last Bernstein coefficients (per unit chord) from the edge radii."""
        p0, p1, p2, p3 = self._camber_poles()
        s0 = 3.0 * jnp.sqrt(jnp.sum((p1 - p0) ** 2)) / self.chord          # |dB/du| at the nose
        s1 = 3.0 * jnp.sqrt(jnp.sum((p3 - p2) ** 2)) / self.chord
        return jnp.sqrt(2.0 * self.r_le * s0), jnp.sqrt(2.0 * self.r_te * s1)

    def coordinates(self, n: int = 121):
        u = jnp.asarray(_cos_space(n))
        poles = self._camber_poles()
        c = _bezier3(*poles, u)
        nrm = _left(_unit(_bezier3_d(*poles, u)))
        a0, an = self._edge_coefficients()
        su = jnp.concatenate([a0[None], jnp.asarray(self.suction, float), an[None]])
        pr = jnp.concatenate([a0[None], jnp.asarray(self.pressure, float), an[None]])
        cls_f = _ssqrt(u * (1.0 - u))
        tu = self.chord * cls_f * (_bernstein(su.shape[0] - 1, u) @ su)
        tl = self.chord * cls_f * (_bernstein(pr.shape[0] - 1, u) @ pr)
        return _finish(c + tu[:, None] * nrm, c - tl[:, None] * nrm, c[0])

    def info(self):
        return dict(family="cda", chord=self.chord, stagger=self._stagger() / RAD, camber=self.kappa1 - self.kappa2,
                    r_le=self.r_le * self.chord, r_te=self.r_te * self.chord, le_shape="ellipse-like (class function)")


# ==================================================================== DCA
def _dca_surface(d, r1, r2, py, sigma):
    """Circle through (0, py) tangent to the edge circles at (-d, 0) and (d, 0).

    ``sigma`` = +1: the edge circles lie on the inner (lower) side of the arc.
    The circle is ``q/2 |X|^2 - n.X + k = 0``; returns curvature ``q`` (positive
    when the centre is below), ``n`` and ``k``. Closed form, valid through
    ``q = 0`` (a straight surface)."""
    a0 = -sigma * (r1 - r2) / (2.0 * d)
    a1 = (r1 * r1 - r2 * r2) / (4.0 * d)
    k0 = -sigma * (r1 + r2) / 2.0
    k1 = (r1 * r1 + r2 * r2) / 4.0 - d * d / 2.0
    u = py * py / 2.0 - k1
    aa = u * u + a1 * a1 * py * py
    bb = -2.0 * k0 * u + 2.0 * a0 * a1 * py * py
    gg = u * u * (1.0 - a0 * a0) - 2.0 * k0 * u * a0 * a1 - a1 * a1 * k0 * k0 + a1 * a1 * py * py
    q = (-0.5 * bb + py * jnp.sqrt(gg)) / aa
    nx = a0 + a1 * q
    k = k0 + k1 * q
    ny = -jnp.sqrt(1.0 + 2.0 * q * k - nx * nx)
    return q, jnp.stack([nx, ny]), k


class DCAGenerator(NamedTuple):
    """Double-circular-arc section (transonic fans and rotors, about M 0.8 to 1.15).

    The camber line and both surfaces are exact circular arcs. Each surface
    passes through the maximum-thickness point at mid chord and is tangent to
    the leading- and trailing-edge circles, so the outline is tangent-continuous
    everywhere and the edges are true circles of radius ``r_le`` and ``r_te``."""
    kappa1: Any = 55.0
    kappa2: Any = 40.0
    tc: Any = 0.05
    chord: Any = 1.0
    r_le: Any = 0.004                 # / chord
    r_te: Any = 0.004                 # / chord

    family = "dca"

    @classmethod
    def from_flow(cls, beta1, beta2, solidity=1.3, tc=0.05, chord=1.0, r_le=0.004, r_te=0.004):
        """Blade angles from flow angles (Lieblein rules, DCA shape factor 0.7)."""
        d = lieblein(beta1, beta2, solidity, tc, 0.7, "dca")
        return cls(d["kappa1"], d["kappa2"], tc, chord, r_le, r_te)

    def _arcs(self):
        """Chord-frame construction: edge centres, tangent points, curvatures."""
        c = self.chord
        r1, r2 = self.r_le * c, self.r_te * c
        d = 0.5 * (c - r1 - r2)
        th = (self.kappa1 - self.kappa2) * RAD
        h = d * jnp.tan(th / 4.0)
        e1 = jnp.stack([-d, 0.0 * d])
        e2 = jnp.stack([d, 0.0 * d])
        out = []
        for sigma in (1.0, -1.0):
            q, nv, _ = _dca_surface(d, r1, r2, h + sigma * 0.5 * self.tc * c, sigma)
            t1 = e1 + sigma * r1 * _unit(q * e1 - nv)
            t2 = e2 + sigma * r2 * _unit(q * e2 - nv)
            out.append((q, t1, t2))
        return e1, e2, r1, r2, th, out

    def coordinates(self, n: int = 121):
        ne = max(n // 8, 5)
        nb = n - 2 * ne + 2
        e1, e2, r1, r2, th, arcs = self._arcs()
        t = jnp.asarray(_cos_space(nb))
        sides = []
        for (q, t1, t2), up in zip(arcs, (True, False)):
            sides.append(_side(e1, r1, 0.5 * th, e2, r2, -0.5 * th, t1, t2, _arc_pts(t1, t2, q, t), ne, up))
        st = 0.5 * (self.kappa1 + self.kappa2) * RAD
        rot = jnp.stack([_dir(st), _nrm(st)], 0)                         # rows: chord-frame axes
        upper, lower = sides[0] @ rot, sides[1] @ rot
        return _finish(upper, lower, upper[0])

    def info(self):
        _, _, r1, r2, _, arcs = self._arcs()
        return dict(family="dca", chord=self.chord, stagger=0.5 * (self.kappa1 + self.kappa2),
                    camber=self.kappa1 - self.kappa2, r_le=r1, r_te=r2, le_shape="circle",
                    upper_radius=1.0 / arcs[0][0], lower_radius=1.0 / arcs[1][0])


# ==================================================================== MCA
class MCAGenerator(NamedTuple):
    """Multiple-circular-arc section (NASA / OpenMCAD blade-element parameters).

    The centre line is two circular arcs: an entrance arc turning from
    ``kappa1`` to ``kappa_t`` over the front ``transition`` fraction of its
    length, and a rear arc from ``kappa_t`` to ``kappa2``. ``kappa_t > kappa1``
    gives the negative front camber (pre-compression) used at high-Mach tips.
    Each surface is also two exact circular arcs: the front one is tangent to
    the leading-edge circle, the rear one to the trailing-edge circle, and they
    meet tangentially at the transition point. Thickness there follows a
    circular-arc thickness law with maximum ``tc`` at ``x_tmax``; when
    ``x_tmax == transition`` the maximum thickness is exactly ``tc`` (the
    derivative with respect to those two is one-sided at that point).

    These are the NASA blade-element quantities KIC, KTC, KOC, TM/C, TI, TO
    (edge radius = half the edge thickness), see ``from_table_station``."""
    kappa1: Any = 60.0
    kappa_t: Any = 57.0
    kappa2: Any = 45.0
    tc: Any = 0.045
    chord: Any = 1.0
    transition: Any = 0.5             # fraction of the centre-line length
    x_tmax: Any = 0.5
    r_le: Any = 0.003                 # / chord
    r_te: Any = 0.003                 # / chord

    family = "mca"

    @classmethod
    def from_table_station(cls, station: dict, transition=0.5, x_tmax=None):
        """From one section of ``catalogue.table_sections`` (angles in degrees, SI lengths)."""
        k1, k2 = station["kappa_in"], station["kappa_out"]
        kt = station.get("kappa_tc")
        if kt is None or not np.isfinite(kt):
            fc = station.get("params", {}).get("front_camber")
            kt = k1 - fc * (k1 - k2) if fc is not None else k1 + transition * (k2 - k1)
        return cls(k1, kt, k2, station["tc"], station.get("chord", 1.0), transition,
                   transition if x_tmax is None else x_tmax,
                   station.get("le_radius_over_chord", 0.003), station.get("te_radius_over_chord", 0.003))

    def _build(self):
        c = self.chord
        r1, r2 = self.r_le * c, self.r_te * c
        k1, kt, k2 = self.kappa1 * RAD, self.kappa_t * RAD, self.kappa2 * RAD
        f = self.transition
        d1, d2 = kt - k1, k2 - kt
        v1 = f * _sinc(0.5 * d1) * _dir(k1 + 0.5 * d1)                   # per unit centre-line length
        v2 = (1.0 - f) * _sinc(0.5 * d2) * _dir(kt + 0.5 * d2)
        length = (c - r1 - r2) / jnp.sqrt(jnp.sum((v1 + v2) ** 2))       # centre-line length E1 -> E2
        e1 = jnp.zeros(2)
        jc = length * v1
        e2 = length * (v1 + v2)
        tm = self.tc * c
        sm = self.x_tmax
        tj = jnp.where(f <= sm, tm - (tm - 2 * r1) * ((sm - f) / sm) ** 2,
                       tm - (tm - 2 * r2) * ((f - sm) / (1 - sm)) ** 2)
        dt = jnp.where(f <= sm, 2 * (tm - 2 * r1) * (sm - f) / sm ** 2,
                       -2 * (tm - 2 * r2) * (f - sm) / (1 - sm) ** 2)
        wedge = jnp.arctan(0.5 * dt / length)
        sides = []
        for sigma in (1.0, -1.0):
            hd = kt + sigma * wedge
            j = jc + sigma * 0.5 * tj * _nrm(kt)
            nj = -_nrm(hd)
            seg = []
            for e, r in ((e1, r1), (e2, r2)):
                v = e - j
                q = 2.0 * (jnp.sum(nj * v) - sigma * r) / (jnp.sum(v * v) - r * r)
                seg.append((q, e + sigma * r * _unit(q * v - nj)))
            sides.append((j, seg))
        return e1, e2, r1, r2, k1, k2, sides, length

    def coordinates(self, n: int = 121):
        ne = max(n // 8, 5)
        nf = (n - 2 * ne + 3) // 2
        nr = n - 2 * ne + 3 - nf
        e1, e2, r1, r2, k1, k2, sides, _ = self._build()
        tf, tr = jnp.asarray(_cos_space(nf)), jnp.asarray(_cos_space(nr))
        out = []
        for (j, ((qf, t1), (qr, t2))), up in zip(sides, (True, False)):
            body = jnp.concatenate([_arc_pts(t1, j, qf, tf)[:-1], _arc_pts(j, t2, qr, tr)], 0)
            out.append(_side(e1, r1, k1, e2, r2, k2, t1, t2, body, ne, up))
        return _finish(out[0], out[1], out[0][0])

    def info(self):
        e1, e2, r1, r2, _, _, sides, length = self._build()
        ch = e2 - e1
        return dict(family="mca", chord=self.chord, stagger=jnp.arctan2(ch[1], ch[0]) / RAD,
                    camber=self.kappa1 - self.kappa2, front_camber=self.kappa1 - self.kappa_t,
                    r_le=r1, r_te=r2, le_shape="circle", centre_line_length=length,
                    upper_curvatures=jnp.stack([sides[0][1][0][0], sides[0][1][1][0]]),
                    lower_curvatures=jnp.stack([sides[1][1][0][0], sides[1][1][1][0]]))


# ================================================================ turbine
class TurbineCascadeGenerator(NamedTuple):
    """Pritchard-style 11-parameter turbine blade or vane.

    The eleven parameters are Pritchard's: ``radius`` and ``n_blades`` (pitch =
    2 pi radius / n_blades), ``axial_chord``, ``tangential_chord`` (tangential
    distance between the edge-circle centres), ``kappa_in``, the inlet wedge
    half angle ``wedge_in``, ``r_le``, ``kappa_out``, ``r_te``, the uncovered
    (unguided) turning ``unguided_turning`` and the ``throat`` opening.

    Construction: leading- and trailing-edge circles; the suction side from
    the throat point to the trailing edge is a circular arc that turns through
    exactly ``unguided_turning``; the suction front and the whole pressure side
    are cubic Beziers tangent to their neighbours. The throat point is placed
    so that the gap to the next blade's trailing-edge circle is exactly
    ``throat``, and the exit wedge angle follows in closed form from the
    condition that the uncovered arc closes on the trailing-edge circle.

    ``r_le`` and ``r_te`` are absolute lengths here (same unit as the chords).
    ``tension`` (default 1) scales the Bezier handles."""
    radius: Any = 0.30
    n_blades: Any = 60.0
    axial_chord: Any = 0.030
    tangential_chord: Any = 0.020
    kappa_in: Any = 35.0
    wedge_in: Any = 12.0
    r_le: Any = 0.0018
    kappa_out: Any = -62.0
    r_te: Any = 0.0004
    unguided_turning: Any = 8.0
    throat: Any = 0.0130
    tension: Any = 1.0

    family = "turbine"

    @classmethod
    def design(cls, kappa_in, kappa_out, pitch, axial_chord, r_le_over_chord=0.06, r_te_over_chord=0.012,
               wedge_in=None, wedge_out=3.0, unguided_turning=8.0, stagger=None, n_blades=60.0, tension=1.0):
        """Size the eleven parameters from angles, pitch and axial chord.

        The throat is chosen so that the exit wedge half angle is ``wedge_out``
        (for a straight suction back this is the gauging rule
        ``o = s cos(kappa_out) - 2 r_te``). ``r_le_over_chord`` up to 0.09
        covers thick cooled leading edges."""
        k1, k2 = jnp.asarray(kappa_in, float), jnp.asarray(kappa_out, float)
        if stagger is None:
            stagger = jnp.arctan(0.5 * (jnp.tan(k1 * RAD) + jnp.tan(k2 * RAD))) / RAD
        ct = axial_chord * jnp.abs(jnp.tan(stagger * RAD))
        chord = jnp.sqrt(axial_chord ** 2 + ct ** 2)
        r_le, r_te = r_le_over_chord * chord, r_te_over_chord * chord
        if wedge_in is None:
            wedge_in = 8.0 + 80.0 * r_le_over_chord
        o = cls.throat_for_wedge(pitch, k2, r_te, wedge_out, unguided_turning)
        return cls(pitch * n_blades / (2.0 * jnp.pi), n_blades, axial_chord, ct, k1, wedge_in, r_le, k2,
                   r_te, unguided_turning, o, tension)

    @staticmethod
    def throat_for_wedge(pitch, kappa_out, r_te, wedge_out=3.0, unguided_turning=8.0):
        """Throat opening that gives the exit wedge half angle ``wedge_out`` [deg]."""
        z = 0.5 * unguided_turning * RAD
        a = (jnp.abs(kappa_out) + wedge_out) * RAD - z
        return pitch * jnp.cos(a) / jnp.cos(z) - 2.0 * r_te

    @staticmethod
    def throat_for_choked_flow(mass_flow, pt, tt, span, n_blades, gamma=1.3, gas_constant=287.0,
                               discharge=1.0):
        """Throat opening per passage that passes ``mass_flow`` choked (SI units)."""
        g = gamma
        gam = jnp.sqrt(g / gas_constant) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
        area = mass_flow * jnp.sqrt(tt) / (pt * gam * discharge)
        return area / (span * n_blades)

    @property
    def pitch(self):
        return 2.0 * jnp.pi * self.radius / self.n_blades

    def with_throat_area(self, area, span):
        """Same blade with the throat set for a total passage throat area."""
        return self._replace(throat=area / (span * self.n_blades))

    def _build(self):
        m = jnp.where(self.kappa_in >= self.kappa_out, 1.0, -1.0)        # mirror into the canonical sense
        k1, k2 = m * self.kappa_in * RAD, m * self.kappa_out * RAD
        w1, z = self.wedge_in * RAD, self.unguided_turning * RAD
        s, o, r1, r2 = self.pitch, self.throat, self.r_le, self.r_te
        e1 = jnp.stack([r1, 0.0 * r1])
        e2 = jnp.stack([self.axial_chord - r2, -self.tangential_chord + 0.0 * r2])
        # exit wedge: the uncovered arc from the throat point must land on the trailing-edge circle
        cth = jnp.clip((o + 2.0 * r2) * jnp.cos(0.5 * z) / s, -1.0, 1.0)
        h_te = -jnp.arccos(cth) - 0.5 * z                                # suction heading at the trailing edge
        w2 = k2 - h_te
        h_th = h_te + z                                                  # suction heading at the throat
        t3 = e1 + r1 * _nrm(k1 + w1)
        t4 = e1 - r1 * _nrm(k1 - w1)
        t1 = e2 + r2 * _nrm(h_te)
        t5 = e2 - r2 * _nrm(k2 + w2)
        nb = e2 + jnp.stack([0.0 * s, s])                                # next blade's trailing-edge centre
        p2 = nb - (o + r2) * _nrm(h_th)
        return dict(m=m, k1=k1, k2=k2, w1=w1, w2=w2, z=z, e1=e1, e2=e2, r1=r1, r2=r2, t1=t1, p2=p2, t3=t3,
                    t4=t4, t5=t5, h_th=h_th, h_te=h_te, nb=nb)

    def coordinates(self, n: int = 121):
        ne = max(n // 8, 5)
        na = max(n // 6, 5)
        nb = n - 2 * ne - na + 3
        g = self._build()
        u = jnp.linspace(0.0, 1.0, nb)
        ul = jnp.linspace(0.0, 1.0, nb + na - 1)
        # suction side: Bezier to the throat point, then the uncovered arc
        ds = jnp.sqrt(jnp.sum((g["p2"] - g["t3"]) ** 2))
        hs = _handle(ds, g["k1"] + g["w1"] - g["h_th"], self.tension)
        front = _bezier3(g["t3"], g["t3"] + hs * _dir(g["k1"] + g["w1"]), g["p2"] - hs * _dir(g["h_th"]), g["p2"], u)
        d21 = jnp.sqrt(jnp.sum((g["t1"] - g["p2"]) ** 2))
        arc = _arc_pts(g["p2"], g["t1"], 2.0 * jnp.sin(0.5 * g["z"]) / d21, jnp.linspace(0.0, 1.0, na))
        suction = _side(g["e1"], g["r1"], g["k1"], g["e2"], g["r2"], g["k2"], g["t3"], g["t1"],
                        jnp.concatenate([front[:-1], arc], 0), ne, True)
        # pressure side: one Bezier
        dp = jnp.sqrt(jnp.sum((g["t5"] - g["t4"]) ** 2))
        hp = _handle(dp, g["k1"] - g["w1"] - g["k2"] - g["w2"], self.tension)
        body = _bezier3(g["t4"], g["t4"] + hp * _dir(g["k1"] - g["w1"]), g["t5"] - hp * _dir(g["k2"] + g["w2"]),
                        g["t5"], ul)
        pressure = _side(g["e1"], g["r1"], g["k1"], g["e2"], g["r2"], g["k2"], g["t4"], g["t5"], body, ne, False)
        flip = jnp.stack([1.0, g["m"]])
        upper = jnp.where(g["m"] > 0, suction, pressure) * flip
        lower = jnp.where(g["m"] > 0, pressure, suction) * flip
        return _finish(upper, lower, upper[0])

    def info(self):
        g = self._build()
        chord = jnp.sqrt(self.axial_chord ** 2 + self.tangential_chord ** 2)
        return dict(family="turbine", chord=chord, pitch=self.pitch, axial_chord=self.axial_chord,
                    stagger=-g["m"] * jnp.arctan2(self.tangential_chord, self.axial_chord - self.r_le - self.r_te) / RAD,
                    camber=self.kappa_in - self.kappa_out, r_le=self.r_le, r_te=self.r_te, le_shape="circle",
                    r_le_over_chord=self.r_le / chord, throat=self.throat, wedge_out=g["w2"] / RAD,
                    gauging_angle=jnp.arccos(jnp.clip(self.throat / self.pitch, -1.0, 1.0)) / RAD,
                    throat_over_pitch=self.throat / self.pitch,
                    zweifel_pitch_to_chord=self.pitch / self.axial_chord)

    def throat_area(self, span):
        """Total geometric throat area of the row for a blade height ``span``."""
        return self.throat * span * self.n_blades


GENERATORS = {"naca65": NACA65Generator, "cda": CDAGenerator, "dca": DCAGenerator, "mca": MCAGenerator,
              "turbine": TurbineCascadeGenerator}


# ---------------------------------------------------------- shared methods
def outline(upper, lower):
    """Closed outline: upper nose -> tail, then lower tail -> nose (no repeated points)."""
    return jnp.concatenate([upper, lower[-2:0:-1]], 0)


def area(upper, lower):
    p = outline(upper, lower)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * jnp.abs(jnp.sum(x * jnp.roll(y, -1) - jnp.roll(x, -1) * y))


def max_thickness(upper, lower):
    """Largest gap between the sides: for each upper point the nearest lower point."""
    d = jnp.sqrt(jnp.sum((upper[:, None, :] - lower[None, :, :]) ** 2, -1))
    return jnp.max(jnp.min(d, 1))


def fit_circle(points):
    """Least-squares circle through points: (centre, radius)."""
    p = jnp.asarray(points)
    a = jnp.concatenate([2.0 * p, jnp.ones((p.shape[0], 1))], 1)
    sol = jnp.linalg.lstsq(a, jnp.sum(p * p, 1))[0]
    return sol[:2], jnp.sqrt(sol[2] + jnp.sum(sol[:2] ** 2))


def _loop(self, n: int = 121):
    """Closed outline as one (2 n - 2, 2) array."""
    return outline(*self.coordinates(n))


def _properties(self, n: int = 161) -> dict:
    """Parameters and measured properties as plain floats."""
    up, lo = self.coordinates(n)
    out = {k: (v if isinstance(v, str) else np.asarray(v).tolist()) for k, v in self.info().items()}
    out.update(max_thickness=float(max_thickness(up, lo)), area=float(area(up, lo)),
               axial_extent=float(jnp.maximum(jnp.max(up[:, 0]), jnp.max(lo[:, 0]))
                             - jnp.minimum(jnp.min(up[:, 0]), jnp.min(lo[:, 0]))))
    out["tc"] = out["max_thickness"] / float(out["chord"])
    return out


def _to_dict(self) -> dict:
    return {k: (None if v is None else np.asarray(v).tolist()) for k, v in self._asdict().items()}


for _c in GENERATORS.values():
    _c.loop = _loop
    _c.properties = _properties
    _c.to_dict = _to_dict


def generate(family: str, **params):
    """Generator instance by family name."""
    if family not in GENERATORS:
        raise KeyError(f"unknown generator '{family}'; available: {sorted(GENERATORS)}")
    cls = GENERATORS[family]
    bad = set(params) - set(cls._fields)
    if bad:
        raise KeyError(f"{family} has no parameter {sorted(bad)}; it takes {list(cls._fields)}")
    return cls(**params)


def from_section(section: dict, chord: float = 1.0, pitch: float | None = None):
    """Generator for one section dict of ``design.section_for`` / ``design_rows``.

    Uses the section's blade angles, thickness ratio and family parameters.
    ``pitch`` is needed for turbine sections (default chord / solidity)."""
    fam = section["family"]
    k1, k2, tc = float(section["metal_in"]), float(section["metal_out"]), float(section["tc"])
    prm = section.get("params", {})
    if fam == "naca65" or fam == "naca4":
        return NACA65Generator(k1, k2, tc, chord)
    if fam == "cda":
        return CDAGenerator.design(k1, k2, tc, prm.get("x_tmax", 0.36), chord)
    if fam == "dca":
        r = float(np.clip(0.1 * tc, 0.002, 0.01))
        return DCAGenerator(k1, k2, tc, chord, r, r)
    if fam == "mca":
        fc = prm.get("front_camber", 0.25)
        xt = prm.get("x_transition", 0.45)
        r = float(np.clip(0.1 * tc, 0.002, 0.01))
        return MCAGenerator(k1, k1 - fc * (k1 - k2), k2, tc, chord, xt, prm.get("x_tmax", 0.55), r, r)
    if fam == "turbine":
        st = float(section.get("stagger", 0.5 * (k1 + k2)))
        pitch = chord / max(float(section.get("solidity", 1.3)), 1e-6) if pitch is None else pitch
        return TurbineCascadeGenerator.design(k1, k2, pitch, chord * math.cos(st * RAD),
                                              r_le_over_chord=float(np.clip(0.3 * tc, 0.02, 0.09)), stagger=st)
    raise KeyError(f"no generator for family '{fam}'")
