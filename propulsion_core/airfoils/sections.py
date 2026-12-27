"""Parametric 2D blade sections for compressors and turbines.

Families
--------
naca65   NACA 65-series: 65-010 basic thickness on the a = 1.0 mean line.
         Subsonic compressor rows (inlet Mach below about 0.7).
cda      Controlled diffusion aerofoil: front-loaded camber and maximum
         thickness near 35 % chord. High-subsonic / supercritical rows.
dca      Double circular arc: circular-arc camber, both surfaces circular
         arcs. Transonic rows (about 0.95 to 1.2).
mca      Multiple circular arc: two tangent camber arcs with little turning
         in the supersonic front part, maximum thickness aft of mid-chord.
         Supersonic relative inlet Mach (above about 1.2).
turbine  Turbine cascade profile: thick, rounded nose, large turning.
naca4    NACA four-digit thickness on a parabolic arc (the earlier default).

Every family is described by two things on a unit chord: a camber line (as a
slope-angle distribution) and a half-thickness distribution. ``loop`` puts
the thickness on the camber line at right angles to it and closes both ends
with edge circles, so all families give the same closed, smooth point loop
and can be mixed along the span of one lofted blade.

Angles are in degrees. ``camber`` is the turning of the camber line, positive
for a line that is convex towards +y; a negative value mirrors the section.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FAMILIES = ("naca65", "cda", "dca", "mca", "turbine", "naca4")
LABELS = {"naca65": "NACA 65-series", "cda": "Controlled diffusion (CDA)", "dca": "Double circular arc (DCA)",
          "mca": "Multiple circular arc (MCA)", "turbine": "Turbine cascade", "naca4": "NACA four-digit"}

# NACA 65-010 basic thickness form, per cent chord (Abbott and von Doenhoff,
# Theory of Wing Sections; also NACA Report 824)
_X65 = np.array([0, 0.5, 0.75, 1.25, 2.5, 5, 7.5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]) / 100.0
_Y65 = np.array([0, 0.772, 0.932, 1.169, 1.574, 2.177, 2.647, 3.040, 3.666, 4.143, 4.503,
                 4.760, 4.924, 4.996, 4.963, 4.812, 4.530, 4.146, 3.682, 3.156, 2.584,
                 1.987, 1.385, 0.810, 0.306, 0]) / 100.0
NACA65_LE_RADIUS = 0.00687            # of chord, for the 10 % thick form


@dataclass(frozen=True)
class SectionSpec:
    """One blade section. ``params`` are family-specific (see ``DEFAULT_PARAMS``)."""
    family: str = "dca"
    camber: float = 20.0              # camber-line turning [deg], signed
    tc: float = 0.06                  # maximum thickness / chord
    params: tuple = ()                # ((name, value), ...)

    def p(self) -> dict:
        return {**DEFAULT_PARAMS[self.family], **dict(self.params)}


DEFAULT_PARAMS = {
    "naca65": {},
    "cda": dict(x_tmax=0.35, front_loading=1.7),
    "dca": {},
    "mca": dict(x_transition=0.45, front_camber=0.25, x_tmax=0.55),
    "turbine": dict(x_tmax=0.32, front_loading=1.0, le_factor=1.15),
    "naca4": {},
}


# ------------------------------------------------------------- thickness
def _modified_four_digit(x, tc, x_tmax, le_factor=1.0):
    """NACA modified four-digit half thickness (maximum at ``x_tmax``).

    Front: a0 sqrt(x) + a1 x + a2 x^2 + a3 x^3; rear: d0 + d1 (1-x) + d2 (1-x)^2
    + d3 (1-x)^3 (NACA Report 492 / TN 3047 form, for t = 0.2, scaled by tc / 0.2)."""
    T = float(np.clip(x_tmax, 0.2, 0.6))
    d1 = float(np.interp(T, [0.2, 0.3, 0.4, 0.5, 0.6], [0.200, 0.234, 0.315, 0.465, 0.700]))
    d0 = 0.002
    d2 = (0.294 - 2 * (1 - T) * d1) / (1 - T) ** 2
    d3 = (-0.196 + (1 - T) * d1) / (1 - T) ** 3
    a0 = 0.296904 * le_factor
    rho1 = 0.2 * (1 - T) ** 2 / (0.588 - 2 * d1 * (1 - T))
    a1 = 0.3 / T - 15 * a0 / (8 * math.sqrt(T)) - T / (10 * rho1)
    a2 = -0.3 / T ** 2 + 5 * a0 / (4 * T ** 1.5) + 1 / (5 * rho1)
    a3 = 0.1 / T ** 3 - 0.375 * a0 / T ** 2.5 - 1 / (10 * rho1 * T)
    x = np.asarray(x, float)
    front = a0 * np.sqrt(np.maximum(x, 0)) + a1 * x + a2 * x ** 2 + a3 * x ** 3
    q = 1 - x
    rear = d0 + d1 * q + d2 * q ** 2 + d3 * q ** 3
    return np.where(x <= T, front, rear) * tc / 0.2


def half_thickness(family: str, x, tc: float, params: dict | None = None):
    """Half thickness / chord at chordwise position(s) x in [0, 1] (no edge circles)."""
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    x = np.asarray(x, float)
    if family == "naca65":
        from scipy.interpolate import PchipInterpolator
        f = PchipInterpolator(np.sqrt(_X65), _Y65)          # smooth through the nose in sqrt(x)
        return f(np.sqrt(np.clip(x, 0, 1))) * tc / 0.10
    if family == "naca4":
        return 5 * tc * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    if family in ("cda", "turbine"):
        return _modified_four_digit(x, tc, p["x_tmax"], p.get("le_factor", 1.0))
    if family == "dca":
        return 0.5 * tc * (1 - (2 * x - 1) ** 2)
    if family == "mca":
        xm = p["x_tmax"]
        return 0.5 * tc * np.where(x <= xm, 1 - ((xm - x) / xm) ** 2, 1 - ((x - xm) / (1 - xm)) ** 2)
    raise ValueError(f"unknown airfoil family '{family}'; choose from {FAMILIES}")


def le_radius(family: str, tc: float, params: dict | None = None) -> float:
    """Leading-edge radius / chord of the family's thickness form."""
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    if family == "naca65":
        return NACA65_LE_RADIUS * (tc / 0.10) ** 2
    if family == "naca4":
        return 1.1019 * tc ** 2
    if family in ("cda", "turbine"):
        return 1.1019 * (tc * p.get("le_factor", 1.0)) ** 2
    return 0.0                                              # arc families: sharp, closed by the edge circle


# ---------------------------------------------------------------- camber
def _slope_angle(family: str, x, camber: float, p: dict):
    """Camber-line slope angle [rad] before the chord line is levelled; x in [0, 1]."""
    th = math.radians(camber)
    x = np.asarray(x, float)
    if family == "naca65":
        # a = 1.0 mean line, dy/dx = cl0 / (4 pi) ln((1 - x) / x); cl0 from the
        # turning between the 0.5 % and 99.5 % chord points
        e = 0.005
        xx = np.clip(x, e, 1 - e)
        k = math.tan(th / 2) / math.log((1 - e) / e) if abs(th) > 1e-9 else 0.0
        return np.arctan(k * np.log((1 - xx) / xx))
    if family in ("dca", "naca4"):
        if family == "naca4":                               # parabolic arc
            return np.arctan(math.tan(th / 2) * (1 - 2 * x))
        return np.arcsin(np.clip(math.sin(th / 2) * (1 - 2 * x), -1, 1))     # circular arc
    if family == "mca":
        xt, f = p["x_transition"], p["front_camber"]
        return th * np.where(x <= xt, 0.5 - f * x / xt, 0.5 - f - (1 - f) * (x - xt) / (1 - xt))
    if family in ("cda", "turbine"):
        return th * (0.5 - (1 - (1 - x) ** p["front_loading"]))   # turning concentrated at the front
    raise ValueError(f"unknown airfoil family '{family}'; choose from {FAMILIES}")


def camber_line(family: str, camber: float, params: dict | None = None, n: int = 401):
    """(x, y, angle[rad]) of the camber line on a unit chord from (0, 0) to (1, 0),
    at n points equally spaced along the line."""
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    t = np.linspace(0.0, 1.0, n)
    ang = _slope_angle(family, t, abs(camber), p)
    # integrate along the line, then level and scale the chord
    dx, dy = np.cos(ang), np.sin(ang)
    x = np.r_[0.0, np.cumsum(0.5 * (dx[1:] + dx[:-1]) * np.diff(t))]
    y = np.r_[0.0, np.cumsum(0.5 * (dy[1:] + dy[:-1]) * np.diff(t))]
    rot = -math.atan2(y[-1], x[-1])
    c, s = math.cos(rot), math.sin(rot)
    L = math.hypot(x[-1], y[-1])
    x, y = (c * x - s * y) / L, (s * x + c * y) / L
    sign = -1.0 if camber < 0 else 1.0
    return x, sign * y, sign * (ang + rot)


_T_EDGE = np.linspace(0.0, 1.0, 129)
_W_EDGE = np.full(129, 1.0 / 128)                            # trapezium weights
_W_EDGE[[0, -1]] *= 0.5


def edge_angles(family: str, camber: float, params: dict | None = None) -> tuple[float, float]:
    """Camber-line angles to the chord at the leading and trailing edge [deg].
    Their difference is the camber; stagger = inlet metal angle - leading-edge angle."""
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    t = _T_EDGE                                              # coarse line: only the chord direction is needed
    ang = _slope_angle(family, t, abs(camber), p)
    rot = -math.atan2(float(np.sin(ang) @ _W_EDGE), float(np.cos(ang) @ _W_EDGE))
    sign = -1.0 if camber < 0 else 1.0
    return sign * math.degrees(ang[0] + rot), sign * math.degrees(ang[-1] + rot)


# ------------------------------------------------------------------ loop
def loop(family: str, camber: float, tc: float, params: dict | None = None, n: int = 21,
         te_radius: float | None = None, le_radius_min: float = 0.0, edge_ratio: float = 0.20):
    """Closed section on a unit chord as (points, parameters).

    points: (4 n + 2, 2) array, trailing edge -> upper surface -> leading edge
    -> lower surface -> trailing edge, without a repeated end point.
    parameters: curve parameter of each point plus the closing value 1, the
    same for every section of a family-independent topology, so sections
    loft without adding knots.

    The trailing edge is a circle of radius ``te_radius`` (default
    ``edge_ratio * tc``). Round-nosed families keep the nose of their
    thickness form; the sharp arc families get a leading-edge circle of
    ``edge_ratio * tc``. ``le_radius_min`` forces an edge circle of at least
    that radius on any family (used for blisks, whose root fillet needs it).
    """
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    r_te = (TE_RATIO.get(family, edge_ratio) * tc) if te_radius is None else te_radius
    r_le = le_radius(family, tc, p)
    round_nose = r_le > 0                                   # the thickness form has its own nose
    if not round_nose or r_le < le_radius_min:              # close the nose with an edge circle
        round_nose = False
        r_le = max(edge_ratio * tc if r_le <= 0 else r_le, le_radius_min)
    r_le = min(r_le, 0.45 * tc)
    u = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    xc, yc, ac = camber_line(family, camber, p)
    # everything is laid out along the camber line (fraction of its length), so
    # strongly cambered turbine sections keep their thickness and round edges
    length = float(np.sum(np.hypot(np.diff(xc), np.diff(yc))))
    frac = np.linspace(0.0, 1.0, len(xc))
    f0, f1 = r_le / length, 1 - r_te / length
    fb = f0 + (f1 - f0) * u                                 # body between the edge circles
    t = np.maximum(half_thickness(family, fb, tc, p), 0.0)
    # meet the edge circles; the join points themselves are left out below
    # (the body is scaled so the blend does not add to the maximum thickness)
    body, k = t, 1.0
    for _ in range(3):
        t = k * body + (0.0 if round_nose else (r_le - k * body[0]) * (1 - u) ** 4) + (r_te - k * body[-1]) * u ** 4
        k *= body.max() / t.max()

    def on_line(f):
        return np.interp(f, frac, xc), np.interp(f, frac, yc), np.interp(f, frac, ac)

    x, y, a = on_line(fb)
    up = np.c_[x - t * np.sin(a), y + t * np.cos(a)]
    lo = np.c_[x + t * np.sin(a), y - t * np.cos(a)]
    th = np.radians([60.0, 30.0, 0.0, -30.0, -60.0])        # upper -> lower around an edge

    def cap(f, r, direction):
        x0, y0, a0 = on_line(f)
        tx, ty = direction * math.cos(a0), direction * math.sin(a0)     # outward along the camber line
        nx, ny = -math.sin(a0), math.cos(a0)
        return np.c_[x0 + r * (np.cos(th) * tx + np.sin(th) * nx), y0 + r * (np.cos(th) * ty + np.sin(th) * ny)]

    te = cap(f1, r_te, +1.0)
    if round_nose:                                          # nose points straight from the thickness form
        fn = f0 * np.array([0.5, 0.134, 0.0, 0.134, 0.5])
        sg = np.array([1.0, 1.0, 0.0, -1.0, -1.0])
        xn, yn, an = on_line(fn)
        tn = np.maximum(half_thickness(family, fn, tc, p), 0.0) * sg
        le = np.c_[xn - tn * np.sin(an), yn + tn * np.cos(an)]
    else:
        le = cap(f0, r_le, -1.0)
    pts = np.vstack([up[::-1][1:-1], le, lo[1:-1], te[::-1]])
    # parameters from the uncambered shape of a reference thickness, shared by all sections
    ref = _reference_parameters(n)
    return pts, ref


TE_RATIO = {"turbine": 0.07}         # trailing-edge radius / maximum thickness where not edge_ratio
_REF: dict[int, np.ndarray] = {}


def _reference_parameters(n: int) -> np.ndarray:
    if n not in _REF:
        r, tcr = 0.012, 0.06
        u = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
        xb = r + (1 - 2 * r) * u
        t = r + (0.5 * tcr - r) * (1 - (2 * u - 1) ** 2)
        th = np.radians([60.0, 30.0, 0.0, -30.0, -60.0])
        te = np.c_[1 - r + r * np.cos(th), r * np.sin(th)]
        le = np.c_[r - r * np.cos(th), r * np.sin(th)]
        up, lo = np.c_[xb, t][::-1], np.c_[xb, -t]
        q = np.vstack([up[1:-1], le, lo[1:-1], te[::-1]])
        seg = np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1)
        _REF[n] = np.r_[0.0, np.cumsum(seg)] / seg.sum()
    return _REF[n]


def coordinates(family: str, camber: float, tc: float, chord: float = 1.0, stagger: float = 0.0,
                params: dict | None = None, n: int = 41) -> np.ndarray:
    """Section coordinates (closed polygon, first point repeated), chord-scaled and
    rotated by the stagger angle about the leading edge."""
    pts, _ = loop(family, camber, tc, params, n)
    c, s = math.cos(math.radians(stagger)), math.sin(math.radians(stagger))
    xy = np.c_[c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]] * chord
    return np.vstack([xy, xy[:1]])


def properties(family: str, camber: float, tc: float, params: dict | None = None, n: int = 81) -> dict:
    """Area, centroid, maximum thickness and its position, edge radii and edge angles (unit chord)."""
    p = {**DEFAULT_PARAMS[family], **(params or {})}
    pts, _ = loop(family, camber, tc, p, n)
    x, y = pts[:, 0], pts[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    area = 0.5 * cr.sum()
    cx, cy = ((x + x2) * cr).sum() / (6 * area), ((y + y2) * cr).sum() / (6 * area)
    xs = np.linspace(0.02, 0.98, 400)
    t = half_thickness(family, xs, tc, p)
    a_in, a_out = edge_angles(family, camber, p)
    r_le = le_radius(family, tc, p) or 0.2 * tc
    return dict(area=abs(area), centroid=(cx, cy), tc_max=2 * float(t.max()), x_tmax=float(xs[t.argmax()]),
                le_radius=r_le, te_radius=0.2 * tc, le_angle=a_in, te_angle=a_out, camber=camber)
