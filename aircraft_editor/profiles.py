"""Analytic section recipes shared by the B-Rep compiler: fuselage station loops
(freeform / superellipse / hybrid) and airfoil sections (NACA 4, NACA 5, biconvex
wedge, custom .dat). Pure NumPy / SciPy; ``frontend/src/geometry/profiles.ts`` is the
TypeScript twin used by the 60 FPS proxy and must stay numerically in step."""

from __future__ import annotations

import math
import re
from typing import List, Tuple

import numpy as np

from .ir import AirfoilSpec, FuselageComponent, LiftingSurfaceComponent, StationLoop, SuperellipseParams, Transform3D

DEGENERATE = 1e-6  # a station loop smaller than this (m) is a point (nose / tail tip)


# ------------------------------------------------------------- transforms


def rotation_matrix(rotation_deg) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in rotation_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def transform_matrix(t: Transform3D) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = rotation_matrix(t.rotation_deg)
    M[:3, 3] = t.translation
    return M


def apply(M: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ M[:3, :3].T + M[:3, 3]


# -------------------------------------------------------- fuselage loops


def superellipse_loop(n: int, p: SuperellipseParams) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 2) loop points (y, z) and the sharp flag of every vertex."""
    a, b = 0.5 * p.width, 0.5 * p.height
    th = 2.0 * np.pi * np.arange(n) / n
    s, c = np.sin(th), np.cos(th)
    s[np.abs(s) < 1e-12] = 0.0
    c[np.abs(c) < 1e-12] = 0.0
    sharp = np.zeros(n, dtype=bool)
    if p.chine_angle_deg is None:
        e = np.where(c >= 0, p.n_top, p.n_bottom)
        y = a * np.sign(s) * np.abs(s) ** (2.0 / e)
        z = b * np.sign(c) * np.abs(c) ** (2.0 / e)
    else:
        # lens section: z = +-b (1 - |y/a|^q), the two skins meet at +-a under the chine angle
        q = float(np.clip(a * math.tan(math.radians(0.5 * p.chine_angle_deg)) / b, 1.05, 10.0))
        y = a * s
        z = np.where(c >= 0, 1.0, -1.0) * b * (1.0 - np.abs(s) ** q)
        z[c == 0] = 0.0
        sharp[n // 4] = sharp[3 * n // 4] = True
    return np.stack([y, z], axis=1), sharp


def station_loop(st: StationLoop, n: int, symmetry_y: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Final (n, 2) loop of a station in the component frame (after hybrid offsets,
    symmetry, scale, roll and offset) and the sharp flags."""
    sharp = np.zeros(n, dtype=bool)
    if st.profile_mode == "freeform":
        pts = np.zeros((n, 2))
    else:
        pts, sharp = superellipse_loop(n, st.superellipse)
    if st.profile_mode in ("freeform", "hybrid"):
        for v in st.vertices:
            pts[v.index] += (v.y, v.z)
    for v in st.vertices:
        if v.crease == "sharp":
            sharp[v.index] = True
    if symmetry_y:
        h = n // 2
        pts[0, 0] = pts[h, 0] = 0.0
        for k in range(1, h):
            pts[n - k] = (-pts[k, 0], pts[k, 1])
            sharp[n - k] = sharp[k]
    pts = pts * np.asarray(st.scale)
    r = math.radians(st.roll_deg)
    cr, sr = math.cos(r), math.sin(r)
    pts = np.stack([pts[:, 0] * cr - pts[:, 1] * sr, pts[:, 0] * sr + pts[:, 1] * cr], axis=1)
    return pts + np.asarray(st.offset), sharp


def is_degenerate(pts: np.ndarray) -> bool:
    return float(np.ptp(pts, axis=0).max()) < DEGENERATE


def fuselage_split_indices(comp: FuselageComponent) -> List[int]:
    """Vertex indices where every station wire is cut into edges: all indices that are
    sharp at any station (the chine lines), or the top and bottom centre when nothing is."""
    n = comp.n_vertices_per_ring
    idx = set()
    for st in comp.stations:
        _, sharp = station_loop(st, n, comp.symmetry_y)
        idx.update(int(k) for k in np.nonzero(sharp)[0])
    if len(idx) < 2:
        idx.update({0, n // 2})
    return sorted(idx)


# ---------------------------------------------------------------- airfoils


def cosine_spacing(n: int) -> np.ndarray:
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))


_NACA_A = (0.2969, -0.1260, -0.3516, 0.2843, -0.1036)  # closed trailing edge
_SHARP_XM = 0.3


def _parabolic_thickness(x: np.ndarray, xm: float) -> np.ndarray:
    """Unit (max 1) sharp-nosed, sharp-tailed thickness: two parabolic arcs joined at xm."""
    return np.where(x <= xm, 1.0 - ((x - xm) / xm) ** 2, 1.0 - ((x - xm) / (1.0 - xm)) ** 2)


def _naca_thickness(x: np.ndarray, t: float, le_radius) -> np.ndarray:
    a0, a1, a2, a3, a4 = _NACA_A
    yt = 5.0 * t * (a0 * np.sqrt(x) + a1 * x + a2 * x**2 + a3 * x**3 + a4 * x**4)
    if le_radius is None:
        return yt
    # nose radius scales with the square of the sqrt(x) coefficient: blend toward the sharp
    # parabolic distribution so the radius is exactly le_radius (0 = sharp)
    w = min(math.sqrt(le_radius / (1.1019 * t * t)), 1.5)
    return w * yt + (1.0 - w) * 0.5 * t * _parabolic_thickness(x, _SHARP_XM)


def _camber4(x, m, p):
    if m == 0 or p == 0:
        return np.zeros_like(x), np.zeros_like(x)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    dy = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return yc, dy


_NACA5 = {1: (0.0580, 361.400), 2: (0.1260, 51.640), 3: (0.2025, 15.957), 4: (0.2900, 6.643), 5: (0.3910, 3.230)}


def _camber5(x, cl, pdigit):
    r, k1 = _NACA5[pdigit]
    f = cl / 0.3
    yc = np.where(x < r, k1 / 6 * (x**3 - 3 * r * x**2 + r**2 * (3 - r) * x), k1 * r**3 / 6 * (1 - x))
    dy = np.where(x < r, k1 / 6 * (3 * x**2 - 6 * r * x + r**2 * (3 - r)), -k1 * r**3 / 6 + 0 * x)
    return f * yc, f * dy


def parse_dat(text: str) -> List[Tuple[float, float]]:
    """Read a Selig or Lednicer airfoil file into Selig order (TE, upper, LE, lower, TE)."""
    rows = []
    for line in text.splitlines():
        m = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", line)
        if len(m) >= 2 and not re.search(r"[A-DF-Za-df-z]", line):
            rows.append((float(m[0]), float(m[1])))
    if len(rows) < 5:
        raise ValueError("no airfoil coordinates found")
    if rows[0][0] > 1.5 and rows[0][1] > 1.5:  # Lednicer: point counts, then upper LE->TE, lower LE->TE
        nu = int(round(rows[0][0]))
        upper, lower = rows[1 : 1 + nu], rows[1 + nu :]
        rows = upper[::-1] + lower[1:]
    return rows


def _custom_surfaces(coords, x):
    c = np.asarray(coords, dtype=float)
    le = int(np.argmin(c[:, 0]))
    c = c - c[le]
    c = c / max(c[0, 0], c[-1, 0])
    up, lo = c[: le + 1][::-1], c[le:]
    out = []
    from scipy.interpolate import PchipInterpolator

    for s in (up, lo):
        xs = np.clip(s[:, 0], 0.0, None)
        order = np.argsort(xs, kind="stable")
        xs, zs = xs[order], s[order, 1]
        keep = np.concatenate([[True], np.diff(xs) > 1e-9])
        xs, zs = xs[keep], zs[keep]
        if xs[-1] < 1.0:
            xs, zs = np.append(xs, 1.0), np.append(zs, zs[-1])
        f = PchipInterpolator(np.sqrt(xs), zs)  # sqrt(x): smooth through a round nose
        out.append(f(np.sqrt(x)))
    return out[0], out[1]


def airfoil_surfaces(spec: AirfoilSpec, n: int = 41, te_thickness: float = 0.0):
    """Upper and lower surface of a unit-chord section, each (n, 2) as (x, z) from the
    leading edge (0, 0) to the trailing edge, and whether the leading edge is sharp."""
    x = cosine_spacing(n)
    sharp_le = spec.le_radius_override is not None and spec.le_radius_override == 0.0
    if spec.type in ("naca4", "naca5"):
        code = (spec.code or "0012").strip()
        if spec.type == "naca4":
            if not re.fullmatch(r"\d{4}", code):
                raise ValueError(f"NACA 4-digit code expected, got {code!r}")
            t = int(code[2:]) / 100.0
            yc, dy = _camber4(x, int(code[0]) / 100.0, int(code[1]) / 10.0)
        else:
            if not re.fullmatch(r"[1-6][1-5]0\d{2}", code):
                raise ValueError(f"NACA 5-digit code (non-reflex, e.g. 23012) expected, got {code!r}")
            t = int(code[3:]) / 100.0
            yc, dy = _camber5(x, int(code[0]) * 0.15, int(code[1]))
        t = spec.thickness or t
        if t <= 0:
            raise ValueError("airfoil thickness must be positive")
        yt = _naca_thickness(x, t, spec.le_radius_override) + 0.5 * te_thickness * x
        th = np.arctan(dy)
        up = np.stack([x - yt * np.sin(th), yc + yt * np.cos(th)], axis=1)
        lo = np.stack([x + yt * np.sin(th), yc - yt * np.cos(th)], axis=1)
    elif spec.type == "biconvex_wedge":
        t = spec.thickness or 0.05
        yt = 0.5 * t * _parabolic_thickness(x, spec.x_max_thickness) + 0.5 * te_thickness * x
        up, lo = np.stack([x, yt], axis=1), np.stack([x, -yt], axis=1)
        sharp_le = True
    else:
        if not spec.coordinates or len(spec.coordinates) < 5:
            raise ValueError("custom_dat airfoil needs coordinates")
        zu, zl = _custom_surfaces(spec.coordinates, x)
        mid = 0.5 * (zu[-1] + zl[-1])
        zu = zu - x * (zu[-1] - mid) + 0.5 * te_thickness * x  # close the trailing edge
        zl = zl - x * (zl[-1] - mid) - 0.5 * te_thickness * x
        zu[0] = zl[0] = 0.0
        up, lo = np.stack([x, zu], axis=1), np.stack([x, zl], axis=1)
    up[0] = lo[0] = (0.0, 0.0)
    return up, lo, sharp_le


# ------------------------------------------------------------ wing layout


def wing_layout(comp: LiftingSurfaceComponent):
    """Leading-edge points (n, 3), chords, twists and eta of every station in the
    component frame (root leading edge at the origin, +Y outboard)."""
    le = np.zeros((len(comp.stations), 3))
    s0 = comp.stations[0].span_offset
    le[0] = (0.0, s0, 0.0)
    for i in range(1, len(comp.stations)):
        st = comp.stations[i]
        ds = st.span_offset - comp.stations[i - 1].span_offset
        d = math.radians(st.dihedral_deg)
        le[i] = le[i - 1] + ds * np.array([math.tan(math.radians(st.sweep_le_deg)), math.cos(d), math.sin(d)])
    chord = np.array([s.chord for s in comp.stations])
    twist = np.array([s.twist_deg for s in comp.stations])
    so = np.array([s.span_offset for s in comp.stations])
    eta = (so - so[0]) / (so[-1] - so[0])
    return le, chord, twist, eta


def section_points(xz: np.ndarray, le: np.ndarray, chord: float, twist_deg: float) -> np.ndarray:
    """Place unit-chord section points (x, z) at a station: twist about the quarter chord."""
    t = math.radians(twist_deg)
    dx = xz[:, 0] - 0.25
    xr = 0.25 + dx * math.cos(t) + xz[:, 1] * math.sin(t)
    zr = -dx * math.sin(t) + xz[:, 1] * math.cos(t)
    return np.stack([le[0] + chord * xr, np.full(len(xz), le[1]), le[2] + chord * zr], axis=1)


def planform_at(comp: LiftingSurfaceComponent, eta: float):
    """Leading-edge point and chord at span fraction eta (linear between stations)."""
    le, chord, _, etas = wing_layout(comp)
    eta = float(np.clip(eta, 0.0, 1.0))
    return np.array([np.interp(eta, etas, le[:, k]) for k in range(3)]), float(np.interp(eta, etas, chord))


def wing_local_coords(comp: LiftingSurfaceComponent, p) -> Tuple[float, float]:
    """(eta, chord fraction) of a point given in the component frame."""
    le, chord, _, etas = wing_layout(comp)
    eta = float(np.interp(p[1], le[:, 1], etas))
    x_le, c = float(np.interp(eta, etas, le[:, 0])), float(np.interp(eta, etas, chord))
    return eta, (float(p[0]) - x_le) / c
