"""Parametric sample airframes (cadquery, millimetres, nose at x = 0 pointing -x, z up)."""
from __future__ import annotations

import math

import numpy as np


def naca4(code: str = "0012", n: int = 41, chord: float = 1.0):
    """Closed NACA 4-digit section, upper surface TE -> LE then lower LE -> TE (closed trailing edge)."""
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    beta = np.linspace(0.0, math.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    pts = np.concatenate([np.stack([xu, yu], 1)[::-1], np.stack([xl, yl], 1)[1:-1]])
    return pts * chord


def _wing_half(cq, root_le, root_chord, tip_chord, semi_span, sweep_deg, dihedral_deg=0.0, code="0012", side=1):
    def section(chord, x0, y, z):
        pts = naca4(code, 31, chord)
        p3 = [(x0 + px, y, z + pz) for px, pz in pts]
        from cadquery import Edge, Wire, Vector
        e = Edge.makeSpline([Vector(*q) for q in p3], periodic=True)
        return Wire.assembleEdges([e])
    x0, y0, z0 = root_le
    dx = semi_span * math.tan(math.radians(sweep_deg))
    dz = semi_span * math.tan(math.radians(dihedral_deg))
    w0 = section(root_chord, x0, y0, z0)
    w1 = section(tip_chord, x0 + dx, y0 + side * semi_span, z0 + dz)
    return cq.Solid.makeLoft([w0, w1] if side > 0 else [w1, w0])


def body_of_revolution(length=1500.0, diameter=200.0, nose=400.0, tail=300.0, base_ratio=0.5):
    """Ogive nose, cylinder, boat tail.  A simple low-drag store / fuselage."""
    import cadquery as cq
    r = diameter / 2.0
    pts = [(0.0, 0.0)]
    for s in np.linspace(0.15, 1.0, 8):
        pts.append((nose * s, r * math.sqrt(max(1 - (1 - s) ** 2, 0.0)) ** 1.2))
    prof = (cq.Workplane("XY").moveTo(0, 0).spline(pts[1:], includeCurrent=True, tangents=[(0, 1), (1, 0)])
            .lineTo(length - tail, r).lineTo(length, r * base_ratio).lineTo(length, 0).close())
    return prof.revolve(360, (0, 0, 0), (1, 0, 0))


def uav(length=2000.0, diameter=240.0, span=2400.0, root_chord=420.0, tip_chord=220.0, sweep=20.0,
        section="2412", with_tail=True, return_parts=False):
    """Small wing-body-tail UAV, one fused solid (mm).  With ``return_parts`` also the
    components keyed by patch name, for ``load_geometry(shape, parts=...)``."""
    import cadquery as cq
    fus = body_of_revolution(length, diameter, nose=0.22 * length, tail=0.25 * length, base_ratio=0.35).val()
    half = span / 2.0
    x_w = 0.38 * length
    parts = [fus]
    named = {"fuselage": [fus], "wing": [], "taileron": [], "fin": []}
    for side in (1, -1):
        parts.append(_wing_half(cq, (x_w, 0.0, 0.0), root_chord, tip_chord, half, sweep, 2.0, section, side))
        named["wing"].append(parts[-1])
    if with_tail:
        x_t = 0.84 * length
        for side in (1, -1):
            parts.append(_wing_half(cq, (x_t, 0.0, 0.0), 0.5 * root_chord, 0.3 * root_chord, 0.28 * span, 25.0, 0.0,
                                    "0010", side))
            named["taileron"].append(parts[-1])
        fin = _wing_half(cq, (x_t, 0.0, 0.0), 0.55 * root_chord, 0.3 * root_chord, 0.2 * span, 35.0, 0.0, "0010", 1)
        fin = fin.rotate((0, 0, 0), (1, 0, 0), 90)
        parts.append(fin)
        named["fin"].append(fin)
    body = parts[0]
    for p in parts[1:]:
        body = body.fuse(p)
    wp = cq.Workplane(obj=body.clean())
    if return_parts:
        return wp, {k: cq.Compound.makeCompound(v) for k, v in named.items() if v}
    return wp


def load_sample(name: str):
    """A sample as a tagged :class:`~aero_structural.geometry.Geometry`."""
    from .geometry import load_geometry
    if name == "uav":
        shape, parts = uav(return_parts=True)
        return load_geometry(shape, parts=parts, name="uav")
    if name == "body":
        g = load_geometry(body_of_revolution(), name="body")
        lo, hi = g.bbox
        g.tag("fuselage")
        g.tag("nozzle", box=((hi[0] - 1e-6, -1, -1), (hi[0] + 1e-6, 1, 1)))
        return g
    raise KeyError(name)


SAMPLES = {"uav": uav, "body": body_of_revolution}
