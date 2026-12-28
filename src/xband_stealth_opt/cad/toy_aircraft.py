"""Parametric toy aircraft made of exact, untrimmed NURBS patches.

Three kinds of closed bodies that overlap each other:

* fuselage   one smooth closed patch (periodic around, poles at nose and tail)
* wing       one piece through the fuselage: upper skin, lower skin, two tip caps
* twin tails each fin: outboard skin, inboard skin, root cap (buried), tip cap

The nose points along +x, +y is the left wing, +z is up. Wing and fins have a
lens section, so leading and trailing edges are true sharp edges that the
edge-diffraction term and the planform-alignment rule can work on.

Because every body is a closed set of untrimmed patches sharing whole
control-point rows, moving control points can never open a gap. The STEP
export unions the bodies into one solid (:func:`..exporter.export_step` with
``fuse=True``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .importer import make_default_shell
from .nurbs import CadModel, NurbsPatch

__all__ = ["ToyAircraft", "toy_aircraft", "scaled_toy"]


@dataclass
class ToyAircraft:
    """Dimensions in model units (metres by default)."""

    length: float = 1.2
    fuselage_width: float = 0.24
    fuselage_height: float = 0.16
    squareness: float = 2.0  # 2 = elliptic sections
    # wing
    span: float = 1.0
    root_chord: float = 0.42
    tip_chord: float = 0.14
    le_sweep_deg: float = 30.0
    wing_apex_x: float = 0.22  # x of the leading edge on the centreline (nose is at +length / 2)
    wing_z: float = 0.0
    wing_tc: float = 0.06  # thickness / chord
    # twin fins
    tails: bool = True
    tail_y: float = 0.06
    tail_root_x: float = -0.24  # x of the fin leading edge at the root
    tail_root_z: float = 0.0
    tail_height: float = 0.2
    tail_root_chord: float = 0.22
    tail_tip_chord: float = 0.09
    tail_le_sweep_deg: float = 40.0
    tail_cant_deg: float = 0.0  # outward cant, 0 = vertical
    tail_tc: float = 0.05

    def build(self) -> CadModel:
        return toy_aircraft(self)


def _lens_patch(le, te, top, flip: bool) -> NurbsPatch:
    """Skin of a lens-section surface. ``le``, ``te``, ``top`` are (S, 3) arrays:
    the leading edge, trailing edge and mid-chord control points at S span
    stations. Degree 2 along the chord, 1 along the span."""
    le, te, top = (np.asarray(a, float) for a in (le, te, top))
    S = le.shape[0]
    P = np.stack([le, top, te], axis=0)  # (3, S, 3)
    ku = np.array([0.0, 1.0])
    mu = np.array([3, 3])
    kv = np.linspace(0.0, 1.0, S)
    mv = np.ones(S, dtype=int)
    mv[0] = mv[-1] = 2
    return NurbsPatch(2, 1, P, np.ones((3, S)), ku, kv, mu, mv, reversed=flip)


def _cap_patch(le, te, top_a, top_b, flip: bool) -> NurbsPatch:
    """Ruled end cap between the two skins' end curves (collapsed at LE and TE)."""
    P = np.stack([np.stack([le, le]), np.stack([top_a, top_b]), np.stack([te, te])], axis=0).astype(float)  # (3, 2, 3)
    return NurbsPatch(2, 1, P, np.ones((3, 2)), np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                      np.array([3, 3]), np.array([2, 2]), reversed=flip)


def _orient(patches, inside_point) -> None:
    """Flip patches so their normals point away from ``inside_point``."""
    for p in patches:
        s = p.to_occ()
        u0, u1, v0, v1 = s.Bounds()
        from OCP.gp import gp_Pnt, gp_Vec

        pt, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        s.D1(0.5 * (u0 + u1), 0.37 * v0 + 0.63 * v1, pt, du, dv)
        n = du.Crossed(dv)
        n = np.array([n.X(), n.Y(), n.Z()])
        r = np.array([pt.X(), pt.Y(), pt.Z()])
        p.reversed = bool(n @ (r - np.asarray(inside_point, float)) < 0)


def toy_aircraft(cfg: ToyAircraft | None = None, **kw) -> CadModel:
    """Build the toy aircraft. ``model.tags`` names the body of every patch
    ("fuselage", "wing", "tail") and ``model.bodies`` numbers the closed bodies."""
    c = cfg or ToyAircraft(**kw)
    patches, tags, bodies = [], [], []

    # ---- fuselage: nose at +x ------------------------------------------
    fus = make_default_shell(c.length, c.fuselage_width, c.fuselage_height, squareness=c.squareness,
                             n_around=24, n_along=15)[0]
    fus.ctrlpts[..., 0] = c.length / 2 - fus.ctrlpts[..., 0]  # mirror in x: flips the orientation
    fus.reversed = True
    _orient([fus], (0.0, 0.0, 0.0))
    patches.append(fus)
    tags.append("fuselage")
    bodies.append(0)

    # ---- wing ------------------------------------------------------------
    b2 = c.span / 2
    ys = np.array([-b2, 0.0, b2])
    chord = np.where(ys == 0.0, c.root_chord, c.tip_chord)
    x_le = c.wing_apex_x - np.abs(ys) * np.tan(np.deg2rad(c.le_sweep_deg))
    x_te = x_le - chord
    zero = np.zeros(3)
    le = np.stack([x_le, ys, zero + c.wing_z], 1)
    te = np.stack([x_te, ys, zero + c.wing_z], 1)
    mid = 0.5 * (x_le + x_te)
    h = c.wing_tc * chord  # control height: the lens is t/c * chord thick
    up = np.stack([mid, ys, c.wing_z + h], 1)
    dn = np.stack([mid, ys, c.wing_z - h], 1)
    wing = [
        _lens_patch(le, te, up, False),
        _lens_patch(le, te, dn, False),
        _cap_patch(le[0], te[0], up[0], dn[0], False),
        _cap_patch(le[2], te[2], up[2], dn[2], False),
    ]
    _orient(wing[:2], (mid[1], 0.0, c.wing_z))
    _orient(wing[2:3], (mid[0], -b2 + 1e-3 * c.span, c.wing_z))
    _orient(wing[3:], (mid[2], b2 - 1e-3 * c.span, c.wing_z))
    patches += wing
    tags += ["wing"] * 4
    bodies += [1] * 4

    # ---- twin fins -------------------------------------------------------
    if c.tails:
        for side, body in ((1.0, 2), (-1.0, 3)):
            zs = np.array([c.tail_root_z, c.tail_root_z + c.tail_height])
            dz = zs - c.tail_root_z
            chord = np.array([c.tail_root_chord, c.tail_tip_chord])
            x_le = c.tail_root_x - dz * np.tan(np.deg2rad(c.tail_le_sweep_deg))
            x_te = x_le - chord
            y0 = side * (c.tail_y + dz * np.tan(np.deg2rad(c.tail_cant_deg)))
            le = np.stack([x_le, y0, zs], 1)
            te = np.stack([x_te, y0, zs], 1)
            mid = 0.5 * (x_le + x_te)
            h = c.tail_tc * chord
            out = np.stack([mid, y0 + side * h, zs], 1)
            inn = np.stack([mid, y0 - side * h, zs], 1)
            fin = [
                _lens_patch(le, te, out, False),
                _lens_patch(le, te, inn, False),
                _cap_patch(le[0], te[0], out[0], inn[0], False),
                _cap_patch(le[1], te[1], out[1], inn[1], False),
            ]
            centre = (mid.mean(), y0.mean(), zs.mean())
            _orient(fin[:2], centre)
            _orient(fin[2:3], (mid[0], y0[0], zs[0] + 1e-3 * c.tail_height))
            _orient(fin[3:], (mid[1], y0[1], zs[1] - 1e-3 * c.tail_height))
            patches += fin
            tags += ["tail"] * 4
            bodies += [body] * 4

    for i, p in enumerate(patches):
        p.face_index = i
    return CadModel(patches=patches, source="toy_aircraft", tags=tags, bodies=bodies)


def scaled_toy(scale: float = 1.0, **kw) -> CadModel:
    """The toy aircraft with every length multiplied by ``scale``."""
    c = ToyAircraft(**kw)
    for name in ("length", "fuselage_width", "fuselage_height", "span", "root_chord", "tip_chord", "wing_apex_x",
                 "wing_z", "tail_y", "tail_root_x", "tail_root_z", "tail_height", "tail_root_chord", "tail_tip_chord"):
        setattr(c, name, getattr(c, name) * scale)
    return toy_aircraft(c)
