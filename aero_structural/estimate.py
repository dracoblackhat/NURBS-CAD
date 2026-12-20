"""Handbook zero-lift drag estimate (flat-plate friction with a form factor).

Used as a sanity check next to the CFD result and for planning; it knows
nothing about separation, base drag, lift-induced or wave drag.
"""
from __future__ import annotations

import math

from .conditions import FlightCondition
from .geometry import Geometry


def skin_friction(re: float, mach: float = 0.0) -> float:
    """Fully turbulent flat-plate mean skin friction (Prandtl-Schlichting with compressibility)."""
    re = max(re, 1e3)
    return 0.455 / (math.log10(re) ** 2.58 * (1 + 0.144 * mach ** 2) ** 0.65)


def drag_estimate(geom: Geometry, cond: FlightCondition, reference_area: float | None = None) -> dict:
    ref = geom.reference(reference_area)
    cf = skin_friction(cond.reynolds(geom.length), cond.mach)
    d_eq = 2.0 * math.sqrt(geom.frontal_area / math.pi)
    fineness = max(geom.length / max(d_eq, 1e-12), 3.0)     # the form-factor fit is for streamlined bodies
    form = 1.0 + 60.0 / fineness ** 3 + fineness / 400.0
    cd0 = cf * form * geom.wetted_area / ref["area"]
    return {"Cd0": cd0, "Cf": cf, "form_factor": form, "fineness": fineness, "drag": cd0 * cond.q * ref["area"],
            "note": "friction + form drag only; no base, induced or wave drag"}
