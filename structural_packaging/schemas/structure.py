"""Cartesian rib/spar grid."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from .common import Positive, Schema, Vec3

_AXIS = {"x": 0, "y": 1, "z": 2}


class RibSparGrid(Schema):
    """Axis-aligned internal structure.

    Spars are planes of constant x at ``spar_spacing``, ribs planes of constant
    y at ``rib_spacing``, optional decks planes of constant z.  One plane of
    each family passes through ``origin``.
    """

    rib_spacing: Positive
    spar_spacing: Positive
    deck_spacing: Positive | None = None
    origin: Vec3 = (0.0, 0.0, 0.0)
    rib_thickness: Positive = 2.0e-3
    spar_thickness: Positive = 3.0e-3
    deck_thickness: Positive = 2.0e-3
    skin_thickness: Positive = 1.5e-3

    @model_validator(mode="after")
    def _check(self):
        for label, pitch, t in (("rib", self.rib_spacing, self.rib_thickness),
                                ("spar", self.spar_spacing, self.spar_thickness),
                                ("deck", self.deck_spacing, self.deck_thickness)):
            if pitch is not None and pitch <= 2 * t:
                raise ValueError(f"{label}_spacing must exceed twice {label}_thickness")
        return self

    def spacing(self, axis: Literal["x", "y", "z"]) -> float | None:
        return {"x": self.spar_spacing, "y": self.rib_spacing, "z": self.deck_spacing}[axis]

    def stations(self, axis: Literal["x", "y", "z"], lo: float, hi: float) -> tuple[float, ...]:
        """Plane positions on ``axis`` inside [lo, hi], in ascending order."""
        pitch = self.spacing(axis)
        if pitch is None or hi < lo:
            return ()
        o = self.origin[_AXIS[axis]]
        eps = 1e-9
        k0 = math.ceil((lo - o) / pitch - eps)
        k1 = math.floor((hi - o) / pitch + eps)
        return tuple(round(o + k * pitch, 9) for k in range(k0, k1 + 1))
