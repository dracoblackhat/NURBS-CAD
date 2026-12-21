"""Shared base types.

Conventions (same as ``aero_structural``): SI units throughout (m, kg, s, Pa,
N, rad unless a field name ends in ``_deg``).  Body frame: x aft, y starboard,
z up.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

G0 = 9.80665  # m/s^2

NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_]*$"


class Schema(BaseModel):
    """Immutable, strict base: unknown keys and NaN/inf are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )


Vec3 = tuple[float, float, float]
Name = Annotated[str, Field(pattern=NAME_PATTERN, max_length=64)]
Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
PositiveVec3 = tuple[Positive, Positive, Positive]
