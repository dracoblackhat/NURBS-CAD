"""Manufacturing constraints for the lightweighted structure."""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, field_validator

from .common import NonNegative, Positive, Schema, Vec3


class ManufacturingConstraints(Schema):
    process: Literal["additive", "cnc_5axis", "hybrid"] = Field(
        "hybrid", description="'hybrid' prints near-net shape, then 5-axis finishes it.")
    min_strut_thickness: Positive = Field(description="Smallest member or wall, m.")
    overhang_angle_deg: Annotated[float, Field(gt=0, le=90)] = Field(
        45.0, description="Smallest self-supporting angle from the build plate.")
    build_direction: Vec3 = (0.0, 0.0, 1.0)
    cnc_stock_allowance: NonNegative = Field(
        0.5e-3, description="Material left on machined faces for 5-axis finishing, m.")
    cnc_min_tool_diameter: Positive = 3.0e-3
    target_mass_reduction: Annotated[float, Field(gt=0, lt=1)] = Field(
        description="Fraction of the baseline structural mass to remove.")
    min_yield_safety_factor: Annotated[float, Field(ge=1)] = 1.5

    @field_validator("build_direction")
    @classmethod
    def _unit(cls, v):
        n = math.sqrt(sum(c * c for c in v))
        if n < 1e-12:
            raise ValueError("build_direction must be non-zero")
        return tuple(c / n for c in v)

    @property
    def uses_additive(self) -> bool:
        return self.process in ("additive", "hybrid")

    @property
    def uses_cnc(self) -> bool:
        return self.process in ("cnc_5axis", "hybrid")
