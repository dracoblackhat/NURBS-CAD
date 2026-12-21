"""Aerodynamic and inertial load cases."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .common import Fraction, Name, NonNegative, Positive, Schema, Vec3


class AeroLoad(Schema):
    """Flight condition that sets the surface pressure loading.

    The total aerodynamic force is fixed by trim against the inertial load
    (``load_factor`` x mass x g); this block sets how it is distributed.
    """

    mach: NonNegative
    altitude: Annotated[float, Field(ge=-500, le=30000)] = Field(
        0.0, description="ISA geometric altitude, m.")
    dynamic_pressure: Positive | None = Field(
        None, description="Pa. Overrides the value from mach and altitude.")
    alpha_deg: Annotated[float, Field(ge=-30, le=30)] = 0.0
    beta_deg: Annotated[float, Field(ge=-30, le=30)] = 0.0
    spanwise_distribution: Literal["schrenk", "elliptic", "uniform"] = "schrenk"
    pressure_field: Path | None = Field(
        None, description="Surface pressure export (aero_structural fields.json) to map instead.")


class LoadCase(Schema):
    """One manoeuvre or ground case.

    ``load_factor`` is [nx, ny, nz] in g along body axes (x aft, y starboard,
    z up); level flight is [0, 0, 1], a 9 g pull-up [0, 0, 9].  Every mass
    feels an inertial force of -load_factor x m x g0.
    """

    name: Name
    load_factor: Vec3
    angular_velocity: Vec3 = Field((0.0, 0.0, 0.0), description="rad/s, body axes.")
    angular_acceleration: Vec3 = Field((0.0, 0.0, 0.0), description="rad/s^2, body axes.")
    aero: AeroLoad | None = None
    fuel_fraction: Fraction = Field(1.0, description="Tank fill state for this case.")
    level: Literal["limit", "ultimate"] = "limit"
    safety_factor: Annotated[float, Field(ge=1)] | None = Field(
        None, description="Overrides manufacturing.min_yield_safety_factor for this case.")

    @model_validator(mode="after")
    def _check(self):
        if self.aero is None and not any(self.load_factor) \
                and not any(self.angular_velocity) and not any(self.angular_acceleration):
            raise ValueError(f"load case '{self.name}' applies no load")
        return self
