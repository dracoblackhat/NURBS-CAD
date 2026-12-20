"""Internal subsystems to be packaged inside the OML."""
from __future__ import annotations

import math
from typing import Annotated, Literal, Union

from pydantic import Field, TypeAdapter, model_validator

from .common import Fraction, Name, NonNegative, Positive, PositiveVec3, Schema, Vec3


class BoxEnvelope(Schema):
    shape: Literal["box"] = "box"
    size: PositiveVec3 = Field(description="Extents along body x, y, z.")

    @property
    def volume(self) -> float:
        return self.size[0] * self.size[1] * self.size[2]


class CylinderEnvelope(Schema):
    shape: Literal["cylinder"] = "cylinder"
    diameter: Positive
    length: Positive = Field(description="Overall length, end caps included.")
    axis: Literal["x", "y", "z"] = "x"
    end_caps: Literal["flat", "hemispherical"] = "flat"

    @model_validator(mode="after")
    def _check(self):
        if self.end_caps == "hemispherical" and self.length < self.diameter:
            raise ValueError("hemispherical-capped cylinder needs length >= diameter")
        return self

    @property
    def volume(self) -> float:
        r = self.diameter / 2
        if self.end_caps == "flat":
            return math.pi * r * r * self.length
        return math.pi * r * r * (self.length - 2 * r) + 4 / 3 * math.pi * r**3


Envelope = Annotated[Union[BoxEnvelope, CylinderEnvelope], Field(discriminator="shape")]
_ENVELOPE = TypeAdapter(Envelope)

Fit = Literal["rigid", "conformal"]


class SubsystemBase(Schema):
    """Fields common to every subsystem.

    ``rigid`` items keep a fixed ``envelope`` and are only placed.  ``conformal``
    items (conformal-expandable) take the shape of the free space they are
    given: they must reach ``target_volume`` and may grow to
    ``target_volume * max_expansion``.
    """

    name: Name
    target_volume: Positive = Field(
        description="m^3. May be omitted for a rigid item; it is then the envelope volume.")
    density: Positive = Field(description="kg/m^3 of the fluid or of the packaged component.")
    priority: Annotated[int, Field(ge=1)] = Field(description="1 is placed first.")
    min_wall_clearance: NonNegative = Field(description="Gap to skin and structure, m.")
    min_service_clearance: NonNegative = Field(
        0.0, description="Gap to other subsystems for access and routing, m.")
    fit: Fit
    envelope: Envelope | None = None
    max_expansion: Annotated[float, Field(ge=1)] = 1.0
    dry_mass: NonNegative = Field(0.0, description="Mass not covered by density x volume, kg.")
    position: Vec3 | None = Field(
        None, description="Pins the centroid (rigid) or the first cell's seed (conformal); "
                          "otherwise the packer chooses it.")
    cells: Annotated[int, Field(ge=1, le=4)] = Field(
        1, description="Conformal only: number of separately placed cells (e.g. 2 for "
                       "forward and aft tanks). The packer chooses the volume split.")
    mirror_y: bool = Field(
        False, description="Conformal only: each cell is mirrored about the plane y = 0.")
    aspect: Positive = Field(
        1.0, description="Conformal only: length (x) to width (y) ratio of the growth window.")

    @model_validator(mode="before")
    @classmethod
    def _volume_from_envelope(cls, data):
        if isinstance(data, dict) and data.get("target_volume") is None \
                and data.get("envelope") is not None:
            env = data["envelope"]
            if not isinstance(env, (BoxEnvelope, CylinderEnvelope)):
                env = _ENVELOPE.validate_python(env)
            data = {**data, "target_volume": env.volume}
        return data

    @model_validator(mode="after")
    def _check_fit(self):
        if self.fit == "rigid":
            if self.envelope is None:
                raise ValueError(f"rigid subsystem '{self.name}' needs an 'envelope'")
            if self.max_expansion != 1.0:
                raise ValueError(f"rigid subsystem '{self.name}' cannot have max_expansion > 1")
            if self.cells != 1 or self.mirror_y:
                raise ValueError(
                    f"rigid subsystem '{self.name}' cannot use 'cells' or 'mirror_y'")
            v = self.envelope.volume
            if abs(v - self.target_volume) > 0.01 * v:
                raise ValueError(
                    f"subsystem '{self.name}': target_volume {self.target_volume:.6g} m^3 "
                    f"differs from its envelope volume {v:.6g} m^3 by more than 1%")
        elif self.envelope is not None:
            raise ValueError(
                f"conformal subsystem '{self.name}' takes its shape from the free space; "
                "remove 'envelope' or set fit to 'rigid'")
        return self

    @property
    def is_rigid(self) -> bool:
        return self.fit == "rigid"

    def content_mass(self, fill: float = 1.0) -> float:
        return self.density * self.target_volume * fill

    def mass(self, fill: float = 1.0) -> float:
        return self.dry_mass + self.content_mass(fill)


class _Tank(SubsystemBase):
    ullage_fraction: Annotated[float, Field(ge=0, le=0.3)] = 0.03
    operating_pressure: NonNegative = Field(0.0, description="Gauge pressure, Pa.")
    fill_fractions: tuple[Fraction, ...] = Field(
        (1.0, 0.0), min_length=1,
        description="Fill states at which the CG box must hold.")

    def content_mass(self, fill: float = 1.0) -> float:
        return self.density * self.target_volume * (1 - self.ullage_fraction) * fill


class FuelTank(_Tank):
    kind: Literal["fuel_tank"] = "fuel_tank"
    fit: Fit = "conformal"
    density: Positive = 804.0  # Jet A-1 at 15 C


class CryoTank(_Tank):
    kind: Literal["cryo_tank"] = "cryo_tank"
    fit: Fit = "rigid"
    density: Positive = 70.85  # LH2 at 20 K
    ullage_fraction: Annotated[float, Field(ge=0, le=0.3)] = 0.05
    operating_pressure: NonNegative = 3.0e5
    insulation_thickness: NonNegative = Field(
        0.03, description="Added to min_wall_clearance all round, m.")


class Duct(SubsystemBase):
    kind: Literal["duct"] = "duct"
    fit: Fit = "conformal"
    density: Positive = 1.225
    inlet: Vec3 | None = None
    outlet: Vec3 | None = None
    waypoints: tuple[Vec3, ...] = Field(
        (), description="Centreline points between inlet and outlet.")
    min_diameter: Positive | None = None
    min_bend_radius: Positive | None = None


    @model_validator(mode="after")
    def _check_path(self):
        if (self.inlet is None) != (self.outlet is None):
            raise ValueError(f"duct '{self.name}': give both 'inlet' and 'outlet' or neither")
        if self.waypoints and self.inlet is None:
            raise ValueError(f"duct '{self.name}': 'waypoints' need 'inlet' and 'outlet'")
        return self

    @property
    def path(self) -> tuple[Vec3, ...] | None:
        if self.inlet is None:
            return None
        return (self.inlet, *self.waypoints, self.outlet)


class Avionics(SubsystemBase):
    kind: Literal["avionics"] = "avionics"
    fit: Fit = "rigid"
    heat_dissipation: NonNegative = Field(0.0, description="W.")


class Actuator(SubsystemBase):
    kind: Literal["actuator"] = "actuator"
    fit: Fit = "rigid"
    anchor: Vec3 | None = Field(None, description="Hinge or attachment point it must sit near.")
    max_anchor_distance: Positive | None = None

    @model_validator(mode="after")
    def _check_anchor(self):
        if self.max_anchor_distance is not None and self.anchor is None:
            raise ValueError(f"actuator '{self.name}': max_anchor_distance needs 'anchor'")
        return self


Subsystem = Annotated[
    Union[FuelTank, CryoTank, Duct, Avionics, Actuator], Field(discriminator="kind")]
