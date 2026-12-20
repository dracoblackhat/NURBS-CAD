"""Pydantic v2 models of a simulation and the built-in flight envelope presets.

``SimulationSpec`` is what the API accepts and what the presets are; it converts
to the working objects with :meth:`SimulationSpec.condition` and
:meth:`SimulationSpec.case_settings`.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from .conditions import FlightCondition
from .openfoam.case import CaseSettings, MACH_MAX, PRESETS, SONIC_FROM, choose_solver


class SolverRegime(str, Enum):
    incompressible = "incompressible"
    compressible_transonic_supersonic = "compressible_transonic_supersonic"


def regime_of(mach: float) -> SolverRegime:
    return SolverRegime.incompressible if mach < 0.3 else SolverRegime.compressible_transonic_supersonic


class ReferenceGeometry(BaseModel):
    """Reference quantities of the coefficients.  Omitted values are measured from the geometry
    (frontal area, body length, span)."""
    model_config = ConfigDict(extra="forbid")
    S_ref: float | None = Field(None, gt=0, description="reference area, m^2")
    c_ref: float | None = Field(None, gt=0, description="reference chord (pitching moment), m")
    b_ref: float | None = Field(None, gt=0, description="reference span (roll and yaw moments), m")
    moment_centre: tuple[float, float, float] | None = Field(None, description="body frame, m")


class FlightConditionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    altitude: float = Field(0.0, ge=-500.0, le=47000.0, description="geopotential altitude, m")
    mach: float = Field(gt=0.0, le=MACH_MAX, description="free-stream Mach number M0")
    alpha: float = Field(0.0, ge=-90.0, le=90.0, description="angle of attack, deg")
    beta: float = Field(0.0, ge=-90.0, le=90.0, description="sideslip angle, deg (positive: wind from starboard)")
    delta_isa: float = Field(0.0, ge=-80.0, le=80.0, description="ISA temperature offset, K")
    turbulence_intensity: float = Field(0.003, gt=0.0, le=0.2)
    viscosity_ratio: float = Field(2.0, gt=0.0, le=1000.0)

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data):
        # a dumped model carries its computed fields; accept it back
        return {k: v for k, v in data.items() if k != "regime"} if isinstance(data, dict) else data

    @computed_field
    @property
    def regime(self) -> SolverRegime:
        return regime_of(self.mach)

    def build(self) -> FlightCondition:
        return FlightCondition(mach=self.mach, altitude=self.altitude, alpha=self.alpha, beta=self.beta,
                               delta_t=self.delta_isa, turbulence_intensity=self.turbulence_intensity,
                               viscosity_ratio=self.viscosity_ratio)


class DomainSettings(BaseModel):
    """Wind-tunnel box around the airframe, in multiples of its largest dimension."""
    model_config = ConfigDict(extra="forbid")
    upstream: float = Field(10.0, ge=1.0, le=100.0)
    radial: float = Field(10.0, ge=1.0, le=100.0)
    downstream: float = Field(20.0, ge=2.0, le=200.0)
    symmetry: bool = Field(False, description="half model about y = 0 (needs beta = 0)")


class BoundaryLayerSettings(BaseModel):
    """Prism inflation layers.  Layers grow from the surface cell towards the wall until the first
    cell centre reaches ``y_plus_target`` or ``max_layers`` is used up."""
    model_config = ConfigDict(extra="forbid")
    y_plus_target: float = Field(60.0, ge=1.0, le=1000.0)
    max_layers: int | None = Field(None, ge=0, le=30, description="default: from the mesh preset")
    expansion_ratio: float = Field(1.3, gt=1.0, le=2.0)


class MeshSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: Literal["draft", "coarse", "medium", "fine"] = "coarse"
    domain: DomainSettings = DomainSettings()
    boundary_layer: BoundaryLayerSettings = BoundaryLayerSettings()
    surface_level: tuple[int, int] | None = Field(None, description="snappyHexMesh (min, max) level on the body")
    edge_refinement: int = Field(1, ge=0, le=3, description="extra levels along sharp leading / trailing edges")
    max_background_cells: int = Field(60000, ge=1000, le=5_000_000)


class SolverSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    application: Literal["auto", "simpleFoam", "rhoSimpleFoam", "sonicFoam"] = "auto"
    turbulence_model: Literal["kOmegaSST"] = "kOmegaSST"
    iterations: int | None = Field(None, ge=10, le=100000, description="steady solvers; default from the preset")
    flow_throughs: float = Field(2.5, gt=0.0, le=50.0, description="sonicFoam: simulated passes over two body sizes")
    max_courant: float = Field(0.5, gt=0.0, le=5.0)
    n_procs: int = Field(1, ge=1, le=1024)


class SimulationSpec(BaseModel):
    """One aerodynamic simulation: flight condition, reference geometry, mesh and solver."""
    model_config = ConfigDict(extra="forbid")
    name: str = "custom"
    description: str = ""
    flight: FlightConditionSpec
    reference: ReferenceGeometry = ReferenceGeometry()
    mesh: MeshSettings = MeshSettings()
    solver: SolverSettings = SolverSettings()

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data):
        return ({k: v for k, v in data.items() if k not in ("regime", "application")}
                if isinstance(data, dict) else data)

    @model_validator(mode="after")
    def _check(self):
        if self.mesh.domain.symmetry and abs(self.flight.beta) > 1e-9:
            raise ValueError("a half model (symmetry) needs beta = 0")
        app = self.solver.application
        if app == "simpleFoam" and self.flight.mach >= 0.3:
            raise ValueError("simpleFoam is incompressible: use it below Mach 0.3")
        return self

    @computed_field
    @property
    def regime(self) -> SolverRegime:
        return self.flight.regime

    @computed_field
    @property
    def application(self) -> str:
        """The OpenFOAM application that will run: simpleFoam below Mach 0.3, rhoSimpleFoam to Mach
        1.3 (transonic pressure equation from Mach 0.7), sonicFoam above."""
        return choose_solver(self.flight.build(), self.solver.application)

    def condition(self) -> FlightCondition:
        return self.flight.build()

    def case_settings(self) -> CaseSettings:
        m, s, r = self.mesh, self.solver, self.reference
        return CaseSettings(
            preset=m.preset, surface_level=m.surface_level, layers=m.boundary_layer.max_layers,
            layer_expansion=m.boundary_layer.expansion_ratio, y_plus_target=m.boundary_layer.y_plus_target,
            iterations=s.iterations, upstream=m.domain.upstream, downstream=m.domain.downstream,
            lateral=m.domain.radial, symmetry=m.domain.symmetry, solver=s.application, n_procs=s.n_procs,
            edge_refinement=m.edge_refinement, max_background_cells=m.max_background_cells,
            flow_throughs=s.flow_throughs, max_courant=s.max_courant,
            reference_area=r.S_ref, reference_length=r.c_ref, reference_span=r.b_ref, cofr=r.moment_centre)


def _preset(name, description, **flight) -> SimulationSpec:
    return SimulationSpec(name=name, description=description, flight=FlightConditionSpec(**flight))


PRESET_SPECS: dict[str, SimulationSpec] = {p.name: p for p in [
    _preset("subsonic_cruise", "Level cruise at 6 km, Mach 0.6, small incidence.",
            altitude=6000.0, mach=0.6, alpha=2.0),
    _preset("transonic_maneuver", "Pull-up at 9 km, Mach 0.9, 6 degrees incidence.",
            altitude=9000.0, mach=0.9, alpha=6.0),
    _preset("supersonic_mach3_dash", "High-altitude dash at 18 km, Mach 3 (sonicFoam, time-accurate).",
            altitude=18000.0, mach=3.0, alpha=1.0),
    _preset("high_aoa_landing", "Approach at sea level, Mach 0.2, 14 degrees incidence (incompressible).",
            altitude=0.0, mach=0.2, alpha=14.0),
]}


def flight_preset(name: str, **overrides) -> SimulationSpec:
    """A copy of a built-in preset; ``overrides`` are top-level fields or flight fields."""
    if name not in PRESET_SPECS:
        raise KeyError(f"unknown preset {name!r}; known: {sorted(PRESET_SPECS)}")
    data = PRESET_SPECS[name].model_dump()
    for k, v in overrides.items():
        if k in FlightConditionSpec.model_fields:
            data["flight"][k] = v
        elif k in SimulationSpec.model_fields:
            data[k] = v.model_dump() if isinstance(v, BaseModel) else v
        else:
            raise KeyError(f"unknown field {k!r}")
    return SimulationSpec.model_validate(data)


__all__ = ["SolverRegime", "ReferenceGeometry", "FlightConditionSpec", "DomainSettings", "BoundaryLayerSettings",
           "MeshSettings", "SolverSettings", "SimulationSpec", "PRESET_SPECS", "flight_preset", "regime_of",
           "SONIC_FROM", "PRESETS"]
