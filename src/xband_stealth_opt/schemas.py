"""Configuration schemas (Pydantic v2). A run is one :class:`RunConfig`, loadable from YAML or JSON."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Pol = Literal["HH", "VV", "HV", "VH"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class FrequencySweepConfig(_Base):
    """Frequencies and polarisations. Default: X band, 8 / 10 / 12 GHz, co-polarised."""

    frequencies_hz: List[float] = Field(default_factory=lambda: [8e9, 10e9, 12e9])
    polarizations: List[Pol] = Field(default_factory=lambda: ["HH", "VV"])

    @field_validator("frequencies_hz")
    @classmethod
    def _positive(cls, v):
        if not v or min(v) <= 0:
            raise ValueError("frequencies must be positive")
        return sorted(float(f) for f in v)

    @classmethod
    def linear(cls, start_hz: float, stop_hz: float, count: int, **kw) -> "FrequencySweepConfig":
        return cls(frequencies_hz=list(np.linspace(start_hz, stop_hz, count)), **kw)

    @property
    def f_max(self) -> float:
        return max(self.frequencies_hz)


class ThreatSectorConfig(_Base):
    """An azimuth / elevation sector the radar may look from, with an angular weight.

    Azimuth 0 is nose-on when the model's nose points along +x (set
    ``nose_azimuth_deg`` otherwise). ``weighting``: "uniform", or "cosine"
    (weight falls off as cos^``weight_power`` of the angle from the sector centre).
    ``bistatic_tx`` = (az, el) fixes a transmitter and treats the grid as receiver directions.
    """

    name: str = "frontal"
    az_min_deg: float = -45.0
    az_max_deg: float = 45.0
    az_step_deg: float = 1.0
    el_min_deg: float = -15.0
    el_max_deg: float = 15.0
    el_step_deg: float = 5.0
    nose_azimuth_deg: float = 0.0
    weighting: Literal["uniform", "cosine"] = "uniform"
    weight_power: float = 1.0
    weight: float = 1.0
    bistatic_tx: Optional[Tuple[float, float]] = None

    @model_validator(mode="after")
    def _ordered(self):
        if self.az_max_deg < self.az_min_deg or self.el_max_deg < self.el_min_deg:
            raise ValueError("sector max below min")
        if self.az_step_deg <= 0 or self.el_step_deg <= 0:
            raise ValueError("steps must be positive")
        return self

    def grids(self) -> Tuple[np.ndarray, np.ndarray]:
        def axis(lo, hi, step):
            n = int(round((hi - lo) / step)) + 1
            return np.linspace(lo, hi, max(n, 1))

        return axis(self.az_min_deg, self.az_max_deg, self.az_step_deg) + self.nose_azimuth_deg, axis(
            self.el_min_deg, self.el_max_deg, self.el_step_deg
        )

    def weights(self) -> np.ndarray:
        """(n_az, n_el) angular weights, normalised to mean 1."""
        az, el = self.grids()
        AZ, EL = np.meshgrid(az, el, indexing="ij")
        if self.weighting == "uniform":
            w = np.ones_like(AZ)
        else:
            a0, e0 = 0.5 * (az[0] + az[-1]), 0.5 * (el[0] + el[-1])
            c = np.cos(np.deg2rad(AZ - a0)) * np.cos(np.deg2rad(EL - e0))
            w = np.clip(c, 0.0, None) ** self.weight_power
        return w / w.mean()


class StealthDesignRules(_Base):
    """Shaping rules: planform alignment, chine wedge, tail cant."""

    planform_alignment_deg: List[float] = Field(default_factory=lambda: [45.0])
    alignment_tolerance_deg: float = 2.0
    chine_wedge_angle_deg: Tuple[float, float] = (15.0, 70.0)  # range of the chine morph's wedge-angle variable
    tail_cant_deg: Tuple[float, float] = (25.0, 38.0)  # allowed outward cant of the vertical tails
    symmetric: bool = True  # design variables on one half, mirrored about y = 0
    lock_overall_dimensions: bool = True  # keep length, span and height (true to scale)
    max_move_mm: Optional[float] = None  # cap on how far any surface point may move; None = unlimited
    hold_volume: bool = True
    volume_tolerance: float = 0.005  # enclosed volume may fall by at most this fraction
    dimension_tolerance: float = 0.001  # overall length, span and height may change by at most this fraction
    max_sweep_change_deg: float = 20.0  # how far an edge sweep may move from the original aircraft
    alignment_free_sweep_deg: float = 70.0  # edges swept more than this (tips, chines) are not aligned
    # ---- hard rules (geometry/stealth_rules.py), held as SLSQP constraints -------------------
    enforce: bool = True  # False: the rules are only reported
    priority: Literal["scale", "stealth"] = "stealth"  # which side wins a conflict, see effective()
    min_dihedral_deviation_deg: float = 25.0  # junction angles must stay this far from 90 deg
    min_fuselage_aspect: float = 2.2  # width / height of every fuselage station
    max_chine_angle_deg: float = 35.0  # included angle of the fuselage side edge
    fuselage_stations: int = 6
    max_flatten: float = 0.45  # largest fraction the fuselage depth may be squeezed by (width grows to hold area)
    los_az_deg: Tuple[float, float] = (-45.0, 45.0)  # threat cone for the intake line-of-sight rule
    los_el_deg: Tuple[float, float] = (-15.0, 15.0)
    los_step_deg: float = 7.5
    exhaust_el_deg: List[float] = Field(default_factory=lambda: [-5.0, -15.0, -30.0, -45.0])
    exhaust_az_step_deg: float = 30.0
    los_tolerance: float = 0.01  # largest visible fraction of a compressor / turbine face
    min_wall_clearance_m: float = 0.02  # skin to keep-in volume, on top of each volume's own clearance
    remove_external_stores: Optional[bool] = None  # None: only when priority is "stealth"

    def effective(self) -> "StealthDesignRules":
        """The rules as applied. With ``priority = "stealth"`` the true-to-scale limits that stop the
        hard rules being reached are lifted: no move budget, edge sweeps free to +-60 deg, external
        stores removed. Overall length, span and height and the volume are still held."""
        if self.priority != "stealth":
            return self.model_copy(update=dict(remove_external_stores=bool(self.remove_external_stores)))
        return self.model_copy(update=dict(
            max_move_mm=None, max_sweep_change_deg=max(self.max_sweep_change_deg, 60.0),
            remove_external_stores=True if self.remove_external_stores is None else self.remove_external_stores))


class KeepInBox(_Base):
    """Axis-aligned box the outer mould line must stay outside of (model units)."""

    name: str = "bay"
    center: Tuple[float, float, float]
    half_size: Tuple[float, float, float]
    clearance: float = 0.0


class AeroConstraints(_Base):
    """Aerodynamic limits held during optimisation, and internal keep-in volumes."""

    mach: float = 0.8
    altitude_m: float = 10000.0
    target_cl: float = 0.3
    min_lift_to_drag: Optional[float] = None  # absolute floor; None = hold the original's L/D (see below)
    max_lift_to_drag_loss: float = 0.02  # with no absolute floor: L/D may fall by at most this fraction
    min_chord_ratio: float = 0.6  # no chord of a lifting surface may shrink below this fraction of the original
    static_margin: Tuple[float, float] = (0.02, 0.15)  # fraction of the mean aerodynamic chord
    cg_x: Optional[float] = None  # centre of gravity station (model units); None = keep the baseline margin
    keep_in: List[KeepInBox] = Field(default_factory=list)


class SolverConfig(_Base):
    """Scattering solver settings."""

    nodes_per_wavelength: float = 6.0  # node spacing lambda / 6 at the highest frequency
    quadrature_order: int = 4
    tile: int = 32
    ptd: bool = True
    sharp_edge_deg: float = 20.0
    shadowing: bool = True
    visibility_resolution: int = 1024
    two_bounce: bool = False
    bounce_grid: int = 256
    shadow_width: float = 0.0  # > 0: smooth lit / shadow switch (use ~0.05 when optimising)
    max_elements: int = 2**22  # memory knob: nodes x frequencies x angles held at once
    workers: int = 1
    devices: Optional[List[str]] = None  # e.g. ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    material: Optional[str] = None  # preset spec for the whole skin, e.g. "magram:thickness_mm=1.5"
    ram_zones: dict[int, str] = Field(default_factory=dict)  # patch index -> preset spec


class RcsGoal(_Base):
    """The radar cross section the user asks for, over the threat sectors, frequencies and
    polarisations of the run. The optimiser stops at the first design that meets every value
    given here and every constraint; with nothing given it runs to convergence."""

    mean_dbsm: Optional[float] = None  # sector mean at or below this
    peak_dbsm: Optional[float] = None  # largest single look angle at or below this
    reduction_db: Optional[float] = None  # sector mean this many dB below the original aircraft

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.mean_dbsm, self.peak_dbsm, self.reduction_db))


FaceTag = Literal["PEC", "RAM", "COATED_CANOPY", "FSS_RADOME", "ABSORBING_CAVITY", "PORT_LOAD",
                  "ARRAY_APERTURE", "COMPRESSOR_FACE", "TURBINE_FACE"]


class BoundaryConditions(_Base):
    """Electromagnetic boundary condition of every tagged face and edge (em/materials_and_bc.py).
    Untagged faces keep ``solver.material`` / ``solver.ram_zones`` (perfect conductor by default)."""

    face_tags: dict[int, FaceTag] = Field(default_factory=dict)  # face index -> tag
    ram_material: str = "magram:thickness_mm=1.5"  # layer stack of faces tagged RAM
    ram_edge_taper: bool = False  # impedance taper along leading / trailing edges and chines
    ram_edge_families: List[Literal["leading", "trailing", "chine", "tip"]] = Field(
        default_factory=lambda: ["leading", "trailing", "chine"])
    taper_distance_m: float = 0.10  # d_taper: the taper reaches this far in from the edge
    edge_impedance: float = 1.0  # normalised surface impedance at the edge (1 = matched to free space)
    edge_floor_db: float = -15.0  # most the taper may cut the edge-diffraction amplitude by
    canopy_sheet_resistance: float = 10.0  # ohm / square
    radome_passband_hz: Tuple[float, float] = (9.2e9, 9.8e9)  # the aircraft's own radar band
    radome_order: int = 3
    cavity_loss_db: float = 20.0  # extra two-way loss of a duct termination (stand-in for multi-bounce absorption)
    sealed_seams: List[Tuple[int, int]] = Field(default_factory=list)  # face pairs whose shared edge does not diffract

    @property
    def active(self) -> bool:
        return bool(self.face_tags) or self.ram_edge_taper or bool(self.sealed_seams)


class ObjectiveWeights(_Base):
    """J = w_mean * log10(mean sigma) + w_peak * peak sigma [dBsm / 10] + w_alignment * edge-alignment penalty."""

    w_mean: float = 1.0
    w_peak: float = 0.3
    w_alignment: float = 0.5


class RunConfig(_Base):
    cad_file: Optional[Path] = None
    length_unit: Literal["mm", "cm", "m", "in"] = "mm"
    nose_axis: str = "auto"  # model axis the nose points along, e.g. "+x" or "-z"; "auto" guesses
    up_axis: str = "auto"
    patch_tags: dict[int, str] = Field(default_factory=dict)  # face index -> "fuselage" / "wing" / "tail"
    sweep: FrequencySweepConfig = Field(default_factory=FrequencySweepConfig)
    sectors: List[ThreatSectorConfig] = Field(default_factory=lambda: [ThreatSectorConfig()])
    rules: StealthDesignRules = Field(default_factory=StealthDesignRules)
    aero: AeroConstraints = Field(default_factory=AeroConstraints)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    objective: ObjectiveWeights = Field(default_factory=ObjectiveWeights)
    goal: RcsGoal = Field(default_factory=RcsGoal)
    boundary: BoundaryConditions = Field(default_factory=BoundaryConditions)
    max_iterations: int = 60
    checkpoint_every: int = 5  # write an intermediate STEP file every this many iterations (0 = never)
    ffd_shape: Optional[Tuple[int, int, int]] = (5, 5, 3)  # free-form cage points (length, span, height); None = off
    chine_stations: int = 4
    peak_norm: float = 8.0  # the peak term is the p-norm of sigma over the sector with this p
    output_dir: Path = Path("runs/latest")

    @property
    def length_scale(self) -> float:
        return {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}[self.length_unit]

    @classmethod
    def load(cls, path) -> "RunConfig":
        import json

        import yaml

        text = Path(path).read_text()
        data = json.loads(text) if str(path).lower().endswith(".json") else yaml.safe_load(text)
        return cls.model_validate(data or {})

    def save(self, path) -> None:
        import yaml

        Path(path).write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
