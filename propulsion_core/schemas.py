"""User-facing engine specification (Pydantic v2) and use-case presets.

``EngineSpec`` is the single input record of the module. It validates the
request, then translates it to the cycle architecture, cycle parameters and
hardware options the lower layers work with::

    spec = EngineSpec.preset("adaptive_supersonic")
    result = spec.design()          # cycle, geometry, guardrail warnings, modes
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .cycle import Architecture
from .design import design_point


class EngineArchitecture(str, Enum):
    LBP = "LBP"                              # 2-stream low-bypass, mixed exhaust
    HBP = "HBP"                              # 2-stream high-bypass, separate exhausts
    THREE_STREAM = "3STREAM_ADAPTIVE"        # 3-stream variable-cycle


class NozzleType(str, Enum):
    CONVERGENT = "convergent"
    CON_DI = "convergent_divergent"
    EJECTOR = "three_stream_ejector"


class OperatingMode(str, Enum):
    DASH = "high_thrust_dash"
    CRUISE = "high_efficiency_cruise"


_BLISK = re.compile(r"^(fan|adaptive|hpc|hpt|lpt)_[1-9]\d?$")
Stages = Field(None, ge=1, le=20, description="None sizes the count automatically")


class EngineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    name: str = "engine"
    architecture: EngineArchitecture = EngineArchitecture.LBP

    # mission and thrust
    target_thrust_n: float = Field(..., gt=500, le=6e5, description="uninstalled net thrust Fn [N]")
    altitude_m: float = Field(0.0, ge=0, le=25000)
    mach: float = Field(0.0, ge=0, le=3.0, description="flight Mach number M0")
    opr: float = Field(..., ge=4, le=70, description="overall pressure ratio")
    fpr: float = Field(..., ge=1.1, le=6.5, description="fan pressure ratio")
    tit_k: float = Field(..., ge=1000, le=2200, description="turbine inlet temperature [K]")
    afterburner: bool = False
    afterburner_temp_k: float = Field(2100.0, ge=1400, le=2400)

    # streams
    bpr1: float = Field(..., gt=0.02, le=18, description="primary bypass ratio (second stream)")
    bpr3: float = Field(0.3, ge=0, le=2.0, description="third-stream bypass ratio")
    fpr3: float = Field(1.8, ge=1.05, le=4.0, description="adaptive fan / flade pressure ratio")
    vabi_open: float = Field(1.0, ge=0.0, le=1.0, description="VABI open fraction")
    operating_mode: OperatingMode = OperatingMode.CRUISE
    dash_third_stream_fraction: float = Field(
        0.15, ge=0, le=1, description="share of BPR3 still flowing in high_thrust_dash")

    # hardware
    fan_stages: int | None = Stages
    adaptive_fan_stages: int | None = Stages
    hpc_stages: int | None = Stages
    hpt_stages: int | None = Field(None, ge=1, le=4)
    lpt_stages: int | None = Field(None, ge=1, le=12)
    blisk_stages: list[str] = Field(default_factory=list)
    stage_work_split: dict[Literal["fan", "adaptive", "hpc"], list[float]] = Field(
        default_factory=dict, description="share of the component's work per stage; empty = equal")
    hub_tip_ratio: float = Field(0.32, ge=0.2, le=0.7, description="fan inlet hub-to-tip ratio")
    nozzle_type: NozzleType = NozzleType.CON_DI
    fan_tip_speed: float | None = Field(None, ge=200, le=650, description="[m/s]")
    hpc_tip_speed: float | None = Field(None, ge=200, le=650, description="[m/s]")

    # turbine blades are single crystal; the LN2 inlet pre-cooler switches on by itself
    turbine_blade_material: Literal["single_crystal"] = "single_crystal"
    blade_metal_limit_k: float = Field(1373.0, ge=1100, le=1500, description="allowable blade metal temperature [K]")
    cooling_effectiveness: float = Field(0.60, ge=0.0, le=0.8, description="(T_gas - T_metal)/(T_gas - T_coolant)")
    precooler: Literal["auto", "off"] = "auto"

    # anything else the cycle accepts (efficiencies, losses, ...)
    cycle_overrides: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self):
        three = self.architecture is EngineArchitecture.THREE_STREAM
        if self.fpr >= self.opr:
            raise ValueError("FPR must be below OPR")
        if three and self.fpr3 >= self.fpr:
            raise ValueError("FPR3 (adaptive fan) must be below FPR")
        if self.architecture is EngineArchitecture.HBP and self.afterburner:
            raise ValueError("HBP has separate exhausts and cannot take an afterburner; use LBP or 3STREAM_ADAPTIVE")
        if self.nozzle_type is NozzleType.EJECTOR and not three:
            raise ValueError("three_stream_ejector needs architecture 3STREAM_ADAPTIVE")
        if self.afterburner and self.nozzle_type is NozzleType.CONVERGENT:
            raise ValueError("an afterburning engine needs a convergent_divergent or ejector nozzle")
        if self.adaptive_fan_stages is not None and not three:
            raise ValueError("adaptive_fan_stages applies to 3STREAM_ADAPTIVE only")
        if self.afterburner and self.afterburner_temp_k <= self.tit_k * 0.6:
            raise ValueError("afterburner temperature is too low to add heat")
        seen = set()
        for b in self.blisk_stages:
            if not _BLISK.match(b):
                raise ValueError(f"blisk stage '{b}' must look like fan_1, adaptive_1, hpc_1, hpt_1 or lpt_1")
            if b.startswith("adaptive") and not three:
                raise ValueError(f"blisk stage '{b}': adaptive fan stages exist only in 3STREAM_ADAPTIVE")
            if b in seen:
                raise ValueError(f"blisk stage '{b}' is listed twice")
            seen.add(b)
            comp, k = b.rsplit("_", 1)
            given = getattr(self, {"adaptive": "adaptive_fan_stages"}.get(comp, f"{comp}_stages"))
            if given is not None and int(k) > given:
                raise ValueError(f"blisk stage '{b}' does not exist: {comp} has {given} stages")
        if "adaptive" in self.stage_work_split and not three:
            raise ValueError("stage_work_split['adaptive'] applies to 3STREAM_ADAPTIVE only")
        for k, v in self.stage_work_split.items():
            if not v or min(v) <= 0:
                raise ValueError(f"stage_work_split['{k}'] needs positive values")
        bad = set(self.cycle_overrides) & {
            "alt", "mach", "thrust_req", "mdot", "opr", "fpr", "fpr3", "bpr", "bpr3", "tt4",
            "tt7", "vabi", "third_stream_open", "htr_fan", "t_metal_max", "phi_cool", "precool_auto"}
        if bad:
            raise ValueError(f"set {sorted(bad)} through the named fields, not cycle_overrides")
        return self

    # ------------------------------------------------------------ translation
    def third_stream_open(self, mode: OperatingMode | None = None) -> float:
        mode = mode or self.operating_mode
        return self.dash_third_stream_fraction if mode is OperatingMode.DASH else 1.0

    def to_cycle(self, mode: OperatingMode | None = None) -> tuple[Architecture, dict, dict]:
        """(architecture, cycle parameters, sizing options) for the lower layers."""
        three = self.architecture is EngineArchitecture.THREE_STREAM
        mixed = self.architecture is not EngineArchitecture.HBP
        arch = Architecture(
            streams=3 if three else 2, mixed=mixed, afterburner=self.afterburner,
            nozzle={NozzleType.CONVERGENT: "conv", NozzleType.CON_DI: "cd",
                    NozzleType.EJECTOR: "ejector"}[self.nozzle_type],
            sizing="thrust", bpr_input=mixed)
        p = dict(self.cycle_overrides)
        p.update(alt=self.altitude_m, mach=self.mach, thrust_req=self.target_thrust_n,
                 opr=self.opr, fpr=self.fpr, tt4=self.tit_k, bpr=self.bpr1,
                 htr_fan=self.hub_tip_ratio, t_metal_max=self.blade_metal_limit_k,
                 phi_cool=self.cooling_effectiveness,
                 precool_auto=1.0 if self.precooler == "auto" else 0.0)
        if self.afterburner:
            p["tt7"] = self.afterburner_temp_k
        if three:
            p.update(bpr3=self.bpr3, fpr3=self.fpr3, vabi=max(self.vabi_open, 1e-3),
                     third_stream_open=self.third_stream_open(mode))
        opts: dict = dict(blisks=list(self.blisk_stages))
        for k in ("fan_stages", "adaptive_fan_stages", "hpc_stages", "hpt_stages", "lpt_stages"):
            if getattr(self, k) is not None:
                opts[k] = getattr(self, k)
        if self.stage_work_split:
            three_ = self.architecture is EngineArchitecture.THREE_STREAM
            key = {"adaptive": "fan_front", "fan": "fan_rear" if three_ else "fan_front", "hpc": "hpc"}
            opts["work_split"] = {key[k]: list(v) for k, v in self.stage_work_split.items()}
        if self.fan_tip_speed is not None:
            opts["u_tip_fan"] = opts["u_tip_fan_hbpr"] = self.fan_tip_speed
        if self.hpc_tip_speed is not None:
            opts["u_tip_hpc"] = self.hpc_tip_speed
        return arch, p, opts

    def design(self, geometry: bool = True) -> dict:
        """Cycle, geometry and guardrail warnings. For a 3-stream engine the
        result also carries both operating modes at the same inlet air flow."""
        arch, p, opts = self.to_cycle()
        out = design_point(arch, p, opts, geometry)
        out["spec"] = self.model_dump(mode="json")
        if self.architecture is EngineArchitecture.THREE_STREAM:
            from dataclasses import replace
            fixed = replace(arch, sizing="mdot")
            modes = {}
            for m in OperatingMode:
                pm = {**p, "mdot": out["cycle"]["mdot"], "third_stream_open": self.third_stream_open(m)}
                c = design_point(fixed, pm, geometry=False)["cycle"]
                modes[m.value] = {k: c[k] for k in (
                    "thrust", "tsfc_mg", "specific_thrust", "fuel_flow", "bpr", "bpr3",
                    "m6", "m16", "npr9", "warnings")}
            out["modes"] = modes
        return out

    # ---------------------------------------------------------------- presets
    @classmethod
    def preset(cls, key: str) -> "EngineSpec":
        if key not in USE_CASES:
            raise KeyError(f"unknown preset '{key}'; choose from {sorted(USE_CASES)}")
        return cls(name=key, **USE_CASES[key]["spec"])


USE_CASES: dict[str, dict] = {
    "adaptive_supersonic": dict(
        label="Adaptive supersonic",
        note="3-stream variable cycle: supersonic cruise with a third stream for range and cooling.",
        spec=dict(architecture="3STREAM_ADAPTIVE", target_thrust_n=45e3, altitude_m=11000, mach=1.5,
                  opr=30, fpr=3.6, tit_k=1900, bpr1=1.2, bpr3=0.35, fpr3=2.0, vabi_open=1.0,
                  operating_mode="high_efficiency_cruise", nozzle_type="three_stream_ejector",
                  blisk_stages=["fan_1", "adaptive_1", "hpc_1"])),
    "supersonic_dash": dict(
        label="Supersonic dash",
        note="Low-bypass mixed turbofan with afterburner, sized for a Mach 1.8 dash.",
        spec=dict(architecture="LBP", target_thrust_n=90e3, altitude_m=11000, mach=1.8, opr=24,
                  fpr=3.4, tit_k=1850, bpr1=0.75, afterburner=True, afterburner_temp_k=2100,
                  nozzle_type="convergent_divergent", blisk_stages=["fan_1"])),
    "subsonic_cruise": dict(
        label="Subsonic cruise",
        note="High-bypass turbofan for long-range cruise at Mach 0.8.",
        spec=dict(architecture="HBP", target_thrust_n=25e3, altitude_m=10668, mach=0.8, opr=38,
                  fpr=1.55, tit_k=1650, bpr1=9.0, nozzle_type="convergent",
                  cycle_overrides=dict(e_f=0.91, pi_d=0.99, pi_n=0.99))),
    "high_altitude_uav": dict(
        label="High-altitude UAV",
        note="Small high-bypass turbofan for long endurance at 18 km.",
        spec=dict(architecture="HBP", target_thrust_n=3.5e3, altitude_m=18000, mach=0.6, opr=24,
                  fpr=1.6, tit_k=1450, bpr1=5.0, nozzle_type="convergent",
                  cycle_overrides=dict(pi_d=0.99, pi_n=0.99))),
}


def presets() -> dict[str, EngineSpec]:
    return {k: EngineSpec.preset(k) for k in USE_CASES}


ArchitectureName = Literal["LBP", "HBP", "3STREAM_ADAPTIVE"]
