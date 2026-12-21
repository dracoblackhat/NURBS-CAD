"""Top-level pipeline configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .cg import CgTarget
from .common import G0, Schema
from .loads import LoadCase
from .manufacturing import ManufacturingConstraints
from .materials import MaterialSpec
from .oml import Oml
from .packaging import (FeaSettings, PackagingSettings, PointMass, SlicingSettings,
                        TopOptSettings, VoidFillSettings)
from .structure import RibSparGrid
from .subsystems import Subsystem

SCHEMA_VERSION = 1


class PipelineConfig(Schema):
    """Everything the structural and packaging pipeline needs, validated once.

    The model is immutable and its ``fingerprint`` depends only on its
    content, so equal configs always identify the same run.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
    name: str = Field("untitled", min_length=1, max_length=80)
    oml: Oml
    cg: CgTarget
    subsystems: tuple[Subsystem, ...] = Field(min_length=1)
    grid: RibSparGrid
    material: MaterialSpec
    load_cases: tuple[LoadCase, ...] = Field(min_length=1)
    manufacturing: ManufacturingConstraints
    fixed_masses: tuple[PointMass, ...] = ()
    packaging: PackagingSettings = PackagingSettings()
    slicing: SlicingSettings = SlicingSettings()
    fea: FeaSettings = FeaSettings()
    topopt: TopOptSettings = TopOptSettings()
    void_fill: VoidFillSettings = VoidFillSettings()
    seed: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _cross_checks(self):
        for label, items in (("subsystem", self.subsystems), ("load case", self.load_cases),
                             ("fixed mass", self.fixed_masses)):
            names = [i.name for i in items]
            dup = sorted({n for n in names if names.count(n) > 1})
            if dup:
                raise ValueError(f"duplicate {label} name(s): {', '.join(dup)}")

        m, g = self.manufacturing, self.grid
        thin = {"rib_thickness": g.rib_thickness, "spar_thickness": g.spar_thickness,
                "skin_thickness": g.skin_thickness}
        if g.deck_spacing is not None:
            thin["deck_thickness"] = g.deck_thickness
        bad = [k for k, t in thin.items() if t < m.min_strut_thickness]
        if bad:
            raise ValueError(
                f"grid {', '.join(bad)} below manufacturing.min_strut_thickness "
                f"({m.min_strut_thickness:g} m)")

        if m.uses_additive and "additive" not in self.material.processes:
            raise ValueError(
                f"material '{self.material.name}' is not printable but "
                f"manufacturing.process is '{m.process}'")
        if m.process == "cnc_5axis" and "cnc" not in self.material.processes:
            raise ValueError(
                f"material '{self.material.name}' is additive-only but "
                "manufacturing.process is 'cnc_5axis'")
        return self

    # ---- deterministic views -------------------------------------------------
    def ordered_subsystems(self) -> tuple[Subsystem, ...]:
        """Placement order: priority, then name. Independent of input order."""
        return tuple(sorted(self.subsystems, key=lambda s: (s.priority, s.name)))

    def subsystem(self, name: str) -> Subsystem:
        for s in self.subsystems:
            if s.name == name:
                return s
        raise KeyError(name)

    def safety_factor(self, case: LoadCase) -> float:
        if case.safety_factor is not None:
            return case.safety_factor
        return self.manufacturing.min_yield_safety_factor

    def allowable_stress(self, case: LoadCase) -> float:
        return self.material.allowable_stress(self.safety_factor(case))

    def subsystem_mass(self, fill: float = 1.0) -> float:
        """Total subsystem mass, tanks at ``fill``."""
        return sum(s.mass(fill) for s in self.subsystems)

    def inertial_acceleration(self, case: LoadCase):
        """Body-axis acceleration felt by every mass, m/s^2."""
        return tuple(-n * G0 for n in case.load_factor)

    # ---- serialisation -------------------------------------------------------
    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=True)

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON; the run identity for every later stage."""
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @classmethod
    def from_file(cls, path: str | Path) -> "PipelineConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            return cls.model_validate(yaml.safe_load(text))
        return cls.model_validate_json(text)

    def to_file(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
