"""Outer mould line (OML) input: a CAD file or a parametric generator."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import Field, field_validator, model_validator

from .common import Positive, Schema, Vec3

_SUFFIX_FORMAT = {".step": "step", ".stp": "step", ".brep": "brep", ".brp": "brep"}
Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]


class OmlFile(Schema):
    """OML read from a STEP or BREP file."""

    kind: Literal["file"] = "file"
    path: Path
    format: Literal["step", "brep"] | None = Field(
        None, description="Inferred from the file suffix when omitted.")
    unit: Literal["m", "mm", "in"] = Field(
        "mm", description="Length unit of the file; geometry is scaled to metres.")
    forward: Axis = Field("-x", description="File axis that points out of the nose.")
    up: Axis = Field("+z", description="File axis that points up.")

    @model_validator(mode="after")
    def _check(self):
        inferred = _SUFFIX_FORMAT.get(self.path.suffix.lower())
        if self.format is None:
            if inferred is None:
                raise ValueError(
                    f"cannot infer CAD format from '{self.path.name}'; "
                    "use .step/.stp/.brep/.brp or set 'format'")
            object.__setattr__(self, "format", inferred)
        elif inferred is not None and inferred != self.format:
            raise ValueError(
                f"format '{self.format}' contradicts file suffix '{self.path.suffix}'")
        if self.forward[1] == self.up[1]:
            raise ValueError("'forward' and 'up' must be different axes")
        return self

    def resolved(self, base_dir: str | Path | None = None) -> Path:
        """Absolute path; relative paths are taken from ``base_dir``."""
        p = self.path
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return p.resolve()


class SweptWing(Schema):
    """Trapezoidal swept wing, lofted between NACA 4-digit root and tip sections.

    ``apex`` is the root leading-edge point.  ``span`` is tip to tip when
    ``symmetric`` (mirrored about the plane y = apex.y), otherwise root to tip.
    """

    span: Positive
    root_chord: Positive
    taper_ratio: Annotated[float, Field(gt=0, le=1)] = 1.0
    le_sweep_deg: Annotated[float, Field(gt=-80, lt=80)] = 0.0
    dihedral_deg: Annotated[float, Field(gt=-45, lt=45)] = 0.0
    tip_twist_deg: Annotated[float, Field(ge=-15, le=15)] = Field(
        0.0, description="Tip incidence relative to root; negative is washout.")
    root_airfoil: str = "naca0012"
    tip_airfoil: str | None = Field(None, description="Defaults to the root airfoil.")
    symmetric: bool = True
    apex: Vec3 = (0.0, 0.0, 0.0)
    n_sections: Annotated[int, Field(ge=2, le=64)] = 2

    @field_validator("root_airfoil", "tip_airfoil")
    @classmethod
    def _naca4(cls, v):
        if v is None:
            return v
        s = v.lower().replace(" ", "").replace("-", "")
        if not re.fullmatch(r"naca\d{4}", s) or s[-2:] == "00":
            raise ValueError(f"'{v}' is not a NACA 4-digit airfoil, e.g. 'naca2412'")
        return s

    @property
    def semi_span(self) -> float:
        return self.span / 2 if self.symmetric else self.span

    @property
    def tip_chord(self) -> float:
        return self.root_chord * self.taper_ratio

    @property
    def planform_area(self) -> float:
        return 0.5 * (self.root_chord + self.tip_chord) * self.span


class Fuselage(Schema):
    """Body of super-elliptic cross-sections: nose, constant section, tail.

    ``nose`` is the foremost point; the axis runs along +x (aft).
    """

    length: Positive
    max_width: Positive
    max_height: Positive
    nose_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.25
    tail_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.35
    section_exponent: Annotated[float, Field(ge=2, le=10)] = Field(
        2.0, description="Super-ellipse exponent: 2 is an ellipse, larger is boxier.")
    tail_upsweep_deg: Annotated[float, Field(ge=0, le=20)] = 0.0
    nose: Vec3 = (0.0, 0.0, 0.0)
    n_sections: Annotated[int, Field(ge=5, le=128)] = 21

    @model_validator(mode="after")
    def _check(self):
        if self.nose_fraction + self.tail_fraction > 1:
            raise ValueError("nose_fraction + tail_fraction must not exceed 1")
        return self


class ParametricOml(Schema):
    """OML built by the parametric generator from wings and/or a fuselage."""

    kind: Literal["parametric"] = "parametric"
    wings: tuple[SweptWing, ...] = ()
    fuselage: Fuselage | None = None

    @model_validator(mode="after")
    def _check(self):
        if not self.wings and self.fuselage is None:
            raise ValueError("parametric OML needs at least one wing or a fuselage")
        return self


Oml = Annotated[Union[OmlFile, ParametricOml], Field(discriminator="kind")]
