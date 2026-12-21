"""Structural materials and presets.

Preset values are typical room-temperature handbook figures for sizing
studies.  They are not design allowables; use a custom ``Material`` with
qualified data (MMPDS, supplier lot data) for anything load-bearing.
"""
from __future__ import annotations

import re
from typing import Annotated, Literal, Union

from pydantic import BeforeValidator, Field, model_validator

from .common import Positive, Schema

Process = Literal["additive", "cnc"]


class Material(Schema):
    name: str = Field(min_length=1)
    density: Positive = Field(description="kg/m^3")
    youngs_modulus: Positive = Field(description="Pa")
    poisson_ratio: Annotated[float, Field(gt=0, lt=0.5)]
    yield_strength: Positive = Field(description="0.2% proof stress, Pa")
    ultimate_strength: Positive = Field(description="Pa")
    processes: tuple[Process, ...] = Field(("additive", "cnc"), min_length=1)
    condition: str = ""

    @model_validator(mode="after")
    def _check(self):
        if self.ultimate_strength < self.yield_strength:
            raise ValueError("ultimate_strength must not be below yield_strength")
        return self

    @property
    def shear_modulus(self) -> float:
        return self.youngs_modulus / (2 * (1 + self.poisson_ratio))

    def allowable_stress(self, safety_factor: float) -> float:
        return self.yield_strength / safety_factor


MATERIAL_PRESETS: dict[str, Material] = {
    "Ti-6Al-4V": Material(
        name="Ti-6Al-4V", density=4430.0, youngs_modulus=113.8e9, poisson_ratio=0.342,
        yield_strength=880e6, ultimate_strength=950e6,
        processes=("additive", "cnc"), condition="annealed (Grade 5)"),
    "AlSi10Mg": Material(
        name="AlSi10Mg", density=2670.0, youngs_modulus=70e9, poisson_ratio=0.33,
        yield_strength=230e6, ultimate_strength=345e6,
        processes=("additive",), condition="LPBF, stress relieved"),
    "Inconel 718": Material(
        name="Inconel 718", density=8190.0, youngs_modulus=200e9, poisson_ratio=0.29,
        yield_strength=1100e6, ultimate_strength=1375e6,
        processes=("additive", "cnc"), condition="solution treated and aged"),
    "Al 7075-T6": Material(
        name="Al 7075-T6", density=2810.0, youngs_modulus=71.7e9, poisson_ratio=0.33,
        yield_strength=503e6, ultimate_strength=572e6,
        processes=("cnc",), condition="T6 plate"),
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_ALIASES = {_key(k): k for k in MATERIAL_PRESETS}
_ALIASES.update({"ti64": "Ti-6Al-4V", "in718": "Inconel 718", "7075t6": "Al 7075-T6",
                 "aa7075t6": "Al 7075-T6", "inconel": "Inconel 718"})


def get_material(name: str) -> Material:
    """Preset by name; case, spaces and dashes are ignored ('ti6al4v', 'IN718')."""
    try:
        return MATERIAL_PRESETS[_ALIASES[_key(name)]]
    except KeyError:
        raise ValueError(
            f"unknown material preset '{name}'; available: {', '.join(MATERIAL_PRESETS)}"
        ) from None


def _resolve(v):
    return get_material(v) if isinstance(v, str) else v


#: Field type that accepts a preset name or a full ``Material`` definition.
MaterialSpec = Annotated[Material, BeforeValidator(_resolve)]
