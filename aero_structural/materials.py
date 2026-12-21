"""Airframe materials (SI).  Room-temperature handbook values; composites are
quasi-isotropic laminate equivalents, good for sizing only."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Material:
    name: str
    E: float          # Pa
    nu: float
    rho: float        # kg/m^3
    yield_strength: float     # Pa (tension yield, or first-ply-failure allowable)
    ultimate_strength: float  # Pa

    def to_dict(self):
        return asdict(self)


MATERIALS = {m.name: m for m in [
    Material("AL7075-T6", 71.7e9, 0.33, 2810.0, 503e6, 572e6),
    Material("AL2024-T3", 73.1e9, 0.33, 2780.0, 345e6, 483e6),
    Material("AL6061-T6", 68.9e9, 0.33, 2700.0, 276e6, 310e6),
    Material("TI-6AL-4V", 113.8e9, 0.342, 4430.0, 880e6, 950e6),
    Material("STEEL-4130", 205e9, 0.29, 7850.0, 435e6, 670e6),
    Material("CFRP-QI", 55e9, 0.30, 1580.0, 400e6, 600e6),
    Material("GFRP-QI", 19e9, 0.28, 1900.0, 200e6, 300e6),
]}


def get_material(m) -> Material:
    if isinstance(m, Material):
        return m
    if isinstance(m, dict):
        return Material(**m)
    try:
        return MATERIALS[str(m).upper()]
    except KeyError:
        raise KeyError(f"unknown material {m!r}; known: {sorted(MATERIALS)}") from None
