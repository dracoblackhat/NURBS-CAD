"""Centre-of-gravity target."""
from __future__ import annotations

from pydantic import Field, field_validator

from .common import PositiveVec3, Schema, Vec3


class CgTarget(Schema):
    """Target CG and an axis-aligned tolerance box centred on it."""

    cg_target: Vec3
    tolerance: PositiveVec3 = Field(
        description="Half-widths [dx, dy, dz] of the box; a single number applies to all axes.")

    @field_validator("tolerance", mode="before")
    @classmethod
    def _broadcast(cls, v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return (v, v, v)
        return v

    @property
    def box_min(self) -> Vec3:
        return tuple(c - t for c, t in zip(self.cg_target, self.tolerance))

    @property
    def box_max(self) -> Vec3:
        return tuple(c + t for c, t in zip(self.cg_target, self.tolerance))

    def error(self, point) -> Vec3:
        """Signed offset of ``point`` from the target."""
        return tuple(float(p) - c for p, c in zip(point, self.cg_target))

    def contains(self, point) -> bool:
        return all(abs(e) <= t for e, t in zip(self.error(point), self.tolerance))
