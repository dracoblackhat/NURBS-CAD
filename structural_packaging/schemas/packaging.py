"""Settings of the conformal packer and CG solver (stage 2)."""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .common import Name, Positive, Schema, Vec3


class PointMass(Schema):
    """Mass at a fixed location that the packer does not move (engine, payload, gear)."""

    name: Name
    mass: Positive
    position: Vec3


class PackagingSettings(Schema):
    solve_voxels: Annotated[int, Field(ge=20_000, le=2_000_000)] = Field(
        150_000, description="Voxel budget of the grid the CG optimiser runs on.")
    export_voxels: Annotated[int, Field(ge=20_000, le=20_000_000)] = Field(
        1_500_000, description="Voxel budget of the grid used for the exported solids.")
    z_refinement: Annotated[float, Field(ge=1, le=8)] = Field(
        2.0, description="Vertical voxel size is the horizontal size divided by this.")
    max_evaluations: Annotated[int, Field(ge=1, le=200_000)] = 4000
    cg_margin: Annotated[float, Field(gt=0, le=1)] = Field(
        0.5, description="The solver aims inside this fraction of the tolerance box.")
    include_structure_estimate: bool = Field(
        True, description="Add skin and rib/spar web mass, before lightweighting, to the CG.")
