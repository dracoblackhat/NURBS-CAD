"""Settings of the conformal packer and CG solver (stage 2)."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from .common import Name, Positive, Schema, Vec3


class PointMass(Schema):
    """Mass at a fixed location that the packer does not move (engine, payload, gear)."""

    name: Name
    mass: Positive
    position: Vec3


class SlicingSettings(Schema):
    """Settings of the Cartesian slicer and frame builder (stage 3)."""

    resolution: Positive = Field(
        0.004, description="In-plane sampling of every rib/spar section, m.")
    min_web_depth: Positive = Field(
        0.012, description="Ligaments narrower than this are removed from a plate, m.")
    cradle_width: Positive = Field(0.010, description="Saddle width along the body axis, m.")
    cradle_half_angle_deg: Annotated[float, Field(gt=10, le=90)] = 65.0
    rail_width: Positive = 0.010
    rail_height: Positive = 0.012
    fastener_diameter: Positive = Field(0.005, description="Hardpoint pilot hole, m.")
    lug_thickness: Positive = 0.004
    fuse: bool = Field(True, description="Boolean-fuse all parts into connected solids.")


class FeaSettings(Schema):
    """Settings of the shell mesh and the stress solve (stage 4)."""

    mesh_size: Positive = Field(0.05, description="Target element edge, m.")
    mesh_size_min: Positive = Field(0.008, description="Smallest element edge, m.")
    cap_width: Positive = Field(0.020, description="Rib/spar cap (flange) width on the skin, m.")
    cap_thickness: Positive = Field(0.003, description="Cap thickness, m.")
    hub_size: Positive = Field(0.008, description="Side of the square rib/spar joint post, m.")
    root_axis: Literal["x", "y"] = Field("y", description="Normal of the clamped root plane.")
    root_station: float | None = Field(
        None, description="Root plane position; default 0 if the OML spans it, else its "
                          "end nearest 0.")
    fuel_states: Literal["full_and_empty", "case", "all"] = Field(
        "full_and_empty", description="Fuel fills solved per load case: tank full and empty, "
                                      "the case's own fuel_fraction, or all three.")
    chordwise_centre: Annotated[float, Field(gt=0.1, lt=0.6)] = Field(
        0.3, description="Chord fraction of the centre of pressure of the lift distribution.")
    threads: Annotated[int, Field(ge=1, le=64)] = 4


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
