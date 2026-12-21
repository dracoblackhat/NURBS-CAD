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


class TopOptSettings(Schema):
    """Stage 5: SIMP topology optimisation of the rib and spar webs, and reconstruction."""

    cell_size: Positive | None = Field(
        None, description="Density cell edge, m. Default: twice slicing.resolution.")
    max_elements: Annotated[int, Field(ge=500, le=400_000)] = Field(
        80_000, description="Per plate; the cell is coarsened by whole multiples above this.")
    iterations: Annotated[int, Field(ge=5, le=1000)] = 80
    penal: Annotated[float, Field(ge=1, le=6)] = Field(3.0, description="SIMP exponent.")
    filter_radius: Positive | None = Field(
        None, description="Helmholtz filter radius, m. Default: max(min_strut_thickness, "
                          "2.5 cells).")
    beta_max: Annotated[float, Field(ge=1, le=64)] = Field(
        8.0, description="Final sharpness of the smoothed Heaviside projection.")
    rim_width: Positive = Field(
        0.010, description="Frozen band along the inner mould line (FLANGES_CAPS), m.")
    hub_width: Positive = Field(
        0.016, description="Frozen band along rib/spar crossings (JOINT_HUBS), m.")
    mount_pad: Positive = Field(
        0.020, description="Frozen radius around mount attachments and root lugs, m.")
    volume_fraction: Annotated[float, Field(gt=0.05, le=1)] | None = Field(
        None, description="Kept fraction of each plate. Default: 1 - target_mass_reduction.")
    stress_constraint: bool = True
    stress_p: Annotated[float, Field(ge=2, le=32)] = Field(
        8.0, description="Exponent of the p-norm stress aggregate.")
    overhang_filter: bool | None = Field(
        None, description="45 degree additive overhang filter. Default: on for additive "
                          "and hybrid processes.")
    move: Annotated[float, Field(gt=0, le=1)] = Field(0.2, description="MMA move limit.")
    solver: Literal["direct", "cg"] = Field(
        "direct", description="'direct': SciPy sparse factorisation behind a JAX custom "
                              "VJP. 'cg': matrix-free conjugate gradients in JAX.")
    workers: Annotated[int, Field(ge=1, le=64)] = Field(
        4, description="Plates optimised in parallel processes.")
    taubin_iterations: Annotated[int, Field(ge=0, le=500)] = 30
    min_pocket_area: Positive = Field(1.0e-4, description="Smallest pocket cut, m^2.")
    spline: bool = Field(True, description="Pocket outlines as periodic B-splines; "
                                           "False keeps the smoothed polylines.")


class VoidFillSettings(Schema):
    """Stage 6: expansion of conformal subsystems into the voids of the optimised frame."""

    voxel: Positive = Field(0.008, description="Cubic voxel of the local expansion grid, m.")
    max_voxels: Annotated[int, Field(ge=50_000, le=60_000_000)] = Field(
        12_000_000, description="Per subsystem; the voxel is enlarged above this.")
    reach: Positive = Field(
        0.30, description="Largest growth distance from the stage-2 body, along free paths, m.")
    cg_margin: Annotated[float, Field(gt=0, le=1)] = Field(
        0.9, description="Fraction of the CG tolerance box the expanded layout may use.")
    step_decimation: Annotated[int, Field(ge=1, le=8)] = Field(
        4, description="The STEP solids are faceted on a grid this many voxels coarse.")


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
