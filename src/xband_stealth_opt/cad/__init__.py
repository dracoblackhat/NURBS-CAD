"""Exact NURBS CAD: import, evaluation, feature edges, export."""

from .edges import FeatureEdges, build_edges, classify_edges, edge_frames
from .evaluate import control_layout, eval_points, point_table
from .exporter import build_shape, check_continuity, export_step, fuse_solids, is_watertight, write_step_shape
from .importer import extract_patches, load_cad, make_default_shell, model_from_shape, read_shape
from .nurbs import (
    CadModel,
    NurbsPatch,
    TrimCurve,
    pack_control_points,
    shared_control_point_groups,
    sync_shared_control_points,
    unpack_control_points,
)

__all__ = [
    "CadModel", "NurbsPatch", "TrimCurve", "FeatureEdges",
    "load_cad", "read_shape", "extract_patches", "make_default_shell", "model_from_shape",
    "build_shape", "fuse_solids", "export_step", "write_step_shape", "is_watertight", "check_continuity",
    "pack_control_points", "unpack_control_points", "shared_control_point_groups", "sync_shared_control_points",
    "control_layout", "point_table", "eval_points", "build_edges", "edge_frames", "classify_edges",
]
