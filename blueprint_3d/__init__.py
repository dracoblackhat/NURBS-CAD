"""3-view blueprint modelling and visual-hull reconstruction."""
from .orthographic_tracer import (  # noqa: F401
    VIEW_AXES, BlueprintSet, BlueprintView, Calibration, MirrorCrossing, ReferenceImage,
    Spline2D, SplineContour, ViewName, auto_trace, depth_axis, edge_map, extract_silhouette_px,
    fit_contour, lift_to_3d, mirror_continuity, view_axes,
)
