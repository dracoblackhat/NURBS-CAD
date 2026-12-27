"""Small exact test bodies: flat sheets, plates, spheres, wedges, dihedrals."""

from __future__ import annotations

import numpy as np

from .importer import model_from_shape
from .nurbs import CadModel, NurbsPatch

__all__ = ["flat_patch", "plate", "sphere", "wedge", "dihedral", "box"]


def flat_patch(p00, p10, p01, p11) -> NurbsPatch:
    """Bilinear sheet through four corners; the normal is (p10 - p00) x (p01 - p00)."""
    P = np.array([[p00, p01], [p10, p11]], float)
    one = np.array([0.0, 1.0])
    two = np.array([2, 2])
    return NurbsPatch(1, 1, P, np.ones((2, 2)), one, one.copy(), two, two.copy())


def plate(lx: float, ly: float, z: float = 0.0, center=(0.0, 0.0)) -> CadModel:
    """Open rectangular sheet in the plane z, normal +z."""
    cx, cy = center
    p = flat_patch((cx - lx / 2, cy - ly / 2, z), (cx + lx / 2, cy - ly / 2, z),
                   (cx - lx / 2, cy + ly / 2, z), (cx + lx / 2, cy + ly / 2, z))
    return CadModel(patches=[p], source="plate")


def dihedral(a: float, b: float) -> CadModel:
    """Two a x b sheets at 90 degrees, fold along z, opening towards +x +y."""
    A = flat_patch((0, 0, 0), (a, 0, 0), (0, 0, b), (a, 0, b))
    B = flat_patch((0, 0, 0), (0, a, 0), (0, 0, b), (0, a, b))
    return CadModel(patches=[A, B], source="dihedral")


def sphere(radius: float) -> CadModel:
    import cadquery as cq

    return model_from_shape(cq.Workplane().sphere(radius).val().wrapped, "sphere")


def box(lx: float, ly: float, lz: float) -> CadModel:
    import cadquery as cq

    return model_from_shape(cq.Workplane().box(lx, ly, lz).val().wrapped, "box")


def wedge(depth: float, length: float, interior_deg: float = 30.0) -> CadModel:
    """Closed triangular prism: apex edge along z through the origin, pointing
    at +x, faces ``depth`` long, edge ``length`` long."""
    import cadquery as cq

    h = np.deg2rad(interior_deg / 2)
    pts = [(0.0, 0.0), (-depth * np.cos(h), depth * np.sin(h)), (-depth * np.cos(h), -depth * np.sin(h))]
    return model_from_shape(cq.Workplane("XY").polyline(pts).close().extrude(length).val().wrapped, "wedge")
