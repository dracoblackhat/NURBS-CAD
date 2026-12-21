"""Structural simulation for the platform: linear static stress / displacement and modal
frequency analysis on quadratic tetrahedral meshes of Part Studio bodies."""
from .fea import MATERIALS, ModalResult, SimulationError, StaticResult, Study
from .mesh import TetMesh, mesh_shape

__all__ = ["Study", "StaticResult", "ModalResult", "SimulationError", "MATERIALS", "TetMesh", "mesh_shape"]
