"""aero_structural: automated OpenFOAM external aerodynamics, drag and airframe
skin stress for CAD airframes.

Units are SI throughout (m, N, Pa, kg); CAD input is converted on load.
Body frame: x aft, y starboard, z up.
"""
from .conditions import FlightCondition
from .geometry import Geometry, load_geometry
from .materials import MATERIALS, Material, get_material
from .loads import SurfaceLoad, map_to_shell
from .structure import StressStudy, StressResult, mesh_shell
from .estimate import drag_estimate
from .openfoam import CaseSettings, OpenFOAMRunner, write_case, find_openfoam, summarise, PRESETS
from .workbench import AeroStructuralStudy
from .schemas import SimulationSpec, FlightConditionSpec, ReferenceGeometry, MeshSettings, SolverSettings, \
    SolverRegime, PRESET_SPECS, flight_preset

__all__ = ["FlightCondition", "Geometry", "load_geometry", "MATERIALS", "Material", "get_material",
           "SurfaceLoad", "map_to_shell", "StressStudy", "StressResult", "mesh_shell", "drag_estimate",
           "CaseSettings", "OpenFOAMRunner", "write_case", "find_openfoam", "summarise", "PRESETS",
           "AeroStructuralStudy", "SimulationSpec", "FlightConditionSpec", "ReferenceGeometry", "MeshSettings",
           "SolverSettings", "SolverRegime", "PRESET_SPECS", "flight_preset"]
