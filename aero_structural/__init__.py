"""aero_structural: automated OpenFOAM external aerodynamics, drag and airframe
skin stress for CAD airframes.

Units are SI throughout (m, N, Pa, kg); CAD input is converted on load.
Body frame: x aft, y starboard, z up.
"""
from .conditions import FlightCondition
from .geometry import Geometry, load_geometry, named_bodies
from .materials import MATERIALS, Material, get_material
from .loads import SurfaceLoad, map_to_shell
from .structure import StressStudy, StressResult, mesh_shell
from .estimate import drag_estimate
from .openfoam import CaseSettings, OpenFOAMRunner, write_case, find_openfoam, summarise, PRESETS
from .workbench import AeroStructuralStudy
from .schemas import SimulationSpec, FlightConditionSpec, ReferenceGeometry, MeshSettings, SolverSettings, \
    SolverRegime, PRESET_SPECS, flight_preset
from .openfoam_runner import OpenFOAMRun, generate_case, run_case
from .post_aero import AeroReport, aero_report
from .fsi_stress import AirframeStructure, FSIResult, FSIStress, make_material, run_fsi

__all__ = ["FlightCondition", "Geometry", "load_geometry", "FSIStress", "FSIResult", "AirframeStructure", "make_material", "run_fsi", "AeroReport", "aero_report", "named_bodies", "generate_case", "OpenFOAMRun", "run_case", "MATERIALS", "Material", "get_material",
           "SurfaceLoad", "map_to_shell", "StressStudy", "StressResult", "mesh_shell", "drag_estimate",
           "CaseSettings", "OpenFOAMRunner", "write_case", "find_openfoam", "summarise", "PRESETS",
           "AeroStructuralStudy", "SimulationSpec", "FlightConditionSpec", "ReferenceGeometry", "MeshSettings",
           "SolverSettings", "SolverRegime", "PRESET_SPECS", "flight_preset"]
