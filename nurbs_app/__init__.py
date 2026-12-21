"""The platform app: one server and one shell page for every tool.

    python -m nurbs_app            # http://127.0.0.1:8000

The browser CAD (Part Studio) is the home page; the analysis and design tools
are modules next to it, each served from its own package:

    /cad/          Part Studio            (nurbs_app.cad_api  -> part_studio)
    /cem/          RCS + shape optimiser  (webapp             -> cem_shape_opt, blueprint_3d)
    /propulsion/   engine design          (propulsion_core)
    /aero/         drag + skin stress     (aero_structural)
    /structural/   structure + packaging  (structural_packaging)
"""
from .server import create_app, main  # noqa: F401
