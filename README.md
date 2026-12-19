# cem_shape_opt.cad_io

Exact NURBS CAD I/O for NURBS-CAD (OpenCascade via OCP / cadquery). No tessellation anywhere.

```python
from cem_shape_opt.cad_io import *
m = load_cad("part.step")      # .step/.stp/.iges/.igs; load_cad(None) -> default smooth shell
p = m.patches[0]               # NurbsPatch: ctrlpts (nu,nv,3), weights, knots/mults, degrees, periodic flags, UV trims
x, layout = pack_control_points(m)            # (N,3) array for the JAX optimiser
m2 = unpack_control_points(m, x_new, layout)  # re-syncs control points shared across patch boundaries
export_step(m2, "part_opt.step")              # sewn closed solid, raises if not watertight
check_continuity(read_shape("part_opt.step")) # G0/G1/G2 metrics across edges and at poles
```

* Import: STEP/IGES -> B-Rep -> `BRepBuilderAPI_NurbsConvert` (analytic faces become exact rational B-splines) -> per-face `NurbsPatch`. Trimmed faces keep exact 2D B-spline trim loops (outer + holes).
* Default shell: single bicubic patch, periodic around the body (C2, no seam), clamped nose-to-tail with G2 poles. Superelliptic mid-body (`squareness`), elliptic near the poles.
* Export: patches -> faces (trimmed via pcurves where needed) -> sewing -> solid -> STEP AP214 (or `schema="AP242DIS"`).
* Continuity: G2 inside each patch comes from the B-spline itself (degree 3, simple knots). Across separate patches, only G0 is kept automatically (shared boundary control points); `check_continuity` measures G1/G2 so the optimiser can penalise it.

Run tests: `pip install -r requirements.txt && pytest -q tests`

## Part Studio (parametric modelling core)

`part_studio/` is the modelling core of the platform: multi-body Part Studios with a 2D constraint
solver, history-based features, direct editing of imports, variables and configurations.
Custom features are written in PartScript, a typed, unit-aware, sandboxed scripting language, and an MCP
server (`python -m part_studio.mcp_server`) lets Claude write, test and save them.
See [part_studio/README.md](part_studio/README.md). Tests: `pytest tests/test_part_studio*.py tests/test_assembly.py tests/test_script.py`.

## PDM: version control, collaboration, releases

`pdm/` keeps Part Studios and assemblies in versioned documents: automatic immutable history, versions,
branches, feature and geometry compare, three-way merge, a real-time collaboration hub (concurrent edits,
live cursors, comments, tasks, WebSocket server) and release management (revision schemes, approvals,
audit trail, automatic BOM). See [pdm/README.md](pdm/README.md). Tests: `pytest tests/test_pdm.py`.

## Drawings, simulation, rendering, data exchange

- [`drawing/`](drawing/README.md): associative 2D drawings (orthographic, section, detail and isometric views,
  dimensions, GD&T, surface finish, hole tables, BOM balloons) to SVG, PDF and DXF.
- [`simulation/`](simulation/README.md): linear static stress / displacement and modal frequency analysis.
- [`render/`](render/README.md): Render Studio, a physically based path tracer.
- [`part_studio/exchange.py`](part_studio/README.md#import-and-export): STEP, IGES, BREP, STL, OBJ, glTF / GLB, DXF,
  3DM; DWG through the ODA converter; proprietary formats through a pluggable translator.
