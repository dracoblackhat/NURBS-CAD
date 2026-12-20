# aero_structural

External aerodynamics, drag and airframe skin stress for CAD airframes: OpenFOAM
case generation and orchestration, an analytical fallback when OpenFOAM is not
installed, CFD-to-structure load mapping, shell stress with CalculiX, and
web-ready result export. Units are SI (m, N, Pa, kg). Body frame: x aft, y
starboard, z up; geometry is converted on load.

```python
from aero_structural import AeroStructuralStudy, flight_preset, ReferenceGeometry

spec = flight_preset("subsonic_cruise", reference=ReferenceGeometry(S_ref=0.77, c_ref=0.33, b_ref=2.4))
study = AeroStructuralStudy.from_spec("airframe.step", spec, "run1")   # writes run1/case
aero = study.run_cfd(on_iteration=print)      # OpenFOAM, or the panel fallback if it is absent
study.export_aero()                           # run1/export/aero_cp.glb, aero_mach.glb, ..., aero_fields.json
res = study.stress("AL7075-T6", thickness=0.0015, load_factor=1.5, total_mass=85.0)
study.export_stress(res)                      # stress_von_mises.glb, deflection_displacement.glb, ...
```

Command line and browser page:

```
python -m aero_structural run airframe.step --flight-preset transonic_maneuver --preset coarse --procs 8 \
       --material AL7075-T6 --thickness 1.5 --mass 85
python -m aero_structural case airframe.step --mach 0.5 --altitude 3000      # write the case only
python -m aero_structural serve --port 8020                                  # http://localhost:8020/aero/
```

Mount in the platform app with `app.include_router(aero_structural.api.router)` and
`aero_structural.api.mount_static(app)` (API under `/api/aero`, page under `/aero`).

## Modules

| File | Contents |
|---|---|
| `schemas.py` | Pydantic v2 `SimulationSpec` (flight, reference geometry, mesh, solver) and the flight envelope presets `subsonic_cruise`, `transonic_maneuver`, `supersonic_mach3_dash`, `high_aoa_landing` |
| `conditions.py`, `atmosphere.py` | ISA atmosphere, wind axes, Reynolds number, wall spacing |
| `geometry.py` | STEP / IGES / BREP / STL import, tagged patches, patch exchange format, reference areas |
| `openfoam_runner.py` | section 2 entry point: `generate_case`, async `OpenFOAMRun` / `run_case` with live residuals and CL, CD, Cm, cancellation |
| `post_aero.py` | section 3: `aero_report` (L, D, CL, CD, L/D, Cm, CD,p / CD,v, per-component drag) and Cp, local Mach, skin-friction contours on the display mesh |
| `openfoam/case.py` | case writer (blockMesh, snappyHexMesh, fields, numerics, function objects) |
| `openfoam/runner.py` | subprocess orchestration, residual streaming, native / bashrc / Docker |
| `openfoam/post.py` | coefficients, per-patch forces, residuals, sampled surface |
| `panel.py` | fallback: source panel method plus flat-plate friction |
| `loads.py` | surface loads and KD-tree / RBF mapping onto the structural mesh |
| `structure.py`, `fem/` | gmsh shell mesh, CalculiX S6 backend, built-in MITC3 shell solver, inertia relief |
| `export.py` | GLB with vertex colours and JSON fields |
| `api.py`, `frontend/` | FastAPI router and Three.js page |

## Case generator and runner

```python
from aero_structural.openfoam_runner import generate_case, OpenFOAMRun

generate_case("case", assembly, "transonic_maneuver")     # cq.Assembly, {name: body}, CAD file or Geometry
run = OpenFOAMRun("case")
async for ev in run.events():                              # stage | iteration | done | cancelled | error
    if ev["type"] == "iteration":
        print(ev["iter"], ev["residuals"], ev["Cl"], ev["Cd"], ev["Cm"])
# run.cancel() from any thread or task stops mpirun and every solver rank
```

Each named body of a `cadquery.Assembly` (nested locations applied) or of a `{name: shape}` dict becomes one
patch; names are sanitised (`Vertical Fin #1` gives `Vertical_Fin_1`). Bodies are fused into one outer skin
(`fuse=False` keeps them as overlapping closed bodies) and written as one multi-region ASCII STL,
`constant/triSurface/airframe.stl`, one `solid` per patch. Coefficients are read from the `forceCoeffs`
output as it is written and paired with the residuals of the same iteration. The same records feed the
`/api/aero/jobs/{id}/stream` events and the page.

## Drag breakdown and contours

```python
from aero_structural import aero_report
rep = aero_report("case", geometry)      # or study.report() after study.run_cfd()
print(rep.table())                        # rep.model_dump() is what /api/aero/jobs/{id}/report returns
```

Totals come from the `forceCoeffs` / `forces` function objects (mean over the last 20 % of iterations).
The wall fields `p` and `wallShearStress` are integrated separately and compared with them in
`rep.closure` (0.02 % of drag on the sample UAV). `CD_pressure` is form + lift-induced + wave drag together:
wall data cannot split these. `wave_drag_onset`, `mach_max` and `critical_cp` say whether the surface
flow is supersonic anywhere. Components are the tagged patches.

`study.export_aero()` also writes `display_cp.glb`, `display_mach.glb`, `display_cf.glb`, `display_cf_x.glb`
(vertex colours on the CAD display mesh, inverse-distance blend of the 4 nearest CFD wall faces) and
`display_fields.json` (raw per-vertex values, patch index per triangle, the report). Local Mach is the
isentropic edge Mach number from the wall pressure, not valid behind strong shocks. `cf_x` is the
streamwise skin friction; negative means reversed wall flow (separation).

## Solver selection

| Mach | Regime | Application | Notes |
|---|---|---|---|
| below 0.3 | `incompressible` | `simpleFoam` | steady RANS, k-omega SST |
| 0.3 to 1.3 | `compressible_transonic_supersonic` | `rhoSimpleFoam` | ideal gas, Sutherland; transonic pressure equation from Mach 0.7 |
| 1.3 to 5 | `compressible_transonic_supersonic` | `sonicFoam` | time-accurate, vanLeer schemes, fixed time step, coefficients averaged over the last fifth of the run |

The outer box is 10 body sizes upstream and to the sides and 20 downstream. The
background mesh is coarsened to `max_background_cells` and every refinement
level raised by the same amount, so the body resolution is set by the preset
alone. Prism layers grow from the surface cell towards the wall until the first
cell centre reaches `y_plus_target`. Sharp edges get `edge_refinement` extra
levels; curved leading edges are refined through `resolveFeatureAngle`.

Dictionaries use OpenFOAM.com (ESI) syntax. Checked against v2512; written for
v2312 and later. The OpenFOAM Foundation line (v11+) uses different application
names and dictionaries and is not supported. `$AERO_OPENFOAM_BASHRC` points at
an `etc/bashrc`; `$AERO_OPENFOAM_DOCKER` names a Docker image to run in instead.

## Tagged patch format

Other modules hand geometry over as a directory (or zip) of one ASCII or binary
STL per patch, in metres, plus `manifest.json`:

```json
{
  "format": "aero_structural.patches", "version": 1, "unit": "m",
  "frame": {"forward": [-1, 0, 0], "up": [0, 0, 1]},
  "patches": [
    {"name": "fuselage", "file": "fuselage.stl", "type": "wall"},
    {"name": "wing", "file": "wing.stl", "type": "wall"},
    {"name": "intake", "file": "intake.stl", "type": "engine_face", "mass_flow": 12.0},
    {"name": "nozzle", "file": "nozzle.stl", "type": "nozzle_exit", "mass_flow": 12.2, "total_temperature": 900.0}
  ],
  "zones": [
    {"name": "fan", "file": "fan_zone.stl", "type": "mrf", "origin": [0.4, 0, 0], "axis": [1, 0, 0], "rpm": 9000}
  ]
}
```

- The union of the patches must be watertight; each patch alone need not be.
- Names: a letter followed by letters, digits or underscores. `farfield` and
  `symmetry` are reserved. Suggested names: `fuselage`, `wing`, `taileron`,
  `fin`, `intake`, `nozzle`, `control_surfaces`.
- `type` is `wall` (default), `engine_face` (air leaves the domain into the
  engine at `mass_flow` kg/s) or `nozzle_exit` (gas enters at `mass_flow`, static
  temperature `temperature` or `total_temperature / 1.2`). Mass flows are for the
  full vehicle.
- `frame` gives the nose and up directions of the files; omit it for the body frame.
- A zone is a closed STL. `mrf` zones become a snappyHexMesh cell zone and an
  entry in `constant/MRFProperties` (`rpm` or `omega` in rad/s).
- Without a manifest every `*.stl` in the directory is a wall patch named after its file.

`Geometry.write_patches(dir)` writes this format; `load_geometry(dir)` reads it.
For a STEP file, patches come from `load_geometry(path, tags={"wing": [face indices]})`,
`parts={"wing": wing_shape}` (faces are matched to the part they lie on) or
`geom.tag(name, faces=..., box=...)`.

Forces are reported for the wall patches, in total and per patch. The momentum
of flow-through patches (ram drag, gross thrust) is not included.

## Structure

The skin is a thin shell on the CAD faces (gmsh triangles). `backend="calculix"`
promotes them to S6 shells and runs `ccx` (`$AERO_CCX` overrides the executable);
`backend="internal"` is a linear MITC3 shell solver in NumPy/SciPy;
`"auto"` uses CalculiX when it is installed and falls back if it fails. With no
supports the airframe is in free flight and the unbalanced load is reacted by
its inertia. `total_mass` smears systems, fuel and payload over the skin.

The reported peak is the von Mises stress exceeded on 0.1 % of the skin area,
next to the single-element maximum, because single facets at sharp trailing
edges are singular in a linear model.

## Limits

- The stress model is the skin alone at one thickness per region: no spars,
  ribs, stringers, joints or buckling check unless they are in the CAD as surfaces.
- The panel fallback is non-lifting potential flow with flat-plate friction. It
  has no lift, separation, base, induced or wave drag. Use it for pipeline tests.
- Wall functions are used throughout; draft meshes at flight Reynolds numbers
  give y+ in the thousands and the result says so.
- sonicFoam runs are short time-accurate runs on wall-function meshes. Shock
  positions and wave drag are indicative on the draft and coarse presets.
- One-way coupling: the deformed shape is not fed back to the flow.
