# NURBS-CAD platform: one app (`nurbs_app/`)

Every tool in this repository behind one server and one navigation bar. The browser CAD (Part Studio) is the
home page; the analysis and design tools are modules next to it.

```bash
pip install -r requirements.txt
python -m nurbs_app                                  # http://127.0.0.1:8000  (this machine only)
python -m nurbs_app --host 0.0.0.0 --token <secret>  # serve the LAN; token asked once in the browser
```

| Tab | Page | Package | Needs |
|---|---|---|---|
| Part Studio (home) | `/cad/` | `nurbs_app.cad_api` over `part_studio` | OpenCascade (cadquery) |
| RCS and shape | `/cem/` | `webapp` over `cem_shape_opt`, `blueprint_3d` | JAX |
| Aero and skin stress | `/aero/` | `aero_structural` | OpenFOAM optional (panel fallback), CalculiX for stress |
| Structure and packaging | `/structural/` | `structural_packaging` | Gmsh, CalculiX |
| Propulsion | `/propulsion/` | `propulsion_core` | JAX |

* **One workspace**: `NURBS_CAD_DATA` (default `./workspace`) holds every tool's files: `cad/` (Part Studio
  documents), `models/` (RCS), `aero/`, `structural/`, `propulsion/`.
* **Part Studio page**: documents, feature tree (edit, suppress, reorder, roll back, delete, undo), a form for
  every feature of the engine including the bundled PartScript generators, sketches drawn in the view, face
  picking (click a face to get its persistent name), import (STEP, IGES, BREP, STL, OBJ, glTF, 3DM), export, and
  **Send to RCS**, which puts the current model in the RCS tool's model list. A failed feature is shown in the tree
  with the engine's message and the rest of the model stands.
* **A tool that cannot load** (missing package) is greyed out in the bar with the reason; the others still run.
  `GET /api/platform/tools` reports this and which external solvers were found. CalculiX is found under
  Homebrew's versioned name (`ccx_2.23`) and passed to the tools that need it.
* The per-tool commands (`python -m webapp`, `python -m propulsion_core`, `python -m aero_structural serve`,
  `python -m structural_packaging.cli serve`) still work on their own.
* **Not in the app yet** (engines exist, no page): assemblies and mates, a PartScript editor, sketch drawing with
  the mouse and constraint editing, configurations, PDM (versions, branches, live collaboration; the hub is served
  at `/pdm` but nothing uses it), drawings, the Part Studio FEA (`simulation/`), Render Studio, material stacks,
  PO-IBC / MoM-IBC solver choice, radar visibility goals and joint shape + thickness optimisation (CLI only:
  `python main.py`). Only Part Studio to RCS is wired as a hand-off; other tools exchange files by export / import.
* Tests: `pytest -q tests/test_nurbs_app.py`.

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

# cem_shape_opt.curved_cem

Physical Optics RCS directly on the exact NURBS patches (JAX, differentiable w.r.t. control points). No facets.

```python
import numpy as np, jax, jax.numpy as jnp
from cem_shape_opt.cad_io import load_cad, pack_control_points
from cem_shape_opt import curved_cem as cc

m = load_cad("part.step")                      # OCC geometry is in mm -> length_scale=1e-3
f = np.linspace(1e9, 18e9, 35)
AZ, EL = np.meshgrid(np.arange(0, 360, 1.0), [-10, 0, 10], indexing="ij")
q = cc.build_quadrature(m, f.max(), length_scale=1e-3)   # Gauss-Legendre, cells <= lambda_min/2
r = cc.monostatic_rcs(m, f, AZ, EL, quad=q)    # r.sigma: (F, n_az, n_el, 2, 2) m^2 [rx, tx], 0=H 1=V
r.pol_dbsm("VV")
b = cc.bistatic_rcs(m, f, inc_az=0, inc_el=0, az=AZ, el=EL, quad=q)

# gradient for shape optimisation
x, layout = pack_control_points(m)
sig = cc.make_monostatic_fn(q, f, AZ.ravel(), EL.ravel())
grad = jax.grad(lambda x: jnp.mean(sig(x)))(x)
```

* Per node: exact S(u,v), analytic S_u, S_v (rational quotient rule), unit normal, area Jacobian |S_u x S_v|. Periodic and rational patches supported; trimmed faces masked with their exact trim loops.
* PO current J = 2 n x H_inc on the lit side (hard switch, or `shadow_width>0` for a smooth sigmoid when optimising).
* Validated against closed-form PO: flat plate pattern (<0.05 dB), sphere vs frequency (<0.05 dB), cylinder broadside, bistatic specular peak; quadrature convergence and finite-difference gradient checks in `tests/test_curved_cem.py`.
* Not included (PO limits): edge diffraction, creeping waves, multi-bounce, occlusion of one part by another.
* Cost: nodes ~ 36 per (lambda/2)^2 of surface at f_max. 2 m body at 18 GHz = 3.1 M nodes; 18 freqs x 91 angles ~ 65 s on one CPU, far less on GPU. Memory capped by `max_elements`.

# cem_shape_opt.shape_optimizer

Differentiable smooth shape readjustment: moves outer-surface NURBS control points to cut PO backscatter over chosen frequency/angle sectors, without entering internal keep-in volumes and keeping the surface fair and G2. `jax.value_and_grad` through the exact NURBS + PO integral, SciPy L-BFGS-B, augmented Lagrangian for the keep-ins.

```python
import numpy as np
from cem_shape_opt.cad_io import load_cad
from cem_shape_opt import shape_optimizer as so

m = load_cad("hull.step")                                    # mm
sectors = [
    so.Sector(freqs=np.linspace(8e9, 12e9, 5), az=np.arange(60, 121, 2), el=[-10, 0, 10]),           # mean energy
    so.Sector(freqs=[10e9], az=np.arange(-30, 31, 1), aggregate="max", softmax_db=2.0, weight=2.0),  # worst lobe
]
keep = [so.KeepInBox(center=[900, 0, 0], half_size=[300, 150, 80]),     # electronics bay
        so.KeepInCylinder([200, 0, 0], [1800, 0, 0], radius=60),        # spar / cable run
        so.keep_in_from_cad("mount.step", spacing=5.0)]                 # any component STEP
r = so.optimize_shape(m, sectors, param="ffd", keep_ins=keep, clearance=10.0,
                      length_scale=1e-3, max_iter=150, verbose=True)
r.reduction_db, r.min_clearance_after, r.fairness
r.export_step("hull_opt.step")
```

* **Optimisers** (`method=`), both fed by one jitted `jax.value_and_grad` reverse sweep per evaluation (control points -> r, n, |r_u x r_v| -> PO Gauss-Legendre -> scalar loss, all `jax.numpy`):
  * `"L-BFGS-B"` (default): box bounds, augmented Lagrangian for keep-ins. Scales to thousands of variables.
  * `"SLSQP"`: true constraints. Box bounds, one KS-aggregated inequality per keep-in volume, exact-C2 edges, optional `fair_max` cap on bending energy; Jacobians from `jax.jacrev`. Best below ~1000 variables.
  * `fix_volume=True`: enclosed volume held (SLSQP: equality V/V0 = 1; L-BFGS-B: penalty `w_volume`). `disp_bounds=(lo, hi)`: box bounds on the design displacements in model units (both backends).
  * SLSQP `strict_seams`: seams that are not parametrically C2 get G1/G2 inequality constraints (`seam_g1_tol_deg`, `seam_g2_tol`); L-BFGS-B folds the same measures into the objective (`w_g1`, `w_g2`).
  * Convergence log: `r.iterations` holds iteration, objective, `grad_norm` (||∇J||), `constraint_violation` and `volume_error` per quasi-Newton step; also sent to `logging` (INFO), printed with `verbose=True`, written as CSV with `log_path="conv.csv"`. `export_path="hull_opt.step"` writes the optimised control points back through the B-Rep/STEP exporter.
  * Gradient checks: `tests/test_shape_optimizer.py` verifies AD gradients with `jax.test_util.check_grads` and central differences to 1e-5 relative (dJ/dP, full objective, constraints).
  * Augmented Lagrangian (L-BFGS-B + keep-ins): per-sample multipliers; each outer stage solves the inner problem, then stops if the max violation is under `violation_tol`, updates the multipliers if the violation fell to `sufficient_decrease` (0.25) of the previous, or multiplies mu by `mu_growth` (10) if it stalled. Stages are in `r.al_log`.
  * Safeguards: keep-in SDF sampled on a uniform (u,v) grid (`constraint_samples_per_span`, default 16) plus the patch edges, not the quadrature nodes; mu capped at `mu_max` (1e6); the start shape is checked against the clearance first (warning, `r.initial_feasible`, or `require_feasible_start=True` to raise).
  * Raw sensitivity: `f, P0 = so.rcs_value_and_grad(m, sectors, length_scale=1e-3); J, dJ_dP = f(P0)`.
* **Parameterisations** (`param=`): `"ffd"` (default; cubic B-spline FFD lattice `param_kw=dict(lattice=(8,5,5), axes=(1,2), fixed_layers=1, max_disp=...)`), `"direct"` (control-point offsets along the surface normal, `direction="outward"` to only add material), `"direct_xyz"`. All are linear in the design vector; coincident control points (shared edges, poles) always move together.
* **Sectors**: monostatic or `bistatic=(inc_az, inc_el)`, any pol pairs (`"HH","VV","HV","VH"`), `aggregate="mean"` (10 log10 mean sigma) or `"max"` (soft max in dB). Objective is the weighted dB change from the start.
* **Keep-in** (all SDFs are `jax.numpy`, no CAD kernel call in the loop):
  * Closed-form primitives: `KeepInBox` (oriented), `KeepInSphere`, `KeepInCylinder`, `KeepInCapsule`; `KeepInUnion(members, blend=...)` for a hard or smooth (logsumexp) union.
  * Arbitrary internal part: `keep_in_from_cad("part.step", spacing)` samples the STEP once into an oriented point cloud (`KeepInCloud`): d(r) = (r - q) . n blended over the nearest cloud points with softmax weights, so the gradient does not jump when the nearest neighbour switches. Near-exact off flat faces, error ~spacing^2 x curvature on curved ones, reads closer than the truth off sharp edges (safe side). `kind="spheres"` gives the older union-of-spheres `KeepInPoints`.
  * Surface samples must stay `clearance` outside. The optimisation grid pads the clearance for the sample spacing. After optimising, a 3x denser check grid is tested and the design is pulled back along the straight path from the start if needed (`feasibility_scale` < 1), so the returned shape never intrudes when the start was clear.
* **Smoothness / G2**:
  * Inside patches: B-spline (degree 3) is C2; thin-plate bending energy of the displacement (`w_fair`) suppresses ripples.
  * Shared patch edges that start parametrically C2 are kept **exactly** C2 (design restricted to the null space of the edge constraints). Other shared edges: penalties on normal-angle (`w_g1`) and normal-curvature jumps (`w_g2`) beyond their initial values.
  * Degenerate poles: FFD moves the three pole rows with the local affine part of the deformation; `"direct"` freezes them. Tangent plane and curvature at poles are preserved.
* Gradients use a smooth lit/shadow switch (`shadow_width=0.02`); reported before/after numbers use the hard PO switch.
* The PO quadrature is built once on the initial geometry; for very large deformations re-run starting from the result.
* PO limits still apply (no edge diffraction, creeping waves, multi-bounce): verify final designs with a full-wave or PO+PTD solver.

# CLI runner (`main.py`)

```bash
python main.py --input model.step --freq-ghz 2.0 10.0 16.0 --az-range -30 30 --output optimized_model.step
```

Loads the STEP/IGES (mm), computes hard-shadow PO backscatter over the azimuth sector (HH+VV, `--el` cuts), readjusts the outer NURBS surface (one equally weighted objective term per frequency), re-evaluates on the new geometry, prints a per-frequency before/after table (sector mean and peak dBsm, deltas, broadband row, keep-in clearance) and writes a closed-solid STEP.

* Keep-ins (mm): `--keep-in-box CX CY CZ HX HY HZ`, `--keep-in-sphere`, `--keep-in-cylinder`, `--keep-in-step part.step` (all repeatable), `--clearance`. With none given, a central box at `--keep-in-auto 0.5` x the half extents is used.
* Optimiser: `--param ffd|direct|direct_xyz`, `--max-iter`, `--max-disp`, `--quad-order`, `--cell-size`. `--no-optimize` only analyses. `--json summary.json` saves the numbers.
* Cost: quadrature is sized for the highest frequency. 600 mm shell, 2/10/16 GHz, -30..30 deg: ~75 s on 4 CPU for ~10 dB. Multi-metre bodies at 16+ GHz need a GPU.
* Note: `default_shell.step` in the repo is the default shell written in metres-as-mm (2 mm long); use a real-scale model for meaningful numbers.

Verification: `tests/test_cem_optimizer.py` checks exact normals/tangents and PO RCS against closed-form theory on an independent rational NURBS sphere (broadband, 0.05 dB) and a cylinder (exact PO 0.05 dB, textbook asymptotic 0.3 dB), then runs the full CLI loop on a 600 mm STEP shell: valid closed STEP export, >3 dB broadband reduction with every band improved, and keep-in clearance verified independently on the exported B-Rep.

# blueprint_3d.orthographic_tracer

3-view blueprint calibration and smooth 2D spline tracing (first stage of visual-hull reconstruction).

```python
from blueprint_3d import BlueprintSet, Calibration, mirror_continuity
bp = BlueprintSet(unit="mm")
cal = Calibration.from_scale((102, 880), (1702, 880), 6000.0, origin_px=(960, 540))  # scale bar + origin pixel
bp.load_image("top", "top.png", calibration=cal)                  # PNG / JPG / SVG
c = bp.auto_trace("top", n_ctrl=12, mirror_axis="y")             # one-click silhouette -> symmetric spline
c = c.with_control_point(4, (1200.0, 350.0))                      # manual refinement
bp.trace("side", [(-3000, 0), (0, 600), (3000, 0), (0, -300)], mode="interpolate")
mirror_continuity(c)            # tangent / curvature error at the centreline (G2 check)
bp.extent_mismatch()            # x/y/z extent disagreement between views
c.curve().to_3d(depth=0.0)      # planar 3D B-spline for the hull / OCC pipeline
```

* Views: TOP = XY, SIDE = XZ, FRONT = YZ; view coords are (first axis, second axis), image-up = +second axis.
* Calibration: two pixel/world point pairs (scale, rotation, origin) or `from_scale` (known length + origin pixel); `with_origin` re-aligns.
* `mirror_axis` is the coordinate negated by the symmetry (`"y"` = symmetric about y = `mirror_offset`). Only positive-half points are given; the full curve is one uniform B-spline over a symmetric polygon, so it is C2 (G2) and perpendicular at the centreline.
* `mode="control"` (points are control points) or `"interpolate"` (curve passes through them).
* Auto-trace: Otsu threshold + `skimage.measure.find_contours` (or OpenCV `findContours`), then a least-squares symmetric B-spline fit with parameter correction.

# cem_shape_opt.mesh_import (GLB / glTF to STEP)

A GLB is a triangle mesh with no surface definition, so it is re-surfaced: each body is wrapped by one smooth bicubic NURBS patch (periodic around the body, clamped nose to tail, tangent-continuous poles; the same topology as the default shell) and written as a watertight STEP solid that the PO solver and the optimiser accept.

```bash
python -m cem_shape_opt.mesh_import part.glb part.step            # one skin per mesh body
python -m cem_shape_opt.mesh_import part.glb --mode envelope      # one skin around everything
python main.py --input part.glb ...                               # fitted on load with the defaults
```

```python
from cem_shape_opt.mesh_import import glb_to_step
patches, report = glb_to_step("part.glb", "part.step", mode="components", tol_rel=1e-3)
print(report.format())
```

* **Method**: body axis from the surface's principal moments (or `--axis x|y|z`); the mesh is sliced by planes along that axis, a dense ray fan from each section centre traces the outer outline, and the outline is resampled by arc length so wings and fins are followed; rows are added where the section steps abruptly (wing trailing edge, blunt ends); a least-squares B-spline surface is fitted to that grid and the control net is refined (12x10 up to 64x48) until the RMS deviation meets `--tol` (% of the bounding-box diagonal, default 0.1).
* **Fit report**: surface-to-mesh deviation (rms / 95% / max, exact point-to-triangle distance measured on the OpenCascade surface that is written), mesh-to-surface deviation, coverage (share of mesh area lying on the skin), watertightness and warnings.
* **Limits**: the skin is the outer envelope. Sharp edges are rounded, and interior parts, pockets and anything hidden from the body axis are not reproduced; the report says how much. Several bodies in `components` mode become separate, possibly overlapping solids (the PO solver has no inter-part occlusion). If the model came from CAD, a STEP export from the source is always better.
* **Units / axes**: glTF is metres and Y-up; output is mm and Z-up (`--scale`, `--up` to change).
* **Reader**: built in, no mesh library and no network: GLB and .gltf (embedded or sidecar buffers), node transforms, triangle lists / strips / fans, quantised attributes. Draco and meshopt compressed files are rejected with a clear message (re-export without compression).
* **STEP / IGES re-skin**: the same fit runs on B-Rep input, to overlay one smooth skin on a model made of many trimmed faces, open surfaces or separate parts. OpenCascade tessellates the faces (`--deflection`, % of model size, coarsened automatically above 8 M triangles), faces closer than `--weld` are joined into bodies, and the report is measured against that tessellation.

  ```bash
  python -m cem_shape_opt.mesh_import airframe.step airframe_skin.step --mode envelope
  python main.py --input airframe.step --reskin envelope ...        # re-skin on load, then analyse / optimise
  ```
  ```python
  from cem_shape_opt.mesh_import import cad_to_skin
  patches, report = cad_to_skin("airframe.step", "airframe_skin.step", mode="components")
  model = load_cad("airframe.step", reskin={"mode": "envelope"})
  ```
* **Aircraft and other branched shapes**: one envelope around a whole airframe webs between wing tips and fin. Give each part its own skin and loft axis instead with `fit_mesh(V, F, parts=[...])`; `split_mesh` cuts a connected body (e.g. wings off the fuselage) exactly on a plane. Each part reports its own deviation.

  ```python
  from cem_shape_opt import mesh_import as mi
  V, F = mi.tessellate_shape(read_shape("airframe.step"))
  V, rest, wing_r = mi.split_mesh(V, F, (1080, 0, 0), (1, 0, 0))      # x > 1080 mm
  V, wing_l, body = mi.split_mesh(V, rest, (-1080, 0, 0), (1, 0, 0))
  patches, report = mi.fit_mesh(V, F, parts=[
      {"name": "fuselage", "faces": body, "axis": "z"},
      {"name": "wing_right", "faces": wing_r, "axis": "x"},              # lofted root to tip
      {"name": "wing_left", "faces": wing_l, "axis": "x"},
  ])
  ```
* Tests: `pytest -q tests/test_mesh_import.py`.

# Browser app (`webapp/`)

Self-hosted web UI over the modules above: STEP/IGES import, GLB/glTF mesh conversion to NURBS with a fit report, three.js 3D viewer (models, control nets, keep-in volumes), monostatic PO sweeps with Cartesian/polar plots and CSV export, optimiser runs with live progress and before/after comparison, and the 3-view blueprint tracer (calibrate, auto-trace, drag/insert/delete control points, G2 centreline check, extent mismatch, save/load project).

```bash
pip install -r requirements.txt
python -m webapp                      # http://127.0.0.1:8000  (this machine only)
python -m webapp --host 0.0.0.0 --token <secret>   # serve the LAN; token required on /api
```

* **Offline by design**: every asset (including a bundled three.js + OrbitControls, MIT, `webapp/static/vendor/`) is served by the same process; the page sends a `Content-Security-Policy` of `default-src 'self'`, so it cannot reach any third-party origin. No telemetry.
* **Workspace**: models, optimised results and blueprint rasters live in `NURBS_CAD_DATA` (default `./workspace`) and survive restarts.
* **Jobs**: RCS sweeps and optimisations run one at a time on a worker thread (`GET /api/jobs/{id}` to poll, `POST .../cancel` to stop after the current iteration). Run the server on the GPU box; browsers only draw.
* **API**: `/api/docs` (OpenAPI). Main endpoints: `POST /api/models` (upload), `POST /api/models/convert` (GLB/glTF to NURBS STEP), `POST /api/models/default`, `GET /api/models/{id}/mesh|control_net|file`, `POST /api/rcs`, `POST /api/optimize`, `POST /api/images`, `POST /api/blueprint/calibration|auto_trace|curve|extents`.
* Tests: `pytest -q tests/test_webapp.py`.

# Materials and impedance solvers

Real surfaces instead of a perfect conductor: frequency-dependent materials, finite metal thickness, multilayer RAM, and two solvers that use them.

```bash
python main.py --list-materials
python main.py -i hull.step --material titanium --metal-thickness-mm 0.8            # PO-IBC (auto)
python main.py -i hull.step --material salisbury:f0_ghz=10 --freq-ghz 8 10 12
python main.py -i hull.step --material-file examples/material_stack.yaml             # YAML or JSON
python main.py -i part.step --material magram --solver mom-ibc --freq-ghz 1 --no-optimize
# optimise fast with PO-IBC, then validate start and final shape with the full-wave solver
python cli.py -i part.step --solver po_ibc --material-config stack.yaml --validate-solver mom_ibc
```

`cli.py` is the same program as `main.py`. Solver names accept either spelling (`po_pec`/`po`, `po_ibc`, `mom_ibc`); `--material-config` and `--material-file` are the same option.

```python
from cem_shape_opt import materials as mt, po_ibc, mom_ibc
from cem_shape_opt.solvers import compute_rcs

st = mt.Stack([mt.Layer(mt.MATERIALS["magram"], 1.2e-3),          # outside first
               mt.Layer(sheet_resistance=400.0),
               mt.Layer(mt.MATERIALS["aluminum"], 0.8e-3)], backing="free_space")
mt.surface_impedance(st, f)                 # Zs(w), ohm
rte, rtm = mt.fresnel(st, f, [0, 30, 60])   # (F, T) complex
r = mt.stack_response(st, f, cos_theta)     # r/t amplitudes, input impedance, power R/T/A
r = compute_rcs(model, f, az, el, solver="po-ibc", material=st, length_scale=1e-3)
r = compute_rcs(model, f, az, el, solver="mom-ibc", material="magram:thickness_mm=2", length_scale=1e-3)
```

* **`materials.py`** (JAX, differentiable in thicknesses and material parameters): 2x2 transmission-line transfer matrices for any number of layers, TE and TM, any incidence angle; backing `pec`, `free_space`, `pmc` or a material half space. Materials are complex `eps_r(w)`, `mu_r(w)` (`Const`, `Debye`, `Lorentz`, measured `Table`) plus conductivity. exp(+jwt): losses have negative imaginary parts. Reflection coefficients are tangential-E ratios, so PEC is -1 for both polarisations.
* **Finite metal thickness**: a metal layer is a slab with `eps_r = 1 - j sigma/(w eps0)`; no thin/thick switch. `t >> delta` reproduces `(1+j)/(sigma delta)`, `t << delta` reproduces the resistive sheet `1/(sigma t)` with its partial transmission. Matrices are scaled so thousands of skin depths do not overflow.
* **Presets**: `pec`, `impedance`, `metal`, `aluminum`, `copper`, `titanium`, `steel`, `cfrp`, `resistive_sheet`, `salisbury`, `jaumann`, `dallenbach`, `magram`, `ram_multilayer`, `coated_metal`. Spec strings `name:key=value,...`. Files: `materials:`, `stacks:` (layers or `preset:`), `default:`, optional `patches: {index: stack}` for per-patch coatings. The built-in absorber data are generic textbook values; load measured tables for real products.
* **PO-IBC (`po_ibc.py`)**: PO with the local R_TE/R_TM at every node's incidence angle, electric and magnetic equivalent currents. Identical to `curved_cem` for PEC, a small multiple of its cost, differentiable w.r.t. shape and coating. `Sector(material=...)` makes the shape optimiser use it.
* **MoM-IBC (`mom_ibc.py`, alias `mom_ibc_solver.py`)**: Galerkin CFIE (alpha EFIE + (1 - alpha) eta MFIE; `formulation="efie"` optional) with the Leontovich condition on curvilinear quads cut from the NURBS knot spans (degree-4 exact-surface cells, curvilinear rooftops, L and K operators plus the impedance mass matrix, static-kernel subtraction with a Duffy rule for self/near terms). Solved with `jax.numpy.linalg.solve`; the whole chain is JAX, so `make_monostatic_fn(mesh, ...)` gives `f(x, t)` whose `jax.grad` returns shape and coating-thickness gradients. Full wave: creeping waves, tips, shadowing. Dense, so bodies of a few wavelengths (default cap 8000 unknowns, about 20 s per frequency at 2000 unknowns on 4 cores); reverse-mode gradients keep every kernel value and currently fit about 400 unknowns in 16 GB. Uses the normal-incidence Zs, untrimmed patches only. EFIE-IBC alone is wrong by several dB at interior resonances even for lossy Zs; the CFIE (default weight 0.85) stays within about 0.4 dB of Mie on and off resonance at 8 cells per wavelength, worst case in deep bistatic nulls with large |Zs|.
* **Validation** (`tests/test_materials_solvers.py`): Fresnel/Brewster/Airy closed forms, skin-depth limits, Salisbury null, energy balance of every preset, PO-IBC plate = |R(theta)|^2 x PEC, and MoM-IBC against the Mie series of PEC and impedance spheres (monostatic and bistatic, on and off interior resonances; `analytic.py`), an exact resistive-shell Mie series for the thin-shell sphere, Salisbury / multilayer plate null frequencies, and `check_grads` for control points and layer thicknesses in both solvers.
* **Joint shape + coating optimisation**: `po_ibc_solver.joint_value_and_grad(quad, freqs, az, el, stack)` returns a `jax.jit`-compiled `vg(x, t) -> (J, (dJ/dx, dJ/dt))` over control points and layer thicknesses for SciPy L-BFGS-B / SLSQP (`po_ibc_solver` is an alias of `po_ibc`).

# Radar visibility at distance (`visibility.py`)

Turns any simulated RCS sigma(f, az, el) into received power, SNR, detection status and maximum detection range against a radar profile, and turns a visibility goal into a differentiable loss for the optimiser. Pure `jax.numpy`.

```bash
python main.py --list-radars
python main.py -i hull.step --radar surveillance --ranges 50 100 150 300 --range-unit km --no-optimize
python main.py -i hull.step --radar airborne:pt_kw=20,snr_min_db=10 --ranges 10 40 80 --range-unit NM --no-optimize
python main.py -i hull.step --radar my_radar.yaml --stealth-range 150 --range-unit km        # optimise towards the goal
python main.py -i hull.step --material ram_multilayer --optimize-thickness --radar naval --stealth-range 40 --range-unit NM
```

```python
from cem_shape_opt import visibility as vis, shape_optimizer as so
from cem_shape_opt.solvers import compute_rcs

radar = vis.get_radar("surveillance")                       # or "airborne", "naval", "naval:pt_kw=500", a dict, a file
radar = vis.RadarProfile(name="mine", peak_power_w=250e3, gain_db=34, freq_hz=5.6e9, losses_db=7,
                         noise_figure_db=3.5, bandwidth_hz=2e6, snr_min_db=12, integration_gain_db=10)
rcs = compute_rcs(model, f, az, el, solver="po-ibc", material="magram", length_scale=1e-3)
rep = vis.evaluate_visibility(rcs, radar, [50, 100, 150, 300], unit="km")      # unit: "km", "NM" (1852 m) or "m"
rep.pr_dbm, rep.snr_db, rep.margin_db, rep.status    # (F, aspect, pol, range); status DETECTED / MARGINAL / UNDETECTED
rep.rmax("km"), rep.rmax("NM"), rep.rmax_m           # (F, aspect, pol)
rep.rmax_summary(az_sectors=[(-30, 30), (60, 120)])  # R_max per sector and frequency: peak / mean / median RCS
print(rep.table(az_sectors=[(-30, 30), (60, 120)]))

goal = so.StealthGoal(radar, 150, "km")                                    # undetected (SNR < SNR_min) at R >= 150 km
goal = so.StealthGoal(None, [50, 100, 200], "km", sigma_goal=([50, 200], [-30, -10]))   # custom sigma_goal(R), dBsm
loss = goal.penalty(sigma, freqs)                                          # differentiable, 0 when met
r = so.optimize_shape(model, sectors, visibility_goals=[goal], w_visibility=1.0, w_rcs=1.0, length_scale=1e-3)
r.visibility    # per goal: worst excess over the limit, status and R_max (m, km, NM), before and after
```

* **Equations**: monostatic P_r = P_t G^2 lambda^2 sigma / ((4 pi)^3 R^4 L); bistatic P_r = P_t G_t G_r lambda^2 sigma_b / ((4 pi)^3 R_t^2 R_r^2 L) (`rx_ranges=` or `tx_range=`, `rx_gain_db`); N = k T0 B F; SNR = P_r G_int / N; R_max = [P_t G_t G_r lambda^2 sigma G_int / ((4 pi)^3 k T0 B F L SNR_min)]^(1/4).
* **Profile**: `peak_power_w`, `gain_db`, `rx_gain_db`, `freq_hz`, `losses_db`, `noise_figure_db`, `bandwidth_hz`, `snr_min_db`, `integration_gain_db`, `noise_temp_k`, `marginal_db`. `from_dict` / YAML / JSON accept aliases (`pt_kw`, `f_ghz`, `wavelength_m`, `nf_db`, `bandwidth_mhz`, `pt_dbm`, ...). The wavelength follows the RCS frequencies (`use_radar_frequency=True` to force the radar's).
* **Status**: margin = SNR - SNR_min. DETECTED at margin >= +`marginal_db` (default 3 dB), UNDETECTED at <= -`marginal_db`, MARGINAL between.
* **Presets** `surveillance` (L band), `airborne` (X band), `naval` (S band) are generic textbook-order numbers, not data for any fielded system. Load real parameters for real answers.
* **Goal -> loss**: limit(R, f) = RCS at which SNR = SNR_min - `margin_db` at the goal range (or the custom curve). Penalty = mean softhinge(sigma_dB - limit_dB)^2 over ranges x frequencies x aspects; `aggregate="each" | "max" | "mean"`; `sectors=[...]` restricts a goal to some optimiser sectors. Because the threshold grows as R^4, meeting the goal at R meets it beyond R.
* **Limits**: free space only. No multipath / radar horizon, atmospheric loss, clutter, jamming or Swerling statistics (fold those into `losses_db` / `snr_min_db`). RCS accuracy is that of the solver used (PO misses edge diffraction and creeping waves, which matter most at low RCS).

# Joint shape + layer thickness optimisation (`optimize_shape`)

```python
st = mt.preset("ram_multilayer")                      # or any Stack / per-patch list of stacks
r = so.optimize_shape(model, [so.Sector(freqs=[8e9, 10e9, 12e9], az=np.arange(-30, 31, 2), material=st)],
                      optimize_thickness=True,
                      thickness_bounds=(0.5e-3, 6e-3),          # metres; scalars or one per slab layer; lo = hi freezes
                      max_total_thickness=9e-3, w_thickness=0.0,
                      visibility_goals=[so.StealthGoal("airborne", 40, "NM")],
                      method="L-BFGS-B", length_scale=1e-3)     # or "SLSQP"
r.thickness_names, r.thicknesses_before, r.thicknesses           # metres
r.stacks[0].describe(); r.sector_materials                       # optimised Stack objects
```

* One design vector [shape variables, layer thicknesses]; one jitted reverse sweep gives both gradient blocks through the TMM reflection coefficients and the PO-IBC integral. Works with both drivers, keep-ins, exact-C2 seams, volume and seam constraints. The input stacks are not modified.
* Distinct stacks (by object, or by preset string) each contribute their slab thicknesses; resistive sheets have none. Default bounds 0.2x .. 3x the start. `material=` on `optimize_shape` sets one stack (or one per patch) on every sector.
* `solver="mom-ibc"` takes the objective and gradient from the differentiable MoM-IBC solve instead (`mom_kw=dict(cells_per_wavelength=..., solver_kw=...)`): small bodies only (reverse mode through the dense solve needs about 11 GB at 430 unknowns), fixed mesh topology, so keep moves below about a cell.
* Before/after figures use the optimised shape with the optimised coating.
* `so.optimize_design` is the same function as `so.optimize_shape`; `cem_shape_opt.optimizer` is the same module as `cem_shape_opt.shape_optimizer`.
* **MoM-IBC verification** (`verify_mom=True`, CLI `--verify-mom`): start and final design re-solved full wave; `r.mom_verification` holds sector levels and the stealth-goal reports (excess, status, R_max) from that RCS, so the visibility report includes creeping waves and edge diffraction. `so.verify_with_mom(before, after, sectors, ...)` runs it standalone. With `--radar` the CLI prints the full-wave visibility tables next to the PO ones.
* **MoM-IBC fine-tuning** (`mom_finetune_iters=N`, CLI `--mom-finetune N`): second stage from the PO-IBC result with MoM-IBC gradients, moves limited to half a MoM cell, same goals / bounds / keep-ins. Runs only at or below `mom_finetune_max_unknowns` (400, about 9 GB); above it a `ResourceWarning` states the unknown count and estimated memory and the PO-IBC result is returned unchanged. A stage that brings no full-wave gain is discarded (`r.finetune["accepted"]`).

# Parametric baseline objects (`parametric_cad.py`)

Synthesise a smooth closed NURBS baseline from a template and dimensions instead of importing CAD.

```bash
python cli.py --list-templates
python cli.py --template capsule --length 900 --diameter 200 --dim nose_fraction=0.3 --save-baseline base.step \
    --material ram_multilayer --optimize-thickness \
    --radar-preset airborne --distances 5 10 20 40 --range-unit nm --undetected-beyond 20
python cli.py --template lifting_body:length=1200,width=700,top=90,bottom=45 --no-optimize \
    --radar-power-kw 250 --radar-gain-db 34 --radar-freq-ghz 5.6 --radar-snr-min-db 12 --distances 20 50 100
```

```python
from cem_shape_opt import parametric_cad as pc
m = pc.make_template("teardrop", length=800, diameter=180)      # CadModel: use it like load_cad(...)
pc.export_template("ogive:length=900,diameter=180,nose=0.4", "ogive.step")
```

* Templates: `shell`, `ellipsoid`, `sphere`, `capsule`, `teardrop`, `ogive`, `lifting_body` (dimensions in mm; nose at x = 0). `sphere` and `ellipsoid` are exact rational NURBS; the others are one bicubic patch, periodic around the axis with G2 poles (no seams), scaled so the surface bounding box equals the requested size. `smooth_body(profile, ...)` builds your own from a radius profile.
* CLI: `--template NAME[:k=v,...]` with `--length --width --height --diameter --squareness` and `--dim KEY=VALUE`; `--save-baseline` writes the start shape.
* CLI visibility: `--distances` (= `--ranges`) with `--range-unit {m,km,nm}`, `--radar-preset` (= `--radar`) and/or custom `--radar-power-kw --radar-gain-db --radar-rx-gain-db --radar-freq-ghz --radar-losses-db --radar-noise-figure-db --radar-bandwidth-mhz --radar-snr-min-db --radar-integration-gain-db`, `--undetected-beyond D` (= `--stealth-range`). Prints the Visibility-vs-Distance Summary (RCS, SNR, margin, status per distance, before -> after, and R_max in km / NM / m); `--visibility-detail` adds the long tables; with `--verify-mom` the same summary is printed from the MoM-IBC RCS.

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

## propulsion_core: jet engine design module

Differentiable design-point cycle for 2-stream and 3-stream (adaptive) turbofans, cycle
optimisation with exact JAX gradients, flowpath sizing, an OpenCascade CAD generator and a
browser wizard.

```bash
python -m propulsion_core --port 8010      # wizard at http://127.0.0.1:8010
pytest tests/test_propulsion_core.py
```

```python
from propulsion_core import Architecture, PRESETS, analyze, optimize, size_engine, cad

arch = Architecture(streams=3, sizing="thrust")
params = {**PRESETS["adaptive_3s"]["params"], "thrust_req": 90e3}
res = optimize(arch, params, objective="tsfc", method="SLSQP",
               constraints=[("specific_thrust", 600, None), ("tt3", None, 950)])
geom = size_engine(arch, res["params"])
parts = cad.build_parts(geom)                       # closed, valid solids
cad.export_step(parts, "engine.step")               # named parts + engine.manifest.json
cad.export_glb(parts, "engine.glb"); cad.export_stl(parts, "engine.stl")
```

| Layer | File | What it does |
|---|---|---|
| Cycle | `cycle.py` | ISA, inlet recovery, two spools, polytropic efficiencies, constant-area mixer with static-pressure match, optional afterburner, convergent or con-di nozzles. `cycle_fn(arch)` is jitted; every output is differentiable in every parameter. |
| Optimiser | `optimize.py` | SLSQP (constraints and Jacobian from JAX) and L-BFGS-B (penalty). Physical limits (mixer Mach range, nozzle pressure ratios, positive bypass) are always enforced. |
| Sizing | `sizing.py` | Annulus radii from continuity, stage counts from loading limits, spool speeds, mean-line blade angles, axisymmetric contours. |
| CAD | `cad.py` | Revolved B-spline bodies and lofted blades trimmed to the annulus; blade rows are instanced. STEP assembly keeps part names; the manifest adds material, spool and counts. Units mm, axis x. |
| API / UI | `api/`, `frontend/` | `/api/propulsion/{meta,analyze,sensitivity,sweep,optimize,geometry,cad}`; `router` and `mount_static(app)` plug into a host FastAPI app. three.js is vendored, so the page works offline. |

### Physics modules

- `atmosphere.py`: `isa(alt, dtisa)` returns `(T0, P0, rho0)`. Layers are blended over 100 m so the
  lapse rate has no kink at 11 and 20 km.
- `cycle_jax.py` (`cycle.py` is an alias): the cycle above. Per-stream exits `mdot<k>, v<k>, pe<k>,
  a9_<k>` (k = 9 core, 19 second bypass, 39 third stream) satisfy
  `Fn = sum(mdot_e*V_e + (P_e - P0)*A_e) - mdot_0*V0`; `mdot_core`, `mdot_byp2`, `mdot_byp3` are
  scaled to the thrust target. `third_stream_open` modulates the third stream continuously.
- `throughflow_jax.py`: `throughflow(Layout, cycle_out, params)` gives hub/tip radii of the three
  nested channels at every stage face (`channels[face, stream, hub|tip]`), spool rpm, `psi`, `phi`
  and free-vortex `beta1, beta2, alpha1, alpha2` at 5 span stations. `cycle_throughflow_fn(arch,
  layout)` is the jitted end-to-end map for gradients. Sizing attaches these angles to each blade
  row and the CAD lofts the blades from them.

### Auto-balancer (`optimizer.py`)

```python
from propulsion_core import EngineSpec, auto_balance_engine
r = auto_balance_engine(spec, objective="tsfc", method="SLSQP")   # or "frontal_area", "L-BFGS-B"
r["spec"]                 # balanced EngineSpec (FPR, FPR3, VABI, hub/tip, stage counts, work splits)
r["violations_before"], r["violations_after"], r["before"], r["after"]
```

One JAX function (cycle + throughflow) gives the objective and every constraint, so SciPy runs with
`jac=True` on `jax.value_and_grad`. Constraints: psi <= 0.42 on every fan and HPC stage, VABI
pressure match (mixer core Mach 0.15 to 0.8, no backflow, injector not choked), nozzle pressure
ratios. Thrust is held by the thrust-sized cycle. A first pass restores feasibility with the
smallest move; if the loading limit cannot be met with the current stage counts a stage is added
and the pass repeats (`allow_stage_changes=False` turns that off). Work splits are per-stage shares
of a compressor's enthalpy rise (`stage_work_split` in the spec, `work_split` in sizing options).
`optimize.py` remains the general cycle optimiser with user-chosen variables and limits.

### EngineSpec (`schemas.py`)

```python
from propulsion_core import EngineSpec
spec = EngineSpec.preset("adaptive_supersonic")     # also supersonic_dash, subsonic_cruise, high_altitude_uav
spec = spec.model_copy(update={"vabi_open": 0.8, "hpc_stages": 9})
out = spec.design()      # cycle, geometry, warnings, and both operating modes for 3-stream
```

`architecture` is `LBP`, `HBP` or `3STREAM_ADAPTIVE`. Inputs: target thrust, altitude, Mach, OPR,
FPR, TIT, afterburner + temperature, `bpr1`, `bpr3`, `fpr3`, `vabi_open`, `operating_mode`, stage
counts (empty = automatic, sized to keep stage loading at or below 0.45), `blisk_stages`
(`fan_1`, `adaptive_1`, `hpc_1`, ...; built as single solids), `hub_tip_ratio`, `nozzle_type`.

- BPR1 is an input for LBP and 3-stream. The VABI open fraction scales the bypass injector area
  (full open passes the bypass flow at `m16_open`); that sets the bypass Mach number and the
  static pressure the core stream must match at the mixer.
- `high_thrust_dash` throttles the third stream to `dash_third_stream_fraction` of BPR3 at the
  same inlet air flow; the ducts are always sized for the open third stream.
- Guardrail warnings: compressor stage loading above 0.45, tip speed above the alloy limit,
  VABI backflow / over-pressure / choking, TIT above the uncooled and film-cooling thresholds.

Model limits: design-point only (no off-design component matching, so the third stream is a
design choice, not a scheduled valve), constant gas properties per section, no turbine cooling
or bleed flows (TSFC and bypass ratio come out optimistic for hot cycles), blade shapes are
mean-line representative rather than designed aerofoils.

### propulsion_core CAD generator (`cad_ocp.py`)

`build_parts(geometry, blades="all"|"faces"|"none", airfoil="naca"|"dca", fillets=True)` returns closed B-Rep solids (mm, x = engine axis):

- Blades: `BRepOffsetAPI_ThruSections` loft through the five throughflow span stations, each section set to the local free-vortex stagger and camber, then trimmed to the annulus. Sections are one smooth closed curve with rounded edges.
- Adaptive (third-stream) fan rotors carry a tip-shroud ring (`adaptive_fan_k_shroud`, or part of the blisk).
- Blisks: turned disk cut from the hub, blade array fused in one boolean, root fillets with `BRepFilletAPI_MakeFillet`. The radius used is in the manifest (`root_fillet_mm`; 0 means OpenCascade could not close a fillet).
- Flowpath: `intake_lip`, `core_casing`, `bypass_duct_2`, `third_stream_shroud`, `vabi_splitter`, `combustor_liner`, `nozzle_exit`, centrebody parts, `<comp>_vane_ring_k`.

Exports: `export_step` (instanced assembly + manifest), `export_step_labeled(parts, path, region="all"|"intake"|"nozzle", blades="faces")` (flat multi-body STEP via `STEPControl_Writer`; every solid's entity name is its label, read back with `read_step_bodies`; loads with `cem_shape_opt.cad_io.load_cad`), `export_glb`, `export_stl`, `export_stl_parts`. `cad.py` is an alias of `cad_ocp.py`.

### propulsion_core API and wizard (`api/propulsion_router.py`, `frontend/`)

All four endpoints take the `EngineSpec` JSON.

| Endpoint | Returns |
|---|---|
| `GET /api/propulsion/presets` | use-case presets, architectures, field ranges, guardrail limits |
| `POST /api/propulsion/solve` | performance, stations, RPM, nested channel radii per stage face, blade angles, guardrail badges, warnings, 2D meridional flowpath (walls, blade quads, stream channel polygons). About 15 ms once a stage layout is compiled; the first call for a new layout takes about 1 s |
| `POST /api/propulsion/auto-balance` | `{spec, objective, method, psi_max, tit_max_k, t3_max_k}` -> balanced spec with before/after. The two temperature caps are optional and make TIT / OPR variables |
| `POST /api/propulsion/generate-cad` | `{spec, blades, airfoil, fillets}` -> `step_url` (tagged assembly), `cem_step_url`, `glb_url`, part checks and `mass_properties` |

The wizard (`/`) has four steps: mission and preset, cycle / VABI / stages with the live meridional section and guardrail lights, blisks and nozzle, 3D model and export (cutaway, wireframe, stream highlighting, STEP download). The earlier five-step page with sweeps, sensitivities and the general optimiser is kept at `/studio.html`; its endpoints are in `api/__init__.py`. `api.router` serves both sets, `api.mount_static(app)` serves `frontend/`.

Mass properties are those of the solids as modelled (casings solid between flow walls, hubs without bores), so they are upper bounds.

### propulsion_core blade sections and benchmark catalogue (`airfoils/`)

- `sections.py`: parametric section families `naca65`, `cda`, `dca`, `mca`, `turbine` (and `naca4`).
  `loop()` gives one closed curve with round edges and the same point layout for every family, so
  sections of different families loft into one smooth blade. `coordinates()`, `properties()`.
- `design.py`: the auto-designer. For every row and span station it takes the relative Mach number
  and flow angles from the throughflow, picks the family (below Mach 0.70 NACA 65, CDA when the
  diffusion factor is above 0.5; to 0.95 CDA; to 1.20 DCA; above that MCA; turbine rows get the
  turbine family), sets thickness, Carter deviation, metal angles, camber and stagger, and reports
  diffusion factor, de Haller number or Zweifel coefficient. Thresholds are in `SelectionRules`.
  `size_engine` attaches the result as `row["sections"]` and `geometry["airfoils"]`; the CAD
  generator lofts those sections (`airfoil="auto"`, the default) and blends neighbouring families
  where the family changes along the span.
- `catalogue.py` + `data/*.json`: 16 entries validated by pydantic schemas (`Entry`, `Datum`, `BladeTable`,
  `Cascade`, `Flowpath`, `SurrogateSchema`). `PROPULSION_CATALOGUE_DIR` names a folder with your own entries.
  - **NASA Rotors 35, 36, 37, 38, 67 and Stages 35 to 38** carry the blade-element tables of NASA
    TP-1338, TP-1974, TP-1659, TP-2001 and TP-1493 (radii, blade angles at inlet, transition and outlet,
    edge and maximum thickness, chord, setting angle, solidity; 11 stations, 13 for Rotor 67),
    transcribed from the page images of the NTRS scans. `check_table()` cross-checks camber against the
    angles and solidity against chord, radius and blade count: all nine tables pass with no gaps.
    `table_stations()` returns SI arrays and, for a table with gaps, lists every cell it filled or
    derived. Rotor 37 also has its design blade-element data (relative Mach, D-factor, incidence,
    deviation); Stage 36 has its measured overall performance at design speed.
  - `table_sections()` draws sections through a table with the MCA generator; `reconstruct()` is the
    older stand-in from overall design data.
  - **Cascades** (VKI LS89, T106A, T106C): pitch/chord, exit Mach and Reynolds envelope. The measured
    profiles are not bundled: `attach_coordinates(id, file)` registers yours, `cascade_profile()` returns
    them or a parametric stand-in labelled `reconstructed`.
  - **E3 fan, HPC, HPT, LPT**: stage-count presets (`flowpath_preset()` gives EngineSpec fields); blade
    counts per row are not transcribed.
  - **PLAID Rotor37** data-set schema on the Rotor 37 entry (`surrogate_schema`, `load_surrogate_samples`,
    `benchmark_surrogate(samples, predict)`), with `meanline_rotor()` as a 1D yardstick (4 to 6 % high in
    pressure ratio for Rotors 37 and 67 at design). The data set itself is not bundled.
  - `instantiate_catalogue_stage(entry, geometry, "fan_1")` maps a catalogue rotor, stator or stage by
    span fraction onto the engine's annulus: angles, t/c, shape and solidity are kept, chord is scaled
    (`fit="axial_chord"` or `"aspect_ratio"`), blade count follows from solidity. It reports scale,
    aspect ratio, incidence on the engine's flow angles and Mach number against the rig design, and
    warns where similarity is lost. The returned geometry goes to `cad_ocp.build_parts`.
- `airfoils/generators.py`: pure-JAX (`float64`) generators that return closed upper/lower `(x, y)` curves sharing the nose
  and tail points, with a round leading edge and a finite trailing-edge radius. Each generator is a `NamedTuple`, so it
  passes whole through `jax.jit`, `jax.grad` and `jax.jacfwd`:
  `NACA65Generator` (65-010 thickness on the a = 1.0 mean line; `from_flow` applies Lieblein's incidence and deviation
  rules, also exposed as `lieblein()`), `CDAGenerator` (independent Bernstein suction and pressure sides on a front-loaded
  Bezier camber line; `design()` gives coefficients from t/c), `DCAGenerator` (exact circular-arc surfaces tangent to the
  edge circles), `MCAGenerator` (two exact arcs per surface from the NASA blade-element angles KIC/KTC/KOC;
  `from_table_station` takes a catalogue station), `TurbineCascadeGenerator` (Pritchard's eleven parameters; the throat
  is met exactly and the exit wedge follows in closed form; `throat_for_choked_flow`, `with_throat_area`).
  `from_section()` turns an auto-designed section into its generator. The CAD loft still uses `sections.loop`.
  API: `GET .../airfoils/generators`, `POST .../airfoils/generate`.
- `airfoils/selector.py`: `design_engine_blading(geometry, mode)` blades the whole engine from the throughflow's spanwise
  relative Mach number, turning and Lieblein diffusion factor. `mode="auto"`: NACA 65 or CDA below Mach 0.80, DCA from 0.80
  to 1.05, MCA from 1.05 (families change along one blade; the loft blends them), turbine profiles with gauged throats on
  HPT/LPT rows. `mode="catalogue"` with `seeds=[dict(entry="nasa_stage_37", target="hpc_1", pressure_ratio=..., mass_flow=...)]`:
  the seeded row is morphed by SLSQP with exact JAX gradients (stagger and camber hub to tip plus t/c for compressor rotors
  on a strip model with Carter deviation and Lieblein loss; exit angle, stagger and thickness per station for turbine
  cascades such as `vki_ls89` and `t106a`, holding the seed's Zweifel loading and t/c) until it gives the target pressure
  ratio at the target mass flow. Guardrails: diffusion factor above 0.55, passage choking before the design flow,
  centrifugal root stress against a material allowable, trailing-edge thickness. The models are mean-line/strip models,
  not CFD. API: `POST /api/propulsion/design-blading`; `/generate-cad` catalogue items take `morph`, `pressure_ratio`,
  `mass_flow`.
- Blade lofting (`cad_ocp.py`): every blade is a `BRepOffsetAPI_ThruSections` loft (C2 along the span) through the span
  stations, twisted by the station stagger and stacked with axial sweep, tangential lean and bow:
  `build_parts(geom, stacking={"fan": dict(sweep=12, lean=8, bow=0.03), "hpc_stator": dict(lean=-10)})` (selectors: row
  name, `<component>_rotor|_stator`, component, `rotor`/`stator`, `*`; the root stays put, so blisk disks and fillets are
  unchanged). Section curves: periodic cubic interpolation (default) or `section_curve="points_to_bspline"`
  (`GeomAPI_PointsToBSpline`, about three times slower builds). Tagged exports: `export_tagged(parts, folder, geom)` writes
  `engine_cem.step` (NURBS_CAD), `engine_aero_structural.step` (all blades, labelled), `engine.glb` with per-node
  `extras` tags, `tags.json` and `openfoam/` (`export_openfoam`: one STL per patch in metres under `constant/triSurface`,
  `snappyHexMeshDict.geometry`, `MRFProperties.zones` with the shaft speeds). `/generate-cad` takes `stacking` and
  `section_curve` and serves `engine_aero_structural.step`, `engine_openfoam.zip` and `tags.json`.
- Wizard endpoints: `GET /api/propulsion/catalogue` (every NASA, VKI, T106 and E3 entry with its design data, the groups
  `nasa_rotors`, `nasa_stages`, `nasa_e3`, `vki`, `t106`, and the generator families with their fields) and
  `POST /api/propulsion/preview-airfoil` (flow angles + Mach number, or explicit generator `params`; returns upper/lower
  coordinates, closed outline, camber line, thickness distribution, and Mach / diffusion-factor / Zweifel metadata;
  about 15 ms once a family is compiled). Catalogue ids are case-insensitive (`NASA_ROTOR_37`).
  Verification suite: `tests/test_propulsion_airfoils_verification.py`.
- API: `GET /api/propulsion/airfoils/families`, `POST .../airfoils/section`, `POST .../airfoils/select`,
  `GET .../airfoils/catalogue`, `GET .../airfoils/catalogue/{id}`, `POST .../airfoils/catalogue/{id}/instantiate`,
  `GET .../airfoils/surrogate/{id}`; `/generate-cad` takes `catalogue=[{entry, target, part, fit}]`; `/solve` returns the sections of
  every row. The wizard shows them under "Blade sections"; `catalogue.html` browses the catalogue.

## aero_structural

External aerodynamics (OpenFOAM, with an analytical fallback), drag and airframe
skin stress (CalculiX or a built-in shell solver) with a browser page. See
[aero_structural/README.md](aero_structural/README.md).
