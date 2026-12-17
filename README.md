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

* **Parameterisations** (`param=`): `"ffd"` (default; cubic B-spline FFD lattice `param_kw=dict(lattice=(8,5,5), axes=(1,2), fixed_layers=1, max_disp=...)`), `"direct"` (control-point offsets along the surface normal, `direction="outward"` to only add material), `"direct_xyz"`. All are linear in the design vector; coincident control points (shared edges, poles) always move together.
* **Sectors**: monostatic or `bistatic=(inc_az, inc_el)`, any pol pairs (`"HH","VV","HV","VH"`), `aggregate="mean"` (10 log10 mean sigma) or `"max"` (soft max in dB). Objective is the weighted dB change from the start.
* **Keep-in**: `KeepInBox` (oriented), `KeepInSphere`, `KeepInCylinder`, `KeepInPoints` / `keep_in_from_cad`. Surface samples must stay `clearance` outside. After optimising, a 3x denser check grid is tested and the design is pulled back along the straight path from the start if needed (`feasibility_scale` < 1), so the returned shape never intrudes when the start was clear.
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
