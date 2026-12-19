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
