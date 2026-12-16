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
