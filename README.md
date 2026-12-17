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
