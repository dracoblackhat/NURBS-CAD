# xband_stealth_opt: differentiable X-band RCS solver and shape optimiser

A self-contained package under `src/xband_stealth_opt/` (Python 3.13, JAX in float64, OpenCascade). It imports
STEP / IGES, computes monostatic and bistatic RCS over 8 to 12 GHz directly on the exact NURBS faces (no facets),
and returns exact gradients with respect to the control points. Phase 1 (this section) is the CAD evaluator and the
validated solver, Phase 2 the stealth design variables and geometric constraints, Phase 3 the vortex-lattice
aerodynamics and the constrained optimisation loop.

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -e ".[dev]"   # add ",cuda" on Linux + NVIDIA
xband-stealth-opt validate                      # 11 analytic benchmark checks
xband-stealth-opt analyze aircraft.step --unit mm --az -180 --az 180 --az 1   # polar plots + range profile
xband-stealth-opt optimize run.yaml             # shape optimisation of cad_file in the config
xband-stealth-opt optimize --toy --toy-scale 0.5 --iterations 10   # the built-in toy aircraft
pytest -q tests/xband
```

```python
import numpy as np
from xband_stealth_opt.cad import load_cad
from xband_stealth_opt.em.directions import Directions
from xband_stealth_opt.em.po_ptd_solver import make_engine, solve_rcs, range_profile
from xband_stealth_opt.schemas import SolverConfig

model = load_cad("aircraft.step")                                        # millimetres -> length_scale=1e-3
look = Directions.monostatic_grid(np.arange(-45, 46, 1.0), [-15, 0, 15])
res = solve_rcs(model, [8e9, 10e9, 12e9], look, 1e-3, SolverConfig(two_bounce=True))
res.dbsm("VV")                                                           # (3 freqs, 91 az, 3 el)

eng = make_engine(model, [8e9, 10e9, 12e9], look, 1e-3, SolverConfig(shadow_width=0.05))
value, grad, I = eng.value_and_grad(lambda I: (abs(I) ** 2).mean())      # grad: (n_control_points, 3)
```

| Module | What it does |
|---|---|
| `schemas.py` | Pydantic v2: `FrequencySweepConfig`, `ThreatSectorConfig`, `StealthDesignRules`, `AeroConstraints`, `SolverConfig`, `RunConfig` (YAML / JSON) |
| `cad/` | STEP / IGES to exact NURBS patches with trim loops, differentiable evaluation up to second derivatives, sharp edge extraction, watertight STEP export |
| `em/quadrature.py` | Gauss-Legendre nodes in (u, v), spacing at most lambda / 6 at the top frequency, cut into tiles |
| `em/engine.py` | Streaming executor: fixed memory, exact two-pass gradient, one worker process per device |
| `em/po.py` | Physical Optics, perfect conductor or surface impedance (RAM zones per face) |
| `em/ptd.py` | Edge diffraction: PTD fringe line integrals with Ufimtsev coefficients |
| `em/visibility.py` | Self-occlusion mask from a depth buffer per look direction |
| `em/bounce.py` | Two-bounce term (geometrical optics then physical optics) with tube divergence from surface curvature |
| `em/po_ptd_solver.py` | `solve_rcs`, `make_engine`, `range_profile` (HRRP) |
| `cad/parameterization.py` | `DesignSpace`: named stealth variables (edge sweep, chine morph, tail cant, wing-root blend) plus a symmetric free-form cage, mapped onto the control points |
| `cad/toy_aircraft.py` | Parametric fuselage + wing + twin fins from untrimmed NURBS patches |
| `geometry/frame.py` | Body axes (nose, span, up) of any CAD orientation, body tagging |
| `geometry/constraints.py` | Volume, overall dimensions, keep-in signed distances, planform alignment penalty, move budget, deviation map, symmetry |
| `aero/vlm_solver.py` | Vortex lattice in JAX: lift, induced drag (Trefftz plane), pitching moment, neutral point, Prandtl-Glauert |
| `aero/drag.py`, `aero/aircraft.py` | Skin friction with form factors, Korn wave drag; `AeroModel` follows the leading and trailing edges of every lifting surface on the NURBS skin and gives trimmed L/D and static margin |
| `optimizer/objective.py` | Threat sectors to look directions in body axes; `J_rcs = w_mean log10(mean sigma) + w_peak log10(peak sigma)` |
| `optimizer/mdo_loop.py` | `ShapeOptimizer`: SLSQP with exact gradients, all constraints, history log, STEP checkpoints, before / after report |
| `validation.py`, `cli.py` | Benchmarks and the `validate` / `analyze` / `optimize` commands |

**Design variables and true-to-scale locks (Phase 2).**

```python
from xband_stealth_opt.cad.toy_aircraft import toy_aircraft
from xband_stealth_opt.cad.parameterization import DesignSpace
from xband_stealth_opt.geometry.constraints import GeometryModel, KeepInBox

model = toy_aircraft()                       # or load_cad("aircraft.step")
design = DesignSpace(model)                  # design.names, design.lower, design.upper
theta = design.theta(wing_le_sweep=15.0, tail_cant=25.0, chine=0.6)
x = design.apply(theta)                      # control points, differentiable in theta
geom = GeometryModel(model, keep_in=[KeepInBox((0.05, 0, 0), (0.2, 0.05, 0.04), name="bay")])
geom.constraints(x)                          # >= 0: volume, length / span / height, keep-ins
geom.alignment_penalty(x)                    # planform edges against 45 deg +- 2 deg
design.export_step(theta, "design.step")     # one watertight solid
```

| Variable | Move | What is held |
|---|---|---|
| `<wing>_le_sweep`, `<wing>_te_sweep` | chordwise-weighted shear of each lifting surface | span, height |
| `<tail>_cant` | sideways shear of the fins | height and side-view area |
| `chine_k`, `chine_angle` | fuselage station k from its section towards a chined wedge of the given included angle | width, crown, belly, height |
| `<wing>_blend` | thickening of the wing root into the body | planform |
| `ffd_*` | Bernstein cage over the whole aircraft, each point bounded by the move budget | outer cage faces locked along their normal |

All of them are functions of (x, |y|, z) in body axes, so one half drives both and the aircraft stays symmetric to
rounding error. Control points that coincide in the original (shared patch edges, poles, collapsed corners) are moved
together, so no seam can open. By default (`StealthDesignRules`) overall length, span and height may change by at most
0.1 %, enclosed volume may fall by at most 0.5 %, edge sweeps may move at most 20 deg from the original, and
`max_move_mm` caps how far any point of the skin may travel. `GeometryModel.save_deviation_map` draws the skin
coloured by its distance from the original. Limits worth knowing: bodies are tagged by connected body (a single-skin
import is all "fuselage" until `patch_tags` says otherwise), the chine morph compares each fuselage section with an
ellipse, the volume of overlapping bodies is the sum of the bodies, and the nose / up signs of an imported file are
guessed unless `nose_axis` / `up_axis` are set.

**Optimisation (Phase 3).** A run is one YAML file (`RunConfig`); every field has a default:

```yaml
cad_file: aircraft.step
length_unit: mm
nose_axis: "+z"            # or auto
up_axis: "+y"
sweep: {frequencies_hz: [8.0e9, 10.0e9, 12.0e9], polarizations: [HH, VV]}
sectors:
  - {name: frontal, az_min_deg: -45, az_max_deg: 45, az_step_deg: 1, el_min_deg: -15, el_max_deg: 15, el_step_deg: 5}
rules: {planform_alignment_deg: [45], alignment_tolerance_deg: 2, tail_cant_deg: [15, 40], max_move_mm: 40}
aero:
  mach: 0.8
  target_cl: 0.3
  static_margin: [0.02, 0.15]
  keep_in: [{name: engine, center: [0, 0, -3000], half_size: [450, 450, 2000], clearance: 20}]
objective: {w_mean: 1.0, w_peak: 0.3, w_alignment: 0.5}
solver: {devices: [cuda:0, cuda:1, cuda:2, cuda:3]}
max_iterations: 60
output_dir: runs/f16
```

`optimize` minimises `J = w_mean log10(mean sigma) + w_peak log10(peak sigma) + w_alignment P_alignment` over the
design variables with SciPy SLSQP. The radar gradient comes from the streaming engine, the rest from JAX. Held as
hard constraints: enclosed volume, overall length / span / height, keep-in clearances, the move budget, trimmed
lift-to-drag at the target lift coefficient (an absolute `min_lift_to_drag`, or by default at most 2 % below the
original), static margin range, trim angle, and a minimum chord. The output folder gets `optimized.step`,
`baseline.step`, `checkpoint_NNN.step`, `history.jsonl` (every evaluation), `summary.json` (before / after radar,
aerodynamics, geometry, constraint values), `rcs_compare.png` and `deviation.png`. Gradients use a smoothed lit /
shadow switch; the before / after numbers are recomputed with the hard switch. The occlusion mask (which skin is
hidden behind other skin) is a depth-buffer lookup held fixed inside each gradient and refreshed at every
evaluation: with it off the gradient matches finite differences to five digits, with it on the objective also
carries pixel-sized switching noise of about 0.001 dB that the gradient does not follow.

The aerodynamics are conceptual-design level: a vortex lattice on the mean surface between the leading and trailing
edges (no camber, no thickness, no fuselage lift, wings built as separate left and right bodies are not joined
through the fuselage), handbook friction and form factors, the Korn equation for wave drag, subsonic only. With no
`cg_x` the centre of gravity is placed so that the original aircraft sits in the middle of the allowed static margin.

**How memory stays flat.** The scattered amplitude is a sum over the surface, so the engine streams the quadrature in
tiles and keeps only the frequency x angle result. The gradient takes two passes: one to sum the amplitudes and
evaluate the loss, one to pull the loss sensitivity back through each tile. That is the exact chain rule. Peak memory
is set by `SolverConfig.max_elements`, not by the aircraft or the frequency. Measured here on 4 CPU cores: the full
F-16 skin (14.5 m, 10 faces, 32,256 control points) at 12 GHz is 29.7 million nodes, peaks at 2.2 GB and takes about
6.5 s per look angle and frequency with shadowing on.

**Several GPUs.** `SolverConfig(devices=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])` (or `workers=N` on CPU) deals the
tiles out to one process per device and adds the partial sums. Two CPU workers reproduce the single-process value and
gradient to rounding error in the tests; the CUDA path uses the same code but has not been run on a GPU yet.

**Hard stealth rules and boundary conditions** (`geometry/stealth_rules.py`, `em/materials_and_bc.py`)

The optimiser remodels the aircraft towards an RCS goal you state, with a fixed set of shaping rules held as SLSQP
constraints. Each rule is measured on the exact NURBS skin and is differentiable in the control points.

| Rule | Measure | Default limit |
|---|---|---|
| Planform alignment | sweep of every leading and trailing edge against the nearest target | 45 deg +- 2 deg |
| Dihedral guard | angle between the two skins along every body junction, distance from 90 deg | >= 25 deg |
| Fuselage flattening | width / height at 6 stations | >= 2.2 |
| Chine angle | included angle of the section over the outer 5 % of the half width | <= 35 deg |
| Tail cant | outward tilt of each fin from the vertical | 25 to 38 deg |
| Cavity line of sight | share of threat-cone rays that reach a face tagged `COMPRESSOR_FACE` (frontal cone) or `TURBINE_FACE` (from below) | <= 1 % |
| Keep-in wall | skin to keep-in volume distance, on top of each volume's own clearance | 20 mm |
| External stores | faces of bodies tagged `store` | 0 |

How a run goes: (1) with `rules.priority: stealth` (the default) the move budget is lifted, edge sweeps may change by
60 deg and external stores are deleted; (2) a restoration step moves the shape as close to the rules as volume,
overall length / span / height, keep-ins and the aero limits allow, with no radar solve, and never lets a rule end
worse than it started; (3) a rule that still cannot be reached is held near the value restoration found and listed
under `rules_held_at_best` in `summary.json`; (4) the radar descent runs with every rule in the constraint set and
stops at the first design that meets `goal` and every constraint. `rules.priority: scale` keeps the true-to-scale
limits instead. `rules.enforce: false` only reports the rules. A new design variable, `fuselage_flatten`, squeezes
the fuselage towards its belly line and widens it by the inverse factor, so section area and overall height stay.

To apply the rules to a model without any radar solve and get the reshaped STEP, the rule table before and
after, and a deviation map:

```
xband-stealth-opt apply-rules --cad aircraft.step --unit mm --nose +z --up +y -o runs/rules
```

```yaml
goal: {reduction_db: 6.0}        # or mean_dbsm / peak_dbsm over the threat sectors
rules: {priority: stealth, min_fuselage_aspect: 2.2, max_chine_angle_deg: 35, tail_cant_deg: [25, 38]}
boundary:
  face_tags: {12: COATED_CANOPY, 3: FSS_RADOME, 40: COMPRESSOR_FACE, 7: RAM}
  ram_edge_taper: true           # impedance taper within taper_distance_m of leading / trailing edges and chines
  taper_distance_m: 0.10
  sealed_seams: [[4, 5]]         # no PTD line integral on the edge shared by faces 4 and 5
```

Face tags map to boundary operators in the PO integral: `PEC` (default), `RAM` (layer stack `ram_material`),
`COATED_CANOPY` (opaque resistive sheet, `canopy_sheet_resistance` ohm / square), `FSS_RADOME` (band-pass sheet,
a conductor outside `radome_passband_hz`), `ABSORBING_CAVITY` / `PORT_LOAD` / `COMPRESSOR_FACE` / `TURBINE_FACE`
(matched termination with `cavity_loss_db` of extra loss) and `ARRAY_APERTURE` (structural mode only). The edge taper
ramps the normalised surface impedance from `edge_impedance` at the edge to the face's own condition inboard and
scales the PTD term of those edges. The same settings apply to `analyze`.

What these do not do: there is no intake or exhaust duct tracing, so a tagged cavity face is an absorbing
termination and the loss figure is yours to set. Inside its pass band the radome is transparent and nothing behind
it is modelled. The PTD factor of a RAM-treated edge is an engineering estimate (reflection magnitude at the edge,
floored at `edge_floor_db`), not an impedance-wedge solution. A minimum fillet radius at junctions is not measured.
A single fin on the centreline cannot meet the cant rule; that needs a twin-tail layout. The line-of-sight measure
blurs occluder edges by about one skin sample (1/150 of the body length). Tests cover the line-of-sight measure on
a synthetic wall and the plumbing on the toy aircraft; no model with a real duct has been run.

**Validation** (`xband-stealth-opt validate`, also run by `tests/xband/test_em_benchmarks.py`):

| Check | Result | Limit |
|---|---|---|
| Sphere, PO vs Mie series, 8 to 12 GHz (radius 0.25 m) | 0.11 dB | 0.5 dB |
| Flat plate vs closed-form PO, 0 to 30 deg off normal | 0.00002 dB | 0.5 dB |
| Edge-on plate, PTD leading edge = L^2 / pi | exact | 0.5 dB |
| 30 deg wedge, PO + PTD vs exact diffraction coefficients (complex, both polarisations) | 0.012 | 0.03 |
| 90 deg dihedral, two-bounce peak = 8 pi a^2 b^2 / lambda^2 | 0.11 dB | 0.5 dB |
| Plate hidden behind a larger plate (shadowing) | 0 dB | 0.01 dB |
| Gradient vs central differences: smooth body / sharp edges / two-bounce | 3e-10 / 6e-10 / 1e-10 | 1e-6 / 1e-5 / 1e-5 |
| Tiled sum vs all-at-once sum, value and gradient | 7e-16 | 1e-10 |

**Limits, stated plainly.** No creeping waves, no third or higher bounce, no deep-cavity (intake duct) model, no
edge-to-edge or corner diffraction. The two-bounce term treats both surfaces as perfect conductors. PTD is exact first
order for backscatter and on the Keller cone and the usual equivalent-current approximation elsewhere. The occlusion
mask is refreshed every solve but carries no gradient. A radar exactly in the plane of a flat face sits on the
grazing kink of the diffraction coefficients, where only one-sided derivatives exist.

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
