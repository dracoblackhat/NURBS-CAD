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

### propulsion_core turbine blade limit and LN2 pre-cooler

Turbine blades (HPT and LPT) are single crystal (CMSX-4). The cycle checks the blade
metal temperature `T_gas,rel - phi_cool*(T_gas,rel - Tt3)` against `t_metal_max`
(1373 K) and the compressor delivery temperature against `tt3_max` (1000 K). When
either is exceeded an LN2 pre-cooler ahead of the fan switches on by itself and
lowers Tt2 by exactly the amount needed; outputs `dt_precool`, `ln2_flow`,
`ln2_per_fuel`, `t_blade`. `EngineSpec` fields: `blade_metal_limit_k`,
`cooling_effectiveness`, `precooler` (`auto` or `off`). The optimisers search with
the pre-cooler frozen at the starting design.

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
