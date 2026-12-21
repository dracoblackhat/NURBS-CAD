# structural_packaging

Deterministic structural and systems-packaging pipeline. Stage 1 is the input
contract in `schemas/` (Pydantic v2).

SI units. Body frame: x aft, y starboard, z up (same as `aero_structural`).

| File | Models |
|---|---|
| `oml.py` | `OmlFile` (STEP/BREP path, unit, axes), `ParametricOml` (`SweptWing`, `Fuselage`) |
| `cg.py` | `CgTarget` (`cg_target`, `tolerance` half-width box) |
| `subsystems.py` | `FuelTank`, `CryoTank`, `Duct`, `Avionics`, `Actuator`; `fit` = `rigid` (fixed `envelope`) or `conformal` (expandable to `max_expansion`) |
| `structure.py` | `RibSparGrid` (spars at constant x, ribs at constant y, optional decks) |
| `materials.py` | `Material`, presets Ti-6Al-4V, AlSi10Mg, Inconel 718, Al 7075-T6 |
| `loads.py` | `LoadCase` (load factor in g, body rates, `AeroLoad`) |
| `manufacturing.py` | `ManufacturingConstraints` (min strut, overhang angle, CNC stock, mass reduction, yield SF) |
| `config.py` | `PipelineConfig`: cross-checks, `ordered_subsystems()`, `fingerprint()` |

```
python -m structural_packaging.schemas                    # JSON Schema
python -m structural_packaging.schemas examples/structural_packaging/uav_config.json
```

Determinism: models are frozen, unknown keys and NaN/inf are rejected,
placement order is (priority, name), and `fingerprint()` is the SHA-256 of the
canonical JSON.

Material presets are typical handbook values for sizing, not design allowables.

## Stage 2: conformal packer and CG solver (`packaging/conformal_packer.py`)

```
python -m structural_packaging.packaging.conformal_packer \
    examples/structural_packaging/uav_config.json --out packing_out
```

or `pack(cfg, base_dir=..., out_dir=...)`.

1. **OML to inner mould line.** Each OML solid (STEP/BREP through OCP, or the
   parametric wing/fuselage) is tessellated and turned into a signed-distance
   field on a Cartesian voxel grid, exact to the triangles near the surface.
   The inner mould line is the level set `sdf + skin_thickness = 0`.
2. **Shaping.** Rigid items are boxes/cylinders. Conformal items are level
   sets: clipped by the inner mould line less their wall clearance, by rigid
   items and earlier conformal items less the service clearance, then grown
   from a seed until they hold their volume. They cannot protrude by
   construction. Ducts with `inlet`/`outlet` grow around their centreline and
   are placed first. `cells` splits a conformal item (forward and aft tanks),
   `mirror_y` mirrors it about y = 0.
3. **CG solve.** Seeded SciPy differential evolution over rigid positions,
   conformal seed positions (x, y), the volume share of each cell and the
   volume scale up to `max_expansion`. Objective: CG of every tank fill state
   (default full and empty) inside `cg_margin` of the tolerance box, with zero
   containment, clearance, anchor or volume violation. Mass includes fixed
   masses and an estimate of skin and rib/spar webs. It runs on a coarse grid
   (`solve_voxels`), then the layout is rebuilt on `export_voxels`.
4. **Export.**
   - `<name>.stl`, `<name>_keepout.stl`: body, and body grown by its wall
     clearance (stopped at the inner mould line). Metres, body frame.
   - `inner_mould_line.stl`
   - `packing_fields.npz`: grid, `phi_inner`, `labels`, `keepout` voxel maps.
   - `packing_result.json`: placements, per-state mass, CG and inertia tensor
     about the CG, per-subsystem mass properties, clearance checks, `converged`.
   - `packing_preview.png`

Partial tank fills settle along -z (level flight). The run is deterministic:
the same config gives byte-identical output.

Limits: conformal solids are meshes and voxel fields, not BREP; rigid items
keep their axis alignment; a conformal region is not forced to be one
connected piece; resolution is the voxel size, so thin wings need a high
`export_voxels` and `z_refinement`.

## Stage 3: Cartesian slicing and normal rib/spar frame

`slicer/cartesian_slice.py`, `cad/normal_frame.py` (needs OCP)

```
python -m structural_packaging.cad.normal_frame \
    examples/structural_packaging/uav_config.json --packing packing_out --out frame_out
```

`--packing` reuses a stage-2 directory when its fingerprint matches the config,
otherwise the packer runs first. In code: `slice_structure(cfg, packing)` then
`build_frame(cfg, packing, out_dir=...)`.

1. **Slicing.** Ribs are YZ planes (constant x) at `rib_spacing`, spars XZ
   planes (constant y) at `spar_spacing`; `grid.rib_plane = "xz"` swaps them.
   On each plane the inner mould line is evaluated exactly from the OML
   triangles at `slicing.resolution`, on both faces of the plate.
2. **Cut around systems.** Per plane, `material = max(inner mould line,
   clearance_i - distance_i)` over every placed subsystem, with clearance =
   wall + service clearance. Ligaments under `min_web_depth` are removed. Each
   remaining piece is classified: `full_web`, `ring_frame`, `notched_web`,
   `upper_bridge` / `lower_bridge` (the cut spans the section), `side_frame`.
3. **Mounts.** Cradles (saddles) under rigid cylindrical tanks and ducts on
   every plate their axis crosses; two rails with four drilled bosses
   (hardpoints) under other rigid boxes, between the neighbouring plates; a
   clevis (two lugs, pin bore, root bar to the nearest plate) at the end of
   each actuator away from its `anchor`.
4. **Export.** Plates are extruded polygons with holes, fused with the mounts
   by OpenCascade into watertight solids:
   - `baseline_ribs_spars.step` (millimetres, body frame)
   - `packaging_verification.json`: validity and free-edge count, mass
     properties, plate table with roles, mount list, clearance of the finished
     solid to every subsystem, depth below the OML, and the CG per fill state
     with the real frame mass in place of the stage-2 web estimate
   - `baseline_ribs_spars.png`

Limits: plate outlines are polylines traced at `slicing.resolution`, not
splines; no skin and no deck (XY) plates in the STEP; a conformal tank reaches
the wall clearance everywhere, so it interrupts the plates it crosses rather
than leaving bridges; mounts are simple parametric parts, not sized for load;
pieces that only the skin would join stay separate solids.

## Stage 4: multi-G and inertial stress simulation (`mesh/`, `fea/`)

    python -m structural_packaging.fea.stress_solver config.json --out out/

Runs stages 2 and 3 if `out/` does not hold them for this config fingerprint,
or call `run_fea(cfg, packing, frame, out_dir=...)`. Needs `gmsh`, `meshio`
and the CalculiX `ccx` binary.

1. **Mesh (`mesh/gmsh_model.py`).** A conformal mid-surface shell model built
   in the gmsh OCC kernel: the OML skin, every rib and spar piece trimmed to
   the skin, and the mounts, fragmented once so webs, skin and crossing webs
   share nodes. Physical groups written to `structure.msh`:

   | group | elements | meaning |
   | --- | --- | --- |
   | `OML_SKIN` | shells | skin, `oml.skin_thickness` |
   | `AERO_LOAD` | shells | same faces, pressure-loaded side |
   | `RIB_SPAR_WEBS` | shells | rib and spar webs, grid thickness |
   | `FLANGES_CAPS` | beams | web-to-skin lines, `fea.cap_width` x `cap_thickness` |
   | `JOINT_HUBS` | beams | rib/spar crossing lines, `fea.hub_size` square |
   | `SYSTEM_MOUNTS` | beams | hardpoint rails, clevis root bars; cradle arcs are node sets on the webs |
   | `ROOT_FIX` | lines | skin trace of the root plane, clamped in all six freedoms |

   The root plane is `fea.root_axis` / `fea.root_station` (default y = 0, or
   the lowest station for a half model). Sliver triangles left by the boolean
   are collapsed before the mesh is raised to second order.
2. **Loads (`fea/loads.py`).** Each load case runs at full and at empty fuel
   (`fea.fuel_states`). Per case:
   - the structure carries `-n g` as a body force;
   - every placed subsystem, and every fixed mass, applies `m (-n g)` (plus
     the angular terms about the CG when the case has rates) at its
     attachment: hardpoint bosses, clevis pin, cradle arcs, or for conformal
     tanks the bay walls within clearance. The nodal forces are the
     least-norm set with the same resultant and moment about the item's CG;
   - cases with an `aero` block get a lifting pressure on `AERO_LOAD`:
     spanwise Schrenk (or elliptic / uniform), chordwise power law centred at
     `fea.chordwise_centre`, acting along the surface normal and scaled so the
     lift equals `n x` all-up weight.
3. **Solve (`fea/calculix.py`, `fea/stress_solver.py`).** One CalculiX deck,
   one linear static step per case: S6 shells, B32R beams. Results are read
   from the `.frd` on the expanded 3D mesh.

Outputs: `structure.msh`, `fea_model.inp` / `.frd`, `fea_<case>.vtu` (U,
von_mises, principal stresses s1 >= s2 >= s3 and the vectors `s1_path`,
`s3_path` = principal direction x value, for stress-path glyphs or
streamlines), `fea_results.npz` (node and per-shell-element fields),
`fea_von_mises.png`, and `fea_summary.json`: per case the applied loads per
subsystem, resultant, root reaction, maximum displacement, per-group peak and
99.9th-percentile von Mises and principal stresses, safety factor on yield
against the required one, and the governing case.

Limits: the pressure field is an analytic lift distribution, not CFD (the
`aero_structural` module provides that); linear static, one isotropic
material, no buckling; caps and hubs are beams on the junction lines; the
safety factor uses the 99.9th-percentile stress because point loads at single
nodes (clevis pin, bosses) give mesh-dependent peaks, which are reported
separately; a conformal tank loads its bay walls evenly rather than through
a modelled bladder.

## Stage 5: generative topology optimisation and reconstruction (`topopt/`, `reconstruct/`)

    python -m structural_packaging.reconstruct.brep config.json --out out/

Runs stages 2 to 4 if `out/` does not hold them for this config, then the
optimiser, then the reconstruction. `python -m structural_packaging.topopt.simp`
stops after the optimiser. Settings are in the `topopt` block.

1. **Design domain (`topopt/domain.py`).** Each rib and spar is optimised in its
   own plane on a grid of square density cells (`topopt.cell_size`, default
   twice `slicing.resolution`). A cell exists only where the baseline plate is
   solid on every sample, so the inner mould line and every keep-out with its
   clearance are excluded outright: those cells are not in the model. Frozen
   solid (non-design):
   - `FLANGES_CAPS`: band `rim_width` along the inner mould line;
   - `JOINT_HUBS`: band `hub_width` along every rib/spar crossing;
   - `SYSTEM_MOUNTS`: cradle rims, rail ends, clevis roots (`mount_pad`);
   - `ROOT_FIX`: lugs where the root plane meets the skin;
   - plate regions the stage-4 mesh did not cover.
   `OML_SKIN` is outside every plate and is left as built.
2. **Loads.** The stage-4 shell displacements are interpolated to the plate
   grid and turned into nodal forces with the solid-plate stiffness; the
   forces on the frozen interfaces (where skin, crossing webs and mounts act)
   are kept for every load case, put in exact equilibrium per connected piece,
   and the piece is held statically determinate.
3. **Optimiser (`topopt/simp.py`, JAX float64).** Design variables, then the
   Helmholtz PDE filter (solved exactly by a cosine transform, radius
   `filter_radius`), smoothed Heaviside projection (beta doubled up to
   `beta_max`), the additive overhang filter along the in-plane build
   direction (a cell prints only on the three cells beneath it, which is the
   45 degree rule; plate edges count as supported), SIMP stiffness
   (`penal`), plane-stress Q4 solve per load case. The problem is

       minimise    total compliance over the load cases
       subject to  kept fraction <= 1 - target_mass_reduction
                   p-norm of (von Mises x required safety factor / yield) <= 1

   solved by the Method of Moving Asymptotes with JAX reverse-mode
   sensitivities. The linear solve is a SciPy sparse factorisation behind a
   JAX custom VJP (`solver: "cg"` is a matrix-free JAX alternative). Plates
   run in `workers` processes; results do not depend on the worker count.
4. **Reconstruction (`reconstruct/brep.py`).** Per plate the density becomes a
   signed distance field on a 4x finer grid; its zero level is contoured
   (marching squares: a plate is a prism, so this is the plate's
   marching-cubes surface in section), each void outline is Taubin-smoothed
   and fitted with a periodic B-spline, extruded, and cut from the exact
   stage-3 plate solid. The plates are fused with the exact stage-3 mount
   solids (cradles, hardpoint rails and bosses, clevis lugs).

Outputs: `topopt_fields.npz` (density, cell mask and frozen-group bits per
plate), `topopt_summary.json` (per plate: kept fraction, compliance ratio,
peak utilisation, safety factor, governing case), `topopt_density.png`,
`optimized_ribs_spars.step` (millimetres), `optimized_ribs_spars.stl`,
`optimized_frame.json` (watertightness, mass against the baseline,
clearances, containment), `optimized_ribs_spars.png`.

Limits: the optimisation is per plate and in-plane, with the interface loads
of the baseline solution held fixed, so load redistribution between plates
after material is removed is not captured; rerun stage 4 on the optimised
frame before relying on the safety factors. The plates stay constant
thickness (no out-of-plane sculpting). The overhang rule is applied along the
plate axis nearest to the build direction. Mounts are the stage-3 OpenCascade
solids; build123d, when installed, receives the fused result as a part
(`reconstruct(...)["part"]`) and re-checks it, it does not rebuild the mounts.

## Stage 6: post-optimisation void filling (`packaging/void_filler.py`)

    python -m structural_packaging.packaging.void_filler config.json --out out/

Runs stages 2 to 5 if `out/` does not hold them, then
`fill_voids(cfg, packing, frame, fields, optimized, out_dir=...)`. It acts on
every conformal subsystem with `max_expansion > 1`, in priority order.
Settings are in the `void_fill` block.

1. **Free space.** On a local grid of cubic voxels (`void_fill.voxel`) around
   the stage-2 body: inside the inner mould line by the wall clearance, clear
   of every other subsystem, and at least the subsystem's wall plus service
   clearance from the optimised struts (plate outlines with the stage-5
   pockets, extruded by the plate thickness) and from the mounts. The same
   test against the solid baseline webs gives the newly opened voids.
2. **Growth.** Each cell of the body grows outward through the free space in
   geodesic layers, one voxel of travel along a free path per layer, up to
   `reach`. A cell therefore passes a web only through a pocket wide enough
   for it plus clearance on both sides. Different cells keep the clearance
   between them.
3. **Volume split.** The number of layers per cell is chosen to maximise the
   total contained volume, subject to: each cell at most `max_expansion` times
   its stage-2 volume, and the CG at every constrained fill state inside
   `cg_margin` of the tolerance box, computed with the optimised frame mass in
   place of the baseline frame. All cells at their cap is tried first; if the
   CG rejects it, a seeded differential evolution plus a greedy top-up finds
   the split.

Outputs: `expanded_systems.step` (millimetres; every subsystem: exact solids
for rigid items, faceted watertight solids for conformal ones),
`<name>_expanded.stl` at full voxel resolution, `expanded_systems.png`, and
`void_fill_report.json`: per subsystem and cell the volume before and after,
the opened void volume, how much of the growth lies in space the pockets
opened, the smallest gap to the struts, and the mass and CG per fill state
before and after.

Limits: added contents are taken as evenly filled and the dry mass is not
increased for the larger bladder; growth is in whole voxel layers, so a cap is
met to within one layer; conformal solids in the STEP are faceted, on a grid
`step_decimation` voxels coarse; rigid items are not moved or resized.

## Stage 7: command line, HTTP API and end-to-end verification (`pipeline.py`, `cli.py`, `api.py`)

`pipeline.py` runs the stages in order in one output directory. A stage whose
outputs are already there for the same config fingerprint is not computed
again, so `run-all` after `simulate` only adds the later stages.

    python -m structural_packaging.cli run-all examples/structural_packaging/uav_config.json --out run

| Command | Runs up to | Main outputs |
|---|---|---|
| `pack-cg` | stage 2 | `packing_result.json`, keep-out STL |
| `slice` | stage 3 slicing | `slices.json` |
| `build-frame` | stage 3 frame | `baseline_ribs_spars.step`, `packaging_verification.json`, `intersections.json`, `preview_before.glb/.vtk` |
| `simulate` | stage 4 | `fea_summary.json`, `fea_<case>.vtu` |
| `optimize` | stage 5 | `optimized_ribs_spars.step`, `optimized_frame.json`, `optimized_verification.json`, `preview_after.glb/.vtk` |
| `fill-voids` | stage 6 | `expanded_systems.step`, `void_fill_report.json` |
| `run-all` | everything | all of the above, `pipeline_status.json` |
| `serve` | | starts the HTTP API |

Each command prints a JSON summary and exits with 0 when every check passed,
1 when a stage reported a failed check, 2 on an error. `optimize` and
`run-all` take `--no-verify` to skip the stress re-check.

Added outputs:

- `slices.json`: every rib (YZ plane) and spar (XZ plane) with its station,
  thickness and, per piece, the outer polygon and holes in plate coordinates.
- `intersections.json`: overlap of each placed subsystem with the baseline
  plates. Rigid items: volume of the boolean common with the exact envelope.
  Conformal items: deepest frame surface point inside the body level set.
- `optimized_verification.json`: the stage-4 simulation solved again on the
  optimised frame. The shell model is rebuilt with the stage-5 pockets cut
  from the webs and loaded with the same aerodynamic and subsystem inertial
  loads at full and empty fuel; full results are in `verify/`. It reports the
  safety factor per case, the single highest nodal von Mises stress of the
  whole model (`peak_von_mises`) and whether it is below yield.
- `optimized_frame.json` now has `web_mass_reduction`: the rib and spar plates
  alone, before and after, without the mounts.
- `preview_before.glb/.vtk` (baseline frame and placed subsystems) and
  `preview_after.glb/.vtk` (optimised frame and expanded subsystems). GLB is
  y-up with one named mesh per part; the VTK file is binary polydata with a
  `part` cell scalar.

### Browser front end

`python -m structural_packaging.cli serve --port 8030 --runs ./runs`, then open
`http://127.0.0.1:8030/`. One self-contained page (`static/index.html`, no
external scripts): run list, config editor with the example and a Run button,
live stage progress, a WebGL viewer (before, after, von Mises of the baseline
and of the re-solved optimised frame per load case, parts can be hidden), the
four acceptance checks, 2D slice plots per rib and spar, CG tables with the
tolerance box, and downloads. `/docs` still lists the endpoints.

### HTTP API

    python -m structural_packaging.cli serve --port 8030 --runs /data/runs
    uvicorn structural_packaging.api:app

| Endpoint | Returns |
|---|---|
| `POST /api/structural/runs` | body `{"config": {...}, "upto": "fill-voids", "verify": true}`; starts the run, 202 with its id |
| `GET /api/structural/runs` | stored runs |
| `GET /api/structural/runs/{id}` | state of every stage with its summary and the files available |
| `GET .../{id}/slices?family=rib&plate=<id>` | 2D slice JSON |
| `GET .../{id}/cg` | CG reports before optimisation, of the baseline frame and after void filling |
| `GET .../{id}/reports/{name}` | `packing`, `frame`, `intersections`, `fea`, `topopt`, `optimized`, `verification`, `void_fill`, `slices`, `status` |
| `GET .../{id}/preview/{before\|after}.{glb\|vtk}` | 3D previews |
| `GET .../{id}/fea`, `.../fea/{case}.vtu?optimized=true` | stress fields of the baseline or the re-checked optimised frame |
| `GET .../{id}/step/{name}.step` | `baseline_ribs_spars`, `optimized_ribs_spars`, `expanded_systems` |

The run id is the first 16 hex digits of the config fingerprint, so posting
the same config again reuses the stored outputs. The pipeline runs in a child
process, one run at a time; the endpoints are async and only read its files.
A result that is not there yet gives 409. Runs are kept under
`STRUCTURAL_PACKAGING_RUNS` (default: the system temp directory).

Limits: no authentication and no upload endpoint, so an OML given as a STEP or
BREP file must be an absolute path on the server; run state is lost with the
server process (the files stay and a new POST picks them up).

### Tests

`tests/test_ribforge_full.py` runs the whole pipeline once on a small fuselage
(about 3 minutes) and checks:

- (a) the CG before optimisation is inside the tolerance box, empty and fuelled;
- (b) the exported `baseline_ribs_spars.step`, read back, has zero common
  volume with every rigid subsystem and no surface point inside any conformal
  one, and the check does report a subsystem moved onto a rib;
- (c) `optimized_ribs_spars.step` removes at least 40 % of the web mass
  (report and the two STEP volumes), and the re-solved optimised frame keeps
  its highest von Mises stress below yield and the required safety factor
  under all subsystem inertial loads;
- (d) void filling raises the tank volume, keeps the CG in the box and the
  clearance to the optimised STEP;
- the slice JSON, both previews, every CLI command and every API endpoint.
