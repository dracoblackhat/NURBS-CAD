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
