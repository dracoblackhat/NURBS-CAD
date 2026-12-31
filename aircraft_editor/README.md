# Aircraft Design Editor

A hybrid 3D aircraft editor: **Freeform Sculpt** (drag rings, loop vertices, chines and planform
nodes) and **Parametric CAD** (exact tables, analytic sections, continuity, keep-in checks) are
two views of one parametric model, the `AircraftDesignIR`. Switching the pill at the top never
converts anything; both modes write the same JSON.

```
pip install -r requirements.txt            # cadquery brings OCP; nothing else wraps the kernel
cd aircraft_editor/frontend && npm install && npm run build && cd ../..
python -m aircraft_editor                  # http://127.0.0.1:8790
```

For front-end work run `npm run dev` (port 5183, proxies `/api` to 8790). To mount the editor in
a combined app: `app.include_router(aircraft_editor.api.router)` and
`aircraft_editor.api.mount_static(app, "/aircraft")`. Uploaded blueprints and propulsion assets
go to `$AIRCRAFT_EDITOR_DATA` (default: a temp folder).

## How it fits together

| Piece | File | Job |
| --- | --- | --- |
| IR | `ir.py`, `frontend/src/ir/types.ts` | Pydantic v2 / TypeScript mirror of the design. The only thing saved. |
| Profiles | `profiles.py`, `frontend/src/geometry/profiles.ts` | Superellipse loops, NACA 4/5, biconvex, `.dat`, wing layout. Same maths on both sides, pinned by a shared reference file. |
| Proxy | `frontend/src/geometry/proxyTessellator.ts` | Catmull-Rom loft with split normals at sharp creases. Runs on every pointer move (tested under 8 ms for the example fuselage). |
| B-Rep | `ocp_compiler.py` | Direct OCP: `BRepOffsetAPI_ThruSections` with crisp chine edges, wing solids with control-surface sub-solids, ducts, propulsion imports, keep-in checks. |
| Resolver | `face_resolver.py` | Turns zone rules into face indices in the order of the STEP file that was just written and read back. |
| Exports | `solver_exporters.py` | RCS, OpenFOAM, structural and propulsion-sidecar bundles. |
| Service | `api.py` | REST plus `/api/aircraft/ws`, which streams `mesh`, then `resolved`, then `keep_ins`. |

Frame: metres, +X aft, +Y starboard, +Z up. Ring vertex `k` sits at angle `2πk/n` from +Z toward
+Y (0 top, n/4 starboard chine, n/2 keel).

### Dual geometry

While a handle is dragged only the TypeScript proxy is rebuilt. On mouse-up (200 ms debounce), or
on **Rebuild CAD** / **Export**, the IR goes to the server. The first answer is the tessellated
B-Rep (about 0.9 s after a fuselage edit on the example aircraft, unchanged components are
cached); the second confirms the face order against a STEP round trip (about 2 s); the third
carries the keep-in results. The status light is amber while the viewport shows the proxy and
green once the indices are verified.

### Face tags without face indices

The save file never holds a face number. It holds `SurfaceZoneRule`s:

- `component`: every face of a component
- `station_range`: a band of a body between two x stations (or span fractions on a wing)
- `chord_range`: a chordwise strip of a wing, optionally limited in span and to one surface
- `face_centroid_anchor`: 3D points painted on the skin, re-projected with
  `BRepExtrema_DistShapeShape` after every rebuild
- `planar_box`: every face whose centroid lies in a box

Range rules are imprinted on the skin (the shell is split along the boundary and re-sewn), so
the tagged band is a real B-Rep face. The compiler carries each face's origin through moves,
mirrors, booleans, splits and sewing using the OCC history (`Modified` / `IsDeleted` /
`ModifiedSubShape`). `face_resolver.py` then writes the STEP, reads it back, and walks
`TopExp_Explorer(shape, TopAbs_FACE)` over that re-read shape, which is the order
`cem_shape_opt.cad_io` and the solvers see. Rules apply top to bottom; later rules win.

### Exports

| Bundle | Contents |
| --- | --- |
| `rcs/` | `aircraft.step` (metres) and `rcs_config.json` with `patch_count`, per-face `body_names`, `face_tags`, `aero_patch_types`, and an `xband_stealth_opt` block (`patch_tags`, `boundary.face_tags`, `length_unit`). |
| `openfoam/` | One STL per group in metres (`wall_fuselage.stl`, `wall_wing.stl`, `engine_face.stl`, `nozzle_exit.stl`, …) and `manifest.json` (`aero_structural.patches` v1) listing patch type and STEP face indices. |
| `structural/` | Untagged watertight `oml.step` / `oml.brep` and `oml_meta.json` (unit, axes, suggested gmsh groups `OML_SKIN`, `AERO_LOAD`, `ROOT_FIX`). |
| `propulsion/<id>/` | The imported STEP with its `manifest.json` / `tags.json`, untouched. |

### Blueprints to scale

Each blueprint can be scaled two ways. The 2-point ruler takes two clicked points and their real
distance. *Scale from real size* (`blueprint_scale.py`, after `scale_views.py`) measures the
drawing's ink extent in pixels, ignoring specks and thin tick marks, and divides the real span,
length or height by it. The image is not resampled; the editor stores `meters_per_pixel`, turns a
nose-up top view to point along −X, and places the drawing with its forward end at x = 0 on the
centre line. The red box on the image shows what was measured. A sheet with several views is
split with *Cut out top / side / front*: two clicks box a view and it becomes its own layer. Top, Side and Front are
orthographic views, so a calibrated drawing and the model agree across the whole picture.

### Trace dialog

Trace Outline (key 6) opens a dialog with the Top, Side and Front views. Opening a view shows its
image on a Cartesian plane, placed automatically: the drawing's ink extent is measured, a nose-up
drawing is laid along X, the scale comes from the real length (span for the front view), the nose
goes to the origin and the centre line onto the axis. *Cut out this view* crops one view from a
multi-view sheet; *Flip nose/tail*, *Turn 90°*, *Click nose, then tail* and *Set origin* correct a
wrong guess. The outline is clicked on one side of the axis and mirrored to the other (`mirror` on
the trace; switch it off for an unsymmetric side profile). *Build 3D model* combines the views:
widths from the top outline, heights from the side outline, and a section shape that is round,
diamond, rounded box, chined lens, flat bottom, or the traced front outline. The same placement
is stored on the blueprint, so the 3D views show the drawings aligned with the body.

### Tracing outlines

The Trace Outline tool (key 6) works in the flat Top, Side and Front views: click point by point
around an outline, as with a map's distance ruler. Every segment shows its real length; clicking
the first point, a double-click or Enter closes the outline. Outlines are stored in the save file
(`traces`), are never compiled, and can be edited by dragging their points or typing coordinates.
From the inspector a closed outline becomes geometry (`geometry/trace.ts`): *Make body* slices the
top outline for each ring's width and centre line and the side outline for its height, with a
ring at every kink; *Make wing* / *Make fin* slice a planform for leading edge and chord.

## Things worth knowing

- **+X forward** in the export dialog mirrors x → −x and keeps +Y starboard, so that frame is
  left-handed. Use it only for solvers that expect nose-positive x; `rcs_config.json` records it.
- **Boolean union** of all bodies is opt-in. On the example aircraft it takes about a minute;
  tags survive it. Without it the export is a compound of closed solids. The structural OML is
  always fused.
- A default OCP STEP reader returns millimetres for the metre file, in the same face order;
  `xband_stealth_opt.length_unit` is set to `"mm"` for that reason.
- RCS material `DIELECTRIC` is written as xband's `COATED_CANOPY`, `ABSORBER_CAVITY` as
  `ABSORBING_CAVITY`.
- *Snap to parent skin* is resolved by the B-Rep compiler only; the proxy shows the part at its
  typed offset until the rebuild lands.
- Painting, the face table and the keep-in overlay need the exact B-Rep, so they wait for the
  rebuild after a sculpt.
- `python -m pytest tests` covers the kernel, resolver, exports and API; `npm test` in
  `frontend/` covers proxy/kernel parity. Regenerate the shared reference with
  `python aircraft_editor/frontend/scripts/make_reference.py` after changing `profiles.py`.

## Keys

`1`–`5` tools, `Tab` sculpt/CAD, `R` rebuild, `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo, `Delete`
remove the selection, `Esc` deselect. In lasso paint mode the middle mouse button orbits.
