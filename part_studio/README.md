# part_studio: parametric modelling core

The modelling core of the platform: multi-body Part Studios with a 2D constraint
solver, a history-based feature tree, direct editing of imported geometry, variables
and configurations. Kernel: OpenCascade (OCP). The document is plain JSON, so the
browser front end, storage and the other tools (CEM solver, optimiser) share one format.

```python
from part_studio import PartStudio, Sketch

ps = PartStudio("bracket")
ps.add_input("length", "length", "60 mm")            # configuration input
ps.variable("t", "5 mm")                             # variable table entry

s = Sketch()
r = s.rectangle(0, 0, 60, 30)
s.constrain("coincident", f"{r[0]}.start", "origin")
s.constrain("length", r[0], value="#length")
s.constrain("length", r[1], value="30 mm")
sk = ps.add_sketch("top", s)
ps.add("extrude", id="plate", profile=sk, depth="#t")

p = Sketch(); p.point(10, 15)
ps.add_sketch("face:plate.end", p, id="hp")
ps.add("hole", id="hole", location="hp", standard="ISO", size="M5", end="through")
ps.add("linear_pattern", features=["hole"], direction="x", distance="(#length - 20 mm) / 2", count=3)
ps.add("fillet", edges={"type": "edge", "parallel": "z"}, radius="3 mm")

ps.expand_matrix({"length": [60, 80, 100, 120]})     # configuration matrix
res = ps.regenerate("length=100")
res.export_step("bracket_100.step")
res.mesh()                                           # triangles + pickable face/edge names for the viewer
ps.save("bracket.partstudio.json")
```

## Layout

| File | Role |
| --- | --- |
| `expressions.py` | Unit-aware expressions: `#var`, `mm/in/deg`, functions, conditionals. No `eval`. |
| `sketch.py` | Entities, constraints, Gauss-Newton solver, DOF / redundancy / conflict report. Pure numpy. |
| `geometry.py` | Sketch planes, sketch curves to kernel edges, region detection. |
| `state.py` | Bodies, persistent face/edge names, selection queries. |
| `features.py` | All feature implementations. |
| `studio.py` | Document, regeneration (incremental cache, rollback, per-feature errors), configurations, JSON. |
| `kernel.py` | OpenCascade helpers, tessellation, STEP/IGES/BREP I/O. |
| `surfacing.py` | Surface and 3D-curve features. |
| `analysis.py` | Surface diagnostics (curvature, zebra, dihedral, draft). |
| `sheetmetal.py` | Sheet-metal model, folded solid, flat pattern, DXF. |
| `frames.py` | Structural frames, gussets, end caps, cut list. |
| `assembly.py` | Assembly document, mate connectors, mates, relations, solver, interference, mass, in-context. |
| `standard_content.py` | Bolts, screws, nuts, washers, ball bearings with ready-made connectors. |
| `script/` | PartScript: parser, checker, sandboxed interpreter, reference, bundled generators. |
| `mcp_server.py` | MCP server for writing, testing and saving custom features. |

## What is in

- **Multi-body**: every feature takes `operation` (`new`/`add`/`remove`/`intersect`) and an optional body
  `scope`. Sketches and planes are shared by any number of features (master layouts). Cuts that split a
  part produce extra bodies; adds that bridge bodies merge them.
- **Sketching**: points, lines, circles, arcs, splines, construction geometry, on standard planes, offset
  planes or planar faces. Constraints: coincident, horizontal, vertical, parallel, perpendicular, tangent,
  concentric, equal, symmetric, midpoint, collinear, fix. Dimensions (all expression-driven): distance
  (incl. horizontal/vertical), length, radius, diameter, angle. Region selection: nested (default), all, or
  picked regions.
- **Features**: extrude, revolve, sweep, loft (profiles, apex points, guide curves, centre-line path), rib,
  shell, draft, hole (simple / counterbore / countersink, ISO metric table), fillet (constant, variable,
  full-round), chamfer (equal, two-distance, distance-angle), boolean, linear / circular / curve patterns
  of bodies or features, mirror, transform, planes, delete body.
- **Direct editing** (works on imported STEP/IGES with no history): move face (offset, translate, rotate),
  replace face, delete face, modify fillet (new radius or remove).
- **Variables and configurations**: variable features in the tree, typed configuration inputs (length,
  angle, number, integer, boolean, enum), named configurations, per-configuration feature overrides,
  expression-driven suppression, matrix expansion and batch STEP export.
- **Persistent references**: faces are named by the feature that makes them (`plate.end`,
  `plate.side.L2`, `hole.1.bore`) and tracked through later features; edges are named by the faces they
  separate (`plate.end|plate.side.L2`). Geometric queries (`{"type": "edge", "parallel": "z"}`) are also
  stored as-is and re-evaluated on every regeneration.

## Surfacing, diagnostics, sheet metal, frames

- **Surfaces and curves are bodies** like any other: `surface_extrude`, `surface_loft`, `boundary_surface`
  (two curves, or a four-sided patch with cross curves), `fill_surface` (N-sided, G0/G1/G2 to neighbours,
  through points), `ruled_surface`, `offset_surface`, `thicken`, `trim`, `mutual_trim`, `knit` (to a solid
  when watertight), `projected_curve` (onto faces, or from two sketches), `bridging_curve` (G0/G1/G2).
- **Diagnostics** on a regeneration result: `res.curvature(kind="gaussian"|"mean"|"max"|"min")`,
  `res.zebra()`, `res.dihedral()` (per-edge angle and G0/G1/G2 class), `res.draft_analysis(pull, min_angle)`.
  Each returns mesh arrays with per-vertex values and colours plus numeric summaries.
- **Sheet metal**: `sheet_metal` (base wall, thickness, bend radius, K-factor), `flange`, `hem`,
  `sheet_metal_cut`. Walls and bends are stored once in flat coordinates; the folded solid and
  `res.flat_pattern()` (outline, bend table with allowance / deduction, area) are both generated from
  that on every regeneration. Bend reliefs on partial flanges and corner reliefs where two bends meet
  are added automatically. `res.export_flat_dxf(path)` writes outline and bend-line layers.
- **Frames**: `frame` routes a library profile (square / rectangular / round tube, angle, channel,
  I-beam, flat, bar) or a custom sketch profile along sketch lines and arcs, 3D polylines or model
  edges, one body per member, with mitred or butt (coped) corners. `gusset`, `end_cap`, and
  `res.cut_list()` (grouped members with cut length, end angles and totals, plus plates).

```python
ps.add("sheet_metal", id="sm", profile=sk, thickness=2, bend_radius=3, k_factor=0.4)
ps.add("flange", id="fl", edges={"wall": "sm", "flat_point": [50, 0]}, length=20)
res = ps.regenerate()
res.flat_pattern()["bend_lines"]; res.export_flat_dxf("flat.dxf")

ps.add("frame", id="fr", profile={"type": "square_tube", "size": 40, "wall": 3}, path=layout_sketch)
ps.regenerate().cut_list()
```

## Assemblies and kinematics

```python
from part_studio import Assembly

asm = Assembly("hinge", {"base": base_studio, "arm": arm_studio})
asm.insert("base", id="base", fixed=True)
asm.insert("arm", id="arm")
c1 = asm.connector("base", edge={"type": "edge", "curve": "circle", "extreme": "z"})   # hole centre, Z out of the part
c2 = asm.connector("arm", edge={"type": "edge", "curve": "circle", "extreme": "-z"})
hinge = asm.mate("revolute", c1, c2, flip=True, limits={"rz": ["-90 deg", "90 deg"]})  # one mate locates and orients
bolt = asm.insert_standard(kind="hex_bolt", size="M8", length=30)
asm.mate("fastened", asm.connector("arm", edge={"type": "edge", "curve": "circle", "extreme": "z"}),
         f"{bolt}.under_head", flip=True)
asm.set_value(hinge, "rz", "30 deg")
asm.solve()                      # -> converged, remaining DOF, redundant constraints, limits hit
asm.interferences(); asm.mass_properties(); asm.bom()
asm.sweep(hinge, "rz", "-90 deg", "90 deg", steps=36)["first_collision"]
```

- **Mate connectors** are frames picked from a planar face (centre, normal), a cylindrical face (axis), a
  circular or straight edge, a library part's named connector, or explicit coordinates. They are stored as
  selections, so they follow the part when its Part Studio changes.
- **Mates**: fastened, revolute, slider, cylindrical, pin-slot, planar, ball, parallel. Open chains are
  placed exactly; closed loops (four-bar linkages and the like) are solved numerically. The solver reports
  the remaining degrees of freedom and redundant constraints.
- **Relations**: gear (teeth or ratio), rack-and-pinion, screw (pitch), linear. Driving any coupled mate
  moves the whole train; a travel limit anywhere in the train stops it and is reported.
- **Checks**: `interferences()` (overlap volume per pair), `clearance(a, b)`, `sweep(...)` (collision
  detection along a motion), `mass_properties()` (mass, centre of gravity, inertia tensor), `bom()`.
- **Standard content**: hex bolts (ISO 4017), socket head cap screws (ISO 4762), hex nuts (ISO 4032),
  plain washers (ISO 7089) M3 to M20, and deep groove ball bearings (62x, 60xx, 62xx).
- **In-context editing**: `asm.update_context("cover")` writes the neighbouring components, at their
  assembled positions, into the cover's own Part Studio as reference bodies. Its sketches can project
  their edges (`projections={...}`), features can pick their faces or use them as boolean tools. They
  are never part of the studio's output. Call it again after the assembly changes to refresh.

## Custom features (PartScript) and the MCP server

PartScript is the built-in language for custom features: C-like, typed, unit-checked
(`5 mm + 2` and `sin(5 mm)` are errors), and sandboxed (its own interpreter, no files, network
or imports, with step, time and size budgets). A script declares features with typed parameters;
inside the body every native feature is a function, sketches are objects, and the model can be
queried and measured. Full reference: `python -c "from part_studio.script.docs import reference; print(reference())"`.

```
feature Plate {
    name: "Plate";
    param length width = 40 mm { min: 1 mm };
    param length thickness = 5 mm;
    body {
        var s = sketch("top");
        s.rectangle(0 mm, 0 mm, width, width);
        var e = extrude({ profile: s, depth: thickness });
        fillet({ edges: { type: "edge", parallel: "z", body: e.bodies[0] }, radius: 3 mm });
    }
}
```

```python
ps.add_script(source)                          # stored in the document, shown in ps.toolbar()
ps.add("Plate", width="#w / 2", thickness=6)   # used like a native feature; arguments are expressions
ps.add("SpurGear", teeth=24, module="2.5 mm")  # bundled generators are embedded on first use
ps.toolbar()                                   # native features + custom ones with their parameter forms
```

- A custom feature is one entry of the feature tree. It regenerates with the rest, is cached, reports
  script errors with line and column, and on failure leaves the model untouched.
- Faces made inside a script keep stable names (`<instance>_<sub-feature id>.end`), so later features
  can refer to them.
- Bundled generators in `script/library/`: `spur_gear` (involute), `lattice_infill` (cubic lattice in a
  block or an existing body, optional skin), `airfoil_wing` (NACA 4-digit loft with taper, sweep,
  dihedral, twist).
- Saved scripts live in `$NURBS_CAD_SCRIPTS`, `$NURBS_CAD_DATA/scripts` or `~/.nurbs-cad/scripts` as
  `<name>.pscript` and appear in every toolbar.

**MCP server**, so Claude can write the features a user asks for (`pip install mcp`):

```
claude mcp add partscript -- /path/to/python -m part_studio.mcp_server
```

Tools: `language_reference`, `list_features`, `validate_script` (errors with line and column),
`run_script` (runs a feature and returns volume, area, bounding box, face and edge counts, log, optional
STEP export), `save_script`, `list_scripts`, `get_script`, `add_feature_to_studio`. The server only
writes inside the script library and the workspace folder (`--library`, `--workspace`).

## Import and export

`part_studio.exchange` reads and writes by file extension; `studio.import_cad(path)`, `studio.import_dxf(path)`,
`result.export(path)` and `assembly.export(path)` use it.

| Format | Import | Export | How |
|---|---|---|---|
| STEP, IGES, BREP | yes | yes | OpenCascade, exact geometry |
| STL, OBJ, glTF / GLB | yes | yes | built in; imports are sewn into a solid when the mesh is closed |
| DXF | yes (2D, into a sketch) | yes (sketches, flat patterns, drawings) | built in |
| Rhino 3DM | meshes, NURBS curves and surfaces | meshes | `rhino3dm`; trimmed faces come in untrimmed |
| DWG | with the ODA File Converter | with the ODA File Converter | free converter, set `NURBS_CAD_ODA` |
| Parasolid X_T, ACIS SAT, SolidWorks, Creo, NX, CATIA, Inventor | through a translator | through a translator | see below |

The last row are closed formats: reading them needs the vendor's kernel or a licensed translator (Datakit, CAD
Exchanger, HOOPS Exchange, or the CAD system itself). `exchange.register_translator(extensions, importer, exporter)`
or `exchange.command_translator(extensions, "converter {input} {output}")` plugs one in and the files then import
like any other. Without one, the import fails with a message that says so. `exchange.formats()` lists what the
running installation can do.

## Known limits

- PartScript: names, calls and argument counts are checked at compile time, types and units at run
  time; no user-defined types, closures or try/catch; a script cannot call another custom feature;
  reference geometry it selects must exist before the feature in the tree.
- Assemblies: no sub-assemblies, no tangent or width mates, ball mates cannot be driven; collision
  detection samples the motion at the steps you ask for; library parts have nominal dimensions and no
  modelled threads; an in-context snapshot is refreshed on request, not live.
- Boundary surfaces take two curves, or two plus two cross curves (no general curve networks).
  Mutual trim works on two surfaces at a time.
- Zebra values are computed per vertex for one view direction; a live viewer should run the same
  formula in a shader from the returned normals.
- Sheet metal: flanges go on straight edges and start at the edge (no inside/outside alignment options
  or mitred flange ends); reliefs cut the parent wall only; cuts across a bend are not supported; a
  closed hem is modelled with a 0.02 x thickness gap; no convert-solid-to-sheet-metal yet.
- Frames: there is no 3D sketch entity yet, so 3D routes are given as point lists or picked edges;
  joints of three or more members are coped in path order; no trim-to-face or weld beads.

- No browser UI yet; this is the engine and document format the UI will drive.
- Guide-curve lofts: two profiles; spans between guides are bilinear Coons patches (exact on the guides,
  G0 across them).
- Full-round fillet uses a radius 0.01 % under half the width, which leaves a hairline flat.
- Replace face accepts planar targets. Extrude has no up-to-face end. Variable fillets are linear from
  start to end radius. Rib profiles are straight lines. Hole table is ISO metric M2 to M20, no threads.
- Sketcher has no trim / offset / sketch-pattern tools yet.
- References survive dimension changes and inserted features; a change that deletes the referenced face
  makes the dependent feature report an error instead of guessing.
