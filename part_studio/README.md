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

## Known limits

- No browser UI yet; this is the engine and document format the UI will drive.
- Guide-curve lofts: two profiles; spans between guides are bilinear Coons patches (exact on the guides,
  G0 across them).
- Full-round fillet uses a radius 0.01 % under half the width, which leaves a hairline flat.
- Replace face accepts planar targets. Extrude has no up-to-face end. Variable fillets are linear from
  start to end radius. Rib profiles are straight lines. Hole table is ISO metric M2 to M20, no threads.
- Sketcher has no trim / offset / sketch-pattern tools yet.
- References survive dimension changes and inserted features; a change that deletes the referenced face
  makes the dependent feature report an error instead of guessing.
