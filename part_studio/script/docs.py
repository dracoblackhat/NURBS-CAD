"""Language reference and native feature summaries (used by the toolbar and the MCP server)."""
from __future__ import annotations

# feature -> (category, summary, parameters)
NATIVE = {
    "plane": ("Construction", "Construction plane.",
              "kind: \"offset\" (base, offset) | \"point_normal\" (point, normal) | \"three_points\" (points) | \"angle\" (base, axis, angle)"),
    "extrude": ("Solid", "Extrude a sketch profile.",
                "profile, depth, end: \"blind\"|\"symmetric\"|\"through_all\"|\"through_all_both\", depth2 (second direction), flip, operation, scope, body_name"),
    "revolve": ("Solid", "Revolve a profile about an axis.", "profile, axis, angle (default 360 deg), symmetric, operation, scope"),
    "sweep": ("Solid", "Sweep a profile along a path.", "profile, path, operation, scope"),
    "loft": ("Solid", "Loft through profiles.", "profiles: [profile...], guides: [path...], path, ruled, operation, scope"),
    "rib": ("Solid", "Rib from an open sketch.", "profile, thickness, flip, scope"),
    "hole": ("Solid", "Hole wizard.",
             "location: sketch of points | {points: [[x, y, z]], direction: \"-z\"}, style: \"simple\"|\"counterbore\"|\"countersink\", standard: \"ISO\", size: \"M5\", "
             "fit: \"tapped\"|\"close\"|\"normal\"|\"loose\", diameter, end: \"blind\"|\"through\", depth, cbore_diameter, cbore_depth, "
             "csink_diameter, csink_angle, tip_angle, flip, scope"),
    "fillet": ("Solid", "Round edges.",
               "edges, radius, mode: \"constant\"|\"variable\"|\"full_round\", start_radius, end_radius, center, side1, side2"),
    "chamfer": ("Solid", "Chamfer edges.", "edges, distance, mode: \"equal\"|\"two_distances\"|\"distance_angle\", distance2, angle, reference_face"),
    "shell": ("Solid", "Hollow a body.", "thickness, faces: faces to remove, outward, scope"),
    "draft": ("Solid", "Draft faces.", "faces, angle, neutral_plane, flip"),
    "boolean": ("Solid", "Union, subtract or intersect bodies.", "operation: \"union\"|\"subtract\"|\"intersect\", tools, targets, keep_tools"),
    "linear_pattern": ("Pattern", "Linear pattern of bodies or features.",
                       "bodies | features: [feature ids], direction, distance, count, direction2, distance2, count2, operation, scope"),
    "circular_pattern": ("Pattern", "Circular pattern of bodies or features.",
                         "bodies | features, axis, count, angle (default 360 deg), equal_spacing, angle_between, operation, scope"),
    "curve_pattern": ("Pattern", "Pattern along a curve.", "bodies | features, path, count, orientation: \"tangent\"|\"fixed\", operation, scope"),
    "mirror": ("Pattern", "Mirror bodies or features.", "bodies | features, plane, operation, scope"),
    "transform": ("Solid", "Move or rotate bodies.", "bodies, translate: [x, y, z], axis, angle"),
    "delete_body": ("Solid", "Delete bodies.", "bodies"),
    "move_face": ("Direct edit", "Offset, translate or rotate faces.",
                  "faces, mode: \"offset\"|\"translate\"|\"rotate\", distance, vector | direction, axis, angle"),
    "replace_face": ("Direct edit", "Replace faces with a target surface.", "faces, target, offset"),
    "delete_face": ("Direct edit", "Delete faces and heal.", "faces"),
    "modify_fillet": ("Direct edit", "Change or remove a fillet.", "faces, radius, remove"),
    "surface_extrude": ("Surface", "Extrude curves into a surface.", "profile, depth, direction, symmetric"),
    "surface_loft": ("Surface", "Loft a surface through curves.", "profiles, ruled"),
    "ruled_surface": ("Surface", "Ruled surface between curves or along a direction.", "curve1, curve2 | direction + distance"),
    "boundary_surface": ("Surface", "Boundary surface from 2 or 2+2 curves.", "curves, cross_curves, style"),
    "fill_surface": ("Surface", "N-sided fill.", "boundary, continuity: \"position\"|\"tangent\"|\"curvature\", through_points"),
    "offset_surface": ("Surface", "Offset faces.", "faces, distance"),
    "thicken": ("Surface", "Thicken a surface into a solid.", "faces, thickness, thickness2, flip, keep_surface, operation, scope"),
    "trim": ("Surface", "Trim surfaces with a tool.", "targets, tool, keep | remove: [[x, y, z] points]"),
    "mutual_trim": ("Surface", "Trim surfaces against each other.", "surfaces, keep | remove, knit"),
    "knit": ("Surface", "Sew surfaces, optionally into a solid.", "surfaces, tolerance, make_solid"),
    "projected_curve": ("Curve", "Project a curve onto faces or combine two sketches.", "curve, faces, direction | curve2"),
    "bridging_curve": ("Curve", "Bridge two curve ends.", "start, end, continuity: \"position\"|\"tangent\"|\"curvature\", magnitude_start, magnitude_end"),
    "sheet_metal": ("Sheet metal", "Base wall of a sheet-metal part.", "profile, thickness, bend_radius, k_factor, flip, corner_relief"),
    "flange": ("Sheet metal", "Edge flange.", "edges, length, angle, direction: \"up\"|\"down\", bend_radius, k_factor, relief, offset_start, offset_end"),
    "hem": ("Sheet metal", "Hem.", "edges, length, style: \"open\"|\"closed\", gap, direction"),
    "sheet_metal_cut": ("Sheet metal", "Cut through sheet-metal walls.", "profile, walls"),
    "frame": ("Frame", "Structural members along a path.",
              "profile: {type: \"square_tube\" (size, wall) | \"rect_tube\" (width, height, wall) | \"round_tube\" (diameter, wall) | \"round_bar\" | \"square_bar\" | \"flat\" | \"angle\" | \"channel\" | \"i_beam\"} | sketch, "
              "path, corner: \"miter\"|\"butt\", rotation"),
    "gusset": ("Frame", "Gusset plate between two faces.", "face1, face2, size | size1 + size2, thickness, offset"),
    "end_cap": ("Frame", "End caps on open members.", "faces, thickness"),
    "sketch": ("Sketch", "2D sketch with constraints.", ""),
    "variable": ("Variable", "Named variable.", ""),
    "import": ("Import", "Import STEP / IGES / BREP.", ""),
    "context": ("Assembly", "Reference bodies from an assembly.", ""),
}

REFERENCE = r"""
# PartScript language reference

PartScript is the scripting language of the Part Studio. A script defines custom features
that appear in the toolbar next to the native ones. It is C-like, strongly typed and
unit-aware. Scripts are sandboxed: no files, no network, no imports, and a step and time budget.

## Script layout

    feature SpurGear {                         // one or more features per script
        name: "Spur gear";                     // toolbar label
        description: "Involute spur gear";     // optional: description, category, icon
        param int    teeth  = 20   { min: 6, max: 400, label: "Teeth" };
        param length module = 2 mm { min: 0.1 mm };
        param angle  pressureAngle = 20 deg;
        param bool   chamfered = false;
        param enum   style = "solid" { options: ["solid", "spoked"] };
        param string label = "";
        param query  target = undefined;       // a face/edge/body selection; "= undefined" makes it optional
                                               // (a parameter without a default is required)
        body {
            ...statements...
        }
    }

    function involute(length rb, number t) returns vector { ... }   // helpers, top level
    const CLEARANCE = 0.25;                                          // top-level constants

Parameter types: number, int, length, angle, bool, string, enum, query.
Parameter settings (all optional): label, description, min, max, options (enum).
Inside the body the parameters are read-only variables.

## Types and units

Types: number, int, length, angle, bool, string, vector, array, map, query, sketch, any.

- Literals: `5`, `2.5e-3`, `10 mm`, `2 cm`, `1 m`, `50 um`, `1 inch`, `1 ft`, `30 deg`, `1.2 rad`,
  `"text"`, `true`, `false`, `undefined`, `[1, 2, 3]`, `{ key: value, "other key": 2 }`.
- A unit goes after a number or a parenthesis: `(a + 2) mm`. To convert a quantity back to a
  number divide by the unit: `width / mm`, `angle / deg`.
- Units are checked: `5 mm + 2` and `5 mm < 30 deg` are errors. `length * length` is an area,
  `sqrt(area)` is a length. `sin`, `cos`, `tan` take an angle; `asin`, `acos`, `atan`, `atan2` return one.
  An angle is a unit of its own: for an arc length write `radius * (angle / rad)`.
- No implicit conversions. Conditions must be `bool`. Build text with `str(a, b, ...)`.
- Declarations: `var x = 1;` (untyped), `length w = 5 mm;` (typed, checked on every assignment),
  `const n = 4;`. Function parameters and return values are typed and checked.
- Arrays and maps are references: `var b = a;` shares the same array. `append` returns a new array.
- Vectors are arrays of numbers with the same units: `vector(1 mm, 2 mm, 0 mm)` or `[1, 0, 0]`.
  `+ -` work element-wise, `* /` with a scalar; components by `v[0]` or `v.x`, `v.y`, `v.z`.

## Statements and operators

    if (cond) { } else if (other) { } else { }
    for (var i = 0; i < n; i += 1) { }
    for (var item in array) { }            // also loops over map keys
    while (cond) { }
    break; continue; return; return value;
    x = 1; x += 1; x -= 1; x *= 2; x /= 2; a[i] = v; m.key = v; m["key"] = v;

Operators: `+ - * / %`, `^` (power), `== != < <= > >=`, `&& || !`, `cond ? a : b`.
Comments: `// line` and `/* block */`.

## Built-in functions

Math: sin cos tan asin acos atan atan2(y, x) sqrt abs floor ceil round(x, [digits]) exp log
min(...) max(...) (also of one array), constants PI and E, unit constants mm cm m um inch ft deg rad.
Arrays and maps: size(a) append(a, v) concat(a, b, ...) range(n) range(a, b, [step]) reverse(a)
slice(a, i, [j]) sum(a) keys(m) values(m) has(mapOrArray, key) merge(m1, m2).
Vectors: vector(x, y, [z]) dot(a, b) cross(a, b) norm(v) normalize(v).
Text and checks: str(...) print(...) error(...) assert(cond, message...) typeOf(v) isUndefined(v).

## Sketches

    var s = sketch("top");                 // "top" | "front" | "right", a plane id, "face:<name>",
                                           // or { origin: [x, y, z], normal: [0, 0, 1] }
    var s2 = sketch({ plane: "front", id: "profile" });   // fixed id -> stable names
    var p  = s.point(x, y);
    var l  = s.line(x1, y1, x2, y2);
    var c  = s.circle(cx, cy, r);
    var a  = s.arc(cx, cy, xStart, yStart, xEnd, yEnd);      // counter-clockwise
    var sp = s.spline([[x, y], ...]);                        // { closed: true } as 2nd argument
    var ls = s.polyline([[x, y], ...]);                      // open chain of lines, returns ids
    var pg = s.polygon([[x, y], ...]);                       // closed chain of lines
    var r  = s.rectangle(x0, y0, x1, y1);
    s.line(0 mm, 0 mm, 5 mm, 0 mm, { construction: true });
    s.constrain("coincident", l + ".end", "origin");
    s.constrain("length", l, 30 mm);
    s.constrain("distance", p, "origin", 10 mm, { direction: "horizontal" });
    s.solve();                             // optional; a sketch is solved when first used

Coordinates are lengths. Entity methods return the entity id (a string); points of an entity
are `id + ".start"`, `".end"`, `".center"`. Constraints: coincident, horizontal, vertical, parallel,
perpendicular, tangent, concentric, equal, symmetric, midpoint, collinear, fix, and the
dimensions distance, length, radius, diameter, angle. `s.id` is the sketch's feature id.
Give exact coordinates where you can; constraints are for when you need the solver.

## Features

Every native feature is a function that takes one map and returns
`{ id: <feature id>, bodies: [<new body ids>], info: {...} }`:

    var e = extrude({ profile: s, depth: 10 mm });
    fillet({ edges: { type: "edge", parallel: "z", body: e.bodies[0] }, radius: 2 mm });
    extrude({ profile: s2, end: "through_all", operation: "remove" });

Common parameters: `operation`: "new" (default), "add", "remove", "intersect"; `scope`: bodies
the operation applies to; `body_name`; `id`: a fixed name for the feature (default
`<type><n>`). Sub-feature ids are prefixed with the id of the custom feature instance.

Profiles: a sketch (nested loops alternate solid / hole), `{ sketch: s, regions: "all" }`,
`{ sketch: s, regions: [[x, y], ...] }` to pick the regions containing those sketch points, or `{ sketch: s, entities: [ids] }`, or `{ faces: <face selection> }`.
Paths: a sketch, `{ sketch: s, entities: [ids] }`, an edge selection or a curve body id.
Axes: "x" | "y" | "z", `{ origin: [..], direction: [..] }`, a sketch line `{ sketch: s, line: id }`,
`{ normal_of: <plane> }`,
a straight edge or a cylindrical face selection.
Planes: "top" | "front" | "right", a plane feature id, a planar face selection, or
`{ origin: [x, y, z], normal: [x, y, z] }` (sketch coordinates are then measured from the world
origin projected onto the plane). Add `x: [x, y, z]` to put the sketch origin at `origin` with
that x direction: `{ origin: p, normal: [0, 0, 1], x: [1, 0, 0] }`.

Native features and their parameters:

%(natives)s

## Selections (type query)

- Names: a body id (`e.bodies[0]`), `"face:<name>"`, `"edge:<faceA>|<faceB>"`.
  Faces are named by the feature that made them: `<id>.start`, `<id>.end`, `<id>.side.<sketch entity>`,
  hole bores `<id>.<n>.bore`, anything else `<id>.f<k>`. Example: `str("face:", e.id, ".end")`.
- Queries (maps), re-evaluated on every regeneration; the keys combine:
  `{ type: "face" | "edge", body: <body>, feature: <feature id>, surface: "plane" | "cylinder" | ...,
     curve: "line" | "circle", normal: "z", parallel: "z", radius: 5, at: [x, y, z],
     extreme: "z" | "-z" | ..., near: [x, y, z], between: [facesA, facesB], of_faces: <faces> }`
- An array of selections is their union.

Looking at the model:

    bodies()                      // ids of all solid bodies
    faces(sel), edges(sel)        // names of the selected faces / edges ("face:...", "edge:...")
    evCount(sel, "face" | "edge" | "body")
    evVolume([bodies])  evArea(faces or body)  evLength(edges)
    evBox([bodies])               // { min: vector, max: vector }
    evCenter(sel, "body" | "face" | "edge")
    evPlane(face)                 // { origin: vector, normal: vector }
    getVariable("name")  setVariable("name", value)  hasVariable("name")   // Part Studio #variables

## Errors

`error("message")` or a failed `assert` stops the feature; it is then shown as failed in the
feature tree with the message and line, the model is left as it was before the feature, and
the features after it still regenerate.

## Example

    feature HoleGrid {
        name: "Hole grid";
        description: "Plate with a rectangular grid of holes";
        param length width = 60 mm { min: 5 mm };
        param length depth = 40 mm { min: 5 mm };
        param length thickness = 4 mm { min: 0.5 mm };
        param length holeDiameter = 5 mm { min: 0.5 mm };
        param int countX = 4 { min: 1, max: 50 };
        param int countY = 3 { min: 1, max: 50 };
        body {
            const pitchX = width / (countX + 1);
            const pitchY = depth / (countY + 1);
            assert(holeDiameter < min(pitchX, pitchY), "holes overlap: reduce the count or the diameter");
            var plate = sketch("top");
            plate.rectangle(0 mm, 0 mm, width, depth);
            var e = extrude({ profile: plate, depth: thickness });
            var holes = sketch(str("face:", e.id, ".end"));
            for (var i = 1; i <= countX; i += 1) {
                for (var j = 1; j <= countY; j += 1) {
                    holes.circle(i * pitchX, j * pitchY, holeDiameter / 2);
                }
            }
            extrude({ profile: holes, end: "through_all", flip: true, operation: "remove" });
        }
    }
"""


def reference() -> str:
    from .interpreter import BLOCKED
    lines = [f"- `{name}` ({cat}): {summary} Parameters: {params}"
             for name, (cat, summary, params) in NATIVE.items() if name not in BLOCKED]
    return REFERENCE.replace("%(natives)s", "\n".join(lines)).strip() + "\n"
