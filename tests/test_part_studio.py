"""Part Studio core: sketch solver, feature tree, direct editing, variables, configurations.
Volumes are checked against closed-form values wherever one exists."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("OCP")

from part_studio import PartStudio, Sketch, evaluate, StudioError
from part_studio import expressions as ex
from part_studio import kernel as k

PI = math.pi


def block(ps, w=40, d=30, h=20, plane="top", x0=0, y0=0, **kw):
    s = Sketch()
    s.rectangle(x0, y0, x0 + w, y0 + d)
    sk = ps.add_sketch(plane, s)
    return ps.add("extrude", profile=sk, depth=h, **kw)


def regen(ps, **kw):
    r = ps.regenerate(**kw)
    assert r.ok, r.errors()
    for b in r.bodies:
        assert k.is_valid(r.shape(b)), b
    return r


# ---------------------------------------------------------------- expressions
def test_expressions_units_and_variables():
    v = {"w": ex.Quantity(40, 1), "n": ex.Quantity(3)}
    assert ex.length("#w/2 + 5 mm", v) == pytest.approx(25)
    assert ex.length("2 in") == pytest.approx(50.8)
    assert ex.angle("45 deg") == pytest.approx(PI / 4)
    assert ex.angle(90) == pytest.approx(PI / 2)
    assert ex.length("sqrt(#w^2 + (30 mm)^2)", v) == pytest.approx(50)
    assert ex.number("sin(30 deg) * 10") == pytest.approx(5)
    assert ex.integer("#n * 2", v) == 6
    assert evaluate("#w > 30 mm", v) is True
    assert ex.length("10 if #n > 2 else 5", v) == 10
    assert ex.boolean('"long" == "long"')
    with pytest.raises(ex.ExpressionError):
        evaluate("#missing + 1", v)
    with pytest.raises(ex.ExpressionError):
        evaluate("__import__('os')")
    with pytest.raises(ex.ExpressionError):
        evaluate("5 mm + 3 deg")


# ---------------------------------------------------------------- sketch solver
def test_sketch_rectangle_becomes_fully_constrained():
    s = Sketch()
    r = s.rectangle(1, 2, 30, 18)
    assert s.solve().status == "under-constrained"
    s.constrain("coincident", f"{r[0]}.start", "origin")
    s.constrain("length", r[0], value="#w")
    res = s.solve({"w": 40})
    assert res.dof == 1 and res.status == "under-constrained"
    s.constrain("length", r[1], value="#w / 2")
    res = s.solve({"w": 40})
    assert res.status == "fully-constrained" and res.dof == 0
    assert s.point_xy(f"{r[1]}.end") == pytest.approx((40, 20), abs=1e-7)


def test_sketch_tangent_concentric_equal_symmetric():
    s = Sketch()
    r = s.rectangle(0, 0, 40, 20)
    s.constrain("coincident", f"{r[0]}.start", "origin")
    s.constrain("length", r[0], value=40)
    s.constrain("length", r[1], value=20)
    c = s.circle(8, 8, 3)
    s.constrain("tangent", r[0], c)
    s.constrain("tangent", r[3], c)
    s.constrain("radius", c, value=5)
    c2 = s.circle(30, 9, 2)
    s.constrain("equal", c, c2)
    axis = s.line(20, -5, 20, 25, construction=True)
    s.constrain("vertical", axis)
    s.constrain("distance", f"{axis}.start", r[3], value=20)
    s.constrain("symmetric", f"{c}.center", f"{c2}.center", axis)
    c3 = s.circle(31, 11, 1)
    s.constrain("concentric", c3, c2)
    s.constrain("diameter", c3, value=4)
    res = s.solve()
    assert res.converged
    e = s.entities
    assert (e[c]["cx"], e[c]["cy"], e[c]["r"]) == pytest.approx((5, 5, 5), abs=1e-6)
    assert (e[c2]["cx"], e[c2]["cy"], e[c2]["r"]) == pytest.approx((35, 5, 5), abs=1e-6)
    assert (e[c3]["cx"], e[c3]["cy"], e[c3]["r"]) == pytest.approx((35, 5, 2), abs=1e-6)
    assert res.dof == 2          # only the construction axis end points slide along the axis


def test_sketch_parallel_perpendicular_angle_arc_midpoint():
    s = Sketch()
    a = s.line(0, 0, 10, 1)
    b = s.line(0, 5, 9, 7)
    c = s.line(10, 1, 11, 8)
    s.constrain("fix", f"{a}.start")
    s.constrain("horizontal", a)
    s.constrain("length", a, value=10)
    s.constrain("parallel", a, b)
    s.constrain("coincident", f"{a}.end", f"{c}.start")
    s.constrain("angle", a, c, value="60 deg")
    s.constrain("length", c, value=4)
    p = s.point(4, 1)
    s.constrain("midpoint", p, a)
    arc = s.arc(0, 5, 3, 5, 0, 8)
    s.constrain("coincident", f"{arc}.center", f"{b}.start")
    s.constrain("radius", arc, value=3)
    s.constrain("coincident", f"{arc}.start", b)
    d = s.line(0, 5, 1, 9)
    s.constrain("coincident", f"{d}.start", f"{b}.start")
    s.constrain("perpendicular", d, b)
    s.constrain("coincident", f"{arc}.end", d)
    assert s.solve().converged
    e = s.entities
    assert e[b]["y1"] == pytest.approx(e[b]["y2"], abs=1e-7)
    assert (e[c]["x2"], e[c]["y2"]) == pytest.approx((10 + 4 * math.cos(PI / 3), 4 * math.sin(PI / 3)), abs=1e-6)
    assert (e[p]["x"], e[p]["y"]) == pytest.approx((5, 0), abs=1e-7)
    assert s.radius_of(arc) == pytest.approx(3, abs=1e-7)
    assert e[d]["x2"] == pytest.approx(e[d]["x1"], abs=1e-6)


def test_sketch_conflict_is_reported():
    s = Sketch()
    r = s.rectangle(0, 0, 40, 20)
    s.constrain("fix", f"{r[0]}.start")
    s.constrain("length", r[0], value=40)
    s.constrain("length", r[2], value=25)      # opposite side of a rectangle cannot differ
    res = s.solve()
    assert not res.converged and res.status == "over-constrained" and res.failing
    ps = PartStudio()
    ps.add_sketch("top", s, id="bad")
    out = ps.regenerate()
    assert not out.ok and "conflict" in out.errors()["bad"]


def test_sketch_redundant_constraint_is_counted():
    s = Sketch()
    r = s.rectangle(0, 0, 40, 20)
    s.constrain("parallel", r[0], r[2])        # already implied by horizontal + horizontal
    res = s.solve()
    assert res.converged and res.redundant >= 1


# ---------------------------------------------------------------- extrude / multi-body
def test_extrude_with_hole_region_and_variables():
    ps = PartStudio()
    ps.variable("w", "60 mm")
    ps.variable("h", "#w / 3")
    s = Sketch()
    r = s.rectangle(0, 0, 50, 30)
    s.constrain("coincident", f"{r[0]}.start", "origin")
    s.constrain("length", r[0], value="#w")
    s.constrain("length", r[1], value="40 mm")
    c = s.circle(15, 15, 5)
    s.constrain("distance", f"{c}.center", r[0], value=20)
    s.constrain("distance", f"{c}.center", r[3], value="#w / 2")
    s.constrain("diameter", c, value=10)
    sk = ps.add_sketch("top", s)
    ps.add("extrude", profile=sk, depth="#h")
    r1 = regen(ps)
    assert r1.feature(sk)["info"]["solve"]["status"] == "fully-constrained"
    assert r1.volume() == pytest.approx(60 * 40 * 20 - PI * 25 * 20, rel=1e-9)
    names = r1.face_names("extrude1")
    assert {"extrude1.start", "extrude1.end", "extrude1.side.C1", "extrude1.side.L1"} <= set(names)
    ps.update("var1", value="90 mm")           # drive the model from the variable table
    r2 = regen(ps)
    assert r2.volume() == pytest.approx(90 * 40 * 30 - PI * 25 * 30, rel=1e-9)


def test_region_selection_modes():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, 40, 20)
    s.circle(10, 10, 4)
    sk = ps.add_sketch("top", s)
    ps.add("extrude", id="auto", profile=sk, depth=1)
    ps.add("extrude", id="all", profile={"sketch": sk, "regions": "all"}, depth=1, operation="new")
    ps.add("extrude", id="pick", profile={"sketch": sk, "regions": [[10, 10]]}, depth=1, operation="new")
    r = regen(ps)
    assert r.volume("auto") == pytest.approx(800 - PI * 16)
    assert r.volume("all") == pytest.approx(800)
    assert r.volume("pick") == pytest.approx(PI * 16)


def test_multibody_shared_sketch_add_remove_intersect():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, 20, 20)
    s.rectangle(30, 0, 50, 20)
    layout = ps.add_sketch("top", s, name="Master layout")
    ps.add("extrude", id="pads", profile=layout, depth=10)
    r = regen(ps)
    assert len(r.bodies) == 2 and r.volume() == pytest.approx(8000)
    # a bridge drawn on the same layout plane merges both bodies into one
    s2 = Sketch()
    s2.rectangle(10, 5, 40, 15)
    bridge = ps.add_sketch(layout, s2)
    ps.add("extrude", id="bridge", profile=bridge, depth=4, operation="add")
    r = regen(ps)
    assert len(r.bodies) == 1 and r.volume() == pytest.approx(8000 + 10 * 10 * 4)
    # cut a slot through everything
    s3 = Sketch()
    s3.rectangle(24, -5, 26, 25)
    slot = ps.add_sketch("top", s3)
    ps.add("extrude", id="slot", profile=slot, end="through_all", operation="remove")
    r = regen(ps)
    assert len(r.bodies) == 2 and r.volume() == pytest.approx(8400 - 2 * 10 * 4)     # the slot splits the part
    # intersect keeps only the left half
    s4 = Sketch()
    s4.rectangle(-5, -5, 25, 25)
    keep = ps.add_sketch("top", s4)
    ps.add("extrude", id="keep", profile=keep, depth=50, operation="intersect")
    r = regen(ps)
    assert len(r.bodies) == 1 and r.volume() == pytest.approx(4000 + 4 * 10 * 4)


def test_extrude_symmetric_two_sided_and_scope():
    ps = PartStudio()
    block(ps, id="a")
    block(ps, id="b", x0=100, operation="new")
    s = Sketch()
    s.circle(20, 15, 5)
    s.circle(120, 15, 5)
    sk = ps.add_sketch({"origin": [0, 0, 10], "normal": [0, 0, 1]}, s)
    ps.add("extrude", id="cut", profile=sk, end="symmetric", depth=8, operation="remove", scope=["a"])
    r = regen(ps)
    assert r.volume("a") == pytest.approx(24000 - PI * 25 * 8)
    assert r.volume("b") == pytest.approx(24000)
    ps.update("cut", end="blind", depth=3, depth2=2, scope=None)
    r = regen(ps)
    assert r.volume("a") == pytest.approx(24000 - PI * 25 * 5) and r.volume("b") == pytest.approx(24000 - PI * 25 * 5)


# ---------------------------------------------------------------- revolve / sweep / loft / rib
def test_revolve_full_and_partial():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(5, 0, 12, 30)
    ax = s.line(0, 0, 0, 10, construction=True)
    sk = ps.add_sketch("front", s)
    ps.add("revolve", id="rev", profile=sk, axis={"sketch": sk, "line": ax})
    r = regen(ps)
    full = PI * (12 ** 2 - 5 ** 2) * 30
    assert r.volume() == pytest.approx(full, rel=1e-9)
    ps.update("rev", angle="90 deg")
    r = regen(ps)
    assert r.volume() == pytest.approx(full / 4, rel=1e-9)
    assert {"rev.start", "rev.end"} <= set(r.face_names("rev"))


def test_sweep_along_line_arc_path():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(-2, -2, 2, 2)
    prof = ps.add_sketch("top", s)
    p = Sketch()
    p.line(0, 0, 0, 20)
    p.arc(10, 20, 0, 20, 10, 30)     # CCW start->end must leave tangentially: built below
    p.entities["A1"] = {"type": "arc", "cx": 10, "cy": 20, "x1": 10, "y1": 30, "x2": 0, "y2": 20}
    path = ps.add_sketch("front", p)
    ps.add("sweep", profile=prof, path=path)
    r = regen(ps)
    assert r.volume() == pytest.approx(16 * (20 + PI * 10 / 2), rel=1e-6)


def test_loft_frustum_and_guided():
    ps = PartStudio()
    s1 = Sketch(); s1.rectangle(-10, -10, 10, 10)
    a = ps.add_sketch("top", s1)
    ps.add("plane", id="p1", base="top", offset=30)
    s2 = Sketch(); s2.rectangle(-5, -5, 5, 5)
    b = ps.add_sketch("p1", s2)
    ps.add("loft", id="loft", profiles=[a, b], ruled=True)
    r = regen(ps)
    assert r.volume() == pytest.approx(30 / 3 * (400 + 100 + math.sqrt(400 * 100)), rel=1e-6)
    # loft to an apex point
    ps.update("loft", profiles=[a, {"point": [0, 0, 30]}])
    r = regen(ps)
    assert r.volume() == pytest.approx(400 * 30 / 3, rel=1e-6)
    # guide curves: the surface follows each guide exactly between the two profiles
    g = Sketch()
    g.spline([[10, 0], [11, 15], [5, 30]])
    g.spline([[-10, 0], [-11, 15], [-5, 30]])
    guide = ps.add_sketch("front", g, index=ps.index("loft"))
    ps.update("loft", profiles=[a, b], guides=[{"sketch": guide, "entities": ["S1"]}], ruled=False)
    r = regen(ps)
    one = r.volume()
    gw = r.state.sketches[guide].edges["S1"]
    assert k.distance(gw, r.shape("loft")) < 1e-6 and k.distance(k.vertex([11, 0, 15]), r.shape("loft")) < 1e-5
    for t in np.linspace(0, 1, 9):                       # every point of the guide lies on the skin
        pt = k.edge_points(gw, 9)[int(round(t * 8))]
        assert k.distance(k.vertex(pt), k.compound(k.faces(r.shape("loft")))) < 1e-5
    ps.update("loft", guides=[{"sketch": guide, "entities": ["S1"]}, {"sketch": guide, "entities": ["S2"]}])
    r = regen(ps)
    frustum = 30 / 3 * (400 + 100 + 200)
    assert r.volume() > frustum                          # both sides bulge outwards
    assert k.distance(k.vertex([-11, 0, 15]), k.compound(k.faces(r.shape("loft")))) < 1e-5
    assert one != pytest.approx(r.volume())
    # centre-line loft along a path
    ps.update("loft", guides=None, path={"sketch": guide, "entities": ["S1"]})
    assert regen(ps).volume() > 0


def test_rib_fills_to_the_part():
    ps = PartStudio()
    s = Sketch()
    s.polyline([(0, 0), (40, 0), (40, 5), (5, 5), (5, 30), (0, 30)], close=True)
    sk = ps.add_sketch("front", s)
    ps.add("extrude", id="bracket", profile=sk, end="symmetric", depth=30)
    rs = Sketch()
    rs.line(5, 25, 30, 5)
    rib = ps.add_sketch("front", rs)
    ps.add("rib", id="rib", profile=rib, thickness=4)
    r = regen(ps)
    base = (40 * 5 + 5 * 25) * 30
    assert len(r.bodies) == 1
    assert r.volume() == pytest.approx(base + 0.5 * 25 * 20 * 4, rel=1e-9)


# ---------------------------------------------------------------- shell / draft / holes
def test_shell_open_top():
    ps = PartStudio()
    block(ps, 40, 30, 20, id="box")
    ps.add("shell", thickness=2, faces="face:box.end")
    r = regen(ps)
    assert r.volume() == pytest.approx(40 * 30 * 20 - 36 * 26 * 18, rel=1e-9)


def test_draft_side_faces():
    ps = PartStudio()
    block(ps, 40, 30, 20, id="box")
    ps.add("draft", id="draft", faces=[f"face:box.side.L{i}" for i in (1, 2, 3, 4)],
           neutral_plane="top", angle="5 deg")
    r = regen(ps)
    t = 20 * math.tan(math.radians(5))
    frustum = lambda s: 20 / 3 * (1200 + (40 + 2 * s) * (30 + 2 * s) + math.sqrt(1200 * (40 + 2 * s) * (30 + 2 * s)))
    exact = lambda s: sum((40 + 2 * s * z / 20) * (30 + 2 * s * z / 20) for z in np.linspace(0, 20, 20001)) * 20 / 20001
    v = r.volume()
    assert min(abs(v - exact(t)), abs(v - exact(-t))) < 1.0
    assert abs(v - 24000) > 500


def test_holes_simple_counterbore_countersink_standard():
    ps = PartStudio()
    block(ps, 60, 40, 20, id="plate")
    s = Sketch()
    s.point(10, 10); s.point(30, 10); s.point(50, 10); s.point(10, 30); s.point(30, 30)
    pts = ps.add_sketch("face:plate.end", s)
    ps.add("hole", id="h1", location={"sketch": pts, "points": ["P1"]}, diameter=6, end="through")
    r = regen(ps)
    v0 = 60 * 40 * 20
    assert r.volume() == pytest.approx(v0 - PI * 9 * 20, rel=1e-9)
    ps.add("hole", id="h2", location={"sketch": pts, "points": ["P2"]}, diameter=6, depth=10, tip_angle="118 deg")
    r = regen(ps)
    cone = PI * 9 * (3 / math.tan(math.radians(59))) / 3
    v1 = v0 - PI * 9 * 20 - PI * 9 * 10 - cone
    assert r.volume() == pytest.approx(v1, rel=1e-9)
    ps.add("hole", id="h3", location={"sketch": pts, "points": ["P3"]}, style="counterbore", diameter=5,
           cbore_diameter=10, cbore_depth=4, end="through")
    r = regen(ps)
    v2 = v1 - PI * 25 * 4 - PI * 6.25 * 16
    assert r.volume() == pytest.approx(v2, rel=1e-9)
    ps.add("hole", id="h4", location={"sketch": pts, "points": ["P4"]}, style="countersink", diameter=4,
           csink_diameter=8, csink_angle="90 deg", end="through")
    r = regen(ps)
    v3 = v2 - (PI * 2 / 3 * (16 + 4 + 8) + PI * 4 * 18)       # 2 mm deep cone frustum + bore
    assert r.volume() == pytest.approx(v3, rel=1e-9)
    ps.add("hole", id="h5", location={"sketch": pts, "points": ["P5"]}, standard="ISO", size="M6", fit="normal",
           style="counterbore", end="through")
    r = regen(ps)
    assert r.feature("h5")["info"]["diameter"] == 6.6
    assert r.volume() == pytest.approx(v3 - PI * 5.5 ** 2 * 6 - PI * 3.3 ** 2 * 14, rel=1e-9)
    assert "h1.1.bore" in r.face_names("plate")


# ---------------------------------------------------------------- fillet / chamfer
def _top_x_edge(y):
    return {"type": "edge", "parallel": "x", "at": [20, y, 20]}


def test_fillet_constant_variable_full_round():
    ps = PartStudio()
    block(ps, 40, 30, 20, id="box")
    ps.add("fillet", id="f", edges="edge:box.end|box.side.L1", radius=4)
    r = regen(ps)
    assert r.volume() == pytest.approx(24000 - (1 - PI / 4) * 16 * 40, rel=1e-9)
    ps.update("f", mode="variable", start_radius=2, end_radius=6)
    r = regen(ps)
    lo, hi = 24000 - (1 - PI / 4) * 36 * 40, 24000 - (1 - PI / 4) * 4 * 40
    assert lo < r.volume() < hi
    ps.update("f", mode="constant", radius=3, edges=None, faces="face:box.end")
    r = regen(ps)
    assert len(r.select({"type": "face", "surface": "cylinder"})) == 4
    # full round over a 6 mm wide rail
    ps2 = PartStudio()
    block(ps2, 40, 6, 20, id="rail")
    ps2.add("fillet", mode="full_round", center="face:rail.end", side1="face:rail.side.L1", side2="face:rail.side.L3")
    r = regen(ps2)
    assert r.volume() == pytest.approx(40 * 6 * 20 - (1 - PI / 4) * 9 * 40 * 2, rel=1e-4)


def test_chamfer_modes():
    ps = PartStudio()
    block(ps, 40, 30, 20, id="box")
    ps.add("chamfer", id="c", edges="edge:box.end|box.side.L1", distance=3)
    assert regen(ps).volume() == pytest.approx(24000 - 4.5 * 40)
    ps.update("c", mode="two_distances", distance=2, distance2=5, reference_face="face:box.end")
    assert regen(ps).volume() == pytest.approx(24000 - 5 * 40)
    ps.update("c", mode="distance_angle", distance=4, angle="30 deg", reference_face="face:box.end")
    assert regen(ps).volume() == pytest.approx(24000 - 0.5 * 4 * 4 * math.tan(PI / 6) * 40)


# ---------------------------------------------------------------- booleans / patterns / mirror
def test_boolean_union_subtract_intersect():
    def make():
        ps = PartStudio()
        block(ps, 20, 20, 20, id="a")
        block(ps, 20, 20, 20, id="b", x0=10, operation="new")
        return ps
    ps = make(); ps.add("boolean", operation="union", tools=["a", "b"])
    r = regen(ps); assert len(r.bodies) == 1 and r.volume() == pytest.approx(12000)
    ps = make(); ps.add("boolean", operation="subtract", targets=["a"], tools=["b"])
    r = regen(ps); assert r.bodies == ["a"] and r.volume() == pytest.approx(4000)
    ps = make(); ps.add("boolean", operation="subtract", targets=["a"], tools=["b"], keep_tools=True)
    r = regen(ps); assert r.bodies == ["a", "b"] and r.volume("a") == pytest.approx(4000)
    ps = make(); ps.add("boolean", operation="intersect", targets=["a"], tools=["b"])
    r = regen(ps); assert r.volume() == pytest.approx(4000)


def test_linear_pattern_of_bodies_and_features():
    ps = PartStudio()
    block(ps, 100, 60, 10, id="plate")
    s = Sketch(); s.point(10, 10)
    pt = ps.add_sketch("face:plate.end", s)
    ps.add("hole", id="h", location=pt, diameter=6, end="through")
    ps.add("linear_pattern", id="lp", features=["h"], direction="x", distance=20, count=5,
           direction2="y", distance2=20, count2=3)
    r = regen(ps)
    assert r.volume() == pytest.approx(60000 - 15 * PI * 9 * 10, rel=1e-9)
    assert len(r.select({"type": "face", "surface": "cylinder"})) == 15
    ps2 = PartStudio()
    block(ps2, 10, 10, 10, id="cube")
    ps2.add("linear_pattern", bodies=["cube"], direction={"direction": [1, 0, 0]}, distance="25 mm", count=4)
    r = regen(ps2)
    assert len(r.bodies) == 4 and r.volume() == pytest.approx(4000)
    ps2.update("linear_pattern1", distance=10, operation="add")      # touching copies merge
    r = regen(ps2)
    assert len(r.bodies) == 1 and r.volume() == pytest.approx(4000)


def test_circular_pattern_bolt_circle():
    ps = PartStudio()
    s = Sketch(); s.circle(0, 0, 40)
    ps.add("extrude", id="disc", profile=ps.add_sketch("top", s), depth=8)
    p = Sketch(); p.point(30, 0)
    pt = ps.add_sketch("face:disc.end", p)
    ps.add("hole", id="h", location=pt, diameter=6, end="through")
    ps.add("circular_pattern", features=["h"], axis="z", count=8)
    r = regen(ps)
    assert r.volume() == pytest.approx(PI * 1600 * 8 - 8 * PI * 9 * 8, rel=1e-9)
    ps.update("circular_pattern1", count=3, angle="90 deg")
    r = regen(ps)
    assert len(r.select({"type": "face", "radius": 3})) == 3
    assert r.select({"type": "face", "radius": 3, "at": [0, 33, 4]})      # last instance sits at 90 deg


def test_curve_pattern_follows_path():
    ps = PartStudio()
    block(ps, 4, 4, 4, id="cube", x0=-2, y0=-2)
    path = Sketch(); path.arc(0, 50, 0, 0, 50, 50)
    pk = ps.add_sketch("top", path)
    ps.add("curve_pattern", bodies=["cube"], path=pk, count=4)
    r = regen(ps)
    assert len(r.bodies) == 4 and r.volume() == pytest.approx(4 * 64)
    centers = sorted((k.center(r.shape(b))[:2].tolist() for b in r.bodies))
    assert any(abs(c[0] - 50) < 1e-6 and abs(c[1] - 50) < 1e-6 for c in centers)
    assert any(abs(c[0] - 25) < 1e-6 and abs(c[1] - (50 - 50 * math.cos(PI / 6))) < 1e-6 for c in centers)


def test_mirror_body():
    ps = PartStudio()
    block(ps, 10, 10, 10, id="a", x0=5)
    ps.add("mirror", bodies=["a"], plane="right")
    r = regen(ps)
    assert len(r.bodies) == 2
    lo, hi = k.bbox(k.compound(r.state.bodies.values()))
    assert lo[0] == pytest.approx(-15, abs=1e-6) and hi[0] == pytest.approx(15, abs=1e-6)


# ---------------------------------------------------------------- direct editing of imports
@pytest.fixture()
def imported(tmp_path):
    """A 'dumb' STEP solid: block with a through hole and one filleted edge."""
    src = PartStudio()
    block(src, 40, 30, 20, id="box")
    s = Sketch(); s.point(10, 15)
    pt = src.add_sketch("face:box.end", s)
    src.add("hole", location=pt, diameter=8, end="through")
    src.add("fillet", edges="edge:box.end|box.side.L1", radius=3)
    path = tmp_path / "part.step"
    regen(src).export_step(path)
    ps = PartStudio("imported")
    ps.import_cad(str(path), id="imp")
    return ps


V_IMPORTED = 24000 - PI * 16 * 20 - (1 - PI / 4) * 9 * 40
TOP = {"type": "face", "normal": "z", "extreme": "z"}
HOLE = {"type": "face", "surface": "cylinder", "radius": 4}
FILLET = {"type": "face", "surface": "cylinder", "radius": 3}


def test_import_is_embedded_and_portable(imported):
    r = regen(imported)
    assert r.volume() == pytest.approx(V_IMPORTED, rel=1e-6)
    again = PartStudio.from_dict(json.loads(json.dumps(imported.to_dict())))
    assert regen(again).volume() == pytest.approx(V_IMPORTED, rel=1e-6)


def test_move_face_offset_and_translate(imported):
    right = {"type": "face", "normal": "x", "extreme": "x"}
    imported.add("move_face", id="mv", faces=right, mode="offset", distance=5)
    r = regen(imported)
    assert r.volume() == pytest.approx(V_IMPORTED + 5 * 30 * 20 - 5 * (1 - PI / 4) * 9, rel=1e-6)
    imported.update("mv", mode="translate", vector=[-10, 3, 0], distance=None)
    r = regen(imported)
    assert r.volume() == pytest.approx(V_IMPORTED - 10 * 30 * 20 + 10 * (1 - PI / 4) * 9, rel=1e-6)


def test_move_hole_sideways(imported):
    imported.add("move_face", faces=HOLE, mode="translate", vector=[15, 0, 0])
    r = regen(imported)
    assert r.volume() == pytest.approx(V_IMPORTED, rel=1e-6)
    f = r.select(HOLE)[0]
    assert k.face_axis(f)[0][0] == pytest.approx(25, abs=1e-6)


def test_rotate_planar_face(imported):
    right = {"type": "face", "normal": "x", "extreme": "x"}
    imported.add("move_face", faces=right, mode="rotate", axis={"origin": [40, 0, 0], "direction": [0, 1, 0]},
                 angle="10 deg")
    r = regen(imported)
    v = r.volume()
    wedge = 0.5 * 20 * 20 * math.tan(math.radians(10)) * 30
    assert abs(v - (V_IMPORTED + wedge)) < 8.0        # less the sliver of the filleted edge


def test_delete_face_heals_hole(imported):
    imported.add("delete_face", faces=HOLE)
    r = regen(imported)
    assert r.volume() == pytest.approx(24000 - (1 - PI / 4) * 9 * 40, rel=1e-6)
    assert not r.state.select(HOLE, "face", allow_empty=True)


def test_modify_fillet_radius_and_remove(imported):
    imported.add("modify_fillet", id="mf", faces=FILLET, radius=6)
    r = regen(imported)
    assert r.volume() == pytest.approx(24000 - PI * 16 * 20 - (1 - PI / 4) * 36 * 40, rel=1e-6)
    imported.update("mf", radius=None)
    r = regen(imported)
    assert r.volume() == pytest.approx(24000 - PI * 16 * 20, rel=1e-6)


def test_replace_face_with_plane(imported):
    imported.add("plane", id="slant", kind="three_points", points=[[0, 0, 25], [40, 0, 30], [0, 30, 25]])
    imported.add("replace_face", faces=TOP, target="slant")
    r = regen(imported)
    assert k.bbox(r.shape(r.bodies[0]))[1][2] == pytest.approx(30, abs=1e-6)
    assert r.volume() > V_IMPORTED + 40 * 30 * 5
    imported.update("replace_face1", target="top", offset=12)       # and cutting into the body
    r = regen(imported)
    assert r.volume() == pytest.approx(40 * 30 * 12 - PI * 16 * 12, rel=1e-6)


# ---------------------------------------------------------------- persistent references
def test_references_survive_upstream_edits():
    ps = PartStudio()
    ps.variable("w", 40)
    s = Sketch()
    r = s.rectangle(0, 0, 40, 30)
    s.constrain("coincident", f"{r[0]}.start", "origin")
    s.constrain("length", r[0], value="#w")
    s.constrain("length", r[1], value=30)
    sk = ps.add_sketch("top", s)
    ps.add("extrude", id="box", profile=sk, depth=20)
    ps.add("fillet", id="f", edges="edge:box.end|box.side.L2", radius=3)
    ps.add("shell", id="sh", thickness=2, faces="face:box.start")
    r1 = regen(ps)
    ps.update("var1", value=70)                          # resize
    r2 = regen(ps)
    assert r2.volume() > r1.volume()
    # insert a hole and a chamfer before the fillet: later references still resolve
    p = Sketch(); p.point(10, 10)
    ps.add_sketch("face:box.end", p, id="hp", index=ps.index("f"))
    ps.add("hole", id="h", location="hp", diameter=5, end="through", index=ps.index("f"))
    ps.add("chamfer", id="c", edges="edge:box.end|box.side.L4", distance=2, index=ps.index("f"))
    r3 = regen(ps)
    assert len(r3.select(FILLET)) >= 1
    assert r3.select("face:h.1.bore")


# ---------------------------------------------------------------- variables / configurations
def bracket_studio():
    ps = PartStudio("bracket")
    ps.add_input("length", "length", "60 mm")
    ps.add_input("thickness", "length", "5 mm")
    ps.add_input("holes", "integer", 2)
    ps.add_input("with_holes", "boolean", True)
    ps.add_input("edge", "enum", "sharp", options=["sharp", "round", "chamfer"])
    ps.variable("pitch", "(#length - 20 mm) / max(#holes - 1, 1)")
    s = Sketch()
    r = s.rectangle(0, 0, 60, 30)
    s.constrain("coincident", f"{r[0]}.start", "origin")
    s.constrain("length", r[0], value="#length")
    s.constrain("length", r[1], value="30 mm")
    ps.add("extrude", id="plate", profile=ps.add_sketch("top", s), depth="#thickness")
    p = Sketch(); pt = p.point(10, 15)
    p.constrain("distance", pt, "origin", value=10, direction="horizontal")
    p.constrain("distance", pt, "origin", value=15, direction="vertical")
    ps.add_sketch("face:plate.end", p, id="hp", suppressed="not #with_holes")
    ps.add("hole", id="hole", location="hp", diameter="5 mm", end="through", suppressed="not #with_holes")
    ps.add("linear_pattern", id="row", features=["hole"], direction="x", distance="#pitch", count="#holes",
           suppressed="not #with_holes or #holes < 2")
    ps.add("fillet", id="round", edges={"type": "edge", "parallel": "z"}, radius="3 mm",
           suppressed='#edge != "round"')
    ps.add("chamfer", id="cham", edges={"type": "edge", "parallel": "z"}, distance="3 mm",
           suppressed='#edge != "chamfer"')
    return ps


def bracket_volume(L, t, n, holes, edge):
    v = L * 30 * t
    if holes:
        v -= n * PI * 2.5 ** 2 * t
    if edge == "round":
        v -= 4 * (1 - PI / 4) * 9 * t
    if edge == "chamfer":
        v -= 4 * 4.5 * t
    return v


def test_configuration_inputs_drive_dimensions_suppression_and_enums():
    ps = bracket_studio()
    assert regen(ps).volume() == pytest.approx(bracket_volume(60, 5, 2, True, "sharp"), rel=1e-9)
    ps.add_configuration("long-round", {"length": "120 mm", "holes": 5, "edge": "round"})
    ps.add_configuration("blank", {"with_holes": False, "thickness": "8 mm", "edge": "chamfer"})
    r = regen(ps, configuration="long-round")
    assert r.volume() == pytest.approx(bracket_volume(120, 5, 5, True, "round"), rel=1e-9)
    assert r.feature("cham")["status"] == "suppressed"
    r = regen(ps, configuration="blank")
    assert r.volume() == pytest.approx(bracket_volume(60, 8, 0, False, "chamfer"), rel=1e-9)
    r = regen(ps, configuration={"length": 80, "holes": 3})          # ad-hoc values
    assert r.volume() == pytest.approx(bracket_volume(80, 5, 3, True, "sharp"), rel=1e-9)
    with pytest.raises(StudioError):
        ps.regenerate(configuration={"edge": "wavy"})
    with pytest.raises(StudioError):
        ps.regenerate(configuration="nope")


def test_configuration_overrides_feature_parameters():
    ps = bracket_studio()
    ps.add_configuration("big-holes", {"holes": 3}, overrides={"hole.diameter": "8 mm", "round.suppressed": False,
                                                                 "round.params.radius": "2 mm"})
    r = regen(ps, configuration="big-holes")
    assert r.volume() == pytest.approx(60 * 30 * 5 - 3 * PI * 16 * 5 - 4 * (1 - PI / 4) * 4 * 5, rel=1e-9)
    assert ps.get("hole")["params"]["diameter"] == "5 mm"            # document itself untouched


def test_configuration_matrix_generates_hundreds_of_variants(tmp_path):
    ps = bracket_studio()
    names = ps.expand_matrix({"length": [40, 60, 80, 100, 120], "thickness": [3, 4, 5, 6, 8],
                              "holes": [1, 2, 3], "edge": ["sharp", "round", "chamfer"]},
                             name_format="L{length}-T{thickness}-H{holes}-{edge}")
    assert len(names) == 225
    table = ps.generate_variants()
    assert len(table) == 225 and all(row["ok"] for row in table)
    for row in table:
        L, t, n, e = row["configuration"].split("-")
        assert row["volume"] == pytest.approx(bracket_volume(int(L[1:]), int(t[1:]), int(n[1:]), True, e), rel=1e-9)
    out = ps.generate_variants(names[:3], export_dir=str(tmp_path))
    assert all((tmp_path / (n + ".step")).stat().st_size > 1000 for n in names[:3])
    assert out[0]["bbox"][1][0] == pytest.approx(40)


# ---------------------------------------------------------------- document behaviour
def test_document_roundtrip_rollback_and_feature_errors(tmp_path):
    ps = bracket_studio()
    ps.add_configuration("c1", {"length": 90, "edge": "round"})
    path = tmp_path / "bracket.partstudio.json"
    ps.save(path)
    again = PartStudio.load(path)
    assert again.to_dict() == ps.to_dict()
    assert regen(again, configuration="c1").volume() == pytest.approx(regen(ps, configuration="c1").volume())
    # rollback bar
    r = ps.regenerate(upto=ps.index("hole"))
    assert r.volume() == pytest.approx(9000) and r.feature("hole")["status"] == "rolled_back"
    # a failing feature reports an error and leaves the rest of the model alive
    ps.add("fillet", id="toobig", edges={"type": "edge", "parallel": "z"}, radius="500 mm")
    ps.add("extrude", id="ghost", profile="missing-sketch", depth=5)
    r = ps.regenerate()
    assert not r.ok and set(r.errors()) == {"toobig", "ghost"}
    assert r.volume() == pytest.approx(bracket_volume(60, 5, 2, True, "sharp"), rel=1e-9)
    with pytest.raises(StudioError):
        ps.add("warp_drive")
    with pytest.raises(StudioError):
        PartStudio.from_dict({"format": "something-else"})


def test_incremental_regeneration_reuses_unchanged_features():
    ps = bracket_studio()
    r1 = regen(ps)
    r2 = regen(ps)
    assert r2.shape("plate").IsSame(r1.shape("plate"))                # served from cache
    ps.update("hole", diameter="6 mm")
    r3 = regen(ps)
    assert not r3.shape("plate").IsSame(r1.shape("plate"))
    assert r3.volume() == pytest.approx(60 * 30 * 5 - 2 * PI * 9 * 5, rel=1e-9)


def test_viewer_mesh_carries_pickable_names():
    ps = PartStudio()
    block(ps, 10, 10, 10, id="box")
    m = regen(ps).mesh()
    body = m["bodies"][0]
    assert len(body["faces"]) == 6 and sum(f["count"] for f in body["faces"]) == len(body["triangles"]) == 12
    assert {f["name"] for f in body["faces"]} >= {"box.start", "box.end"}
    assert len(body["edges"]) == 12 and all("|" in e["name"] for e in body["edges"])
    json.dumps(m)
