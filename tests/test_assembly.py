"""Assemblies: mate connectors, mates, relations, limits, interference, mass, standard
content and in-context editing."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("OCP")

from part_studio import Assembly, AssemblyError, PartStudio, Sketch, standard_content
from part_studio import kernel as k

PI = math.pi


def block(w, d, h, holes=(), x0=0.0, y0=0.0):
    ps = PartStudio()
    s = Sketch()
    s.rectangle(x0, y0, x0 + w, y0 + d)
    for (x, y, r) in holes:
        s.circle(x, y, r)
    ps.add("extrude", id="b", profile=ps.add_sketch("top", s), depth=h)
    return ps


TOP = {"type": "face", "normal": "z", "extreme": "z"}
BOTTOM = {"type": "face", "normal": "-z", "extreme": "-z"}


def two_blocks():
    asm = Assembly("pair", {"base": block(100, 60, 10), "slide": block(30, 20, 8)})
    a = asm.insert("base", id="base", fixed=True)
    b = asm.insert("slide", id="slide", at=(150, 80, 40))
    ca = asm.connector(a, id="ca", face=TOP)                 # centre of the base's top face, z up
    cb = asm.connector(b, id="cb", face=BOTTOM)              # centre of the slide's bottom face, z down
    return asm, ca, cb


# ---------------------------------------------------------------- mates
@pytest.mark.parametrize("mtype,dof", [("fastened", 0), ("revolute", 1), ("slider", 1), ("cylindrical", 2),
                                       ("pin_slot", 2), ("planar", 3), ("ball", 3), ("parallel", 4)])
def test_each_mate_type_leaves_the_right_freedom(mtype, dof):
    asm, ca, cb = two_blocks()
    asm.mate(mtype, ca, cb, flip=True)
    info = asm.solve()
    assert info.ok and info["dof"] == dof
    Fa, Fb = asm.connector_frame(ca), asm.connector_frame(cb)
    if mtype != "parallel":
        assert Fb[:3, 3] == pytest.approx(Fa[:3, 3], abs=1e-7)         # one mate both locates ...
    if mtype != "ball":
        assert Fb[:3, 2] == pytest.approx(-Fa[:3, 2], abs=1e-7)        # ... and orients (faces touch)
    if mtype == "fastened":
        assert asm.transform("slide")[:3, 3] == pytest.approx([35, 20, 10], abs=1e-7)
        assert asm.clearance("base", "slide") == pytest.approx(0, abs=1e-7) and not asm.interferences()


def test_nudged_component_is_pulled_back_onto_its_mate():
    asm, ca, cb = two_blocks()
    asm.mate("planar", ca, cb, flip=True)
    asm.solve()
    asm.move("slide", translate=(12, -7, 5), axis=(1, 1, 0), angle="20 deg")
    info = asm.solve(snap=False)
    assert info.ok
    W = asm.transform("slide")
    assert W[:3, 2] == pytest.approx([0, 0, 1], abs=1e-7)              # flat on the base again
    lo, hi = k.bbox(asm.world_shape("slide"))
    assert lo[2] == pytest.approx(10, abs=1e-6)
    m = asm.mates[0]
    assert m["values"]["tx"] != 0 and m["values"]["ty"] != 0           # the in-plane slide was kept


def test_revolute_limits_and_driving():
    asm = Assembly("hinge", {"base": block(100, 60, 10, [(50, 30, 4.5)]), "arm": block(80, 20, 8, [(10, 10, 4.5)])})
    asm.insert("base", id="base", fixed=True)
    asm.insert("arm", id="arm", at=(200, 50, 90))
    c1 = asm.connector("base", edge={"type": "edge", "curve": "circle", "extreme": "z"})
    c2 = asm.connector("arm", edge={"type": "edge", "curve": "circle", "extreme": "-z"})
    m = asm.mate("revolute", c1, c2, flip=True, limits={"rz": ["-90 deg", "90 deg"]})
    assert asm.solve()["dof"] == 1
    assert asm.transform("arm")[:3, 3] == pytest.approx([40, 20, 10], abs=1e-7)     # holes line up
    out = asm.set_value(m, "rz", "30 deg")
    assert out["reached"] and asm.solve()["dof"] == 0
    c, s = math.cos(PI / 6), math.sin(PI / 6)
    assert abs(asm.transform("arm")[0, 0]) == pytest.approx(c) and abs(asm.transform("arm")[1, 0]) == pytest.approx(s)
    hole = asm.transform("arm") @ np.array([10, 10, 0, 1.0])
    assert hole[:3] == pytest.approx([50, 30, 10], abs=1e-7)
    out = asm.set_value(m, "rz", "120 deg")
    assert not out["reached"] and out["value"] == pytest.approx(PI / 2) and out["limited_by"]["mate"] == m
    # a free (undriven) DOF dragged past its limit is held at the limit
    asm.release(m)
    asm.move("arm", axis=(0, 0, 1), angle="80 deg")
    info = asm.solve(snap=False)
    assert info["limits_hit"] and asm.value(m, "rz") == pytest.approx(PI / 2)
    with pytest.raises(AssemblyError):
        asm.mate("revolute", c1, c1)
    with pytest.raises(AssemblyError):
        asm.set_value(m, "tz", 1)


def test_four_bar_linkage_closes_its_loop():
    a, b, c, d = 30.0, 80.0, 50.0, 90.0                      # crank, coupler, rocker, ground
    bar = lambda L: block(L + 10, 10, 4, x0=-5, y0=-5)
    asm = Assembly("fourbar", {"ground": bar(d), "crank": bar(a), "coupler": bar(b), "rocker": bar(c)})
    for key in ("ground", "crank", "coupler", "rocker"):
        asm.insert(key, id=key, fixed=key == "ground")
    pin = lambda inst, x, z=0.0: {"instance": inst, "origin": [x, 0, z], "z": [0, 0, 1]}
    j1 = asm.mate("revolute", pin("ground", 0, 4), pin("crank", 0), id="j1")
    asm.mate("revolute", pin("crank", a, 4), pin("coupler", 0), id="j2")
    asm.mate("revolute", pin("ground", d, 4), pin("rocker", 0), id="j4")
    j3 = asm.mate("revolute", pin("coupler", b, 4), pin("rocker", c, 8), id="j3")
    asm.set_value("j2", "rz", "-40 deg"); asm.release("j2")          # rough starting shape
    asm.set_value("j4", "rz", "100 deg"); asm.release("j4")
    for th in (60, 75, 90, 110):
        asm.set_value(j1, "rz", f"{th} deg")
        info = asm.solve()
        assert info.ok and info["dof"] == 0, info
        A = np.array([a * math.cos(math.radians(th)), a * math.sin(math.radians(th))])
        B = (asm.transform("rocker") @ np.array([c, 0, 0, 1.0]))[:2]
        assert np.linalg.norm(B - A) == pytest.approx(b, abs=1e-6)             # coupler length holds
        assert np.linalg.norm(B - np.array([d, 0])) == pytest.approx(c, abs=1e-6)
        assert (asm.transform("coupler") @ np.array([b, 0, 0, 1.0]))[:2] == pytest.approx(B, abs=1e-6)
    asm.release(j1)
    assert asm.solve()["dof"] == 1                                   # one degree of freedom mechanism
    assert asm.last["redundant"] == 3                                # planar loop: 3 redundant constraints


# ---------------------------------------------------------------- relations
def gear_train():
    asm = Assembly("gears", {"plate": block(200, 100, 5), "g1": block(20, 20, 6), "g2": block(40, 40, 6),
                             "rack": block(120, 10, 6)})
    asm.insert("plate", id="plate", fixed=True)
    for g in ("g1", "g2", "rack"):
        asm.insert(g, id=g)
    ax = lambda inst, x, y, z=0.0: {"instance": inst, "origin": [x, y, z], "z": [0, 0, 1]}
    r1 = asm.mate("revolute", ax("plate", 50, 50, 5), ax("g1", 10, 10), id="r1")
    r2 = asm.mate("revolute", ax("plate", 80, 50, 5), ax("g2", 20, 20), id="r2")
    sl = asm.mate("slider", {"instance": "plate", "origin": [40, 80, 5], "z": [1, 0, 0], "x": [0, 1, 0]},
                  {"instance": "rack", "origin": [0, 5, 0], "z": [1, 0, 0], "x": [0, 1, 0]}, id="sl",
                  limits={"tz": [0, 30]})
    return asm, r1, r2, sl


def test_gear_and_rack_pinion_relations_with_limits():
    asm, r1, r2, sl = gear_train()
    asm.relation("gear", r1, r2, teeth=(20, 40))
    asm.relation("rack_pinion", r1, sl, pitch_radius=10)
    out = asm.set_value(r1, "rz", "90 deg")
    assert out["reached"]
    info = asm.solve()
    assert info.ok and info["dof"] == 0
    assert asm.value(r2, "rz") == pytest.approx(-PI / 4)               # meshing gears counter-rotate at 20:40
    assert asm.value(sl, "tz") == pytest.approx(10 * PI / 2)           # rack travel = r * angle
    assert asm.transform("rack")[0, 3] == pytest.approx(40 + 10 * PI / 2)
    assert asm.transform("g2")[:2, 0] == pytest.approx([math.cos(-PI / 4), math.sin(-PI / 4)])
    # driving the driven gear works too, and the rack's travel limit stops the whole train
    out = asm.set_value(r2, "rz", "-720 deg")
    assert not out["reached"] and out["limited_by"] == {"mate": sl, "dof": "tz", "limit": 30}
    assert asm.value(sl, "tz") == pytest.approx(30) and asm.value(r1, "rz") == pytest.approx(3.0)
    assert asm.value(r2, "rz") == pytest.approx(-1.5)
    assert asm.solve().ok


def test_screw_and_linear_relations():
    asm = Assembly("screw", {"nut": block(20, 20, 10, [(10, 10, 4)]), "rod": block(8, 8, 60), "follower": block(10, 10, 10)})
    asm.insert("nut", id="nut", fixed=True)
    asm.insert("rod", id="rod")
    asm.insert("follower", id="follower")
    cyl = asm.mate("cylindrical", {"instance": "nut", "origin": [10, 10, 0], "z": [0, 0, 1]},
                   {"instance": "rod", "origin": [4, 4, 0], "z": [0, 0, 1]})
    s2 = asm.mate("slider", {"instance": "nut", "origin": [40, 10, 0], "z": [0, 0, 1]},
                  {"instance": "follower", "origin": [5, 5, 0], "z": [0, 0, 1]})
    asm.relation("screw", cyl, pitch=2)
    asm.relation("linear", cyl, s2, ratio=3)
    asm.set_value(cyl, "rz", "720 deg")
    assert asm.solve().ok
    assert asm.value(cyl, "tz") == pytest.approx(4)                    # two turns at 2 mm pitch
    assert asm.transform("rod")[2, 3] == pytest.approx(4) and asm.transform("follower")[2, 3] == pytest.approx(12)
    assert asm.value(cyl, "rz") == pytest.approx(4 * PI)               # multi-turn angle is kept, not wrapped
    with pytest.raises(AssemblyError):
        asm.relation("gear", cyl, s2, ratio=2)


# ---------------------------------------------------------------- interference / collision / mass
def test_interference_clearance_and_collision_sweep():
    asm = Assembly("rail", {"rail": block(200, 30, 10), "stop": block(10, 30, 20, x0=150), "car": block(40, 30, 15)})
    asm.insert("rail", id="rail", fixed=True)
    asm.insert("stop", id="stop", fixed=True, at=(0, 0, 10))
    asm.insert("car", id="car")
    sl = asm.mate("slider", {"instance": "rail", "origin": [0, 0, 10], "z": [1, 0, 0], "x": [0, 1, 0]},
                  {"instance": "car", "origin": [0, 0, 0], "z": [1, 0, 0], "x": [0, 1, 0]}, limits={"tz": [0, 160]})
    asm.solve()
    assert asm.interferences() == [] and asm.clearance("car", "stop") == pytest.approx(110)
    asm.set_value(sl, "tz", 120); asm.solve()
    hit = asm.interferences()
    assert len(hit) == 1 and {hit[0]["a"], hit[0]["b"]} == {"stop", "car"}
    assert hit[0]["volume"] == pytest.approx(10 * 30 * 15)
    sweep = asm.sweep(sl, "tz", 0, 200, steps=20)
    assert sweep["first_collision"]["value"] == pytest.approx(120)      # first sampled step past contact at 110
    assert sweep["limit_reached"] and sweep["frames"][-1]["value"] == pytest.approx(160)
    assert asm.interferences(ignore=[("car", "stop")]) == []


def test_mass_centre_of_gravity_and_inertia():
    asm = Assembly("mass", {"a": block(100, 50, 20), "b": block(40, 40, 40)})
    asm.insert("a", id="a", fixed=True, density=2700)
    asm.insert("b", id="b", fixed=True, at=(200, 0, 0), density=7850)
    mp = asm.mass_properties()
    ma, mb = 100 * 50 * 20 * 1e-9 * 2700, 40 ** 3 * 1e-9 * 7850
    assert mp["mass"] == pytest.approx(ma + mb)
    cog = (ma * np.array([50, 25, 10]) + mb * np.array([220, 20, 20])) / (ma + mb)
    assert mp["cog"] == pytest.approx(cog.tolist())
    one = asm.mass_properties(["a"])
    assert one["inertia"][2][2] == pytest.approx(ma * (100 ** 2 + 50 ** 2) / 12, rel=1e-9)
    assert one["inertia"][0][0] == pytest.approx(ma * (50 ** 2 + 20 ** 2) / 12, rel=1e-9)
    d = np.array([220, 20, 20]) - cog
    da = np.array([50, 25, 10]) - cog
    izz = ma * (100 ** 2 + 50 ** 2) / 12 + ma * (da[0] ** 2 + da[1] ** 2) + mb * (40 ** 2 * 2) / 12 + mb * (d[0] ** 2 + d[1] ** 2)
    assert mp["inertia"][2][2] == pytest.approx(izz, rel=1e-9)


# ---------------------------------------------------------------- standard content
def test_standard_content_dimensions():
    bolt = standard_content.make({"kind": "hex_bolt", "size": "M8", "length": 30})
    assert bolt["designation"] == "Hex bolt ISO 4017 M8x30"
    assert k.volume(bolt["shape"]) == pytest.approx(PI * 16 * 30 + 13 * 13 * math.sqrt(3) / 2 * 5.3, rel=1e-9)
    washer = standard_content.make({"kind": "washer", "size": "M8"})
    assert k.volume(washer["shape"]) == pytest.approx(PI * (8 ** 2 - 4.2 ** 2) * 1.6, rel=1e-9)
    nut = standard_content.make({"kind": "hex_nut", "size": "M8"})
    assert k.volume(nut["shape"]) == pytest.approx((13 * 13 * math.sqrt(3) / 2 - PI * 16) * 6.8, rel=1e-9)
    shcs = standard_content.make({"kind": "socket_head_cap_screw", "size": "M6", "length": 20})
    lo, hi = k.bbox(shcs["shape"])
    assert (lo[2], hi[2], hi[0]) == pytest.approx((-6, 20, 5))
    brg = standard_content.make({"kind": "ball_bearing", "designation": "6204"})
    lo, hi = k.bbox(brg["shape"])
    assert hi[0] - lo[0] == pytest.approx(47) and hi[2] == pytest.approx(14) and brg["meta"]["bore"] == 20
    assert all(k.is_valid(p["shape"]) for p in (bolt, washer, nut, shcs, brg))
    assert set(standard_content.catalogue()) == set(standard_content.KINDS)
    with pytest.raises(standard_content.StandardPartError):
        standard_content.make({"kind": "hex_bolt", "size": "M7", "length": 10})


def test_bolted_joint_from_the_library():
    asm = Assembly("joint", {"plate": block(60, 40, 10, [(30, 20, 4.5)])})
    asm.insert("plate", id="plate", fixed=True)
    top = asm.connector("plate", edge={"type": "edge", "curve": "circle", "extreme": "z"})
    bot = asm.connector("plate", edge={"type": "edge", "curve": "circle", "extreme": "-z"})
    w = asm.insert_standard(kind="washer", size="M8")
    b = asm.insert_standard(kind="hex_bolt", size="M8", length=30)
    n = asm.insert_standard(kind="hex_nut", size="M8")
    asm.mate("fastened", top, f"{w}.bottom", flip=True)
    asm.mate("fastened", f"{w}.top", f"{b}.under_head", flip=True)
    asm.mate("revolute", bot, f"{n}.bottom", flip=True)
    info = asm.solve()
    assert info.ok and info["dof"] == 1                              # only the nut can still turn
    assert asm.transform(w)[:3, 3] == pytest.approx([30, 20, 10], abs=1e-7)
    lo, hi = k.bbox(asm.world_shape(b))
    assert hi[2] == pytest.approx(10 + 1.6 + 5.3) and lo[2] == pytest.approx(11.6 - 30)
    lo, hi = k.bbox(asm.world_shape(n))
    assert hi[2] == pytest.approx(0, abs=1e-7) and lo[2] == pytest.approx(-6.8)
    assert asm.interferences() == []                                 # clearance hole, nominal thread
    bom = {r["item"]: r["quantity"] for r in asm.bom()}
    assert bom == {"plate / b": 1, "Plain washer ISO 7089 M8": 1, "Hex bolt ISO 4017 M8x30": 1, "Hex nut ISO 4032 M8": 1}
    assert asm.mass_properties()["mass"] > 0.1
    json.dumps(asm.mesh(1.0))


# ---------------------------------------------------------------- parametric + in-context
def test_connectors_follow_part_edits():
    asm = Assembly("param", {"base": block(100, 60, 10), "pad": block(20, 20, 5)})
    asm.insert("base", id="base", fixed=True)
    asm.insert("pad", id="pad")
    asm.mate("fastened", asm.connector("base", face=TOP), asm.connector("pad", face=BOTTOM), flip=True)
    asm.solve()
    assert asm.transform("pad")[:3, 3] == pytest.approx([40, 20, 10], abs=1e-7)
    asm.studios["base"].update("b", depth=25)                        # thicken the base
    asm.solve()
    assert asm.transform("pad")[2, 3] == pytest.approx(25, abs=1e-7)


def test_in_context_editing_references_neighbours():
    base = block(100, 60, 10)
    s = Sketch(); s.circle(30, 30, 8)
    base.add_sketch("face:b.end", s, id="boss_sk")
    base.add("extrude", id="boss", profile="boss_sk", depth=12, operation="add")
    cover = block(100, 60, 6)
    asm = Assembly("ctx", {"base": base, "cover": cover})
    asm.insert("base", id="base", fixed=True)
    asm.insert("cover", id="cover")
    asm.mate("fastened", asm.connector("base", origin=[0, 0, 10], z=[0, 0, 1]),
             asm.connector("cover", origin=[0, 0, 0], z=[0, 0, 1]))
    asm.solve()
    assert asm.interferences()                                       # the boss pokes into the cover
    # edit the cover in place: project the boss edge into a cover sketch and cut a clearance hole
    asm.update_context("cover")
    res = cover.regenerate()
    assert res.ok and res.bodies == ["b"] and res.references == ["context_base"]
    hole = Sketch()
    c = hole.circle(10, 10, 3)
    hole.constrain("concentric", c, "boss_edge")
    hole.constrain("radius", c, value=9)                             # 1 mm clearance on the 8 mm boss
    cover.add("sketch", id="hole_sk", plane="top", **hole.to_dict(),
              projections={"boss_edge": {"type": "edge", "body": "context_base", "curve": "circle", "extreme": "z"}})
    cover.add("extrude", id="hole", profile={"sketch": "hole_sk", "entities": [c]}, end="through_all",
              operation="remove")
    res = cover.regenerate()
    assert res.ok, res.errors()
    assert res.volume() == pytest.approx(100 * 60 * 6 - PI * 81 * 6, rel=1e-9)
    asm.solve()
    assert asm.interferences() == []
    assert asm.clearance("base", "cover") == pytest.approx(0, abs=1e-7)
    # the neighbour changes: move the boss, refresh the context, and the hole follows
    base.get("boss_sk")["params"]["entities"]["C1"].update(cx=60, cy=25)
    asm.solve()
    assert asm.interferences()
    asm.update_context("cover")
    asm.solve()
    assert asm.interferences() == []
    f = cover.regenerate().select({"type": "face", "surface": "cylinder", "radius": 9, "body": "b"})[0]
    assert k.face_axis(f)[0][:2] == pytest.approx([60, 25], abs=1e-6)
    # a context body can also be used directly as a cutting tool, and is never consumed or exported
    cover.remove("hole"); cover.remove("hole_sk")
    cover.add("boolean", id="pocket", operation="subtract", targets=["b"], tools=["context_base"])
    res = cover.regenerate()
    assert res.ok and res.volume() == pytest.approx(100 * 60 * 6 - PI * 64 * 6, rel=1e-9)
    assert res.references == ["context_base"] and len(res.summary()["bodies"]) == 2


def test_assembly_document_roundtrip(tmp_path):
    asm, r1, r2, sl = gear_train()
    asm.relation("gear", r1, r2, teeth=(20, 40))
    asm.insert_standard(kind="ball_bearing", designation="608", id="brg", at=(10, 10, 30), fixed=True)
    asm.set_value(r1, "rz", "45 deg")
    asm.solve()
    path = tmp_path / "gears.assembly.json"
    asm.save(path)
    again = Assembly.load(path)
    assert again.to_dict() == asm.to_dict()
    assert again.solve().ok
    for i in asm.instances:
        assert again.transform(i["id"]) == pytest.approx(asm.transform(i["id"]), abs=1e-9)
    again.export_step(tmp_path / "gears.step")
    assert (tmp_path / "gears.step").stat().st_size > 5000
    with pytest.raises(AssemblyError):
        Assembly.from_dict({"format": "nope"})
