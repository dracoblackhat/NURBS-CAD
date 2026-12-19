"""Surfacing, surface diagnostics, sheet metal and frames, checked against closed-form values."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("OCP")

from part_studio import PartStudio, Sketch
from part_studio import kernel as k

PI = math.pi


def regen(ps, **kw):
    r = ps.regenerate(**kw)
    assert r.ok, r.errors()
    for b in r.bodies:
        assert k.is_valid(r.shape(b)), b
    return r


def half_pipe():
    """Half-cylinder surface, radius 10, length 30, lofted between two arcs."""
    ps = PartStudio()
    a = Sketch(); a.arc(0, 0, 10, 0, -10, 0)
    A = ps.add_sketch("front", a)
    ps.add("plane", id="p1", base="front", offset=-30)
    b = Sketch(); b.arc(0, 0, 10, 0, -10, 0)
    B = ps.add_sketch("p1", b)
    ps.add("surface_loft", id="sl", profiles=[A, B])
    return ps, A


# ---------------------------------------------------------------- surfacing
def test_surface_loft_offset_thicken():
    ps, A = half_pipe()
    r = regen(ps)
    assert not r.state.is_solid("sl") and k.area(r.shape("sl")) == pytest.approx(PI * 10 * 30, rel=1e-6)
    ps.add("offset_surface", id="off", faces="sl", distance=2)
    ps.add("thicken", id="th", faces="sl", thickness=2)
    ps.add("thicken", id="th2", faces="sl", thickness=1, thickness2=1)
    r = regen(ps)
    assert k.area(r.shape("off")) in (pytest.approx(PI * 8 * 30, rel=1e-6), pytest.approx(PI * 12 * 30, rel=1e-6))
    assert r.volume("th") in (pytest.approx(PI / 2 * 36 * 30, rel=1e-6), pytest.approx(PI / 2 * 44 * 30, rel=1e-6))
    assert r.volume("th2") == pytest.approx(PI / 2 * (121 - 81) * 30, rel=1e-6)


def test_trim_and_projected_curve():
    ps, A = half_pipe()
    l = Sketch(); l.line(-20, 15, 20, 15)
    L = ps.add_sketch("top", l)
    ps.add("surface_extrude", id="cutter", profile=L, depth=40, symmetric=True)
    ps.add("projected_curve", id="pc", curve=L, faces="sl", direction="z")
    ps.add("trim", id="tr", targets=["sl"], tool="cutter", keep=[[0, 5, 10]])
    r = regen(ps)
    assert k.area(r.shape("sl")) == pytest.approx(PI * 10 * 15, rel=1e-6)
    assert k.length_of(r.shape("pc")) == pytest.approx(PI * 10, rel=1e-6)       # the line draped over the pipe
    ps.update("tr", tool={"origin": [0, 10, 0], "normal": [0, 1, 0]}, keep=None, remove=[[0, 5, 10]])
    assert k.area(regen(ps).shape("sl")) == pytest.approx(PI * 10 * 20, rel=1e-6)


def test_mutual_trim_keeps_chosen_pieces():
    ps = PartStudio()
    l1 = Sketch(); l1.line(-10, 0, 10, 0)
    l2 = Sketch(); l2.line(0, -10, 0, 10)
    ps.add("surface_extrude", id="a", profile=ps.add_sketch("top", l1), depth=10)
    ps.add("surface_extrude", id="b", profile=ps.add_sketch("top", l2), depth=10)
    ps.add("mutual_trim", id="mt", surfaces=["a", "b"], keep=[[5, 0, 5], [0, 5, 5]])
    r = regen(ps)
    assert r.bodies == ["a"] and k.area(r.shape("a")) == pytest.approx(200)
    lo, hi = k.bbox(r.shape("a"))
    assert lo[0] == pytest.approx(0, abs=1e-6) and lo[1] == pytest.approx(0, abs=1e-6)   # an L of the two kept halves
    assert len(k.faces(r.shape("a"))) == 2
    d = r.dihedral("a")
    assert d["count"]["G0"] == 1 and abs(d["edges"][[e["continuity"] for e in d["edges"]].index("G0")]["max_angle"]) == pytest.approx(90)


def test_boundary_fill_knit_into_solid():
    ps = PartStudio()
    q = Sketch()
    q.line(0, 0, 10, 0); q.line(10, 0, 10, 10); q.line(10, 10, 0, 10); q.line(0, 10, 0, 0)
    sq = ps.add_sketch("top", q)
    one = lambda e: {"sketch": sq, "entities": [e]}
    ps.add("boundary_surface", id="bs", curves=[one("L1"), one("L3")], cross_curves=[one("L2"), one("L4")])
    ps.add("fill_surface", id="fs", boundary=sq, through_points=[[5, 5, 3]])
    r = regen(ps)
    assert k.area(r.shape("bs")) == pytest.approx(100)
    assert k.distance(k.vertex([5, 5, 3]), r.shape("fs")) < 1e-2            # dome pulled through the point
    assert r.feature("fs")["info"]["max_gap"] < 1e-3
    ps.add("knit", id="kn", surfaces=["bs", "fs"])
    r = regen(ps)
    assert r.feature("kn")["info"] == {"bodies": ["bs"], "free_edges": 0, "solid": True}
    assert r.state.is_solid("bs") and 80 < r.volume("bs") < 150
    ps.update("kn", make_solid=False)
    assert not regen(ps).state.is_solid("bs")


def test_boundary_two_curves_and_ruled_surface():
    ps = PartStudio()
    a = Sketch(); a.line(0, 0, 10, 0)
    A = ps.add_sketch("top", a)
    ps.add("plane", id="p", base="top", offset=5)
    b = Sketch(); b.line(0, 4, 10, 4)
    B = ps.add_sketch("p", b)
    ps.add("boundary_surface", id="bs", curves=[A, B])
    ps.add("ruled_surface", id="rs", curve1=A, curve2=B)
    ps.add("ruled_surface", id="rd", curve1=A, direction="z", distance=7)
    r = regen(ps)
    assert k.area(r.shape("bs")) == pytest.approx(10 * math.hypot(4, 5))
    assert k.area(r.shape("rs")) == pytest.approx(10 * math.hypot(4, 5))
    assert k.area(r.shape("rd")) == pytest.approx(70)


def test_fill_surface_tangent_to_neighbours():
    ps = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 20, 20)
    ps.add("extrude", id="box", profile=ps.add_sketch("top", s), depth=10)
    ps.add("offset_surface", id="skin", faces=[f"face:box.side.L{i}" for i in (1, 2, 3, 4)], distance=0)
    ps.add("fill_surface", id="lid", boundary={"type": "edge", "body": "skin", "extreme": "z"}, continuity="position")
    r = regen(ps)
    assert k.area(r.shape("lid")) == pytest.approx(400, rel=1e-3)
    ps.add("knit", id="kn", surfaces=["skin", "lid"], make_solid=False)
    r = regen(ps)
    assert r.feature("kn")["info"]["free_edges"] == 4                         # only the bottom rim is open


def test_projected_curve_from_two_sketches_and_bridging_curve():
    ps = PartStudio()
    a = Sketch(); a.arc(0, 0, 10, 0, -10, 0)
    A = ps.add_sketch("top", a)
    b = Sketch(); b.line(-10, 0, 10, 5)
    B = ps.add_sketch("front", b)
    ps.add("projected_curve", id="pc", curve=A, curve2=B)
    r = regen(ps)
    lo, hi = k.bbox(r.shape("pc"))
    assert hi[2] == pytest.approx(5, abs=1e-6) and hi[1] == pytest.approx(10, abs=1e-6)
    assert k.length_of(r.shape("pc")) > PI * 10
    # bridge a line end to an arc end
    ps2 = PartStudio()
    l = Sketch(); l.line(0, 0, 10, 0)
    L = ps2.add_sketch("top", l)
    c = Sketch(); c.arc(30, 0, 30, 10, 20, 0)
    C = ps2.add_sketch("top", c)
    for cont in ("position", "tangent", "curvature"):
        ps2.add("bridging_curve", id=cont, start={"curve": L, "end": "end"}, end={"curve": C, "near": [30, 10, 0]},
                continuity=cont)
    r = regen(ps2)
    assert k.length_of(r.shape("position")) == pytest.approx(math.hypot(20, 10))
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec
    for cont in ("tangent", "curvature"):
        e = k.edges(r.shape(cont))[0]
        cv = BRepAdaptor_Curve(e)
        p, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
        cv.D2(cv.FirstParameter(), p, d1, d2)
        t = k.unit(k.arr(d1))
        assert t == pytest.approx([1, 0, 0], abs=1e-9)                      # leaves along the line
        cv.D2(cv.LastParameter(), p, d1, d2)
        t = k.unit(k.arr(d1))
        assert abs(t[1]) < 1e-9 and abs(abs(t[0]) - 1) < 1e-9               # arrives along the arc tangent
        if cont == "curvature":
            D1, D2 = k.arr(d1), k.arr(d2)
            kappa = np.linalg.norm(np.cross(D1, D2)) / np.linalg.norm(D1) ** 3
            assert kappa == pytest.approx(1 / 10, rel=1e-6)                 # matches the arc's curvature
            cv.D2(cv.FirstParameter(), p, d1, d2)
            assert np.linalg.norm(np.cross(k.arr(d1), k.arr(d2))) < 1e-6    # and the line's zero curvature


# ---------------------------------------------------------------- diagnostics
def test_curvature_maps_on_sphere_and_cylinder():
    ps = PartStudio()
    s = Sketch(); s.arc(0, 0, 0, -10, 0, 10)
    l = s.line(0, 10, 0, -10)
    sk = ps.add_sketch("front", s)
    ps.add("revolve", id="ball", profile=sk, axis={"sketch": sk, "line": l})
    r = regen(ps)
    g = r.curvature("ball", "gaussian")
    assert g["range"] == pytest.approx([0.01, 0.01], rel=1e-9)
    m = r.curvature("ball", "mean")
    assert m["range"] == pytest.approx([0.1, 0.1], rel=1e-9)                # convex is positive
    assert len(g["values"]) == len(g["vertices"]) == len(g["colors"]) and g["triangles"].max() < len(g["vertices"])
    ps2 = PartStudio()
    c = Sketch(); c.circle(0, 0, 5)
    ps2.add("extrude", id="cyl", profile=ps2.add_sketch("top", c), depth=10)
    r = regen(ps2)
    by = {f["surface"]: f for f in r.curvature(kind="mean")["faces"]}
    assert by["cylinder"]["mean"] == pytest.approx(0.1) and by["plane"]["max"] == pytest.approx(0)
    assert r.curvature(kind="gaussian")["range"] == pytest.approx([0, 0], abs=1e-12)
    assert r.curvature(kind="max")["range"][1] == pytest.approx(0.2)


def test_dihedral_draft_and_zebra():
    ps = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 40, 30)
    ps.add("extrude", id="box", profile=ps.add_sketch("top", s), depth=20)
    ps.add("fillet", id="f", edges="edge:box.end|box.side.L1", radius=4)
    ps.add("draft", id="d", faces=["face:box.side.L2"], neutral_plane="top", angle="5 deg")
    r = regen(ps)
    d = r.dihedral()
    assert d["count"]["G0"] == 13 and d["count"]["G1"] == 2 and d["count"]["G2"] == 0
    tangent = [e for e in d["edges"] if e["continuity"] == "G1"]
    assert all(abs(e["max_angle"]) < 1e-6 and e["curvature_mismatch"] > 0.9 for e in tangent)   # flat meets r=4 arc
    sharp = sorted(round(e["max_angle"], 3) for e in d["edges"] if e["continuity"] == "G0")
    assert sharp[0] == pytest.approx(85) and sharp[-1] == pytest.approx(95) and all(a > 0 for a in sharp)  # all convex
    da = r.draft_analysis(pull_direction=(0, 0, 1), min_angle_deg=3)
    cls = {f["name"]: f for f in da["faces"]}
    assert cls["box.side.L2"]["class"] == "positive" and cls["box.side.L2"]["min_angle"] == pytest.approx(5)
    assert cls["box.side.L3"]["class"] == "needs_draft" and cls["box.end"]["class"] == "positive"
    assert cls["box.start"]["class"] == "negative" and cls["f.f1"]["class"] == "straddle"
    assert sum(da["area"].values()) == pytest.approx(k.area(r.shape("box")), rel=1e-9)
    z = r.zebra(stripes=16)
    assert set(np.unique(z["values"])) <= {0.0, 1.0} and len(z["normals"]) == len(z["vertices"])
    # concave edge is reported negative
    ps2 = PartStudio()
    q = Sketch(); q.polyline([(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)], close=True)
    ps2.add("extrude", id="ell", profile=ps2.add_sketch("top", q), depth=5)
    angs = [e["max_angle"] for e in regen(ps2).dihedral()["edges"]]
    assert sum(1 for a in angs if a == pytest.approx(-90)) == 1


# ---------------------------------------------------------------- sheet metal
T, R, KF = 2.0, 3.0, 0.4
BA90 = PI / 2 * (R + KF * T)


def sheet():
    ps = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 100, 50)
    ps.add("sheet_metal", id="sm", profile=ps.add_sketch("top", s), thickness=T, bend_radius=R, k_factor=KF)
    return ps


def test_sheet_metal_flange_folded_and_flat_agree():
    ps = sheet()
    r = regen(ps)
    assert r.volume() == pytest.approx(100 * 50 * T) and r.flat_pattern()["area"] == pytest.approx(5000)
    ps.add("flange", id="fl", edges={"type": "edge", "parallel": "x", "at": [50, 0, T]}, length=20)
    r = regen(ps)
    bend_vol = PI / 4 * ((R + T) ** 2 - R ** 2) * 100
    assert r.volume() == pytest.approx(100 * 50 * T + bend_vol + 20 * T * 100, rel=1e-9)
    fp = r.flat_pattern()
    assert fp["area"] == pytest.approx(100 * (50 + BA90 + 20), rel=1e-9)
    assert fp["size"] == pytest.approx([100, 50 + BA90 + 20])
    b = fp["bend_lines"][0]
    assert b["bend_allowance"] == pytest.approx(BA90) and b["angle_deg"] == pytest.approx(90) and b["direction"] == "up"
    assert b["bend_deduction"] == pytest.approx(2 * (R + T) - BA90)
    lo, hi = k.bbox(r.shape("sm"))
    assert hi[2] == pytest.approx(T + R + 20) and lo[1] == pytest.approx(-(R + T))
    assert r.feature("fl")["info"]["flanges"][0]["outside_height"] == pytest.approx(R + T + 20)
    assert {"sm.top", "sm.bottom", "fl.top", "fl.bottom"} <= set(r.face_names("sm"))
    # neutral-fibre check: K-factor changes the flat length, not the folded part
    v = r.volume()
    ps.update("sm", k_factor=0.5)
    r2 = regen(ps)
    assert r2.volume() == pytest.approx(v) and r2.flat_pattern()["size"][1] == pytest.approx(70 + PI / 2 * (R + 0.5 * T))


def test_sheet_metal_hem_partial_flange_reliefs_and_cut(tmp_path):
    ps = sheet()
    ps.add("flange", id="fl", edges={"wall": "sm", "flat_point": [50, 0]}, length=20)
    ps.add("flange", id="fl2", edges={"wall": "sm", "flat_point": [0, 25]}, length=15)
    ps.add("hem", id="hm", edges={"wall": "fl", "flat_point": [50, -100]}, length=6, direction="down")
    ps.add("flange", id="tab", edges={"wall": "sm", "flat_point": [50, 50]}, length=10, angle="45 deg",
           offset_start=30, offset_end=30, direction="down", relief={"type": "rectangular", "width": 2, "depth": 3})
    r = regen(ps)
    fp = r.flat_pattern()
    ba_hem = PI * (T / 2 + KF * T)
    ba_tab = PI / 4 * (R + KF * T)
    corner = PI * (T + R) ** 2 / 4                      # automatic circular relief where fl and fl2 meet
    area = (5000 - corner - 2 * 2 * 3                   # base less corner relief and two bend reliefs
            + 100 * (BA90 + 20) + 50 * (BA90 + 15) + 100 * (ba_hem + 6) + 40 * (ba_tab + 10))
    assert fp["area"] == pytest.approx(area, rel=1e-9)
    assert {b["id"]: b["direction"] for b in fp["bend_lines"]} == {"fl": "up", "fl2": "up", "hm": "down", "tab": "down"}
    assert next(b for b in fp["bend_lines"] if b["id"] == "hm")["angle_deg"] == pytest.approx(180)
    vol = (T * (5000 - corner - 12) + PI / 4 * ((R + T) ** 2 - R ** 2) * 150 + T * (100 * 20 + 50 * 15)
           + PI / 2 * ((T / 2 + T) ** 2 - (T / 2) ** 2) * 100 + T * 600
           + PI / 8 * ((R + T) ** 2 - R ** 2) * 40 + T * 400)
    assert r.volume() == pytest.approx(vol, rel=1e-9)
    # a cut drawn on the folded part appears in the flat pattern too
    c = Sketch(); c.circle(50, 25, 8)
    ps.add_sketch("face:sm.top", c, id="cs")
    ps.add("sheet_metal_cut", id="cut", profile="cs")
    r2 = regen(ps)
    assert r2.flat_pattern()["area"] == pytest.approx(area - PI * 64, rel=1e-9)
    assert r2.volume() == pytest.approx(vol - PI * 64 * T, rel=1e-9)
    assert any(s["type"] == "circle" for l in r2.flat_pattern()["loops"] for s in l["segments"])
    dxf = r2.export_flat_dxf(tmp_path / "flat.dxf")
    text = open(dxf).read()
    assert "CIRCLE" in text and "BEND_UP" in text and "BEND_DOWN" in text and text.strip().endswith("EOF")
    # corner relief can be switched off or squared
    ps.update("sm", corner_relief="none")
    assert regen(ps).flat_pattern()["area"] == pytest.approx(area - PI * 64 + corner, rel=1e-9)
    ps.update("sm", corner_relief={"type": "square", "size": 6})
    assert regen(ps).flat_pattern()["area"] == pytest.approx(area - PI * 64 + corner - 9, rel=1e-9)


def test_sheet_metal_flange_on_flange_and_errors():
    ps = sheet()
    ps.add("flange", id="a", edges={"wall": "sm", "flat_point": [50, 0]}, length=20)
    ps.add("flange", id="b", edges={"wall": "a", "flat_point": [50, -1000]}, length=12, direction="down")   # Z section
    r = regen(ps)
    lo, hi = k.bbox(r.shape("sm"))
    assert hi[2] == pytest.approx(T + R + 20 + R + T)          # second bend's outside radius tops the Z section
    assert r.flat_pattern()["size"][1] == pytest.approx(50 + 2 * BA90 + 32)
    ps.add("flange", id="bad", edges={"wall": "sm", "flat_point": [50, 50]}, length=5, offset_start=60, offset_end=60)
    out = ps.regenerate()
    assert "no width" in out.errors()["bad"]


# ---------------------------------------------------------------- frames
SHS = {"type": "square_tube", "size": 40, "wall": 3}
A_SHS = 40 * 40 - 34 * 34


def test_frame_mitred_rectangle_and_cut_list():
    ps = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 600, 400)
    ps.add("frame", id="fr", profile=SHS, path=ps.add_sketch("top", s))
    r = regen(ps)
    assert len(r.bodies) == 4
    assert r.volume() == pytest.approx(A_SHS * 2000, rel=1e-9)        # mitres meet exactly at the centre lines
    rows = r.cut_list()
    assert [(x["item"], x["length"], x["quantity"], x["end_angles_deg"]) for x in rows] == [
        ("SHS 40x40x3", 640.0, 2, [45.0, 45.0]), ("SHS 40x40x3", 440.0, 2, [45.0, 45.0])]
    assert rows[0]["total_length"] == 1280.0
    ps.update("fr", corner="butt")
    r = regen(ps)
    assert r.volume() == pytest.approx(A_SHS * 2000, rel=1e-9)
    assert sorted(x["length"] for x in r.cut_list()) == [360.0, 400.0, 600.0, 640.0]
    json.dumps(r.cut_list())


def test_frame_3d_routing_gusset_end_caps():
    ps = PartStudio()
    ps.add("frame", id="fr", profile=SHS,
           path={"segments": [[[0, 0, 0], [500, 0, 0]], [[0, 0, 0], [0, 0, 400]]]})
    r = regen(ps)
    assert len(r.bodies) == 2 and r.volume() == pytest.approx(A_SHS * 900, rel=1e-9)
    # gusset in the inside corner between the post and the rail
    ps.add("gusset", id="g", face1={"type": "face", "body": "fr_m1", "normal": "z"},
           face2={"type": "face", "body": "fr_m2", "normal": "x", "extreme": "x"}, size=80, thickness=5)
    r = regen(ps)
    assert r.volume("g") == pytest.approx(0.5 * 80 * 80 * 5)
    assert k.distance(r.shape("g"), r.shape("fr_m1")) < 1e-6 and k.distance(r.shape("g"), r.shape("fr_m2")) < 1e-6
    assert k.center(r.shape("g"))[1] == pytest.approx(0, abs=1e-6)
    # caps on the two free tube ends
    ps.add("end_cap", id="cap", faces=[{"type": "face", "body": "fr_m1", "normal": "x"},
                                       {"type": "face", "body": "fr_m2", "normal": "z"}], thickness=3)
    r = regen(ps)
    assert r.volume("cap") == pytest.approx(1600 * 3) and r.volume("cap.2") == pytest.approx(1600 * 3)
    items = {(x["item"], x["quantity"]) for x in r.cut_list()}
    assert ("Gusset plate 5", 1) in items and ("End cap plate 3", 2) in items
    # the cut list follows later edits: shorten the rail with an ordinary cut
    s = Sketch(); s.rectangle(450, -50, 600, 50)
    ps.add("extrude", id="chop", profile=ps.add_sketch("top", s), end="through_all_both", operation="remove",
           scope=["fr_m1"])
    r = regen(ps)
    rail = next(x for x in r.cut_list() if "fr_m1" in x["bodies"])
    assert rail["length"] == pytest.approx(450 + 20)


def test_frame_profiles_and_arc_segment():
    ps = PartStudio()
    p = Sketch(); p.line(0, 0, 100, 0); p.arc(100, 50, 100, 0, 150, 50)
    path = ps.add_sketch("top", p)
    ps.add("frame", id="fr", profile={"type": "round_tube", "diameter": 20, "wall": 2}, path=path)
    r = regen(ps)
    area = PI * (100 - 64)
    assert r.volume() == pytest.approx(area * (100 + PI * 50 / 2), rel=1e-6)
    assert any(x["curved"] for x in r.cut_list())
    for spec, a in (({"type": "angle", "width": 30, "height": 30, "thickness": 3}, 171),
                    ({"type": "channel", "width": 30, "height": 60, "thickness": 4}, 448),
                    ({"type": "i_beam", "width": 50, "height": 100, "web": 5, "flange": 8}, 1220),
                    ({"type": "rect_tube", "width": 60, "height": 40, "wall": 3}, 564),
                    ({"type": "flat", "width": 40, "height": 5}, 200)):
        q = PartStudio()
        q.add("frame", id="f", profile=spec, path={"polyline": [[0, 0, 0], [0, 0, 200]]})
        assert regen(q).volume() == pytest.approx(a * 200, rel=1e-9)
    # custom profile from a sketch
    q = PartStudio()
    c = Sketch(); c.polyline([(-5, -5), (5, -5), (0, 8)], close=True)
    q.add_sketch("top", c, id="tri")
    q.add("frame", id="f", profile="tri", path={"polyline": [[0, 0, 0], [300, 0, 0]]})
    assert regen(q).volume() == pytest.approx(65 * 300, rel=1e-9)
