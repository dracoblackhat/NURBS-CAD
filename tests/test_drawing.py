"""Associative drawings: projection, sections, details, annotations, tables and output formats."""
import math

import numpy as np
import pytest

from drawing import Drawing, DrawingError, Frame, find_holes, hidden_line
from part_studio import Assembly, PartStudio, Sketch


def _plate(length=80.0):
    ps = PartStudio()
    ps.variable("L", f"{length} mm")
    s = Sketch()
    s.rectangle(0, 0, length, 40)
    for x, y in [(10, 10), (length - 10, 10), (length - 10, 30), (10, 30)]:
        s.circle(x, y, 3)
    s.circle(length / 2, 20, 8)
    ps.add("extrude", id="plate", profile=ps.add_sketch("top", s, id="sk"), depth=12)
    return ps


def _box_studio(w):
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, w, w)
    ps.add("extrude", id="cube", profile=ps.add_sketch("top", s), depth=w)
    return ps


def test_projection_matches_model_extents():
    res = _plate().regenerate()
    for name, (w, h) in {"front": (80, 12), "top": (80, 40), "right": (40, 12), "left": (40, 12), "bottom": (80, 40)}.items():
        edges = hidden_line(res.shape("plate"), Frame.named(name))
        pts = np.vstack([e["pts"] for e in edges])
        assert np.allclose(np.ptp(pts, axis=0), (w, h), atol=1e-6), name
    top = hidden_line(res.shape("plate"), Frame.named("top"))
    circles = sorted({round(e["circle"][2], 6) for e in top if e["circle"] and e["closed"]})
    assert circles == [3.0, 8.0]
    front_hidden = hidden_line(res.shape("plate"), Frame.named("front"), hidden=True)
    assert sum(e["style"] == "hidden" for e in front_hidden) >= 10          # the bores show as dashed lines


def test_projected_views_align_and_respect_projection_angle():
    ps = _plate()
    d3 = Drawing(ps, size="A3")
    f = d3.view("front", at=(150, 150))
    r, t = d3.project(f, "right"), d3.project(f, "up")
    assert d3._view(r)["at"][1] == pytest.approx(150) and d3._view(r)["at"][0] > 150
    assert d3._view(t)["at"][0] == pytest.approx(150) and d3._view(t)["at"][1] > 150
    assert np.allclose(d3._view(r)["frame"].n, (1, 0, 0)) and np.allclose(d3._view(t)["frame"].n, (0, 0, 1))
    d1 = Drawing(ps, size="A3", projection="first")
    f1 = d1.view("front", at=(150, 150))
    assert np.allclose(d1._view(d1.project(f1, "right"))["frame"].n, (-1, 0, 0))    # first angle: left side shown on the right
    # a user position only moves a projected view along its projection direction
    r2 = d3.project(f, "left", at=(60, 90))
    assert d3._view(r2)["at"] == pytest.approx([60, 150])


def test_dimensions_follow_the_model():
    ps = _plate()
    d = Drawing(ps, size="A3")
    top = d.view("top", at=(150, 180))
    length = d.dimension(top, {"face": "face:plate.side.L4"}, {"face": "face:plate.side.L2"}, "horizontal")
    thick_view = d.project(top, "down")
    thick = d.dimension(thick_view, {"face": "face:plate.start"}, {"face": "face:plate.end"}, "vertical", tolerance="±0.05")
    bore = d.diameter(top, {"face": "face:plate.side.C5"})
    small = d.diameter(top, {"hole": 0}, prefix="4X ")
    ang = d.angle(top, (0, 0, 12), (10, 0, 12), (10, 10, 12))
    v = d.values()
    assert v[thick] == pytest.approx(12) and v[small] == pytest.approx(6) and v[ang] == pytest.approx(45)
    first = v[length]
    assert first in (pytest.approx(80), pytest.approx(40)) and v[bore] in (pytest.approx(16), pytest.approx(6))
    svg = d.to_svg()
    assert "12±0.05" in svg and "4X " in svg
    # change the model: the same drawing re-reads it
    ps.update("sk", _plate(120.0).get("sk")["params"])
    ps.update("plate", {"depth": 20})
    d.update()
    v2 = d.values()
    assert v2[thick] == pytest.approx(20)
    assert not d.problems
    lo, hi = d._geo[top]["bbox"]
    assert hi[0] - lo[0] == pytest.approx(120)


def test_section_view_cuts_and_hatches():
    d = Drawing(_plate(), size="A3")
    top = d.view("top", at=(150, 190))
    sec = d.section(top, "horizontal", label="A", flip=True)
    g = d._geo[sec]
    # cut through the three holes on y = 20?  No: through the model centre, i.e. the big bore only
    assert g["section_area"] == pytest.approx((80 - 16) * 12, rel=1e-6)
    assert len(g["hatch"]) > 10
    lo, hi = g["bbox"]
    assert np.allclose(hi - lo, (80, 12), atol=1e-6)
    assert d._view(sec)["at"][0] == pytest.approx(150) and d._view(sec)["at"][1] < 190      # aligned below its parent
    svg = d.to_svg()
    assert "SECTION A-A" in svg
    # a section through the small holes
    sec2 = d.section(top, "horizontal", through=(0, 10, 0), label="B", at=(150, 40), flip=True)
    assert d._geo[sec2]["section_area"] == pytest.approx((80 - 12) * 12, rel=1e-6)
    # an oblique cut given by two points
    sec3 = d.section(top, ((0, 0, 0), (80, 40, 0)), label="C", at=(330, 200))
    assert d._geo[sec3]["section_area"] == pytest.approx((math.hypot(80, 40) - 16) * 12, rel=1e-6)


def test_detail_view_is_clipped_and_scaled():
    d = Drawing(_plate(), size="A3")
    top = d.view("top", at=(120, 180))
    det = d.detail(top, center=(10, 10, 12), radius=6, scale=4, at=(300, 200))
    g = d._geo[det]
    pts = np.vstack([e["pts"] for e in g["edges"]])
    assert np.all(np.linalg.norm(pts - (10, 10), axis=1) <= 6 + 1e-6)
    assert len(g["edges"]) >= 1
    lo, hi = d.sheet_bbox(det)
    assert np.allclose(hi - lo, 2 * 6 * 4)
    assert "DETAIL" in d.to_svg() and "SCALE 4:1" in d.to_svg()


def test_hole_detection_and_table():
    ps = _plate()
    s2 = Sketch()
    s2.circle(25, 20, 2)
    ps.add("extrude", id="blind", profile=ps.add_sketch("top", s2), depth=5, operation="remove")
    res = ps.regenerate()
    assert res.ok, res.errors()
    holes = find_holes(res.shape("plate"), Frame.named("bottom"))
    blind = [h for h in holes if not h["through"]]
    assert len(holes) == 6 and len(blind) == 1 and not blind[0]["far_side"]
    far = [h for h in find_holes(res.shape("plate"), Frame.named("top")) if h["far_side"]]
    assert len(far) == 1 and far[0]["at"] == pytest.approx((25, 20))
    assert blind[0]["steps"][0]["diameter"] == pytest.approx(4) and blind[0]["steps"][0]["depth"] == pytest.approx(5)
    d = Drawing(ps, size="A3")
    top = d.view("top", at=(130, 170))
    hid = d.hole_table(top, (230, 280))
    rows = d.tables[hid]
    assert [r["tag"] for r in rows if r["tag"].startswith("A")] == ["A1", "A2", "A3", "A4"]
    a1 = next(r for r in rows if r["tag"] == "A1")
    assert (a1["x"], a1["y"]) == (pytest.approx(10), pytest.approx(10)) and a1["size"] == "⌀6 THRU"
    assert any(r["size"] == "⌀4 x 5 DEEP FAR SIDE" for r in rows) and any(r["size"] == "⌀16 THRU" for r in rows)
    assert "HOLE TABLE" in d.to_svg()


def test_gdt_datum_surface_finish_and_notes():
    d = Drawing(_plate(), size="A3")
    top = d.view("top", at=(130, 170))
    front = d.project(top, "down")
    n = len(d.render().items)
    d.gdt(top, (200, 220), "position", "⌀0.1 (M)", ["A", "B"], leader_to=(70, 30, 12))
    d.gdt(front, (40, 90), "flatness", "0.05", leader_to=(20, 0, 12))
    d.datum(front, (60, 0, 0), "A", direction=(0, -1))
    d.surface_finish(front, (50, 0, 12), 1.6, "machined")
    d.surface_finish(front, (30, 0, 12), "Rz 6.3", "no_removal")
    d.note("BREAK SHARP EDGES", (20, 30), view=top, leader_to=(0, 0, 12))
    cv = d.render()
    assert len(cv.items) > n + 30
    svg = cv.to_svg()
    assert "Ra 1.6" in svg and "Rz 6.3" in svg and "BREAK SHARP EDGES" in svg and ">A<" in svg
    with pytest.raises(DrawingError):
        d.gdt(top, (0, 0), "flatness", "0.1", ["A"])              # form tolerances take no datum
    with pytest.raises(DrawingError):
        d.gdt(top, (0, 0), "perpendicularity", "0.1")             # orientation needs one
    with pytest.raises(ValueError):
        d.gdt(top, (0, 0), "wobbliness", "0.1")
    from drawing.canvas import GDT
    assert len(GDT) == 14


def test_assembly_bom_and_balloons():
    asm = Assembly(studios={"small": _box_studio(10), "big": _box_studio(30)})
    asm.insert("big", fixed=True, id="base")
    asm.insert("small", at=(40, 0, 0), id="s1")
    asm.insert("small", at=(40, 20, 0), id="s2")
    d = Drawing(asm, size="A3", scale=1.0)
    iso = d.view("iso", at=(150, 160))
    bom = d.bom(properties={"big / cube": {"part_number": "P-100", "description": "BASE BLOCK", "material": "6061"}})
    bal = d.balloons(iso)
    rows = d.tables[bom]
    assert [(r["no"], r["quantity"]) for r in rows] == [(1, 1), (2, 2)]
    assert rows[0]["part_number"] == "P-100"
    assert [b["no"] for b in d.tables[bal]] == [1, 2]
    svg = d.to_svg()
    assert "BILL OF MATERIALS" in svg and "BASE BLOCK" in svg
    # a third small cube: quantities update, nothing else to redo
    asm.insert("small", at=(40, 40, 0), id="s3")
    d.update()
    assert d.tables[bom][1]["quantity"] == 3


def test_outputs_and_save_load(tmp_path):
    ps = _plate()
    d = Drawing(ps, "Plate", "A3", title={"number": "P-001", "material": "6061-T6"})
    top = d.view("top", at=(130, 170))
    d.project(top, "right")
    d.section(top, "horizontal", flip=True)
    d.view("iso", at=(320, 120), scale=0.5)
    dim = d.dimension(top, (0, 0, 12), (80, 0, 12), "horizontal", offset=-12)
    d.diameter(top, (40, 20, 12))
    svg, pdf, dxf, js = (d.save(tmp_path / f"d.{e}") for e in ("svg", "pdf", "dxf", "json"))
    assert open(svg).read().startswith("<svg") and "P-001" in open(svg).read()
    raw = open(pdf, "rb").read()
    assert raw.startswith(b"%PDF-1.4") and raw.rstrip().endswith(b"%%EOF") and b"/Helvetica" in raw
    from part_studio import exchange
    got = exchange.read_dxf(dxf)
    assert len(got["entities"]) > 50
    with pytest.raises(Exception) as e:
        d.save(tmp_path / "d.dwg")
    assert "ODA" in str(e.value)
    d2 = Drawing.load(js, ps)
    assert len(d2.views) == 4 and d2.values()[dim] == pytest.approx(80)
    assert d2.to_svg().count("<") == d.to_svg().count("<")


def test_stale_reference_is_reported_not_fatal():
    ps = _plate()
    d = Drawing(ps, size="A3")
    top = d.view("top", at=(130, 170))
    ok = d.dimension(top, (0, 0, 12), (80, 0, 12), "horizontal")
    bad = d.diameter(top, {"face": "face:plate.side.C5"})
    s = Sketch()
    s.rectangle(0, 0, 80, 40)
    tmp = PartStudio()
    tmp.add_sketch("top", s, id="sk")
    ps.update("sk", tmp.get("sk")["params"])          # the holes are gone
    d.update()
    assert [p["id"] for p in d.problems] == [bad]
    assert d.values()[ok] == pytest.approx(80)
    with pytest.raises(DrawingError):
        d.view("sideways")
    with pytest.raises(DrawingError):
        d.dimension("nope", (0, 0, 0), (1, 0, 0))
