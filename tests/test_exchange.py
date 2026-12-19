"""Data exchange: every native format round-trips, proprietary ones fail with a clear message."""
import math

import pytest

from part_studio import PartStudio, Sketch, exchange as X


def _block():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, 40, 20)
    s.circle(10, 10, 4)
    ps.add("extrude", id="blk", profile=ps.add_sketch("top", s), depth=10)
    return ps.regenerate()


V_EXACT = (40 * 20 - math.pi * 16) * 10


@pytest.mark.parametrize("ext", ["step", "iges", "brep"])
def test_exact_formats_round_trip(tmp_path, ext):
    res = _block()
    path = res.export(tmp_path / f"m.{ext}")
    q = PartStudio()
    q.import_cad(path)
    r = q.regenerate()
    assert r.ok, r.errors()
    assert r.volume() == pytest.approx(V_EXACT, rel=1e-9)


@pytest.mark.parametrize("ext", ["stl", "obj", "glb", "gltf", "3dm"])
def test_mesh_formats_round_trip(tmp_path, ext):
    if ext == "3dm":
        pytest.importorskip("rhino3dm")
    res = _block()
    path = res.export(tmp_path / f"m.{ext}", lin_defl=0.01)
    q = PartStudio()
    q.import_cad(path)
    r = q.regenerate()
    assert r.ok, r.errors()
    assert r.volume() == pytest.approx(V_EXACT, rel=2e-3)      # faceted hole


def test_ascii_stl_reads(tmp_path):
    res = _block()
    path = res.export(tmp_path / "a.stl", binary=False)
    assert open(path).read(5) == "solid"
    assert X.import_file(path)["kind"] in ("mesh", "shape")


def test_dxf_sketch_import_extrudes_exactly(tmp_path):
    p = tmp_path / "p.dxf"
    X.write_dxf(p, [{"type": "line", "x1": 0, "y1": 0, "x2": 30, "y2": 0}, {"type": "line", "x1": 30, "y1": 0, "x2": 30, "y2": 10},
                    {"type": "arc", "cx": 15, "cy": 10, "r": 15, "a1": 0, "a2": 180},
                    {"type": "line", "x1": 0, "y1": 10, "x2": 0, "y2": 0}, {"type": "circle", "cx": 15, "cy": 8, "r": 3}])
    q = PartStudio()
    sk = q.import_dxf(p)
    q.add("extrude", profile=sk, depth=2)
    r = q.regenerate()
    assert r.ok, r.errors()
    assert r.volume() == pytest.approx((300 + math.pi * 225 / 2 - math.pi * 9) * 2, rel=1e-9)


@pytest.mark.parametrize("name,vendor", [("m.sldprt", "SolidWorks"), ("m.x_t", "Parasolid"), ("m.sat", "ACIS"),
                                         ("m.catpart", "CATIA"), ("m.ipt", "Inventor"), ("m.prt", ""), ("m.dwg", "DWG")])
def test_proprietary_formats_say_what_is_needed(tmp_path, name, vendor):
    p = tmp_path / name
    p.write_text("x")
    with pytest.raises(X.ExchangeError) as e:
        X.import_file(p)
    assert vendor in str(e.value) and ("translator" in str(e.value) or "ODA" in str(e.value))


def test_registered_translator_is_used(tmp_path):
    res = _block()
    step = res.export(tmp_path / "real.step")
    calls = []

    def fake(path, tmp):
        calls.append(path)
        return step
    X.register_translator("sldprt", fake, name="test translator")
    try:
        p = tmp_path / "part.sldprt"
        p.write_text("binary")
        q = PartStudio()
        q.import_cad(str(p))
        r = q.regenerate()
        assert r.ok and r.volume() == pytest.approx(V_EXACT, rel=1e-9) and calls
        assert next(f for f in X.formats() if f["extension"] == "sldprt")["import"]
    finally:
        X._TRANSLATORS.pop("sldprt", None)


def test_format_table_lists_everything():
    ext = {f["extension"] for f in X.formats()}
    assert {"step", "iges", "x_t", "sat", "3dm", "sldprt", "catpart", "ipt", "dxf", "dwg", "stl", "glb", "gltf"} <= ext


def test_assembly_exports_glb(tmp_path):
    from part_studio import Assembly
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, 10, 10)
    ps.add("extrude", id="cube", profile=ps.add_sketch("top", s), depth=10)
    asm = Assembly(studios={"p": ps})
    asm.insert("p", fixed=True)
    asm.insert("p", at=(30, 0, 0))
    path = asm.export(tmp_path / "a.glb")
    got = X.import_file(path)
    assert got is not None and (tmp_path / "a.glb").stat().st_size > 500
