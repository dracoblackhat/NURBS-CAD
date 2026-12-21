"""PartScript: language, sandbox, custom features in the Part Studio, bundled examples, MCP server."""
import asyncio
import json
import math
import os
import sys

import pytest

from part_studio import PartStudio, Sketch, StudioError
from part_studio import script as ps
from part_studio.mcp_server import ScriptTools
from part_studio.script.docs import NATIVE, reference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(body, extra="", args=None, params=""):
    """Run statements as the body of a feature; returns (ok, log or error message)."""
    doc = PartStudio()
    doc.add_script(f"feature T {{ {params} body {{ {body} }} }}\n{extra}")
    fid = doc.add("T", dict(args or {}))
    res = doc.regenerate()
    st = res.feature(fid)
    return (True, st["info"]["log"]) if st["status"] == "ok" else (False, st["message"])


def out(body, **kw):
    ok, log = run(body, **kw)
    assert ok, log
    return log


def err(body, **kw):
    ok, msg = run(body, **kw)
    assert not ok, msg
    return msg


def compile_errors(src):
    return [e["message"] for e in ps.diagnose(src)]


# ----------------------------------------------------------------------------- language
def test_units_and_arithmetic():
    assert out('print(2 mm + 1 cm, 1 inch / mm, 90 deg / rad * 2 / PI, (3 + 4) mm * 2);') == ["12 mm 25.4 1 14 mm"]
    assert out('print(sqrt(9 mm * 4 mm), sin(30 deg), atan2(1 mm, 1 mm), 2 ^ 10, 7 % 4);') == ["6 mm 0.5 45 deg 1024 3"]
    assert out('print(10 mm * 5 mm, typeOf(2 mm * 3 mm * 1 mm));')[0].startswith("50 mm^2")
    assert out('var v = vector(1 mm, 2 mm, 2 mm); print(norm(v), v.z, dot(v, [0, 0, 1]), (v + v) / 2 == v);') == \
        ["3 mm 2 mm 2 mm true"]
    assert out('print(cross([1, 0, 0], [0, 1, 0]), normalize([0 mm, 3 mm, 4 mm]));') == ["[0, 0, 1] [0, 0.6, 0.8]"]


def test_unit_errors_are_caught():
    assert "units do not match" in err("var x = 5 mm + 2;")
    assert "units do not match" in err("var b = 5 mm < 30 deg;")
    assert "needs an angle" in err("var x = sin(5 mm);")
    assert "condition must be a bool" in err("if (1) { }")
    assert "use str()" in err('var s = "a" + 1;')
    assert "division by zero" in err("var x = 1 / 0;")


def test_declared_types_are_enforced():
    assert "declared length" in err("length w = 5;")
    assert "is a length; cannot assign angle" in err("length w = 5 mm; w = 30 deg;")
    assert "must be a length" in err("f(3);", extra="function f(length x) returns length { return x; }")
    assert "must return a length" in err("f(3 mm);", extra="function f(length x) returns length { return x / mm; }")
    assert out("int n = 3; n += 1; number r = n / 8; print(n, r, typeOf(r), typeOf(n));") == ["4 0.5 number int"]
    assert "declared int" in err("int n = 2.5;")


def test_control_flow_and_containers():
    body = """
        var total = 0;
        for (var i = 0; i < 10; i += 1) { if (i % 2 == 0) { continue; } if (i > 7) { break; } total += i; }
        var m = { a: 1, "b c": 2 }; m.d = [1, 2, 3]; m["a"] = 5; m.d[1] = 9;
        var names = [];
        for (var key in m) { names = append(names, key); }
        var n = 0; while (true) { n += 1; if (n >= 4) { break; } }
        print(total, m.a, m.d, names, n, size(range(2, 8, 2)), sum([1 mm, 2 mm]), 3 > 2 ? "y" : "n");
        print(has(m, "zz"), isUndefined(m.zz), max([4, 9, 2]), min(3 mm, 1 cm), slice([1, 2, 3, 4], 1, 3), reverse([1, 2]));
    """
    assert out(body) == ["16 5 [1, 9, 3] [a, b c, d] 4 3 3 mm y", "false true 9 3 mm [2, 3] [2, 1]"]


def test_functions_and_recursion():
    extra = "function fact(int n) returns int { if (n <= 1) { return 1; } return n * fact(n - 1); }"
    assert out("print(fact(10));", extra=extra) == ["3628800"]
    assert "nested too deeply" in err("f(1);", extra="function f(int n) returns int { return f(n + 1); }")


def test_feature_parameters():
    params = ('param length w = 10 mm { min: 1 mm, max: 50 mm }; param int n = 2; param angle a = 30 deg; '
              'param enum kind = "a" { options: ["a", "b"] }; param bool on = true; param string label = "x"; '
              'param query target = undefined;')
    assert out("print(w, n, a, kind, on, label, isUndefined(target));", params=params) == ["10 mm 2 30 deg a true x true"]
    got = out("print(w, n, a, kind);", params=params, args={"w": "2 cm + 1 mm", "n": 5, "a": 45, "kind": "b"})
    assert got == ["21 mm 5 45 deg b"]
    assert "above its maximum" in err("", params=params, args={"w": 80})
    assert "must be one of a, b" in err("", params=params, args={"kind": "c"})
    assert "no parameter 'zz'" in err("", params=params, args={"zz": 1})
    assert "is required" in err("", params="param length must;")
    assert "is constant" in " ".join(compile_errors("feature T { param length w = 1 mm; body { w = 2 mm; } }"))


def test_compile_time_checks():
    assert "unknown name 'y'" in compile_errors("feature T { body { var x = y; } }")[0]
    assert "unknown function" in compile_errors("feature T { body { nope(1); } }")[0]
    assert "takes 1 argument" in compile_errors("function f(int a) returns int { return a; } feature T { body { f(1, 2); } }")[0]
    assert "outside a loop" in compile_errors("feature T { body { break; } }")[0]
    assert "already declared" in compile_errors("feature T { body { var a = 1; var a = 2; } }")[0]
    assert "is constant" in compile_errors("feature T { body { const a = 1; a = 2; } }")[0]
    assert "may end without returning" in compile_errors("function f() returns int { } feature T { body { } }")[0]
    assert "needs options" in compile_errors("feature T { param enum k = \"a\"; body { } }")[0]
    assert "defines no feature" in compile_errors("const a = 1;")[0]
    e = ps.diagnose("feature T {\n  body {\n    var x = ;\n  }\n}")[0]
    assert (e["line"], e["column"]) == (3, 13)
    assert "write 'inch'" in compile_errors("feature T { body { var x = 2 in; } }")[0]
    assert "reserved word" in compile_errors("feature T { body { var body = 2; } }")[0]
    assert len(ps.diagnose("feature T { body { a(); b(); var c = d; } }")) == 3      # all findings, not just the first


# ----------------------------------------------------------------------------- sandbox
def test_sandbox_has_no_way_out():
    for name in ("import", "context", "custom", "variable", "open", "eval", "exec", "__import__", "getattr"):
        assert compile_errors(f'feature T {{ body {{ {name}({{ path: "/etc/passwd" }}); }} }}'), name
    assert "cannot read .__class__" in err('var x = "a".__class__;')
    assert "cannot read .__globals__" in err("var x = [1].__globals__;")
    assert compile_errors("feature T { body { var f = print; } }")          # functions are not values


def test_budgets_stop_runaway_scripts():
    assert "budget" in err("while (true) { }")
    assert "too large" in err("var a = [0]; while (true) { a = concat(a, a); }")
    assert "too long" in err('var s = "ab"; while (true) { s = s + s; }')
    assert "too large" in err("var a = range(100000000);")
    assert "nested too deeply" in err("var m = {}; m.self = m; print(m);")              # cyclic data
    deep = "feature T { body { var x = " + "(" * 20000 + "1" + ")" * 20000 + "; } }"
    assert "nested too deeply" in ps.diagnose(deep)[0]["message"]
    with pytest.raises(StudioError, match="nested too deeply"):
        PartStudio().add_script(deep)


def test_failed_script_leaves_model_untouched():
    doc = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 10, 10)
    doc.add("extrude", id="base", profile=doc.add_sketch("top", s), depth=5)
    doc.add_script('feature Bad { body { var s = sketch("top"); s.circle(0 mm, 0 mm, 3 mm); '
                   'extrude({ profile: s, depth: 2 mm }); error("stop ", 3 mm); } }')
    bad = doc.add("Bad")
    s2 = Sketch(); s2.rectangle(20, 0, 30, 10)
    doc.add("extrude", id="after", profile=doc.add_sketch("top", s2), depth=5)
    res = doc.regenerate()
    assert res.feature(bad)["status"] == "error" and "stop 3 mm" in res.feature(bad)["message"]
    assert "line 1" in res.feature(bad)["message"]
    assert res.bodies == ["base", "after"] and res.volume() == pytest.approx(1000)


# ----------------------------------------------------------------------------- Part Studio integration
PLATE = """
feature Plate {
    name: "Plate with holes";
    description: "Rectangular plate with a row of holes";
    param length width = 60 mm { min: 5 mm, label: "Width" };
    param length thickness = 4 mm;
    param int holes = 3 { min: 0, max: 20 };
    param length hole = 5 mm;
    body {
        var s = sketch({ plane: "top", id: "outline" });
        s.rectangle(0 mm, 0 mm, width, 20 mm);
        var e = extrude({ id: "plate", profile: s, depth: thickness });
        if (holes > 0) {
            var h = sketch(str("face:", e.id, ".end"));
            for (var i = 1; i <= holes; i += 1) { h.circle(i * width / (holes + 1), 10 mm, hole / 2); }
            extrude({ profile: h, end: "through_all", flip: true, operation: "remove" });
        }
        fillet({ edges: { type: "edge", parallel: "z", body: e.bodies[0] }, radius: 2 mm });
        setVariable("plateWidth", width);
        print("volume", evVolume(e.bodies), "faces", evCount({ type: "face", surface: "cylinder" }, "face"));
    }
}
"""


def plate_volume(w, t, n, d, r=2.0):
    return (w * 20 - (4 - math.pi) * r * r - n * math.pi * d * d / 4) * t


def test_custom_feature_in_feature_tree():
    doc = PartStudio()
    assert doc.add_script(PLATE) == ["Plate"]
    doc.variable("w", "80 mm")
    fid = doc.add("Plate", width="#w + 1 cm", holes=4)
    res = doc.regenerate()
    assert res.ok, res.errors()
    assert res.volume() == pytest.approx(plate_volume(90, 4, 4, 5), rel=1e-9)
    info = res.feature(fid)["info"]
    assert info["sub_features"][:2] == [f"{fid}_outline", f"{fid}_plate"]
    assert info["log"][0].endswith("faces 8")                               # 4 holes + 4 fillets
    assert f"{fid}_plate.start" in res.face_names(f"{fid}_plate")           # sub-feature faces keep stable names
    # later native features can use what the script made and set
    s = Sketch(); s.circle(5, 5, 1)
    doc.add("extrude", profile=doc.add_sketch(f"face:{fid}_plate.start", s), depth="#plateWidth / 30")
    res = doc.regenerate()
    assert res.ok and len(res.bodies) == 2
    # editing an argument or the upstream variable regenerates the script
    doc.update(fid, {"args": {"width": "#w", "holes": 0}})
    assert doc.regenerate().volume(f"{fid}_plate") == pytest.approx(plate_volume(80, 4, 0, 5), rel=1e-9)
    doc.update(doc.variables_table()[0]["id"], value="50 mm")
    assert doc.regenerate().volume(f"{fid}_plate") == pytest.approx(plate_volume(50, 4, 0, 5), rel=1e-9)


def test_document_round_trip_and_script_edit():
    doc = PartStudio()
    doc.add_script(PLATE, "plate")
    fid = doc.add("Plate", thickness="6 mm")
    v0 = doc.regenerate().volume()
    data = json.loads(json.dumps(doc.to_dict()))
    assert data["scripts"]["plate"] == PLATE and data["features"][0]["type"] == "custom"
    again = PartStudio.from_dict(data)
    assert again.regenerate().volume() == pytest.approx(v0, rel=1e-12)
    # replacing the script changes the result even with a warm cache
    again.add_script(PLATE.replace("20 mm", "30 mm").replace("10 mm", "15 mm"), "plate")
    assert again.regenerate().volume() == pytest.approx((60 * 30 - (4 - math.pi) * 4 - 3 * math.pi * 6.25) * 6, rel=1e-9)
    again.remove_script("plate")
    res = again.regenerate()
    assert "not defined in this document" in res.errors()[fid]


def test_toolbar_and_script_management(tmp_path):
    doc = PartStudio()
    doc.library_dir = str(tmp_path)
    doc.add_script(PLATE)
    bar = doc.toolbar()
    native = {t["type"] for t in bar if t["kind"] == "native"}
    assert {"extrude", "fillet", "loft", "sheet_metal", "frame"} <= native and "custom" not in native
    entry = next(t for t in bar if t["type"] == "Plate")
    assert entry["kind"] == "custom" and entry["label"] == "Plate with holes" and entry["origin"] == "document"
    p = {q["name"]: q for q in entry["params"]}
    assert p["width"] == {"name": "width", "type": "length", "label": "Width", "required": False,
                          "default": "60 mm", "min": "5 mm"}
    assert p["holes"]["default"] == 3 and p["holes"]["max"] == 20
    # bundled generators are offered too and are embedded on first use
    assert {"SpurGear", "LatticeInfill", "AirfoilWing"} <= {t["type"] for t in bar if t.get("origin") == "bundled"}
    doc.add("SpurGear", teeth=12)
    assert "spur_gear" in doc.scripts
    with pytest.raises(StudioError, match="already defined"):
        doc.add_script(PLATE, "other")
    with pytest.raises(StudioError, match="script error: line 1"):
        doc.add_script("feature X { body { oops } }")
    with pytest.raises(StudioError, match="taken by a native feature"):
        doc.add_script("feature extrude { body { } }")
    with pytest.raises(StudioError, match="unknown feature type"):
        doc.add("NoSuchFeature")


def test_sketch_constraints_from_script():
    body = """
        var s = sketch("top");
        var l = s.line(0 mm, 0 mm, 8 mm, 1 mm);
        s.constrain("coincident", l + ".start", "origin");
        s.constrain("horizontal", l);
        s.constrain("length", l, 25 mm);
        var c = s.circle(3 mm, 1 mm, 2 mm);
        s.constrain("coincident", c + ".center", l + ".end");
        s.constrain("diameter", c, 10 mm);
        var info = s.solve();
        var e = extrude({ profile: { sketch: s, entities: [c] }, depth: 2 mm });
        var c0 = evCenter(e.bodies);
        print(info.converged, round(c0.x / mm, 6), round(c0.y / mm, 6) + 0, c0.z, evVolume(e.bodies) / (1 mm) ^ 3);
    """
    log = out(body)[0].split(" ")
    assert log[0] == "true" and float(log[1]) == 25 and float(log[2]) == 0 and log[3:5] == ["1", "mm"]
    assert float(log[5]) == pytest.approx(math.pi * 25 * 2, rel=1e-4)
    assert "already used" in err('var s = sketch("top"); s.circle(0 mm, 0 mm, 1 mm); extrude({ profile: s, depth: 1 mm }); '
                                 's.circle(5 mm, 0 mm, 1 mm);')


def test_reference_example_and_docs_are_in_step():
    text = reference()
    src = "\n".join(line[4:] for line in text.split("## Example\n\n")[1].splitlines())
    assert ps.diagnose(src) == []
    doc = PartStudio()
    doc.add_script(src)
    doc.add("HoleGrid")
    assert doc.regenerate().volume() == pytest.approx((60 * 40 - 12 * math.pi * 6.25) * 4, rel=1e-9)
    from part_studio import FEATURES
    assert set(FEATURES) - {"custom"} == set(NATIVE)                 # every native feature is documented
    for name in ps.native_names():
        assert f"`{name}`" in text
    for name in ps.BUILTINS:
        assert name in text, name


# ----------------------------------------------------------------------------- bundled examples
def test_spur_gear_generator():
    doc = PartStudio()
    doc.add_library_script("spur_gear")
    fid = doc.add("SpurGear", teeth=24, module="2.5 mm", faceWidth="12 mm", bore="10 mm")
    res = doc.regenerate()
    assert res.ok, res.errors()
    r, ra, rf = 30.0, 32.5, 30 - 1.25 * 2.5
    v = res.volume() + math.pi * 25 * 12                              # add the bore back
    assert math.pi * rf ** 2 * 12 < v < math.pi * ra ** 2 * 12
    assert v == pytest.approx(math.pi * r ** 2 * 12, rel=0.03)        # close to the pitch cylinder
    lo, hi = __import__("part_studio").kernel.bbox(res.shape(f"{fid}_gear"))
    assert ra - 0.05 < hi[0] <= ra + 1e-9 and hi[2] == pytest.approx(12)     # tooth tips reach the tip circle
    assert res.variables()["gearPitchDiameter"] == "60 mm"
    # 24-fold symmetry: every tooth has the same flank faces
    assert (len(res.face_names(f"{fid}_gear")) - 3) % 24 == 0
    doc.update(fid, {"args": {"teeth": 24, "module": "2.5 mm", "bore": "70 mm"}})
    assert "bore is too large" in doc.regenerate().errors()[fid]


def test_airfoil_wing_loft():
    doc = PartStudio()
    doc.add_library_script("airfoil_wing")
    fid = doc.add("AirfoilWing", naca="0012", rootChord="200 mm", tipChord="120 mm", span="400 mm", sweep="20 deg")
    res = doc.regenerate()
    assert res.ok, res.errors()
    # NACA 00xx section area = 0.6833 t c^2 (closed trailing edge); chord varies linearly along the span
    want = 0.6833 * 0.12 * 400 * (200 ** 2 + 200 * 120 + 120 ** 2) / 3
    assert res.volume() == pytest.approx(want, rel=0.01)
    k = __import__("part_studio").kernel
    lo, hi = k.bbox(res.shape(f"{fid}_wing"))
    assert hi[2] == pytest.approx(400) and hi[0] == pytest.approx(400 * math.tan(math.radians(20)) + 120, abs=0.05)
    assert hi[1] == pytest.approx(0.06 * 200, rel=0.01) and lo[1] == pytest.approx(-0.06 * 200, rel=0.01)
    # camber lifts the section, twist rotates the tip
    doc.update(fid, {"args": {"naca": "4412", "twist": "5 deg"}})
    res2 = doc.regenerate()
    assert res2.ok, res2.errors()
    assert k.center(res2.shape(f"{fid}_wing"))[1] > 1.0
    doc.update(fid, {"args": {"naca": "24x2"}})
    assert "not a NACA 4-digit code" in doc.regenerate().errors()[fid]


def test_lattice_infill():
    doc = PartStudio()
    doc.add_library_script("lattice_infill")
    fid = doc.add("LatticeInfill", sizeX=45, sizeY=45, sizeZ=45, cell=10, strut=2, strutShape="square")
    res = doc.regenerate()
    assert res.ok, res.errors()
    # 3 x 25 square struts of 2 x 2 x 45, minus the double-counted 2 mm cubes at the 125 nodes
    assert res.volume() == pytest.approx(3 * 25 * 4 * 45 - 2 * 125 * 8, rel=1e-9)
    assert len(res.bodies) == 1
    # fill an existing body and keep a skin
    doc = PartStudio()
    s = Sketch(); s.circle(0, 0, 15)
    doc.add("extrude", id="cyl", profile=doc.add_sketch("top", s), depth=30)
    fid = doc.add("LatticeInfill", target="cyl", cell="8 mm", strut="2 mm", skin="1 mm")
    res = doc.regenerate()
    assert res.ok, res.errors()
    skin = math.pi * (15 ** 2 * 30 - 14 ** 2 * 28)
    assert res.bodies == ["cyl"] and skin * 1.2 < res.volume() < math.pi * 15 ** 2 * 30 * 0.5
    doc.update(fid, {"args": {"target": "cyl", "cell": "1 mm", "strut": "0.5 mm"}})
    assert "too dense" in doc.regenerate().errors()[fid]


def test_shell_without_removed_faces_is_hollow():
    doc = PartStudio()
    s = Sketch(); s.rectangle(0, 0, 20, 20)
    doc.add("extrude", id="box", profile=doc.add_sketch("top", s), depth=20)
    doc.add("shell", thickness=2, scope=["box"])
    assert doc.regenerate().volume() == pytest.approx(20 ** 3 - 16 ** 3)


# ----------------------------------------------------------------------------- MCP server
PEG = ('feature Peg { param length d = 10 mm; param length h = 20 mm; body { var s = sketch("top"); '
       's.circle(0 mm, 0 mm, d / 2); extrude({ profile: s, depth: h }); print("made", d); } }')


def test_mcp_tools(tmp_path):
    t = ScriptTools(library=str(tmp_path / "lib"), workspace=str(tmp_path))
    assert "# PartScript language reference" in t.language_reference()["reference"]
    feats = t.list_features()
    assert {"extrude", "loft"} <= {f["name"] for f in feats["native"]} and "import" not in {f["name"] for f in feats["native"]}
    assert {"SpurGear", "AirfoilWing", "LatticeInfill"} <= {f["type"] for f in feats["custom"]}

    assert t.validate_script(PEG)["features"][0]["params"][0]["default"] == "10 mm"
    bad = t.validate_script(PEG.replace("d / 2", "dd / 2"))
    assert not bad["ok"] and bad["errors"][0]["message"] == "unknown name 'dd'" and bad["errors"][0]["line"] == 1

    r = t.run_script(PEG, args={"d": "12 mm"}, export_step="out/peg.step")
    assert r["ok"] and r["log"] == ["made 12 mm"]
    assert r["bodies"][0]["volume_mm3"] == pytest.approx(math.pi * 36 * 20, rel=1e-6)
    assert r["bodies"][0]["bbox_max_mm"] == [6.0, 6.0, 20.0] and os.path.getsize(r["step_file"]) > 1000
    r = t.run_script(PEG.replace("d / 2", "d + 2"))
    assert not r["ok"] and r["stage"] == "run" and "units do not match" in r["errors"][0]["message"] and r["errors"][0]["line"] == 1
    assert t.run_script("feature A { body { } } feature B { body { } }")["stage"] == "arguments"
    assert "export_error" in t.run_script(PEG, export_step="../outside.step")

    with pytest.raises(Exception, match="script names"):
        t.save_script("../x", PEG)
    assert not t.save_script("broken", "feature X { body { oops(); } }")["ok"]
    assert t.save_script("peg", PEG)["ok"] and os.path.exists(tmp_path / "lib" / "peg.pscript")
    assert "exists" in t.save_script("peg", PEG)["errors"][0]["message"]
    assert t.save_script("peg", PEG.replace("20 mm", "25 mm"), overwrite=True)["ok"]
    assert "already defined" in t.save_script("peg2", PEG)["errors"][0]["message"]
    assert {"name": "peg", "origin": "saved", "features": ["Peg"]} in t.list_scripts()["scripts"]
    assert "25 mm" in t.get_script("peg")["source"] and "SpurGear" in t.get_script("spur_gear")["source"]

    added = t.add_feature_to_studio("models/demo.partstudio.json", "Peg", {"h": 30})
    assert added["ok"] and added["bodies"][0]["volume_mm3"] == pytest.approx(math.pi * 25 * 30, rel=1e-6)
    doc = PartStudio.load(added["studio"])
    assert doc.regenerate().volume() == pytest.approx(math.pi * 25 * 30) and "peg" in doc.scripts
    # a saved script shows up in the toolbar of any document that uses this library
    fresh = PartStudio(); fresh.library_dir = str(tmp_path / "lib")
    assert next(e for e in fresh.toolbar() if e["type"] == "Peg")["origin"] == "saved"
    with pytest.raises(Exception, match="inside the workspace"):
        t.add_feature_to_studio("../escape.json", "Peg")


def test_mcp_server_over_stdio(tmp_path):
    mcp = pytest.importorskip("mcp")

    async def session():
        params = mcp.StdioServerParameters(
            command=sys.executable, args=["-m", "part_studio.mcp_server", "--library", str(tmp_path / "lib"),
                                          "--workspace", str(tmp_path)],
            env={**os.environ, "PYTHONPATH": ROOT})
        async with mcp.stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as s:
                await s.initialize()
                names = [tool.name for tool in (await s.list_tools()).tools]

                async def call(tool, **args):
                    res = await s.call_tool(tool, args)
                    return json.loads(res.content[0].text)
                ref = await call("language_reference")
                ran = await call("run_script", source=PEG, args={"h": "40 mm"}, export_step="peg.step")   # kernel prints here
                saved = await call("save_script", name="peg", source=PEG)
                missing = await call("get_script", name="nope")
                listed = await call("list_scripts")
                return names, ref, ran, saved, missing, listed

    names, ref, ran, saved, missing, listed = asyncio.run(session())
    assert names == list(ScriptTools.TOOLS)
    assert "PartScript" in ref["reference"]
    assert ran["ok"] and ran["bodies"][0]["volume_mm3"] == pytest.approx(math.pi * 25 * 40, rel=1e-6)
    assert os.path.exists(tmp_path / "peg.step")
    assert saved["ok"] and missing == {"ok": False, "error": missing["error"]} and "no script 'nope'" in missing["error"]
    assert "peg" in [x["name"] for x in listed["scripts"]]
