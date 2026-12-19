"""propulsion_core.airfoils: section generators, auto-designer and benchmark catalogue."""
import math

import numpy as np
import pytest

from propulsion_core import EngineSpec
from propulsion_core.airfoils import catalogue as C
from propulsion_core.airfoils import design as D
from propulsion_core.airfoils import sections as S

CASES = [("naca65", 30.0, 0.08), ("cda", 35.0, 0.06), ("dca", 20.0, 0.05), ("mca", 12.0, 0.035),
         ("turbine", -95.0, 0.18), ("turbine", 60.0, 0.12), ("naca4", 25.0, 0.10), ("dca", -30.0, 0.06)]


@pytest.mark.parametrize("family,camber,tc", CASES)
def test_section_is_one_simple_closed_loop(family, camber, tc):
    pts, par = S.loop(family, camber, tc)
    assert pts.shape[1] == 2 and len(par) == len(pts) + 1 and np.all(np.isfinite(pts))
    assert np.all(np.diff(par) > 0) and par[0] == 0 and par[-1] == pytest.approx(1.0)
    # same curve parameters for every family and shape: what the blade loft relies on
    assert np.allclose(par, S.loop("dca", 5.0, 0.04)[1])
    d = np.diff(np.vstack([pts, pts[:2]]), axis=0)
    turn = np.angle(np.exp(1j * np.diff(np.arctan2(d[:, 1], d[:, 0]))))
    assert abs(abs(turn.sum()) - 2 * math.pi) < 1e-6           # no self-intersection
    pr = S.properties(family, camber, tc)
    assert pr["tc_max"] == pytest.approx(tc, rel=0.02) and pr["area"] > 0.4 * tc
    assert pr["le_angle"] - pr["te_angle"] == pytest.approx(camber, abs=1e-6)


def test_family_shapes_differ_as_they_should():
    x = {f: S.properties(f, 20.0, 0.06)["x_tmax"] for f in S.FAMILIES}
    assert x["dca"] == pytest.approx(0.5, abs=0.02)
    assert x["naca65"] == pytest.approx(0.40, abs=0.03)
    assert x["cda"] == pytest.approx(S.DEFAULT_PARAMS["cda"]["x_tmax"], abs=0.02)
    assert x["mca"] == pytest.approx(S.DEFAULT_PARAMS["mca"]["x_tmax"], abs=0.03)
    assert x["turbine"] < 0.36 and x["naca4"] == pytest.approx(0.30, abs=0.02)
    # MCA keeps the supersonic front part nearly straight; CDA loads the front
    xm, _, am = S.camber_line("mca", 20.0)
    xd, _, ad = S.camber_line("dca", 20.0)
    xc, _, ac = S.camber_line("cda", 20.0)
    front = lambda x, a: a[0] - np.interp(0.45, x, a)          # noqa: E731
    assert front(xm, am) < 0.6 * front(xd, ad) < front(xc, ac)
    assert S.half_thickness("cda", 0.5, 0.06, dict(x_tmax=0.45)) != S.half_thickness("cda", 0.5, 0.06)


@pytest.mark.parametrize("x_tmax", [0.2, 0.35, 0.5, 0.6])
def test_modified_four_digit_thickness_is_smooth(x_tmax):
    h = 1e-6
    f = lambda x: float(S._modified_four_digit(np.array([x]), 0.1, x_tmax)[0])   # noqa: E731
    assert f(x_tmax) == pytest.approx(0.05, rel=1e-9)
    assert f(x_tmax - h) == pytest.approx(f(x_tmax + h), abs=1e-9)
    assert (f(x_tmax + h) - f(x_tmax - h)) / (2 * h) == pytest.approx(0.0, abs=1e-4)
    c_l = (f(x_tmax - 2 * h) - 2 * f(x_tmax - h) + f(x_tmax)) / h ** 2
    c_r = (f(x_tmax) - 2 * f(x_tmax + h) + f(x_tmax + 2 * h)) / h ** 2
    assert c_l == pytest.approx(c_r, abs=5e-2) and c_l < 0


def test_coordinates_scale_and_turn():
    a = S.coordinates("dca", 0.0, 0.06, chord=1.0, stagger=0.0)
    b = S.coordinates("dca", 0.0, 0.06, chord=50.0, stagger=30.0)
    assert np.ptp(a[:, 0]) == pytest.approx(1.0, rel=0.01) and np.ptp(a[:, 1]) == pytest.approx(0.06, rel=0.02)
    i, j = a[:, 0].argmin(), a[:, 0].argmax()
    v = b[j] - b[i]
    assert np.linalg.norm(v) == pytest.approx(50.0, rel=0.01)
    assert abs(math.degrees(math.atan2(v[1], v[0]))) == pytest.approx(30.0, abs=0.5)
    with pytest.raises((KeyError, ValueError)):
        S.loop("clark-y", 10.0, 0.1)


def test_selection_rules():
    r = D.RULES
    assert D.select_family(0.5) == "naca65"
    assert D.select_family(0.5, diffusion_factor=r.df_cda + 0.02) == "cda"
    assert D.select_family(0.85) == "cda"
    assert D.select_family(1.05) == "dca"
    assert D.select_family(1.35) == "mca"
    assert D.select_family(0.5, turbine=True) == D.select_family(1.3, turbine=True) == "turbine"
    custom = D.SelectionRules(naca65_max=0.4)
    assert D.select_family(0.5, rules=custom) == "cda"
    # thinner with Mach number and towards the tip
    assert D.thickness_ratio(1.3, 1.0, False, True) < D.thickness_ratio(0.6, 1.0, False, True)
    assert D.thickness_ratio(0.6, 1.0, False, True) < D.thickness_ratio(0.6, 0.0, False, True)
    assert D.thickness_ratio(0.6, 0.5, True, True) > D.thickness_ratio(0.6, 0.5, False, True)


def test_carter_deviation_and_section_for():
    # Carter: delta = m * camber / sqrt(solidity), m = 0.23 (2a/c)^2 + outlet / 500
    m = 0.23 + 20 / 500
    assert D.carter_deviation(30.0, 1.0, 20.0) == pytest.approx(m * 30 / (1 - m), rel=1e-6)
    assert D.carter_deviation(30.0, 2.0, 20.0) < D.carter_deviation(30.0, 1.0, 20.0)
    s = D.section_for(50.0, 30.0, 0.6, 1.2, 0.5, False, True)
    assert s["family"] == "naca65" and s["turning"] == pytest.approx(20.0)
    assert s["metal_in"] == pytest.approx(50.0 - s["incidence"])
    assert s["metal_out"] == pytest.approx(30.0 - s["deviation"])           # blade over-turns by the deviation
    assert s["camber"] == pytest.approx(s["metal_in"] - s["metal_out"]) and s["camber"] > s["turning"]
    # Lieblein diffusion factor with constant axial velocity
    c1, c2 = math.cos(math.radians(50)), math.cos(math.radians(30))
    df = 1 - c1 / c2 + (math.tan(math.radians(50)) - math.tan(math.radians(30))) * c1 / (2 * 1.2)
    assert s["diffusion_factor"] == pytest.approx(df, rel=1e-6) and s["de_haller"] == pytest.approx(c1 / c2, rel=1e-6)
    t = D.section_for(20.0, -65.0, 0.5, 1.4, 0.5, True, True)
    assert t["family"] == "turbine" and "zweifel" in t and t["camber"] > 60
    forced = D.section_for(50.0, 30.0, 0.6, 1.2, 0.5, False, True, family="dca")
    assert forced["family"] == "dca" and forced["metal_in"] == pytest.approx(s["metal_in"])


@pytest.fixture(scope="module")
def adaptive():
    return EngineSpec.preset("adaptive_supersonic").design()["geometry"]


def test_engine_rows_get_sections_matched_to_mach(adaptive):
    g = adaptive
    summary = {r["row"]: r for r in g["airfoils"]["rows"]}
    assert set(summary) == {r["name"] for r in g["rows"]}
    order = ["naca65", "cda", "dca", "mca"]
    for row in g["rows"]:
        secs = row["sections"]
        assert len(secs) == 5 and [s["r"] for s in secs] == sorted(s["r"] for s in secs)
        for s in secs:
            turbine = row["component"] in ("hpt", "lpt")
            assert s["family"] == D.select_family(s["mach"], s.get("diffusion_factor", 0.0), turbine)
            assert 0.02 < s["tc"] < 0.3 and abs(s["stagger"]) < 75
        if row["component"] in ("hpt", "lpt"):
            assert {s["family"] for s in secs} == {"turbine"}
            assert all(abs(s["camber"]) > 40 for s in secs)
        else:
            assert all(s["family"] in order for s in secs)
        # one sense of camber along the span; rotors of a compressor and of a turbine curve opposite ways
        sign = {np.sign(s["camber"]) for s in secs}
        assert len(sign) == 1
    first = next(r for r in g["rows"] if r["name"] == "adaptive_fan_rotor_1")
    fam = [s["family"] for s in first["sections"]]
    assert [order.index(f) for f in fam] == sorted(order.index(f) for f in fam)   # hub subsonic -> tip supersonic
    assert first["sections"][-1]["mach"] > 1.2 and fam[-1] == "mca"
    sgn = lambda n: np.sign(next(r for r in g["rows"] if r["name"] == n)["sections"][2]["camber"])   # noqa: E731
    assert sgn("fan_rotor_1") == -sgn("fan_stator_1") == -sgn("hpt_rotor_1") == sgn("hpt_stator_1")


def test_loading_warnings():
    rows = [dict(row="a", component="hpc", kind="rotor", diffusion_factor_max=0.70, de_haller_min=0.6),
            dict(row="b", component="hpc", kind="rotor", diffusion_factor_max=0.40, de_haller_min=0.8)]
    w = D.loading_warnings(rows)
    assert len(w) >= 1 and all("a" in m for m in w)
    assert D.loading_warnings(rows[1:]) == []


def test_catalogue_entries_carry_sources_and_flags():
    ids = {e["id"] for e in C.list_entries()}
    assert {"nasa_rotor_37", "nasa_stage_35", "nasa_rotor_67", "ge_e3_fan", "ge_e3_hpc", "ge_e3_hpt",
            "ge_e3_lpt", "vki_ls89", "t106a"} <= ids
    for i in ids:
        e = C.to_dict(C.get(i))
        assert e["references"] and e["design"]
        for k, d in e["design"].items():
            assert d["source"], f"{i}.{k} has no source"
            assert isinstance(d["checked"], bool)
        assert set(e["unchecked"]) == {k for k, d in e["design"].items() if not d["checked"]}
    r37 = C.to_dict(C.get("nasa_rotor_37"))["design"]
    assert r37["blades"]["value"] == 36 and r37["blades"]["checked"]
    assert C.to_dict(C.get("nasa_rotor_67"))["design"]["blades"]["value"] == 22
    ls = C.to_dict(C.get("vki_ls89"))["design"]
    assert ls["chord"]["value"] == pytest.approx(67.647) and ls["pitch"]["value"] == pytest.approx(57.5)
    with pytest.raises(KeyError):
        C.get("rotor_99")


@pytest.mark.parametrize("entry,key,tol", [("nasa_rotor_37", "tip_relative_mach", 0.06), ("nasa_rotor_67", "tip_relative_mach", 0.06)])
def test_rotor_reconstruction_matches_published_tip_mach(entry, key, tol):
    r = C.reconstruct(entry)
    assert r["reconstructed"] and r["assumptions"] and len(r["sections"]) == 5
    want = C.get(entry).design[key].value
    assert r["sections"][-1]["mach"] == pytest.approx(want, abs=tol)
    assert r["sections"][-1]["family"] == "mca"
    for s in r["sections"]:
        xy = np.asarray(s["coordinates"])
        assert xy.ndim == 2 and np.all(np.isfinite(xy))


@pytest.mark.parametrize("entry", ["vki_ls89", "t106a"])
def test_cascade_reconstruction(entry):
    r = C.reconstruct(entry)
    s = r["sections"][0]
    assert r["reconstructed"] and s["family"] == "turbine" and abs(s["camber"]) > 60
    assert s["chord"] == pytest.approx(C.get(entry).design["chord"].value)


def test_published_coordinates_can_be_loaded_and_compared(tmp_path):
    spec = dict(family="dca", camber=20.0, tc=0.06)
    xy = S.coordinates(**spec, chord=80.0, stagger=25.0, n=41)
    f = tmp_path / "blade.dat"
    f.write_text("MEASURED SECTION\n" + "\n".join(f"{a:.6f}, {b:.6f}" for a, b in xy))
    back = C.load_coordinates(f)
    assert back.shape == xy.shape
    same = C.compare_to_coordinates(spec, back)
    other = C.compare_to_coordinates(dict(family="dca", camber=45.0, tc=0.10), back)
    assert same["max"] < 5e-3 and other["rms"] > 5 * same["rms"] and same["points"] == len(xy)
    (tmp_path / "bad.dat").write_text("nothing here\n1 2\n")
    with pytest.raises(ValueError):
        C.load_coordinates(tmp_path / "bad.dat")


# ----------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from propulsion_core import api
    api._CACHE = tmp_path_factory.mktemp("cache")
    return TestClient(api.create_app())


def test_airfoil_endpoints(client):
    fam = client.get("/api/propulsion/airfoils/families").json()
    assert [f["id"] for f in fam["families"]] == list(S.FAMILIES) and fam["rules"]["naca65_max"] == D.RULES.naca65_max
    r = client.post("/api/propulsion/airfoils/section", json=dict(family="cda", camber=30, tc=0.06, chord=40, stagger=20))
    assert r.status_code == 200
    out = r.json()
    assert len(out["coordinates"]) > 50 and out["properties"]["tc_max"] == pytest.approx(0.06, rel=0.02)
    assert client.post("/api/propulsion/airfoils/section", json=dict(family="dca", params=dict(x_tmax=0.3))).status_code == 422
    assert client.post("/api/propulsion/airfoils/section", json=dict(family="s809")).status_code == 422
    s = client.post("/api/propulsion/airfoils/select", json=dict(flow_in=62, flow_out=50, mach=1.4, solidity=1.3, span=1.0)).json()
    assert s["family"] == "mca" and len(s["coordinates"]) > 50
    cat = client.get("/api/propulsion/airfoils/catalogue").json()["entries"]
    assert len(cat) >= 9
    e = client.get("/api/propulsion/airfoils/catalogue/nasa_rotor_37").json()
    assert e["reconstruction"]["reconstructed"] and "recipe" not in e and e["unchecked"]
    assert client.get("/api/propulsion/airfoils/catalogue/ge_e3_hpc?reconstruct=false").json()["reconstruction"] is None
    assert client.get("/api/propulsion/airfoils/catalogue/nope").status_code == 404


def test_solve_returns_blade_sections(client):
    spec = client.get("/api/propulsion/presets").json()["presets"]["supersonic_dash"]["spec"]
    out = client.post("/api/propulsion/solve", json=spec).json()
    af = out["airfoils"]
    assert {r["row"] for r in af["rows"]} == set(af["sections"])
    assert all(len(v) == 5 for v in af["sections"].values()) and isinstance(af["warnings"], list)


# ----------------------------------------------------------------------- CAD
def test_cad_uses_the_designed_sections(adaptive):
    cq = pytest.importorskip("cadquery")  # noqa: F841
    from propulsion_core import cad_ocp as cad
    row = next(r for r in adaptive["rows"] if r["name"] == "adaptive_fan_rotor_1")
    auto = cad.row_sections(row)
    assert [s["family"] for s in auto] == [s["family"] for s in row["sections"]]
    forced = cad.row_sections(row, "dca")
    assert {s["family"] for s in forced} == {"dca"}
    for a, f, s in zip(auto, forced, row["sections"]):                 # forcing a family keeps the metal inlet angle
        le_a = a["stagger"] + S.edge_angles(a["family"], a["camber"], a["params"])[0]
        le_f = f["stagger"] + S.edge_angles("dca", f["camber"])[0]
        assert le_f == pytest.approx(le_a, abs=1e-6)
    blade = cad._blade(row)                                             # mixed families in one loft
    assert blade.isValid() and len(blade.Solids()) == 1 and blade.Volume() > 0
    g = EngineSpec.preset("subsonic_cruise").model_copy(update=dict(blisk_stages=[])).design()["geometry"]
    parts = cad.build_parts(g, "faces")
    assert all(r["watertight"] for r in cad.check_parts(parts))
    fams = set().union(*[set(p.meta.get("families", [])) for p in parts])
    assert "turbine" in fams and fams <= set(S.FAMILIES)


@pytest.mark.parametrize("preset", ["adaptive_supersonic", "subsonic_cruise", "high_altitude_uav"])
def test_blades_with_a_family_change_along_the_span_build(preset):
    pytest.importorskip("cadquery")
    from propulsion_core import cad_ocp as cad
    g = EngineSpec.preset(preset).design()["geometry"]
    mixed = [r for r in g["rows"] if len({s["family"] for s in r["sections"]}) > 1]
    assert mixed
    for row in mixed:
        secs = cad.row_sections(row)
        # the stations either side of a change are blended, the others are pure
        for i, q in enumerate(secs):
            near = [secs[j]["family"] for j in (i - 1, i + 1) if 0 <= j < len(secs)]
            assert bool(q["mix"]) == any(f != q["family"] for f in near)
            assert sum(w for _, _, w in q["mix"]) <= 0.5
        blade = cad._blade(row)                      # loft and trim to the annulus
        assert blade.isValid() and blade.Volume() > 0, row["name"]
