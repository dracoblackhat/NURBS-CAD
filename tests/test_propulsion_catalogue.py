"""Airfoils spec section 1: rig and cascade catalogue (propulsion_core/airfoils/catalogue.py, data/*.json)."""
import json
import math

import numpy as np
import pytest

from propulsion_core import EngineSpec
from propulsion_core.airfoils import catalogue as C

ROTORS = ["nasa_rotor_35", "nasa_rotor_36", "nasa_rotor_37", "nasa_rotor_38"]
TABLES = [(r, "rotor") for r in ROTORS + ["nasa_rotor_67"]] + [(f"nasa_stage_{k}", "stator") for k in (35, 36, 37, 38)]
STAGES = ["nasa_stage_35", "nasa_stage_36", "nasa_stage_37", "nasa_stage_38"]


def test_every_data_file_validates_and_is_registered():
    files = sorted(C.DATA.glob("*.json"))
    assert len(files) >= 16
    for f in files:
        e = C.load_entry(f)
        assert e.id == f.stem and C.get(e.id).name == e.name and e.references
        json.dumps(C.to_dict(e))                                   # plain JSON all the way down
    ids = set(C.CATALOGUE)
    assert set(ROTORS + STAGES) | {"nasa_rotor_67", "vki_ls89", "t106a", "t106c", "ge_e3_hpc", "ge_e3_hpt", "ge_e3_lpt"} <= ids


def test_user_entries_load_from_a_folder(tmp_path):
    d = C.to_dict(C.get("nasa_rotor_35"))
    d.pop("unchecked")
    d.update(id="my_rotor", name="My rotor")
    (tmp_path / "my_rotor.json").write_text(json.dumps(d))
    try:
        assert C.load_catalogue(tmp_path) == ["my_rotor"]
        assert C.check_table("my_rotor")["ok"]
    finally:
        C.CATALOGUE.pop("my_rotor", None)
    bad = dict(d, kind="propeller")
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        C.load_entry(tmp_path / "bad.json")


@pytest.mark.parametrize("entry", ROTORS)
def test_rotor_tables_are_complete_and_self_consistent(entry):
    t = C.blade_table(entry)
    assert t.provenance == "published" and len(t.stations) == 11 and "NASA TP-" in t.source
    assert t.blades == C.get(entry).design["blades"].value
    a = C.table_stations(entry)
    assert np.all(np.diff(a["span"]) > 0) and a["span"][0] == 0 and a["span"][-1] == 1
    for k in ("r_in", "r_out", "chord", "stagger", "kappa_in", "kappa_out", "camber", "tc", "solidity", "le_radius", "te_radius"):
        assert np.isfinite(a[k]).all(), k
    assert np.all(np.diff(a["r_in"]) > 0) and a["r_over_rtip"].max() < 1.0
    # design facts of these stages: hub/tip 0.70, tip solidity 1.3, thin transonic tips, twist closing towards the tip
    assert a["r_in"][0] / a["r_in"][-1] == pytest.approx(0.70, abs=0.01)
    assert a["solidity"][-1] == pytest.approx(1.29, abs=0.01)
    assert a["tc"][-1] == pytest.approx(0.0313 if "35" in entry or "37" in entry else 0.0354, abs=0.001)
    assert np.all(np.diff(a["stagger"]) > 0) and np.all(np.diff(a["camber"]) < 0.5)
    ar = (a["r"][-1] - a["r"][0]) / a["chord"].mean()
    assert ar == pytest.approx(C.get(entry).design["aspect_ratio"].value, abs=0.05)
    u_tip = C.get(entry).design["speed"].value * math.pi / 30 * a["r_in"][-1]
    assert u_tip == pytest.approx(C.get(entry).design["tip_speed"].value, rel=0.01)


@pytest.mark.parametrize("entry,row", TABLES)
def test_published_tables_pass_their_cross_checks(entry, row):
    c = C.check_table(entry, row)
    assert c["provenance"] == "published" and c["ok"] and not c["missing"], c["issues"]
    assert c["camber_residual_deg"] < 0.02 and c["solidity_residual"] < 0.001 and c["checked_cells"] == 2 * c["stations"]
    a = C.table_stations(entry, row)
    assert a["filled"] == {} and a["derived"] == {}                      # nothing had to be completed


def test_cross_checks_catch_a_wrong_cell():
    t = C.blade_table("nasa_rotor_35")
    keep = t.stations[3].chord, t.stations[6].camber
    try:
        t.stations[3].chord, t.stations[6].camber = keep[0] - 0.1, keep[1] - 0.8
        issues = C.check_table("nasa_rotor_35")["issues"]
        assert len(issues) == 2 and any("solidity" in m for m in issues) and any("camber" in m and "70 %" in m for m in issues)
    finally:
        t.stations[3].chord, t.stations[6].camber = keep
    assert C.check_table("nasa_rotor_35")["ok"]


@pytest.fixture
def gappy():
    """A copy of Rotor 37 with cells removed, as a table read from a poor scan would be."""
    d = C.to_dict(C.get("nasa_stage_37"))
    d.pop("unchecked")
    d.update(id="gappy", name="gappy")
    rot = C.to_dict(C.get("nasa_rotor_37"))["rows"]["rotor"]
    rot["provenance"] = "published_ocr"
    st = rot["stations"]                                              # tip first
    for i in (0, 10):
        st[i]["r_in"] = st[i]["r_out"] = None
    st[10]["chord"] = st[10]["stagger"] = st[10]["camber"] = None
    d["rows"]["rotor"] = rot
    sta = d["rows"]["stator"]
    for q in sta["stations"]:
        q["chord"] = q["stagger"] = q["solidity"] = q["camber"] = None
    sta["stations"][10]["kappa_out"] = None
    C.register(C.Entry.model_validate(d))
    yield "gappy"
    C.CATALOGUE.pop("gappy", None)


def test_missing_cells_are_filled_and_reported(gappy):
    a = C.table_stations(gappy)
    full = C.table_stations("nasa_rotor_37")
    assert a["filled"]["r_in"] == [0, 10] and a["filled"]["stagger"] == [0] and a["derived"]["chord"] == [0] and a["derived"]["camber"] == [0]
    raw = C.table_stations(gappy, fill=False)
    assert np.isnan(raw["r_in"][[0, 10]]).all() and np.isfinite(raw["r_in"][1:10]).all()
    # the fills land close to the printed values
    assert a["r_in"] == pytest.approx(full["r_in"], abs=1.5e-3) and a["chord"][0] == pytest.approx(full["chord"][0], rel=0.01)
    assert a["stagger"][0] == pytest.approx(full["stagger"][0], abs=0.5) and a["camber"][0] == pytest.approx(full["camber"][0])
    assert C.check_table(gappy)["missing"]["r_in"] == 2
    s = C.table_stations(gappy, "stator")
    ref = C.table_stations("nasa_stage_37", "stator")
    assert len(s["derived"]["chord"]) == 11 and len(s["derived"]["stagger"]) == 10 and s["filled"]["stagger"] == [0] and s["derived"]["kappa_out"] == [0]
    assert np.isfinite(s["kappa_out"]).all() and np.isfinite(s["stagger"]).all()
    height = s["r"][-1] - s["r"][0]
    assert height / s["chord"][0] == pytest.approx(1.26, abs=0.02)          # from the stator aspect ratio
    assert s["chord"].mean() == pytest.approx(ref["chord"].mean(), rel=0.08)
    assert np.abs(s["stagger"] - ref["stagger"]).max() < 2.0              # chord angle of a circular arc


def test_rotor_67_table():
    a = C.table_stations("nasa_rotor_67")
    assert len(a["span"]) == 13 and a["blades"] == 22
    assert a["r_in"][0] / a["r_in"][-1] == pytest.approx(0.375, abs=0.001)          # inlet hub/tip ratio of the report
    assert a["kappa_out"][0] == pytest.approx(-21.38) and a["camber"][0] == pytest.approx(60.74)   # hub turns past axial
    assert (a["r"][-1] - a["r"][0]) / a["chord"].mean() == pytest.approx(1.56, abs=0.06)
    m = C.meanline_rotor("nasa_rotor_67")
    assert m["tip_relative_mach"] == pytest.approx(1.38, abs=0.04) and m["pressure_ratio"] == pytest.approx(1.629, rel=0.06)


@pytest.mark.parametrize("stage", STAGES)
def test_stage_is_rotor_plus_stator(stage):
    e = C.get(stage)
    assert set(e.rows) == {"rotor", "stator"}
    rotor = stage.replace("stage", "rotor")
    assert C.blade_table(stage, "rotor") is C.blade_table(rotor)
    st = C.blade_table(stage, "stator")
    assert st.blades == e.design["stator_vanes"].value and len(st.stations) == 11
    with pytest.raises(KeyError):
        C.blade_table(rotor, "stator")


def test_sections_from_table_follow_the_published_angles():
    r = C.table_sections("nasa_rotor_38")
    assert r["basis"] == "published_table" and len(r["sections"]) == 11
    tip, hub = r["sections"][-1], r["sections"][0]
    assert tip["stagger"] == pytest.approx(62.82) and tip["camber"] == pytest.approx(62.69 - 55.39)
    assert tip["params"]["front_camber"] < 0 < hub["params"]["front_camber"]      # negative front camber at the tip
    xy = np.asarray(tip["coordinates"])
    i, j = np.unravel_index(np.argmax(np.linalg.norm(xy[:, None] - xy[None], axis=2)), (len(xy),) * 2)
    assert np.linalg.norm(xy[i] - xy[j]) == pytest.approx(tip["chord"], rel=0.01)
    five = C.table_sections("nasa_rotor_38", spans=[0, 0.25, 0.5, 0.75, 1.0], with_coordinates=False)["sections"]
    assert [q["span"] for q in five] == [0, 0.25, 0.5, 0.75, 1.0] and "coordinates" not in five[0]
    assert len(C.table_sections("nasa_rotor_67", with_coordinates=False)["sections"]) == 13


def test_rotor_37_design_elements_and_meanline():
    el = C.blade_table("nasa_rotor_37").design_elements["stations"]
    assert len(el) == 11 and el[0]["rel_mach_in"] == pytest.approx(1.493) and el[-1]["deviation"] == pytest.approx(14.2)
    m = C.meanline_rotor("nasa_rotor_37")
    assert m["deviation_source"] == "design table" and not m["inlet_choked"]
    assert m["tip_relative_mach"] == pytest.approx(1.493, abs=0.02)
    # incidence at design flow agrees with the design table (4.8 deg tip, 7.5 deg hub)
    assert m["incidence"][-1] == pytest.approx(4.8, abs=0.5) and m["incidence"][0] == pytest.approx(7.5, abs=0.7)
    assert m["pressure_ratio"] == pytest.approx(2.106, rel=0.08)             # a 1D estimate, about 6 % high
    lo = C.meanline_rotor("nasa_rotor_37", speed_rpm=0.9 * 17188.7, mass_flow=18.0)
    assert lo["pressure_ratio"] < m["pressure_ratio"]


def test_surrogate_schema_and_benchmark(tmp_path):
    s = C.surrogate_schema("nasa_rotor_37")
    assert [q["name"] for q in s["input_scalars"]] == ["Omega", "P"]
    assert [q["name"] for q in s["output_scalars"]] == ["Massflow", "Compression_ratio", "Efficiency"]
    assert {f["name"] for f in s["fields"]} == {"Density", "Pressure", "Temperature"} and s["licence"] == "CC-BY-SA-4.0"
    with pytest.raises(ValueError):
        C.surrogate_schema("nasa_rotor_35")
    f = tmp_path / "samples.csv"
    f.write_text("Omega,P,Massflow,Compression_ratio,Efficiency\n1800,101325,20.2,2.10,0.87\n1700,101325,19.0,1.90,0.88\n")
    samples = C.load_surrogate_samples(f)
    assert len(samples) == 2 and samples[0].outputs["Compression_ratio"] == 2.10
    with pytest.raises(ValueError):
        C.surrogate_sample(dict(Omega=1800.0, Massflow=20.0))
    with pytest.raises(ValueError):
        C.surrogate_sample(dict(inputs=dict(Omega=1.0, P=1.0), outputs=dict(Massflow=1.0, Compression_ratio=1.0, Efficiency=1.0),
                                checkpoints=dict(Vorticity=[1.0])))

    def predict(x):
        m = C.meanline_rotor("nasa_rotor_37", speed_rpm=x["Omega"] * 30 / math.pi, mass_flow=20.2 if x["Omega"] > 1750 else 19.0, p0=x["P"])
        return dict(pressure_ratio=m["pressure_ratio"], adiabatic_efficiency=m["adiabatic_efficiency"])
    b = C.benchmark_surrogate(samples, predict)
    assert b["samples"] == 2 and set(b["summary"]) == {"pressure_ratio", "adiabatic_efficiency"}
    assert b["summary"]["pressure_ratio"]["mean_abs_relative_error"] < 0.15
    assert b["rows"][0]["pressure_ratio"]["reference"] == 2.10


def test_cascades_have_envelopes_and_take_measured_coordinates(tmp_path):
    for k, sc in (("vki_ls89", 0.850), ("t106a", 0.799), ("t106c", 0.95)):
        e = C.get(k)
        assert e.cascade.pitch_to_chord == pytest.approx(sc, abs=0.002)
        assert e.design["pitch"].value / e.design["chord"].value == pytest.approx(sc, abs=0.002)
        lo, hi = e.cascade.envelope["exit_mach_isentropic"]
        assert 0.3 < lo <= hi < 1.2 and e.cascade.envelope["exit_reynolds"][0] > 1e4
        p = C.cascade_profile(k)
        assert p["provenance"] == "reconstructed" and p["points"] > 300          # stand-in, clearly labelled
    assert C.get("t106c").design["exit_mach"].value == 0.65 and C.get("t106c").design["pitch"].value == 88.36
    # a measured table replaces the stand-in
    xy = np.asarray(C.cascade_profile("t106c")["coordinates"]) * 1.0
    f = tmp_path / "t106.dat"
    f.write_text("T106 measured\n" + "\n".join(f"{a} {b}" for a, b in xy[::4]))
    try:
        p = C.attach_coordinates("t106c", f, source="test file")
        assert p["provenance"] == "user" and p["points"] == len(xy[::4]) and p["stand_in_difference"]["max"] < 0.03
        saved = C.save_entry("t106c", tmp_path / "mine")
        assert C.load_entry(saved).cascade.coordinates.provenance == "user"
    finally:
        C.get("t106c").cascade.coordinates = C.Coordinates(note="reset")
    with pytest.raises(ValueError):
        C.attach_coordinates("nasa_rotor_37", f)


def test_e3_flowpath_presets_apply_to_an_engine():
    assert C.flowpath_preset("ge_e3_hpc") == dict(hpc_stages=10)
    upd = {}
    for k in ("ge_e3_fan", "ge_e3_hpc", "ge_e3_hpt", "ge_e3_lpt"):
        upd.update(C.flowpath_preset(k))
    spec = EngineSpec(**{**EngineSpec.preset("subsonic_cruise").model_dump(), **upd})
    g = spec.design()["geometry"]
    n = lambda c: sum(r["component"] == c and r["kind"] == "rotor" for r in g["rows"])      # noqa: E731
    assert (n("hpc"), n("hpt"), n("lpt")) == (10, 2, 5)
    assert C.get("ge_e3_hpc").flowpath.blade_counts is None           # not transcribed, and said so
    with pytest.raises(ValueError):
        C.flowpath_preset("vki_ls89")


@pytest.fixture(scope="module")
def engine():
    return EngineSpec.preset("supersonic_dash").model_copy(update=dict(blisk_stages=[])).design()["geometry"]


@pytest.mark.parametrize("fit", ["axial_chord", "aspect_ratio"])
def test_instantiate_stage_scales_and_keeps_similarity(engine, fit):
    before = json.dumps(engine["rows"][0]["sections"], default=float)
    r = C.instantiate_catalogue_stage("nasa_stage_37", engine, "fan_1", fit=fit)
    assert json.dumps(engine["rows"][0]["sections"], default=float) == before          # the input is not changed
    assert r["part"] == "stage" and set(r["rows"]) == {"rotor", "stator"}
    g2 = r["geometry"]
    rot = next(x for x in g2["rows"] if x["name"] == "fan_rotor_1")
    old = next(x for x in engine["rows"] if x["name"] == "fan_rotor_1")
    sim = r["similarity"]["rotor"]
    assert rot["catalogue"] == "nasa_stage_37" and rot["r_hub"] == old["r_hub"] and rot["r_tip"] == old["r_tip"]
    # non-dimensional shape kept: angles, t/c, shape parameters, solidity
    cat = C.table_sections("nasa_stage_37", "rotor", [q["span"] for q in rot["sections"]], with_coordinates=False)["sections"]
    for q, c in zip(rot["sections"], cat):
        assert q["family"] == "mca" and q["stagger"] == pytest.approx(c["stagger"]) and q["camber"] == pytest.approx(c["camber"])
        assert q["tc"] == pytest.approx(c["tc"]) and q["params"] == c["params"] and q["metal_in"] == pytest.approx(c["kappa_in"])
        assert q["incidence"] == pytest.approx(q["flow_in"] - c["kappa_in"])
    assert sim["solidity_mid"] == pytest.approx(sim["solidity_mid_catalogue"], rel=0.04)       # blade count is an integer
    assert rot["count"] == sim["blades"] and sim["scale"] > 1.5
    mid_old = old["x0"] + 0.5 * old["cax"]
    assert rot["x0"] + 0.5 * rot["cax"] == pytest.approx(mid_old)
    if fit == "axial_chord":
        assert rot["cax"] == pytest.approx(old["cax"])
    else:
        assert sim["aspect_ratio"] == pytest.approx(sim["aspect_ratio_catalogue"], rel=1e-6)
        assert any("outgrows" in w for w in r["warnings"])
    # stators mirror into the engine's angle frame
    sta = next(x for x in g2["rows"] if x["name"] == "fan_stator_1")
    assert all(q["camber"] < 0 and q["stagger"] < 0 for q in sta["sections"])
    assert any("hub/tip ratio" in w for w in r["warnings"]) and any("Mach" in w for w in r["warnings"])
    assert g2["airfoils"]["catalogue"] == {"fan_rotor_1": "nasa_stage_37", "fan_stator_1": "nasa_stage_37"}


def test_instantiate_targets_and_errors(engine):
    r = C.instantiate_catalogue_stage("nasa_rotor_38", engine, "hpc_rotor_2")
    assert list(r["rows"]) == ["rotor"] and r["rows"]["rotor"]["name"] == "hpc_rotor_2"
    r = C.instantiate_catalogue_stage("nasa_stage_35", engine, "hpc_1", part="stator")
    assert r["rows"]["stator"]["name"] == "hpc_stator_1" and r["similarity"]["stator"]["derived"] == {}
    r67 = C.instantiate_catalogue_stage("nasa_rotor_67", engine, "fan_1")
    assert r67["similarity"]["rotor"]["basis"] == "published_table" and r67["similarity"]["rotor"]["blades_catalogue"] == 22
    with pytest.raises(KeyError):
        C.instantiate_catalogue_stage("nasa_stage_37", engine, "hpc_42")
    with pytest.raises(ValueError):
        C.instantiate_catalogue_stage("ge_e3_hpc", engine, "hpc_1")
    with pytest.raises(ValueError):
        C.instantiate_catalogue_stage("nasa_rotor_35", engine, "fan_1", part="stator")
    with pytest.raises(ValueError):
        C.instantiate_catalogue_stage("nasa_rotor_35", engine, "fan_1", fit="volume")


def test_instantiated_stage_builds_as_cad(engine):
    pytest.importorskip("cadquery")
    from propulsion_core import cad_ocp as cad
    r = C.instantiate_catalogue_stage("nasa_stage_37", engine, "fan_1")
    for row in r["rows"].values():
        b = cad._blade(row)
        assert b.isValid() and len(b.Solids()) == 1 and b.Volume() > 0
    parts = cad.build_parts(r["geometry"], "faces")
    rep = {c["name"]: c for c in cad.check_parts(parts)}
    assert all(c["watertight"] for c in rep.values())
    fan = next(p for p in parts if p.name.startswith("fan_rotor_1") or p.name == "fan_blisk_1")
    assert fan.count == r["rows"]["rotor"]["count"] and set(fan.meta["families"]) == {"mca"}


# ----------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from propulsion_core import api
    api._CACHE = tmp_path_factory.mktemp("cache")
    return TestClient(api.create_app())


def test_catalogue_endpoints(client):
    lst = client.get("/api/propulsion/airfoils/catalogue").json()["entries"]
    by = {e["id"]: e for e in lst}
    assert by["nasa_stage_37"]["rows"] == dict(rotor="published", stator="published") and by["t106c"]["has"]["cascade"]
    e = client.get("/api/propulsion/airfoils/catalogue/nasa_stage_37").json()
    rot = e["rows"]["rotor"]
    assert len(rot["stations"]["span"]) == 11 and rot["check"]["ok"] and rot["filled"] == {}
    assert len(rot["sections"]) == 5 and rot["design_elements"]["stations"][0]["rel_mach_in"] == 1.493
    assert e["rows"]["stator"]["check"]["ok"]
    c = client.get("/api/propulsion/airfoils/catalogue/vki_ls89").json()
    assert c["profile"]["provenance"] == "reconstructed" and c["cascade"]["coordinates"]["provenance"] == "not_included"
    s = client.get("/api/propulsion/airfoils/surrogate/nasa_rotor_37").json()
    assert s["schema"]["name"] == "PLAID Rotor37" and 1.9 < s["meanline_design"]["pressure_ratio"] < 2.4
    assert client.get("/api/propulsion/airfoils/surrogate/t106a").status_code == 404


def test_instantiate_endpoint_and_cad_with_catalogue_rows(client):
    spec = client.get("/api/propulsion/presets").json()["presets"]["subsonic_cruise"]["spec"]
    spec["blisk_stages"] = []
    r = client.post("/api/propulsion/airfoils/catalogue/nasa_stage_37/instantiate", json=dict(spec=spec, target="hpc_1"))
    assert r.status_code == 200
    out = r.json()
    assert out["use"] == dict(entry="nasa_stage_37", target="hpc_1", part="stage", fit="axial_chord")
    assert out["rows"]["rotor"]["count"] == out["similarity"]["rotor"]["blades"] and len(out["rows"]["rotor"]["sections"]) == 5
    assert client.post("/api/propulsion/airfoils/catalogue/nasa_stage_37/instantiate", json=dict(spec=spec, target="hpc_77")).status_code == 404
    assert client.post("/api/propulsion/airfoils/catalogue/ge_e3_hpc/instantiate", json=dict(spec=spec, target="hpc_1")).status_code == 422
    cad = client.post("/api/propulsion/generate-cad", json=dict(spec=spec, blades="faces", catalogue=[dict(entry="nasa_rotor_67", target="fan_1", part="rotor")]))
    assert cad.status_code == 200 and cad.json()["watertight"]
    assert len(client.get("/api/propulsion/airfoils/catalogue/nasa_stage_36").json()["benchmarks"]) == 5
    plain = client.post("/api/propulsion/generate-cad", json=dict(spec=spec, blades="faces"))
    assert plain.json()["id"] != cad.json()["id"]
