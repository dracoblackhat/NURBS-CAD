"""Spec section 5: wizard endpoints in propulsion_core/api/propulsion_router.py."""
import time

import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from propulsion_core import EngineSpec, auto_balance_engine  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from propulsion_core import api
    api._CACHE = tmp_path_factory.mktemp("cache")
    return TestClient(api.create_app())


@pytest.fixture(scope="module")
def presets(client):
    return client.get("/api/propulsion/presets").json()


def test_presets(presets):
    assert set(presets["presets"]) == {"adaptive_supersonic", "supersonic_dash", "subsonic_cruise", "high_altitude_uav"}
    spec = presets["presets"]["adaptive_supersonic"]["spec"]
    assert spec["architecture"] == "3STREAM_ADAPTIVE" and EngineSpec(**spec).bpr3 == spec["bpr3"]
    assert set(presets["architectures"]) == {"LBP", "HBP", "3STREAM_ADAPTIVE"}
    assert presets["ranges"]["vabi_open"]["min"] == 0 and presets["ranges"]["vabi_open"]["max"] == 1
    assert presets["limits"]["psi_limit"] == 0.45 and presets["limits"]["tip_speed"]["fan"]["limit"] > 400


@pytest.mark.parametrize("key", ["adaptive_supersonic", "supersonic_dash", "subsonic_cruise", "high_altitude_uav"])
def test_solve(client, presets, key):
    spec = presets["presets"][key]["spec"]
    client.post("/api/propulsion/solve", json=spec)                 # compiles this stage layout
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        r = client.post("/api/propulsion/solve", json=spec)
        best = min(best, (time.perf_counter() - t) * 1e3)
    s = r.json()
    assert r.status_code == 200
    assert s["solve_ms"] < 50 and best < 150                         # solver itself; whole request with JSON
    three, mixed = spec["architecture"] == "3STREAM_ADAPTIVE", spec["architecture"] != "HBP"
    p = s["performance"]
    assert p["thrust"] == pytest.approx(spec["target_thrust_n"], rel=1e-8) and p["tsfc_mg"] > 5
    assert p["mdot_core"] + p["mdot_byp2"] + p["mdot_byp3"] == pytest.approx(p["mdot"], rel=1e-9)
    assert (p["mdot_byp3"] > 0) == three
    assert [q["name"] for q in s["stations"]][:3] == ["0", "2", "12"] and s["rpm"]["hp"] > s["rpm"]["lp"] > 1000
    # nested concentric radii: core inside bypass inside third stream, at every compressor face
    for f in s["radii"]:
        if f["byp2"]:
            assert f["core"][0] < f["core"][1] <= f["byp2"][0] + 1e-9 < f["byp2"][1]
        if f["byp3"]:
            assert f["byp2"][1] <= f["byp3"][0] + 1e-9 < f["byp3"][1]
    assert any(f["byp3"] for f in s["radii"]) == three
    # meridional flowpath: walls, blade quads and stream channels inside the envelope
    fp, e = s["flowpath"], s["flowpath"]["extent"]
    assert {"intake_lip", "core_casing", "nozzle_exit"} <= {w["name"] for w in fp["walls"]}
    assert len(fp["blades"]) == s["summary"]["blade_rows"]
    want = {"inlet", "core", "byp2"} | ({"byp3"} if three else set()) | ({"mixed"} if mixed else set())
    assert set(fp["streams"]) == want
    for st in fp["streams"].values():
        for pg in st["polygons"]:
            a = np.array(pg)
            assert a[:, 0].min() >= e["x_min"] and a[:, 0].max() <= e["x_max"] and 0 <= a[:, 1].min() and a[:, 1].max() <= e["r_max"]
    # channel area at the fan face matches the cycle's flow area there
    inlet = np.array(fp["streams"]["inlet"]["polygons"][0])
    x_face = min(inlet[:, 0], key=abs)
    col = inlet[np.isclose(inlet[:, 0], x_face)]
    assert np.pi * (col[:, 1].max() ** 2 - col[:, 1].min() ** 2) == pytest.approx(s["cycle"]["a2"], rel=0.08)
    keys = [b["key"] for b in s["badges"]]
    assert keys[:3] == ["stall", "tip_speed", "tit"] and ("vabi" in keys) == mixed
    assert all(b["level"] in ("ok", "warn", "bad") for b in s["badges"])
    assert (s["modes"] is not None) == three


def test_solve_guardrails_and_errors(client, presets):
    spec = presets["presets"]["adaptive_supersonic"]["spec"]
    hot = client.post("/api/propulsion/solve", json={**spec, "fpr": 4.2, "hpc_stages": 6}).json()
    lev = {b["key"]: b["level"] for b in hot["badges"]}
    assert lev["stall"] == "bad" and lev["tit"] == "bad" and any("loading" in w for w in hot["warnings"])
    cool = client.post("/api/propulsion/solve", json={**spec, "tit_k": 1550}).json()
    assert {b["key"]: b["level"] for b in cool["badges"]}["tit"] == "warn"
    assert client.post("/api/propulsion/solve", json={**spec, "fpr": 40}).status_code == 422
    assert client.post("/api/propulsion/solve", json={**spec, "architecture": "HBP"}).status_code == 422


def test_auto_balance_endpoint_fixes_loading_vabi_and_thermal(client, presets):
    spec = {**presets["presets"]["adaptive_supersonic"]["spec"], "fpr": 4.2, "hpc_stages": 6}
    r = client.post("/api/propulsion/auto-balance", json={"spec": spec, "tit_max_k": 1750})
    j = r.json()
    assert r.status_code == 200 and j["feasible"] and not j["violations_after"]
    before = " ".join(j["violations_before"])
    assert "loading" in before and "VABI" in before and "above the limit of 1750" in before
    assert max(j["after"]["psi_max"].values()) <= 0.42 * 1.003 and j["after"]["vabi_backflow"] < 1
    assert j["spec"]["tit_k"] == pytest.approx(1750, abs=1) and j["after"]["thrust"] == pytest.approx(45e3, rel=1e-6)
    # the balanced spec solves clean
    s = client.post("/api/propulsion/solve", json=j["spec"]).json()
    lev = {b["key"]: b["level"] for b in s["badges"]}
    assert lev["stall"] != "bad" and lev["vabi"] != "bad"
    assert client.post("/api/propulsion/auto-balance", json={"spec": spec, "objective": "noise"}).status_code == 422


def test_t3_limit_lowers_opr():
    spec = EngineSpec.preset("subsonic_cruise")
    base = spec.design()["cycle"]["tt3"]
    r = auto_balance_engine(spec, limits=dict(tt3=base - 40.0))
    assert r["feasible"] and r["after"]["tt3"] <= (base - 40.0) * 1.002 and r["spec"].opr < spec.opr
    with pytest.raises(KeyError):
        auto_balance_engine(spec, limits=dict(tt9=900.0))


def test_generate_cad(client, presets):
    pytest.importorskip("cadquery")
    spec = {**presets["presets"]["supersonic_dash"]["spec"], "blisk_stages": ["fan_1"]}
    r = client.post("/api/propulsion/generate-cad", json={"spec": spec, "blades": "faces"})
    j = r.json()
    assert r.status_code == 200 and j["watertight"] and "fan_blisk_1" in j["labels"]
    m = j["mass_properties"]
    assert 0 < m["mass_shell_kg"] < m["mass_kg"] and m["volume_m3"] > 0
    assert sum(p["mass_kg"] for p in m["parts"]) == pytest.approx(m["mass_kg"])
    by = {p["name"]: p for p in m["parts"]}
    assert by["fan_blisk_1"]["density_kg_m3"] == 4430 and by["spinner_fan_hub"]["solid_of_revolution"]
    assert by["fan_blisk_1"]["mass_kg"] == pytest.approx(by["fan_blisk_1"]["volume_m3"] * 4430)
    e = client.post("/api/propulsion/solve", json=spec).json()["flowpath"]["extent"]
    assert m["envelope_m"]["length"] == pytest.approx(e["x_max"] - e["x_min"], rel=0.01)
    assert e["x_min"] < m["cg_x_m"] < e["x_max"]
    step = client.get(j["step_url"])
    assert step.content[:9] == b"ISO-10303" and b"fan_blisk_1" in step.content
    assert "MANIFOLD_SOLID_BREP('intake_lip'" in client.get(j["cem_step_url"]).text
    assert client.get(j["glb_url"]).content[:4] == b"glTF"
    assert client.get(j["manifest_url"]).json()["spec"]["architecture"] == "LBP"


def test_frontend_pages(client):
    home = client.get("/").text
    assert "Engine Design" in home and 'id="meridional"' in home and "studio.html" in home
    assert "Download STEP (NURBS_CAD / CAM)" in client.get("/app.js").text
    assert client.get("/studio.html").status_code == 200 and client.get("/meridional.js").status_code == 200
