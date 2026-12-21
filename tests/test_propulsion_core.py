"""propulsion_core: cycle physics, exact gradients, optimisers, sizing, CAD, API."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from propulsion_core import PRESETS, Architecture, analyze, optimize, size_engine
from propulsion_core.cycle import DEFAULTS, _cycle, full_params, mfp

ARCHS = {k: Architecture(**v["arch"]) for k, v in PRESETS.items()}


def run(key, **over):
    return analyze(ARCHS[key], {**PRESETS[key]["params"], **over})


def test_ideal_turbojet_closed_form():
    """All losses off, one gas, no bypass: matches the textbook ideal turbojet."""
    g, cp, hpr, m0, tt4, pic = 1.4, 1004.7, 42.8e6, 0.9, 1600.0, 12.0
    ideal = dict(e_f=1, e_c=1, e_th=1, e_tl=1, eta_b=1, eta_m=1, pi_d=1, pi_b=1, pi_duct=1,
                 pi_n=1, cv=1, gamma_t=g, cp_t=cp, fpr=1.0, bpr=0.0, opr=pic, tt4=tt4,
                 mach=m0, alt=11000.0, hpr=hpr)
    o = analyze(Architecture(streams=2, mixed=False), ideal)
    t0 = 216.65
    a0 = math.sqrt(g * cp * (g - 1) / g * t0)
    tr = 1 + 0.2 * m0 ** 2
    tc = pic ** ((g - 1) / g)
    tl = tt4 / t0
    f = (cp * tt4 - cp * t0 * tr * tc) / (hpr - cp * tt4)
    tt = 1 - tr * (tc - 1) / (tl * (1 + f))
    v9 = a0 * math.sqrt(2 / (g - 1) * tl / (tr * tc) * (tr * tc * tt - 1))
    fs = (1 + f) * v9 - m0 * a0
    assert o["f"] == pytest.approx(f, rel=1e-10)
    assert o["specific_thrust"] == pytest.approx(fs, rel=1e-9)
    assert o["tsfc"] == pytest.approx(f / fs, rel=1e-9)


@pytest.mark.parametrize("key", list(PRESETS))
def test_energy_balance(key):
    """Exhaust total enthalpy = inlet total enthalpy + fuel heat (shaft losses off)."""
    arch = ARCHS[key]
    o = run(key, eta_m=1.0)
    p = full_params({**PRESETS[key]["params"], "eta_m": 1.0})
    cpc, cpt = p["cp_c"], p["cp_t"]
    a, a3, f = o["bpr"], o["bpr3"], o["f"]
    h_in = (1 + a + a3) * cpc * o["tt0"]
    q = f * p["eta_b"] * p["hpr"]
    if arch.mixed:
        ap = a / (1 + f)
        cp6a = (cpt + ap * cpc) / (1 + ap)
        h_out = (1 + f + a) * cp6a * o["tt6a"] + a3 * cpc * o["tt12"]
        if arch.afterburner:
            h_ab = (1 + f + a + o["f_ab"]) * p["cp_ab"] * o["tt7"]
            assert h_ab == pytest.approx((1 + f + a) * cp6a * o["tt6a"]
                                         + o["f_ab"] * p["eta_ab"] * p["hpr"], rel=1e-10)
    else:
        h_out = (1 + f) * cpt * o["tt5"] + a * cpc * o["tt13"]
    assert h_out == pytest.approx(h_in + q, rel=1e-10)
    assert all("Turbine inlet temperature" in w for w in o["warnings"])


@pytest.mark.parametrize("key", ["lbpr_2s", "adaptive_3s"])
def test_mixer_conserves_mass_and_momentum(key):
    o = run(key)
    p = full_params(PRESETS[key]["params"])
    gc, gt = p["gamma_c"], p["gamma_t"]
    rc, rt = p["cp_c"] * (gc - 1) / gc, p["cp_t"] * (gt - 1) / gt
    ap = o["bpr"] / (1 + o["f"])
    cp6a = (p["cp_t"] + ap * p["cp_c"]) / (1 + ap)
    r6a = (rt + ap * rc) / (1 + ap)
    g6a = cp6a / (cp6a - r6a)

    def static(pt, m, g):
        return pt / (1 + 0.5 * (g - 1) * m * m) ** (g / (g - 1))

    p6 = static(o["pt5"], p["m6"], gt)
    p16 = static(o["pt13"] * p["pi_duct"], o["m16"], gc)
    assert p16 == pytest.approx(p6, rel=1e-9)                 # static pressures match
    assert o["pt13"] * p["pi_duct"] / o["pt5"] == pytest.approx(p["mixer_pt_ratio"])
    pt6a = o["pt6a"] / p["pi_mix"]                            # before the mixing loss factor
    a6a = o["a6"] + o["a16"]
    imp_in = p6 * o["a6"] * (1 + gt * p["m6"] ** 2) + p16 * o["a16"] * (1 + gc * o["m16"] ** 2)
    imp_out = static(pt6a, o["m6a"], g6a) * a6a * (1 + g6a * o["m6a"] ** 2)
    assert imp_out == pytest.approx(imp_in, rel=1e-9)
    mdot_out = float(mfp(o["m6a"], g6a, r6a)) * pt6a * a6a / math.sqrt(o["tt6a"])
    assert mdot_out == pytest.approx(o["mdot_core"] * (1 + o["f"] + o["bpr"]), rel=1e-9)
    assert pt6a <= max(o["pt5"], o["pt13"])                   # mixing cannot raise Pt


def test_spool_power_balance():
    o = run("adaptive_3s")
    p = full_params(PRESETS["adaptive_3s"]["params"])
    fan = p["cp_c"] * ((o["tt12"] - o["tt2"]) * (1 + o["bpr"] + o["bpr3"])
                       + (o["tt13"] - o["tt12"]) * (1 + o["bpr"]))
    lpt = p["eta_m"] * (1 + o["f"]) * p["cp_t"] * (o["tt45"] - o["tt5"])
    hpt = p["eta_m"] * (1 + o["f"]) * p["cp_t"] * (o["tt4"] - o["tt45"])
    assert lpt == pytest.approx(fan, rel=1e-10)
    assert hpt == pytest.approx(p["cp_c"] * (o["tt3"] - o["tt13"]), rel=1e-10)


def test_trends():
    assert run("hbpr_2s", bpr=10.0)["tsfc"] < run("hbpr_2s", bpr=6.0)["tsfc"]
    lo, hi = run("adaptive_3s", bpr3=0.1), run("adaptive_3s", bpr3=0.8)
    assert hi["specific_thrust"] < lo["specific_thrust"]      # open third stream
    assert hi["bpr"] < lo["bpr"]
    dry, wet = run("lbpr_2s"), run("lbpr_2s_ab")
    assert wet["thrust"] > 1.4 * dry["thrust"] and wet["tsfc"] > 2 * dry["tsfc"]
    conv = analyze(Architecture(streams=2, mixed=True, nozzle="conv"), PRESETS["lbpr_2s"]["params"])
    assert conv["thrust"] < dry["thrust"]                     # under-expanded nozzle loses thrust
    assert conv["m9"] == pytest.approx(1.0)


def test_thrust_sizing():
    a = Architecture(streams=3, sizing="thrust")
    o = analyze(a, {**PRESETS["adaptive_3s"]["params"], "thrust_req": 95e3})
    assert o["thrust"] == pytest.approx(95e3, rel=1e-10)
    assert o["a2"] == pytest.approx(math.pi / 4 * o["fan_diameter"] ** 2 * (1 - DEFAULTS["htr_fan"] ** 2))


@pytest.mark.parametrize("key", list(PRESETS))
def test_gradients_match_finite_differences(key):
    arch = ARCHS[key]
    p = full_params(PRESETS[key]["params"])
    pj = {k: jnp.asarray(v) for k, v in p.items()}
    names = ["opr", "fpr", "tt4", "e_c", "pi_b", "mach", "alt"] + (
        ["bpr3", "fpr3"] if arch.streams == 3 else []) + ([] if arch.mixed else ["bpr"]) + (
        ["tt7"] if arch.afterburner else [])
    if p["mach"] == 0:
        names.remove("mach")       # |V0| kink at rest is fine, but FD is one-sided there
    for out in ("tsfc", "thrust", "fan_diameter"):
        g = jax.grad(lambda q: _cycle(arch, q)[out])(pj)
        for n in names:
            h = 1.0 if n == "alt" else 1e-5 * max(abs(p[n]), 1.0)   # 1 m keeps FD above round-off
            up = analyze(arch, {**p, n: p[n] + h})[out]
            dn = analyze(arch, {**p, n: p[n] - h})[out]
            fd = (up - dn) / (2 * h)
            assert float(g[n]) == pytest.approx(fd, rel=2e-5, abs=1e-12), (out, n)


def test_optimisers_agree_and_respect_constraints():
    arch = Architecture(streams=3, sizing="thrust")
    p = {**PRESETS["adaptive_3s"]["params"], "thrust_req": 90e3}
    cons = [("specific_thrust", 600.0, None), ("tt3", None, 950.0), ("fan_diameter", None, 1.1)]
    a = optimize(arch, p, objective="tsfc", constraints=cons, method="SLSQP")
    b = optimize(arch, p, objective="tsfc", constraints=cons, method="L-BFGS-B")
    for r in (a, b):
        assert r["success"] and r["feasible"]
        assert r["result"]["tsfc"] < r["start"]["tsfc"]
        assert r["result"]["specific_thrust"] >= 600.0 * (1 - 1e-4)
        assert r["result"]["tt3"] <= 950.0 * (1 + 1e-4)
        assert r["result"]["fan_diameter"] <= 1.1 * (1 + 1e-4)
        assert 0.15 <= r["result"]["m16"] <= 0.85
    assert a["result"]["tsfc"] == pytest.approx(b["result"]["tsfc"], rel=1e-3)
    assert a["variables"]["opr"] == pytest.approx(b["variables"]["opr"], rel=1e-2)
    assert a["evaluations"] < 60


def test_optimise_separate_flow_and_weighted_objective():
    r = optimize(ARCHS["hbpr_2s"], PRESETS["hbpr_2s"]["params"],
                 variables={"bpr": (4.0, 12.0), "fpr": (1.3, 1.9), "opr": (25.0, 50.0)},
                 objective={"tsfc": 1.0, "specific_thrust": 0.3},
                 constraints=[("tt3", None, 900.0)])
    assert r["feasible"] and r["result"]["tt3"] <= 900.1
    with pytest.raises(KeyError):
        optimize(ARCHS["hbpr_2s"], objective="nonsense")


@pytest.mark.parametrize("key", list(PRESETS))
def test_sizing(key):
    arch = ARCHS[key]
    o = run(key)
    g = size_engine(arch, PRESETS[key]["params"])
    s = g["summary"]
    assert s["n_fan"] >= 1 and s["n_hpc"] >= 3 and s["n_hpt"] >= 1 and s["n_lpt"] >= 1
    assert s["fan_diameter"] == pytest.approx(o["fan_diameter"])
    assert 1.2 < s["length"] / s["max_diameter"] < 6
    st = {q["name"]: q for q in g["stations"]}
    assert st["2"]["area"] == pytest.approx(o["a2"], rel=1e-9)   # continuity at the fan face
    for q in g["stations"]:
        assert 0 < q["r_hub"] < q["r_tip"]
    xs = [q["x"] for q in g["stations"]]
    assert xs == sorted(xs)
    for b in g["bodies"]:
        if b.get("inner"):
            d = np.array(b["outer"])[:, 1] - np.array(b["inner"])[:, 1]
            assert d.min() > 0.002, b["name"]
    for r in g["rows"]:
        assert r["r_tip"][0] > r["r_hub"][0] > 0 and r["count"] >= 9
    names = {b["name"] for b in g["bodies"]}
    assert ("third_stream_shroud" in names) == (arch.streams == 3)
    assert {"intake_lip", "core_casing", "bypass_duct_2", "nozzle_exit", "combustor_liner"} <= names
    assert ("vabi_splitter" in names) == arch.mixed
    if arch.streams == 3:
        assert g["nozzles"]["third"]["a_exit"] == pytest.approx(o["a9_39"])
    with pytest.raises(ValueError):
        size_engine(arch, {**PRESETS[key]["params"], "tt4": 1200.0, "opr": 60.0, "fpr": 5.9})


# ---------------------------------------------------------------- CAD and API
cq = pytest.importorskip("cadquery")


@pytest.fixture(scope="module")
def adaptive_parts():
    from propulsion_core import cad
    g = size_engine(ARCHS["adaptive_3s"], PRESETS["adaptive_3s"]["params"])
    return g, cad.build_parts(g, "all")


def test_cad_solids_are_watertight(adaptive_parts):
    from propulsion_core import cad
    g, parts = adaptive_parts
    rep = cad.check_parts(parts)
    assert len(parts) == len(g["bodies"]) + len(g["rows"]) + sum(1 for r in g["rows"] if r.get("shroud"))
    assert all(r["watertight"] for r in rep), [r["name"] for r in rep if not r["watertight"]]
    # revolved volume of the tail cone matches the Pappus integral of its profile
    tail = next(p for p in parts if p.name == "tail_cone")
    prof = np.array(next(b for b in g["bodies"] if b["name"] == "tail_cone")["outer"]) * 1000
    xs = np.linspace(prof[0, 0], prof[-1, 0], 4000)
    from scipy.interpolate import CubicSpline
    v = np.trapezoid(math.pi * CubicSpline(prof[:, 0], prof[:, 1])(xs) ** 2, xs)
    assert next(r for r in rep if r["name"] == "tail_cone")["volume_mm3"] == pytest.approx(v, rel=5e-3)
    assert tail.count == 1


@pytest.mark.parametrize("key", ["hbpr_2s", "lbpr_2s_ab"])
def test_cad_other_architectures(key):
    from propulsion_core import cad
    parts = cad.build_parts(size_engine(ARCHS[key], PRESETS[key]["params"]), "faces")
    assert all(r["watertight"] for r in cad.check_parts(parts))
    assert sum(1 for p in parts if p.count > 1) == 4      # fan stage 1 and last LPT stage


def test_exports(adaptive_parts, tmp_path):
    from propulsion_core import cad
    import json
    g, parts = adaptive_parts
    step = cad.export_step(parts, tmp_path / "e.step", extra={"note": "t"})
    text = step.read_text()
    for name in ("core_casing", "intake_lip", "third_stream_shroud", "bypass_duct_2", "vabi_splitter", "nozzle_exit",
                 "adaptive_fan_1", "adaptive_fan_2_shroud", "fan_rotor_1", "lpt_rotor_3_001", "hpc_vane_ring_1"):
        assert name in text
    man = json.loads((tmp_path / "e.manifest.json").read_text())
    assert {p["name"] for p in man["parts"]} == {p.name for p in parts}
    assert next(p for p in man["parts"] if p["name"] == "fan_rotor_1")["spool"] == "lp"
    back = cq.importers.importStep(str(step))
    assert back.solids().size() == sum(p.count for p in parts)
    glb = cad.export_glb(parts, tmp_path / "e.glb")
    assert glb.read_bytes()[:4] == b"glTF"
    static = [p for p in parts if p.count == 1]
    stl = cad.export_stl(static, tmp_path / "e.stl")
    assert stl.stat().st_size > 10_000 and stl.read_bytes()[:5] != b"solid"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from propulsion_core import api
    api._CACHE = tmp_path_factory.mktemp("cache")
    return TestClient(api.create_app())


def test_api_cycle_endpoints(client):
    meta = client.get("/api/propulsion/meta").json()
    assert set(meta["presets"]) == set(PRESETS)
    pr = meta["presets"]["adaptive_3s"]
    body = {"arch": pr["arch"], "params": pr["params"]}
    o = client.post("/api/propulsion/analyze", json=body).json()
    assert o["thrust"] == pytest.approx(run("adaptive_3s")["thrust"])
    s = client.post("/api/propulsion/sensitivity", json={**body, "output": "tsfc", "variables": ["e_c"]}).json()
    assert s["sensitivities"]["e_c"]["elasticity"] < 0
    sw = client.post("/api/propulsion/sweep", json={**body, "variable": "opr", "lower": 20, "upper": 40, "n": 5}).json()
    assert len(sw["x"]) == 5 and len(sw["outputs"]["tsfc_mg"]) == 5
    r = client.post("/api/propulsion/optimize", json={
        **body, "variables": ["opr", "fpr"], "method": "L-BFGS-B",
        "constraints": [{"key": "tt3", "upper": 950}]}).json()
    assert r["feasible"] and r["result"]["tsfc"] <= r["start"]["tsfc"]
    g = client.post("/api/propulsion/geometry", json=body).json()
    assert g["summary"]["n_fan"] == 4 and len(g["bodies"]) == 10


def test_api_validation(client):
    assert client.post("/api/propulsion/analyze", json={"params": {"nope": 1}}).status_code == 422
    assert client.post("/api/propulsion/analyze", json={"params": {"opr": 500}}).status_code == 422
    assert client.post("/api/propulsion/analyze", json={"arch": {"streams": 3, "mixed": False}}).status_code == 422
    bad = client.post("/api/propulsion/geometry", json={"params": {"tt4": 1200, "opr": 60, "fpr": 5.9}})
    assert bad.status_code == 422 and "not physical" in bad.json()["detail"]
    assert client.get("/api/propulsion/cad/abc/engine.step").status_code == 404


def test_api_cad_and_static(client):
    pr = PRESETS["lbpr_2s"]
    r = client.post("/api/propulsion/cad", json={"arch": pr["arch"], "params": pr["params"], "blades": "none"})
    rep = r.json()
    assert r.status_code == 200 and rep["watertight"] and rep["solids"] == 9
    assert client.get(rep["files"]["engine.step"]).content[:9] == b"ISO-10303"
    assert client.get(rep["files"]["engine.glb"]).content[:4] == b"glTF"
    assert len(client.get(rep["files"]["engine.stl"]).content) > 10_000
    assert client.get(rep["files"]["engine.manifest.json"]).json()["architecture"]["streams"] == 2
    cem = client.get(rep["files"]["engine_cem.step"]).text
    for label in ("intake_lip", "core_casing", "bypass_duct_2", "vabi_splitter", "nozzle_exit"):
        assert f"MANIFOLD_SOLID_BREP('{label}'" in cem
    assert "intake_lip" in client.get(rep["files"]["engine_intake.step"]).text
    import io, zipfile
    z = zipfile.ZipFile(io.BytesIO(client.get(rep["files"]["engine_stl_parts.zip"]).content))
    assert sorted(z.namelist()) == sorted(f"{n}.stl" for n in rep["labels"])
    assert "Engine Design" in client.get("/").text
    assert client.get("/vendor/three.module.js").status_code == 200
