"""Spec section 3: gradient-based auto-balancer."""
import numpy as np
import pytest

from propulsion_core import (PRESETS, Architecture, EngineSpec, analyze, auto_balance,
                             auto_balance_engine, size_engine)

TOL = 0.42 * 1.002


@pytest.fixture(scope="module")
def unbalanced():
    # too few stages for the pressure ratio, and a bypass ratio the mixer cannot take as is
    return EngineSpec.preset("adaptive_supersonic").model_copy(
        update=dict(fpr=4.2, bpr1=0.7, fan_stages=1, hpc_stages=6))


@pytest.fixture(scope="module")
def results(unbalanced):
    return {(m, o): auto_balance_engine(unbalanced, o, m)
            for m in ("SLSQP", "L-BFGS-B") for o in ("tsfc", "frontal_area")}


def test_removes_violations_with_both_methods(results):
    for (method, objective), r in results.items():
        assert r["method"] == method and r["feasible"] and r["success"], (method, objective, r["violations_after"])
        assert len(r["violations_before"]) >= 2 and not r["violations_after"]
        assert max(r["before"]["psi_max"].values()) > 0.5
        assert max(r["after"]["psi_max"].values()) <= TOL
        assert all(max(v) <= TOL for v in r["after"]["psi"].values())
        assert 0.15 <= r["after"]["m6"] <= 0.8 and r["after"]["vabi_backflow"] <= 0.951
        assert r["after"]["thrust"] == pytest.approx(45e3, rel=1e-8)       # target thrust held
        assert r["stage_changes"]                                           # counts had to rise
        assert r["evaluations"] > 0 and r["iterations"] > 0


def test_methods_agree_and_objectives_differ(results):
    for obj, key in (("tsfc", "tsfc_mg"), ("frontal_area", "frontal_area")):
        a, b = results[("SLSQP", obj)]["after"], results[("L-BFGS-B", obj)]["after"]
        assert a[key] == pytest.approx(b[key], rel=5e-3)
    t, f = results[("SLSQP", "tsfc")]["after"], results[("SLSQP", "frontal_area")]["after"]
    # TSFC is nearly flat along the feasible ridge here, so the two can coincide
    assert f["frontal_area"] <= t["frontal_area"] * (1 + 1e-4) and t["tsfc_mg"] <= f["tsfc_mg"] * (1 + 1e-4)
    assert f["frontal_area"] < results[("SLSQP", "frontal_area")]["before"]["frontal_area"]


def test_balanced_spec_round_trips(results):
    r = results[("SLSQP", "tsfc")]
    spec = r["spec"]
    assert isinstance(spec, EngineSpec) and spec.fpr == pytest.approx(r["params"]["fpr"])
    assert spec.hub_tip_ratio == pytest.approx(r["params"]["htr_fan"]) and spec.vabi_open == pytest.approx(r["params"]["vabi"])
    d = spec.design()
    assert d["cycle"]["thrust"] == pytest.approx(45e3, rel=1e-8)
    tf = d["geometry"]["throughflow"]
    assert max(max(tf[c]["psi"]) for c in ("fan_front", "fan_rear", "hpc")) <= TOL
    assert not any("stage loading" in w or "VABI" in w for w in d["warnings"])
    assert d["geometry"]["summary"]["n_hpc"] == spec.hpc_stages > 6


def test_work_split_removes_a_front_stage_overload():
    """Fan stage loading falls along the fan as the mean radius rises, so with a
    fixed count the balancer has to move work rearwards."""
    arch = Architecture(**PRESETS["lbpr_2s"]["arch"])
    p = {**PRESETS["lbpr_2s"]["params"], "fpr": 3.8}
    g = size_engine(arch, p, options=dict(fan_stages=3, hpc_stages=8))
    psi0 = g["throughflow"]["fan_front"]["psi"]
    assert psi0[0] > 0.42 > psi0[-1]
    r = auto_balance(arch, p, dict(fan_stages=3, hpc_stages=8), variables=[], allow_stage_changes=False)
    split = r["work_split"]["fan_front"]
    assert r["feasible"] and not r["stage_changes"] and not r["changes"]
    assert split[0] < 1 / 3 < split[-1] and sum(split) == pytest.approx(1.0)
    assert max(r["after"]["psi"]["fan_front"]) <= TOL
    assert r["after"]["tsfc_mg"] == pytest.approx(r["before"]["tsfc_mg"], rel=1e-9)   # cycle untouched
    # the split is carried by the options and reproduces in sizing
    g2 = size_engine(arch, r["params"], options=r["options"])
    assert g2["throughflow"]["fan_front"]["work_split"] == pytest.approx(split)
    assert max(g2["throughflow"]["fan_front"]["psi"]) <= TOL
    assert max(q["psi"] for q in g2["stages"] if q["component"] == "fan") < 0.45


def test_infeasible_without_stage_changes_is_reported(unbalanced):
    r = auto_balance_engine(unbalanced, allow_stage_changes=False)
    assert not r["feasible"] and not r["success"] and r["violations_after"] and not r["stage_changes"]


def test_mdot_sized_design_keeps_its_thrust():
    arch = Architecture(**PRESETS["adaptive_3s"]["arch"])            # sized by mass flow
    p = PRESETS["adaptive_3s"]["params"]
    thrust = analyze(arch, p)["thrust"]
    r = auto_balance(arch, p, objective="frontal_area")
    assert r["feasible"] and analyze(arch, r["params"])["thrust"] == pytest.approx(thrust, rel=1e-8)
    assert r["after"]["frontal_area"] < r["before"]["frontal_area"]


def test_arguments_and_api():
    with pytest.raises(ValueError):
        auto_balance(Architecture(), objective="weight")
    with pytest.raises(KeyError):
        auto_balance(Architecture(), variables=["e_c"])
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from propulsion_core import api
    c = TestClient(api.create_app())
    u = c.get("/api/propulsion/meta").json()["use_cases"]["subsonic_cruise"]
    r = c.post("/api/propulsion/balance", json={"arch": u["arch"], "params": u["params"], "options": u["options"],
                                                "objective": "frontal_area", "method": "L-BFGS-B"}).json()
    assert r["feasible"] and r["after"]["frontal_area"] <= r["before"]["frontal_area"]
    g = c.post("/api/propulsion/geometry", json={"arch": u["arch"], "params": r["params"], "options": r["options"]})
    assert g.status_code == 200
    s = c.post("/api/propulsion/spec/balance", json={"spec": u["spec"]}).json()
    assert s["feasible"] and s["spec"]["architecture"] == "HBP"
    assert c.post("/api/propulsion/balance", json={"arch": u["arch"], "params": u["params"], "objective": "mass"}).status_code == 422
