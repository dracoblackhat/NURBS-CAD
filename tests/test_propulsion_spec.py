"""Spec section 1: EngineSpec, presets, BPR input + VABI, modes, hardware, guardrails."""
import pytest
from pydantic import ValidationError

from propulsion_core import Architecture, EngineSpec, analyze, design_point, optimize, size_engine
from propulsion_core.cycle import PRESETS, full_params
from propulsion_core.schemas import USE_CASES, NozzleType, OperatingMode, presets

BASE3 = PRESETS["adaptive_3s"]["params"]


def test_presets_close_and_hit_thrust():
    assert set(USE_CASES) == {"adaptive_supersonic", "supersonic_dash", "subsonic_cruise", "high_altitude_uav"}
    for key, spec in presets().items():
        d = spec.design()
        assert d["cycle"]["thrust"] == pytest.approx(spec.target_thrust_n, rel=1e-9), key
        assert d["cycle"]["bpr"] == pytest.approx(spec.bpr1)
        # the only guardrail the shipped presets trip is the turbine cooling note
        assert all("Turbine inlet temperature" in w for w in d["warnings"]), (key, d["warnings"])
        assert d["geometry"]["summary"]["blisk_stages"] == sorted(spec.blisk_stages)


def test_spec_translation():
    arch, p, opts = EngineSpec.preset("adaptive_supersonic").to_cycle()
    assert arch == Architecture(streams=3, mixed=True, nozzle="ejector", sizing="thrust", bpr_input=True)
    assert p["bpr3"] == 0.35 and p["third_stream_open"] == 1.0 and opts["blisks"] == ["fan_1", "adaptive_1", "hpc_1"]
    arch, p, _ = EngineSpec.preset("subsonic_cruise").to_cycle()
    assert not arch.mixed and arch.nozzle == "conv" and "bpr3" not in p and p["e_f"] == 0.91
    arch, p, _ = EngineSpec.preset("supersonic_dash").to_cycle()
    assert arch.afterburner and arch.bpr_input and p["tt7"] == 2100


@pytest.mark.parametrize("change, msg", [
    (dict(opr=4, fpr=4.5), "FPR must be below OPR"),
    (dict(fpr3=3.7), "FPR3"),
    (dict(architecture="HBP", afterburner=True, nozzle_type="convergent_divergent", blisk_stages=[]), "afterburner"),
    (dict(architecture="LBP", blisk_stages=[]), "three_stream_ejector"),
    (dict(blisk_stages=["compressor_1"]), "must look like"),
    (dict(blisk_stages=["hpc_1", "hpc_1"]), "twice"),
    (dict(hpc_stages=5, blisk_stages=["hpc_6"]), "does not exist"),
    (dict(vabi_open=1.2), "less than or equal to 1"),
    (dict(cycle_overrides={"opr": 20}), "named fields"),
    (dict(operating_mode="loiter"), "high_thrust_dash"),
])
def test_spec_validation(change, msg):
    with pytest.raises(ValidationError, match=msg):
        EngineSpec(**{**USE_CASES["adaptive_supersonic"]["spec"], **change})


def test_bpr_input_matches_solved_mixer():
    """Feeding the solved bypass ratio back as an input reproduces the same cycle."""
    solved = analyze(Architecture(streams=3), BASE3)
    p = full_params(BASE3)
    # choose the VABI reference Mach so that the injector sits at the solved M16
    given = analyze(Architecture(streams=3, bpr_input=True),
                    {**BASE3, "bpr": solved["bpr"], "m16_open": solved["m16"], "vabi": 1.0})
    assert given["m6"] == pytest.approx(p["m6"], rel=1e-8)
    assert given["mixer_pt"] == pytest.approx(1.0, rel=1e-9)
    for k in ("specific_thrust", "tsfc", "tt5", "pt6a", "m6a"):
        assert given[k] == pytest.approx(solved[k], rel=1e-8), k


def test_vabi_sets_injector_mach_and_area():
    a = Architecture(streams=3, bpr_input=True)
    wide = analyze(a, {**BASE3, "bpr": 1.3, "vabi": 1.0})
    half = analyze(a, {**BASE3, "bpr": 1.3, "vabi": 0.5})
    assert wide["m16"] == pytest.approx(0.3, rel=1e-9)             # m16_open
    assert half["a16"] == pytest.approx(0.5 * wide["a16"], rel=1e-8)   # same flow, half the area
    assert half["m16"] > wide["m16"] and half["m6"] > wide["m6"]   # lower bypass static pressure
    assert half["vabi_choke"] == pytest.approx(2 * wide["vabi_choke"])


def test_vabi_guardrails():
    a = Architecture(streams=3, bpr_input=True)
    back = analyze(a, {**BASE3, "bpr": 2.4})            # turbine drained: core Pt below bypass
    assert back["vabi_backflow"] >= 0.995 and any("flow back" in w for w in back["warnings"])
    hot = analyze(a, {**BASE3, "bpr": 0.3})
    assert any("core-side mixer Mach" in w for w in hot["warnings"])
    choke = analyze(a, {**BASE3, "bpr": 1.3, "vabi": 0.4})
    assert choke["vabi_choke"] > 1 and any("choked" in w for w in choke["warnings"])
    ok = analyze(a, {**BASE3, "bpr": 1.3})
    assert not any("VABI" in w for w in ok["warnings"])


def test_tit_cooling_guardrail():
    a = Architecture(streams=2, mixed=False)
    msg = lambda t: " ".join(analyze(a, {"tt4": t})["warnings"])
    assert "Turbine inlet" not in msg(1250.0)
    assert "internal blade cooling" in msg(1450.0)
    assert "film cooling" in msg(1700.0)


def test_operating_modes():
    spec = EngineSpec.preset("adaptive_supersonic")
    d = spec.design(geometry=False)
    dash, cruise = d["modes"]["high_thrust_dash"], d["modes"]["high_efficiency_cruise"]
    assert cruise["thrust"] == pytest.approx(spec.target_thrust_n, rel=1e-9)
    assert dash["thrust"] > cruise["thrust"] and dash["specific_thrust"] > cruise["specific_thrust"]
    assert dash["bpr3"] == pytest.approx(0.15 * spec.bpr3)
    # sizing a dash-mode request still uses the open third-stream duct
    dspec = spec.model_copy(update={"operating_mode": OperatingMode.DASH})
    dd = dspec.design()
    assert dd["cycle"]["thrust"] == pytest.approx(spec.target_thrust_n, rel=1e-9)
    assert dd["cycle"]["bpr3"] == pytest.approx(0.15 * spec.bpr3)
    arch, p, _ = dspec.to_cycle()
    full = size_engine(Architecture(streams=3, nozzle="ejector", bpr_input=True),
                       {**p, "third_stream_open": 1.0, "mdot": dd["cycle"]["mdot"]})
    assert dd["geometry"]["nozzles"]["third"]["a_exit"] == pytest.approx(full["nozzles"]["third"]["a_exit"])


def test_stage_overrides_and_loading_guardrail():
    spec = EngineSpec.preset("supersonic_dash")
    auto = spec.design()["geometry"]
    assert max(s["psi"] for s in auto["stages"] if s["component"] in ("fan", "hpc")) <= 0.45
    few = spec.model_copy(update=dict(fan_stages=2, hpc_stages=5, lpt_stages=1, hpt_stages=1)).design()
    s = few["geometry"]["summary"]
    assert (s["n_fan"], s["n_hpc"], s["n_hpt"], s["n_lpt"]) == (2, 5, 1, 1)
    assert any(w.startswith("Fan stage loading is above 0.45") for w in few["warnings"])
    assert any(w.startswith("HPC stage loading is above 0.45") for w in few["warnings"])


def test_tip_speed_guardrail_and_hub_tip():
    spec = EngineSpec.preset("subsonic_cruise")
    fast = spec.model_copy(update=dict(fan_tip_speed=520.0, hpc_tip_speed=540.0)).design()
    assert sum("tip speed" in w for w in fast["warnings"]) >= 2
    assert fast["geometry"]["summary"]["tip_speeds"]["fan"] == pytest.approx(520.0)
    a = spec.design()["cycle"]["fan_diameter"]
    b = spec.model_copy(update=dict(hub_tip_ratio=0.45)).design()["cycle"]["fan_diameter"]
    assert b > a


def test_ejector_shroud_and_blisk_naming():
    spec = EngineSpec.preset("adaptive_supersonic")
    g = spec.design()["geometry"]
    assert g["nozzles"]["third"]["x_exit"] == pytest.approx(g["nozzles"]["main"]["x_exit"])
    plain = spec.model_copy(update=dict(nozzle_type=NozzleType.CON_DI)).design()["geometry"]
    assert plain["nozzles"]["third"]["x_exit"] == pytest.approx(plain["nozzles"]["main"]["x_throat"])
    blisk = sorted(r["name"] for r in g["rows"] if r["blisk"])
    n_front = g["summary"]["n_fan_front"]
    assert n_front >= 1 and blisk == sorted(["adaptive_fan_rotor_1", "fan_rotor_1", "hpc_rotor_1"])
    with pytest.raises(ValueError, match="does not exist"):
        spec.model_copy(update=dict(blisk_stages=["lpt_9"])).design()


def test_optimise_with_bpr_and_vabi():
    arch, p, _ = EngineSpec.preset("adaptive_supersonic").to_cycle()
    r = optimize(arch, p, variables=["opr", "fpr", "bpr", "vabi"], objective="tsfc",
                 constraints=[("tt3", None, 950.0), ("fan_diameter", None, 1.05)])
    assert r["feasible"] and r["result"]["tsfc"] < r["start"]["tsfc"]
    assert 0.15 <= r["result"]["m6"] <= 0.8 and r["result"]["vabi_choke"] <= 0.98
    assert r["result"]["thrust"] == pytest.approx(45e3, rel=1e-8)


cq = pytest.importorskip("cadquery")


def test_blisk_solids():
    from propulsion_core import cad_ocp as cad
    spec = EngineSpec.preset("adaptive_supersonic").model_copy(update=dict(blisk_stages=["adaptive_1", "hpc_1"]))
    g = spec.design()["geometry"]
    parts = cad.build_parts(g, "faces")
    rep = {r["name"]: r for r in cad.check_parts(parts)}
    assert all(r["watertight"] for r in rep.values())
    assert {"adaptive_fan_1", "hpc_blisk_1"} <= set(rep) and "adaptive_fan_rotor_1" not in rep
    by = {p.name: p for p in parts}
    for name, row in (("adaptive_fan_1", "adaptive_fan_rotor_1"), ("hpc_blisk_1", "hpc_rotor_1")):
        b = by[name]
        assert b.count == 1 and len(b.shape.Solids()) == 1 and b.meta["kind"] == "blisk"
        n = next(r for r in g["rows"] if r["name"] == row)["count"]
        assert b.meta["blades"] == n
        # stress fillets on every blade root
        assert b.meta["root_fillet_mm"] > 0.1 and b.meta["filleted_edges"] >= cad.SPLIT * n
    assert by["adaptive_fan_1"].meta["tip_shroud"] and not by["hpc_blisk_1"].meta["tip_shroud"]
    # the second adaptive stage is not a blisk: its shroud ring is a part of its own
    assert by["adaptive_fan_2_shroud"].meta["kind"] == "tip_shroud"
    # the disk was taken out of the hub, so the two do not overlap
    assert by["adaptive_fan_1"].shape.intersect(by["spinner_fan_hub"].shape).Volume() < 1.0
    assert cad.manifest(parts)["parts"][-1]["kind"] == "blisk"
    plain = cad.build_parts(g, "none", fillets=False)
    assert {p.name: p for p in plain}["hpc_blisk_1"].meta["root_fillet_mm"] == 0.0


def test_spec_api():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from propulsion_core import api
    c = TestClient(api.create_app())
    meta = c.get("/api/propulsion/meta").json()
    u = meta["use_cases"]["supersonic_dash"]
    r = c.post("/api/propulsion/spec/design", json=u["spec"]).json()
    assert r["cycle"]["thrust"] == pytest.approx(90e3) and "modes" not in r
    res = c.post("/api/propulsion/spec/resolve", json=u["spec"]).json()
    assert res["arch"] == u["arch"]
    g = c.post("/api/propulsion/geometry", json={**res, "options": {**res["options"], "hpc_stages": 5}}).json()
    assert g["summary"]["n_hpc"] == 5 and any("HPC stage loading" in w for w in g["warnings"])
    bad = c.post("/api/propulsion/geometry", json={**res, "options": {"blisks": ["lpt_11"]}})
    assert bad.status_code == 422 and "does not exist" in bad.json()["detail"]
    assert c.post("/api/propulsion/spec/design", json={**u["spec"], "nozzle_type": "convergent"}).status_code == 422


def test_single_crystal_limit_and_ln2_precooler():
    import jax
    from propulsion_core.cycle_jax import cycle_fn, full_params

    # the presets stay inside the single-crystal limit without the pre-cooler
    for k in ("adaptive_supersonic", "supersonic_dash", "subsonic_cruise", "high_altitude_uav"):
        c = EngineSpec.preset(k).design(geometry=False)["cycle"]
        assert c["dt_precool"] == 0.0 and c["ln2_flow"] == 0.0 and c["t_blade"] < 1373.0

    hot = EngineSpec.preset("supersonic_dash").model_copy(update=dict(mach=2.6, tit_k=2050.0))
    on = hot.design(geometry=False)["cycle"]
    off = hot.model_copy(update=dict(precooler="off")).design(geometry=False)["cycle"]
    assert off["dt_precool"] == 0.0 and off["t_blade"] > 1373.0
    assert any("pre-cooler off" in w for w in off["warnings"])
    # switched on by itself, exactly to the governing limit
    assert on["dt_precool"] > 50.0 and on["tt2"] == pytest.approx(on["tt0"] - on["dt_precool"])
    assert on["t_blade"] <= 1373.0 + 1e-6
    assert min(on["t_coolant_req"], 1000.0) == pytest.approx(on["tt3"], rel=1e-9)
    assert on["pi_precool"] == pytest.approx(0.97, abs=1e-3)
    assert any("LN2 pre-cooler active" in w for w in on["warnings"])
    # LN2 heat balance
    q = 199.2e3 + 1040.0 * (on["tt0"] - 20.0 - 77.36)
    assert on["ln2_flow"] == pytest.approx(on["mdot"] * 1004.7 * on["dt_precool"] / q, rel=1e-9)

    # a lower metal limit asks for more cooling; the blade limit then governs
    tight = hot.model_copy(update=dict(blade_metal_limit_k=1300.0)).design(geometry=False)["cycle"]
    assert tight["dt_precool"] > on["dt_precool"] and tight["t_blade"] == pytest.approx(1300.0, abs=1e-6)

    # gradients pass through the active pre-cooler
    arch, p, _ = hot.to_cycle()
    p = full_params(p)
    g = jax.grad(lambda t: cycle_fn(arch)({**p, "tt4": t})["ln2_flow"])(p["tt4"])
    assert float(g) == float(g) and float(g) != 0.0
