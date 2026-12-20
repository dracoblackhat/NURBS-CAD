"""Physics-driven auto-designer and selector (airfoils spec section 3)."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from propulsion_core import EngineSpec
from propulsion_core.airfoils import design, generators as G, selector as SEL


@pytest.fixture(scope="module")
def geom():
    return EngineSpec.preset("adaptive_supersonic").design()["geometry"]


@pytest.fixture(scope="module")
def auto(geom):
    return SEL.design_engine_blading(geom)


def test_family_limits_follow_the_spec():
    f = design.select_family
    assert f(0.50, 0.30) == "naca65" and f(0.50, 0.50) == "cda" and f(0.75, 0.30) == "cda"
    assert f(0.79) in ("naca65", "cda")
    assert f(0.80) == "dca" and f(1.049) == "dca"
    assert f(1.05) == "mca" and f(1.40) == "mca"
    assert f(0.5, turbine=True) == "turbine" and f(1.3, turbine=True) == "turbine"
    assert design.RULES.df_limit == 0.55 and SEL.GUARD.df_limit == 0.55


def test_auto_mode_spanwise_hybrid(geom, auto):
    rows = {r["row"]: r for r in auto["rows"]}
    assert len(rows) == len(geom["rows"])
    fan = rows["adaptive_fan_rotor_1"]
    m, fam = fan["mach_rel"], fan["families"]
    assert m[0] < 0.80 < 1.05 < m[-1]                                   # subsonic hub, supersonic tip
    assert fam[0] in ("naca65", "cda") and fam[-1] == "mca" and "dca" in fam and fan["hybrid"]
    for r in auto["rows"]:
        for mk, fk in zip(r["mach_rel"], r["families"]):
            if r["component"] in ("hpt", "lpt"):
                assert fk == "turbine"
            elif mk < 0.80:
                assert fk in ("naca65", "cda")
            elif mk < 1.05:
                assert fk == "dca"
            else:
                assert fk == "mca"
        assert len(r["turning"]) == len(r["span"]) == 5 and len(r["generators"]) == 5
        assert all(t > 0 for t in r["te_thickness"]) and all(a > 0 for a in r["section_area"])
        if r["component"] not in ("hpt", "lpt"):
            assert len(r["diffusion_factor"]) == 5
    # the geometry that comes back carries the sections for the CAD builder
    g2 = auto["geometry"]
    assert g2 is not geom and g2["airfoils"]["mode"] == "auto"
    assert [s["family"] for s in g2["rows"][0]["sections"]] == fam
    json.dumps(auto["rows"])
    # one family forced
    one = SEL.design_engine_blading(geom, family="dca", guardrails=False)
    assert all(set(r["families"]) == {"dca"} for r in one["rows"] if r["component"] in ("fan", "hpc"))


def test_row_context_closes_on_the_throughflow(geom):
    tf = geom["throughflow"]
    for name in ("adaptive_fan_rotor_1", "hpc_rotor_3", "hpt_rotor_1", "lpt_rotor_2"):
        row = next(r for r in geom["rows"] if r["name"] == name)
        c = SEL.row_context(row, tf)
        assert np.allclose(c.u, c.omega * c.r, rtol=1e-6)               # triangles and shaft speed agree
        assert np.allclose(c.mach_in, [s["mach"] for s in row["sections"]], rtol=1e-9)
    c = SEL.row_context(next(r for r in geom["rows"] if r["name"] == "hpt_stator_1"), tf)
    assert (c.mach_out > c.mach_in).all() and c.mass_flow > 0


def test_guardrails(geom, auto):
    rows = {r["row"]: r for r in auto["rows"]}
    w = "\n".join(auto["warnings"])
    for r in auto["rows"]:
        if r.get("diffusion_factor_max", 0) > 0.55:
            assert f"{r['row']}: Lieblein diffusion factor" in w
        if r["kind"] == "rotor":
            assert 20e6 < r["root_stress"] < 700e6 and r["root_stress_allowable"] > 300e6
        else:
            assert "root_stress" not in r
        lim = 0.6e-3 if r["component"] in ("hpt", "lpt") else 0.3e-3
        assert (min(r["te_thickness"]) < lim) == (f"{r['row']}: trailing edge" in w)
        assert (min(r["throat_margin"]) < 0) == (f"{r['row']}: passage chokes" in w)
    assert max(r.get("diffusion_factor_max", 0) for r in auto["rows"]) > 0.55      # the rear HPC is flagged
    # turbine throats are matched to the exit flow: gauging rule o = s cos(alpha2)
    v = rows["hpt_stator_1"]
    row = next(r for r in auto["geometry"]["rows"] if r["name"] == "hpt_stator_1")
    c = SEL.row_context(row, geom["throughflow"])
    o = [gp["throat"] for gp in v["generators"]]
    assert np.allclose(o, c.pitch * np.cos(np.radians(c.flow_out)), rtol=1e-9)
    # an over-fast, thin-edged rotor trips the structural guardrails
    hot = SEL.Guardrails(te_min_compressor=5e-3, materials=dict(SEL.GUARD.materials, fan=("test", 4430.0, 50e6)))
    row = next(r for r in auto["geometry"]["rows"] if r["name"] == "adaptive_fan_rotor_1")
    gr = SEL.row_guardrails(row, SEL.row_context(row, geom["throughflow"]), hot)
    assert any("centrifugal root stress" in q for q in gr["warnings"]) and any("trailing edge" in q for q in gr["warnings"])
    # root stress scales with speed squared
    c1 = SEL.row_context(row, geom["throughflow"])
    c2 = SEL.row_context(row, geom["throughflow"])
    c2.omega = 2 * c1.omega
    assert SEL.row_guardrails(row, c2)["root_stress"] == pytest.approx(4 * SEL.row_guardrails(row, c1)["root_stress"])
    # a blade far too thick for its passage chokes
    fat = dict(row, sections=[dict(s, tc=0.30) for s in row["sections"]])
    assert any("chokes before the design flow" in q for q in SEL.row_guardrails(fat, c1)["warnings"])


def test_compressor_seed_morph_hits_pressure_ratio_and_mass_flow(geom):
    res = SEL.morph_seed("nasa_stage_37", geom, "hpc_1")
    r = res["report"]["rotor"]
    row = next(q for q in geom["rows"] if q["name"] == "hpc_rotor_1")
    c = SEL.row_context(row, geom["throughflow"])
    assert r["converged"] and r["target_pressure_ratio"] == pytest.approx(c.stage_pr)
    assert r["pressure_ratio"] == pytest.approx(r["target_pressure_ratio"], rel=1e-6)
    assert r["target_mass_flow"] == pytest.approx(c.mass_flow)
    assert abs(r["incidence"][2]) < 1e-4 or r["incidence"][2] == pytest.approx(np.clip((r["mach"][2] - 0.8) / 0.4, 0, 1) * 3, abs=1e-4)
    assert abs(r["seed_pressure_ratio"] - r["target_pressure_ratio"]) > 0.05    # the seed alone was off
    assert max(abs(i) for i in r["seed_incidence"]) > max(abs(i) for i in r["incidence"])
    new = next(q for q in res["geometry"]["rows"] if q["name"] == "hpc_rotor_1")
    assert all(s["morphed"] and s["family"] == "mca" and s["catalogue"] == "nasa_stage_37" for s in new["sections"])
    assert "stator" in res["report"] and next(q for q in geom["rows"] if q["name"] == "hpc_rotor_1")["sections"][0].get("morphed") is None
    # the stator takes the morphed rotor's exit swirl without incidence
    st = next(q for q in res["geometry"]["rows"] if q["name"] == "hpc_stator_1")
    assert all(abs(s["flow_in"] - s["metal_in"]) < 1e-9 for s in st["sections"])
    # a user target: more pressure ratio at less flow
    res2 = SEL.morph_seed("nasa_stage_37", geom, "hpc_1", pressure_ratio=1.50, mass_flow=0.95 * c.mass_flow)
    r2 = res2["report"]["rotor"]
    assert r2["converged"] and r2["pressure_ratio"] == pytest.approx(1.50, rel=1e-6)
    assert np.mean(r2["camber_change"]) > np.mean(r["camber_change"])            # more work needs more camber
    assert max(r2["diffusion_factor"]) > max(r["diffusion_factor"])
    # out of reach: reported, not hidden
    res3 = SEL.morph_seed("nasa_stage_37", geom, "hpc_1", pressure_ratio=3.5)
    assert not res3["report"]["rotor"]["converged"] or any("diffusion factor" in w for w in res3["warnings"])
    assert any("did not reach" in w or "diffusion factor" in w for w in res3["warnings"])


def test_compressor_model_gradients():
    c = SEL.SimpleNamespace(span=jnp.linspace(0, 1, 5), k1=jnp.linspace(45, 62, 5), k2=jnp.linspace(10, 50, 5),
                            tc=jnp.linspace(0.08, 0.04, 5), sigma=jnp.linspace(1.9, 1.3, 5), u=jnp.linspace(250, 420, 5),
                            vx=170.0, flow_scale=1.0, alpha_in=jnp.zeros(5), tt=300.0, gam=1.4, cp=1004.7,
                            r=jnp.linspace(0.15, 0.25, 5), pitch=jnp.linspace(0.02, 0.035, 5), chord=0.04,
                            inc_design=jnp.zeros(5))
    f = lambda x: SEL.compressor_rotor_model(x, c)["pressure_ratio"]          # noqa: E731
    x = jnp.asarray([1.0, -2.0, 3.0, 0.5, 0.1])
    g = np.asarray(jax.grad(f)(x))
    for i in range(4):
        e = np.zeros(5)
        e[i] = 1e-5
        assert g[i] == pytest.approx((float(f(x + e)) - float(f(x - e))) / 2e-5, rel=1e-5, abs=1e-9)
    assert g[2] > 0 and g[3] > 0                                            # camber raises pressure ratio
    m = SEL.compressor_rotor_model(x, c)
    assert 1.1 < float(m["pressure_ratio"]) < 2.5 and 0.7 < float(m["efficiency"]) < 1.0


@pytest.mark.parametrize("entry,target", [("vki_ls89", "hpt_stator_1"), ("t106a", "lpt_rotor_1")])
def test_turbine_seed_morph(geom, entry, target):
    res = SEL.morph_seed(entry, geom, target)
    r = res["report"]
    row = next(q for q in geom["rows"] if q["name"] == target)
    c = SEL.row_context(row, geom["throughflow"])
    assert r["converged"]
    assert r["mass_flow"] == pytest.approx(r["target_mass_flow"], rel=1e-6) and r["target_mass_flow"] == pytest.approx(c.mass_flow)
    assert np.allclose(r["tc"], r["tc_seed"], rtol=0.03)                        # t/c kept
    assert r["throat_over_pitch"] == pytest.approx(np.mean(np.cos(np.radians(c.flow_out))), rel=0.05)
    new = next(q for q in res["geometry"]["rows"] if q["name"] == target)
    assert new["count"] == r["blades"] and new["catalogue"] == entry
    seed = r["seed"]
    assert new["chord"] / (2 * np.pi * np.mean(c.r) / new["count"]) == pytest.approx(1 / seed["pitch_to_chord"], rel=0.04)
    for s in new["sections"]:
        gen = G.generate("turbine", **s["generator"])
        up, lo = gen.coordinates(81)
        assert np.isfinite(np.asarray(up)).all()
        assert float(gen.throat) / float(gen.pitch) == pytest.approx(r["throat_over_pitch"], rel=1e-6)
        assert abs(s["metal_in"] - s["flow_in"]) < 1e-9                         # inlet angle follows the engine
    # less flow at the same expansion ratio closes the throat and turns the exit further
    res2 = SEL.morph_seed(entry, geom, target, mass_flow=0.9 * c.mass_flow)
    assert res2["report"]["throat_over_pitch"] == pytest.approx(0.9 * r["throat_over_pitch"], rel=1e-9)
    k = lambda q: abs(next(x for x in q["geometry"]["rows"] if x["name"] == target)["sections"][2]["metal_out"])   # noqa: E731
    assert k(res2) > k(res)
    # choked above the critical expansion ratio
    res3 = SEL.morph_seed(entry, geom, target, pressure_ratio=2.4)
    assert res3["report"]["choked"] and any("choked" in w for w in res3["warnings"])
    with pytest.raises(ValueError):
        SEL.morph_seed(entry, geom, "hpc_rotor_1")
    with pytest.raises(KeyError):
        SEL.morph_seed(entry, geom, "hpt_stator_9")


def test_catalogue_mode_and_endpoint(geom, tmp_path, monkeypatch):
    out = SEL.design_engine_blading(geom, "catalogue", seeds=[dict(entry="nasa_stage_37", target="hpc_1"),
                                                              dict(entry="t106a", target="lpt_rotor_1")])
    rows = {r["row"]: r for r in out["rows"]}
    assert rows["hpc_rotor_1"]["seeded"] == "nasa_stage_37" and rows["lpt_rotor_1"]["seeded"] == "t106a"
    assert rows["hpc_rotor_2"]["seeded"] is None and len(out["seeds"]) == 2
    assert set(rows["hpc_rotor_1"]["families"]) == {"mca"}
    with pytest.raises(ValueError):
        SEL.design_engine_blading(geom, "catalogue")
    with pytest.raises(ValueError):
        SEL.design_engine_blading(geom, "manual")
    monkeypatch.setenv("PROPULSION_CACHE", str(tmp_path))
    from fastapi.testclient import TestClient
    from propulsion_core import api
    c = TestClient(api.create_app())
    spec = json.loads(EngineSpec.preset("adaptive_supersonic").model_dump_json())
    r = c.post("/api/propulsion/design-blading", json=dict(spec=spec))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["mode"] == "auto" and len(d["rows"]) == len(geom["rows"]) and "generators" not in d["rows"][0]
    assert d["rules"]["dca_max"] == 1.05 and d["guardrails"]["df_limit"] == 0.55 and "hpt" in d["seed_hints"]
    r = c.post("/api/propulsion/design-blading",
               json=dict(spec=spec, mode="catalogue", generators=True,
                         seeds=[dict(entry="vki_ls89", target="hpt_stator_1", pressure_ratio=1.6)]))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["seeds"][0]["converged"] and d["seeds"][0]["target_pressure_ratio"] == 1.6
    assert next(q for q in d["rows"] if q["row"] == "hpt_stator_1")["seeded"] == "vki_ls89"
    assert c.post("/api/propulsion/design-blading", json=dict(spec=spec, mode="catalogue")).status_code == 422
    assert c.post("/api/propulsion/design-blading",
                  json=dict(spec=spec, mode="catalogue", seeds=[dict(entry="nope", target="hpc_1")])).status_code == 422
