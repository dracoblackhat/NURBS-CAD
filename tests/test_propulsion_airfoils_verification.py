"""Verification suite of the airfoils spec (section 5): catalogue loading and
scaling, generator geometry and differentiability, spanwise family transition
with a watertight STEP export, and the two wizard endpoints."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from propulsion_core import EngineSpec, cad_ocp as cad
from propulsion_core.airfoils import catalogue as C, generators as G, selector as SEL


@pytest.fixture(scope="module")
def geom():
    return EngineSpec.preset("adaptive_supersonic").design()["geometry"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["PROPULSION_CACHE"] = str(tmp_path_factory.mktemp("cache"))
    from fastapi.testclient import TestClient
    from propulsion_core import api
    return TestClient(api.create_app())


def _simple(p):
    p = np.asarray(p)
    n = len(p)
    a, b = p, np.roll(p, -1, 0)

    def ccw(u, v, w):
        return (w[..., 1] - u[..., 1]) * (v[..., 0] - u[..., 0]) > (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
    j = np.arange(n)
    for i in range(n):
        far = (np.abs(j - i) > 1) & (np.abs(j - i) < n - 1)
        if ((ccw(a[i], a[j], b[j]) != ccw(b[i], a[j], b[j])) & (ccw(a[i], b[i], a[j]) != ccw(a[i], b[i], b[j])) & far).any():
            return False
    return True


# ------------------------------------------------- catalogue: loading
@pytest.mark.parametrize("name,blades,stations", [("NASA_ROTOR_37", 36, 11), ("NASA_ROTOR_67", 22, 13)])
def test_nasa_rotor_tables_load(name, blades, stations):
    e = C.get(name)                                                      # ids are case-insensitive
    assert e.id == name.lower() and C.resolve(name) == name.lower()
    t = C.table_stations(name, "rotor")
    assert t["blades"] == blades and len(t["r"]) == stations and t["provenance"] == "published"
    chk = C.check_table(name, "rotor")
    assert chk["ok"] and not t["filled"] and not t["derived"]
    assert np.all(np.diff(t["r"]) > 0) and np.all(t["stagger"][1:] >= t["stagger"][:-1] - 1e-9)   # hub -> tip, closing
    assert np.allclose(t["camber"], t["kappa_in"] - t["kappa_out"], atol=0.15)
    assert np.allclose(t["solidity"], blades * t["chord"] / (2 * np.pi * 0.5 * (t["r_in"] + t["r_out"])), rtol=0.015)


def test_nasa_rotor_design_data():
    r37, r67 = C.get("NASA_ROTOR_37"), C.get("NASA_ROTOR_67")
    assert r37.design["rotor_pressure_ratio"].value == pytest.approx(2.106)
    assert r37.design["mass_flow"].value == pytest.approx(20.19, abs=0.01)
    assert r37.design["tip_speed"].value == pytest.approx(454.0, abs=1.0)
    assert r67.design["rotor_pressure_ratio"].value == pytest.approx(1.63, abs=0.01)
    assert r67.design["mass_flow"].value == pytest.approx(33.25, abs=0.01)
    assert r67.design["tip_speed"].value == pytest.approx(429.0, abs=1.0)
    for e in (r37, r67):
        assert e.references and all(v.source for v in e.design.values())


def test_cascades_and_e3_load():
    ls, t106 = C.get("VKI_LS89"), C.get("T106A")
    assert ls.cascade.pitch_to_chord == pytest.approx(0.85) and ls.design["chord"].value == pytest.approx(67.647)
    assert ls.design["stagger"].value == pytest.approx(55.0)
    assert t106.cascade.pitch_to_chord == pytest.approx(0.799) and t106.cascade.exit_mach_design == pytest.approx(0.59)
    assert t106.design["inlet_angle"].value == pytest.approx(37.7) and t106.design["exit_angle"].value == pytest.approx(63.2)
    for name in ("VKI_LS89", "T106A"):
        prof = C.cascade_profile(name)
        xy = np.asarray(prof["coordinates"])
        assert xy.shape[1] == 2 and len(xy) >= 100 and prof["provenance"] in ("reconstructed", "published", "user")
    e3 = C.group("NASA_E3")
    assert {e.id for e in e3} == {"ge_e3_fan", "ge_e3_hpc", "ge_e3_hpt", "ge_e3_lpt"}
    for e in e3:
        assert e.flowpath is not None and C.flowpath_preset(e.id)
    assert C.flowpath_preset("ge_e3_hpc") == dict(hpc_stages=10)
    spec = EngineSpec.preset("subsonic_cruise").model_copy(update={**C.flowpath_preset("ge_e3_hpc"),
                                                                    **C.flowpath_preset("ge_e3_lpt")})
    assert spec.hpc_stages == 10 and spec.design()["geometry"]["summary"]["n_hpc"] == 10
    with pytest.raises(KeyError):
        C.get("NASA_ROTOR_99")
    with pytest.raises(KeyError):
        C.group("rolls")


# ------------------------------------------------- catalogue: scaling
@pytest.mark.parametrize("name,target", [("NASA_ROTOR_37", "hpc_rotor_1"), ("NASA_ROTOR_67", "adaptive_fan_rotor_1")])
def test_nasa_rotor_scaling_keeps_similarity(geom, name, target):
    res = C.instantiate_catalogue_stage(name, geom, target)
    row = res["rows"]["rotor"]
    old = next(r for r in geom["rows"] if r["name"] == target)
    rep = res["similarity"]["rotor"]
    assert row["catalogue"] == name.lower()
    assert row["r_hub"] == old["r_hub"] and row["r_tip"] == old["r_tip"]         # the engine annulus is kept
    assert row["cax"] == pytest.approx(old["cax"])                               # fills the axial slot
    assert rep["solidity_mid"] == pytest.approx(rep["solidity_mid_catalogue"], rel=0.03)   # count from solidity
    assert rep["scale"] == pytest.approx(row["chord"] / np.mean(C.table_stations(name, "rotor")["chord"]))
    # angles, t/c and solidity trend are the catalogue's, mapped by span fraction
    t = C.table_stations(name, "rotor")
    spans = [s["span"] for s in row["sections"]]
    assert np.allclose([s["metal_in"] for s in row["sections"]], np.interp(spans, t["span"], t["kappa_in"]), atol=1e-9)
    assert np.allclose([s["tc"] for s in row["sections"]], np.interp(spans, t["span"], t["tc"]), atol=1e-12)
    # aspect-ratio fit keeps the rig's aspect ratio instead
    res2 = C.instantiate_catalogue_stage(name, geom, target, fit="aspect_ratio")
    r2 = res2["similarity"]["rotor"]
    assert r2["aspect_ratio"] == pytest.approx(r2["aspect_ratio_catalogue"], rel=1e-6)
    assert next(r for r in geom["rows"] if r["name"] == target).get("catalogue") is None   # input untouched


@pytest.mark.parametrize("name,target", [("VKI_LS89", "hpt_stator_1"), ("T106A", "lpt_rotor_1")])
def test_cascade_scaling_into_a_turbine_row(geom, name, target):
    res = SEL.morph_seed(name, geom, target)
    r, row = res["report"], next(q for q in res["geometry"]["rows"] if q["name"] == target)
    cas = C.get(name).cascade
    pitch = 2 * np.pi * np.mean([s["r"] for s in row["sections"]]) / row["count"]
    assert pitch / row["chord"] == pytest.approx(cas.pitch_to_chord, rel=0.04)   # pitch/chord kept
    assert r["converged"] and r["mass_flow"] == pytest.approx(r["target_mass_flow"], rel=1e-6)
    assert row["catalogue"] == name.lower()


# ------------------------------------------------- generators
GENS = dict(NACA65=G.NACA65Generator.from_flow(50.0, 28.0, 1.2, 0.08), CDA=G.CDAGenerator.design(48.0, 12.0, 0.07),
            DCA=G.DCAGenerator(55.0, 40.0, 0.05), MCA=G.MCAGenerator(62.0, 63.5, 50.0, 0.04, 1.0, 0.55, 0.50),
            TurbineCascade=G.TurbineCascadeGenerator.design(40.0, -66.0, 0.028, 0.03, 0.07))


@pytest.mark.parametrize("name", list(GENS))
def test_generator_closed_simple_and_differentiable(name):
    g = GENS[name]
    up, lo = g.coordinates(141)
    assert up.dtype == jnp.float64 and lo.dtype == jnp.float64
    assert np.array_equal(np.asarray(up[0]), np.asarray(lo[0])) and np.array_equal(np.asarray(up[-1]), np.asarray(lo[-1]))
    loop = np.asarray(g.loop(141))
    assert np.isfinite(loop).all() and _simple(loop)                    # closed and non-self-intersecting
    # jax.grad of a scalar of the outline with respect to every parameter, checked by finite differences
    f = lambda q: G.area(*q.coordinates(81))                            # noqa: E731
    grad = jax.grad(f)(g)
    n_checked = 0
    for fld in g._fields:
        v = getattr(g, fld)
        if v is None:
            continue
        gv = np.asarray(getattr(grad, fld), float)
        assert gv.dtype == np.float64 and np.isfinite(gv).all(), fld
        v = np.asarray(v, float)
        h = 1e-6 * max(1.0, float(np.abs(v).max()))
        e = np.zeros_like(v)
        e.flat[0] = h
        fd = (float(f(g._replace(**{fld: v + e}))) - float(f(g._replace(**{fld: v - e})))) / (2 * h)
        assert gv.flat[0] == pytest.approx(fd, rel=5e-5, abs=1e-9), fld
        n_checked += 1
    assert n_checked >= 5
    assert np.isfinite(float(jax.jit(jax.grad(lambda q: jnp.sum(q.coordinates(81)[0] ** 2)))(g).chord
                             if hasattr(g, "chord") else jax.jit(jax.grad(lambda q: jnp.sum(q.coordinates(81)[0] ** 2)))(g).axial_chord))


# ------------------------------- spanwise transition and STEP on a transonic fan
def test_transonic_fan_hub_to_tip_transition_and_step(geom, tmp_path):
    out = SEL.design_engine_blading(geom, guardrails=False)
    rows = {r["row"]: r for r in out["rows"]}
    fan = rows["adaptive_fan_rotor_1"]
    assert fan["mach_rel"][0] < 0.80 and fan["mach_rel"][-1] >= 1.05               # transonic stage
    assert fan["families"][0] in ("naca65", "cda") and fan["families"][-1] == "mca"
    order = dict(naca65=0, cda=1, dca=2, mca=3)
    assert [order[f] for f in fan["families"]] == sorted(order[f] for f in fan["families"])   # monotone hub -> tip
    assert "dca" in fan["families"]
    g2 = out["geometry"]
    parts = []
    for name in ("adaptive_fan_rotor_1", "adaptive_fan_stator_1"):
        row = dict(next(r for r in g2["rows"] if r["name"] == name), blisk=False, shroud=False)
        blade = cad._blade(row, "auto")
        assert blade.isValid() and len(blade.Solids()) == 1 and blade.Shells()[0].wrapped.Closed()
        parts.append(cad.Part(cad.part_name(row), "fan", blade, "#3d6fa5", "Ti-6Al-4V", row["spool"], 3,
                              dict(kind="rotor" if row["kind"] == "rotor" else "vane_ring", stage=1)))
    assert all(c["watertight"] for c in cad.check_parts(parts))
    f = cad.export_step_labeled(parts, tmp_path / "fan_stage.step", blades="all")
    bodies = cad.read_step_bodies(f)
    assert len(bodies) == 6 and all(s.isValid() and s.Volume() > 0 for _, s in bodies)
    labels = [n for n, _ in bodies]
    assert "adaptive_fan_1_001" in labels and "adaptive_fan_vane_ring_1_003" in labels
    assert all(len(s.Shells()) == 1 and s.Shells()[0].wrapped.Closed() for _, s in bodies)     # watertight after the round trip
    assert bodies[0][1].Volume() == pytest.approx(parts[0].shape.Volume(), rel=5e-3)


# ------------------------------------------------- endpoints
def test_catalogue_endpoint(client):
    d = client.get("/api/propulsion/catalogue").json()
    ids = {e["id"] for e in d["entries"]}
    assert {"nasa_rotor_37", "nasa_rotor_67", "nasa_stage_35", "nasa_stage_37", "vki_ls89", "t106a", "t106c",
            "ge_e3_fan", "ge_e3_hpc", "ge_e3_hpt", "ge_e3_lpt"} <= ids and d["count"] == len(ids)
    assert set(d["groups"]) == {"nasa_rotors", "nasa_stages", "nasa_e3", "vki", "t106"}
    assert [g["id"] for g in d["generators"]] == ["naca65", "cda", "dca", "mca", "turbine"]
    assert d["generators"][2]["name"] == "DCAGenerator" and "kappa1" in d["generators"][2]["fields"]
    r37 = next(e for e in d["entries"] if e["id"] == "nasa_rotor_37")
    assert r37["design"]["rotor_pressure_ratio"]["value"] == pytest.approx(2.106) and r37["has"]["surrogate"]
    assert next(e for e in d["entries"] if e["id"] == "ge_e3_hpc")["flowpath"]["engine"] == dict(hpc_stages=10)
    assert next(e for e in d["entries"] if e["id"] == "t106a")["cascade"]["pitch_to_chord"] == pytest.approx(0.799)
    assert d["rules"]["dca_max"] == 1.05


def test_preview_airfoil_endpoint(client):
    url = "/api/propulsion/preview-airfoil"
    d = client.post(url, json=dict(flow_in=62, flow_out=50, mach=1.3, solidity=1.3, span=1.0, n=101)).json()
    assert d["family"] == "mca" and d["generator"] == "MCAGenerator" and d["closed"]
    up, lo, cam = np.array(d["upper"]), np.array(d["lower"]), np.array(d["camber_line"])
    assert up.shape == lo.shape == (101, 2) and np.array_equal(up[0], lo[0]) and np.array_equal(up[-1], lo[-1])
    assert len(d["outline"]) == 200 and _simple(d["outline"])
    assert cam.shape == (101, 2)
    th = d["thickness"]
    assert len(th["x_over_c"]) == len(th["t_over_c"]) == 101 and th["max"] == pytest.approx(d["metadata"]["tc"], rel=0.03)
    assert 0.3 < th["at"] < 0.7 and th["t_over_c"][0] < 0.01 and min(np.diff(th["x_over_c"])) >= 0
    m = d["metadata"]
    assert m["mach"] == 1.3 and 0.2 < m["diffusion_factor"] < 0.6 and m["diffusion_ok"] and m["selected_by"] == "mach_and_loading"
    assert m["metal_in"] - m["metal_out"] == pytest.approx(m["camber"]) and "de_haller" in m
    # family follows the Mach number; an overloaded section is flagged
    assert client.post(url, json=dict(flow_in=45, flow_out=20, mach=0.5)).json()["family"] in ("naca65", "cda")
    assert client.post(url, json=dict(flow_in=55, flow_out=40, mach=0.9)).json()["family"] == "dca"
    hot = client.post(url, json=dict(flow_in=60, flow_out=10, mach=0.6, solidity=0.8)).json()
    assert hot["metadata"]["diffusion_factor"] > 0.55 and not hot["metadata"]["diffusion_ok"]
    # turbine and explicit generator parameters
    t = client.post(url, json=dict(flow_in=30, flow_out=-65, mach=0.4, turbine=True)).json()
    assert t["family"] == "turbine" and "zweifel" in t["metadata"] and t["properties"]["throat"] > 0
    e = client.post(url, json=dict(family="dca", chord=0.05, params=dict(kappa1=50, kappa2=30, tc=0.06))).json()
    assert e["parameters"]["chord"] == 0.05 and e["thickness"]["max"] == pytest.approx(0.06, rel=5e-3)
    assert e["properties"]["stagger"] == pytest.approx(40.0)
    assert client.post(url, json=dict(family="auto")).status_code == 422
    assert client.post(url, json=dict(family="mca", params=dict(foo=1.0))).status_code == 422
    assert client.post(url, json=dict(family="wing")).status_code == 422
