"""Spec section 2: atmosphere, unified cycle outputs, throughflow."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from propulsion_core import PRESETS, Architecture, EngineSpec, analyze, size_engine
from propulsion_core.atmosphere import R_AIR, isa
from propulsion_core.cycle_jax import _cycle, full_params
from propulsion_core.throughflow_jax import (CONSTANTS, N_SPAN, Layout, cycle_throughflow_fn,
                                             throughflow_fn)


def test_cycle_alias():
    import propulsion_core.cycle as old
    import propulsion_core.cycle_jax as new
    assert old is new


# 1976 standard atmosphere table: altitude m, T K, P Pa, rho kg/m3
@pytest.mark.parametrize("h, t, p, rho", [
    (0, 288.15, 101325.0, 1.2250), (5000, 255.65, 54019.9, 0.73612),
    (11000, 216.65, 22632.1, 0.36392), (15000, 216.65, 12044.6, 0.19367),
    (20000, 216.65, 5474.89, 0.088035), (25000, 221.65, 2511.02, 0.039466)])
def test_isa_table(h, t, p, rho):
    T, P, RHO = (float(x) for x in isa(float(h)))
    assert T == pytest.approx(t, abs=0.01) and P == pytest.approx(p, rel=2e-4)
    assert RHO == pytest.approx(rho, rel=3e-4) and RHO == pytest.approx(P / (R_AIR * T))


def test_isa_is_smooth():
    hs = jnp.linspace(10000.0, 21000.0, 2201)
    d1 = jax.vmap(jax.grad(lambda a: isa(a)[0]))(hs)
    d2 = jax.vmap(jax.grad(jax.grad(lambda a: isa(a)[0])))(hs)
    assert np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))
    assert float(jnp.max(jnp.abs(jnp.diff(d1)))) < 2e-4          # no jump in lapse rate
    assert float(jnp.max(jnp.abs(jax.vmap(lambda a: isa(a)[0])(hs) - jnp.where(
        hs < 11000, 288.15 - 0.0065 * hs, jnp.where(hs < 20000, 216.65, 216.65 + 0.001 * (hs - 20000)))))) < 0.5
    # hydrostatic balance dp/dh = -rho g holds through the blended tropopause
    for h in (10800.0, 11000.0, 11200.0, 19900.0, 20100.0):
        dp = float(jax.grad(lambda a: isa(a)[1])(h))
        assert dp == pytest.approx(-float(isa(h)[2]) * 9.80665, rel=2e-3)
    assert float(isa(3000.0, 15.0)[0]) == pytest.approx(float(isa(3000.0)[0]) + 15.0)


def test_ram_recovery_mil_e_5007d():
    a = Architecture(streams=2, mixed=False)
    for m, want in [(0.8, 1.0), (1.0, 1.0), (1.5, 1 - 0.075 * 0.5 ** 1.35), (2.0, 0.925)]:
        o = analyze(a, {"mach": m, "alt": 11000.0, "pi_d": 1.0, "tt4": 1700.0, "precool_auto": 0.0})
        assert o["ram_recovery"] == pytest.approx(want, rel=1e-12)
        assert o["pt2"] == pytest.approx(o["pt0"] * want, rel=1e-12)
    g = jax.grad(lambda m: _cycle(a, {**{k: jnp.asarray(v) for k, v in full_params().items()}, "mach": m})["ram_recovery"])
    assert float(g(1.0)) == 0.0 and np.isfinite(float(g(1.0 + 1e-9)))


CASES = {k: (Architecture(**v["arch"]), v["params"]) for k, v in PRESETS.items()}
for _k in ("adaptive_supersonic", "supersonic_dash", "subsonic_cruise"):
    _a, _p, _ = EngineSpec.preset(_k).to_cycle()
    CASES[_k] = (_a, _p)


@pytest.mark.parametrize("key", list(CASES))
def test_thrust_is_sum_over_streams(key):
    """Fn = sum_s [mdot_e V_e + (P_e - P0) A_e] - mdot_0 V0, with choked and unchoked exits."""
    arch, params = CASES[key]
    o = analyze(arch, params)
    gross = sum(o[f"mdot{s}"] * o[f"v{s}"] + (o[f"pe{s}"] - o["p0"]) * o[f"a9_{s}"]
                for s in ("9", "19", "39") if f"mdot{s}" in o)
    assert gross - o["mdot"] * o["v0"] == pytest.approx(o["thrust"], rel=1e-10)
    assert o["mdot_core"] + o["mdot_byp2"] + o["mdot_byp3"] == pytest.approx(o["mdot"], rel=1e-12)
    air_out = sum(o[f"mdot{s}"] for s in ("9", "19", "39") if f"mdot{s}" in o)
    assert air_out == pytest.approx(o["mdot"] + o["fuel_flow"], rel=1e-12)
    assert o["dh_turb"] == pytest.approx(o["dh_hpc"] + o["dh_fan"] + o["dh_fan3"], rel=1e-10)
    for s in ("9", "19", "39"):
        if f"choke{s}" in o and arch.nozzle == "conv" and o[f"choke{s}"] >= 1:
            assert o[f"m{s}"] == pytest.approx(1.0) and o[f"pe{s}"] > o["p0"]      # choked: under-expanded
        if f"choke{s}" in o and o[f"choke{s}"] < 1:
            assert o[f"pe{s}"] == pytest.approx(o["p0"], rel=1e-9)                  # unchoked: matched


def test_third_stream_modulation_is_smooth():
    arch, p, _ = EngineSpec.preset("adaptive_supersonic").to_cycle()
    base = {k: jnp.asarray(v) for k, v in full_params(p).items()}
    f = lambda x: _cycle(arch, {**base, "third_stream_open": x})
    xs = jnp.linspace(0.0, 1.0, 41)
    out = jax.vmap(f)(xs)
    d = jax.vmap(jax.grad(lambda x: f(x)["specific_thrust"]))(xs)
    assert np.all(np.isfinite(d)) and np.all(np.asarray(d) < 0)       # opening it trades specific thrust
    assert np.all(np.diff(np.asarray(out["mdot"])) > 0)               # for mass flow at fixed thrust
    assert float(out["mdot_byp3"][0]) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(out["thrust"], 45e3, rtol=1e-10)


def _layout(arch, geom):
    s = geom["summary"]
    return Layout(arch.streams == 3, s["n_fan_front"], s["n_fan_rear"], s["n_hpc"], s["n_hpt"], s["n_lpt"])


@pytest.mark.parametrize("key", ["adaptive_3s", "hbpr_2s", "lbpr_2s"])
def test_throughflow_continuity_and_nesting(key):
    arch, params = CASES[key]
    p = full_params(params)
    g = size_engine(arch, p)
    tf, o = g["throughflow"], analyze(arch, p)
    st = {q["name"]: q for q in g["stations"]}
    # stage faces coincide with the stations the CAD contours pass through
    assert tf["fan_front"]["r_hub"][0] == pytest.approx(st["2"]["r_hub"]) and tf["fan_front"]["r_tip"][0] == pytest.approx(st["2"]["r_tip"])
    assert tf["hpc"]["r_hub"][0] == pytest.approx(st["25"]["r_hub"], rel=1e-9)
    assert tf["hpc"]["r_tip"][-1] == pytest.approx(st["3"]["r_tip"], rel=1e-9)
    assert tf["lpt"]["r_tip"][-1] == pytest.approx(st["5"]["r_tip"], rel=1e-9)
    R = lambda g_, cp: cp * (g_ - 1) / g_
    for comp, mdot, gam, r in [("hpc", o["mdot_core"], p["gamma_c"], R(p["gamma_c"], p["cp_c"])),
                               ("lpt", o["mdot_core"] * (1 + o["f"]), p["gamma_t"], R(p["gamma_t"], p["cp_t"]))]:
        d = {k: np.array(v) for k, v in tf[comp].items()}
        annulus = np.pi * (d["r_tip"] ** 2 - d["r_hub"] ** 2)
        m = d["mach"]
        t = d["tt"] / (1 + 0.5 * (gam - 1) * m * m)
        ps = d["pt"] / (1 + 0.5 * (gam - 1) * m * m) ** (gam / (gam - 1))
        flow = ps / (r * t) * m * np.sqrt(gam * r * t) * d["area"]     # rho * Vx * A at every face
        assert np.allclose(flow, mdot, rtol=1e-9)
        if comp == "hpc":
            assert np.allclose(annulus, d["area"], rtol=1e-9)
        else:
            assert np.allclose(d["r_tip"] - d["r_hub"], d["area"] / (np.pi * (d["r_tip"] + d["r_hub"])), rtol=1e-9)
    for comp in ("fan_front", "fan_rear", "hpc", "hpt", "lpt"):
        if comp not in tf:
            continue
        ch = np.array(tf[comp]["channels"])                 # (faces, 3 channels, hub/tip)
        assert ch.shape[1:] == (3, 2)
        assert np.all(ch[:, :, 1] >= ch[:, :, 0] - 1e-12)   # each channel has tip >= hub
        assert np.all(ch[:, 1, 0] >= ch[:, 0, 1] - 1e-12) and np.all(ch[:, 2, 0] >= ch[:, 1, 1] - 1e-12)   # nested
    # in the shared fan annulus the channel areas are in the ratio of the mass flows
    ch = np.array(tf["fan_front"]["channels"])[0]
    areas = ch[:, 1] ** 2 - ch[:, 0] ** 2
    assert areas / areas.sum() == pytest.approx(np.array([1, o["bpr"], o["bpr3"]]) / (1 + o["bpr"] + o["bpr3"]), abs=1e-9)
    assert tf["rpm_lp"] == pytest.approx(g["summary"]["rpm_lp"]) and tf["rpm_hp"] == pytest.approx(g["summary"]["rpm_hp"])


def test_free_vortex_angles():
    arch, params = CASES["adaptive_3s"]
    g = size_engine(arch, params)
    tf = g["throughflow"]
    for comp, turbine in [("fan_front", False), ("hpc", False), ("hpt", True), ("lpt", True)]:
        d = {k: np.array(v) for k, v in tf[comp].items()}
        n = len(d["psi"])
        assert d["beta1"].shape == (n, N_SPAN) and d["r"].shape == (n, N_SPAN)
        omega = tf["rpm_lp" if comp in ("fan_front", "lpt") else "rpm_hp"] * np.pi / 30
        u = omega * d["r"]
        vx = (d["phi"] * d["u_mean"])[:, None]
        tan = lambda a: np.tan(np.radians(a))
        if turbine:
            vt_in, vt_out = vx * tan(d["alpha2"]), vx * tan(d["beta2"]) + u
            assert np.allclose(vx * tan(d["beta1"]), vt_in - u)
            work = u * (vt_in - vt_out)
        else:
            vt_in, vt_out = vx * tan(d["alpha1"]), vx * tan(d["alpha2"])
            assert np.allclose(vx * tan(d["beta1"]), u - vt_in) and np.allclose(vx * tan(d["beta2"]), u - vt_out)
            work = u * (vt_out - vt_in)
        assert np.allclose(d["r"] * vt_in, (d["r"] * vt_in)[:, 2:3])          # r * V_theta constant
        assert np.allclose(d["r"] * vt_out, (d["r"] * vt_out)[:, 2:3])
        assert np.allclose(work, d["dh"][:, None], rtol=1e-9)                 # Euler work, same at every radius
        assert np.allclose(d["psi"], d["dh"] / d["u_mean"] ** 2)
        if not turbine:
            assert d["reaction"].min() >= 0.05 - 1e-9
    rot = next(r for r in g["rows"] if r["name"] == "adaptive_fan_rotor_1")
    assert rot["span"]["inlet"] == tf["fan_front"]["beta1"][0] and len(rot["span"]["r"]) == N_SPAN
    assert rot["span"]["stagger"][0] < rot["span"]["stagger"][-1]             # twist increases to the tip


def test_gradients_flow_cycle_to_throughflow():
    arch, params = CASES["adaptive_3s"]
    p = full_params(params)
    layout = _layout(arch, size_engine(arch, p))
    c = {k: jnp.asarray(v) for k, v in CONSTANTS.items()}
    run = cycle_throughflow_fn(arch, layout)
    pj = {k: jnp.asarray(v) for k, v in p.items()}
    pick = {"hpc_psi": lambda t: t["hpc"]["psi"][0], "fan_tip_beta1": lambda t: t["fan_front"]["beta1"][0, -1],
            "lpt_tip": lambda t: t["lpt"]["r_tip"][-1], "b3_outer": lambda t: t["hpc"]["channels"][0, 2, 1]}
    for name, f in pick.items():
        g = jax.grad(lambda q: f(run(q, c)[1]))(pj)
        for v in ("opr", "fpr", "tt4", "bpr3", "alt"):
            h = 1.0 if v == "alt" else 1e-5 * p[v]
            up = float(f(run({**pj, v: jnp.asarray(p[v] + h)}, c)[1]))
            dn = float(f(run({**pj, v: jnp.asarray(p[v] - h)}, c)[1]))
            assert float(g[v]) == pytest.approx((up - dn) / (2 * h), rel=1e-4, abs=1e-9), (name, v)
    # same function, called standalone on a finished cycle
    o = {k: jnp.asarray(v) for k, v in analyze(arch, p).items() if isinstance(v, float)}
    alone = throughflow_fn(layout)(o, pj, c)
    assert float(alone["hpc"]["psi"][0]) == pytest.approx(float(run(pj, c)[1]["hpc"]["psi"][0]))
