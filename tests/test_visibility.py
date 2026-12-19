"""Radar visibility engine, stealth goals and joint shape + thickness optimisation."""

import json
import math

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.test_util import check_grads

from cem_shape_opt import curved_cem as cc
from cem_shape_opt import materials as mt
from cem_shape_opt import shape_optimizer as so
from cem_shape_opt import visibility as vis
from cem_shape_opt.cad_io import make_default_shell

AZ = np.arange(-20, 21, 10.0)


# ------------------------------------------------------------ range equation


def test_units():
    assert float(vis.to_meters(1.0, "NM")) == 1852.0
    assert float(vis.to_meters(2.5, "km")) == 2500.0
    assert float(vis.to_meters(7.0, "m")) == 7.0
    assert float(vis.from_meters(1852.0 * 3, "nmi")) == pytest.approx(3.0)
    assert float(vis.from_meters(1500.0, "km")) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        vis.to_meters(1.0, "miles")


def test_monostatic_range_equation_closed_form():
    r = vis.RadarProfile(peak_power_w=1e6, gain_db=30.0, freq_hz=3e9, losses_db=0.0, noise_figure_db=0.0,
                         bandwidth_hz=1e6, snr_min_db=10.0)
    lam, R, sig = vis.C0 / 3e9, 1e5, 2.0
    pr = 1e6 * 1e3**2 * lam**2 * sig / ((4 * math.pi) ** 3 * R**4)
    assert float(vis.received_power(sig, R, r)) == pytest.approx(pr, rel=1e-12)
    assert float(vis.received_power_dbm(sig, R, r)) == pytest.approx(10 * math.log10(pr) + 30, abs=1e-9)
    n = 1.380649e-23 * 290.0 * 1e6
    assert float(vis.noise_power(r)) == pytest.approx(n, rel=1e-12)
    assert float(r.noise_power_dbm) == pytest.approx(-113.98, abs=0.01)  # kTB at 1 MHz
    assert float(vis.snr_db(sig, R, r)) == pytest.approx(10 * math.log10(pr / n), abs=1e-9)
    # losses, noise figure and integration gain enter in dB
    r2 = r.with_(losses_db=5.0, noise_figure_db=3.0, integration_gain_db=12.0)
    assert float(vis.snr_db(sig, R, r2) - vis.snr_db(sig, R, r)) == pytest.approx(12 - 5 - 3, abs=1e-9)
    # R^4: 12.04 dB per doubling of range; sigma: dB for dB; wavelength^2
    assert float(vis.snr_db(sig, R, r) - vis.snr_db(sig, 2 * R, r)) == pytest.approx(40 * math.log10(2), abs=1e-9)
    assert float(vis.snr_db(10 * sig, R, r) - vis.snr_db(sig, R, r)) == pytest.approx(10.0, abs=1e-9)
    assert float(vis.snr_db(sig, R, r, freqs=1.5e9) - vis.snr_db(sig, R, r)) == pytest.approx(20 * math.log10(2),
                                                                                          abs=1e-9)


def test_rmax_and_threshold_are_inverses_in_all_units():
    r = vis.get_radar("surveillance")
    sig = np.array([1e-3, 0.1, 5.0])
    rm = np.asarray(vis.max_detection_range(sig, r))
    assert np.allclose(np.asarray(vis.detection_margin_db(sig, rm, r)), 0.0, atol=1e-9)
    assert np.allclose(np.asarray(vis.sigma_threshold(rm, r)), sig, rtol=1e-10)
    assert rm[2] / rm[0] == pytest.approx((5.0 / 1e-3) ** 0.25)  # R_max ~ sigma^(1/4)
    # 1 m^2 against each preset: plausible free-space figures, ordered as expected
    r1 = {n: float(vis.max_detection_range(1.0, vis.get_radar(n))) for n in vis.RADAR_PRESETS}
    assert 200e3 < r1["surveillance"] < 500e3 and 50e3 < r1["airborne"] < 150e3 and 100e3 < r1["naval"] < 300e3
    # margin shifts the threshold
    assert float(vis.sigma_threshold_dbsm(1e5, r, margin_db=6.0) - vis.sigma_threshold_dbsm(1e5, r)) == \
        pytest.approx(-6.0)
    assert float(vis.max_detection_range(1.0, r, margin_db=12.0412)) == pytest.approx(r1["surveillance"] / 2,
                                                                                    rel=1e-4)


def test_bistatic_equation():
    r = vis.get_radar("naval")
    # equal legs and one antenna -> monostatic
    assert float(vis.snr_db(0.3, 4e4, r, rx_range_m=4e4)) == pytest.approx(float(vis.snr_db(0.3, 4e4, r)))
    # R_t^2 R_r^2 and separate receive gain
    rb = r.with_(rx_gain_db=float(r.gain_db) - 10.0)
    d = float(vis.snr_db(0.3, 8e4, rb, rx_range_m=2e4) - vis.snr_db(0.3, 4e4, r, rx_range_m=4e4))
    assert d == pytest.approx(-10.0, abs=1e-9)  # same range product, 10 dB less receive gain
    # receiver range limit for a fixed transmitter range
    rr = float(vis.max_detection_range(0.3, rb, tx_range_m=8e4))
    assert float(vis.detection_margin_db(0.3, 8e4, rb, rx_range_m=rr)) == pytest.approx(0.0, abs=1e-9)
    assert math.sqrt(rr * 8e4) == pytest.approx(float(vis.max_detection_range(0.3, rb)))


def test_profiles_presets_and_files(tmp_path):
    assert set(vis.RADAR_PRESETS) == {"surveillance", "airborne", "naval"}
    assert vis.get_radar("long-range") is vis.RADAR_PRESETS["surveillance"]
    r = vis.get_radar("airborne:pt_kw=20,snr_min_db=10,f_ghz=9.5")
    assert (r.peak_power_w, r.snr_min_db, r.freq_hz) == (2e4, 10.0, 9.5e9)
    assert vis.get_radar("naval", bandwidth_mhz=5).bandwidth_hz == 5e6
    c = vis.RadarProfile.from_dict(dict(name="x", pt_dbm=80.0, gain_dbi=30, wavelength_m=0.03, nf_db=5,
                                        loss_db=4, b_khz=500, snr_min=12, rx_gain_db=20))
    assert c.peak_power_w == pytest.approx(1e5) and c.freq_hz == pytest.approx(vis.C0 / 0.03)
    assert c.bandwidth_hz == 5e5 and float(c.gain_product) == pytest.approx(1e5)
    with pytest.raises(ValueError):
        vis.RadarProfile.from_dict(dict(antenna_colour="grey"))
    with pytest.raises(ValueError):
        vis.get_radar("submarine")
    p = tmp_path / "my_radar.json"
    p.write_text(json.dumps(dict(radar=dict(preset="naval", pt_kw=500, snr_min_db=11))))
    f = vis.load_radar(str(p))
    assert f.peak_power_w == 5e5 and f.snr_min_db == 11.0 and f.freq_hz == 3e9 and f.name == "my_radar"
    y = tmp_path / "r.yaml"
    y.write_text("pt_kw: 50\ngain_db: 33\nf_ghz: 5.6\nlosses_db: 5\nnoise_figure_db: 3\nbandwidth_mhz: 2\n"
                 "snr_min_db: 12\n")
    assert vis.load_radar(str(y)).bandwidth_hz == 2e6
    assert "surveillance" in vis.list_radars()


# ------------------------------------------------------------------- reports


def test_report_values_status_and_tables():
    r = vis.get_radar("airborne")
    rng = np.random.default_rng(0)
    sig = 10 ** rng.uniform(-3, 0, size=(2, 9, 2))
    f = np.array([9e9, 10e9])
    az = np.linspace(-40, 40, 9)
    rep = vis.evaluate_visibility(sig, r, [10, 30, 60, 120], unit="NM", freqs=f, az=az, el=np.zeros(9),
                                  pols=("HH", "VV"))
    assert rep.pr_dbm.shape == rep.snr_db.shape == rep.margin_db.shape == rep.status.shape == (2, 9, 2, 4)
    assert np.allclose(rep.ranges_m, np.array([10, 30, 60, 120]) * 1852.0)
    assert np.allclose(rep.ranges_nm, [10, 30, 60, 120]) and np.allclose(rep.ranges_km, rep.ranges_m / 1e3)
    # element check against the scalar functions, wavelength from the RCS frequency
    i = (1, 4, 0, 2)
    assert rep.snr_db[i] == pytest.approx(float(vis.snr_db(sig[1, 4, 0], 60 * 1852.0, r, freqs=10e9)))
    assert rep.pr_dbm[i] - rep.snr_db[i] == pytest.approx(rep.noise_dbm - float(r.integration_gain_db))
    assert np.allclose(rep.margin_db, rep.snr_db - 13.0)
    # status bands
    assert set(np.unique(rep.status)) <= {"DETECTED", "MARGINAL", "UNDETECTED"}
    assert np.all(rep.status[rep.margin_db >= 3] == "DETECTED")
    assert np.all(rep.status[rep.margin_db <= -3] == "UNDETECTED")
    assert np.all(rep.status[np.abs(rep.margin_db) < 3] == "MARGINAL")
    assert list(vis.classify([5.0, 0.5, -2.9, -3.0], 3.0)) == ["DETECTED", "MARGINAL", "MARGINAL", "UNDETECTED"]
    # R_max per element and in all units; margin is zero there
    assert rep.rmax_m.shape == (2, 9, 2)
    assert np.allclose(rep.rmax("km") * 1e3, rep.rmax_m) and np.allclose(rep.rmax("NM") * 1852.0, rep.rmax_m)
    assert float(vis.detection_margin_db(sig[0, 3, 1], rep.rmax_m[0, 3, 1], r, freqs=9e9)) == pytest.approx(0, abs=1e-9)
    # margin sign agrees with R vs R_max everywhere
    assert np.all((rep.margin_db >= 0) == (rep.ranges_m <= rep.rmax_m[..., None]))
    # summary rows: worst aspect is the peak RCS; detection fraction falls with range
    rows = rep.summary("peak")
    assert len(rows) == 2 * 4
    assert rows[0]["sigma_dbsm"] == pytest.approx(10 * np.log10(sig[0].max()))
    assert rows[0]["rmax_m"] == pytest.approx(rep.rmax_m[0].max())
    assert rows[0]["rmax_nm"] * 1852.0 == pytest.approx(rows[0]["rmax_m"]) == pytest.approx(rows[0]["rmax_km"] * 1e3)
    fr = [x["detected_fraction"] for x in rows[:4]]
    assert fr == sorted(fr, reverse=True)
    assert rep.summary("mean")[0]["sigma_dbsm"] < rows[0]["sigma_dbsm"]
    # angular sectors
    secs = rep.rmax_summary(az_sectors=[(-40, 0), (0, 40)])
    assert len(secs) == 2 * 2 and secs[0]["n_aspects"] == 5
    assert secs[0]["rmax_peak_m"] == pytest.approx(rep.rmax_m[0, :5].max())
    assert secs[0]["rmax_peak_km"] >= secs[0]["rmax_mean_km"] >= 0
    assert rep.worst_rmax("m") == pytest.approx(rep.rmax_m.max())
    txt = rep.table(az_sectors=[(-40, 0), (0, 40)])
    for word in ("R (km)", "R (NM)", "R (m)", "Pr (dBm)", "SNR (dB)", "Margin", "Maximum detection range",
                 "az -40..0"):
        assert word in txt
    assert any(s in txt for s in ("DETECTED", "MARGINAL"))
    json.dumps(rep.to_dict())
    with pytest.raises(ValueError):
        vis.evaluate_visibility(sig, r, [0.0], freqs=f)


def test_report_from_rcs_result_and_bistatic():
    shell = make_default_shell(600, 300, 150)
    res = cc.monostatic_rcs(shell, [3e9, 10e9], AZ, 0.0, length_scale=1e-3, order=4)
    rep = vis.evaluate_visibility(res, "naval", [5e3, 2e4, 1e5], unit="m")
    assert rep.sigma.shape == (2, 5, 2) and rep.pols == ["HH", "VV"] and np.allclose(rep.az, AZ)
    assert np.allclose(rep.sigma[..., 1], res.pol("VV").reshape(2, -1))
    assert np.all(np.diff(rep.snr_db, axis=-1) < 0)
    # radar frequency instead of the RCS frequencies
    rep_r = vis.evaluate_visibility(res, "naval", [5e3], unit="m", use_radar_frequency=True)
    assert np.allclose(rep_r.freqs, 3e9) and np.allclose(rep_r.snr_db[0], rep.snr_db[0, ..., :1])
    # bistatic: receiver ranges with a fixed transmitter leg
    b = cc.bistatic_rcs(shell, [3e9], 0.0, 0.0, AZ, 0.0, length_scale=1e-3, order=4)
    rb = vis.evaluate_visibility(b, "naval", [10, 20], unit="km", tx_range=40)
    assert rb.bistatic and rb.tx_range_m == 4e4
    assert rb.snr_db[0, 2, 0, 1] == pytest.approx(float(vis.snr_db(rb.sigma[0, 2, 0], 4e4, rb.radar, freqs=3e9,
                                                                 rx_range_m=2e4)))
    assert float(vis.detection_margin_db(rb.sigma[0, 2, 0], 4e4, rb.radar, freqs=3e9,
                                         rx_range_m=rb.rmax_m[0, 2, 0])) == pytest.approx(0.0, abs=1e-9)
    row = rb.summary("peak")[1]
    assert row["snr_db"] == pytest.approx(rb.snr_db[0, ..., 1].max())
    rb2 = vis.evaluate_visibility(b, "naval", [40, 40], unit="km", rx_ranges=[10, 20])
    assert np.allclose(rb2.snr_db, rb.snr_db)
    assert "bistatic" in rb.table()


# ------------------------------------------------------- differentiability


def test_range_equation_is_differentiable():
    r = vis.get_radar("airborne")
    g = float(jax.grad(lambda s: vis.snr_db(s, 5e4, r))(0.2))
    assert g == pytest.approx(10 / (math.log(10) * 0.2), rel=1e-10)
    dR = float(jax.grad(lambda s: vis.max_detection_range(s, r))(0.2))
    assert dR == pytest.approx(0.25 * float(vis.max_detection_range(0.2, r)) / 0.2, rel=1e-10)
    # w.r.t. radar parameters: +1 dB of power = +1 dB of SNR
    dP = float(jax.grad(lambda p: vis.snr_db(0.2, 5e4, r.with_(peak_power_w=p)))(1e4))
    assert dP == pytest.approx(10 / (math.log(10) * 1e4), rel=1e-9)
    f = jax.jit(lambda s: vis.snr_db(s, jnp.array([1e4, 5e4]), r))
    assert np.asarray(f(jnp.asarray(0.2))).shape == (2,)


@pytest.mark.parametrize("aggregate", ["each", "max", "mean"])
def test_stealth_goal_penalty(aggregate):
    r = vis.get_radar("surveillance")
    f = np.array([1.2e9, 1.4e9])
    goal = vis.StealthGoal(r, 150.0, "km", aggregate=aggregate, softness_db=0.0)
    thr = np.asarray(vis.sigma_threshold(150e3, r, freqs=f))  # (F,)
    assert np.allclose(np.asarray(goal.limit_dbsm(f))[0], 10 * np.log10(thr))
    quiet = np.broadcast_to(thr[:, None, None] * 0.5, (2, 6, 2))
    loud = quiet * np.array([1, 1, 1, 40, 1, 1])[None, :, None]
    assert float(goal.penalty(quiet, f)) == 0.0 and goal.satisfied(quiet, f)
    assert float(goal.penalty(loud, f)) > 0 and not goal.satisfied(loud, f)
    assert float(goal.penalty(loud * 4, f)) > float(goal.penalty(loud, f))
    # the excess is the detection margin at the goal range
    ex = np.asarray(vis.StealthGoal(r, 150.0, "km", softness_db=0.0).excess_db(loud, f))[0]
    mg = np.asarray(vis.detection_margin_db(loud, 150e3, r, freqs=f[:, None, None])).reshape(2, -1)
    assert np.allclose(ex, mg)
    assert goal.worst_excess_db(loud, f) == pytest.approx(
        mg.max() if aggregate != "mean" else 10 * np.log10(loud.reshape(2, -1).mean(1) / thr).max())
    # a required margin tightens the limit by the same amount
    g6 = vis.StealthGoal(r, 150.0, "km", margin_db=6.0, aggregate=aggregate)
    assert g6.worst_excess_db(loud, f) == pytest.approx(goal.worst_excess_db(loud, f) + 6.0)
    # undetected at R0 implies undetected farther out: larger goal range, smaller penalty
    far = vis.StealthGoal(r, 300.0, "km", aggregate=aggregate, softness_db=0.0)
    assert float(far.penalty(loud, f)) < float(goal.penalty(loud, f))
    # nautical miles
    nm = vis.StealthGoal(r, 150.0 / 1.852, "NM", aggregate=aggregate, softness_db=0.0)
    assert float(nm.penalty(loud, f)) == pytest.approx(float(goal.penalty(loud, f)), rel=1e-9)
    # smooth version: exact AD gradient, non-zero just inside the limit
    soft = vis.StealthGoal(r, 150.0, "km", aggregate=aggregate)
    x = jnp.asarray(np.log(loud * np.random.default_rng(1).uniform(0.5, 2, loud.shape)))
    check_grads(lambda v: soft.penalty(jnp.exp(v), f), (x,), order=1, modes=["rev"], atol=1e-5, rtol=1e-5)
    assert float(soft.penalty(quiet * 1.9, f)) > 0
    assert "undetected" in goal.describe() and "150 km" in goal.describe()


def test_custom_sigma_goal_curves():
    f = np.array([3e9])
    sig = np.full((1, 4, 1), 10 ** (-1.5))  # -15 dBsm
    # table in km, interpolated in log R
    tab = vis.StealthGoal(None, [50, 100, 200], "km", sigma_goal=([50, 200], [-30.0, -10.0]), softness_db=0.0)
    assert np.allclose(np.asarray(tab.limit_dbsm(f)).ravel(), [-30.0, -20.0, -10.0])
    assert float(tab.penalty(sig, f)) == pytest.approx((15.0**2 + 5.0**2 + 0.0) / 3)
    assert tab.worst_excess_db(sig, f) == pytest.approx(15.0)
    # callable of the range in metres, and a constant
    fn = vis.StealthGoal("naval", [1e5, 2e5], "m", sigma_goal=lambda R: -40.0 + 20.0 * jnp.log10(R / 1e5),
                         softness_db=0.0)
    assert np.allclose(np.asarray(fn.limit_dbsm(f)).ravel(), [-40.0, -40.0 + 20 * math.log10(2)])
    const = vis.StealthGoal(None, 80.0, "NM", sigma_goal=-20.0, softness_db=0.0)
    assert float(const.penalty(sig, f)) == pytest.approx(25.0)
    assert float(vis.visibility_loss(sig, f, [const, vis.StealthGoal(None, 80.0, "NM", sigma_goal=-20.0,
                                                                  softness_db=0.0, weight=2.0)])) == \
        pytest.approx(75.0)
    with pytest.raises(ValueError):
        vis.StealthGoal(None, 10.0)
    with pytest.raises(ValueError):
        vis.StealthGoal("naval", -1.0)


# ----------------------------------------------------- optimiser integration


def _shell():
    return make_default_shell(600, 300, 150)


def test_optimize_shape_towards_visibility_goal():
    shell = _shell()
    radar = vis.get_radar("airborne")
    sec = [so.Sector(freqs=[4e9, 6e9], az=AZ)]
    s0 = so.ShapeObjective(shell, sec, so.FFDParam(shell, fixed_layers=1), length_scale=1e-3, quad_order=4)
    sig0 = np.asarray(s0.sector_sigmas(jnp.asarray(s0.param.x0), None, 0.0)[0])
    f = np.array([4e9, 6e9])
    # put the goal range a few dB inside today's worst-aspect detection range
    r0 = float(np.max(np.asarray(vis.max_detection_range(sig0.reshape(2, -1).max(1), radar, freqs=f))))
    goal = so.StealthGoal(radar, 0.8 * r0, "m")
    assert not goal.satisfied(sig0, f)
    r = so.optimize_shape(shell, sec, param="ffd", length_scale=1e-3, max_iter=12, quad_order=4,
                          param_kw=dict(fixed_layers=1), visibility_goals=[goal], w_rcs=0.0)
    v = r.visibility[0]
    assert v["excess_db_before"] == pytest.approx(40 * math.log10(1 / 0.8), abs=1e-6)
    assert v["rmax_m_before"] == pytest.approx(r0, rel=1e-9) and v["status_before"] in ("DETECTED", "MARGINAL")
    assert v["rmax_m_after"] < v["rmax_m_before"] and v["excess_db_after"] < v["excess_db_before"] - 1.0
    assert v["rmax_nm_after"] * 1852.0 == pytest.approx(v["rmax_m_after"]) == pytest.approx(v["rmax_km_after"] * 1e3)
    vs = [h["visibility"] for h in r.iterations]
    assert vs[-1] < vs[0]
    # w_rcs = 0: once the goal is met the RCS term no longer pushes; penalty is logged
    assert all("visibility" in h for h in r.history)


def test_visibility_goal_objective_gradient():
    shell = _shell()
    sec = [so.Sector(freqs=[4e9], az=AZ, material="magram"), so.Sector(freqs=[6e9], az=AZ, material="magram")]
    goals = [so.StealthGoal("airborne", 30.0, "km", sectors=[1]),
             so.StealthGoal(None, [20, 40], "NM", sigma_goal=([20, 40], [-45.0, -35.0]), aggregate="max")]
    obj = so.ShapeObjective(shell, sec, so.FFDParam(shell, fixed_layers=1), length_scale=1e-3, quad_order=4,
                            optimize_thickness=True, visibility_goals=goals)
    assert obj.nt == 1 and obj.n_design == obj.nz + 1  # the two sectors share one "magram" stack
    z = jnp.asarray(np.random.default_rng(0).normal(size=obj.n_design) * 0.05)
    L, (_, t) = obj.objective(z)
    assert float(t["vis"]) > 0
    g = np.asarray(jax.grad(lambda zz: obj.objective(zz)[0])(z))
    for i in (3, obj.nz):  # one shape variable, the thickness variable
        e = np.zeros(obj.n_design)
        e[i] = 1e-5
        fd = float(obj.objective(z + e)[0] - obj.objective(z - e)[0]) / 2e-5
        assert g[i] == pytest.approx(fd, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("method", ["L-BFGS-B", "SLSQP"])
def test_joint_shape_and_thickness_in_optimize_shape(method):
    shell = _shell()
    st = mt.preset("ram_multilayer")
    sec = [so.Sector(freqs=[4e9, 6e9], az=AZ, material=st)]
    r = so.optimize_shape(shell, sec, param="ffd", length_scale=1e-3, max_iter=10, quad_order=4, method=method,
                          param_kw=dict(fixed_layers=1), optimize_thickness=True)
    assert len(r.thickness_names) == 3 and "magram" in r.thickness_names[2]
    assert np.allclose(r.thicknesses_before, [3e-3, 4e-3, 1.5e-3])
    assert np.all(r.thicknesses >= 0.2 * r.thicknesses_before - 1e-12)
    assert np.all(r.thicknesses <= 3.0 * r.thicknesses_before + 1e-12)
    assert np.abs(r.thicknesses - r.thicknesses_before).max() > 1e-5  # coating moved
    assert np.abs(r.x - r.x0).max() > 1e-3  # and so did the control points
    assert r.sector_db_after[0] < r.sector_db_before[0] - 2.0
    # the input stack is untouched; the result carries the optimised copy
    assert [float(l.thickness) for l in st.layers] == [3e-3, 4e-3, 1.5e-3]
    assert np.allclose([float(l.thickness) for l in r.stacks[0].layers], r.thicknesses)
    assert r.sector_materials[0] is r.stacks[0]
    # the reported "after" is the optimised shape with the optimised coating
    after = so.evaluate_sectors(r.model, [so.Sector(freqs=[4e9, 6e9], az=AZ, material=r.stacks[0])],
                                length_scale=1e-3, order=4)
    assert after[0] == pytest.approx(r.sector_db_after[0], abs=1e-3)  # fresh quadrature
    assert "thickness" in r.history[-1] and r.history[-1]["thickness"].shape == (3,)


def test_thickness_bounds_total_cap_and_errors():
    shell = _shell()
    st = mt.preset("ram_multilayer")
    kw = dict(param="ffd", length_scale=1e-3, max_iter=8, quad_order=4, param_kw=dict(fixed_layers=1),
              optimize_thickness=True)
    # frozen first layer (lo = hi), explicit bounds on the others, cap on the total
    lo = np.array([3e-3, 2e-3, 1e-3])
    hi = np.array([3e-3, 8e-3, 3e-3])
    r = so.optimize_shape(shell, [so.Sector(freqs=[4e9, 6e9], az=AZ)], material=st, thickness_bounds=(lo, hi),
                          max_total_thickness=9e-3, **kw)
    assert r.thicknesses[0] == pytest.approx(3e-3, abs=1e-15)
    assert np.all(r.thicknesses >= lo - 1e-12) and np.all(r.thicknesses <= hi + 1e-12)
    assert r.thicknesses.sum() <= 9e-3 * 1.01
    assert np.abs(r.thicknesses[1:] - [4e-3, 1.5e-3]).max() > 1e-5
    # weight penalty pulls towards thinner coatings than the free optimum
    free = so.optimize_shape(shell, [so.Sector(freqs=[4e9, 6e9], az=AZ)], material=st, **kw)
    light = so.optimize_shape(shell, [so.Sector(freqs=[4e9, 6e9], az=AZ)], material=st, w_thickness=30.0, **kw)
    assert light.thicknesses.sum() < free.thicknesses.sum()
    with pytest.raises(ValueError):  # PEC has no layer to optimise
        so.optimize_shape(shell, [so.Sector(freqs=[4e9], az=AZ)], **kw)
    with pytest.raises(ValueError):  # start outside the bounds
        so.optimize_shape(shell, [so.Sector(freqs=[4e9], az=AZ, material=st)], thickness_bounds=(5e-3, 6e-3), **kw)
    # without optimize_thickness the coating is reported unchanged
    r0 = so.optimize_shape(shell, [so.Sector(freqs=[4e9], az=AZ, material=st)], param="ffd", length_scale=1e-3,
                           max_iter=2, quad_order=4, param_kw=dict(fixed_layers=1))
    assert np.allclose(r0.thicknesses, [3e-3, 4e-3, 1.5e-3]) and r0.stacks[0] is st


def test_per_patch_stacks_thickness_variables():
    shell = _shell()
    n = len(getattr(shell, "patches", shell))
    a, b = mt.preset("magram"), mt.preset("dallenbach")
    mats = [a if i % 2 == 0 else b for i in range(n)]
    obj = so.ShapeObjective(shell, [so.Sector(freqs=[4e9], az=AZ, material=mats)], so.FFDParam(shell),
                            length_scale=1e-3, quad_order=4, optimize_thickness=True)
    assert obj.nt == len({id(m) for m in mats})
    z = jnp.zeros(obj.n_design).at[obj.nz].set(0.1)
    assert np.allclose(np.asarray(obj.t_of(z))[0], obj.t0[0] + 0.1 * obj.t_span[0])
    g = np.asarray(jax.grad(lambda zz: obj.objective(zz)[0])(z))
    assert np.all(np.isfinite(g)) and abs(g[obj.nz]) > 0


def test_mom_ibc_joint_optimisation_with_goal():
    """Full-wave objective: gradients through the MoM-IBC solve drive the
    control points and the coating thickness inside optimize_shape."""
    shell = make_default_shell(100, 50, 35)
    sec = [so.Sector(freqs=[2.5e9], az=[0.0, 60.0], material="magram")]
    r = so.optimize_shape(shell, sec, param="ffd", length_scale=1e-3, max_iter=2, solver="mom-ibc",
                          mom_kw=dict(cells_per_wavelength=5, max_cell=0.03, solver_kw=dict(near_duffy=4)),
                          param_kw=dict(fixed_layers=1, max_disp=2.0), optimize_thickness=True,
                          visibility_goals=[so.StealthGoal("naval", 5.0, "NM")])
    assert r.solver == "mom-ibc"
    assert r.sector_db_after[0] < r.sector_db_before[0] - 1.0
    assert r.thicknesses[0] != pytest.approx(1.5e-3, abs=1e-6)
    v = r.visibility[0]
    assert v["rmax_nm_after"] < v["rmax_nm_before"]


def test_optimize_design_alias_verification_and_finetune():
    from cem_shape_opt import optimizer

    assert optimizer.optimize_design is so.optimize_design and optimizer.optimize_shape is so.optimize_shape
    shell = make_default_shell(100, 50, 35)
    sec = [so.Sector(freqs=[2.5e9], az=[0.0, 60.0], material="magram")]
    goal = so.StealthGoal("naval", 5.0, "NM")
    mom_kw = dict(cells_per_wavelength=5, max_cell=0.03, solver_kw=dict(near_duffy=4))
    kw = dict(param="ffd", length_scale=1e-3, max_iter=4, quad_order=4, param_kw=dict(fixed_layers=1, max_disp=2.0),
              optimize_thickness=True, thickness_bounds=(0.5e-3, 2.5e-3), visibility_goals=[goal], mom_kw=mom_kw)
    # PO-IBC optimisation, then full-wave verification of start and final design
    r = so.optimize_design(shell, sec, verify_mom=True, mom_finetune_iters=2, **kw)
    assert np.all(r.thicknesses >= 0.5e-3 - 1e-12) and np.all(r.thicknesses <= 2.5e-3 + 1e-12)
    v = r.mom_verification
    assert v["solver"] == "mom-ibc" and 0 < v["n_dof"] <= 400
    ref = so.verify_with_mom(shell, shell, sec, length_scale=1e-3, mom_kw=mom_kw)  # start design alone
    assert v["sector_db_before"][0] == pytest.approx(ref["sector_db_before"][0], abs=1e-9)
    assert ref["reduction_db"][0] == pytest.approx(0.0, abs=1e-9)
    g = v["visibility"][0]
    assert g["rmax_m_before"] > 0 and g["rmax_nm_after"] * 1852.0 == pytest.approx(g["rmax_m_after"])
    assert v["sector_db_after"][0] < v["sector_db_before"][0]  # the gain holds up full wave
    # fine-tuning ran under the cap and never makes the full-wave figure worse
    ft = r.finetune
    assert not ft["skipped"] and ft["n_dof"] <= 400 and ft["iterations"] >= 1
    if ft["accepted"]:
        assert v["sector_db_after"][0] == pytest.approx(ft["sector_db_after"][0], abs=0.5)
        assert any(str(h["stage"]).startswith("mom-") for h in r.iterations)
    # above the cap: clear memory warning, PO-IBC result returned unchanged
    with pytest.warns(ResourceWarning, match="unknowns.*GB"):
        r2 = so.optimize_design(shell, sec, mom_finetune_iters=2, mom_finetune_max_unknowns=50, **kw)
    assert r2.finetune["skipped"] and r2.finetune["n_dof"] > 50 and r2.mom_verification is None
    r1 = so.optimize_design(shell, sec, **kw)
    assert np.allclose(r2.x, r1.x) and np.allclose(r2.thicknesses, r1.thicknesses)


# ------------------------------------------------------------------------ CLI


def test_cli_visibility_and_joint_thickness(tmp_path, capsys):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import main as cli
    from cem_shape_opt.cad_io import export_step

    src = tmp_path / "shell.step"
    export_step(_shell(), str(src))
    assert cli.main(["--list-radars"]) == 0
    assert "surveillance" in capsys.readouterr().out
    base = ["-i", str(src), "--freq-ghz", "4", "6", "--az-range", "-20", "20", "--az-step", "10",
            "--quad-order", "4", "-q"]
    js = tmp_path / "a.json"
    assert cli.main(base + ["--no-optimize", "--radar", "naval:snr_min_db=10", "--ranges", "5", "20", "80",
                            "--range-unit", "nm", "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "Visibility-vs-Distance Summary" in out and "R (NM)" in out and "Maximum detection range" in out
    d = json.loads(js.read_text())["visibility"]
    assert d["unit"] == "NM" and len(d["before"]["ranges"]) == 2 * 3
    assert d["before"]["ranges"][1]["range_m"] == pytest.approx(20 * 1852.0)
    out_step = tmp_path / "o.step"
    assert cli.main(base + ["--material", "ram_multilayer", "--optimize-thickness", "--radar", "airborne",
                            "--stealth-range", "20", "--max-iter", "8", "--keep-in-auto", "0",
                            "-o", str(out_step), "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "Layer thickness (mm)" in out and "Stealth goal" in out and "before -> after" in out
    d = json.loads(js.read_text())
    assert d["thickness"]["before_mm"] == pytest.approx([3.0, 4.0, 1.5])
    assert d["thickness"]["after_mm"] != pytest.approx([3.0, 4.0, 1.5], abs=1e-3)
    g = d["visibility"]["goal"]
    assert g["excess_db_after"] < g["excess_db_before"]
    assert out_step.exists()
    with pytest.raises(SystemExit):
        cli.main(base + ["--ranges", "10"])
    with pytest.raises(SystemExit):
        cli.main(base + ["--optimize-thickness"])


def test_cli_template_distances_and_custom_radar(tmp_path, capsys):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import cli

    assert cli.main(["--list-templates"]) == 0
    assert "capsule" in capsys.readouterr().out
    base, js, out_step = tmp_path / "base.step", tmp_path / "s.json", tmp_path / "o.step"
    common = ["--template", "capsule", "--length", "500", "--diameter", "120", "--dim", "nose_fraction=0.3",
              "--freq-ghz", "8", "10", "--az-range", "-20", "20", "--az-step", "10", "--quad-order", "4", "-q"]
    # analysis only, custom radar without a preset, metres
    assert cli.main(common + ["--no-optimize", "--radar-power-kw", "50", "--radar-gain-db", "33",
                              "--radar-freq-ghz", "9", "--radar-losses-db", "5", "--radar-noise-figure-db", "3",
                              "--radar-bandwidth-mhz", "2", "--radar-snr-min-db", "12",
                              "--distances", "500", "5000", "--range-unit", "m", "--save-baseline", str(base),
                              "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "Visibility-vs-Distance Summary" in out and "R (m)" in out and "P_t 50 kW" in out
    for col in ("RCS dBsm", "SNR dB", "Margin dB", "Status"):
        assert col in out
    d = json.loads(js.read_text())
    assert d["input"].startswith("template:capsule(length=500") and base.exists()
    rows = d["visibility"]["before"]["ranges"]
    assert [r["range_m"] for r in rows[:2]] == [500.0, 5000.0]
    radar = vis.RadarProfile(peak_power_w=5e4, gain_db=33, freq_hz=9e9, losses_db=5, noise_figure_db=3,
                             bandwidth_hz=2e6, snr_min_db=12)
    assert rows[1]["snr_db"] == pytest.approx(float(vis.snr_db(10 ** (rows[1]["sigma_dbsm"] / 10), 5000.0, radar,
                                                             freqs=8e9)), abs=1e-6)
    # preset + override, NM, goal, joint thickness: before -> after table and a shorter R_max
    assert cli.main(common + ["--material", "ram_multilayer", "--optimize-thickness", "--radar-preset", "airborne",
                              "--radar-snr-min-db", "10", "--undetected-beyond", "4", "--range-unit", "nm",
                              "--distances", "2", "4", "8", "--max-iter", "10", "-o", str(out_step),
                              "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "before -> after optimisation" in out and "R (NM)" in out and "SNR_min 10 dB" in out
    d = json.loads(js.read_text())["visibility"]
    b, a = d["before"]["ranges"], d["after"]["ranges"]
    assert [r["range_nm"] for r in b[:3]] == pytest.approx([2, 4, 8])
    assert all(x["rmax_m"] < y["rmax_m"] for x, y in zip(a, b))
    assert all(x["margin_db"] < y["margin_db"] for x, y in zip(a, b))
    assert d["goal"]["excess_db_after"] < d["goal"]["excess_db_before"]
    with pytest.raises(SystemExit):
        cli.main(common + ["--input", str(base)])
    with pytest.raises(SystemExit):
        cli.main(["--length", "100", "--no-optimize", "-q"])
    with pytest.raises(SystemExit):
        cli.main(["--template", "pyramid", "--no-optimize", "-q"])


# ---------------------------------------------------------------- benchmarks


def test_radar_equation_textbook_benchmarks():
    """Hand dB budgets, independent of the module's own formula layout."""
    # C-band example: 1.5 MW, 5.6 GHz, 45 dB, B 5 MHz, F 3 dB, no loss, SNR_min 20 dB, 0.1 m^2 -> about 86 km
    r = vis.RadarProfile(peak_power_w=1.5e6, gain_db=45.0, freq_hz=5.6e9, losses_db=0.0, noise_figure_db=3.0,
                         bandwidth_hz=5e6, snr_min_db=20.0)
    lam_db = 20 * math.log10(299792458.0 / 5.6e9)
    budget = (10 * math.log10(1.5e6) + 90.0 + lam_db - 10.0 - 30 * math.log10(4 * math.pi)
              - (10 * math.log10(1.380649e-23 * 290.0) + 10 * math.log10(5e6) + 3.0) - 20.0)  # 40 log10 R_max
    rmax = float(vis.max_detection_range(0.1, r))
    assert rmax == pytest.approx(10 ** (budget / 40.0), rel=1e-9)
    assert rmax / 1e3 == pytest.approx(86.0, abs=1.0)
    assert float(vis.from_meters(rmax, "NM")) == pytest.approx(rmax / 1852.0)
    assert float(vis.snr_db(0.1, rmax, r)) == pytest.approx(20.0, abs=1e-9)
    # SNR at 60 km from the same budget: 40 log10(R_max / R) above SNR_min
    assert float(vis.snr_db(0.1, vis.to_meters(60.0, "km"), r)) == pytest.approx(20.0 + budget - 40 * math.log10(6e4),
                                                                              abs=1e-9)
    # thermal noise: kT0 = -174 dBm/Hz, so 1 MHz with a 4 dB noise figure = -110 dBm
    assert float(vis.get_radar("airborne").noise_power_dbm) == pytest.approx(-174.0 + 60.0 + 4.0, abs=0.03)
    # 1 m^2 at 100 km, X band, 100 kW, 30 dB: P_r = 50 + 30 + 60 - 30.46 - 32.98 - 200 = -123.4 dBm
    x = vis.RadarProfile(peak_power_w=1e5, gain_db=30.0, freq_hz=10e9, losses_db=0.0)
    assert float(vis.received_power_dbm(1.0, 1e5, x)) == pytest.approx(-123.44, abs=0.02)
    # halving the RCS by 12 dB halves R_max; 16x the power doubles it
    assert float(vis.max_detection_range(10 ** -1.20412, x) / vis.max_detection_range(1.0, x)) == pytest.approx(0.5,
                                                                                                             rel=1e-5)
    assert float(vis.max_detection_range(1.0, x.with_(peak_power_w=1.6e6)) / vis.max_detection_range(1.0, x)) == \
        pytest.approx(2.0)


# ----------------------------------------------------------------- templates


def test_parametric_templates_are_closed_smooth_and_sized():
    from cem_shape_opt import parametric_cad as pc
    from cem_shape_opt.cad_io import check_continuity, is_watertight

    assert set(pc.TEMPLATES) == {"shell", "ellipsoid", "sphere", "capsule", "teardrop", "ogive", "lifting_body"}
    for name in pc.TEMPLATES:
        m = pc.make_template(name)
        assert m.source.startswith(f"template:{name}(") and is_watertight(m.shape)
        c = check_continuity(m.shape)
        assert c["G0"] and c["G1"] and c["G2"], name
    m = pc.make_template("capsule", length=900, width=220, height=160, squareness=2.4)
    lo, hi = pc._surface_bbox(m.patches[0], 12)
    assert np.allclose(hi - lo, [900, 220, 160], rtol=2e-3) and lo[0] == pytest.approx(0.0, abs=1e-9)
    lb = pc.make_template("lifting_body:length=1000,width=600,top=80,bottom=40")
    lo, hi = pc._surface_bbox(lb.patches[0], 12)
    assert np.allclose(hi - lo, [1000, 600, 120], rtol=2e-3) and hi[2] > -lo[2]  # deeper on top
    # spec parsing: aliases, radius / diameter, keyword overrides, errors
    assert pc.parse_template_spec("fuselage:l=500,d=100,nose=0.3") == (
        "capsule", dict(length=500, width=100, height=100, nose_fraction=0.3))
    assert pc.parse_template_spec("sphere:radius=50") == ("sphere", dict(diameter=100.0))
    assert pc.parse_template_spec("shell:length=10", length=20.0, width=None)[1] == dict(length=20.0)
    for bad in ("pyramid", "shell:wingspan=3", "capsule:nose_fraction=0.9,tail_fraction=0.5", "shell:length=-1"):
        with pytest.raises(ValueError):
            pc.make_template(bad)
    assert "lifting_body" in pc.list_templates()


def test_template_sphere_rcs_and_step_roundtrip(tmp_path):
    from cem_shape_opt import parametric_cad as pc
    from cem_shape_opt.cad_io import load_cad

    m = pc.export_template("sphere", str(tmp_path / "s.step"), diameter=300)
    for model in (m, load_cad(str(tmp_path / "s.step"))):
        r = cc.monostatic_rcs(model, [10e9], [0.0, 45.0, 90.0], 0.0, length_scale=1e-3)
        assert np.allclose(r.pol_dbsm("VV"), 10 * np.log10(np.pi * 0.15**2), atol=0.1)  # optics limit pi a^2
    e = pc.make_template("ellipsoid", length=600, width=300, height=200)
    r = cc.monostatic_rcs(e, [10e9], [0.0, 90.0], 0.0, length_scale=1e-3)
    # nose-on pi (b c / a)^2, broadside pi (a c / b)^2
    assert r.pol_dbsm("VV").ravel() == pytest.approx(
        [10 * np.log10(np.pi * (0.15 * 0.1 / 0.3) ** 2), 10 * np.log10(np.pi * (0.3 * 0.1 / 0.15) ** 2)], abs=0.1)


@pytest.mark.parametrize("method", ["L-BFGS-B", "SLSQP"])
def test_joint_shape_and_thickness_reduces_detection_range(method):
    """Template baseline + coating: the joint optimisation shortens R_max,
    checked with an independent PO-IBC evaluation of start and result."""
    from cem_shape_opt import parametric_cad as pc
    from cem_shape_opt import po_ibc

    m = pc.make_template("capsule", length=500, diameter=120)
    st = mt.preset("ram_multilayer")
    radar = vis.get_radar("airborne")
    f = [8e9, 10e9]
    rep0 = vis.evaluate_visibility(po_ibc.monostatic_rcs(m, f, AZ, 0.0, st, length_scale=1e-3, order=4), radar,
                                   [2, 5, 10], unit="NM")
    goal = so.StealthGoal(radar, 0.7 * rep0.worst_rmax("NM"), "NM")
    r = so.optimize_design(m, [so.Sector(freqs=f, az=AZ, material=st)], length_scale=1e-3, max_iter=12,
                           quad_order=4, method=method, param_kw=dict(fixed_layers=1), optimize_thickness=True,
                           thickness_bounds=(0.5e-3, 8e-3), visibility_goals=[goal])
    assert np.all(r.thicknesses >= 0.5e-3 - 1e-12) and np.all(r.thicknesses <= 8e-3 + 1e-12)
    assert np.abs(r.thicknesses - r.thicknesses_before).max() > 1e-5 and np.abs(r.x - r.x0).max() > 1e-3
    rep1 = vis.evaluate_visibility(po_ibc.monostatic_rcs(r.model, f, AZ, 0.0, r.stacks[0], length_scale=1e-3,
                                                         order=4), radar, [2, 5, 10], unit="NM")
    assert rep1.worst_rmax("km") < 0.9 * rep0.worst_rmax("km")
    assert np.all(rep1.rmax_m.max(axis=(1, 2)) < rep0.rmax_m.max(axis=(1, 2)))  # at every frequency
    assert np.all(rep1.margin_db.max(axis=(1, 2)) < rep0.margin_db.max(axis=(1, 2)))  # and every distance
    v = r.visibility[0]
    assert v["rmax_m_before"] == pytest.approx(rep0.worst_rmax("m"), rel=1e-3)
    assert v["rmax_m_after"] == pytest.approx(rep1.worst_rmax("m"), rel=2e-2) and v["rmax_m_after"] < v["rmax_m_before"]
    txt = vis.visibility_summary_table(rep0, rep1)
    assert "->" in txt and "R (NM)" in txt and "Maximum detection range" in txt
