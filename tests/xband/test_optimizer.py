"""Phase 3: objective, optimisation loop and the end-to-end toy aircraft run."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from xband_stealth_opt.cad import is_watertight, load_cad
from xband_stealth_opt.cad.toy_aircraft import scaled_toy
from xband_stealth_opt.geometry.frame import BodyFrame
from xband_stealth_opt.optimizer.mdo_loop import ShapeOptimizer
from xband_stealth_opt.optimizer.objective import sector_directions
from xband_stealth_opt.schemas import FrequencySweepConfig, KeepInBox, RunConfig, ThreatSectorConfig


def test_sector_directions_follow_the_body_frame():
    sectors = [ThreatSectorConfig(az_step_deg=45.0, el_step_deg=15.0), ThreatSectorConfig(
        name="rear", az_min_deg=170, az_max_deg=190, az_step_deg=10, el_min_deg=0, el_max_deg=0, weight=0.5)]
    d, w = sector_directions(sectors)
    assert d.n == 3 * 3 + 3 and abs(w.sum() - 1.0) < 1e-12
    assert abs(w[:9].sum() / w[9:].sum() - 2.0) < 1e-12  # sector weights
    # nose along -z, up along +y: the nose-on look direction must come out along -z
    frame = BodyFrame(np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.zeros(3))
    d2, _ = sector_directions(sectors, frame)
    nose_on = int(np.argmin(np.abs(d.az) + np.abs(d.el)))
    assert np.allclose(d2.s_obs[nose_on], [0, 0, -1]) and np.allclose(d2.k_inc[nose_on], [0, 0, 1])
    assert np.allclose(np.einsum("apc,ac->ap", d2.e_inc, d2.k_inc), 0.0, atol=1e-12)  # polarisation stays transverse


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One short optimisation of a half-size toy aircraft (0.6 m long) at 10 GHz."""
    out = tmp_path_factory.mktemp("toy_run")
    cfg = RunConfig(
        length_unit="m", output_dir=out, max_iterations=6, checkpoint_every=3,
        sweep=FrequencySweepConfig(frequencies_hz=[10e9]),
        sectors=[ThreatSectorConfig(az_step_deg=7.5, el_step_deg=15.0)],
    )
    cfg.aero.keep_in = [KeepInBox(name="bay", center=(0.025, 0.0, 0.0), half_size=(0.1, 0.025, 0.02))]
    lines = []
    opt = ShapeOptimizer(scaled_toy(0.5), cfg, log=lines.append)
    try:
        res = opt.run()
        grad_check = _directional_check(opt)
    finally:
        opt.close()
    return opt, res, out, grad_check


def _directional_check(opt):
    """Radar objective gradient through the design variables against a central difference.

    Done with the occlusion mask off: the mask is a depth-buffer lookup that is held fixed
    inside a gradient (see the README), so with it on a finite difference also sees the
    pixel-sized switching of the mask and is not a usable reference.
    """
    import jax

    from xband_stealth_opt.optimizer.objective import RcsObjective

    d = opt.design
    cfg = opt.cfg.model_copy(deep=True)
    cfg.sectors = [ThreatSectorConfig(az_step_deg=22.5, el_step_deg=15.0)]
    cfg.solver = cfg.solver.model_copy(update=dict(shadowing=False, shadow_width=0.05))
    obj = RcsObjective(opt.model, cfg, opt.frame)
    try:
        rng = np.random.default_rng(0)
        th = np.clip(d.theta0 + 0.2 * (rng.random(d.n) - 0.5) * d.scale, d.lower, d.upper)
        v = rng.normal(size=d.n) * d.scale
        h = 2e-5

        def J(t):
            return obj.value_and_grad(np.asarray(d.apply_jit(jnp.asarray(t))))

        _, gx, _ = J(th)
        ad = float(np.sum(np.asarray(jax.jvp(d.apply, (jnp.asarray(th),), (jnp.asarray(v),))[1]) * gx))
        fd = (J(th + h * v)[0] - J(th - h * v)[0]) / (2 * h)
    finally:
        obj.close()
    return ad, float(fd)


def test_toy_aircraft_end_to_end(run):
    opt, res, out, _ = run
    b, f = res.baseline, res.final
    # the radar return from the frontal sector falls (reported with the hard shadow switch)
    assert res.rcs_change_db < -1.0, res.rcs_change_db
    assert f["rcs"]["peak_dbsm"] < b["rcs"]["peak_dbsm"]
    # the stealth rules pull the planform edges towards 45 degrees
    assert f["geometry"]["alignment_penalty"] < 0.5 * b["geometry"]["alignment_penalty"]
    # aerodynamics hold
    assert f["aero"]["L_D"] >= opt.aero.ld_limit * (1 - 1e-3)
    lo, hi = opt.cfg.aero.static_margin
    assert lo - 1e-3 <= f["aero"]["static_margin"] <= hi + 1e-3
    assert f["aero"]["min_chord_ratio"] >= opt.cfg.aero.min_chord_ratio - 1e-3
    # packaging and scale hold
    assert f["geometry"]["keep_in"]["bay"] >= 0.0
    assert f["geometry"]["volume_ratio"] >= 1 - opt.cfg.rules.volume_tolerance - 1e-3
    assert max(abs(v) for v in f["geometry"]["dimension_change"]) <= opt.cfg.rules.dimension_tolerance + 1e-3
    assert f["geometry"]["symmetry_error"] < 1e-12
    assert min(f["constraints"].values()) > -1e-3
    # design variables respect the rule bounds
    assert np.all(res.theta >= opt.design.lower - 1e-12) and np.all(res.theta <= opt.design.upper + 1e-12)
    lo_c, hi_c = opt.cfg.rules.tail_cant_deg
    assert lo_c - 1e-9 <= f["variables"]["tail_cant_deg"] <= hi_c + 1e-9


def test_run_outputs(run):
    opt, res, out, _ = run
    for name in ("baseline.step", "optimized.step", "summary.json", "history.jsonl", "rcs_compare.png", "deviation.png",
                 "config.yaml", "theta.npy", "checkpoint_003.step"):
        assert (out / name).stat().st_size > 0, name
    back = load_cad(str(out / "optimized.step"))
    assert is_watertight(back.shape)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["feasible"] and abs(summary["rcs_change_db"] - res.rcs_change_db) < 1e-9
    hist = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert len(hist) >= 3 and min(h["J"] for h in hist) < hist[0]["J"]
    assert RunConfig.load(out / "config.yaml").sweep.frequencies_hz == [10e9]
    # the saved design reproduces the reported control points
    assert np.allclose(np.asarray(opt.design.apply_jit(jnp.asarray(np.load(out / "theta.npy")))), res.x)


def test_objective_gradient_matches_finite_difference(run):
    ad, fd = run[3]
    assert abs(ad - fd) <= 1e-4 * max(abs(fd), 1e-6), (ad, fd)
