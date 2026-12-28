"""Hard stealth rules (geometry/stealth_rules.py), boundary conditions (em/materials_and_bc.py)
and the goal-driven optimisation with both switched on."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xband_stealth_opt.aero.aircraft import AeroModel
from xband_stealth_opt.cad.nurbs import CadModel
from xband_stealth_opt.cad.parameterization import DesignSpace
from xband_stealth_opt.cad.primitives import flat_patch, plate, wedge
from xband_stealth_opt.cad.toy_aircraft import scaled_toy
from xband_stealth_opt.em import materials as mat
from xband_stealth_opt.em.directions import Directions
from xband_stealth_opt.em.materials_and_bc import fss_reflection, sibc_reflection_coeffs, taper_profile
from xband_stealth_opt.em.po_ptd_solver import make_engine, solve_rcs
from xband_stealth_opt.geometry import stealth_rules as sr
from xband_stealth_opt.geometry.constraints import GeometryModel
from xband_stealth_opt.optimizer.mdo_loop import ShapeOptimizer
from xband_stealth_opt.schemas import (
    AeroConstraints,
    BoundaryConditions,
    FrequencySweepConfig,
    RunConfig,
    SolverConfig,
    StealthDesignRules,
    ThreatSectorConfig,
)

# --------------------------------------------------------------------------
# boundary operators
# --------------------------------------------------------------------------


def test_sibc_matches_the_impedance_surface_and_the_conductor_limit():
    f = np.array([8e9, 10e9, 12e9])
    th = np.deg2rad([0.0, 30.0, 60.0, 80.0])
    te, tm = sibc_reflection_coeffs(th, f, 0.0)
    assert np.allclose(te, -1.0) and np.allclose(tm, -1.0)
    for z in (200 + 150j, 376.730313668):
        te, tm = sibc_reflection_coeffs(th, f, z)
        a, b = mat.fresnel(mat.preset("impedance", zs=z), f, np.rad2deg(th))
        assert np.abs(np.asarray(te) - np.asarray(a)).max() < 1e-8
        assert np.abs(np.asarray(tm) - np.asarray(b)).max() < 1e-8
    te, tm = sibc_reflection_coeffs([0.0], [10e9], 376.730313668)  # matched at normal incidence
    assert abs(te[0, 0]) < 1e-9 and abs(tm[0, 0]) < 1e-9
    assert float(taper_profile(0.0, 0.1)) == 1.0 and float(taper_profile(0.1, 0.1)) == 0.0
    g = fss_reflection([8e9, 9.5e9, 12e9], (9.2e9, 9.8e9))
    assert g[0] < -0.999 and abs(g[1]) < 1e-9 and g[2] < -0.999


@pytest.fixture(scope="module")
def plate_case():
    cfg = SolverConfig(shadowing=False)
    d = Directions.monostatic_grid([0.0, 20.0], [90.0, 60.0])  # broadside and 30 deg off

    def db(bc=None, model=None, **kw):
        r = solve_rcs(model or plate(0.3, 0.3), [10e9], d, 1.0, cfg, bc, **kw)
        return 10 * np.log10(r.sigma[0, :, 0, 0] + 1e-30)

    return db


def test_face_tags_map_to_boundary_operators(plate_case):
    db = plate_case
    pec = db()
    assert np.allclose(db(BoundaryConditions(face_tags={0: "PEC"})), pec, atol=1e-9)
    assert np.allclose(db(BoundaryConditions(face_tags={0: "ARRAY_APERTURE"})), pec, atol=1e-9)
    # resistive sheet of R ohm / square in free space: Gamma = -Z0 / (Z0 + 2 R) at normal incidence
    canopy = db(BoundaryConditions(face_tags={0: "COATED_CANOPY"}, canopy_sheet_resistance=10.0))
    assert abs((canopy[0] - pec[0]) - 20 * np.log10(376.73 / (376.73 + 20.0))) < 0.02
    # radome: a conductor out of band, transparent inside its pass band
    out = db(BoundaryConditions(face_tags={0: "FSS_RADOME"}, radome_passband_hz=(15e9, 16e9)))
    assert abs(out[0] - pec[0]) < 0.01
    inside = db(BoundaryConditions(face_tags={0: "FSS_RADOME"}, radome_passband_hz=(9.5e9, 10.5e9)))
    assert inside[0] < pec[0] - 60.0
    # absorbing termination: matched at normal incidence, 20 dB below the matched sheet off normal
    # (edge term off: the rim of the open plate diffracts whatever the face is made of)
    cav0 = db(BoundaryConditions(face_tags={0: "COMPRESSOR_FACE"}, cavity_loss_db=0.0), ptd=False)
    cav = db(BoundaryConditions(face_tags={0: "COMPRESSOR_FACE"}, cavity_loss_db=20.0), ptd=False)
    assert cav[0] < pec[0] - 60.0 and abs((cav0[-1] - cav[-1]) - 20.0) < 1e-6
    ram = db(BoundaryConditions(face_tags={0: "RAM"}))
    assert ram[0] < pec[0] - 3.0
    with pytest.raises(ValueError):
        db(BoundaryConditions(face_tags={5: "RAM"}))


def test_ram_edge_taper_and_sealed_seams(plate_case):
    db = plate_case
    fam = ["leading", "trailing", "chine", "tip"]
    pec = db()
    narrow = db(BoundaryConditions(ram_edge_taper=True, taper_distance_m=0.03, ram_edge_families=fam))
    wide = db(BoundaryConditions(ram_edge_taper=True, taper_distance_m=0.09, ram_edge_families=fam))
    assert pec[0] > narrow[0] > wide[0]  # more of the plate absorbs as the taper widens
    assert narrow[0] > pec[0] - 6.0  # a 30 mm rim of a 300 mm plate is not the whole plate
    # eta_edge = 0 is a conductor everywhere: nothing may change
    same = db(BoundaryConditions(ram_edge_taper=True, taper_distance_m=0.05, edge_impedance=0.0, edge_floor_db=0.0,
                                 ram_edge_families=fam))
    assert np.allclose(same, pec, atol=1e-6)
    # sealing every sharp edge of a wedge is the same as switching PTD off
    w = wedge(0.3, 0.4, 30.0)
    from xband_stealth_opt.cad.edges import build_edges

    pairs = [tuple(e["patches"]) for e in build_edges(w, 10e9).info if not e["free"]]
    sealed = db(BoundaryConditions(sealed_seams=pairs), model=w)
    assert np.allclose(sealed, db(model=w, ptd=False), atol=1e-9)
    assert not np.allclose(sealed, db(model=w), atol=1e-3)


def test_gradient_is_exact_with_an_edge_taper():
    m = plate(0.2, 0.15)
    d = Directions.monostatic_grid([10.0], [70.0])
    bc = BoundaryConditions(ram_edge_taper=True, taper_distance_m=0.04, ram_edge_families=["leading", "trailing", "chine", "tip"],
                            face_tags={0: "RAM"})
    eng = make_engine(m, [9e9, 11e9], d, 1.0, SolverConfig(shadowing=False), bc)
    try:
        loss = lambda I: jnp.log10(jnp.sum(jnp.abs(I) ** 2))  # noqa: E731
        x0 = eng.problem.x0
        v, g, _ = eng.value_and_grad(loss, x0)
        rng = np.random.default_rng(1)
        p = rng.normal(size=x0.shape) * 1e-3
        h = 1e-4
        vp = float(loss(jnp.asarray(eng.amplitudes(x0 + h * p))))
        vm = float(loss(jnp.asarray(eng.amplitudes(x0 - h * p))))
        fd = (vp - vm) / (2 * h)
        assert abs(fd - float(np.sum(np.asarray(g) * p))) < 1e-5 * max(1.0, abs(fd))
    finally:
        eng.close()


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def toy():
    m = scaled_toy(0.6)
    rules = StealthDesignRules(priority="stealth").effective()
    d = DesignSpace(m, rules)
    g = GeometryModel(m, rules, d.frame)
    a = AeroModel(m, d.regions, g, AeroConstraints())
    r = sr.StealthRules(m, rules, g, d, a, {9: "TURBINE_FACE"})
    return m, rules, d, g, a, r


def test_rule_measures_follow_the_design_variables(toy):
    m, rules, d, g, a, r = toy
    assert rules.max_move_mm is None and rules.max_sweep_change_deg >= 60 and rules.remove_external_stores
    x0 = jnp.asarray(d.x0)
    aspect0, chine0 = (np.asarray(v) for v in r.fuselage_sections(x0))
    assert np.allclose(aspect0, 1.5, atol=0.03) and chine0.min() > 120.0  # the toy fuselage is a 1.5 : 1 ellipse
    assert abs(float(r.tail_cant(x0)[0])) < 1e-6
    # flatten by a: width / (1 - a), depth * (1 - a); section area, volume and overall size stay
    aflat = 0.25
    x = d.apply_jit(jnp.asarray(d.theta(fuselage_flatten=aflat, tail_cant=30.0, wing_le_sweep=15.0, wing_te_sweep=44.0)))
    aspect, _ = r.fuselage_sections(x)
    assert np.allclose(np.asarray(aspect), aspect0 / (1 - aflat) ** 2, rtol=0.02)
    xf = d.apply_jit(jnp.asarray(d.theta(fuselage_flatten=aflat, tail_cant=0.0)))
    assert abs(float(g.volume(xf)) / g.volume0 - 1.0) < 0.01
    assert np.allclose(np.asarray(g.extents(xf))[[0, 2]], g.extents0[[0, 2]], rtol=2e-3)
    assert abs(float(r.tail_cant(x)[0]) - 30.0) < 2.0  # fin roots follow the lowered crown, so not exactly 30
    # the two wing edges sit at 45 deg now: aligned within tolerance
    c = sr.planform_alignment_constraint(sr.CadState(r, x), tol_deg=2.0)
    assert np.asarray(c).min() > 0.0 and np.asarray(sr.planform_alignment_constraint(sr.CadState(r, x0))).max() < 0.0
    # the named functions agree with the constraint vector
    st = sr.CadState(r, x)
    vec = np.asarray(r.constraints(x))
    assert len(vec) == r.n == len(r.names)
    assert np.allclose(np.asarray(sr.dihedral_corner_constraint(st)) / 25.0, vec[[i for i, n in enumerate(r.names) if n.startswith("corner:")]])
    assert np.allclose(np.asarray(sr.tail_cant_constraint(st)) / 10.0, vec[[i for i, n in enumerate(r.names) if n.startswith("cant_")]])
    k = sum(n.startswith("aspect:") for n in r.names)
    ff = np.asarray(sr.fuselage_flattening_constraint(st))
    assert len(ff) == 2 * k and np.all(ff[:k] > 0)
    rows = r.report(x)
    assert rows[-1]["rule"] == "external_stores" and rows[-1]["met"]
    assert {q["rule"] for q in rows[:-1]} == set(r.names)


def test_rule_gradients_match_finite_differences(toy):
    m, rules, d, g, a, r = toy
    c = jax.jit(lambda th: r.constraints(d.apply(th)))
    J = np.asarray(jax.jit(jax.jacrev(lambda th: r.constraints(d.apply(th))))(jnp.asarray(d.random_theta(np.random.default_rng(0), 0.3))))
    th = d.random_theta(np.random.default_rng(0), 0.3)
    v = np.random.default_rng(1).normal(size=d.n) * d.scale
    v /= np.linalg.norm(v)
    h = 1e-5
    fd = (np.asarray(c(jnp.asarray(th + h * v))) - np.asarray(c(jnp.asarray(th - h * v)))) / (2 * h)
    assert np.abs(fd - J @ v).max() < 1e-6 * max(1.0, np.abs(fd).max())
    assert "los:turbine" in r.names and 0.0 <= float(r.los_visible(jnp.asarray(d.x0))[0]) <= 1.0


def test_line_of_sight_measure_sees_a_wall():
    s = 0.01  # sample spacing
    yy, zz = np.meshgrid(np.arange(-0.05, 0.0501, s), np.arange(-0.05, 0.0501, s), indexing="ij")
    target = np.stack([np.zeros(yy.size), yy.ravel(), zz.ravel()], 1)  # fan face at x = 0
    wy, wz = np.meshgrid(np.arange(-0.15, 0.1501, s), np.arange(-0.15, 0.1501, s), indexing="ij")
    wall = np.stack([np.full(wy.size, 0.3), wy.ravel(), wz.ravel()], 1)  # a wall 0.3 ahead
    dirs = sr.threat_directions((-10.0, 10.0), (-5.0, 5.0), 5.0)
    pts = np.concatenate([target, wall])
    ti, oi = jnp.arange(len(target)), jnp.arange(len(target), len(pts))
    f = sr.StealthRules._make_los(ti, oi, jnp.asarray(dirs), 0.75 * s, 2 * s)
    assert float(f(jnp.asarray(pts))) < 0.03  # blocked
    moved = pts.copy()
    moved[len(target):, 1] += 0.5  # the wall slid out of the way
    assert float(f(jnp.asarray(moved))) > 0.99
    half = pts.copy()
    half[len(target):, 1] += 0.15  # the wall edge on the axis: about half the face shows
    v = float(f(jnp.asarray(half)))
    assert 0.3 < v < 0.7
    g = np.asarray(jax.grad(lambda p: f(p))(jnp.asarray(half)))
    step = np.zeros_like(half)
    step[len(target):, 1] = 1.0
    h = 1e-5
    fd = (float(f(jnp.asarray(half + h * step))) - float(f(jnp.asarray(half - h * step)))) / (2 * h)
    assert fd > 0 and abs(np.sum(g * step) - fd) < 1e-5 * abs(fd) + 1e-9  # sliding the wall away shows more


def test_external_stores_are_found_and_removed(toy):
    m, rules, d, *_ = toy
    pod = flat_patch((0.0, 0.2, -0.05), (0.05, 0.2, -0.05), (0.0, 0.22, -0.05), (0.05, 0.22, -0.05))
    with_pod = CadModel(patches=list(m.patches) + [pod], source="toy+pod", tags=list(m.tags) + ["store"],
                        bodies=list(m.bodies) + [max(m.bodies) + 1])
    assert sr.external_stores(with_pod, d.frame) == [len(m.patches)]
    clean, remap = sr.remove_external_stores(with_pod, d.frame)
    assert len(clean.patches) == len(m.patches) and "store" not in clean.tags
    assert remap == {i: i for i in range(len(m.patches))}


# --------------------------------------------------------------------------
# optimisation towards a stated goal with the rules on
# --------------------------------------------------------------------------


def test_goal_driven_run_restores_rules_and_stops_at_the_goal(tmp_path):
    cfg = RunConfig(
        length_unit="m", output_dir=tmp_path, max_iterations=8, checkpoint_every=0,
        sweep=FrequencySweepConfig(frequencies_hz=[10e9]),
        sectors=[ThreatSectorConfig(az_step_deg=15.0, el_min_deg=0.0, el_max_deg=0.0)],
    )
    cfg.goal.reduction_db = 1.0
    cfg.boundary.ram_edge_taper = True
    cfg.boundary.taper_distance_m = 0.02
    lines = []
    opt = ShapeOptimizer(scaled_toy(0.5), cfg, log=lines.append)
    try:
        assert opt.cfg.rules.priority == "stealth" and opt.enforce
        start = np.asarray(opt.design.apply_jit(jnp.asarray(opt.design.theta0)))  # variables inside their rule ranges
        base_rules = opt.rule.report(start)
        res = opt.run()
    finally:
        opt.close()
    assert any(s.startswith("rule restoration") for s in lines)
    assert any(s.startswith("RAM_EDGE_TAPER") for s in lines)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["feasible"]
    # the goal was met, on the hard-shadow numbers, and the run stopped there
    assert summary["goal"]["met"] and res.goal["met"]
    assert summary["final"]["rcs"]["mean_dbsm"] <= summary["baseline"]["rcs"]["mean_dbsm"] - 1.0
    assert "RCS goal met" in summary["message"]
    # restoration moved the shape towards the rules: more rule items met than at the start, every
    # rule not met is marked as held at its best reachable value, and none ends worse than it started
    final_rules = summary["final"]["rules"]
    assert sum(r["met"] for r in final_rules) > sum(r["met"] for r in base_rules)
    assert all(r["met"] or r["held_at_best"] for r in final_rules)
    worse = [r["rule"] for r, b in zip(final_rules, base_rules) if r["margin"] < b["margin"] - 3e-3 and not r["met"]]
    assert not worse
    gain = sum(min(r["margin"], 0.0) ** 2 for r in final_rules) / sum(min(b["margin"], 0.0) ** 2 for b in base_rules)
    assert gain < 0.5  # the summed squared rule violation at least halves
    # what the brief holds fixed still holds
    assert abs(summary["final"]["geometry"]["volume_ratio"] - 1.0) < 0.006
    assert summary["final"]["aero"]["L_D"] >= 0.98 * summary["baseline"]["aero"]["L_D"] * (1 - 1e-3)  # solver tolerance
