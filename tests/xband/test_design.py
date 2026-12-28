"""Phase 2: toy aircraft, design variables, geometric constraints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xband_stealth_opt.cad import build_shape, fuse_solids, is_watertight, load_cad, pack_control_points
from xband_stealth_opt.cad.nurbs import CadModel, _volume
from xband_stealth_opt.cad.parameterization import DesignSpace, coincidence_groups
from xband_stealth_opt.cad.primitives import sphere
from xband_stealth_opt.cad.toy_aircraft import ToyAircraft, toy_aircraft
from xband_stealth_opt.geometry.constraints import GeometryModel, KeepInBox, KeepInSphere
from xband_stealth_opt.geometry.frame import detect_frame, tag_bodies
from xband_stealth_opt.schemas import StealthDesignRules


@pytest.fixture(scope="module")
def toy():
    return toy_aircraft()


@pytest.fixture(scope="module")
def design(toy):
    return DesignSpace(toy)


@pytest.fixture(scope="module")
def geom(toy, design):
    return GeometryModel(toy, frame=design.frame,
                         keep_in=[KeepInBox((0.05, 0.0, 0.0), (0.2, 0.05, 0.04), name="bay")])


def test_toy_aircraft_is_one_watertight_solid(toy, tmp_path):
    from OCP.TopAbs import TopAbs_SOLID

    from xband_stealth_opt.cad.nurbs import _count

    assert len(toy.patches) == 13 and set(toy.tags) == {"fuselage", "wing", "tail"}
    parts = build_shape(toy.patches)
    assert is_watertight(parts) and _count(parts, TopAbs_SOLID) == 4
    solid = fuse_solids(parts)
    assert is_watertight(solid) and _count(solid, TopAbs_SOLID) == 1
    assert 0 < _volume(solid) < _volume(parts)  # the overlaps are counted once


def test_frame_and_tags_are_detected_for_any_orientation(toy):
    x, _ = pack_control_points(toy)
    f = detect_frame(x)
    assert np.allclose(f.R, np.eye(3))
    # the same aircraft with the nose along -z and up along +y (like the F-16 file)
    Q = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # body -> model
    turned = CadModel(patches=[p.copy() for p in toy.patches], bodies=toy.bodies)
    for p in turned.patches:
        p.ctrlpts = p.ctrlpts @ Q + np.array([3.0, -2.0, 5.0])
    f2 = detect_frame(pack_control_points(turned)[0])
    assert np.allclose(f2.nose, [0, 0, -1]) and np.allclose(f2.up, [0, 1, 0])
    assert np.isclose(np.linalg.det(f2.R), 1.0)
    assert tag_bodies(turned, f2) == toy.tags
    assert np.allclose(detect_frame(pack_control_points(turned)[0], nose="-z", up="+y").R, f2.R)


def test_zero_design_is_the_original(design):
    assert design.n > 20 and len(design.names) == len(set(design.names))
    assert np.all(design.lower <= design.theta0) and np.all(design.theta0 <= design.upper)
    assert float(jnp.abs(design.apply(jnp.zeros(design.n)) - design.x0).max()) == 0.0


def test_designs_stay_symmetric_and_tied(design, geom):
    assert geom.symmetric_baseline
    gid, _ = coincidence_groups(design.x0)
    rng = np.random.default_rng(1)
    for _ in range(4):
        x = np.asarray(design.apply_jit(design.random_theta(rng)))
        assert geom.symmetry_error(x) < 1e-12
        spread = np.zeros(gid.max() + 1)
        for c in range(3):
            lo = np.full(gid.max() + 1, np.inf)
            hi = np.full(gid.max() + 1, -np.inf)
            np.minimum.at(lo, gid, x[:, c])
            np.maximum.at(hi, gid, x[:, c])
            spread = np.maximum(spread, hi - lo)
        assert spread.max() < 1e-12  # shared edges, poles and collapsed corners stay closed


def test_named_variables_do_what_they_say(design, geom):
    base = geom.report(design.x0)
    wing_edges = [e for e in geom.edge_report(design.x0) if e["aligned_rule"]]
    assert sorted(round(e["sweep_deg"]) for e in wing_edges) == [1, 30]

    th = design.theta(wing_le_sweep=15.0)
    x = np.asarray(design.apply_jit(th))
    sweeps = sorted(e["sweep_deg"] for e in geom.edge_report(x) if e["aligned_rule"])
    assert abs(sweeps[1] - 45.0) < 1e-6 and abs(sweeps[0] - sorted(e["sweep_deg"] for e in wing_edges)[0]) < 1e-6
    assert abs(design.describe(th)["wing_le_sweep_deg"] - 45.0) < 1e-9
    rep = geom.report(x)
    assert abs(rep["span"] - base["span"]) < 1e-12 and abs(rep["height"] - base["height"]) < 1e-12

    # cant: fins lean outward by shear, the height does not change
    th = design.theta(tail_cant=30.0)
    xb = design.frame.to_body(np.asarray(design.apply_jit(th)))
    tail = design.regions[[r.name for r in design.regions].index("tail")].weight > 0
    left = tail & (xb[:, 1] > 0)
    z = xb[left, 2]
    top, root = xb[left][z > z.max() - 1e-9], xb[left][z < z.min() + 1e-9]
    lean = np.degrees(np.arctan((top[:, 1].mean() - root[:, 1].mean()) / (z.max() - z.min())))
    assert abs(lean - 30.0) < 1e-6
    assert abs(geom.report(design.frame.to_model(xb))["height"] - base["height"]) < 1e-12


def test_chine_morph_keeps_width_and_crown(design, geom):
    x = np.asarray(design.apply_jit(design.theta(chine=1.0, chine_angle=50.0, tail_cant=0.0)))
    r = np.asarray(geom.sampler.points(jnp.asarray(x))[0])
    r0 = np.asarray(geom._r0)
    fus = geom.sampler.valid & (geom.sampler.pid == 0)
    assert abs(np.ptp(r[fus, 1]) - np.ptp(r0[fus, 1])) < 1e-9  # width untouched
    assert abs(np.ptp(r[fus, 2]) - np.ptp(r0[fus, 2])) < 1e-6  # crown and belly untouched
    # the flanks are pulled in: less volume, and at mid body the section is flatter near the chine
    assert geom.report(x)["volume_ratio"] < 0.9
    mid = fus & (np.abs(r0[:, 0]) < 0.02) & (np.abs(r0[:, 1]) > 0.75 * np.abs(r0[fus, 1]).max())
    assert np.abs(r[mid, 2]).mean() < 0.6 * np.abs(r0[mid, 2]).mean()


def test_volume_matches_the_cad_kernel(toy, geom):
    assert abs(geom.volume0 / _volume(build_shape(toy.patches)) - 1.0) < 1e-6
    s = sphere(0.3)
    g = GeometryModel(s, spacing=0.02)
    assert abs(g.volume0 / (4 / 3 * np.pi * 0.3**3) - 1.0) < 1e-6
    assert np.allclose(g.extents0, 0.6, rtol=2e-3)


def test_keep_in_margins(geom, design):
    s = sphere(0.3)
    g = GeometryModel(s, spacing=0.02, keep_in=[KeepInSphere((0.05, 0.0, 0.0), 0.1, name="tank", clearance=0.01)])
    x, _ = pack_control_points(s)
    hard = float(g.keep_in_margins(jnp.asarray(x), smooth=False)[0])
    soft = float(g.keep_in_margins(jnp.asarray(x))[0])
    assert abs(hard - (0.3 - 0.05 - 0.1 - 0.01)) < 2e-4
    assert hard - 0.002 * 0.6 <= soft <= hard
    # toy aircraft: the bay sits inside the fuselage although the wing passes through it
    assert geom.exterior.sum() < geom.sampler.valid.sum()
    m0 = geom.report(design.x0)["keep_in"]["bay"]
    assert 0.005 < m0 < 0.05
    # squeezing the fuselage into a wedge eats the margin
    x = np.asarray(design.apply_jit(design.theta(chine=1.0)))
    assert geom.report(x)["keep_in"]["bay"] < m0


def test_alignment_penalty(geom, design):
    assert float(geom.alignment_penalty(jnp.asarray(design.x0))) > 1.0
    # a wing whose leading and trailing edges both sit at 45 degrees has nothing to pay
    aligned = toy_aircraft(ToyAircraft(le_sweep_deg=45.0, root_chord=0.3, tip_chord=0.3))
    g = GeometryModel(aligned)
    x, _ = pack_control_points(aligned)
    assert float(g.alignment_penalty(jnp.asarray(x))) < 1e-12
    off = toy_aircraft(ToyAircraft(le_sweep_deg=48.0, root_chord=0.3, tip_chord=0.3))  # 1 degree past the tolerance
    g = GeometryModel(off, rules=StealthDesignRules())
    x, _ = pack_control_points(off)
    assert abs(float(g.alignment_penalty(jnp.asarray(x))) - 0.01) < 1e-4


def test_constraint_gradients_match_finite_differences(geom, design):
    assert geom.constraint_names() == ["volume", "length_max", "length_min", "span_max", "span_min", "height_max",
                                       "height_min", "keep_in:bay"]

    def f(th):
        x = design.apply(th)
        return jnp.concatenate([geom.constraints(x), jnp.atleast_1d(geom.alignment_penalty(x))])

    rng = np.random.default_rng(3)
    th = jnp.asarray(design.random_theta(rng, 0.5))
    J = np.asarray(jax.jacrev(f)(th))
    v = rng.normal(size=design.n) * design.scale
    h = 1e-5
    fd = np.asarray(f(th + h * v) - f(th - h * v)) / (2 * h)
    assert np.allclose(J @ v, fd, rtol=2e-5, atol=1e-9)
    c0 = np.asarray(geom.constraints(jnp.asarray(design.x0)))
    assert np.all(c0 > 0)  # the original aircraft satisfies its own limits


def test_move_budget_and_deviation_map(toy, design, tmp_path):
    rules = StealthDesignRules(max_move_mm=5.0)
    g = GeometryModel(toy, rules=rules, frame=design.frame, spacing=0.02)
    assert g.constraint_names()[-1] == "move_budget"
    d = DesignSpace(toy, rules=rules, chine_stations=0, sweep=False, cant=False, blend=False, flatten=False)
    assert np.all(d.upper <= 0.005 + 1e-12)  # the cage itself cannot move anything farther than the budget
    # with a budget every variable's range is tied to it: none can, alone, move the skin much past it,
    # and a rule range that is out of reach (25 deg of cant on an upright fin) gives way to the budget
    full = DesignSpace(toy, rules=rules)
    assert np.abs(np.asarray(full.apply_jit(full.theta0)) - full.x0).max() == 0.0  # the start is the original
    assert any("tail_cant" in n for n in full.notes)
    assert full.lower[full.index("tail_cant")] == 0.0 and 0.0 < full.upper[full.index("tail_cant")] < 3.0
    for k in range(full.n):
        t = full.theta0.copy()
        t[k] = full.upper[k] if full.upper[k] > full.theta0[k] else full.lower[k]
        assert np.linalg.norm(np.asarray(full.apply_jit(t)) - full.x0, axis=1).max() < 0.005 * 1.05
    x = np.asarray(d.apply_jit(d.random_theta(np.random.default_rng(0))))
    dev = g.save_deviation_map(x, tmp_path / "dev.png", 1000.0, "mm")
    assert (tmp_path / "dev.png").stat().st_size > 10_000
    assert 0 < dev["max"] <= 0.005 * np.sqrt(3) + 1e-12
    assert abs(float(g.max_move(jnp.asarray(x), smooth=False)) - dev["max"]) < 1e-12
    assert np.asarray(g.constraints(jnp.asarray(x)))[-1] < 1.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_random_designs_export_watertight_step(design, tmp_path, seed):
    th = design.random_theta(np.random.default_rng(seed))
    path = tmp_path / f"design_{seed}.step"
    shape = design.export_step(th, path)  # raises if not watertight
    assert is_watertight(shape)
    back = load_cad(str(path))
    assert is_watertight(back.shape)
    assert abs(_volume(back.shape) / _volume(shape) - 1.0) < 1e-6
    # true to scale: the re-imported solid has the size the design says it has
    x = np.concatenate([p.ctrlpts.reshape(-1, 3) for p in back.patches])
    xd = np.asarray(design.apply_jit(th))
    assert np.allclose(np.ptp(x, axis=0)[:2], np.ptp(xd, axis=0)[:2], rtol=0.02)
