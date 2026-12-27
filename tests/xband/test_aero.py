"""Phase 3: vortex lattice, drag build-up, aircraft aerodynamics from the NURBS skin."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xband_stealth_opt.aero import vlm_solver as vlm
from xband_stealth_opt.aero.aircraft import AeroModel
from xband_stealth_opt.aero.drag import atmosphere, korn_wave_drag, skin_friction
from xband_stealth_opt.cad.parameterization import DesignSpace
from xband_stealth_opt.cad.toy_aircraft import toy_aircraft
from xband_stealth_opt.geometry.constraints import GeometryModel
from xband_stealth_opt.schemas import AeroConstraints


def _wing(span, root, tip, le_sweep_deg, n):
    y = np.linspace(-span / 2, span / 2, n + 1)
    c = root + (tip - root) * np.abs(y) / (span / 2)
    le = np.stack([-np.abs(y) * np.tan(np.deg2rad(le_sweep_deg)), y, 0 * y], 1)
    te = le.copy()
    te[:, 0] -= c
    return le, te


def test_horseshoe_matches_biot_savart_integration():
    def seg(p, s, e, n):
        t = (np.arange(n) + 0.5) / n
        x = s + (e - s) * t[:, None]
        r = p - x
        return np.sum(np.cross((e - s) / n, r) / np.linalg.norm(r, axis=1)[:, None] ** 3, 0) / (4 * np.pi)

    a, b = np.array([0.0, -0.5, 0.0]), np.array([-0.2, 0.6, 0.1])
    d, p, far = np.array([-1.0, 0.0, 0.0]), np.array([-0.4, 0.1, 0.3]), 2000.0
    ref = seg(p, a + far * d, a, 400000) + seg(p, a, b, 20000) + seg(p, b, b + far * d, 400000)
    got = np.asarray(vlm._horseshoe(jnp.asarray(p), jnp.asarray(a), jnp.asarray(b), jnp.asarray(d), 1e-20))
    assert np.allclose(got, ref, atol=2e-6)


def test_lift_slopes_against_references():
    # Warren 12 planform, the classic vortex-lattice benchmark: CL_alpha = 2.743, Cm_alpha = -3.10 per rad
    le, te = _wing(2 * np.sqrt(2), 1.5, 0.5, 53.54, 32)
    pf = vlm.planform(le, te)
    assert abs(float(pf["area"]) - 2 * np.sqrt(2)) < 1e-12
    r = vlm.polar(vlm.make_lattice(le, te, 8), 0.0, float(pf["area"]), 1.0, (0.0, 0.0, 0.0))
    assert abs(float(r["CLa"]) / 2.743 - 1) < 0.03 and abs(float(r["Cma"]) / -3.10 - 1) < 0.03
    # rectangular wings: Helmbold's formula (a few percent high for this planform), and the 2-D limit 2 pi
    for ar, tol in ((4.0, 0.06), (8.0, 0.06)):
        le, te = _wing(ar, 1.0, 1.0, 0.0, 40)
        r = vlm.polar(vlm.make_lattice(le, te, 6), 0.0, ar, 1.0, (0.0, 0.0, 0.0))
        assert abs(float(r["CLa"]) / (2 * np.pi * ar / (2 + np.sqrt(4 + ar**2))) - 1) < tol
        assert abs(float(r["x_np"]) + 0.25) < 0.02  # neutral point at quarter chord
    le, te = _wing(200.0, 1.0, 1.0, 0.0, 40)
    r = vlm.polar(vlm.make_lattice(le, te, 6), 0.0, 200.0, 1.0, (0.0, 0.0, 0.0))
    assert abs(float(r["CLa"]) / (2 * np.pi) - 1) < 0.03


def test_induced_drag_of_an_elliptic_wing():
    b = 8.0
    y = np.linspace(-b / 2, b / 2, 49)
    c = 1.2732 * np.sqrt(np.maximum(1 - (2 * y / b) ** 2, 1e-6))
    le = np.stack([0.25 * c, y, 0 * y], 1)
    te = le.copy()
    te[:, 0] -= c
    pf = vlm.planform(le, te)
    s = vlm.solve(vlm.make_lattice(le, te, 6), 0.1, 0.0, float(pf["area"]), 1.0, (0.0, 0.0, 0.0))
    ar = float(pf["span"] ** 2 / pf["area"])
    e = float(s["CL"] ** 2 / (np.pi * ar * s["CDi"]))
    assert 0.95 < e < 1.05 and float(s["CDi"]) > 0


def test_compressibility_follows_prandtl_glauert():
    le, te = _wing(4.0, 1.0, 1.0, 0.0, 30)
    lat = vlm.make_lattice(le, te, 6)
    c0 = float(vlm.polar(lat, 0.0, 4.0, 1.0, (0.0, 0.0, 0.0))["CLa"])
    for mach in (0.6, 0.8):
        beta = np.sqrt(1 - mach**2)
        ref = (2 * np.pi * 4 / (2 + np.sqrt(4 + 16 * beta**2))) / (2 * np.pi * 4 / (2 + np.sqrt(20.0)))
        assert abs(float(vlm.polar(lat, mach, 4.0, 1.0, (0.0, 0.0, 0.0))["CLa"]) / c0 / ref - 1) < 0.02


def test_drag_handbook_values():
    atm = atmosphere(11000.0)
    assert abs(atm["T"] - 216.65) < 0.01 and abs(atm["rho"] - 0.3639) < 0.001 and abs(atm["a"] - 295.07) < 0.1
    assert abs(float(skin_friction(1e7, 0.0)) - 0.0030) < 1e-4
    # no wave drag well below the critical Mach number, some above it; sweep delays it
    assert float(korn_wave_drag(0.6, 0.3, 0.06, 0.0)) == 0.0
    assert float(korn_wave_drag(0.85, 0.3, 0.12, 0.0)) > float(korn_wave_drag(0.85, 0.3, 0.12, np.deg2rad(35))) >= 0.0


@pytest.fixture(scope="module")
def toy_aero():
    m = toy_aircraft()
    d = DesignSpace(m)
    g = GeometryModel(m, frame=d.frame)
    return d, g, AeroModel(m, d.regions, g, AeroConstraints())


def test_aircraft_aero_from_the_nurbs_skin(toy_aero):
    d, g, a = toy_aero
    assert [s["region"] for s in a.surfaces] == ["wing", "tail", "tail"]
    # the lattice found the true planform: 0.5 * (0.42 + 0.14) * 1.0
    assert abs(a.sref - 0.28) < 1e-6 and abs(a.bref - 1.0) < 1e-9
    b = a.baseline
    assert 3.5 < b["CLa"] < 5.5 and 8 < b["L_D"] < 16 and b["CD0"] > 0 and b["CDi"] > 0
    assert abs(b["thickness_ratio"] - 0.06) < 0.003  # recovered from the wing volume
    lo, hi = a.cfg.static_margin
    assert abs(b["static_margin"] - 0.5 * (lo + hi)) < 1e-3  # no CG given: the original sits mid-range
    assert np.all(np.asarray(a.constraints(jnp.asarray(d.x0))) > 0)
    # more sweep: lower lift slope, neutral point moves aft
    r = a.report(d.apply_jit(d.theta(wing_le_sweep=10.0, wing_te_sweep=10.0)))
    assert r["CLa"] < b["CLa"] and r["x_np"] < b["x_np"] and 0.6 < r["min_chord_ratio"] < 1.0
    # pulling only the leading edge back shrinks the tip chord: the chord limit catches it
    c = np.asarray(a.constraints(d.apply_jit(d.theta(wing_le_sweep=15.0))))
    assert c[a.constraint_names().index("min_chord")] < 0


def test_aero_constraint_gradients(toy_aero):
    d, g, a = toy_aero

    def f(th):
        return a.constraints(d.apply(th))

    rng = np.random.default_rng(0)
    th = jnp.asarray(d.random_theta(rng, 0.4))
    J = np.asarray(jax.jacrev(f)(th))
    v = rng.normal(size=d.n) * d.scale
    h = 1e-5
    fd = np.asarray(f(th + h * v) - f(th - h * v)) / (2 * h)
    assert np.allclose(J @ v, fd, rtol=1e-4, atol=1e-8)
