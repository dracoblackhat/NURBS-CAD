"""Materials (TMM), PO-IBC and MoM-IBC validation."""

import json

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from cem_shape_opt import analytic as an
from cem_shape_opt import curved_cem as cc
from cem_shape_opt import materials as mt
from cem_shape_opt import po_ibc
from cem_shape_opt.cad_io import NurbsPatch, extract_patches, make_default_shell, pack_control_points
from cem_shape_opt.solvers import compute_rcs, normalize_solver

cq = pytest.importorskip("cadquery")

F = np.array([1e9, 10e9, 18e9])


def flat_plate(a, b):
    cp = np.array([[[-a / 2, -b / 2, 0], [-a / 2, b / 2, 0]], [[a / 2, -b / 2, 0], [a / 2, b / 2, 0]]], float)
    return NurbsPatch(degree_u=1, degree_v=1, ctrlpts=cp, weights=np.ones((2, 2)),
                      knots_u=np.array([0.0, 1.0]), knots_v=np.array([0.0, 1.0]),
                      mults_u=np.array([2, 2]), mults_v=np.array([2, 2]))


def sphere(radius_mm):
    return extract_patches(cq.Workplane().sphere(radius_mm).val().wrapped)


# ------------------------------------------------------------------ materials


def test_pec_and_free_space_limits():
    rte, rtm = mt.fresnel("pec", F, [0, 30, 80])
    assert np.allclose(rte, -1) and np.allclose(rtm, -1)
    r = mt.stack_response(mt.Stack([], "free_space"), F, [1.0, 0.3])
    assert np.allclose(r.r_te, 0) and np.allclose(r.t_tm, 1)


def test_dielectric_half_space_fresnel_and_brewster():
    hs = mt.Stack([], mt.Material("d", eps_r=4.0))
    brewster = np.rad2deg(np.arctan(2.0))
    rte, rtm = mt.fresnel(hs, [5e9], [0.0, brewster, 60.0])
    assert np.allclose(rte[0, 0], (1 - 2) / (1 + 2))
    assert abs(rtm[0, 1]) < 1e-9  # no TM reflection at the Brewster angle
    th = np.deg2rad(60.0)
    ct = np.sqrt(4 - np.sin(th) ** 2)
    assert np.allclose(rte[0, 2], (np.cos(th) - ct) / (np.cos(th) + ct))


def test_lossless_slab_conserves_energy_and_matches_airy():
    n, t = 2.0, 4e-3
    slab = mt.Stack([mt.Layer(mt.Material("d", eps_r=n * n), t)], "free_space")
    r = mt.stack_response(slab, F, np.cos(np.deg2rad([0, 40, 70])))
    assert np.allclose(r.R_te + r.T_te, 1) and np.allclose(r.R_tm + r.T_tm, 1)
    k0 = 2 * np.pi * F / mt.C0
    r12 = (1 - n) / (1 + n)
    ph = np.exp(-2j * k0 * n * t)
    airy = r12 * (1 - ph) / (1 - r12**2 * ph)
    assert np.allclose(r.r_te[:, 0], airy)


@pytest.mark.parametrize("metal", ["aluminum", "copper", "titanium"])
def test_thick_metal_is_leontovich(metal):
    sigma = mt.MATERIALS[metal].sigma
    zs = np.asarray(mt.surface_impedance(mt.preset(metal, thickness_mm=2.0), F))
    ref = np.asarray(mt.thick_conductor_impedance(F, sigma))
    assert np.allclose(zs, ref, rtol=1e-4)
    d = float(mt.skin_depth(10e9, sigma))
    assert d == pytest.approx(np.sqrt(2 / (2 * np.pi * 10e9 * mt.MU0 * sigma)))
    assert float(mt.MATERIALS[metal].skin_depth(10e9)) == pytest.approx(d, rel=1e-4)
    # thousands of skin depths: no overflow, no transmission
    r = mt.stack_response(mt.preset(metal, thickness_mm=50.0), F, [1.0, 0.2])
    assert np.all(np.isfinite(r.r_te)) and np.all(np.asarray(r.T_te) < 1e-30)


def test_thin_metal_is_resistive_sheet_with_transmission():
    sigma, t = 3.5e7, 5e-9  # 5 nm film, t << skin depth everywhere
    rs = float(mt.sheet_resistance(sigma, t))
    film = mt.preset("aluminum", thickness_mm=t * 1e3)
    sheet = mt.preset("resistive_sheet", rs=rs)
    a, b = mt.stack_response(film, F, [1.0, 0.5]), mt.stack_response(sheet, F, [1.0, 0.5])
    assert np.allclose(a.r_te, b.r_te, atol=1e-4) and np.allclose(a.t_tm, b.t_tm, atol=1e-4)
    assert np.allclose(b.r_te[:, 0], -mt.ETA0 / (2 * rs + mt.ETA0))
    assert np.allclose(b.t_te[:, 0], 2 * rs / (2 * rs + mt.ETA0))
    assert np.all(np.asarray(a.T_te) > 1e-4)  # partial transmission (Rs = 5.7 ohm/sq)
    assert np.allclose(a.R_te + a.T_te + a.A_te, 1)


def test_metal_thickness_sweep_is_monotonic_between_limits():
    f = 10e9
    d = float(mt.skin_depth(f, 2.38e6))
    T = [float(mt.stack_response(mt.preset("titanium", thickness_mm=x * d * 1e3), f).T_te[0, 0])
         for x in (0.01, 0.1, 1.0, 5.0, 20.0)]
    assert all(a > b for a, b in zip(T[:-1], T[1:])) and T[-1] < 1e-15


def test_salisbury_null_and_jaumann_bandwidth():
    s = mt.preset("salisbury", f0_ghz=10, spacer_eps=1.0)
    r = np.abs(np.asarray(mt.fresnel(s, [5e9, 10e9, 20e9], 0.0)[0][:, 0]))
    assert r[1] < 1e-6 and r[0] > 0.3 and r[2] > 0.99  # null at f0, short at 2 f0
    f = np.linspace(4e9, 16e9, 61)
    bw = lambda st: np.mean(20 * np.log10(np.abs(np.asarray(mt.fresnel(st, f, 0.0)[0][:, 0]))) < -15)
    assert bw(mt.preset("jaumann", f0_ghz=10, n_sheets=3)) > 1.5 * bw(mt.preset("salisbury", f0_ghz=10))


def test_dispersion_models_and_passivity():
    f = np.linspace(1e9, 18e9, 9)
    for name in ("magram", "ferrite", "lossy_foam"):
        m = mt.MATERIALS[name]
        assert np.all(np.asarray(m.eps(f)).imag <= 0) and np.all(np.asarray(m.mu(f)).imag <= 0)
    tab = mt.Table(freqs=[1e9, 3e9], values=[4 - 1j, 2 - 3j])
    assert np.allclose(tab(np.array([0.5e9, 2e9, 9e9])), [4 - 1j, 3 - 2j, 2 - 3j])
    for name in mt.PRESETS:
        r = mt.stack_response(mt.preset(name), f, [1.0, 0.5, 0.1])
        for A in (r.A_te, r.A_tm):
            assert np.all(np.asarray(A) > -1e-9), name  # passive: never reflects more than it receives


def test_stack_is_differentiable():
    def refl(p):
        t, sig = p
        st = mt.Stack([mt.Layer(mt.MATERIALS["magram"], t), mt.Layer(mt.Material("m", sigma=sig), 1e-6)], "free_space")
        r = mt.stack_response(st, jnp.array([8e9, 12e9]), jnp.array([1.0, 0.6]))
        return jnp.sum(r.R_te + r.R_tm)

    p0 = jnp.array([1.5e-3, 2.0e5])
    g = np.asarray(jax.grad(refl)(p0))
    for i, h in enumerate([1e-8, 1.0]):
        e = np.zeros(2)
        e[i] = h
        fd = (refl(p0 + e) - refl(p0 - e)) / (2 * h)
        assert g[i] == pytest.approx(float(fd), rel=1e-4)


def test_config_files_and_specs(tmp_path):
    cfg = {
        "materials": {
            "my_ram": {"eps_r": [14.0, -0.7],
                       "mu_r": {"model": "lorentz", "inf": 1.0, "delta": 3.5, "f0_ghz": 6.0, "gamma_ghz": 24.0}},
            "tab": {"eps_r": {"model": "table", "freq_ghz": [2, 18], "re": [5, 4], "im": [-1, -2]}},
            "gl": {"eps_r": 4.2, "loss_tangent": 0.02},
        },
        "stacks": {
            "skin": {"layers": [{"material": "my_ram", "thickness_mm": 1.2},
                                {"sheet_resistance": 400},
                                {"material": "aluminum", "thickness_um": 800}],
                     "backing": "free_space"},
            "screen": {"preset": "salisbury", "f0_ghz": 10},
            "glass": {"layers": [{"material": "gl", "thickness_mm": 3}], "backing": "tab"},
        },
        "default": "skin",
        "patches": {0: "screen"},
    }
    pj = tmp_path / "m.json"
    pj.write_text(json.dumps(cfg))
    import yaml

    py = tmp_path / "m.yaml"
    py.write_text(yaml.safe_dump(cfg))
    cj, cy = mt.load_material_config(pj), mt.load_material_config(str(py))
    for c in (cj, cy):
        assert c.default == "skin" and len(c.stack.layers) == 3
        assert c.stack.layers[2].thickness == pytest.approx(8e-4)
        assert [s.name for s in c.for_patches(2)] == ["screen", "skin"]
        assert np.asarray(c.materials["gl"].eps(1e9)) == pytest.approx(4.2 * (1 - 0.02j))
    assert np.allclose(mt.surface_impedance(cj.stack, F), mt.surface_impedance(cy.stack, F))
    # the same magnetic material as the built-in one
    a = mt.stack_response(mt.Stack([mt.Layer(cj.materials["my_ram"], 1e-3)], "pec"), F)
    b = mt.stack_response(mt.preset("magram", thickness_mm=1.0), F)
    assert np.allclose(a.r_te, b.r_te)

    s = mt.parse_material_spec("aluminum:thickness_mm=0.5,backing=pec")
    assert s.layers[0].thickness == pytest.approx(5e-4) and s.backing == "pec"
    assert complex(mt.parse_material_spec("impedance:zs=200+150j").layers[0].sheet_resistance) == 200 + 150j
    with pytest.raises(KeyError):
        mt.preset("unobtainium")
    with pytest.raises(ValueError, match="gain"):
        mt.material_from_dict({"eps_r": [3.0, 0.5]})
    with pytest.raises(ValueError, match="unknown keys"):
        mt.load_material_config({"stack": {"layers": [], "bcking": "pec"}})


# --------------------------------------------------------------------- PO-IBC


def test_po_ibc_equals_pec_po():
    shell = make_default_shell(600, 300, 150)
    az = np.arange(0, 181, 15.0)
    a = cc.monostatic_rcs(shell, [3e9, 8e9], az, 10.0, length_scale=1e-3).sigma
    b = po_ibc.monostatic_rcs(shell, [3e9, 8e9], az, 10.0, "pec", length_scale=1e-3).sigma
    assert np.allclose(a, b, rtol=1e-10, atol=1e-14 * a.max())
    a = cc.bistatic_rcs(shell, [3e9], 20.0, 5.0, az, -10.0, length_scale=1e-3).sigma
    b = po_ibc.bistatic_rcs(shell, [3e9], 20.0, 5.0, az, -10.0, "pec", length_scale=1e-3).sigma
    assert np.allclose(a, b, rtol=1e-10, atol=1e-14 * a.max())


@pytest.mark.parametrize("spec", ["magram", "salisbury", "dallenbach", "aluminum:thickness_mm=1e-5",
                                  "ram_multilayer"])
def test_po_ibc_plate_scales_with_fresnel(spec):
    """Monostatic plate RCS = |R(theta)|^2 x PEC plate; H is TE and V is TM
    in the az = 0 cut; no cross-polarisation."""
    p, f = [flat_plate(0.3, 0.2)], np.array([5e9, 10e9])
    th = np.array([0.0, 10.0, 25.0, 40.0])
    pec = cc.monostatic_rcs(p, f, 0.0, 90 - th).sigma
    s = po_ibc.monostatic_rcs(p, f, 0.0, 90 - th, spec).sigma
    rte, rtm = mt.fresnel(spec, f, th)
    assert np.allclose(s[..., 0, 0] / pec[..., 0, 0], np.abs(rte) ** 2, atol=2e-5)
    assert np.allclose(s[..., 1, 1] / pec[..., 1, 1], np.abs(rtm) ** 2, atol=2e-5)
    assert np.abs(s[..., 0, 1]).max() < 1e-20 * pec.max() + 1e-25


def test_po_ibc_bistatic_specular_uses_oblique_coefficient():
    """Specular bistatic lobe of a coated plate at 50 deg incidence."""
    p, f, th = [flat_plate(0.4, 0.4)], [10e9], 50.0
    spec = "salisbury"
    pec = cc.bistatic_rcs(p, f, 0.0, 90 - th, 180.0, 90 - th).sigma[0, ..., :, :]
    s = po_ibc.bistatic_rcs(p, f, 0.0, 90 - th, 180.0, 90 - th, spec).sigma[0]
    rte, rtm = mt.fresnel(spec, f, th)
    assert s[..., 0, 0] / pec[..., 0, 0] == pytest.approx(abs(rte[0, 0]) ** 2, rel=1e-4)
    assert s[..., 1, 1] / pec[..., 1, 1] == pytest.approx(abs(rtm[0, 0]) ** 2, rel=1e-4)
    assert abs(rte[0, 0]) ** 2 != pytest.approx(abs(rtm[0, 0]) ** 2, rel=0.05)  # the test is not degenerate


def test_po_ibc_sphere_optics_limit_and_per_patch_materials():
    a, f = 0.5, [6e9]
    patches = sphere(a * 1e3)
    st = mt.preset("magram")
    r = po_ibc.monostatic_rcs(patches, f, [0.0, 70.0], [0.0, 30.0], st, length_scale=1e-3)
    R0 = abs(mt.fresnel(st, f, 0.0)[0][0, 0]) ** 2
    assert np.allclose(r.pol("HH"), np.pi * a**2 * R0, rtol=0.03)
    assert np.allclose(r.pol("VV"), np.pi * a**2 * R0, rtol=0.03)
    # a list with one (identical) stack per patch gives the same answer as one stack
    plate = [flat_plate(0.2, 0.2), flat_plate(0.2, 0.2)]
    plate[1].ctrlpts = plate[1].ctrlpts + np.array([0.2, 0, 0])
    one = po_ibc.monostatic_rcs(plate, f, 0.0, [90.0, 70.0], "magram").sigma
    two = po_ibc.monostatic_rcs(plate, f, 0.0, [90.0, 70.0], ["magram", "magram"]).sigma
    mix = po_ibc.monostatic_rcs(plate, f, 0.0, [90.0, 70.0], ["magram", "pec"]).sigma
    assert np.allclose(one, two, rtol=1e-12)
    assert mix[0, 0, 0, 0] > 1.5 * one[0, 0, 0, 0]


def test_po_ibc_gradients_shape_and_material():
    shell = make_default_shell(600, 300, 150)
    x, _ = pack_control_points(shell)
    q = cc.build_quadrature(shell, 3e9, length_scale=1e-3, order=4)
    fn = po_ibc.make_monostatic_fn(q, [2e9, 3e9], [20.0, 60.0], [0.0, 10.0], "magram", shadow_width=0.05)
    loss = lambda xx: jnp.sum(jnp.log(fn(xx)[..., 0, 0] + fn(xx)[..., 1, 1]))
    g = np.asarray(jax.grad(loss)(jnp.asarray(x)))
    assert np.all(np.isfinite(g)) and np.abs(g).max() > 0
    rng = np.random.default_rng(0)
    d = rng.normal(size=x.shape)
    h = 1e-4
    fd = (loss(jnp.asarray(x + h * d)) - loss(jnp.asarray(x - h * d))) / (2 * h)
    assert float(np.sum(g * d)) == pytest.approx(float(fd), rel=2e-4)

    # gradient w.r.t. coating thickness through TMM + PO
    geom = cc.surface_geometry(jnp.asarray(x), q)
    rh = cc.direction(np.array([30.0]), np.array([0.0]))
    e = cc.pol_basis(np.array([30.0]), np.array([0.0]))

    def sig(t):
        st = mt.preset("magram").with_thicknesses([t])
        I = po_ibc.po_ibc_scattering(geom, [3e9], -rh, rh, e, e, st)
        return jnp.sum(jnp.abs(I) ** 2)

    gt = float(jax.grad(sig)(1.5e-3))
    fdt = float((sig(1.5e-3 + 1e-8) - sig(1.5e-3 - 1e-8)) / 2e-8)
    assert gt == pytest.approx(fdt, rel=1e-4) and gt < 0  # thicker absorber, less return here


@pytest.mark.parametrize("method", ["L-BFGS-B", "SLSQP"])
def test_joint_geometry_and_thickness_optimisation(method):
    """One jitted value_and_grad drives SciPy on control points and layer
    thicknesses at the same time."""
    from scipy.optimize import minimize

    from cem_shape_opt import po_ibc_solver

    shell = make_default_shell(600, 300, 150)
    x0, _ = pack_control_points(shell)
    q = cc.build_quadrature(shell, 6e9, length_scale=1e-3, order=4)
    st = mt.preset("ram_multilayer")
    vg, t0 = po_ibc_solver.joint_value_and_grad(q, [4e9, 6e9], np.arange(-20, 21, 10.0), 0.0, st)
    assert len(t0) == 3
    nx = x0.size
    ts, xs = 1e-3, 1.0  # variables in mm for both blocks

    def fun(z):
        v, (gx, gt) = vg(jnp.asarray(x0 + xs * z[:nx].reshape(-1, 3)), jnp.asarray(z[nx:] * ts))
        return float(v), np.concatenate([np.asarray(gx).ravel() * xs, np.asarray(gt) * ts])

    z0 = np.concatenate([np.zeros(nx), t0 / ts])
    j0, g0 = fun(z0)
    assert np.all(np.isfinite(g0)) and np.abs(g0[:nx]).max() > 0 and np.abs(g0[nx:]).max() > 0
    # finite-difference check of the thickness block
    e = np.zeros_like(z0)
    e[nx + 1] = 1e-4
    assert g0[nx + 1] == pytest.approx((fun(z0 + e)[0] - fun(z0 - e)[0]) / 2e-4, rel=1e-3)
    bounds = [(-2.0, 2.0)] * nx + [(0.5 * t / ts, 1.5 * t / ts) for t in t0]
    r = minimize(fun, z0, jac=True, method=method, bounds=bounds, options=dict(maxiter=8))
    assert r.fun < j0 - 0.5
    assert np.abs(r.x[:nx]).max() > 1e-6 and np.abs(r.x[nx:] - z0[nx:]).max() > 1e-6  # both blocks moved


def test_optimizer_accepts_material():
    from cem_shape_opt import shape_optimizer as so

    shell = make_default_shell(600, 300, 150)
    sec = [so.Sector(freqs=[3e9], az=np.arange(-20, 21, 10.0), material="magram")]
    pec = [so.Sector(freqs=[3e9], az=np.arange(-20, 21, 10.0))]
    db_m = so.evaluate_sectors(shell, sec, length_scale=1e-3)
    db_p = so.evaluate_sectors(shell, pec, length_scale=1e-3)
    assert 1.5 < float(db_p[0] - db_m[0]) < 12.0
    r = so.optimize_shape(shell, sec, param="ffd", length_scale=1e-3, max_iter=4, quad_order=4,
                          param_kw=dict(fixed_layers=1))
    assert r.sector_db_after[0] < r.sector_db_before[0]


# -------------------------------------------------------------------- MoM-IBC


def test_mie_reference_limits():
    # Rayleigh limit of a PEC sphere: sigma = 9 pi a^2 (ka)^4
    a, f = 0.01, 0.2e9
    ka = 2 * np.pi * f / mt.C0 * a
    assert an.mie_ibc_backscatter(a, [f])[0] == pytest.approx(9 * np.pi * a**2 * ka**4, rel=2e-3)
    # optics limit: pi a^2 |R|^2 ; and Zs = eta0 gives zero backscatter (Weston)
    big = an.mie_ibc_backscatter(1.0, [15e9], 120.0)[0]
    assert big == pytest.approx(np.pi * ((120 - mt.ETA0) / (120 + mt.ETA0)) ** 2, rel=0.02)
    assert an.mie_ibc_backscatter(0.05, [3e9], mt.ETA0)[0] < 1e-12


@pytest.fixture(scope="module")
def sphere_mom():
    from cem_shape_opt import mom_ibc

    a, f = 0.05, 3e9  # ka = 3.14, resonance region
    patches = sphere(a * 1e3)
    mesh = mom_ibc.build_mesh(patches, f, 1e-3, cells_per_wavelength=8)
    return a, f, patches, mesh


def test_mom_mesh_is_closed(sphere_mom):
    a, f, patches, mesh = sphere_mom
    assert mesh.n_boundary_edges == 0 and mesh.n_degenerate_edges > 0  # watertight, poles carry no unknowns
    # every cell has 4 edges, each live edge is shared by exactly two cells
    assert 2 * mesh.n_dof == 4 * mesh.n_cells - mesh.n_degenerate_edges
    # curvilinear cells reproduce the sphere
    rad = np.linalg.norm(mesh.nodes.reshape(-1, 3), axis=1)
    assert np.allclose(rad, a, rtol=1e-9)


@pytest.mark.parametrize("zs", [0.0, 100.0, 200 + 150j])
def test_mom_ibc_sphere_matches_mie(sphere_mom, zs):
    from cem_shape_opt import mom_ibc

    a, f, patches, mesh = sphere_mom
    stack = mt.preset("impedance", zs=zs) if zs else "pec"
    r = mom_ibc.monostatic_rcs(patches, [f], [0.0, 37.0], [0.0, 20.0], stack, mesh=mesh)
    ref = 10 * np.log10(an.mie_ibc_backscatter(a, [f], zs)[0])
    assert np.allclose(r.pol_dbsm("HH"), ref, atol=0.35)
    assert np.allclose(r.pol_dbsm("VV"), ref, atol=0.35)
    assert r.pol_dbsm("HV").max() < ref - 40
    e = mom_ibc.monostatic_rcs(patches, [f], [0.0], [0.0], stack, mesh=mesh, solver_kw=dict(formulation="efie"))
    assert e.pol_dbsm("VV")[0, 0] == pytest.approx(ref, abs=0.2)  # away from resonances EFIE-IBC agrees


def test_mom_ibc_bistatic_matches_mie(sphere_mom):
    from cem_shape_opt import mom_ibc

    a, f, patches, mesh = sphere_mom
    th = np.array([0.0, 45.0, 90.0, 135.0, 180.0])
    zs = 150 + 80j
    b = mom_ibc.bistatic_rcs(patches, [f], 0.0, 0.0, 180 - th, 0.0, mt.preset("impedance", zs=zs), mesh=mesh)
    perp, par = an.mie_ibc_bistatic(a, f, th, zs)
    assert np.allclose(b.pol_dbsm("VV")[0], 10 * np.log10(perp), atol=0.5)
    assert np.allclose(b.pol_dbsm("HH")[0], 10 * np.log10(par), atol=0.5)


def test_mom_ibc_thick_metal_equals_pec_and_guards(sphere_mom):
    from cem_shape_opt import mom_ibc

    a, f, patches, mesh = sphere_mom
    r = compute_rcs(patches, [f], [0.0], [0.0], solver="mom-ibc", material="copper:thickness_mm=1", mesh=mesh)
    assert r.pol_dbsm("VV")[0, 0] == pytest.approx(10 * np.log10(an.mie_ibc_backscatter(a, [f])[0]), abs=0.2)
    with pytest.raises(MemoryError):
        mom_ibc.MoMSolver(mesh, "pec", max_unknowns=10)


def test_mom_cfie_removes_interior_resonance():
    """At an interior resonance of the sphere (ka = 2.7437) the EFIE-IBC
    answer is wrong by dBs; the CFIE stays on the Mie series."""
    from cem_shape_opt import mom_ibc_solver as mom

    a = 0.05
    f = 2.7437 * mt.C0 / (2 * np.pi * a)
    patches = sphere(a * 1e3)
    mesh = mom.build_mesh(patches, f, 1e-3, cells_per_wavelength=8)
    st = mt.preset("impedance", zs=100.0)
    ref = 10 * np.log10(an.mie_ibc_backscatter(a, [f], 100.0)[0])
    c = mom.monostatic_rcs(patches, [f], [0.0, 37.0], [0.0, 20.0], st, mesh=mesh)
    e = mom.monostatic_rcs(patches, [f], [0.0, 37.0], [0.0, 20.0], st, mesh=mesh, solver_kw=dict(formulation="efie"))
    assert np.allclose(c.pol_dbsm("VV"), ref, atol=0.4) and np.allclose(c.pol_dbsm("HH"), ref, atol=0.5)
    assert np.abs(e.pol_dbsm("VV") - ref).max() > 1.0


def test_mom_ibc_gradients_through_linalg_solve():
    """jax.grad through assembly + jnp.linalg.solve w.r.t. NURBS control
    points and coating thickness, against central finite differences."""
    from cem_shape_opt import mom_ibc_solver as mom

    shell = make_default_shell(100, 50, 35)
    x0 = jnp.asarray(pack_control_points(shell)[0])
    mesh = mom.build_mesh(shell, 2.5e9, 1e-3, cells_per_wavelength=5, max_cell=0.03)
    assert mesh.n_boundary_edges == 0 and mesh.n_dof < 300
    fn, _ = mom.make_monostatic_fn(mesh, [2.5e9], [0.0, 60.0], [0.0, 0.0], "magram", near_duffy=4)

    def J(x, t):
        s = fn(x, t)
        return 10 * jnp.log10(jnp.mean(s[..., 0, 0] + s[..., 1, 1]))

    t0 = jnp.array([1.5e-3])
    v, (gx, gt) = jax.value_and_grad(J, argnums=(0, 1))(x0, t0)
    assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(gx)))
    d = jnp.asarray(np.random.default_rng(0).normal(size=x0.shape))
    h = 1e-3
    fd = float((J(x0 + h * d, t0) - J(x0 - h * d, t0)) / (2 * h))
    assert float(jnp.sum(gx * d)) == pytest.approx(fd, rel=0.02)
    fdt = float((J(x0, t0 + 1e-7) - J(x0, t0 - 1e-7)) / 2e-7)
    assert float(gt[0]) == pytest.approx(fdt, rel=1e-4)


def test_solver_front_end():
    assert normalize_solver(None) == "po" and normalize_solver("auto", "magram") == "po-ibc"
    assert normalize_solver("MoM_IBC") == "mom-ibc"
    p = [flat_plate(0.2, 0.2)]
    a = compute_rcs(p, [5e9], 0.0, 90.0).sigma
    b = compute_rcs(p, [5e9], 0.0, 90.0, solver="po-ibc", material="pec").sigma
    c = compute_rcs(p, [5e9], 0.0, 90.0, material="resistive_sheet:rs=100").sigma
    assert np.allclose(a, b)
    assert c[0, 0, 0] / a[0, 0, 0] == pytest.approx((mt.ETA0 / (200 + mt.ETA0)) ** 2, rel=1e-6)
    with pytest.raises(ValueError):
        compute_rcs(p, [5e9], 0.0, 90.0, solver="po", material="magram")


def test_cli_materials(tmp_path, capsys):
    import main as cli
    from cem_shape_opt.cad_io import export_step

    step = str(tmp_path / "shell.step")
    export_step(make_default_shell(600, 300, 150), step)
    base = ["-i", step, "--freq-ghz", "2", "6", "--az-step", "10", "--no-optimize", "-q"]
    js = tmp_path / "o.json"
    assert cli.main(base + ["--json", str(js)]) == 0
    pec = json.loads(js.read_text())
    assert pec["solver"] == "po" and pec["material"] == "pec"
    assert cli.main(base + ["--material", "titanium", "--metal-thickness-mm", "0.8", "--json", str(js)]) == 0
    ti = json.loads(js.read_text())
    assert ti["solver"] == "po-ibc" and "titanium 0.8 mm" in ti["material"]
    assert ti["broadband_before"] == pytest.approx(pec["broadband_before"], abs=0.05)  # thick metal ~ PEC
    cfg = tmp_path / "stack.yaml"
    cfg.write_text("stack:\n  layers:\n    - {material: magram, thickness_mm: 2.0}\n  backing: pec\n")
    assert cli.main(base + ["--material-file", str(cfg), "--json", str(js)]) == 0
    ram = json.loads(js.read_text())
    assert ram["broadband_before"] < pec["broadband_before"] - 3
    assert cli.main(["--list-materials"]) == 0
    assert "salisbury" in capsys.readouterr().out


# ------------------------------------------------- spec verification (item 4)

SPHERE_STACKS = {
    # impedance-coated: magnetic absorber on a PEC core
    "coated": lambda: mt.preset("magram", thickness_mm=2.0),
    # finite conductivity: poor conductor many skin depths thick
    "finite_sigma": lambda: mt.preset("metal", sigma=50.0, thickness_mm=20.0, backing="pec"),
    # thin shell: 50 nm film, t << skin depth, R_s = 20 ohm / square, hollow
    "thin_shell": lambda: mt.preset("metal", sigma=1e6, thickness_mm=5e-5),
}


@pytest.mark.parametrize("name", list(SPHERE_STACKS))
def test_mom_ibc_material_spheres_match_mie(sphere_mom, name):
    from cem_shape_opt import mom_ibc

    a, f, patches, mesh = sphere_mom
    st = SPHERE_STACKS[name]()
    zs = complex(np.asarray(mt.surface_impedance(st, f))[0])
    r = mom_ibc.monostatic_rcs(patches, [f], [0.0, 37.0], [0.0, 20.0], st, mesh=mesh)
    ref = 10 * np.log10(an.mie_ibc_backscatter(a, [f], zs)[0])
    assert np.allclose(r.pol_dbsm("VV"), ref, atol=0.3) and np.allclose(r.pol_dbsm("HH"), ref, atol=0.3)
    if name == "thin_shell":
        # exact penetrable resistive shell (fields inside the sphere included)
        rs = float(mt.sheet_resistance(1e6, 5e-8))
        assert rs == pytest.approx(20.0)
        shell = 10 * np.log10(an.mie_sheet_backscatter(a, [f], rs)[0])
        assert np.allclose(r.pol_dbsm("VV"), shell, atol=0.3)


@pytest.mark.parametrize("name", list(SPHERE_STACKS))
def test_po_ibc_material_spheres_match_mie_optics_region(name):
    """ka = 63: PO-IBC backscatter of the material sphere equals the Mie
    series of the impedance sphere."""
    a, f = 0.5, 6e9
    st = SPHERE_STACKS[name]()
    zs = complex(np.asarray(mt.surface_impedance(st, f))[0])
    r = po_ibc.monostatic_rcs(sphere(a * 1e3), [f], [0.0, 50.0], [0.0, 25.0], st, length_scale=1e-3)
    ref = 10 * np.log10(an.mie_ibc_backscatter(a, [f], zs)[0])
    assert np.allclose(r.pol_dbsm("VV"), ref, atol=0.1) and np.allclose(r.pol_dbsm("HH"), ref, atol=0.1)


def test_mie_sheet_limits():
    assert an.mie_sheet_backscatter(0.05, [3e9], 0.0)[0] == pytest.approx(an.mie_ibc_backscatter(0.05, [3e9])[0])
    assert an.mie_sheet_backscatter(0.05, [3e9], 1e9)[0] < 1e-12


def test_salisbury_and_multilayer_plate_null_frequency():
    """Flat plate at normal incidence, frequency sweep: the PO-IBC null sits
    at the design frequency of the Salisbury screen, and at the TMM
    reflection minimum for a multilayer RAM."""
    p = [flat_plate(0.2, 0.2)]
    f = np.arange(6e9, 14.01e9, 0.25e9)
    pec = cc.monostatic_rcs(p, f, 0.0, 90.0).sigma[:, 0, 0]
    sal = po_ibc.monostatic_rcs(p, f, 0.0, 90.0, mt.preset("salisbury", f0_ghz=10, spacer_eps=1.0)).sigma[:, 0, 0]
    rel = 10 * np.log10(sal / pec)
    assert f[np.argmin(rel)] == pytest.approx(10e9)
    assert rel.min() < -60 and rel[0] > -10 and rel[-1] > -10
    # quarter-wave spacer in a dielectric: the null moves with sqrt(eps)
    st = mt.Stack([mt.Layer(sheet_resistance=mt.ETA0), mt.Layer(mt.Material("d", eps_r=2.25), 5e-3)], "pec")
    s2 = po_ibc.monostatic_rcs(p, f, 0.0, 90.0, st).sigma[:, 0, 0]
    assert f[np.argmin(s2)] == pytest.approx(mt.C0 / (4 * 1.5 * 5e-3), abs=0.13e9)  # 9.99 GHz
    ram = mt.preset("jaumann", f0_ghz=9, n_sheets=2)
    s3 = po_ibc.monostatic_rcs(p, f, 0.0, 90.0, ram).sigma[:, 0, 0]
    tmm = np.abs(np.asarray(mt.fresnel(ram, f, 0.0)[0][:, 0])) ** 2
    assert np.argmin(s3 / pec) == np.argmin(tmm)
    assert np.allclose(s3 / pec, tmm, rtol=1e-6, atol=1e-12)


def test_check_grads_po_ibc_control_points_and_thickness():
    from jax.test_util import check_grads

    shell = make_default_shell(600, 300, 150)
    x0 = jnp.asarray(pack_control_points(shell)[0])
    q = cc.build_quadrature(shell, 3e9, length_scale=1e-3, order=4)
    f = po_ibc.make_joint_fn(q, [2e9, 3e9], [20.0, 60.0], [0.0, 10.0], mt.preset("ram_multilayer"),
                             shadow_width=0.05)
    t0 = jnp.array([3e-3, 4e-3, 1.5e-3])
    # millimetre-scaled variables so one finite-difference step suits both blocks
    loss = lambda x, t: jnp.sum(jnp.log(f(x, t * 1e-3)[..., 0, 0] + f(x, t * 1e-3)[..., 1, 1]))
    check_grads(loss, (x0, t0 * 1e3), order=1, modes=("rev",), eps=1e-4, rtol=2e-3, atol=1e-6)
    check_grads(lambda t: loss(x0, t), (t0 * 1e3,), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-4, atol=1e-8)


def test_check_grads_mom_ibc_control_points_and_thickness():
    from jax.test_util import check_grads

    from cem_shape_opt import mom_ibc_solver as mom

    shell = make_default_shell(100, 50, 35)
    x0 = jnp.asarray(pack_control_points(shell)[0])
    mesh = mom.build_mesh(shell, 2.5e9, 1e-3, cells_per_wavelength=5, max_cell=0.03)
    fn, _ = mom.make_monostatic_fn(mesh, [2.5e9], [0.0, 60.0], [0.0, 0.0], "magram", near_duffy=4)
    loss = lambda x, t: jnp.sum(jnp.log(fn(x, t * 1e-3)[..., 1, 1]))
    check_grads(loss, (x0, jnp.array([1.5])), order=1, modes=("rev",), eps=1e-4, rtol=2e-3, atol=1e-6)


def test_cli_solver_names_material_config_and_validation(tmp_path):
    import cli

    from cem_shape_opt.cad_io import export_step

    step = str(tmp_path / "small.step")
    export_step(make_default_shell(100, 50, 35), step)
    cfg = tmp_path / "stack.json"
    cfg.write_text(json.dumps({"stack": {"layers": [{"material": "magram", "thickness_mm": 1.5}],
                                         "backing": "pec"}}))
    js = tmp_path / "o.json"
    rc = cli.main(["-i", step, "--freq-ghz", "2.5", "--az-step", "30", "--solver", "po_ibc",
                   "--material-config", str(cfg), "--validate-solver", "mom_ibc", "--max-iter", "2",
                   "--mom-cells-per-wavelength", "5", "-o", str(tmp_path / "opt.step"), "--json", str(js), "-q"])
    assert rc == 0
    d = json.loads(js.read_text())
    assert d["solver"] == "po-ibc" and d["validation"]["solver"] == "mom-ibc"
    assert np.isfinite(d["validation"]["broadband_after"]) and len(d["validation"]["bands"]) == 1
    assert cli.main(["-i", step, "--freq-ghz", "2.5", "--az-step", "30", "--solver", "po_pec", "--no-optimize",
                     "--json", str(js), "-q"]) == 0
    assert json.loads(js.read_text())["solver"] == "po"
    args = cli.build_parser().parse_args(["--solver", "mom_ibc"])
    assert args.solver == "mom-ibc"
