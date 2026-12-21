import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from structural_packaging.topopt import fem, filters, simp  # noqa: E402
from structural_packaging.topopt.domain import GROUP_BITS, PlateDomain  # noqa: E402
from structural_packaging.topopt.mma import MMA  # noqa: E402


def cantilever(nx=48, ny=16, hole=True):
    """Plate clamped on the left, loaded on a frozen pad at the right edge."""
    active = np.ones((nx, ny), bool)
    if hole:
        active[18:26, 5:11] = False                      # keep-out
    groups = np.zeros((nx, ny), np.uint8)
    groups[0, :] = GROUP_BITS["ROOT_FIX"]
    groups[-2:, ny // 2 - 2:ny // 2 + 2] = GROUP_BITS["SYSTEM_MOUNTS"]
    dom = PlateDomain("test", "rib", 0, 0.0, 0.002, 0.01, 0.0, 0.0, active, groups, groups > 0,
                      None)
    dom.cells, dom.edof, dom.node_ij = fem.grid_mesh(active)
    left = np.nonzero(dom.node_ij[:, 0] == 0)[0]
    dom.fixed = np.sort(np.concatenate([2 * left, 2 * left + 1]))
    tip = np.nonzero((dom.node_ij[:, 0] == nx) & (dom.node_ij[:, 1] == ny // 2))[0][0]
    dom.loads = np.zeros((1, 2 * len(dom.node_ij)))
    dom.loads[0, 2 * tip + 1] = -200.0
    dom.cases, dom.allowable = ["tip"], np.array([600e6])
    return dom


PAR = {"E": 110e9, "nu": 0.31, "yield": 880e6, "penal": 3.0, "iterations": 40, "beta_max": 4.0,
       "filter_radius": None, "min_strut": 0.001, "volume_fraction": 0.5, "stress": True,
       "stress_p": 8.0, "move": 0.2, "solver": "direct", "overhang_width": 1}


def test_x64():
    assert jnp.ones(1).dtype == jnp.float64


def test_fem_beam_and_adjoint():
    nx, ny = 60, 20
    cells, edof, nij = fem.grid_mesh(np.ones((nx, ny), bool))
    ndof = 2 * len(nij)
    KE = fem.q4_stiffness(0.3)
    fixed = np.nonzero(np.repeat(nij[:, 0] == 0, 2))[0]
    tip = np.nonzero((nij[:, 0] == nx) & (nij[:, 1] == ny // 2))[0][0]
    F = np.zeros((1, ndof))
    F[0, 2 * tip + 1] = -1.0
    E = jnp.ones(len(cells))
    out = {}
    for method in ("direct", "cg"):
        solve = fem.make_solver(edof, KE, ndof, fixed, method)
        c = lambda e: jnp.sum(solve(e, jnp.asarray(F)) * F)      # noqa: E731
        out[method] = float(solve(E, jnp.asarray(F))[0, 2 * tip + 1])
        g = jax.grad(c)(E)
        d = np.zeros(len(cells))
        d[137] = 1e-5
        assert float(g[137]) == pytest.approx(float(c(E + d) - c(E - d)) / 2e-5, rel=1e-5)
    # Timoshenko: P L^3 / 3EI + shear
    L, h = float(nx), float(ny)
    beam = L**3 / (3 * h**3 / 12) + 1.2 * L / (h / 2.6)
    assert -out["direct"] == pytest.approx(beam, rel=0.03)
    assert out["cg"] == pytest.approx(out["direct"], rel=1e-6)


def test_helmholtz_and_projection():
    rng = np.random.default_rng(0)
    r = jnp.asarray(rng.random((40, 30)))
    sym = filters.helmholtz_symbol((40, 30), 4.0)
    f = filters.helmholtz(r, sym)
    assert float(f.sum()) == pytest.approx(float(r.sum()), rel=1e-12)       # conserves mass
    assert float(f.std()) < 0.5 * float(r.std())
    assert float(jnp.abs(filters.helmholtz(jnp.ones((40, 30)), sym) - 1).max()) < 1e-12
    p = filters.project(jnp.linspace(0, 1, 11), 8.0)
    assert float(p[0]) == pytest.approx(0) and float(p[-1]) == pytest.approx(1)
    assert float(p[5]) == pytest.approx(0.5) and bool((jnp.diff(p) > 0).all())


def test_overhang_filter():
    no = jnp.zeros((12, 21), bool)
    bar = np.zeros((12, 21))
    bar[:, 10] = 1                                   # column from the build plate
    bar[11, :] = 1                                   # with a flat roof: unsupported
    out = np.asarray(filters.overhang(jnp.asarray(bar), no, no))
    assert out[:, 10].min() > 0.95 and out[11, 9] > 0.9 and out[11, 11] > 0.9
    assert out[11, :8].max() < 0.1 and out[11, 13:].max() < 0.1
    cone = np.zeros((10, 21))
    for k in range(10):
        cone[k, 10 - k:11 + k] = 1                   # 45 degree cone prints
    no10 = jnp.zeros((10, 21), bool)
    assert np.asarray(filters.overhang(jnp.asarray(cone), no10, no10))[cone > 0].min() > 0.9
    # frozen cells always print, exempt cells pass unchanged
    solid = np.zeros((12, 21), bool)
    solid[11, 0] = True
    exempt = np.zeros((12, 21), bool)
    exempt[11, 20] = True
    out = np.asarray(filters.overhang(jnp.asarray(bar), jnp.asarray(solid), jnp.asarray(exempt)))
    assert out[11, 0] == 1.0 and out[11, 20] == 1.0
    g = jax.grad(lambda z: filters.overhang(z, no, no).sum())(jnp.asarray(bar))
    assert bool(jnp.isfinite(g).all())
    grey = np.asarray(filters.overhang(jnp.full((30, 9), 0.6), jnp.zeros((30, 9), bool),
                                       jnp.zeros((30, 9), bool)))
    assert abs(grey[29, 4] - 0.6) < 0.05             # uniform grey is not eroded


def test_mma():
    n = 50
    opt, x = MMA(n, 1), np.full(n, 0.9)
    for _ in range(30):
        x = opt.update(x, (x**2).sum(), 2 * x, [1 - 2 * x.mean()], [-2 * np.ones(n) / n])
    assert x == pytest.approx(np.full(n, 0.5), abs=1e-3)


@pytest.fixture(scope="module")
def plate():
    dom = cantilever()
    return dom, simp.optimise_plate(dom, PAR)


def test_plate_constraints(plate):
    dom, res = plate
    rho, rec = res["density"], res["record"]
    assert rec["optimised"] and rec["constraints_met"]
    assert (rho[~dom.active] == 0).all()                         # hard exclusion
    assert (rho[dom.frozen] == 1).all()                          # non-design stays solid
    assert rec["volume_fraction"] <= 0.5 * 1.02
    assert rec["peak_utilisation"] <= rec["utilisation_limit"] * 1.05
    assert 1.0 < rec["compliance_ratio"] < 3.0
    assert rec["greyness"] < 0.35
    assert rec["frozen_cells"]["ROOT_FIX"] == 16 and rec["frozen_cells"]["SYSTEM_MOUNTS"] == 8
    # material forms a load path from the pad to the root
    from scipy import ndimage
    lab, _ = ndimage.label(rho > 0.5)
    assert lab[-1, 8] != 0 and lab[-1, 8] in set(lab[0, :])


def test_plate_deterministic(plate):
    dom, res = plate
    again = simp.optimise_plate(cantilever(), PAR)
    assert np.array_equal(again["density"], res["density"])


def test_overhang_in_plate():
    dom = cantilever(hole=False)
    dom.build = (1, 1)
    res = simp.optimise_plate(dom, {**PAR, "stress": False})
    rho = res["density"] > 0.5
    # every solid design cell has solid among the three cells beneath it
    below = np.zeros_like(rho)
    below[:, 1:] = rho[:, :-1]
    below[1:, 1:] |= rho[:-1, :-1]
    below[:-1, 1:] |= rho[1:, :-1]
    hanging = rho & ~below & ~dom.frozen
    hanging[:, 0] = False                                         # rests on the plate edge
    assert hanging.sum() <= 0.02 * rho.sum()


def test_stress_limit_keeps_more_margin():
    dom = cantilever()
    free = simp.optimise_plate(dom, {**PAR, "stress": False})["record"]
    dom2 = cantilever()
    dom2.allowable = np.array([free["peak_utilisation"] * 600e6 * 0.8])   # tighter than reached
    tight = simp.optimise_plate(dom2, PAR)["record"]
    assert tight["peak_utilisation"] * dom2.allowable[0] < free["peak_utilisation"] * 600e6


# ---- reconstruction ---------------------------------------------------------------
def test_taubin_and_contours():
    from structural_packaging.reconstruct import brep
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    rng = np.random.default_rng(1)
    circle = np.column_stack([np.cos(t), np.sin(t)])
    noisy = circle * (1 + 0.02 * rng.standard_normal(200))[:, None]
    smooth = brep.taubin(noisy, 30)
    r = np.linalg.norm(smooth, axis=1)
    assert r.std() < 0.4 * np.linalg.norm(noisy, axis=1).std()
    assert r.mean() == pytest.approx(1.0, abs=0.01)                # no shrinkage
    assert abs(brep._area(brep.resample(circle, 0.05))) == pytest.approx(np.pi, rel=0.01)
    active = np.ones((30, 20), bool)
    rho = np.ones((30, 20))
    rho[10:20, 6:14] = 0
    sdf = brep.signed_distance(rho, active)
    assert sdf[(15 + brep.PAD) * brep.UPSAMPLE, (10 + brep.PAD) * brep.UPSAMPLE] > 0
    assert sdf[(3 + brep.PAD) * brep.UPSAMPLE, (3 + brep.PAD) * brep.UPSAMPLE] < 0


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    from structural_packaging.cad.normal_frame import build_frame
    from structural_packaging.fea import calculix as cx
    from structural_packaging.fea.stress_solver import run_fea
    from structural_packaging.packaging.conformal_packer import pack
    from structural_packaging.reconstruct.brep import reconstruct
    from structural_packaging.topopt.domain import FeaData, build_domains
    from test_normal_frame import frame_config
    if cx.ccx_path() is None:
        pytest.skip("CalculiX not installed")
    out = tmp_path_factory.mktemp("topopt")
    cfg = frame_config(
        load_cases=[{"name": "pull", "load_factor": [0, 0, 4],
                     "aero": {"mach": 0.5, "altitude": 2000}}],
        fea={"mesh_size": 0.07, "mesh_size_min": 0.01, "fuel_states": "case"},
        topopt={"iterations": 30, "workers": 2, "cell_size": 0.012, "beta_max": 4})
    packing = pack(cfg, out_dir=out)
    frame = build_frame(cfg, packing, out_dir=out)
    fea = FeaData.from_result(run_fea(cfg, packing, frame, out_dir=out))
    domains = build_domains(cfg, frame["plan"], frame["report"]["mounts"], fea)
    top = simp.run_topopt(cfg, frame["plan"], frame["report"]["mounts"], fea, out_dir=out,
                          domains=domains)
    rec = reconstruct(cfg, frame, simp.load_density(out), out_dir=out)
    return cfg, frame, domains, top, rec, out


def test_domains(pipeline):
    cfg, frame, domains, top, rec, out = pipeline
    plan = frame["plan"]
    assert len(domains) == sum(1 for p in plan.plates if p.pieces)
    by_id = {p.id: p for p in plan.plates}
    seen = 0
    for d in domains:
        plate = by_id[d.plate_id]
        # every active cell centre is baseline material: inside the inner mould line and
        # clear of every keep-out
        uc, vc = d.centres()
        ii, jj = np.nonzero(d.active)
        for i, j in list(zip(ii, jj))[::37]:
            assert plate.sample(plate.material, uc[i], vc[j]) <= 0
        assert (d.frozen & ~d.active).sum() == 0
        assert ((d.groups & GROUP_BITS["FLANGES_CAPS"]) > 0).any()
        seen |= int(np.bitwise_or.reduce(d.groups.ravel()))
        # loads are in equilibrium on every plate
        F = d.loads.reshape(len(d.cases), -1, 2)
        assert np.abs(F.sum(axis=1)).max() <= 1e-6 * max(np.abs(F).sum(), 1e-9)
    assert seen == 15                                              # all four groups occur


def test_topopt_summary(pipeline):
    cfg, frame, domains, top, rec, out = pipeline
    s = top["summary"]
    assert s["format"] == "nurbs-cad.topopt" and s["config_fingerprint"] == cfg.fingerprint()
    assert s["optimised_plates"] >= 1 and s["ok"]
    assert 0.05 < s["web_mass_reduction"] <= cfg.manufacturing.target_mass_reduction + 0.1
    for d in domains:
        rho = top["density"][d.plate_id]
        assert (rho[~d.active] == 0).all() and (rho[d.frozen] == 1).all()
    for r in s["records"]:
        if r["optimised"]:
            assert r["peak_utilisation"] <= r["utilisation_limit"] * 1.05
    saved = simp.load_density(out)
    assert set(saved) == {d.plate_id for d in domains}
    assert json.loads((out / "topopt_summary.json").read_text())["plates"] == len(domains)


def test_reconstruction(pipeline):
    cfg, frame, domains, top, rec, out = pipeline
    rep = rec["report"]
    g = rep["geometry"]
    assert g["watertight"] and g["valid"] and g["free_edges"] == 0
    assert rep["pockets"] > 0
    assert g["mass"] < rep["baseline_mass"] and 0.03 < rep["mass_reduction"] < 0.6
    assert all(c["ok"] for c in rep["clearances"])
    assert rep["containment"]["min_depth_below_oml"] >= cfg.grid.skin_thickness - 0.002
    assert rep["mounts"] == len(frame["mount_shapes"])
    if rep["build123d"] is not None:
        assert rep["build123d"]["valid"]
        assert rep["build123d"]["volume"] == pytest.approx(g["volume"], rel=1e-6)
    assert (out / "optimized_ribs_spars.step").stat().st_size > 10_000
    assert (out / "optimized_ribs_spars.stl").stat().st_size > 10_000
    head = (out / "optimized_ribs_spars.step").read_text(errors="ignore")[:200]
    assert head.startswith("ISO-10303-21")
