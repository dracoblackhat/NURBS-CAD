import numpy as np
import pytest

import jax
import jax.numpy as jnp

cq = pytest.importorskip("cadquery")

from cem_shape_opt import curved_cem as cc
from cem_shape_opt import shape_optimizer as so
from cem_shape_opt.cad_io import NurbsPatch, build_shape, check_continuity, is_watertight, make_default_shell

SECTOR = [so.Sector(freqs=[2e9, 3e9], az=np.arange(75, 106, 5.0), el=[-10.0, 0.0, 10.0])]
KEEP = [so.KeepInBox([0.3, 0.0, 0.0], [0.15, 0.08, 0.04])]
CLEAR = 0.005


def small_shell():
    return make_default_shell(length=0.6, width=0.3, height=0.15)


def split_shell():
    """The default shell cut into two clamped patches along u: two shared
    edges that are parametrically C2."""
    s = small_shell()[0].to_occ()
    s.SetUNotPeriodic()
    out = []
    for a, b in [(0.0, 0.5), (0.5, 1.0)]:
        c = s.Copy()
        c.Segment(a, b, 0.0, 1.0)
        out.append(NurbsPatch.from_occ(c))
    return out


def edge_jumps(patches):
    c = check_continuity(build_shape(patches))
    return c["max_normal_deg"], c["max_rel_curv_jump"], c["pole_max_normal_spread_deg"], c["pole_rel_curv_spread"]


# --------------------------------------------------------------------------


@pytest.mark.parametrize("periodic", [True, False])
def test_basis_derivatives(periodic):
    p = small_shell()[0]
    knots, mults = (p.knots_u, p.mults_u) if periodic else (p.knots_v, p.mults_v)
    t = np.linspace(0.013, 0.987, 41)
    N, dN, d2N = so._basis_derivs(knots, mults, 3, periodic, t)
    N2, dN2 = cc._direction_basis(knots, mults, 3, periodic, t)
    assert np.allclose(N, N2, atol=1e-12) and np.allclose(dN, dN2, atol=1e-10)
    h = 1e-5
    _, dp, _ = so._basis_derivs(knots, mults, 3, periodic, t + h)
    _, dm, _ = so._basis_derivs(knots, mults, 3, periodic, t - h)
    assert np.allclose(d2N, (dp - dm) / (2 * h), atol=1e-3 * np.abs(d2N).max())


def test_keep_in_sdf():
    r = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    assert np.allclose(so.KeepInSphere([0, 0, 0], 1.0).sdf(r), [-1, 1, 2])
    assert np.allclose(so.KeepInBox([0, 0, 0], [1, 1, 1]).sdf(r), [-1, 1, 2])
    assert np.allclose(so.KeepInCylinder([0, 0, -1], [0, 0, 1], 1.0).sdf(r), [-1, 1, 2])
    pts = so.KeepInPoints(np.zeros((1, 3)), 1.0)
    assert np.allclose(pts.sdf(r), [-1, 1, 2], atol=1e-6)


@pytest.mark.parametrize("kind", ["ffd", "direct", "direct_xyz"])
def test_param_identity_and_ties(kind):
    patches = split_shell()
    par = {"ffd": lambda: so.FFDParam(patches), "direct": lambda: so.DirectParam(patches),
           "direct_xyz": lambda: so.DirectParam(patches, mode="xyz")}[kind]()
    assert np.allclose(par.x_of(jnp.zeros(par.n)), par.x0)
    z = np.random.default_rng(0).uniform(-1, 1, par.n)
    x = np.asarray(par.x_of(z))
    gid = so._coincident_groups(par.x0)
    for g in np.unique(gid):
        m = np.flatnonzero(gid == g)
        assert np.allclose(x[m], x[m[0]], atol=1e-12)  # shared points and poles stay together


def test_ffd_pole_lock_keeps_pole_g2():
    patches = small_shell()
    par = so.FFDParam(patches, lattice=(5, 4, 4))
    z = 0.3 * np.random.default_rng(1).uniform(-1, 1, par.n)
    from cem_shape_opt.cad_io import unpack_control_points

    new = unpack_control_points(patches, np.asarray(par.x_of(z)), par.layout)
    _, _, spread, rel = edge_jumps(new)
    _, _, spread0, rel0 = edge_jumps(patches)
    assert spread < max(2 * spread0, 0.05)
    assert rel < max(2 * rel0, 0.05)


def test_gradient_matches_finite_difference():
    patches = small_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3))
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR)
    lam = jnp.zeros(obj.keep_in_h(jnp.asarray(par.x0)).shape[0])
    f = lambda z: obj.loss(z, lam, 10.0)[0]
    z = 0.1 * np.random.default_rng(2).normal(size=par.n)
    d = np.random.default_rng(3).normal(size=par.n)
    g = jax.grad(f)(jnp.asarray(z))
    h = 1e-6
    fd = (f(z + h * d) - f(z - h * d)) / (2 * h)
    assert abs(float(g @ d) - float(fd)) < 1e-5 * max(1.0, abs(float(fd)))


def test_exact_c2_constraint_space():
    patches = split_shell()
    par = so.DirectParam(patches, mode="xyz")
    obj = so.ShapeObjective(patches, SECTOR, par)
    obj.c2_edges = obj._detect_c2_edges()
    assert len(obj.c2_edges) == 2
    G = np.asarray(jax.jacfwd(lambda z: obj.c2_edge_residual(par.x_of(z)))(jnp.zeros(par.n)))
    cp = so.ConstrainedParam(par, G)
    assert 0 < cp.n < par.n
    y = np.random.default_rng(4).normal(size=cp.n)
    assert np.abs(obj.c2_edge_residual(cp.x_of(y))).max() < 1e-9


@pytest.mark.parametrize("param", ["ffd", "direct"])
def test_optimize_reduces_rcs_and_respects_keep_in(param, tmp_path):
    patches = small_shell()
    r = so.optimize_shape(patches, SECTOR, param=param, keep_ins=KEEP, clearance=CLEAR, max_iter=40)
    assert r.reduction_db[0] > 3.0
    assert r.min_clearance_before >= CLEAR
    assert r.min_clearance_after >= CLEAR - 1e-9
    # surface stays fair and G2 at the poles
    _, _, spread, rel = edge_jumps(r.model)
    _, _, spread0, rel0 = edge_jumps(patches)
    assert spread < max(2 * spread0, 0.05) and rel < max(2 * rel0, 0.05)
    # readjusted CAD exports as a closed solid
    path = tmp_path / f"opt_{param}.step"
    r.export_step(str(path))
    from cem_shape_opt.cad_io import read_shape

    assert is_watertight(read_shape(str(path)))


def test_optimize_multipatch_keeps_edges_g2():
    patches = split_shell()
    r = so.optimize_shape(patches, SECTOR, param="direct", keep_ins=KEEP, clearance=CLEAR, max_iter=30)
    assert r.reduction_db[0] > 2.0
    assert r.min_clearance_after >= CLEAR - 1e-9
    assert np.abs(r.x - r.x0).max() > 1e-3  # it actually moved
    ndeg, rel, _, _ = edge_jumps(r.model)
    assert ndeg < 1e-3 and rel < 1e-6


def test_softmax_and_bistatic_sectors_evaluate():
    patches = small_shell()
    secs = [
        so.Sector(freqs=[3e9], az=[80.0, 90.0, 100.0], aggregate="max", softmax_db=1.0),
        so.Sector(freqs=[3e9], az=[60.0, 120.0], bistatic=(90.0, 0.0), pols=("HH", "HV")),
    ]
    db = so.evaluate_sectors(patches, secs)
    assert np.all(np.isfinite(db))
    mono = cc.monostatic_rcs(patches, [3e9], np.array([80.0, 90.0, 100.0]), 0.0)
    peak = mono.dbsm[..., [0, 1], [0, 1]].max()
    assert peak - 1.0 <= db[0] <= peak + 1e-6  # soft max lies just below the true max


# -- reverse-mode AD + quasi-Newton drivers ----------------------------------


def test_control_point_sensitivity_single_backward_pass():
    """P -> r, n, |r_u x r_v| -> PO quadrature -> J is one unbroken JAX graph:
    jit + value_and_grad trace without leaks and dJ/dP matches finite
    differences."""
    patches = small_shell()
    with jax.checking_leaks():
        f, P0 = so.rcs_value_and_grad(patches, SECTOR)
        J, g = f(jnp.asarray(P0))
    g = np.asarray(g)
    assert g.shape == P0.shape and np.all(np.isfinite(g)) and np.abs(g).max() > 0
    d = np.random.default_rng(5).normal(size=P0.shape)
    h = 1e-7
    fd = (float(f(jnp.asarray(P0 + h * d))[0]) - float(f(jnp.asarray(P0 - h * d))[0])) / (2 * h)
    assert abs(float(np.sum(g * d)) - fd) < 1e-4 * max(1.0, abs(fd))
    # value agrees with the non-jitted solver path at the same shadow width
    q = cc.build_quadrature(patches, 3e9)
    az, el = SECTOR[0].angles()
    sig = cc.make_monostatic_fn(q, SECTOR[0].freqs, az, el, shadow_width=0.02)(jnp.asarray(P0))
    ref = 10 * np.log10(np.mean(np.asarray(sig)[..., [0, 1], [0, 1]]))
    assert abs(float(J) - ref) < 1e-6


def test_constraint_jacobian_matches_finite_difference():
    patches = small_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3))
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP + [so.KeepInSphere([0.3, 0, 0], 0.05)],
                            clearance=CLEAR)
    cj = obj.make_constraints_and_jac()
    z = 0.2 * np.random.default_rng(6).normal(size=par.n)
    d = np.random.default_rng(7).normal(size=par.n)
    v, J = cj(jnp.asarray(z))
    assert v.shape == (2,) and J.shape == (2, par.n)
    h = 1e-6
    fd = (np.asarray(cj(jnp.asarray(z + h * d))[0]) - np.asarray(cj(jnp.asarray(z - h * d))[0])) / (2 * h)
    assert np.allclose(np.asarray(J) @ d, fd, rtol=1e-5, atol=1e-7)
    # KS is a conservative bound of the true worst sample
    h_all = np.asarray(obj.keep_in_h(par.x_of(jnp.asarray(z))))
    assert -float(np.min(v)) >= h_all.max() - 1e-9


@pytest.mark.parametrize("param", ["ffd", "direct"])
def test_slsqp_reduces_rcs_with_hard_constraints(param):
    patches = small_shell()
    r = so.optimize_shape(patches, SECTOR, param=param, method="SLSQP", keep_ins=KEEP, clearance=CLEAR,
                          max_iter=30)
    assert r.method == "SLSQP"
    assert r.reduction_db[0] > 3.0
    assert r.min_clearance_after >= CLEAR - 1e-9
    assert np.abs(r.z).max() <= 1.0 + 1e-6  # box bounds (max displacement) respected
    _, _, spread, rel = edge_jumps(r.model)
    _, _, spread0, rel0 = edge_jumps(patches)
    assert spread < max(2 * spread0, 0.05) and rel < max(2 * rel0, 0.05)


def test_slsqp_multipatch_keeps_edges_g2_and_bounds():
    patches = split_shell()
    r = so.optimize_shape(patches, SECTOR, param="ffd", method="slsqp", keep_ins=KEEP, clearance=CLEAR,
                          max_iter=30, fair_max=0.5)
    assert r.reduction_db[0] > 3.0
    assert r.min_clearance_after >= CLEAR - 1e-9
    assert r.fairness <= 0.5 + 1e-3
    assert np.abs(r.z).max() <= 1.0 + 1e-4
    ndeg, rel, _, _ = edge_jumps(r.model)
    assert ndeg < 1e-3 and rel < 1e-6


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        so.optimize_shape(small_shell(), SECTOR, method="nelder-mead", max_iter=1)


# -- dual backends: volume, strict seams, displacement bounds ----------------


def test_volume_matches_occ_and_has_exact_gradient():
    from cem_shape_opt.cad_io import _volume

    patches = small_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3))
    obj = so.ShapeObjective(patches, SECTOR, par)
    assert abs(obj.vol0 / _volume(build_shape(patches)) - 1) < 1e-3
    f = lambda z: obj.volume_ratio(par.x_of(z))
    z = 0.2 * np.random.default_rng(8).normal(size=par.n)
    d = np.random.default_rng(9).normal(size=par.n)
    h = 1e-6
    fd = (f(z + h * d) - f(z - h * d)) / (2 * h)
    assert abs(float(jax.grad(f)(jnp.asarray(z)) @ d) - float(fd)) < 1e-6 * max(1.0, abs(float(fd)))


@pytest.mark.parametrize("method,tol", [("SLSQP", 5e-3), ("L-BFGS-B", 5e-3)])
def test_fixed_volume(method, tol):
    patches = small_shell()
    free = so.optimize_shape(patches, SECTOR, param="direct", method=method, max_iter=25,
                             param_kw=dict(direction="outward"))
    assert free.volume_change > 2e-2  # outward-only moves must add volume ...
    r = so.optimize_shape(patches, SECTOR, method=method, keep_ins=KEEP, clearance=CLEAR, max_iter=40,
                          fix_volume=True)
    assert abs(r.volume_change) < tol  # ... unless the volume is held
    assert r.reduction_db[0] > 3.0
    assert r.min_clearance_after >= CLEAR - 1e-9


def test_slsqp_strict_seam_constraints():
    """With the exact-C2 null space switched off, the seams are held by
    nonlinear G1/G2 inequality constraints with jacrev Jacobians."""
    patches = split_shell()
    kw = dict(param="ffd", keep_ins=KEEP, clearance=CLEAR, max_iter=40, exact_c2_edges=False)
    loose = so.optimize_shape(patches, SECTOR, method="SLSQP", strict_seams=False, w_g1=0.0, w_g2=0.0, **kw)
    strict = so.optimize_shape(patches, SECTOR, method="SLSQP", seam_g1_tol_deg=0.1, seam_g2_tol=0.05, **kw)
    n_loose, _, _, _ = edge_jumps(loose.model)
    n_strict, rel_strict, _, _ = edge_jumps(strict.model)
    assert n_loose > 2.0  # unconstrained seams crease
    assert n_strict < 0.5 and rel_strict < 0.1  # tolerance is on the edge mean; max stays close
    assert strict.reduction_db[0] > 3.0


@pytest.mark.parametrize("method", ["SLSQP", "L-BFGS-B"])
def test_displacement_box_bounds(method):
    patches = small_shell()
    r = so.optimize_shape(patches, SECTOR, param="direct", method=method, max_iter=25,
                          disp_bounds=(-0.002, 0.01))
    par = so.DirectParam(patches)
    disp = r.z * par.max_disp  # normal offsets in model units
    assert disp.min() >= -0.002 - 1e-9 and disp.max() <= 0.01 + 1e-9
    assert np.abs(disp).max() > 1e-3
    with pytest.raises(ValueError):
        so.optimize_shape(patches, SECTOR, param="direct", disp_bounds=(0.001, 0.01), max_iter=1)


# -- gradient and convergence verification -----------------------------------

from jax.test_util import check_grads

GRAD_RTOL = 1e-5


def _central_fd_rel_err(f, x, g, n_dirs=4, h=1e-6, seed=0):
    """Worst relative error of g . d against central differences of f."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_dirs):
        d = rng.normal(size=np.shape(x))
        d /= np.linalg.norm(d)
        fd = (float(f(x + h * d)) - float(f(x - h * d))) / (2 * h)
        worst = max(worst, abs(float(np.sum(np.asarray(g) * d)) - fd) / max(abs(fd), 1e-12))
    return worst


def test_check_grads_rcs_loss_wrt_control_points():
    """dJ/dP (reverse mode through NURBS evaluation, normals, Jacobians and
    the PO quadrature) against numerical derivatives, 1e-5 relative."""
    patches = small_shell()
    f, P0 = so.rcs_value_and_grad(patches, SECTOR)
    J = f.loss
    P = jnp.asarray(P0 + 1e-3 * np.random.default_rng(10).normal(size=P0.shape))
    check_grads(J, (P,), order=1, modes=["rev"], rtol=GRAD_RTOL, atol=GRAD_RTOL, eps=1e-6)
    assert _central_fd_rel_err(J, np.asarray(P), f(P)[1], h=1e-7) < GRAD_RTOL


@pytest.mark.parametrize("kind", ["ffd", "direct"])
def test_check_grads_full_objective_wrt_design(kind):
    """The complete scalar the optimisers minimise: RCS + fairness + seam
    penalties + volume penalty + augmented-Lagrangian keep-in terms."""
    patches = split_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3)) if kind == "ffd" else so.DirectParam(patches)
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR, w_volume=1e3)
    n_h = obj.keep_in_h(jnp.asarray(par.x0)).shape[0]
    lam = jnp.asarray(np.random.default_rng(11).uniform(0, 0.1, n_h))
    loss = jax.jit(lambda z: obj.loss(z, lam, 10.0)[0])
    z = jnp.asarray(0.3 * np.random.default_rng(12).uniform(-1, 1, par.n))
    assert float(obj.terms(z)[1]["viol"]) > 0  # keep-in terms are active at this point
    check_grads(loss, (z,), order=1, modes=["rev"], rtol=GRAD_RTOL, atol=GRAD_RTOL, eps=1e-6)
    g = obj.make_value_and_grad()(z, lam, 10.0)[1]
    assert _central_fd_rel_err(loss, np.asarray(z), g) < GRAD_RTOL


def test_check_grads_constraints():
    patches = split_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3))
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR)
    z = jnp.asarray(0.3 * np.random.default_rng(13).uniform(-1, 1, par.n))
    for c in (lambda z: obj.keep_in_ks(par.x_of(z)), lambda z: obj.volume_ratio(par.x_of(z)),
              lambda z: obj.seam_constraints(par.x_of(z), 5.0, 5.0)):
        check_grads(jax.jit(c), (z,), order=1, modes=["rev"], rtol=GRAD_RTOL, atol=GRAD_RTOL, eps=1e-6)


@pytest.mark.parametrize("method", ["L-BFGS-B", "SLSQP"])
def test_convergence_log_and_step_writeback(method, tmp_path, caplog):
    import csv
    import logging

    from cem_shape_opt.cad_io import load_cad

    patches = small_shell()
    log_path, step_path = tmp_path / "conv.csv", tmp_path / "opt.step"
    seen = []
    with caplog.at_level(logging.INFO, logger="cem_shape_opt.shape_optimizer"):
        r = so.optimize_shape(patches, SECTOR, method=method, keep_ins=KEEP, clearance=CLEAR, max_iter=20,
                              fix_volume=True, log_path=str(log_path), export_path=str(step_path),
                              callback=seen.append)
    its = r.iterations
    assert len(its) == sum(res.nit for res in r.scipy_results) > 0
    assert [it["iter"] for it in its] == list(range(1, len(its) + 1))
    for it in its:
        assert np.isfinite(it["objective"]) and np.isfinite(it["grad_norm"]) and it["grad_norm"] > 0
        assert it["constraint_violation"] >= 0 and np.isfinite(it["volume_error"])
    assert its[-1]["rcs_db"] < its[0]["rcs_db"] <= 0.5
    assert seen == its
    assert sum("|grad J|" in m for m in caplog.messages) == len(its)
    rows = list(csv.DictReader(open(log_path)))
    assert len(rows) == len(its)
    assert {"iter", "objective", "grad_norm", "constraint_violation"} <= set(rows[0])
    assert abs(float(rows[-1]["grad_norm"]) - its[-1]["grad_norm"]) < 1e-9 * max(1.0, its[-1]["grad_norm"])

    # optimised control points are in the exported B-Rep / STEP
    assert r.step_path == str(step_path)
    back = load_cad(str(step_path))
    assert is_watertight(back.shape)
    cp = np.concatenate([p.ctrlpts.reshape(-1, 3) for p in back.patches])
    d = np.linalg.norm(r.x[:, None, :] - cp[None, :, :], axis=-1).min(axis=1)
    assert d.max() < 1e-6
    assert np.abs(r.x - r.x0).max() > 1e-3


# -- keep-in SDFs: capsule, smooth union, oriented point cloud ----------------


def _box_step(tmp_path, size=(0.3, 0.16, 0.08), center=(0.3, 0.0, 0.0)):
    path = tmp_path / "part.step"
    cq.exporters.export(cq.Workplane().box(*size).translate(center), str(path))
    return str(path)


def test_capsule_and_smooth_union_sdf():
    cap = so.KeepInCapsule([0, 0, -1], [0, 0, 1], 0.5)
    r = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0], [1.0, 0.0, 2.0]])
    assert np.allclose(cap.sdf(r), [-0.5, 1.5, 1.5, np.sqrt(2) - 0.5])
    a, b = so.KeepInSphere([-0.4, 0, 0], 0.5), so.KeepInSphere([0.4, 0, 0], 0.5)
    pts = jnp.asarray(np.random.default_rng(20).normal(size=(500, 3)))
    hard = np.asarray(so.KeepInUnion([a, b]).sdf(pts))
    assert np.allclose(hard, np.minimum(a.sdf(pts), b.sdf(pts)))
    soft = np.asarray(so.KeepInUnion([a, b], blend=0.05).sdf(pts))
    assert np.all(soft <= hard + 1e-12) and np.all(soft >= hard - 0.05 * np.log(2) - 1e-12)
    # gradient is continuous across the crease x = 0 only for the smooth union
    g = lambda k, x: np.asarray(jax.grad(lambda q: k.sdf(q[None])[0])(jnp.array([x, 0.0, 0.6])))
    assert abs(g(so.KeepInUnion([a, b]), 1e-6)[0] - g(so.KeepInUnion([a, b]), -1e-6)[0]) > 0.5
    su = so.KeepInUnion([a, b], blend=0.05)
    assert abs(g(su, 1e-6)[0] - g(su, -1e-6)[0]) < 1e-3
    for k in (cap, su):
        check_grads(lambda q: k.sdf(q), (pts[:50] * 2.0,), order=1, modes=["rev"], rtol=1e-5, atol=1e-5)


def test_cloud_sdf_matches_analytic_shapes(tmp_path):
    # box: near-exact off the faces, never reads farther than the truth
    cloud = so.keep_in_from_cad(_box_step(tmp_path), spacing=0.005)
    assert isinstance(cloud, so.KeepInCloud)
    assert np.all(np.sum((cloud.points - cloud.points.mean(0)) * cloud.normals, -1) > 0)  # outward
    ref = so.KeepInBox([0.3, 0, 0], [0.15, 0.08, 0.04])
    rng = np.random.default_rng(21)
    r = jnp.asarray([0.3, 0, 0] + rng.normal(size=(4000, 3)) * [0.2, 0.12, 0.07])
    d, d_ref = np.asarray(cloud.sdf(r)), np.asarray(ref.sdf(r))
    band = np.abs(d_ref) < 0.02
    assert np.all(d[band] <= d_ref[band] + 1e-9)
    assert np.mean(np.sign(d) == np.sign(d_ref)) > 0.995
    q = np.abs(np.asarray(r) - [0.3, 0, 0]) - [0.15, 0.08, 0.04]
    face = band & (np.sum(q > -0.02, axis=1) == 1)  # near one face only, away from edges
    assert face.sum() > 100 and np.abs(d - d_ref)[face].max() < 0.05 * 0.005
    # sphere: curved surface, error ~ spacing^2 / radius
    sph = tmp_path / "sph.step"
    cq.exporters.export(cq.Workplane().sphere(0.05), str(sph))
    cs = so.keep_in_from_cad(str(sph), spacing=0.004)
    r = jnp.asarray(rng.normal(size=(2000, 3)) * 0.05)
    d_ref = np.linalg.norm(np.asarray(r), axis=1) - 0.05
    band = np.abs(d_ref) < 0.02
    assert np.abs(np.asarray(cs.sdf(r)) - d_ref)[band].max() < 0.004**2 / 0.05
    assert isinstance(so.keep_in_from_cad(str(sph), spacing=0.004, kind="spheres"), so.KeepInPoints)


def test_cloud_sdf_gradient_exact_and_smooth(tmp_path):
    sph = tmp_path / "sph.step"
    cq.exporters.export(cq.Workplane().sphere(0.05), str(sph))
    pts, nrm = so.sample_cad_cloud(str(sph), spacing=0.006)
    hard = so.KeepInCloud(pts, nrm, 0.006, k=1)
    for smooth in (so.KeepInCloud(pts, nrm, 0.006), so.KeepInCloud(pts, nrm, 0.006, k=8)):
        _check_cloud_smooth(smooth, hard)


def _check_cloud_smooth(smooth, hard):
    r = jnp.asarray(np.random.default_rng(22).normal(size=(64, 3)) * 0.04)
    check_grads(smooth.sdf, (r,), order=1, modes=["rev"], rtol=1e-5, atol=1e-5, eps=1e-7)
    # walk along the surface at 5 mm clearance: the gradient of the hard
    # nearest-point lookup jumps when the neighbour switches, the blended one
    # stays smooth and close to the true radial direction
    t = np.linspace(0.3, 1.2, 600)
    path = jnp.asarray(0.055 * np.stack([np.cos(t), np.sin(t) * np.cos(0.4), np.sin(t) * np.sin(0.4)], -1))
    grad = lambda k: np.asarray(jax.grad(lambda q: jnp.sum(k.sdf(q)))(path))  # rows are independent
    gs, gh = grad(smooth), grad(hard)
    jump = lambda g: np.linalg.norm(np.diff(g, axis=0), axis=1).max()
    assert jump(gh) > 0.05 and jump(gs) < 0.2 * jump(gh)
    radial = np.asarray(path) / 0.055
    assert np.abs(gs - radial).max() < 0.05


@pytest.mark.parametrize("method", ["L-BFGS-B", "SLSQP"])
def test_optimize_against_cad_cloud_keep_in(method, tmp_path):
    """Keep-in taken from an internal STEP part: the result must also clear
    the exact box the cloud was sampled from."""
    cloud = so.keep_in_from_cad(_box_step(tmp_path), spacing=0.005)
    patches = small_shell()
    r = so.optimize_shape(patches, SECTOR, method=method, keep_ins=[cloud], clearance=CLEAR, max_iter=30)
    assert r.reduction_db[0] > 3.0
    assert r.min_clearance_after >= CLEAR - 1e-9
    exact = so.ShapeObjective(patches, SECTOR, so.FFDParam(patches), keep_ins=KEEP, clearance=CLEAR)
    assert exact.min_clearance(r.x) >= CLEAR - 1e-4
    assert max(it["constraint_violation"] for it in r.iterations[-3:]) < 1e-3


# -- augmented-Lagrangian outer loop ------------------------------------------


@pytest.mark.parametrize("growth", [10.0, 3.0])
def test_augmented_lagrangian_outer_loop_rules(growth):
    patches = small_shell()
    tol = 1e-4
    r = so.optimize_shape(patches, SECTOR, param="ffd", keep_ins=KEEP, clearance=CLEAR, max_iter=48, al_iters=8,
                          violation_tol=tol, mu_growth=growth, mu0=10.0)
    log = r.al_log
    assert 1 <= len(log) <= 8 and [a["stage"] for a in log] == list(range(len(log)))
    assert log[0]["mu"] == 10.0 and log[0]["lam_max"] == 0.0
    prev = np.inf
    for i, a in enumerate(log):
        assert a["v_max"] >= 0 and a["inner_iters"] <= 6
        if a["v_max"] <= tol and a["inner_converged"]:
            expect = "converged"
        elif a["v_max"] <= 0.25 * prev or a["v_max"] <= tol:
            expect = "update_multipliers"
        else:
            expect = "increase_mu"
        assert a["action"] == expect
        if i + 1 < len(log):
            nxt = log[i + 1]
            if expect == "increase_mu":  # stiffen only: mu grows by gamma, multipliers untouched
                assert nxt["mu"] == pytest.approx(a["mu"] * growth) and nxt["lam_max"] == a["lam_max"]
            else:  # multipliers shift, stiffness unchanged
                assert nxt["mu"] == a["mu"]
        prev = a["v_max"]
    assert log[-1]["action"] == "converged" or len(log) == 8
    assert {a["action"] for a in log} >= {"update_multipliers", "increase_mu"}  # both branches exercised
    assert any(a["lam_max"] > 0 for a in log)
    assert max(a["v_max"] for a in log[-2:]) < 5 * tol  # violations driven to the tolerance scale
    assert r.reduction_db[0] > 3.0 and r.min_clearance_after >= CLEAR - 1e-9
    assert {it["stage"] for it in r.iterations} <= set(range(len(log)))


def test_augmented_lagrangian_stops_when_feasible_and_converged():
    """A converged inner solve with v_max below tolerance ends the outer loop."""
    patches = small_shell()
    r = so.optimize_shape(patches, SECTOR, param="direct", keep_ins=KEEP, clearance=CLEAR, max_iter=60,
                          al_iters=6, inner_gtol=1e6)  # any gradient counts as converged
    assert len(r.al_log) == 1 and r.al_log[0]["action"] == "converged"
    assert r.al_log[0]["v_max"] <= 1e-3 * CLEAR and r.al_log[0]["inner_converged"]


def test_al_loss_matches_formula():
    patches = small_shell()
    par = so.FFDParam(patches, lattice=(4, 3, 3))
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR)
    z = jnp.asarray(0.3 * np.random.default_rng(30).uniform(-1, 1, par.n))
    g = np.asarray(obj.keep_in_h(par.x_of(z)))  # (c_min - d_i) / s
    lam = np.random.default_rng(31).uniform(0, 0.2, g.shape)
    mu = 7.0
    J = float(obj.objective(z)[0])
    expect = J + np.sum(np.maximum(0.0, lam + mu * g) ** 2 - lam**2) / (2 * mu)
    assert (g > 0).any()
    assert float(obj.loss(z, jnp.asarray(lam), mu)[0]) == pytest.approx(expect, rel=1e-12)


# -- sanity checks: sampling density, penalty cap, initial feasibility --------


def test_keep_in_sampled_on_dense_uv_grid_including_edges():
    patches = split_shell()
    par = so.FFDParam(patches)
    obj = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR, constraint_samples_per_span=10)
    x0 = jnp.asarray(par.x0)
    for g, q, p in zip(obj.cgrid, obj.quad.patches, patches):
        Nu, Nv = g.B[0], g.B[3]
        spans_u, spans_v = len(p.knots_u) - 1, len(p.knots_v) - 1
        assert Nu.shape[0] == 10 * spans_u + 2 and Nv.shape[0] == 10 * spans_v + 2  # uniform + both edges
        # first / last samples sit exactly on the patch edges (clamped basis = 1 at the end pole)
        assert Nu[0, 0] == pytest.approx(1.0) and Nu[-1, -1] == pytest.approx(1.0)
        assert Nv[0, 0] == pytest.approx(1.0) and Nv[-1, -1] == pytest.approx(1.0)
        assert g.area[0].sum() == 0 and g.area[:, -1].sum() == 0  # edge samples carry no integration weight
        # the Gauss-Legendre nodes of the PO integral never reach the edges
        assert q.u_nodes.min() > p.knots_u[0] and q.u_nodes.max() < p.knots_u[-1]
    n_c = sum(g.mask.size for g in obj.cgrid)
    n_check = sum(g.mask.size for g in obj.check_grid)
    assert n_check > 8 * n_c
    assert obj.sample_spacing > 0 and obj.clear_opt > obj.clearance  # clearance padded for the spacing
    assert obj.clear_opt == pytest.approx(np.hypot(CLEAR, 0.5 * obj.sample_spacing))
    # denser sampling can only find the surface closer to the keep-in
    assert obj.min_clearance(x0, dense=True) <= obj.min_clearance(x0, dense=False) + 1e-12
    # density is a user setting and tightens the padding
    fine = so.ShapeObjective(patches, SECTOR, par, keep_ins=KEEP, clearance=CLEAR, constraint_samples_per_span=20)
    assert fine.sample_spacing < 0.6 * obj.sample_spacing and fine.clear_opt < obj.clear_opt


def test_penalty_stiffness_is_capped():
    patches = small_shell()
    kw = dict(param="ffd", keep_ins=KEEP, clearance=CLEAR, max_iter=48, al_iters=8, violation_tol=1e-7)
    r = so.optimize_shape(patches, SECTOR, mu0=10.0, mu_growth=10.0, mu_max=100.0, **kw)
    assert max(a["mu"] for a in r.al_log) <= 100.0
    acts = [a["action"] for a in r.al_log]
    assert "update_multipliers_mu_capped" in acts  # stalled at the cap: multipliers move instead
    for a, nxt in zip(r.al_log, r.al_log[1:]):
        if a["action"] == "update_multipliers_mu_capped":
            assert a["mu"] == 100.0 and nxt["mu"] == 100.0
    assert r.min_clearance_after >= CLEAR - 1e-9
    r = so.optimize_shape(patches, SECTOR, mu0=1e9, **dict(kw, max_iter=6, al_iters=2))
    assert all(a["mu"] <= 1e6 for a in r.al_log)  # default cap 1e6 also clamps mu0


def test_initial_feasibility_is_checked():
    patches = small_shell()
    ok = so.optimize_shape(patches, SECTOR, keep_ins=KEEP, clearance=CLEAR, max_iter=6, al_iters=2)
    assert ok.initial_feasible and ok.min_clearance_before >= CLEAR
    big = [so.KeepInBox([0.3, 0.0, 0.0], [0.15, 0.2, 0.04])]  # pokes through the sides of the shell
    with pytest.warns(UserWarning, match="initial shape violates the keep-in clearance"):
        bad = so.optimize_shape(patches, SECTOR, param="direct", keep_ins=big, clearance=CLEAR, max_iter=30)
    assert not bad.initial_feasible and bad.min_clearance_before < 0
    assert bad.min_clearance_after > bad.min_clearance_before  # still pushed outward
    with pytest.raises(ValueError, match="initial shape violates"):
        so.optimize_shape(patches, SECTOR, keep_ins=big, clearance=CLEAR, max_iter=1, require_feasible_start=True)


def test_primitive_sdf_gradients_finite_inside_and_on_axes():
    """Deep intersections (samples inside a keep-in, on a cylinder axis, at a
    sphere centre) must give finite gradients, or an infeasible start stalls."""
    pts = jnp.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.3], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    for k in (so.KeepInBox([0, 0, 0], [1, 1, 1]), so.KeepInSphere([0, 0, 0], 1.0),
              so.KeepInCylinder([0, 0, -1], [0, 0, 1], 1.0), so.KeepInCapsule([0, 0, -1], [0, 0, 1], 1.0),
              so.KeepInUnion([so.KeepInBox([0, 0, 0], [1, 1, 1]), so.KeepInSphere([0, 0, 0], 1.0)], blend=0.1)):
        g = np.asarray(jax.grad(lambda q: jnp.sum(k.sdf(q) ** 2))(pts))
        assert np.all(np.isfinite(g)), type(k).__name__
        assert np.all(np.isfinite(np.asarray(k.sdf(pts))))
