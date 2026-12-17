import numpy as np
import pytest

import jax
import jax.numpy as jnp

from cem_shape_opt import curved_cem as cc
from cem_shape_opt.cad_io import (
    NurbsPatch,
    _area,
    extract_patches,
    make_default_shell,
    pack_control_points,
)

cq = pytest.importorskip("cadquery")


def flat_plate(a, b):
    """Bilinear Bezier patch, a (along x) by b (along y), centred, normal +z."""
    cp = np.array(
        [[[-a / 2, -b / 2, 0], [-a / 2, b / 2, 0]], [[a / 2, -b / 2, 0], [a / 2, b / 2, 0]]], float
    )
    return NurbsPatch(
        degree_u=1, degree_v=1, ctrlpts=cp, weights=np.ones((2, 2)),
        knots_u=np.array([0.0, 1.0]), knots_v=np.array([0.0, 1.0]),
        mults_u=np.array([2, 2]), mults_v=np.array([2, 2]),
    )


def plate_po(a, b, f, theta_deg):
    """Analytic PO monostatic RCS of a rectangular plate in the phi = 0 cut
    (identical for H and V polarisation)."""
    k = 2 * np.pi * f / cc.C0
    lam = cc.C0 / f
    th = np.deg2rad(theta_deg)
    x = k * a * np.sin(th)
    return 4 * np.pi * (a * b / lam) ** 2 * np.cos(th) ** 2 * np.sinc(x / np.pi) ** 2


# ---------------------------------------------------------------- geometry


def test_basis_partition_and_derivative():
    U = np.array([0, 0, 0, 0, 0.2, 0.5, 0.5, 0.8, 1, 1, 1, 1], float)
    t = np.linspace(0, 1 - 1e-12, 97)
    N, dN = cc.bspline_basis(U, 3, t)
    assert np.allclose(N.sum(1), 1)
    assert np.allclose(dN.sum(1), 0, atol=1e-10)
    h = 1e-6
    tt = np.linspace(0.01, 0.99, 31)
    Np, _ = cc.bspline_basis(U, 3, tt + h)
    Nm, _ = cc.bspline_basis(U, 3, tt - h)
    _, d = cc.bspline_basis(U, 3, tt)
    ok = np.all(np.abs(tt[:, None] - np.array([0.2, 0.5, 0.8])) > 2 * h, axis=1)
    assert np.allclose(((Np - Nm) / (2 * h))[ok], d[ok], atol=1e-5)


@pytest.mark.parametrize(
    "deg,ku,mu", [(3, None, None), (3, [0, 0.2, 0.5, 0.6, 1], [2, 1, 2, 1, 2]), (2, [0, 0.25, 0.5, 0.75, 1], [2, 1, 1, 2, 2])]
)
def test_eval_and_tangents_match_occ(deg, ku, mu):
    """Periodic, rational, non-uniform: S, S_u, S_v equal OCC's D1."""
    rng = np.random.default_rng(0)
    p = make_default_shell(n_around=12, degree=3)[0]
    if ku is not None:
        n = sum(mu[:-1])
        p.degree_u, p.knots_u, p.mults_u = deg, np.array(ku, float), np.array(mu)
        p.ctrlpts, p.weights = p.ctrlpts[:n], p.weights[:n]
    p.ctrlpts = p.ctrlpts + 0.05 * rng.normal(size=p.ctrlpts.shape)
    p.weights = rng.uniform(0.6, 1.6, p.weights.shape)
    u, v = rng.uniform(0, 1, 6), rng.uniform(0.01, 0.99, 5)
    S, Su, Sv = cc._eval_np(p, *cc.patch_basis_data(p, u, v))
    s = p.to_occ()
    from OCP.gp import gp_Pnt, gp_Vec

    for i, a in enumerate(u):
        for j, b in enumerate(v):
            P, Vu, Vv = gp_Pnt(), gp_Vec(), gp_Vec()
            s.D1(float(a), float(b), P, Vu, Vv)
            assert np.allclose(S[i, j], [P.X(), P.Y(), P.Z()], atol=1e-10)
            assert np.allclose(Su[i, j], [Vu.X(), Vu.Y(), Vu.Z()], atol=1e-8)
            assert np.allclose(Sv[i, j], [Vv.X(), Vv.Y(), Vv.Z()], atol=1e-8)


def sphere(radius_mm):
    return extract_patches(cq.Workplane().sphere(radius_mm).val().wrapped)


def test_sphere_area_volume_normals():
    a = 0.5
    patches = sphere(a * 1e3)
    q = cc.build_quadrature(patches, 3e9, length_scale=1e-3)
    g = cc.surface_geometry(pack_control_points(patches)[0], q)
    assert float(cc.total_area(g)) == pytest.approx(4 * np.pi * a**2, rel=1e-9)
    assert float(cc.signed_volume(g)) == pytest.approx(4 / 3 * np.pi * a**3, rel=1e-9)
    # outward normals on a sphere are r / a
    assert np.allclose(np.asarray(g.n), np.asarray(g.r) / a, atol=1e-9)


def test_default_shell_is_outward():
    m = make_default_shell()
    q = cc.build_quadrature(m, 2e9)
    g = cc.surface_geometry(pack_control_points(m)[0], q)
    assert float(cc.signed_volume(g)) > 0


def test_trimmed_face_area():
    """Plate with a hole: trimmed quadrature area matches OCC's exact area."""
    shape = cq.Workplane("XY").rect(300, 200).extrude(10).faces(">Z").workplane().hole(80).val().wrapped
    patches = extract_patches(shape)
    trimmed = [p for p in patches if not p.natural]
    assert trimmed
    q = cc.build_quadrature(patches, 18e9, length_scale=1e-3)
    g = cc.surface_geometry(pack_control_points(patches)[0], q)
    exact = _area(shape) * 1e-6
    assert float(cc.total_area(g)) == pytest.approx(exact, rel=2e-3)


# ---------------------------------------------------------------- RCS vs analytic


def test_flat_plate_vs_analytic():
    a, b, f = 0.3, 0.2, 10e9
    plate = [flat_plate(a, b)]
    th = np.linspace(0, 60, 25)
    r = cc.monostatic_rcs(plate, f, az=0.0, el=90.0 - th)
    ref = plate_po(a, b, f, th)
    for pol in ("HH", "VV"):
        got = r.pol(pol)[0]
        # compare where the analytic pattern is not in a null
        ok = ref > ref.max() * 1e-3
        assert np.allclose(10 * np.log10(got[ok]), 10 * np.log10(ref[ok]), atol=0.05)
    assert r.pol("HV").max() < 1e-12 * ref.max()
    # broadside peak 4 pi A^2 / lambda^2
    lam = cc.C0 / f
    assert r.pol("VV")[0, 0] == pytest.approx(4 * np.pi * (a * b) ** 2 / lam**2, rel=1e-9)


def test_sphere_matches_po_closed_form():
    a = 0.5
    patches = sphere(a * 1e3)
    f = np.linspace(1e9, 6e9, 6)
    r = cc.monostatic_rcs(patches, f, az=[0.0, 33.0, 120.0], el=[0.0, 20.0, -50.0], length_scale=1e-3)
    x = 4 * np.pi * f / cc.C0 * a
    ref = np.pi * a**2 * np.abs(1 + np.exp(-1j * x) / (1j * x)) ** 2
    for pol in ("HH", "VV"):
        got = r.pol_dbsm(pol)
        assert np.allclose(got, 10 * np.log10(ref)[:, None], atol=0.05)
    # angle-independent (sphere symmetry) and no cross-pol
    assert np.ptp(r.pol_dbsm("VV"), axis=1).max() < 0.01
    assert r.pol("HV").max() < 1e-6 * r.pol("HH").max()


def test_cylinder_broadside():
    a, L, f = 0.1, 0.5, 8e9
    shape = cq.Workplane("XY").circle(a * 1e3).extrude(L * 1e3).faces("not(>Z or <Z)").val().wrapped
    patches = extract_patches(shape)
    r = cc.monostatic_rcs(patches, f, az=17.0, el=0.0, length_scale=1e-3)
    lam = cc.C0 / f
    ref = 2 * np.pi * a * L**2 / lam
    for pol in ("HH", "VV"):
        assert 10 * np.log10(r.pol(pol)[0]) == pytest.approx(10 * np.log10(ref), abs=0.3)


def test_bistatic_backscatter_equals_monostatic():
    m = make_default_shell()
    f = [2e9, 3e9]
    q = cc.build_quadrature(m, max(f))
    mono = cc.monostatic_rcs(m, f, az=35.0, el=10.0, quad=q)
    bi = cc.bistatic_rcs(m, f, 35.0, 10.0, az=35.0, el=10.0, quad=q)
    assert np.allclose(mono.sigma, bi.sigma, rtol=1e-10)


def test_plate_bistatic_specular_peak():
    a, b, f = 0.3, 0.2, 10e9
    lam = cc.C0 / f
    r = cc.bistatic_rcs([flat_plate(a, b)], f, inc_az=0.0, inc_el=60.0, az=180.0, el=60.0)
    # specular bistatic peak of a plate: 4 pi A^2 cos^2(theta) / lambda^2 (theta = 30 deg)
    ref = 4 * np.pi * (a * b) ** 2 * np.cos(np.deg2rad(30)) ** 2 / lam**2
    assert r.pol("HH")[0] == pytest.approx(ref, rel=1e-6)


def test_quadrature_converged():
    m = make_default_shell()
    f = 6e9
    az = np.linspace(0, 90, 7)
    lo = cc.monostatic_rcs(m, f, az, 5.0, order=6)
    hi = cc.monostatic_rcs(m, f, az, 5.0, order=10, cell_size=0.35)
    assert np.allclose(lo.pol_dbsm("VV"), hi.pol_dbsm("VV"), atol=0.1)


# ---------------------------------------------------------------- gradients


def test_gradient_wrt_control_points():
    m = make_default_shell(n_around=8, n_along=7)
    x0, _ = pack_control_points(m)
    q = cc.build_quadrature(m, 1e9)
    f = cc.make_monostatic_fn(q, [0.8e9, 1e9], az=[20.0, 60.0], el=[0.0, 15.0])

    def loss(x):
        return jnp.mean(f(x)[..., 1, 1])

    g = np.asarray(jax.grad(loss)(jnp.asarray(x0)))
    rng = np.random.default_rng(0)
    d = rng.normal(size=x0.shape)
    h = 1e-6
    fd = (float(loss(x0 + h * d)) - float(loss(x0 - h * d))) / (2 * h)
    assert np.sum(g * d) == pytest.approx(fd, rel=1e-4)
