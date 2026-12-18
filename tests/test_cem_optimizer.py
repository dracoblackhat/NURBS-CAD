"""Verification suite for the curved-surface PO solver and the CLI shape
readjustment loop (``main.py``).

1. Analytic normals / tangents and PO accuracy on smooth curved NURBS
   geometry against closed-form theory (rational NURBS sphere built here
   independently of OpenCascade, and an OCC cylinder).
2. Full readjustment loop on a sample smooth STEP model through the CLI:
   valid STEP export, measurable broadband reduction, keep-in respected
   (checked independently on the exported B-Rep).
"""

import json
import math
import os
import sys

import numpy as np
import pytest

import jax.numpy as jnp
from scipy.integrate import quad as sp_quad

cq = pytest.importorskip("cadquery")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as cli  # noqa: E402
from cem_shape_opt import curved_cem as cc  # noqa: E402
from cem_shape_opt.cad_io import (  # noqa: E402
    NurbsPatch,
    export_step,
    extract_patches,
    is_watertight,
    load_cad,
    make_default_shell,
    pack_control_points,
    read_shape,
)

S2 = math.sqrt(0.5)


# --------------------------------------------------------------------------
# Test geometry
# --------------------------------------------------------------------------


def nurbs_sphere(a):
    """Exact rational biquadratic NURBS sphere of radius ``a`` (textbook
    surface of revolution: 9-point circle x 5-point semicircle)."""
    circ = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]], float)
    wc = np.array([1, S2, 1, S2, 1, S2, 1, S2, 1])
    prof = np.array([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1]], float)  # (rho, z), south -> north
    wp = np.array([1, S2, 1, S2, 1])
    cp = np.empty((9, 5, 3))
    cp[..., 0] = a * circ[:, None, 0] * prof[None, :, 0]
    cp[..., 1] = a * circ[:, None, 1] * prof[None, :, 0]
    cp[..., 2] = a * np.broadcast_to(prof[None, :, 1], (9, 5))
    p = NurbsPatch(
        degree_u=2, degree_v=2, ctrlpts=cp, weights=wc[:, None] * wp[None, :],
        knots_u=np.array([0, 0.25, 0.5, 0.75, 1.0]), mults_u=np.array([3, 2, 2, 2, 3]),
        knots_v=np.array([0, 0.5, 1.0]), mults_v=np.array([3, 2, 3]),
    )
    # S_u x S_v points inward for this orientation -> flag the face reversed
    S, Su, Sv = cc._eval_np(p, *cc.patch_basis_data(p, np.array([0.1]), np.array([0.6])))
    p.reversed = bool(np.dot(np.cross(Su[0, 0], Sv[0, 0]), S[0, 0]) < 0)
    return [p]


def cylinder_side(a_mm, L_mm):
    """Lateral face of a right circular cylinder (axis z, z in [0, L])."""
    shape = cq.Workplane("XY").circle(a_mm).extrude(L_mm).faces("not(>Z or <Z)").val().wrapped
    return extract_patches(shape)


def geometry(patches, f_max, length_scale=1.0, **kw):
    q = cc.build_quadrature(patches, f_max, length_scale=length_scale, **kw)
    return cc.surface_geometry(pack_control_points(patches)[0], q, return_tangents=True)


def sphere_po(a, f):
    """Closed-form PO monostatic RCS of a PEC sphere (lit hemisphere)."""
    x = 4 * np.pi * np.asarray(f) / cc.C0 * a  # 2ka
    return np.pi * a**2 * np.abs(1 + np.exp(-1j * x) / (1j * x)) ** 2


def cylinder_po_exact(a, L, f, el_deg):
    """Exact PO of the lit half of a finite cylinder side (no end caps):
    axial integral in closed form, circumferential integral by adaptive
    1-D quadrature."""
    k = 2 * np.pi * f / cc.C0
    lam = cc.C0 / f
    out = []
    for th in np.deg2rad(np.atleast_1d(el_deg)):
        c = 2 * k * a * np.cos(th)
        re = sp_quad(lambda p: np.cos(p) * np.cos(c * np.cos(p)), -np.pi / 2, np.pi / 2, limit=400)[0]
        im = sp_quad(lambda p: np.cos(p) * np.sin(c * np.cos(p)), -np.pi / 2, np.pi / 2, limit=400)[0]
        I = a * np.cos(th) * (re + 1j * im) * L * np.sinc(k * L * np.sin(th) / np.pi)
        out.append(4 * np.pi / lam**2 * abs(I) ** 2)
    return np.array(out)


def cylinder_po_asymptotic(a, L, f, el_deg):
    """Textbook high-frequency (stationary phase) PO formula:
    sigma = k a L^2 cos(theta) sinc^2(k L sin theta)."""
    k = 2 * np.pi * f / cc.C0
    th = np.deg2rad(np.asarray(el_deg, float))
    return k * a * L**2 * np.cos(th) * np.sinc(k * L * np.sin(th) / np.pi) ** 2


# --------------------------------------------------------------------------
# 1. Analytic normals and curved-patch PO accuracy
# --------------------------------------------------------------------------


def test_sphere_exact_position_normals_area():
    a = 0.4
    g = geometry(nurbs_sphere(a), 3e9)
    r, n = np.asarray(g.r), np.asarray(g.n)
    assert np.allclose(np.linalg.norm(r, axis=1), a, atol=1e-12)  # exact rational sphere
    assert np.allclose(n, r / a, atol=1e-10)  # analytic outward unit normal = r / a
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-13)
    # tangents lie in the tangent plane
    assert np.abs(np.sum(np.asarray(g.Su) * n, 1)).max() < 1e-10 * np.abs(g.Su).max()
    assert np.abs(np.sum(np.asarray(g.Sv) * n, 1)).max() < 1e-10 * np.abs(g.Sv).max()
    assert float(cc.total_area(g)) == pytest.approx(4 * np.pi * a**2, rel=1e-10)
    assert float(cc.signed_volume(g)) == pytest.approx(4 / 3 * np.pi * a**3, rel=1e-10)


def test_sphere_analytic_tangents_match_finite_difference():
    p = nurbs_sphere(1.0)[0]
    rng = np.random.default_rng(7)
    u, v = rng.uniform(0.02, 0.98, 7), rng.uniform(0.02, 0.98, 6)
    S, Su, Sv = cc._eval_np(p, *cc.patch_basis_data(p, u, v))
    h = 1e-6
    Sup = cc._eval_np(p, *cc.patch_basis_data(p, u + h, v))[0]
    Sum = cc._eval_np(p, *cc.patch_basis_data(p, u - h, v))[0]
    Svp = cc._eval_np(p, *cc.patch_basis_data(p, u, v + h))[0]
    Svm = cc._eval_np(p, *cc.patch_basis_data(p, u, v - h))[0]
    # stay away from the interior knots (C1 in parameter there)
    ok_u = np.all(np.abs(u[:, None] - np.array([0.25, 0.5, 0.75])) > 1e-4, axis=1)
    ok_v = np.abs(v - 0.5) > 1e-4
    sel = np.ix_(ok_u, ok_v)
    assert np.allclose(Su[sel], ((Sup - Sum) / (2 * h))[sel], atol=1e-6)
    assert np.allclose(Sv[sel], ((Svp - Svm) / (2 * h))[sel], atol=1e-6)


def test_cylinder_normals_radial_and_area():
    a, L = 0.1, 0.5
    g = geometry(cylinder_side(a * 1e3, L * 1e3), 4e9, length_scale=1e-3)
    r, n = np.asarray(g.r), np.asarray(g.n)
    radial = r.copy()
    radial[:, 2] = 0.0
    assert np.allclose(np.linalg.norm(radial, axis=1), a, atol=1e-9)
    assert np.allclose(n, radial / a, atol=1e-8)  # outward, perpendicular to the axis
    assert np.abs(n[:, 2]).max() < 1e-9
    assert float(cc.total_area(g)) == pytest.approx(2 * np.pi * a * L, rel=1e-8)


def test_sphere_po_broadband_matches_theory():
    a = 0.3
    patches = nurbs_sphere(a)
    f = np.linspace(1e9, 10e9, 10)
    az = np.array([0.0, 47.0, 133.0, 260.0])
    el = np.array([0.0, 25.0, -60.0, 80.0])
    r = cc.monostatic_rcs(patches, f, az, el)
    ref = 10 * np.log10(sphere_po(a, f))
    for pol in ("HH", "VV"):
        assert np.allclose(r.pol_dbsm(pol), ref[:, None], atol=0.05)
    assert r.pol("HV").max() < 1e-6 * r.pol("HH").max()
    # optical limit pi a^2 approached at high ka
    assert r.pol("VV")[-1].mean() == pytest.approx(np.pi * a**2, rel=0.1)


def test_cylinder_po_pattern_matches_theory():
    a, L, f = 0.1, 0.5, 8e9
    patches = cylinder_side(a * 1e3, L * 1e3)
    el = np.linspace(0.0, 6.0, 13)
    r = cc.monostatic_rcs(patches, f, az=23.0, el=el, length_scale=1e-3)
    exact = cylinder_po_exact(a, L, f, el)
    asym = cylinder_po_asymptotic(a, L, f, el)
    lobe = exact > 1e-2 * exact.max()  # skip pattern nulls
    for pol in ("HH", "VV"):
        got = r.pol(pol)[0]
        assert np.allclose(10 * np.log10(got[lobe]), 10 * np.log10(exact[lobe]), atol=0.05)
        # broadside: 2 pi a L^2 / lambda, and textbook pattern within 0.3 dB
        assert 10 * np.log10(got[0]) == pytest.approx(10 * np.log10(2 * np.pi * a * L**2 * f / cc.C0), abs=0.3)
        assert np.allclose(10 * np.log10(got[lobe]), 10 * np.log10(asym[lobe]), atol=0.3)


# --------------------------------------------------------------------------
# 2. Full readjustment loop on a smooth STEP model (via the CLI)
# --------------------------------------------------------------------------

KEEP_BOX = (300.0, 0.0, 0.0, 150.0, 80.0, 40.0)  # mm: centre, half sizes
CLEAR_MM = 5.0


@pytest.fixture(scope="module")
def sample_step(tmp_path_factory):
    """Smooth closed NURBS shell, 600 x 300 x 150 mm, written as STEP."""
    path = tmp_path_factory.mktemp("cad") / "sample_shell.step"
    export_step(make_default_shell(length=600.0, width=300.0, height=150.0), str(path))
    return str(path)


def _box_sdf(r, c, h):
    q = np.abs(r - np.asarray(c)) - np.asarray(h)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)


def _sample_brep(shape, n=120):
    """Dense point sampling of every face of an OCC shape (independent of
    the optimiser's NURBS evaluation)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    pts = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRep_Tool.Surface_s(face)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        for u in np.linspace(u0, u1, n):
            for v in np.linspace(v0, v1, n):
                p = surf.Value(float(u), float(v))
                pts.append((p.X(), p.Y(), p.Z()))
        exp.Next()
    return np.array(pts)


@pytest.fixture(scope="module")
def cli_run(sample_step, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("out")
    out = str(out_dir / "optimized_model.step")
    js = str(out_dir / "summary.json")
    argv = ["--input", sample_step, "--freq-ghz", "2.0", "3.0", "4.0", "--az-range", "70", "110",
            "--az-step", "4", "--el", "-10", "0", "10", "--param", "ffd", "--max-iter", "40",
            "--keep-in-box", *map(str, KEEP_BOX), "--clearance", str(CLEAR_MM),
            "--output", out, "--json", js, "--quiet"]
    assert cli.main(argv) == 0
    with open(js) as fh:
        return out, json.load(fh)


def test_cli_prints_table_without_optimising(sample_step, capsys):
    rc = cli.main(["--input", sample_step, "--freq-ghz", "2", "3", "--az-range", "-30", "30",
                   "--az-step", "10", "--no-optimize", "--quiet"])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "Broadband" in txt and "Freq (GHz)" in txt
    assert "2.000" in txt and "3.000" in txt


def test_cli_full_loop_valid_step_export(cli_run, sample_step):
    out, s = cli_run
    assert os.path.isfile(out) and os.path.getsize(out) > 0
    shape = read_shape(out)
    assert is_watertight(shape)
    m0, m1 = load_cad(sample_step), load_cad(out)
    assert len(m1.patches) == len(m0.patches)
    x0, x1 = pack_control_points(m0)[0], pack_control_points(m1)[0]
    assert x1.shape == x0.shape
    move = np.abs(x1 - x0).max()
    assert move > 1.0  # the shape was actually readjusted (mm)
    assert move == pytest.approx(s["max_displacement"], rel=1e-3, abs=1e-3)
    # re-imported shape has positive enclosed volume (outward, closed)
    g = cc.surface_geometry(x1, cc.build_quadrature(m1, 2e9, length_scale=1e-3))
    assert float(cc.signed_volume(g)) > 0


def test_cli_full_loop_reduces_broadband_reflection(cli_run):
    _, s = cli_run
    assert s["broadband_reduction_db"] > 3.0
    for b in s["bands"]:  # every band improves
        assert b["mean_delta"] < -1.0, b
    assert np.isfinite([s["broadband_before"], s["broadband_after"]]).all()


def test_cli_full_loop_respects_keep_in(cli_run, sample_step):
    out, s = cli_run
    assert s["min_clearance_before"] >= CLEAR_MM
    assert s["min_clearance_after"] >= CLEAR_MM - 1e-6
    # independent check on the exported B-Rep: no surface point inside the
    # keep-in box grown by the clearance
    c, h = KEEP_BOX[:3], KEEP_BOX[3:]
    d = _box_sdf(_sample_brep(read_shape(out)), c, h)
    assert d.min() >= CLEAR_MM - 1e-3
    # and the keep-in really constrained the design: it lies inside the body
    d0 = _box_sdf(_sample_brep(read_shape(sample_step)), c, h)
    assert d0.min() > 0
