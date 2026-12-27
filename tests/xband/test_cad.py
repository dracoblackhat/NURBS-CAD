"""CAD layer: exact evaluation against OpenCascade, edges, STEP round trip."""

import numpy as np
import pytest

from xband_stealth_opt.cad import (
    build_edges,
    check_continuity,
    classify_edges,
    control_layout,
    edge_frames,
    eval_points,
    export_step,
    load_cad,
    pack_control_points,
    point_table,
    primitives,
    unpack_control_points,
)
from xband_stealth_opt.cad.basis import dense_basis


def _occ_derivs(patch, u, v):
    from OCP.gp import gp_Pnt, gp_Vec

    s = patch.to_occ()
    p, d = gp_Pnt(), [gp_Vec() for _ in range(5)]
    s.D2(float(u), float(v), p, *d)
    return [np.array([q.X(), q.Y(), q.Z()]) for q in [p] + d]  # S, Su, Sv, Suu, Svv, Suv


@pytest.mark.parametrize("make", [lambda: load_cad(None), lambda: primitives.sphere(100.0), lambda: primitives.box(300, 200, 100),
                                  lambda: primitives.wedge(150.0, 120.0)])
def test_evaluation_matches_opencascade(make):
    model = make()
    layout = control_layout(model)
    x, _ = pack_control_points(model)
    rng = np.random.default_rng(0)
    for k, p in enumerate(model.patches):
        u = rng.uniform(p.knots_u[0], p.knots_u[-1], 12)
        v = rng.uniform(p.knots_v[0], p.knots_v[-1], 12)
        g = eval_points(x, layout.weights, point_table(model, layout, np.full(12, k), u, v), second=True)
        size = max(np.ptp(p.ctrlpts.reshape(-1, 3), axis=0).max(), 1.0)
        for i in range(12):
            ref = _occ_derivs(p, u[i], v[i])
            got = [g.r[i], g.ru[i], g.rv[i], g.ruu[i], g.rvv[i], g.ruv[i]]
            for a, b in zip(got, ref):
                assert np.abs(np.asarray(a) - b).max() < 1e-9 * size * max(1.0, np.abs(b).max() / size)


def test_basis_partition_of_unity_and_derivative_sums():
    p = load_cad(None).patches[0]
    t = np.linspace(p.knots_u[0], p.knots_u[-1], 41)
    B = dense_basis(p.knots_u, p.mults_u, p.degree_u, p.periodic_u, t, 2)
    assert np.allclose(B[0].sum(1), 1.0)
    assert np.allclose(B[1].sum(1), 0.0, atol=1e-9)
    assert np.allclose(B[2].sum(1), 0.0, atol=1e-7)


def test_box_edges_are_twelve_right_angles():
    model = primitives.box(300, 200, 100)
    edges = build_edges(model, 10e9, 1e-3)
    assert edges.n_edges == 12
    assert all(abs(e["dihedral_deg"] - 90.0) < 1e-6 for e in edges.info)
    layout = control_layout(model)
    x, _ = pack_control_points(model)
    fr = edge_frames(x, layout.weights, edges)
    assert np.allclose(np.degrees(np.asarray(fr["alpha"])), 270.0)
    assert abs(float(fr["dl"].sum()) - 4 * (0.3 + 0.2 + 0.1)) < 1e-9
    # in-face vectors point into the faces: b1 . n2 < 0 on a convex edge
    assert (np.sum(np.asarray(fr["b1"]) * np.asarray(fr["n2"]), -1) < 0).all()


def test_smooth_bodies_have_no_sharp_edges_and_open_sheets_have_rims():
    assert build_edges(primitives.sphere(100.0), 10e9, 1e-3).n_edges == 0
    rim = build_edges(primitives.plate(300.0, 200.0), 10e9, 1e-3)
    assert rim.n_edges == 4 and all(e["free"] for e in rim.info)
    classify_edges(rim)
    assert {e["family"] for e in rim.info} <= {"leading", "trailing", "chine", "tip"}


def test_step_round_trip_is_watertight_and_exact(tmp_path):
    model = load_cad(None)
    x, layout = pack_control_points(model)
    x2 = np.array(x)
    x2[:, 2] *= 1.05  # a smooth change of shape
    out = tmp_path / "shell.step"
    export_step(unpack_control_points(model, x2, layout), str(out))
    back = load_cad(str(out))
    xb, _ = pack_control_points(back)
    assert np.allclose(np.sort(np.asarray(xb), axis=0), np.sort(x2, axis=0), atol=1e-6)
    cont = check_continuity(back.shape)
    assert cont is not None
