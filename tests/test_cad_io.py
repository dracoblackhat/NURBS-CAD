import numpy as np
import pytest

from cem_shape_opt import cad_io as C
from cem_shape_opt.cad_io import _volume

cq = pytest.importorskip("cadquery")


def _write_step(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone


def _write_iges(shape, path):
    from OCP.IGESControl import IGESControl_Writer

    w = IGESControl_Writer("MM", 1)  # 1 = B-Rep mode
    w.AddShape(shape)
    w.ComputeModel()
    assert w.Write(str(path))


@pytest.fixture
def filleted_box(tmp_path):
    shp = cq.Workplane().box(2, 1, 0.6).edges().fillet(0.2).val().wrapped
    p = tmp_path / "fbox.step"
    _write_step(shp, p)
    return p, _volume(shp)


@pytest.fixture
def holed_block(tmp_path):
    shp = cq.Workplane().box(2, 2, 0.5).faces(">Z").workplane().hole(0.6).val().wrapped
    p = tmp_path / "holed.step"
    _write_step(shp, p)
    return p, _volume(shp)


# --- default shell -----------------------------------------------------------


def test_default_shell_is_closed_smooth_solid():
    m = C.load_cad(None)
    assert len(m.patches) == 1
    p = m.patches[0]
    assert p.periodic_u and not p.periodic_v and p.degree_u == p.degree_v == 3
    assert C.is_watertight(m.shape)
    assert _volume(m.shape) > 0
    r = C.check_continuity(m.shape)
    assert r["G0"] and r["G1"] and r["G2"], r


def test_default_shell_step_roundtrip_is_exact(tmp_path):
    m = C.load_cad(None)
    out = tmp_path / "shell.step"
    C.export_step(m, str(out))
    m2 = C.load_cad(str(out))
    a, b = m.patches[0], m2.patches[0]
    assert a.shape == b.shape and b.periodic_u
    np.testing.assert_allclose(b.ctrlpts, a.ctrlpts, atol=1e-9)
    np.testing.assert_allclose(b.weights, a.weights)
    np.testing.assert_allclose(b.knotvector_v, a.knotvector_v)
    assert C.check_continuity(m2.shape)["G2"]
    assert abs(_volume(m2.shape) - _volume(m.shape)) < 1e-9


def test_moved_control_points_stay_watertight_and_g2(tmp_path):
    m = C.load_cad(None)
    x, layout = C.pack_control_points(m)
    rng = np.random.default_rng(0)
    p = m.patches[0]
    nu, nv = p.shape
    dx = np.zeros((nu, nv, 3))
    # perturb interior rows only (rows 0-2 / -3..-1 define the poles)
    dx[:, 3:-3] = 0.02 * rng.standard_normal((nu, nv - 6, 3))
    m2 = C.unpack_control_points(m, x + dx.reshape(-1, 3), layout)
    out = tmp_path / "moved.step"
    C.export_step(m2, str(out))
    m3 = C.load_cad(str(out))
    np.testing.assert_allclose(m3.patches[0].ctrlpts, m2.patches[0].ctrlpts, atol=1e-9)
    assert C.is_watertight(m3.shape)
    assert C.check_continuity(m3.shape)["G2"]


def test_geomdl_conversion_matches_occ():
    pytest.importorskip("geomdl")
    p = C.make_default_shell()[0]
    s = p.to_geomdl()
    u0, u1 = p.knots_u[0], p.knots_u[-1]
    for u, v in [(0.1, 0.3), (0.55, 0.5), (0.9, 0.8)]:
        uu = u0 + u * (u1 - u0)
        np.testing.assert_allclose(s.evaluate_single((uu, v)), p.evaluate(uu, v), atol=1e-9)


# --- imported STEP / IGES -----------------------------------------------------


def test_step_import_extracts_exact_nurbs(filleted_box):
    path, vol = filleted_box
    m = C.load_cad(str(path))
    assert len(m.patches) == 26  # 6 planes + 12 cylinders + 8 spheres
    for p in m.patches:
        assert p.ctrlpts.ndim == 3 and p.weights.shape == p.shape
        assert len(p.knotvector_u) == p.shape[0] + p.degree_u + 1 or p.periodic_u
    # fillet cylinders / spheres convert to rational NURBS (exact, not faceted)
    assert any(p.rational for p in m.patches)


def test_step_roundtrip_filleted_box(filleted_box, tmp_path):
    path, vol = filleted_box
    m = C.load_cad(str(path))
    out = tmp_path / "out.step"
    shp = C.export_step(m, str(out))
    assert C.is_watertight(shp)
    assert abs(_volume(shp) - vol) / vol < 1e-6
    r = C.check_continuity(C.read_shape(str(out)))
    # plane/cylinder fillet joins are tangent (G1) but not curvature continuous
    assert r["G1"] and not r["G2"], r


def test_trimmed_faces_with_holes_roundtrip(holed_block, tmp_path):
    path, vol = holed_block
    m = C.load_cad(str(path))
    assert any(not p.natural for p in m.patches)
    assert any(len(p.wires) > 1 for p in m.patches)  # inner loop (hole)
    out = tmp_path / "holed_out.step"
    shp = C.export_step(m, str(out))
    assert C.is_watertight(shp)
    assert abs(_volume(shp) - vol) / vol < 1e-6


def test_iges_import(tmp_path):
    shp = cq.Workplane().sphere(0.7).val().wrapped
    p = tmp_path / "s.igs"
    _write_iges(shp, p)
    m = C.load_cad(str(p))
    assert len(m.patches) >= 1
    out = tmp_path / "s.step"
    shp2 = C.export_step(m, str(out))
    assert C.is_watertight(shp2)
    assert abs(_volume(shp2) - _volume(shp)) / _volume(shp) < 1e-5


def test_shared_control_points_sync_keeps_box_closed(tmp_path):
    shp = cq.Workplane().box(1, 1, 1).val().wrapped
    p = tmp_path / "box.step"
    _write_step(shp, p)
    m = C.load_cad(str(p))
    groups = C.shared_control_point_groups(m.patches)
    assert len(groups) == 8 and all(len(g) == 3 for g in groups)  # 8 corners x 3 faces
    x, layout = C.pack_control_points(m)
    k, i, j = groups[0][0]
    off, (nu, nv) = layout[k]
    x = x.copy()
    x[off + i * nv + j] += [0.05, 0.05, 0.05]  # move one copy of a corner only
    m2 = C.unpack_control_points(m, x, layout)
    shp2 = C.export_step(m2, str(tmp_path / "box2.step"))
    assert C.is_watertight(shp2)


def test_bad_extension():
    with pytest.raises(ValueError):
        C.read_shape("model.stl")
