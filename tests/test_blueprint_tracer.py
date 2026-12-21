import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from blueprint_3d import (
    BlueprintSet, BlueprintView, Calibration, ReferenceImage, SplineContour, ViewName,
    auto_trace, depth_axis, edge_map, extract_silhouette_px, fit_contour, lift_to_3d,
    mirror_continuity, view_axes,
)

# Synthetic blueprint: 400x300 px, ellipse centred at pixel (200,150),
# semi-axes 150 px (horizontal) x 80 px (vertical). 1 px = 2 mm.
W, H, CX, CY, RA, RB, MM_PER_PX = 400, 300, 200.0, 150.0, 150.0, 80.0, 2.0


def _ellipse_img(path, fmt):
    img = Image.new("RGB", (W, H), "white")
    ImageDraw.Draw(img).ellipse([CX - RA, CY - RB, CX + RA, CY + RB], fill="black")
    img.save(path, format=fmt)
    return path


@pytest.fixture
def cal():
    return Calibration.from_scale((0, 0), (100, 0), 100 * MM_PER_PX, origin_px=(CX, CY), unit="mm")


def _ellipse_err(pts, a=RA * MM_PER_PX, b=RB * MM_PER_PX):
    r = np.sqrt((pts[:, 0] / a) ** 2 + (pts[:, 1] / b) ** 2)
    return np.abs(r - 1).max()


# ---------------------------------------------------------------- calibration
def test_two_point_calibration_with_rotation_roundtrip():
    # sheet scanned rotated by 30 deg, 0.5 mm/px
    th = np.radians(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    to_world = lambda px: 0.5 * R @ np.array([px[0], -px[1]]) + [10.0, -4.0]  # noqa: E731
    c = Calibration(p1_px=(12, 40), p2_px=(300, 220), p1_world=tuple(to_world((12, 40))),
                    p2_world=tuple(to_world((300, 220))), unit="mm")
    assert c.scale == pytest.approx(0.5)
    assert c.rotation_deg == pytest.approx(30)
    px = np.random.default_rng(0).uniform(0, 500, (20, 2))
    w = c.px_to_world(px)
    np.testing.assert_allclose(w, np.array([to_world(p) for p in px]), atol=1e-9)
    np.testing.assert_allclose(c.world_to_px(w), px, atol=1e-9)
    np.testing.assert_allclose(c.px_to_world(px, unit="m"), w * 1e-3)


def test_scale_calibration_and_origin_alignment(cal):
    np.testing.assert_allclose(cal.px_to_world([(CX, CY)]), [[0, 0]], atol=1e-12)
    np.testing.assert_allclose(cal.px_to_world([(CX + 10, CY - 5)]), [[20, 10]], atol=1e-9)  # image up = +b
    moved = cal.with_origin((0, 0), origin_world=(1.0, 2.0))
    np.testing.assert_allclose(moved.px_to_world([(0, 0)]), [[1, 2]], atol=1e-9)
    assert moved.scale == pytest.approx(cal.scale)
    flipped = Calibration.from_scale((0, 0), (1, 0), 1.0, (0, 0), flip_horizontal=True)
    np.testing.assert_allclose(flipped.px_to_world([(3, 0)]), [[-3, 0]], atol=1e-12)


def test_calibration_rejects_degenerate():
    with pytest.raises(ValueError):
        Calibration(p1_px=(1, 1), p2_px=(1, 1), p1_world=(0, 0), p2_world=(1, 0))
    with pytest.raises(ValueError):
        Calibration.from_scale((0, 0), (10, 0), -1.0, (0, 0))


# ---------------------------------------------------------------- views
def test_view_planes_and_lift():
    assert view_axes(ViewName.TOP) == ("x", "y") and depth_axis("top") == "z"
    assert view_axes(ViewName.SIDE) == ("x", "z") and depth_axis("side") == "y"
    assert view_axes(ViewName.FRONT) == ("y", "z") and depth_axis("front") == "x"
    np.testing.assert_allclose(lift_to_3d("front", [(1, 2)], depth=5), [[5, 1, 2]])
    np.testing.assert_allclose(lift_to_3d("side", [(1, 2)]), [[1, 0, 2]])


@pytest.mark.parametrize("fmt,ext", [("PNG", "png"), ("JPEG", "jpg")])
def test_load_raster(tmp_path, fmt, ext):
    im = ReferenceImage.load(str(_ellipse_img(tmp_path / f"b.{ext}", fmt)))
    assert (im.width_px, im.height_px, im.format) == (W, H, ext)
    g = im.gray()
    assert g[int(CY), int(CX)] < 0.1 and g[2, 2] > 0.9


def test_load_svg(tmp_path):
    p = tmp_path / "b.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">'
                 f'<ellipse cx="{CX}" cy="{CY}" rx="{RA}" ry="{RB}" fill="black"/></svg>')
    im = ReferenceImage.load(str(p))
    assert (im.width_px, im.height_px, im.format) == (W, H, "svg")
    assert im.gray()[int(CY), int(CX)] < 0.1


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError):
        ReferenceImage.load(str(tmp_path / "x.bmp"))


# ---------------------------------------------------------------- mirror tracer
HALF = [(0.0, 0.0), (1.0, 0.6), (3.0, 1.1), (5.0, 0.9), (6.0, 0.0)]


@pytest.mark.parametrize("mode", ["control", "interpolate"])
def test_mirrored_closed_curve_is_symmetric_and_g2(mode):
    c = SplineContour(view="top", control_points=HALF, mirror_axis="y", mode=mode)
    s = c.curve()
    pts = s.sample(500)
    # every point's reflection is also on the curve
    from scipy.spatial import cKDTree

    d, _ = cKDTree(s.sample(20000)).query(pts * [1, -1])
    assert d.max() < 1e-3
    xs = mirror_continuity(c)
    assert len(xs) == 2
    for x in xs:
        assert abs(x.point[1]) < 1e-9
        assert x.tangent_angle_error_deg < 1e-6  # G1: crosses perpendicular
        assert x.curvature_jump < 1e-5  # G2
    if mode == "interpolate":  # passes through user points and their mirrors
        d, _ = cKDTree(s.sample(20000)).query(np.vstack([HALF, np.array(HALF) * [1, -1]]))
        assert d.max() < 1e-3


def test_mirrored_open_curve_and_other_axes():
    # front view, symmetric about z = 2 (centreline offset)
    c = SplineContour(view="front", control_points=[(1, 2), (1.5, 3), (0.5, 4), (0, 4.5)],
                      closed=False, mirror_axis="z", mirror_offset=2.0)
    full = c.full_points()
    assert len(full) == 7 and np.allclose(full[0], [0, -0.5])
    xs = mirror_continuity(c)
    assert len(xs) == 1 and xs[0].tangent_angle_error_deg < 1e-6 and xs[0].curvature_jump < 1e-5
    c2 = SplineContour(view="side", control_points=[(0, 1), (2, 2), (4, 1), (5, 0)],
                       mirror_axis="x", closed=False, mode="interpolate")
    assert mirror_continuity(c2)[0].tangent_angle_error_deg < 1e-6


def test_mirror_validation():
    with pytest.raises(ValueError, match="not in the top plane"):
        SplineContour(view="top", control_points=HALF, mirror_axis="z")
    with pytest.raises(ValueError, match="positive half"):
        SplineContour(view="top", control_points=[(0, 0), (1, -1), (2, 1), (3, 0)], mirror_axis="y")
    with pytest.raises(ValueError):
        SplineContour(view="top", control_points=[(0, 0), (1, 1)])


def test_manual_refinement():
    c = SplineContour(view="top", control_points=HALF, mirror_axis="y")
    c2 = c.with_control_point(2, (3.0, 2.0))
    assert c2.control_points[2] == (3.0, 2.0) and c.control_points[2] == (3.0, 1.1)
    assert max(p[1] for p in c2.curve().sample(400)) > max(p[1] for p in c.curve().sample(400))
    assert len(c.insert_control_point(1, (0.5, 0.3)).control_points) == 6
    assert len(c.delete_control_point(1).control_points) == 4
    with pytest.raises(ValueError):
        c.with_control_point(2, (3.0, -1.0))


def test_geomdl_export_matches():
    pytest.importorskip("geomdl")
    for closed in (True, False):
        s = SplineContour(view="top", control_points=HALF, mirror_axis="y", closed=closed).curve()
        g = s.to_geomdl()
        t0, t1 = s.domain
        ts = np.linspace(t0, t1, 9)
        gp = np.array([g.evaluate_single(float(x)) for x in s.geomdl_param(ts)])
        np.testing.assert_allclose(gp, s(ts), atol=1e-9)


def test_lift_curve_to_3d():
    s = SplineContour(view="side", control_points=HALF, mirror_axis="z").curve()
    d = s.to_3d(depth=7.0)
    assert d["ctrlpts"].shape == (len(s.ctrlpts), 3) and np.allclose(d["ctrlpts"][:, 1], 7.0)


# ---------------------------------------------------------------- fitting / auto-trace
def test_fit_contour_dense_ellipse():
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False) + 0.3
    pts = np.stack([3 * np.cos(th), np.sin(th)], 1)
    c = fit_contour(pts, "top", n_ctrl=24)
    assert _ellipse_err(c.curve().sample(800), 3, 1) < 5e-3
    cm = fit_contour(pts, "top", n_ctrl=13, mirror_axis="y")
    assert cm.control_points[0][1] == 0.0 and cm.control_points[-1][1] == 0.0
    assert _ellipse_err(cm.curve().sample(800), 3, 1) < 5e-3
    assert all(x.curvature_jump < 1e-5 for x in mirror_continuity(cm))


@pytest.mark.parametrize("method", ["skimage", "opencv"])
@pytest.mark.parametrize("mirror", [None, "y"])
def test_auto_trace_png(tmp_path, cal, method, mirror):
    if method == "opencv":
        pytest.importorskip("cv2")
    im = ReferenceImage.load(str(_ellipse_img(tmp_path / "b.png", "PNG")))
    c = auto_trace(im, cal, "top", n_ctrl=10, mirror_axis=mirror, method=method)
    pts = c.curve().sample(1000)
    tol = 1.5 * MM_PER_PX  # ~1.5 px of a 300 px wide silhouette
    r = np.sqrt((pts[:, 0] / (RA * MM_PER_PX)) ** 2 + (pts[:, 1] / (RB * MM_PER_PX)) ** 2)
    assert np.abs(r - 1).max() * RB * MM_PER_PX < tol
    if mirror:
        assert all(x.tangent_angle_error_deg < 1e-6 for x in mirror_continuity(c))


def test_auto_trace_needs_centreline(tmp_path):
    im = ReferenceImage.load(str(_ellipse_img(tmp_path / "b.png", "PNG")))
    far = Calibration.from_scale((0, 0), (1, 0), 1.0, origin_px=(0, 0))  # ellipse fully below y=0
    with pytest.raises(ValueError, match="centreline"):
        auto_trace(im, far, "top", mirror_axis="y")


def test_edge_map_and_silhouette():
    g = np.ones((60, 80))
    g[20:40, 20:60] = 0.0
    for method in ("canny", "opencv"):
        e = edge_map(g, method=method, sigma=1.0)
        assert e[18:23, 40].any() and not e[30, 40]
    px = extract_silhouette_px(g, blur_sigma=0)
    assert px[:, 0].min() == pytest.approx(19.5, abs=0.6) and px[:, 0].max() == pytest.approx(59.5, abs=0.6)


# ---------------------------------------------------------------- 3-view set
def test_blueprint_set_workflow_and_json(tmp_path, cal):
    bp = BlueprintSet(unit="mm")
    bp.load_image("top", str(_ellipse_img(tmp_path / "top.png", "PNG")), calibration=cal)
    bp.auto_trace("top", n_ctrl=10, mirror_axis="y")
    # side profile traced by hand: x span [-300, 300] mm matches top view
    bp.trace("side", [(-300, 0), (-200, 60), (0, 90), (200, 60), (300, 0), (0, -40)], mode="interpolate")
    bp.trace("front", [(0, 90), (80, 60), (160, 0), (80, -40), (0, -40)], mirror_axis="y", mode="interpolate")
    mm = bp.extent_mismatch()
    assert mm["x"] < 6.0  # top vs side length agree to ~1% (pixel + overshoot)
    assert set(mm) == {"x", "y", "z"}
    js = bp.model_dump_json()
    assert "pixels" not in js
    bp2 = BlueprintSet.model_validate_json(js)
    np.testing.assert_allclose(bp2.top.contours[0].curve().sample(50), bp.top.contours[0].curve().sample(50))
    assert json.loads(js)["top"]["calibration"]["unit"] == "mm"


def test_blueprint_set_slot_validation():
    with pytest.raises(ValueError):
        BlueprintSet(top=BlueprintView(name="side"))
    with pytest.raises(ValueError):
        BlueprintView(name="top", contours=[SplineContour(view="side", control_points=HALF)])
