"""Render Studio: ray intersection, energy conservation and scene set-up."""
import numpy as np
import pytest

from part_studio import PartStudio, Sketch
from render import BVH, MATERIALS, RenderError, RenderJob, Scene, material


def _cube_mesh(size=1.0):
    v = np.array([[x, y, z] for x in (0, size) for y in (0, size) for z in (0, size)], float)
    t = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    t = np.array(t)
    return v[t].reshape(-1, 3), np.arange(t.size).reshape(-1, 3)        # flat faces: no shared vertices


def test_bvh_matches_brute_force():
    rng = np.random.default_rng(1)
    V, T = rng.random((300, 3)), rng.integers(0, 300, (500, 3))
    o = rng.random((3000, 3)) * 3 - 1
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    t, tri, _, _ = BVH(V, T).intersect(o, d)
    p0, e1, e2 = V[T[:, 0]], V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    best = np.full(len(o), np.inf)
    with np.errstate(all="ignore"):
        for i in range(len(T)):
            pv = np.cross(d, e2[i])
            det = pv @ e1[i]
            tv = o - p0[i]
            u = (tv * pv).sum(1) / det
            qv = np.cross(tv, e1[i])
            v = (d * qv).sum(1) / det
            tt = qv @ e2[i] / det
            ok = (abs(det) > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 1e-9)
            best = np.where(ok & (tt < best), tt, best)
    hit = np.isfinite(best)
    assert hit.sum() > 100 and np.array_equal(hit, np.isfinite(t))
    assert np.allclose(best[hit], t[hit], atol=1e-12)
    shadow = BVH(V, T).intersect(o, d, any_hit=True)[1]
    assert np.array_equal(shadow >= 0, hit)


def test_white_furnace_conserves_energy():
    """A closed white environment and a perfectly white diffuse body must return radiance 1 everywhere."""
    v, t = _cube_mesh()
    sc = Scene()
    sc.add_mesh(v, t, {"color": (1, 1, 1), "roughness": 1.0, "metallic": 0.0})
    sc.environment("white", sun=False).floor(False)
    r = sc.render(48, 36, samples=24, max_bounces=12, clamp=None)
    body = r.alpha > 0.99
    assert body.sum() > 100
    # diffuse sampling has p_spec = 0.25 for a dielectric: the specular lobe adds its (small) share on top
    assert r.hdr[body].mean() == pytest.approx(1.0, abs=0.08)
    assert r.hdr[r.alpha < 0.01].mean() == pytest.approx(1.0, abs=1e-9)
    # a perfect mirror metal returns exactly the environment
    m = Scene()
    m.add_mesh(v, t, {"color": (1, 1, 1), "roughness": 0.0, "metallic": 1.0})
    m.environment("white", sun=False).floor(False)
    rm = m.render(32, 24, samples=4, max_bounces=6, clamp=None)
    assert rm.hdr.mean() == pytest.approx(1.0, abs=0.03)


def test_shadow_and_materials_change_the_image(tmp_path):
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, 30, 30)
    ps.add("extrude", id="box", profile=ps.add_sketch("top", s), depth=30)
    res = ps.regenerate()
    sc = Scene.from_studio(res, {"box": "plastic_red"})
    sc.camera("iso", fov=35)
    r = sc.render(64, 48, samples=8, seed=3)
    assert r.image.shape == (48, 64, 3) and r.image.dtype == np.uint8
    body = r.alpha > 0.99                                    # the floor also counts as hit
    centre = r.hdr[20:30, 28:36].reshape(-1, 3).mean(0)
    assert centre[0] > 2.5 * centre[2]                       # red body
    again = sc.render(64, 48, samples=8, seed=3)
    assert np.array_equal(again.hdr, r.hdr)                  # deterministic for a seed
    lit = Scene.from_studio(res, {"box": "plastic_red"}).environment("studio", sun=False).render(64, 48, samples=8, seed=3)
    assert lit.hdr.mean() < r.hdr.mean()                     # removing the sun darkens the scene
    out = r.save(tmp_path / "r.png")
    assert open(out, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    assert r.png(transparent=True)[:4] == b"\x89PNG" and body.any()


def test_glass_transmits():
    v, t = _cube_mesh()
    sc = Scene()
    sc.add_mesh(v, t, "glass")
    sc.environment("white", sun=False).floor(False)
    r = sc.render(32, 24, samples=8, max_bounces=10, clamp=None)
    assert r.hdr[r.alpha > 0.99].mean() == pytest.approx(1.0, abs=0.1)      # clear glass absorbs nothing


def test_scene_validation_and_job():
    assert material("gold")["metallic"] == 1.0
    assert material({"preset": "steel", "roughness": 0.1})["roughness"] == 0.1
    for bad in ("unobtainium", {"shine": 2}, {"roughness": 3}):
        with pytest.raises(RenderError):
            material(bad)
    assert {"steel", "aluminium", "glass", "rubber", "chrome"} <= set(MATERIALS)
    with pytest.raises(RenderError):
        Scene().render(8, 8)
    v, t = _cube_mesh()
    sc = Scene()
    sc.add_mesh(v, t, "steel")
    with pytest.raises(RenderError):
        sc.camera("sideways").render(8, 8, samples=1)
    sc.camera(position=(4, -4, 3), target=(0.5, 0.5, 0.5))
    seen = []
    job = RenderJob(sc, width=24, height=18, samples=6)
    job.start()
    res = job.wait(120)
    assert job.status()["state"] == "done" and res.samples == 6 and job.status()["samples_done"] == 6
    stop = sc.render(24, 18, samples=50, progress=lambda done, total, r: (seen.append(done), done < 3)[1])
    assert stop.samples == 3 and seen == [1, 2, 3]
