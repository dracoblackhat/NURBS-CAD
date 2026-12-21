"""API tests for the browser app backend (webapp/server.py)."""

import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from webapp.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return create_app(str(tmp_path_factory.mktemp("ws")))


@pytest.fixture(scope="module")
def client(app):
    return TestClient(app)


@pytest.fixture(scope="module")
def shell(client):
    r = client.post("/api/models/default", json=dict(length=300, width=150, height=80))
    assert r.status_code == 200, r.text
    return r.json()


def _job(app, client, r):
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    app.state.jobs.wait(jid, timeout=600)
    d = client.get(f"/api/jobs/{jid}").json()
    assert d["status"] == "done", d
    return d


def test_index_and_static_are_self_contained(client):
    r = client.get("/")
    assert r.status_code == 200 and "NURBS-CAD" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    for path in ["/static/app.js", "/static/viewer.js", "/static/blueprint.js", "/static/plot.js",
                 "/static/api.js", "/static/style.css", "/static/vendor/three-bundle.min.js"]:
        rr = client.get(path)
        assert rr.status_code == 200, path
        # no third-party origins referenced at runtime
        if path.endswith((".js", ".css")) and "vendor" not in path:
            assert "http://" not in rr.text and "https://" not in rr.text, path
    assert "https://" not in r.text and "http://" not in r.text


def test_model_mesh_and_download(client, shell):
    assert shell["n_patches"] == 1 and shell["kind"] == "default"
    assert np.allclose(shell["bbox"], [0, -75, -40, 300, 75, 40], atol=1e-3)
    m = client.get(f"/api/models/{shell['id']}/mesh").json()
    P = np.asarray(m["positions"]).reshape(-1, 3)
    I = np.asarray(m["indices"]).reshape(-1, 3)
    assert len(I) > 500 and I.max() < len(P)
    # surface lies inside the control-point hull and spans the full length
    assert np.all(P.min(0) >= np.asarray(shell["bbox"][:3]) - 1e-3) and np.all(P.max(0) <= np.asarray(shell["bbox"][3:]) + 1e-3)
    assert np.ptp(P[:, 0]) == pytest.approx(300, abs=0.5) and np.ptp(P[:, 1]) > 130
    net = client.get(f"/api/models/{shell['id']}/control_net").json()
    assert net[0]["shape"][0] * net[0]["shape"][1] == len(net[0]["points"])
    f = client.get(f"/api/models/{shell['id']}/file")
    assert f.status_code == 200 and b"ISO-10303-21" in f.content[:200]
    # round trip: upload the downloaded STEP
    up = client.post("/api/models", files={"file": ("shell.step", f.content)})
    assert up.status_code == 200 and up.json()["n_patches"] == 1
    assert client.delete(f"/api/models/{up.json()['id']}").status_code == 200


def test_upload_rejects_bad_files(client):
    r = client.post("/api/models", files={"file": ("evil.exe", b"MZ")})
    assert r.status_code == 400
    r = client.post("/api/models", files={"file": ("bad.step", b"not a step file")})
    assert r.status_code == 400
    assert client.get("/api/models/doesnotexist/mesh").status_code == 404


def test_rcs_job_matches_solver(app, client, shell):
    from cem_shape_opt import curved_cem as cc

    d = _job(app, client, client.post("/api/rcs", json=dict(
        model_id=shell["id"], freq_ghz=[3.0], az_min=-20, az_max=20, az_step=10, el=[0, 10], pols=["HH", "VV"])))
    res = d["result"]
    hh = np.asarray(res["dbsm"]["HH"])
    assert hh.shape == (1, 5, 2) and np.isfinite(hh).all()
    model = app.state.registry.cad(shell["id"])
    AZ, EL = np.meshgrid(np.linspace(-20, 20, 5), [0, 10], indexing="ij")
    ref = cc.monostatic_rcs(model.patches, [3e9], AZ, EL, length_scale=1e-3)
    assert np.allclose(hh, cc.to_dbsm(ref.pol("HH")), atol=1e-6)


def test_optimize_job_creates_model_and_progress(app, client, shell):
    d = _job(app, client, client.post("/api/optimize", json=dict(
        model_id=shell["id"], freq_ghz=[4.0], az_min=-20, az_max=20, az_step=5, max_iter=4,
        keep_ins=[dict(type="box", center=[150, 0, 0], half_size=[60, 30, 15])])))
    res = d["result"]
    assert len(d["progress"]) >= 1 and "rcs_db" in d["progress"][0]
    s = res["summary"]
    assert s["broadband_after"] < s["broadband_before"]
    assert s["min_clearance_after"] >= s["clearance"] - 1e-6
    assert "/" not in res["table"].split("->")[-1]  # no server paths leaked
    new = res["model"]
    assert new["kind"] == "optimised" and new["parent"] == shell["id"]
    assert client.get(f"/api/models/{new['id']}/mesh").status_code == 200


def test_optimize_validation(client, shell):
    r = client.post("/api/optimize", json=dict(model_id=shell["id"], keep_ins=[dict(type="box", center=[0, 0, 0])]))
    assert r.status_code == 422
    r = client.post("/api/optimize", json=dict(model_id="nope"))
    assert r.status_code == 404


def test_job_cancel(app, client, shell):
    r = client.post("/api/optimize", json=dict(model_id=shell["id"], freq_ghz=[4.0], az_min=-10, az_max=10,
                                               az_step=5, max_iter=500))
    jid = r.json()["job_id"]
    import time

    t0 = time.time()
    while not client.get(f"/api/jobs/{jid}").json()["n_progress"] and time.time() - t0 < 120:
        time.sleep(0.05)
    client.post(f"/api/jobs/{jid}/cancel")
    assert app.state.jobs.wait(jid, 120).status == "cancelled"


def _ellipse_png(w=1000, h=600):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).ellipse((100, 150, 900, 450), fill="black")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_blueprint_flow(client):
    im = client.post("/api/images", files={"file": ("top.png", _ellipse_png())}).json()
    assert (im["width"], im["height"]) == (1000, 600)
    assert client.get(f"/api/images/{im['id']}.png").status_code == 200
    assert client.get("/api/images/..%2f..%2fetc.png").status_code == 404

    cal = client.post("/api/blueprint/calibration", json=dict(
        mode="scale", p1_px=[100, 550], p2_px=[900, 550], distance=8000, origin_px=[500, 300])).json()
    assert cal["scale"] == pytest.approx(10.0)
    # JS-side transform uses a, b: w = a * (u - i v) + b
    a, b = complex(*cal["a"]), complex(*cal["b"])
    w = a * complex(900, -300) + b
    assert (w.real, w.imag) == pytest.approx((4000.0, 0.0))

    r = client.post("/api/blueprint/auto_trace", json=dict(
        image_id=im["id"], calibration=cal["calibration"], view="top", n_ctrl=12, mirror_axis="y")).json()
    S = np.asarray(r["samples"])
    assert S[:, 0].max() == pytest.approx(4000, rel=0.01) and S[:, 1].max() == pytest.approx(1500, rel=0.01)
    assert np.asarray(r["samples3d"])[:, 2].max() == 0.0  # top view -> z = depth
    assert all(m["tangent_angle_error_deg"] < 1e-3 for m in r["mirror"])

    # manual edit round-trip
    c = r["contour"]
    c["control_points"][5] = [c["control_points"][5][0], c["control_points"][5][1] + 200]
    r2 = client.post("/api/blueprint/curve", json=dict(contour=c)).json()
    assert np.asarray(r2["samples"])[:, 1].max() > S[:, 1].max()
    bad = dict(c, control_points=[[0, -100], [1, -50], [2, -10], [3, -20]])
    assert client.post("/api/blueprint/curve", json=dict(contour=bad)).status_code == 422

    side = dict(view="side", control_points=[[-4000, 0], [0, 600], [4000, 0], [0, -300]], mode="interpolate")
    ex = client.post("/api/blueprint/extents", json=dict(contours=[c, side])).json()
    assert set(ex["extents"]) == {"top", "side"} and "x" in ex["mismatch"]


def test_token_auth(tmp_path):
    c = TestClient(create_app(str(tmp_path), token="s3cret"))
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/models").status_code == 401
    assert c.get("/api/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/api/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert c.get("/").status_code == 200  # page itself loads, then asks for the token


def test_convert_glb_to_nurbs_model(client):
    from tests.test_mesh_import import ellipsoid, glb_bytes

    V, F = ellipsoid(n=32, m=16)
    r = client.post("/api/models/convert?tol_pct=0.2", files={"file": ("pod.glb", glb_bytes(V, F))})
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["kind"] == "converted" and m["n_patches"] == 1 and m["name"] == "pod_nurbs.step"
    fit = m["summary"]["fit"]
    assert fit["watertight"] and fit["converged"] and fit["surface_rms_rel"] < 1e-3 and fit["coverage"] > 0.99
    assert np.allclose(m["bbox"][3], 1000, atol=40)  # metres -> mm
    f = client.get(f"/api/models/{m['id']}/file")
    assert f.status_code == 200 and b"ISO-10303-21" in f.content[:200]
    assert client.get(f"/api/models/{m['id']}/mesh").status_code == 200
    # plain upload still refuses meshes; convert refuses junk and CAD files
    assert client.post("/api/models", files={"file": ("pod.glb", glb_bytes(V, F))}).status_code == 400
    assert client.post("/api/models/convert", files={"file": ("bad.glb", b"junk")}).status_code == 400
    assert client.post("/api/models/convert", files={"file": ("a.step", b"x")}).status_code == 400
    assert client.post("/api/models/convert?mode=nope", files={"file": ("pod.glb", b"x")}).status_code == 422
    assert client.delete(f"/api/models/{m['id']}").status_code == 200
