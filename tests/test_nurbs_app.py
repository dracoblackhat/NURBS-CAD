"""The platform app: every tool mounted in one server, Part Studio API, hand-off to the RCS tool."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("OCP")
from fastapi.testclient import TestClient

from nurbs_app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    return TestClient(create_app(str(tmp_path_factory.mktemp("ws"))))


def test_every_tool_is_mounted(client):
    info = client.get("/api/platform/tools").json()
    assert [t["id"] for t in info["tools"]] == ["cad", "cem", "aero", "structural", "propulsion"]
    assert all(t["available"] for t in info["tools"]), info
    for t in info["tools"]:
        r = client.get(t["path"])
        assert r.status_code == 200 and "text/html" in r.headers["content-type"], t
    for path in ("/api/health", "/api/models", "/api/aero/status", "/api/propulsion/meta", "/api/structural/runs",
                 "/api/cad/documents", "/pdm/documents"):
        assert client.get(path).status_code == 200, path


def test_shell_is_home_and_pages_can_be_framed(client):
    r = client.get("/")
    assert r.status_code == 200 and "/shell/shell.js" in r.text
    assert "frame-ancestors 'self'" in r.headers["content-security-policy"]
    # single-file and import-map pages need inline scripts, the others stay strict
    assert "'unsafe-inline'" in client.get("/structural/").headers["content-security-policy"].split("script-src")[1]
    assert "'unsafe-inline'" not in client.get("/cad/").headers["content-security-policy"].split("script-src")[1].split(";")[0]


def test_part_studio_edit_cycle(client):
    d = client.post("/api/cad/documents", json={"name": "bracket", "template": "bracket"}).json()
    did = d["id"]
    assert d["ok"] and [f["status"] for f in d["features"]] == ["ok"] * 8
    v0 = d["bodies"][0]["volume"]

    mesh = client.get(f"/api/cad/documents/{did}/mesh").json()
    assert mesh["bodies"][0]["triangles"] and any(f["name"] == "plate.end" for f in mesh["bodies"][0]["faces"])
    assert {s["id"] for s in mesh["sketches"]} == {"base_sketch", "hole_point"}

    d = client.patch(f"/api/cad/documents/{did}/features/var1",
                     json={"params": {"name": "length", "value": "100 mm"}}).json()
    assert d["bodies"][0]["volume"] > 1.5 * v0

    d = client.post(f"/api/cad/documents/{did}/sketches", json={"shape": "circle", "radius": 4, "x": 50, "y": 15}).json()
    sk = d["features"][-1]["id"]
    d = client.post(f"/api/cad/documents/{did}/features",
                    json={"type": "extrude", "params": {"profile": sk, "depth": "20 mm", "operation": "add"}}).json()
    assert d["ok"] and len(d["features"]) == 10

    # a feature that fails is reported, the rest of the model stands
    d = client.post(f"/api/cad/documents/{did}/features",
                    json={"type": "fillet", "params": {"edges": {"type": "edge", "parallel": "z"}, "radius": "900 mm"}}).json()
    assert not d["ok"] and d["features"][-1]["status"] == "error" and d["bodies"]
    d = client.post(f"/api/cad/documents/{did}/undo").json()
    assert d["ok"] and len(d["features"]) == 10

    r = client.post(f"/api/cad/documents/{did}/features", json={"type": "no_such_feature", "params": {}})
    assert r.status_code == 400
    assert len(client.get(f"/api/cad/documents/{did}").json()["features"]) == 10


def test_import_export_and_send_to_rcs(client):
    did = client.post("/api/cad/documents", json={"name": "plate", "template": "bracket"}).json()["id"]
    step = client.get(f"/api/cad/documents/{did}/export?format=step")
    assert step.status_code == 200 and step.content.startswith(b"ISO-10303-21")

    other = client.post("/api/cad/documents", json={"name": "imported"}).json()["id"]
    d = client.post(f"/api/cad/documents/{other}/import", files={"file": ("plate.step", step.content)}).json()
    assert d["features"][0]["type"] == "import" and "brep" not in d["features"][0]["params"]
    assert d["bodies"][0]["solid"]
    # editing an import keeps its embedded geometry
    d = client.patch(f"/api/cad/documents/{other}/features/plate", json={"name": "Plate", "params": {}}).json()
    assert d["ok"] and d["bodies"][0]["solid"]

    sent = client.post(f"/api/cad/documents/{did}/send/cem").json()
    assert sent["model"]["n_patches"] > 0
    assert sent["model"]["id"] in [m["id"] for m in client.get("/api/models").json()]


def test_token_protects_every_api(tmp_path):
    c = TestClient(create_app(str(tmp_path), token="s3cret"))
    assert c.get("/").status_code == 200                      # the shell itself asks for the token
    for path in ("/api/cad/documents", "/api/aero/status", "/api/structural/runs", "/api/platform/tools"):
        assert c.get(path).status_code == 401, path
    assert c.get("/pdm/documents").status_code == 404        # unauthenticated hub is not served
    assert c.get("/login?token=wrong", follow_redirects=False).status_code == 401
    r = c.get("/login?token=s3cret", follow_redirects=False)
    assert r.status_code == 307 and "nurbs_cad_token" in r.headers["set-cookie"]
    c.cookies.set("nurbs_cad_token", "s3cret")
    assert c.get("/api/cad/documents").status_code == 200
    assert c.get("/api/structural/runs").status_code == 200
