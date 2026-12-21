"""End-to-end verification of the structural packaging pipeline (stages 2 to 6),
its command line and its HTTP API. One small fuselage is run once per session."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("gmsh")
pytest.importorskip("jax")

from structural_packaging import pipeline, preview
from structural_packaging.fea import calculix as cx
from structural_packaging.schemas import PipelineConfig
from test_normal_frame import frame_config

STAGES = ["pack-cg", "slice", "build-frame", "simulate", "optimize", "fill-voids"]


def full_config() -> PipelineConfig:
    base = frame_config().model_dump(mode="json")
    for s in base["subsystems"]:
        if s["name"] == "tank":
            s["max_expansion"] = 1.3
    base["manufacturing"]["target_mass_reduction"] = 0.5
    return frame_config(
        subsystems=base["subsystems"], manufacturing=base["manufacturing"],
        load_cases=[{"name": "pull", "load_factor": [0, 0, 4],
                     "aero": {"mach": 0.5, "altitude": 2000}}],
        fea={"mesh_size": 0.07, "mesh_size_min": 0.01},
        topopt={"iterations": 30, "workers": 2, "cell_size": 0.012, "beta_max": 4})


@pytest.fixture(scope="session")
def full(tmp_path_factory):
    """The whole pipeline, run once. Returns (cfg, run directory, status, config file)."""
    if cx.ccx_path() is None:
        pytest.skip("CalculiX not installed")
    cfg = full_config()
    root = tmp_path_factory.mktemp("ribforge")
    out = root / cfg.fingerprint()[:16]            # the directory the API uses for this config
    out.mkdir()
    cfg_file = out / "config.json"
    cfg_file.write_text(json.dumps(cfg.model_dump(mode="json")))
    assert PipelineConfig.from_file(cfg_file).fingerprint() == cfg.fingerprint()
    status = pipeline.Run(cfg, out).run("fill-voids")
    return cfg, out, status, cfg_file


def _json(out, name):
    return json.loads((out / name).read_text())


def _read_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    reader.TransferRoots()
    return reader.OneShape()


# ---- the run as a whole ------------------------------------------------------------

def test_every_stage_ran_and_passed(full):
    cfg, out, status, _ = full
    assert status["state"] == "done" and status["ok"]
    assert list(status["stages"]) == STAGES
    assert all(s["state"] == "done" for s in status["stages"].values())
    for name in ("baseline_ribs_spars.step", "optimized_ribs_spars.step",
                 "expanded_systems.step", "slices.json", "preview_before.glb",
                 "preview_after.glb", "preview_before.vtk", "preview_after.vtk"):
        assert (out / name).stat().st_size > 0
    for name in pipeline.REPORTS.values():
        assert _json(out, name).get("config_fingerprint", cfg.fingerprint()) == cfg.fingerprint()


# ---- (a) pre-optimisation CG -------------------------------------------------------

def test_a_pre_optimization_cg_within_tolerance(full):
    cfg, out, _, _ = full
    rep = _json(out, "packing_result.json")
    assert rep["converged"] and rep["checks"]["ok"]
    states = [s for s in rep["states"] if s["constrained"]]
    assert {s["fill"] for s in states} == {0.0, 1.0}          # empty and fuelled
    target, tol = np.array(cfg.cg.cg_target), np.array(cfg.cg.tolerance)
    for s in states:
        assert s["within_tolerance"]
        assert np.all(np.abs(np.array(s["cg"]) - target) <= tol)
    # the built baseline frame (real mass instead of the estimate) still holds the box
    assert _json(out, "packaging_verification.json")["cg"]["ok"]


# ---- (b) no intersection with the baseline STEP -------------------------------------

def test_b_subsystems_do_not_intersect_baseline_step(full):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from structural_packaging.cad import normal_frame as nf
    from structural_packaging.packaging.conformal_packer import PackingResult
    from structural_packaging.packaging.void_filler import _rigid_solid
    from structural_packaging.slicer.cartesian_slice import slice_structure
    cfg, out, _, _ = full
    shape = _read_step(out / "baseline_ribs_spars.step")       # the exported file itself
    assert nf._props(shape)["volume"] == pytest.approx(
        _json(out, "packaging_verification.json")["geometry"]["volume"], rel=1e-6)
    packing = PackingResult.load(out)
    plan = slice_structure(cfg, packing)
    P = nf._surface_points(shape, 0.01)
    assert len(P) > 10000
    rigid = 0
    for sub in packing.report["subsystems"]:
        ko = next(k for k in plan.keepouts if k.name == sub["name"])
        # no point of the frame surface lies inside the body
        assert ko.distance(P).min() > -0.5 * plan.resolution, sub["name"]
        if sub["fit"] == "rigid":
            env = _rigid_solid(cfg.subsystem(sub["name"]).envelope, sub["position"])
            assert nf._props(env)["volume"] == pytest.approx(sub["volume"], rel=1e-3)
            common = BRepAlgoAPI_Common(shape, env)
            common.Build()
            assert common.IsDone()
            assert nf._props(common.Shape())["volume"] <= 1e-9, sub["name"]
            rigid += 1
    assert rigid == 3
    rep = _json(out, "intersections.json")
    assert rep["ok"] and len(rep["subsystems"]) == 5
    assert not any(s["intersects"] for s in rep["subsystems"])


def test_b_intersection_check_detects_an_overlap(full):
    """The check is not vacuous: a subsystem moved onto a rib is reported."""
    from structural_packaging.packaging.conformal_packer import PackingResult
    from structural_packaging.slicer.cartesian_slice import slice_structure
    cfg, out, _, _ = full
    packing = PackingResult.load(out)
    plan = slice_structure(cfg, packing)
    shape = _read_step(out / "baseline_ribs_spars.step")
    box = next(s for s in packing.report["subsystems"] if s["name"] == "box")
    rib = next(p for p in plan.plates if p.family == "rib" and p.pieces
               and abs(p.station - box["position"][0]) > 0.2)
    old = list(box["position"])
    try:
        box["position"] = [rib.station, 0.0, 0.0]
        rep = pipeline.intersection_report(cfg, packing, plan, shape)
    finally:
        box["position"] = old
    hit = next(s for s in rep["subsystems"] if s["subsystem"] == "box")
    assert hit["intersects"] and hit["common_volume"] > 1e-6 and not rep["ok"]


# ---- (c) mass reduction and stress of the optimised frame ---------------------------

def test_c_web_mass_reduction_at_least_40_percent(full):
    from structural_packaging.cad import normal_frame as nf
    cfg, out, _, _ = full
    rep = _json(out, "optimized_frame.json")
    assert rep["ok"] and rep["geometry"]["watertight"] and rep["build123d"]["valid"]
    assert rep["web_mass_reduction"] >= 0.40
    assert rep["web_mass"] == pytest.approx(
        rep["baseline_web_mass"] * (1 - rep["web_mass_reduction"]))
    # the exported STEP files give the same removal (the mounts are in both)
    rho = cfg.material.density
    v0 = nf._props(_read_step(out / "baseline_ribs_spars.step"))["volume"]
    v1 = nf._props(_read_step(out / "optimized_ribs_spars.step"))["volume"]
    assert rho * (v0 - v1) == pytest.approx(rep["baseline_web_mass"] - rep["web_mass"], rel=0.02)
    assert rho * (v0 - v1) >= 0.40 * rep["baseline_web_mass"]


def test_c_optimized_frame_stress_below_allowable(full):
    cfg, out, _, _ = full
    ver = _json(out, "optimized_verification.json")
    sy = cfg.material.yield_strength
    need = cfg.manufacturing.min_yield_safety_factor
    assert ver["ok"] and ver["yield_strength"] == sy
    assert ver["peak_von_mises"] < sy and ver["peak_below_yield"]
    assert ver["min_safety_factor"] >= need
    assert {c["name"] for c in ver["cases"]} == {"pull__full", "pull__empty"}
    for c in ver["cases"]:
        assert c["web_von_mises_max"] < c["allowable"] == pytest.approx(sy / need)
    # the re-check is a real solve of the pocketed frame under all subsystem loads
    fea = _json(out / "verify", "fea_summary.json")
    base = _json(out, "fea_summary.json")
    assert fea["mesh"]["structure_mass"]["webs"] < 0.65 * base["mesh"]["structure_mass"]["webs"]
    names = {s.name for s in cfg.subsystems}
    for case in fea["cases"]:
        loads = {l["name"]: l for l in case["subsystem_loads"]}
        if case["fill"] == 1.0:
            assert names <= set(loads)             # every placed subsystem carries its inertia
        for n in names & set(loads):
            if loads[n]["mass"] > 0:
                assert abs(loads[n]["force"][2]) == pytest.approx(
                    loads[n]["mass"] * 4 * 9.80665, rel=1e-6)
        total = np.array(case["applied_resultant"]) + np.array(case["structure_inertial_force"])
        assert np.allclose(total + np.array(case["root_reaction"]), 0, atol=1e-6 * 1e4)
    full_case = next(c for c in fea["cases"] if c["fill"] == 1.0)
    empty_case = next(c for c in fea["cases"] if c["fill"] == 0.0)
    assert full_case["all_up_mass"] > empty_case["all_up_mass"]
    # removing material made the frame softer, as it must
    assert ver["max_displacement"] > ver["baseline"]["max_displacement"]


# ---- (d) void filling ----------------------------------------------------------------

def test_d_void_filling_gains_volume_and_keeps_cg_and_clearances(full):
    cfg, out, _, _ = full
    rep = _json(out, "void_fill_report.json")
    assert rep["ok"] and rep["expanded_subsystems"] == ["tank"]
    assert rep["volume_after"] > 1.05 * rep["volume_before"]
    target, tol = np.array(cfg.cg.cg_target), np.array(cfg.cg.tolerance)
    assert rep["cg"]["ok"] and rep["cg"]["worst_fraction_of_tolerance"] <= 1.0
    assert {s["fill"] for s in rep["cg"]["states"]} >= {0.0, 1.0}
    for s in rep["cg"]["states"]:
        if s.get("constrained", True):
            assert np.all(np.abs(np.array(s["cg"]) - target) <= tol)
    for s in rep["subsystems"]:
        assert s["ok"]
        assert s["volume_after"] <= s["max_expansion"] * s["volume_before"] * (1 + 1e-9)
        assert s["min_gap_to_structure"] >= s["clearance"] - s["voxel"]
        assert s["max_outside_wall_offset"] <= 1e-9
    assert rep["step"]["watertight"] and rep["step"]["valid"]
    assert rep["step"]["solids"] >= len(cfg.subsystems)


def test_d_expanded_tank_clear_of_optimized_step(full):
    """Independent of the stage's own bookkeeping: distance between the two exports."""
    from scipy.spatial import cKDTree
    from structural_packaging.cad import normal_frame as nf
    cfg, out, _, _ = full
    rep = _json(out, "void_fill_report.json")
    V, F = preview.read_stl(out / rep["files"]["meshes"]["tank"])
    P = nf._surface_points(_read_step(out / "optimized_ribs_spars.step"), 0.008)
    d, _ = cKDTree(V).query(P)
    item = rep["subsystems"][0]
    # both surfaces are sampled, so allow one sample spacing
    assert d.min() >= item["clearance"] - item["voxel"] - 0.008


# ---- slices and previews --------------------------------------------------------------

def test_slices_json(full):
    cfg, out, _, _ = full
    d = _json(out, "slices.json")
    assert d["format"] == "nurbs-cad.slices" and d["ribs"] == 13 and d["spars"] == 3
    planes = {p["family"]: p["plane"] for p in d["plates"]}
    assert planes == {"rib": "YZ", "spar": "XZ"}
    for p in d["plates"]:
        for pc in p["pieces"]:
            o = np.array(pc["outer"])
            assert o.ndim == 2 and o.shape[1] == 2 and len(o) >= 3
            x, y = o[:, 0], o[:, 1]
            shoelace = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            holes = sum(0.5 * abs(np.dot(h[:, 0], np.roll(h[:, 1], -1))
                                  - np.dot(h[:, 1], np.roll(h[:, 0], -1)))
                        for h in map(np.array, pc["holes"]))
            assert shoelace - holes == pytest.approx(pc["area"], rel=1e-3)


def test_previews(full, tmp_path):
    cfg, out, _, _ = full
    names = {s.name for s in cfg.subsystems}
    counts = {}
    for which in ("before", "after"):
        doc = preview.read_glb(out / f"preview_{which}.glb")
        assert doc["asset"]["version"] == "2.0"
        assert {m["name"] for m in doc["meshes"]} == names | {"ribs_spars"}
        counts[which] = doc["accessors"][1]["count"]
        raw = (out / f"preview_{which}.vtk").read_bytes()
        assert raw.startswith(b"# vtk DataFile Version 3.0") and b"DATASET POLYDATA" in raw[:200]
    assert counts["after"] > counts["before"]                  # the pockets add triangles
    # writer round trip on a tetrahedron
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    F = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    preview.write_glb(tmp_path / "t.glb", [{"name": "tet", "V": V, "F": F}])
    doc = preview.read_glb(tmp_path / "t.glb")
    assert doc["accessors"][0]["count"] == 4 and doc["accessors"][1]["count"] == 12
    assert doc["accessors"][0]["max"] == [1.0, 1.0, 1.0]
    preview.write_vtk(tmp_path / "t.vtk", [{"name": "tet", "V": V, "F": F}])
    raw = (tmp_path / "t.vtk").read_bytes()
    k = raw.index(b"POINTS 4 float\n") + len(b"POINTS 4 float\n")
    assert np.allclose(np.frombuffer(raw[k:k + 48], ">f4").reshape(4, 3), V)
    k = raw.index(b"POLYGONS 4 16\n") + len(b"POLYGONS 4 16\n")
    assert np.array_equal(np.frombuffer(raw[k:k + 64], ">i4").reshape(4, 4)[:, 1:], F)


# ---- command line -----------------------------------------------------------------------

def test_cli_commands(full):
    from typer.testing import CliRunner
    from structural_packaging.cli import app
    cfg, out, _, cfg_file = full
    runner = CliRunner()
    helptext = runner.invoke(app, ["--help"]).output
    for cmd in ("pack-cg", "slice", "build-frame", "simulate", "optimize", "fill-voids",
                "run-all"):
        assert cmd in helptext
        t = time.time()
        res = runner.invoke(app, [cmd, str(cfg_file), "--out", str(out), "--quiet"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["ok"] and data["id"] == out.name
        assert data["stage"] == ("fill-voids" if cmd == "run-all" else cmd)
        assert time.time() - t < 30                            # stored outputs are reused
    assert data["summary"]["volume_after"] > data["summary"]["volume_before"]


def test_cli_rejects_bad_config(tmp_path):
    from typer.testing import CliRunner
    from structural_packaging.cli import app
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x"}))
    res = CliRunner().invoke(app, ["pack-cg", str(bad), "--out", str(tmp_path / "o")])
    assert res.exit_code == 2
    assert CliRunner().invoke(app, ["slice", str(tmp_path / "missing.json")]).exit_code == 2


# ---- HTTP API -----------------------------------------------------------------------------

def test_api_endpoints(full):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from structural_packaging.api import create_app
    cfg, out, _, _ = full
    base = "/api/structural/runs"
    with TestClient(create_app(out.parent)) as client:
        r = client.post(base, json={"config": cfg.model_dump(mode="json")})
        assert r.status_code == 202
        run_id = r.json()["id"]
        assert run_id == out.name == cfg.fingerprint()[:16]
        for _ in range(240):
            st = client.get(f"{base}/{run_id}").json()
            if st["state"] in ("done", "failed", "interrupted"):
                break
            time.sleep(0.5)
        assert st["state"] == "done" and st["ok"], st
        assert list(st["stages"]) == STAGES
        assert set(st["files"]["step"]) == set(pipeline.STEP_FILES)
        assert [r["id"] for r in client.get(base).json()["runs"]] == [run_id]

        sl = client.get(f"{base}/{run_id}/slices").json()
        assert sl["ribs"] == 13 and len(sl["plates"]) >= 16
        ribs = client.get(f"{base}/{run_id}/slices", params={"family": "rib"}).json()
        assert {p["family"] for p in ribs["plates"]} == {"rib"}
        one = client.get(f"{base}/{run_id}/slices", params={"plate": sl["plates"][0]["id"]})
        assert len(one.json()["plates"]) == 1
        assert client.get(f"{base}/{run_id}/slices", params={"plate": "nope"}).status_code == 404

        cg = client.get(f"{base}/{run_id}/cg").json()
        assert cg["cg_target"] == list(cfg.cg.cg_target)
        assert cg["pre_optimization"]["converged"]
        assert cg["baseline_frame"]["ok"] and cg["post_void_fill"]["ok"]
        ver = client.get(f"{base}/{run_id}/reports/verification").json()
        assert ver["ok"] and ver["peak_below_yield"]
        assert client.get(f"{base}/{run_id}/reports/secrets").status_code == 404

        for which in ("before", "after"):
            g = client.get(f"{base}/{run_id}/preview/{which}.glb")
            assert g.status_code == 200 and g.content[:4] == b"glTF"
            assert g.headers["content-type"] == "model/gltf-binary"
            v = client.get(f"{base}/{run_id}/preview/{which}.vtk")
            assert v.status_code == 200 and v.content.startswith(b"# vtk DataFile")
        assert client.get(f"{base}/{run_id}/preview/later.glb").status_code == 422

        cases = client.get(f"{base}/{run_id}/fea").json()
        assert cases["baseline"] == cases["optimized"] == ["pull__empty", "pull__full"]
        vtu = client.get(f"{base}/{run_id}/fea/pull__full.vtu", params={"optimized": True})
        assert vtu.status_code == 200 and b"VTKFile" in vtu.content[:200]
        assert client.get(f"{base}/{run_id}/fea/nope.vtu").status_code == 409

        g = client.get(f"{base}/{run_id}/fea/pull__full.glb", params={"optimized": True})
        assert g.status_code == 200 and g.content[:4] == b"glTF"
        doc = preview.read_glb(out / "verify" / "stress_pull__full.glb")
        assert {m["name"] for m in doc["meshes"]} == {"skin", "ribs_spars"}
        assert "COLOR_0" in doc["meshes"][0]["primitives"][0]["attributes"]
        assert 0 < doc["asset"]["extras"]["max"] <= doc["asset"]["extras"]["peak"]
        assert client.get(f"{base}/{run_id}/fea/nope.glb").status_code == 404
        assert client.get(f"{base}/{run_id}/config").json()["name"] == cfg.name
        assert "log" in client.get(f"{base}/{run_id}/log").json()
        assert client.get("/api/structural/example").json()["name"] == "uav_demo"
        page = client.get("/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert "Structural packaging" in page.text and "/api/structural" in page.text

        for name, fname in pipeline.STEP_FILES.items():
            s = client.get(f"{base}/{run_id}/step/{name}.step")
            assert s.status_code == 200 and s.content.startswith(b"ISO-10303-21")
            assert len(s.content) == (out / fname).stat().st_size
        assert client.get(f"{base}/{run_id}/step/config.step").status_code == 404
        assert client.get(f"{base}/0123456789abcdef").status_code == 404
        assert client.get(f"{base}/..%2F..%2Fetc/slices").status_code == 404
        assert client.post(base, json={"config": {"name": "x"}}).status_code == 422
