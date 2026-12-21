"""Spec section 5: pipeline endpoints (aero_structural/api/aero_router.py) and verification.

Everything here runs without OpenFOAM or CalculiX: the aerodynamic step uses the analytical
panel fallback and the structural step the built-in shell solver.
"""
import json
import math
import os
import re

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from aero_structural import FlightCondition, SurfaceLoad, load_geometry  # noqa: E402
from aero_structural.fsi_stress import AirframeStructure, FSIStress  # noqa: E402
from aero_structural.openfoam_runner import generate_case  # noqa: E402
from aero_structural.samples import load_sample, naca4  # noqa: E402
from aero_structural.schemas import flight_preset  # noqa: E402
from aero_structural.structure import mesh_shell  # noqa: E402


@pytest.fixture(scope="module")
def uav():
    return load_sample("uav")


def _read(case, rel):
    with open(os.path.join(case, rel)) as f:
        return f.read()


def _vec(text, key):
    m = re.search(rf"{re.escape(key)}\s+(?:uniform\s+)?\(([^)]*)\)", text)
    return np.array(m.group(1).split(), float)


def _num(text, key):
    return float(re.search(rf"{re.escape(key)}\s+(?:uniform\s+)?([-+0-9.eE]+)", text).group(1))


# ----------------------------------------------------------------------------------------------
# OpenFOAM dictionary generation
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("preset,app", [("high_aoa_landing", "simpleFoam"), ("subsonic_cruise", "rhoSimpleFoam"),
                                        ("supersonic_mach3_dash", "sonicFoam")])
def test_openfoam_dictionaries_for_presets(uav, tmp_path, preset, app):
    spec = flight_preset(preset)
    cond = spec.condition()
    case = str(tmp_path / preset)
    meta = generate_case(case, uav, spec)
    compressible = app != "simpleFoam"
    assert meta["solver"] == app == spec.application and meta["compressible"] is compressible
    patches = ["fuselage", "wing", "taileron", "fin"]
    wall = '"(fuselage|wing|taileron|fin)"'

    # blockMeshDict: one hex block, 10 body sizes upstream and to the sides, 20 downstream
    bm = _read(case, "system/blockMeshDict")
    verts = np.array(re.findall(r"\(([-0-9.eE+]+) ([-0-9.eE+]+) ([-0-9.eE+]+)\)", bm.split("vertices")[1].split(");")[0]),
                     float)
    assert verts.shape == (8, 3)
    lo, hi = uav.bbox
    size = float((hi - lo).max())
    assert lo[0] - verts[:, 0].min() == pytest.approx(10 * size, rel=1e-6)          # upstream
    assert verts[:, 0].max() - hi[0] >= 20 * size * (1 - 1e-9)                      # downstream
    assert verts[:, 0].max() - verts[:, 0].min() == pytest.approx(31 * size, rel=1e-6)
    for ax in (1, 2):                                                               # radial
        assert hi[ax] - verts[:, ax].min() >= 10 * size * (1 - 1e-9)
        assert verts[:, ax].max() - lo[ax] >= 10 * size * (1 - 1e-9)
    cells = [int(v) for v in re.search(r"hex \(0 1 2 3 4 5 6 7\) \((\d+) (\d+) (\d+)\)", bm).groups()]
    assert cells == meta["domain"]["cells"] and all(c >= 8 for c in cells)
    assert "farfield" in bm and "type patch" in bm

    # snappyHexMeshDict: three stages, one region per tagged patch, feature edges, prism layers
    sh = _read(case, "system/snappyHexMeshDict")
    for key in ("castellatedMesh true", "snap            true", "addLayers       true", "type triSurfaceMesh",
                'file "airframe.eMesh"', "expansionRatio"):
        assert key in sh, key
    for p in patches:
        assert f"{p} {{ name {p}; }}" in sh
    assert int(re.search(r"nSurfaceLayers (\d+)", sh).group(1)) == meta["layers"]["layers"] >= 1
    loc = _vec(sh, "locationInMesh")
    assert np.all(loc > verts.min(0)) and np.all(loc < verts.max(0))
    assert np.any(loc < lo) or np.any(loc > hi)                           # in the fluid, not inside the body
    assert "airframe.stl" in _read(case, "system/surfaceFeatureExtractDict")
    stl = _read(case, "constant/triSurface/airframe.stl")
    assert [ln.split()[1] for ln in stl.splitlines() if ln.startswith("solid")] == patches

    # controlDict: application, forceCoeffs on the wind axes with the reference values, yPlus
    cd = _read(case, "system/controlDict")
    assert re.search(rf"application\s+{app};", cd)
    for fo in ("type forceCoeffs;", "type forces;", "type yPlus;", "type wallShearStress;", "type surfaces;"):
        assert fo in cd, fo
    a = math.radians(spec.flight.alpha)
    assert _vec(cd, "dragDir") == pytest.approx([math.cos(a), 0.0, math.sin(a)], abs=1e-6)
    assert _vec(cd, "liftDir") == pytest.approx([-math.sin(a), 0.0, math.cos(a)], abs=1e-6)
    assert _num(cd, "magUInf") == pytest.approx(cond.velocity, rel=1e-6)
    assert _num(cd, "rhoInf") == pytest.approx(cond.rho, rel=1e-6)
    assert _num(cd, "Aref") == pytest.approx(meta["reference"]["area"], rel=1e-6)
    assert _num(cd, "lRef") == pytest.approx(meta["reference"]["length"], rel=1e-6)
    assert "patches (fuselage wing taileron fin);" in cd
    if compressible:
        assert _num(cd, "pRef") == pytest.approx(cond.p, rel=1e-6)        # gauge forces on open patch sets

    # boundary conditions
    u = _read(case, "0/U")
    assert _vec(u, "internalField") == pytest.approx(cond.u_inf, rel=1e-6, abs=1e-9)
    assert "type freestreamVelocity" in u and f"{wall} {{ type noSlip; }}" in u
    p = _read(case, "0/p")
    assert "type freestreamPressure" in p and f"{wall} {{ type zeroGradient; }}" in p
    assert _num(p, "internalField") == pytest.approx(cond.p if compressible else 0.0, rel=1e-6)
    assert "kqRWallFunction" in _read(case, "0/k") and "omegaWallFunction" in _read(case, "0/omega")
    assert _num(_read(case, "0/omega"), "internalField") == pytest.approx(cond.omega_inf, rel=1e-6)
    assert "WallFunction" in _read(case, "0/nut")
    assert "RASModel kOmegaSST" in _read(case, "constant/turbulenceProperties")
    fs = _read(case, "system/fvSchemes")
    if compressible:
        assert _num(_read(case, "0/T"), "internalField") == pytest.approx(cond.T, rel=1e-6)
        assert "alphatWallFunction" in _read(case, "0/alphat")
        th = _read(case, "constant/thermophysicalProperties")
        assert "transport sutherland" in th and "equationOfState perfectGas" in th and "Ts 110.4" in th
    else:
        assert not os.path.exists(os.path.join(case, "0/T"))
        assert "nu" in _read(case, "constant/transportProperties")
    if app == "sonicFoam":
        assert "supersonic true" in p and "vanLeer" in fs and "default Euler" in fs
        assert meta["transient"] and _num(cd, "deltaT") < 1e-4 and _num(cd, "endTime") == pytest.approx(meta["end_time"], rel=1e-4)
    else:
        assert "linearUpwind" in fs and "steadyState" in fs and not meta["transient"]
    fv = _read(case, "system/fvSolution")
    assert ("PIMPLE" in fv) if app == "sonicFoam" else ("SIMPLE" in fv)


# ----------------------------------------------------------------------------------------------
# FSI benchmark: rectangular NACA 0012 wing
# ----------------------------------------------------------------------------------------------
def _naca0012_wing(chord=0.30, span=1.5):
    pts = np.asarray(naca4("0012", 61, chord=chord * 1000.0))
    wing = cq.Workplane("XZ").spline([tuple(p) for p in pts], periodic=False).close().extrude(-span * 1000.0)
    return load_geometry(wing, forward=(-1, 0, 0), deflection=0.02)


def test_naca0012_wing_force_conservation_and_beam_deflection():
    """Cantilever thin-walled NACA 0012 wing with ribs under a pressure + shear field given on a finer,
    non-matching surface mesh: the transferred force is conserved and the tip deflection follows
    Euler-Bernoulli beam theory with the thin-wall section inertia."""
    c, L, t, E, p0, tau0 = 0.30, 1.5, 0.001, 70e9, 800.0, 15.0
    geom = _naca0012_wing(c, L)
    assert geom.is_closed() and geom.bbox[1][1] == pytest.approx(L, abs=1e-6)

    # the "CFD" wall: 7 mm triangles, pressure on the lower surface only, uniform shear along x
    sn, st, _ = mesh_shell(geom, 0.007)
    v = sn[st]
    area_vec = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    cen = v.mean(1)
    if (area_vec * (cen - cen.mean(0))).sum() < 0:
        area_vec = -area_vec                                              # outward
    area = np.linalg.norm(area_vec, axis=1)
    p = np.where(area_vec[:, 2] < 0, p0, 0.0)
    load = SurfaceLoad(cen, -area_vec, p, np.tile([tau0, 0.0, 0.0], (len(cen), 1)))
    lift, drag = p0 * c * L, tau0 * area.sum()                            # closed form: projected and wetted area
    assert load.resultant()["force"][2] == pytest.approx(lift, rel=2e-3)
    assert load.resultant()["force"][0] == pytest.approx(drag, rel=2e-3)

    structure = AirframeStructure(geom)
    for k in range(9):
        structure.add_rib(L * (k + 1) / 10.0, 0.001)
    fsi = FSIStress(geom, structure, {"E": E, "nu": 0.3, "yield_strength": 300e6, "rho": 2700.0}, t,
                    mesh_size=0.014, backend="internal")
    assert len(fsi.members) == 9 and fsi.tie_info["tied_nodes"] > 200 and not fsi.warnings
    fsi.fix_root(("y", 0.0))
    cons = fsi.apply_cfd(load)
    # force conservation: raw interpolation within 1 %, applied loads exact, moment too
    assert cons["ok"] and cons["raw_within_limit"] and cons["raw_error"] < 0.01
    assert cons["applied_error"] < 1e-9 and cons["applied_moment_error"] < 1e-9
    assert cons["mapped_force_raw"][2] == pytest.approx(lift, rel=0.01)
    assert cons["applied_force"][2] == pytest.approx(lift, rel=2e-3)
    assert cons["applied_force"][0] == pytest.approx(drag, rel=2e-3) and cons["loaded_fraction"] > 0.99
    res = fsi.solve()
    s = res.summary
    assert s["reaction_force"][2] == pytest.approx(-cons["applied_force"][2], rel=1e-6)

    # beam theory: w_tip = q L^4 / (8 E I) + shear, I = t * integral(z^2 ds) of the section contour
    sec = np.asarray(naca4("0012", 2001, chord=c))
    ds = np.linalg.norm(np.diff(sec, axis=0), axis=1)
    zm = 0.5 * (sec[1:, 1] + sec[:-1, 1])
    inertia = t * (zm ** 2 * ds).sum()
    shear_area = t * np.abs(np.diff(sec[:, 1])).sum()
    q = lift / L
    beam = q * L ** 4 / (8 * E * inertia) + q * L ** 2 / (2 * E / 2.6 * shear_area)
    tip = s["tip_deflection"]["right"]
    assert tip["dz"] == pytest.approx(beam, rel=0.06)
    assert abs(tip["dy"]) < 0.05 * tip["dz"]
    root_stress = q * L ** 2 / 2 * sec[:, 1].max() / inertia
    assert s["groups"]["skin"]["von_mises_p999"] == pytest.approx(root_stress, rel=0.35)
    assert s["safety_factor"] == pytest.approx(300e6 / s["peak_von_mises"], rel=1e-9)


# ----------------------------------------------------------------------------------------------
# router: run -> status -> results, with the analytical fallback
# ----------------------------------------------------------------------------------------------
@pytest.fixture()
def client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from aero_structural import api
    from aero_structural.api import aero_router
    from aero_structural.openfoam import OpenFOAMRunner
    monkeypatch.setattr(api, "DATA", str(tmp_path))
    # a machine without OpenFOAM: "auto" must fall back to the analytical solver
    monkeypatch.setattr(aero_router, "OpenFOAMRunner", lambda: OpenFOAMRunner(mode="none"))
    return TestClient(api.create_app())


def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        ev = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append((ev.get("event"), json.loads(ev["data"])))
    return out


def test_run_status_results_pipeline_with_fallback(client):
    g = client.post("/api/aero/geometry/sample/uav").json()
    spec = client.get("/api/aero/presets").json()["high_aoa_landing"]
    body = {"geometry_id": g["id"], "spec": spec,
            "fsi": {"thickness_mm": 1.2, "mesh_size_mm": 40, "backend": "internal", "load_factor": 1.5,
                    "custom_material": {"E": 71.7e9, "nu": 0.33, "yield_strength": 503e6, "rho": 2810},
                    "wing_box": {"patch": "wing", "ribs": 3, "spars": [0.3]}}}
    assert client.post("/api/aero/run", json={**body, "engine": "openfoam"}).status_code == 503
    r = client.post("/api/aero/run", json=body)
    assert r.status_code == 200
    jid = r.json()["job_id"]
    assert client.get("/api/aero/status/nope").status_code == 404

    # event stream: runs to the end, carries the coefficients of the (one-step) fallback solution
    ev = _events(client.get(f"/api/aero/status/{jid}", headers={"accept": "text/event-stream"}).text)
    assert ev[-1] == ("end", {"state": "done", "error": None})
    stages = [d["stage"] for e, d in ev if e == "progress"]
    assert "stress" in stages and any(e == "residual" and {"Cd", "Cl", "iter"} <= set(d) for e, d in ev)
    assert _events(client.get(f"/api/aero/status/{jid}?stream=true").text)[-1][0] == "end"

    st = client.get(f"/api/aero/status/{jid}").json()
    assert st["state"] == "done" and st["progress"] == 1.0 and st["results"] == f"/api/aero/results/{jid}"
    assert st["iterations"] >= 1 and len(st["history"]["CD"]) == st["iterations"] == len(st["history"]["CL"])
    assert st["history"]["CD"][-1] > 0 and st["latest"]["Cd"] == st["history"]["CD"][-1]
    assert client.get(f"/api/aero/status/{jid}?since={st['next']}").json()["history"]["iter"] == []

    res = client.get(f"/api/aero/results/{jid}").json()
    assert res["fallback"] is True and res["solver"] == "panel"
    bd = res["drag_breakdown"]
    assert bd["CD"] == pytest.approx(bd["CD_pressure"] + bd["CD_viscous"], rel=1e-6)
    assert {c["name"] for c in bd["components"]} == {"fuselage", "wing", "taileron", "fin"}
    assert res["coefficients"]["CD"] == bd["CD"] and res["forces"]["drag"] == pytest.approx(bd["drag"])
    s = res["stress"]
    assert s["peak_von_mises"] > 0 and s["safety_factor"] == pytest.approx(503e6 / s["peak_von_mises"], rel=1e-9)
    assert s["force_conservation"]["ok"] and s["force_conservation"]["applied_error"] < 0.01
    assert set(s["groups"]) == {"skin", "ribs", "spars"} and set(s["tip_deflection"]) == {"right", "left"}
    ov = res["overlays"]
    assert {"cp", "mach", "von_mises", "displacement", "safety_factor", "deformed", "cf"} <= set(ov)
    assert ov["cp"]["mesh"] == "display" and ov["von_mises"]["unit"] == "MPa" and ov["von_mises"]["max"] > 0
    for name in ("cp", "mach", "von_mises", "displacement", "deformed"):
        assert client.get(ov[name]["glb"]).content[:4] == b"glTF", name
    assert set(res["fields_json"]) == {"aero", "display", "stress"}
    stress_doc = client.get(res["fields_json"]["stress"]).json()
    assert {"von_mises", "safety_factor"} <= set(stress_doc["fields"]) and "displacement_vectors" in stress_doc
    assert "cp" in client.get(res["fields_json"]["display"]).json()["fields"]
    assert "von_mises" in client.get(f"/api/aero/jobs/{jid}/surface?mesh=structure").json()["fields"]
    assert "cp" in client.get(f"/api/aero/jobs/{jid}/surface").json()["fields"]


def test_run_defaults_and_errors(client):
    g = client.post("/api/aero/geometry/sample/body").json()
    spec = {"flight": {"mach": 0.25, "altitude": 1000}, "mesh": {"preset": "draft"}}
    # aerodynamics only
    jid = client.post("/api/aero/run", json={"geometry_id": g["id"], "spec": spec, "fsi": None}).json()["job_id"]
    client.get(f"/api/aero/status/{jid}?stream=true")
    res = client.get(f"/api/aero/results/{jid}").json()
    assert res["stress"] is None and "von_mises" not in res["overlays"] and "cp" in res["overlays"]
    # fsi omitted: structural step with the defaults
    jid = client.post("/api/aero/run", json={"geometry_id": g["id"], "spec": spec}).json()["job_id"]
    client.get(f"/api/aero/status/{jid}?stream=true")
    res = client.get(f"/api/aero/results/{jid}").json()
    assert res["stress"]["safety_factor"] > 0 and res["stress"]["summary"]["material"]["name"] == "AL7075-T6"
    # errors
    assert client.post("/api/aero/run", json={"geometry_id": "nope", "spec": spec}).status_code == 404
    bad = {"geometry_id": g["id"], "spec": spec, "fsi": {"wing_box": {"patch": "wing"}}}
    assert client.post("/api/aero/run", json=bad).status_code == 422
    assert client.post("/api/aero/run", json={"geometry_id": g["id"], "spec": {"flight": {"mach": 7}}}).status_code == 422
    assert client.get("/api/aero/results/nope").status_code == 404


def test_async_runner_mock_fallback(uav, tmp_path):
    """openfoam_runner without an OpenFOAM installation: same event protocol from the analytical solver."""
    import asyncio
    from aero_structural import openfoam_runner as ofr
    from aero_structural.openfoam import OpenFOAMRunner
    case = str(tmp_path / "case")
    ofr.generate_case(case, uav, "subsonic_cruise")
    absent = OpenFOAMRunner(mode="none")
    with pytest.raises(ofr.OpenFOAMNotFound):
        ofr.OpenFOAMRun(case, absent).start()
    events = []
    result = asyncio.run(ofr.run_case(case, events.append, absent, geometry=uav))
    kinds = [e["type"] for e in events]
    assert kinds == ["stage", "iteration", "done"] and events[-1]["result"] is result
    it = events[1]
    assert it["iter"] == 1 and it["Cd"] == result["Cd"] > 0 and {"Cl", "Cm"} <= set(it)
    assert result["fallback"] is True and result["solver"] == "panel" and result["Cd_viscous"] > 0
