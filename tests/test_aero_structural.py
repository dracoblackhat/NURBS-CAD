"""aero_structural: geometry and patches, case generation, panel fallback, shell FE,
load mapping, CalculiX backend, export, API.  The OpenFOAM and CalculiX tests are
skipped when the programs are not installed."""
import json
import math
import os
import struct

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from aero_structural import (AeroStructuralStudy, CaseSettings, FlightCondition, StressStudy, SurfaceLoad,
                             load_geometry, write_case)
from aero_structural import atmosphere, export
from aero_structural.fem import calculix
from aero_structural.fem.shell import ShellModel
from aero_structural.loads import map_to_shell
from aero_structural.openfoam import OpenFOAMRunner, find_openfoam
from aero_structural.openfoam.case import plan_layers, _split_procs
from aero_structural.openfoam.runner import LogStream
from aero_structural.panel import panel_solve
from aero_structural.samples import load_sample

HAVE_OPENFOAM = find_openfoam()["mode"] in ("native", "bashrc") and not os.environ.get("AERO_SKIP_OPENFOAM")
HAVE_CCX = calculix.find_ccx() is not None
E, NU = 70e9, 0.3


@pytest.fixture(scope="module")
def sphere():
    return load_geometry(cq.Workplane().sphere(500))


@pytest.fixture(scope="module")
def uav():
    return load_sample("uav")


@pytest.fixture(scope="module")
def body():
    return load_sample("body")


def grid(L, W, nx, ny):
    xs, ys = np.meshgrid(np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1), indexing="ij")
    nodes = np.stack([xs.ravel(), ys.ravel(), 0 * xs.ravel()], 1)
    idx = lambda i, j: i * (ny + 1) + j
    tris = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [[a, b, c], [a, c, d]] if (i + j) % 2 else [[a, b, d], [b, c, d]]
    return nodes, np.array(tris)


# ---------------------------------------------------------------- conditions
def test_isa_and_condition():
    t, p, rho = atmosphere.isa(0.0)
    assert (t, p) == (288.15, 101325.0) and rho == pytest.approx(1.225, rel=1e-3)
    t, p, rho = atmosphere.isa(11000.0)
    assert t == pytest.approx(216.65) and p == pytest.approx(22632, rel=2e-3)
    c = FlightCondition(mach=0.5, altitude=3000, alpha=5.0, beta=3.0)
    assert c.velocity == pytest.approx(0.5 * c.a)
    assert c.drag_dir @ c.lift_dir == pytest.approx(0.0, abs=1e-12)
    assert c.drag_dir[2] > 0 and c.drag_dir[1] < 0          # nose up, wind from starboard
    assert np.linalg.norm(c.side_dir) == pytest.approx(1.0)
    assert c.first_cell_height(1.0, 100) == pytest.approx(2 * c.first_cell_height(1.0, 50))


# ---------------------------------------------------------------- geometry
def test_sphere_measures(sphere):
    s = sphere.summary()
    assert s["closed"]
    assert s["frontal_area"] == pytest.approx(math.pi * 0.25, rel=5e-3)
    assert s["wetted_area"] == pytest.approx(math.pi, rel=2e-3)
    assert s["volume"] == pytest.approx(4 / 3 * math.pi * 0.125, rel=3e-3)


def test_orientation_and_units():
    box = cq.Workplane().box(2.0, 0.2, 0.1)                 # metres, nose along +x in the file
    g = load_geometry(box, unit="m", forward=(1, 0, 0), up=(0, 0, 1))
    lo, hi = g.bbox
    assert hi - lo == pytest.approx([2.0, 0.2, 0.1], abs=1e-9)
    g2 = load_geometry(box, unit="in", forward=(0, 1, 0), up=(0, 0, 1))
    assert g2.length == pytest.approx(0.2 * 0.0254)


def test_part_tagging_and_patch_round_trip(uav, tmp_path):
    areas = uav.patch_areas()
    assert set(areas) == {"fuselage", "wing", "taileron", "fin"}
    assert areas["wing"] > areas["taileron"] > areas["fin"]
    man = uav.write_patches(str(tmp_path / "patches"))
    doc = json.load(open(man))
    assert doc["format"] == "aero_structural.patches" and doc["unit"] == "m"
    assert {p["name"] for p in doc["patches"]} == set(areas)
    back = load_geometry(str(tmp_path / "patches"))
    assert back.patch_names == uav.patch_names and back.is_closed()
    assert back.wetted_area == pytest.approx(uav.wetted_area, rel=1e-9)
    assert back.patch_areas()["wing"] == pytest.approx(areas["wing"], rel=1e-9)
    assert back.shape is None


def test_tag_by_box_and_flow_patch(body):
    g = load_sample("body")
    hi = g.bbox[1]
    n = g.tag("nozzle", box=((hi[0] - 1e-6, -1, -1), (hi[0] + 1e-6, 1, 1)), patch_type="nozzle_exit", mass_flow=0.4)
    assert n > 0 and g.patch_type("nozzle") == "nozzle_exit" and g.patch_type("fuselage") == "wall"
    with pytest.raises(ValueError):
        g.tag("bad name", faces=[0])


# ---------------------------------------------------------------- case generation
def test_case_files_incompressible(uav, tmp_path):
    cond = FlightCondition(velocity=60.0, altitude=1000, alpha=4.0)
    meta = write_case(str(tmp_path), uav, cond, CaseSettings(preset="coarse", symmetry=True, n_procs=4,
                                                             reference_area=0.768))
    assert meta["solver"] == "simpleFoam" and meta["aref_case"] == pytest.approx(0.384)
    for rel in ("system/blockMeshDict", "system/snappyHexMeshDict", "system/controlDict", "system/fvSchemes",
                "system/fvSolution", "system/decomposeParDict", "constant/transportProperties",
                "constant/turbulenceProperties", "constant/triSurface/airframe.stl", "0/U", "0/p", "0/k",
                "0/omega", "0/nut", "Allrun", "case.json"):
        assert (tmp_path / rel).exists(), rel
    assert not (tmp_path / "0/T").exists()
    stl = (tmp_path / "constant/triSurface/airframe.stl").read_text()
    assert [l.split()[1] for l in stl.splitlines() if l.startswith("solid")] == uav.patch_names
    control = (tmp_path / "system/controlDict").read_text()
    for name in uav.patch_names:
        assert f"forces_{name}" in control
    assert "symmetryPlane" in (tmp_path / "system/blockMeshDict").read_text()
    assert "(fuselage|wing|taileron|fin)" in (tmp_path / "0/U").read_text()
    assert os.access(tmp_path / "Allrun", os.X_OK)
    assert meta["domain"]["min"][1] == 0.0


def test_case_compressible_and_limits(body, tmp_path):
    g = load_sample("body")
    hi = g.bbox[1]
    g.tag("nozzle", box=((hi[0] - 1e-6, -1, -1), (hi[0] + 1e-6, 1, 1)), patch_type="nozzle_exit", mass_flow=0.4,
          total_temperature=700.0)
    meta = write_case(str(tmp_path / "a"), g, FlightCondition(mach=0.9, altitude=5000), CaseSettings(preset="draft"))
    assert meta["solver"] == "rhoSimpleFoam" and meta["transonic"] and meta["flow_patches"] == ["nozzle"]
    assert "transonic yes" in (tmp_path / "a/system/fvSolution").read_text()
    assert "flowRateInletVelocity" in (tmp_path / "a/0/U").read_text()
    assert "pRef" in (tmp_path / "a/system/controlDict").read_text()
    assert (tmp_path / "a/constant/thermophysicalProperties").exists() and (tmp_path / "a/0/T").exists()
    with pytest.raises(ValueError):
        write_case(str(tmp_path / "b"), body, FlightCondition(mach=5.5))
    with pytest.raises(ValueError):
        write_case(str(tmp_path / "c"), body, FlightCondition(mach=0.2, beta=2.0), CaseSettings(symmetry=True))


def test_mrf_zone_from_manifest(body, tmp_path):
    d = tmp_path / "patches"
    body.write_patches(str(d))
    zone = load_geometry(cq.Workplane("YZ").circle(60).extrude(100).translate((1600, 0, 0)))
    zone.write_stl(str(d / "fan_zone.stl"))
    man = json.load(open(d / "manifest.json"))
    man["zones"] = [{"name": "fan", "file": "fan_zone.stl", "type": "mrf", "origin": [1.65, 0, 0], "axis": [1, 0, 0],
                     "rpm": 6000}]
    json.dump(man, open(d / "manifest.json", "w"))
    g = load_geometry(str(d))
    assert [z["name"] for z in g.zones] == ["fan"]
    write_case(str(tmp_path / "case"), g, FlightCondition(mach=0.2), CaseSettings(preset="draft"))
    mrf = (tmp_path / "case/constant/MRFProperties").read_text()
    assert "cellZone fan" in mrf and f"{6000 * math.pi / 30:.6g}"[:6] in mrf
    assert "cellZone fan" in (tmp_path / "case/system/snappyHexMeshDict").read_text()


def test_layer_plan_and_decomposition(body):
    cond = FlightCondition(mach=0.6, altitude=3000)
    lay = plan_layers(body, cond, CaseSettings(preset="coarse").resolved())
    assert 1 <= lay["layers"] <= 5 and lay["expected_y_plus"] >= 60
    assert plan_layers(body, cond, CaseSettings(preset="draft").resolved())["layers"] == 0
    assert sorted(_split_procs(8)) == [2, 2, 2] and math.prod(_split_procs(12)) == 12


def test_log_stream_parses_iterations():
    text = ("Time = 1\n\nsmoothSolver:  Solving for Ux, Initial residual = 1, Final residual = 0.01, No Iterations 2\n"
            "GAMG:  Solving for p, Initial residual = 0.5, Final residual = 0.01, No Iterations 3\n"
            "GAMG:  Solving for p, Initial residual = 0.1, Final residual = 0.01, No Iterations 3\n"
            "Time = 2\n\nsmoothSolver:  Solving for Ux, Initial residual = 0.25, Final residual = 0.01\nEnd\n")
    s = LogStream()
    recs = s.feed(text[:90]) + s.feed(text[90:]) + s.flush()
    assert [r["iter"] for r in recs] == [1, 2]
    assert recs[0]["residuals"] == {"Ux": 1.0, "p": 0.5} and recs[1]["residuals"] == {"Ux": 0.25}


def test_schemas_presets_and_regimes(body, tmp_path):
    from pydantic import ValidationError
    from aero_structural.schemas import (PRESET_SPECS, DomainSettings, FlightConditionSpec, MeshSettings,
                                         ReferenceGeometry, SimulationSpec, SolverRegime, flight_preset)
    assert set(PRESET_SPECS) == {"subsonic_cruise", "transonic_maneuver", "supersonic_mach3_dash", "high_aoa_landing"}
    apps = {k: (v.regime, v.application) for k, v in PRESET_SPECS.items()}
    assert apps["high_aoa_landing"] == (SolverRegime.incompressible, "simpleFoam")
    assert apps["subsonic_cruise"] == (SolverRegime.compressible_transonic_supersonic, "rhoSimpleFoam")
    assert apps["transonic_maneuver"][1] == "rhoSimpleFoam" and apps["supersonic_mach3_dash"][1] == "sonicFoam"
    assert PRESET_SPECS["supersonic_mach3_dash"].flight.mach == 3.0
    spec = flight_preset("subsonic_cruise", alpha=5.0, reference=ReferenceGeometry(S_ref=0.5, c_ref=0.3, b_ref=2.0))
    assert PRESET_SPECS["subsonic_cruise"].flight.alpha == 2.0           # presets are not mutated
    again = SimulationSpec.model_validate_json(spec.model_dump_json())  # dumps round-trip
    assert again == spec and again.flight.alpha == 5.0
    cs = spec.case_settings().resolved()
    assert (cs.upstream, cs.lateral, cs.downstream) == (10.0, 10.0, 20.0)
    assert (cs.reference_area, cs.reference_length, cs.reference_span) == (0.5, 0.3, 2.0)
    with pytest.raises(ValidationError):
        FlightConditionSpec(mach=5.5)
    with pytest.raises(ValidationError):
        SimulationSpec(flight=FlightConditionSpec(mach=0.5, beta=2.0), mesh=MeshSettings(domain=DomainSettings(symmetry=True)))
    with pytest.raises(ValidationError):
        SimulationSpec(flight={"mach": 0.5, "alfa": 1})

    # Mach 3 dash writes a time-accurate sonicFoam case with shock-capturing schemes
    study = AeroStructuralStudy.from_spec(body, "supersonic_mach3_dash", str(tmp_path / "dash"))
    meta = study.meta
    assert meta["solver"] == "sonicFoam" and meta["transient"] and meta["end_time"] > 0
    case = tmp_path / "dash" / "case"
    assert "vanLeer" in (case / "system/fvSchemes").read_text() and "Euler" in (case / "system/fvSchemes").read_text()
    assert "PIMPLE" in (case / "system/fvSolution").read_text()
    assert f"endTime         {meta['end_time']:.6g}" in (case / "system/controlDict").read_text()
    assert "supersonic true" in (case / "0/p").read_text()
    assert meta["reference"]["span"] == pytest.approx(body.span)
    # the 10x / 20x box is coarsened in the background and the body levels raised to compensate
    from aero_structural.openfoam.case import body_levels, level_shift
    cs = study.spec.case_settings().resolved()
    assert level_shift(body, cs) >= 1 and np.prod(meta["domain"]["cells"]) <= 1.3 * cs.max_background_cells
    assert body_levels(body, cs)[0] == cs.surface_level[0] + level_shift(body, cs)
    extent = np.array(meta["domain"]["max"]) - np.array(meta["domain"]["min"])
    assert extent[0] >= 30 * body.length and extent[1] >= 20 * body.length


# ---------------------------------------------------------------- panel fallback
def test_panel_solver_matches_sphere_potential_flow(sphere):
    summary, surf = panel_solve(sphere, FlightCondition(velocity=30.0), max_panels=1200)
    x = surf["centres"][:, 0] / 0.5
    exact = 1 - 2.25 * (1 - np.clip(x, -1, 1) ** 2)
    assert np.sqrt(np.mean((surf["cp"] - exact) ** 2)) < 0.05
    assert np.linalg.norm(summary["force_pressure"]) < 1e-6 * summary["q"]      # d'Alembert
    assert summary["fallback"] and summary["Cd"] > 0 and abs(summary["Cl"]) < 1e-3
    assert any("Fallback panel solver" in w for w in summary["warnings"])


# ---------------------------------------------------------------- shell element
def test_shell_rigid_body_modes():
    nodes, tris = grid(1.0, 0.3, 8, 3)
    nodes[:, 2] = 0.1 * np.sin(3 * nodes[:, 0])
    m = ShellModel(nodes, tris, 0.002, E, NU, 2700)
    K = m.stiffness()
    assert abs(K - K.T).max() < 1e-9 * K.diagonal().max()
    assert np.abs(K @ m.rigid_modes()).max() < 1e-9 * K.diagonal().max()


def test_shell_cantilever_and_plate():
    L, W, t, P = 1.0, 0.1, 0.005, 10.0
    nodes, tris = grid(L, W, 20, 2)
    m = ShellModel(nodes, tris, t, E, 0.0, 2700)
    f = np.zeros(6 * len(nodes))
    tip = np.nonzero(nodes[:, 0] > L - 1e-9)[0]
    f[6 * tip + 2] = P / len(tip)
    fixed = np.concatenate([6 * i + np.arange(6) for i in np.nonzero(nodes[:, 0] < 1e-9)[0]])
    u, _ = m.solve(f, fixed)
    assert u[6 * tip + 2].mean() == pytest.approx(P * L ** 3 / (3 * E * W * t ** 3 / 12), rel=0.01)

    a, t, q = 1.0, 0.01, 1000.0                               # simply supported plate, uniform pressure
    nodes, tris = grid(a, a, 16, 16)
    m = ShellModel(nodes, tris, t, E, NU, 2700)
    f = np.zeros(6 * len(nodes))
    for tri, A in zip(tris, m.area):
        f[6 * tri + 2] += q * A / 3
    edge = np.nonzero((nodes[:, 0] < 1e-9) | (nodes[:, 0] > a - 1e-9) | (nodes[:, 1] < 1e-9) | (nodes[:, 1] > a - 1e-9))[0]
    u, _ = m.solve(f, np.concatenate([6 * edge, 6 * edge + 1, 6 * edge + 2]))
    c = np.argmin(np.linalg.norm(nodes - [0.5, 0.5, 0], axis=1))
    assert u[6 * c + 2] == pytest.approx(0.00406 * q * a ** 4 / (E * t ** 3 / 12 / (1 - NU ** 2)), rel=0.03)
    ce = np.argmin(np.linalg.norm(m.centroids - [0.5, 0.5, 0], axis=1))
    assert abs(m.stresses(u)["top"][ce, 0]) == pytest.approx(0.0479 * q * a ** 2 * 6 / t ** 2, rel=0.03)


# ---------------------------------------------------------------- loads
@pytest.mark.parametrize("method", ["nearest", "rbf"])
def test_load_mapping_conserves_resultant(sphere, method):
    from aero_structural.structure import mesh_shell
    nodes, tris, _ = mesh_shell(sphere, 0.08)
    # pressure varying with x gives a net force
    load = SurfaceLoad.from_function(sphere, lambda c, n: 1000.0 * (1.0 + c[:, 0]))
    F, info = map_to_shell(load, nodes, tris, method=method)
    target = load.resultant(nodes.mean(0))
    assert info["loaded_fraction"] == 1.0 and info["force_error"] < 0.02
    assert F.sum(0) == pytest.approx(target["force"], abs=1e-6 * abs(target["force"]).max() + 1e-9)
    assert np.cross(nodes - nodes.mean(0), F).sum(0) == pytest.approx(target["moment"], abs=1e-6)
    assert target["force"][0] == pytest.approx(-1000.0 * sphere.volume, rel=0.01)   # -grad(p) * volume


# ---------------------------------------------------------------- stress studies
def _sphere_study(sphere, backend):
    s = StressStudy(sphere, "AL7075-T6", 0.005, mesh_size=0.06, backend=backend)
    s.add_surface_load(SurfaceLoad.uniform(sphere, 1e5))
    return s.solve()


def test_pressurised_sphere_inertia_relief_internal(sphere):
    r = _sphere_study(sphere, "internal")
    exact = 1e5 * 0.5 / (2 * 0.005)
    assert r.summary["inertia_relief"] and r.summary["backend"] == "internal"
    assert np.median(r.von_mises_membrane) == pytest.approx(exact, rel=0.02)
    assert r.summary["max_displacement"] == pytest.approx(1e5 * 0.25 * (1 - 0.33) / (2 * 71.7e9 * 0.005), rel=0.08)
    assert np.linalg.norm(r.summary["acceleration"]) < 1e-3


def test_tube_cantilever_internal():
    g = load_geometry(cq.Workplane("YZ").circle(50).extrude(1000))
    s = StressStudy(g, "AL7075-T6", 0.002, mesh_size=0.015, backend="internal")
    assert s.fix(plane=("x", 0.0)) > 0
    s.add_force((0, 0, -100.0), box=((0.999, -1, -1), (1.001, 1, 1)))
    r = s.solve()
    I, Em = math.pi * 0.05 ** 3 * 0.002, 71.7e9
    beam = 100 / (3 * Em * I) + 100 / (math.pi * 0.05 * 0.002 * Em / 2 / 1.33)
    assert r.summary["max_displacement"] == pytest.approx(beam, rel=0.03)
    assert r.summary["reaction_force"][2] == pytest.approx(100.0, rel=1e-6)
    c = s.nodes[s.tris].mean(1)
    assert r.von_mises[abs(c[:, 0] - 0.5) < 0.02].max() == pytest.approx(100 * 0.5 * 0.05 / I, rel=0.1)
    with pytest.raises(ValueError):
        s.fix(plane=("x", 5.0))


def test_thickness_regions_and_mass(sphere):
    s = StressStudy(sphere, "AL2024-T3", 0.002, mesh_size=0.1, backend="internal")
    n = s.set_thickness(0.004, box=((0.0, -1, -1), (1, 1, 1)))
    assert 0 < n < len(s.tris)
    s.add_surface_load(SurfaceLoad.from_function(sphere, lambda c, nn: 2000.0 * (1 + c[:, 0])))
    s.set_total_mass(50.0)
    r = s.solve()
    assert r.summary["skin_mass"] == pytest.approx(2780 * math.pi * 0.003, rel=0.03)
    assert r.summary["modelled_mass"] == pytest.approx(50.0)
    assert r.summary["acceleration"][0] == pytest.approx(r.summary["applied_force"][0] / 50.0, rel=1e-6)


@pytest.mark.skipif(not HAVE_CCX, reason="CalculiX (ccx) not installed")
def test_calculix_backend_matches_theory_and_internal(sphere):
    nodes, tris = grid(1.0, 0.1, 20, 2)
    n6, t6, sub = calculix.promote_to_quadratic(nodes, tris)
    assert len(sub) == 4 * len(tris) and t6.shape[1] == 6
    F = np.zeros((len(n6), 3))
    tip = np.nonzero(n6[:, 0] > 1 - 1e-9)[0]
    F[tip, 2] = 10.0 / len(tip)
    d, vm, _ = calculix.solve(n6, t6, np.full(len(t6), 0.005), E, 0.0, 2700, F, np.nonzero(n6[:, 0] < 1e-9)[0])
    inertia = 0.1 * 0.005 ** 3 / 12
    assert d[tip, 2].mean() == pytest.approx(10.0 / (3 * E * inertia), rel=0.01)
    c = n6[t6[:, :3]].mean(1)
    assert vm[abs(c[:, 0] - 0.5) < 0.03].mean() == pytest.approx(10 * 0.5 * 0.0025 / inertia, rel=0.05)

    r = _sphere_study(sphere, "calculix")
    ri = _sphere_study(sphere, "internal")
    assert r.summary["backend"] == "calculix" and not r.summary["warnings"]
    assert np.median(r.von_mises_membrane) == pytest.approx(np.median(ri.von_mises_membrane), rel=0.02)
    assert r.summary["max_displacement"] == pytest.approx(ri.summary["max_displacement"], rel=0.1)


# ---------------------------------------------------------------- export
def test_glb_and_field_json(tmp_path):
    nodes, tris = grid(1.0, 0.5, 4, 2)
    vals = np.linspace(-1, 1, len(tris))
    out = export.export_surface(str(tmp_path), "aero", nodes, tris, {"cp": vals}, per_face=True)
    raw = open(out["cp"], "rb").read()
    magic, version, length = struct.unpack("<4sII", raw[:12])
    assert magic == b"glTF" and version == 2 and length == len(raw)
    jlen = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20:20 + jlen])
    assert "COLOR_0" in gltf["meshes"][0]["primitives"][0]["attributes"]
    assert gltf["accessors"][1]["count"] == 3 * len(tris) and gltf["extras"]["field"] == "cp"
    doc = json.load(open(out["json"]))
    assert doc["location"] == "face" and len(doc["fields"]["cp"]) == len(tris)
    assert export.colormap([0.0], -1, 1, "diverging")[0].tolist() == [245, 245, 245]
    assert export.isentropic_mach(np.array([0.0]), 0.8)[0] == pytest.approx(0.8)
    assert export.isentropic_mach(np.array([-0.5]), 0.8)[0] > 0.8


# ---------------------------------------------------------------- workflow without OpenFOAM
def test_workbench_fallback_end_to_end(body, tmp_path):
    study = AeroStructuralStudy(body, FlightCondition(mach=0.3, altitude=2000), str(tmp_path),
                                runner=OpenFOAMRunner(mode="none"))
    meta = study.setup(CaseSettings(preset="draft"))
    assert os.path.exists(os.path.join(study.case_dir, "Allrun")) and meta["estimate"]["Cd0"] > 0
    aero = study.run_cfd()                                   # no OpenFOAM -> panel solver
    assert aero["solver"] == "panel" and aero["Cd"] == pytest.approx(meta["estimate"]["Cd0"], rel=0.35)
    assert set(aero["patches"]) == {"fuselage", "nozzle"}
    files = study.export_aero()
    assert {"cp", "mach", "wall_shear", "json"} <= set(files)
    res = study.stress("CFRP-QI", 0.0015, load_factor=2.0, mesh_size=0.03, backend="internal", mapping="rbf")
    assert res.summary["inertia_relief"] and res.summary["von_mises_p999"] > 0
    assert res.summary["loads"][0]["loaded_fraction"] > 0.97
    out = study.export_stress(res)
    assert all(os.path.getsize(out[k]) > 0 for k in ("von_mises", "displacement", "json"))
    with pytest.raises(Exception):
        OpenFOAMRunner(mode="none").run(study.case_dir)


def test_api_fallback_flow(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from aero_structural import api
    monkeypatch.setattr(api, "DATA", str(tmp_path))
    client = TestClient(api.create_app())
    st = client.get("/api/aero/status").json()
    assert "coarse" in st["presets"] and "AL7075-T6" in st["materials"]
    g = client.post("/api/aero/geometry/sample/body").json()
    assert g["closed"] and [p["name"] for p in g["patches"]] == ["fuselage", "nozzle"]
    assert client.get(f"/api/aero/geometry/{g['id']}/mesh").json()["patch_names"] == ["fuselage", "nozzle"]
    assert client.get(f"/api/aero/geometry/{g['id']}/patches.zip").content[:2] == b"PK"
    req = {"geometry_id": g["id"], "engine": "panel",
           "spec": {"flight": {"mach": 0.25, "altitude": 1000}, "mesh": {"preset": "draft"}}}
    pre = client.post("/api/aero/setup", json=req).json()
    assert pre["solver"] == "simpleFoam" and pre["estimated_cells"] > 1000
    assert pre["regime"] == "incompressible"
    assert client.post("/api/aero/setup", json={**req, "spec": {"flight": {"mach": 6.0}}}).status_code == 422
    presets = client.get("/api/aero/presets").json()
    assert set(presets) == {"subsonic_cruise", "transonic_maneuver", "supersonic_mach3_dash", "high_aoa_landing"}
    dash = client.post("/api/aero/setup", json={"geometry_id": g["id"], "spec": presets["supersonic_mach3_dash"]})
    assert dash.status_code == 200 and dash.json()["solver"] == "sonicFoam"
    jid = client.post("/api/aero/run", json={**req, "fsi": None}).json()["job_id"]
    events = client.get(f"/api/aero/jobs/{jid}/stream").text
    assert "event: end" in events and '"state": "done"' in events
    job = client.get(f"/api/aero/jobs/{jid}").json()
    assert job["state"] == "done" and job["result"]["aero"]["solver"] == "panel"
    surf = client.get(f"/api/aero/jobs/{jid}/surface").json()
    assert {"cp", "mach", "wall_shear"} <= set(surf["fields"])
    assert client.get(f"/api/aero/jobs/{jid}/export/cp.glb").content[:4] == b"glTF"
    rep = client.get(f"/api/aero/jobs/{jid}/report").json()
    assert rep == job["result"]["report"] and rep["source"] == "panel"
    assert rep["drag"] == pytest.approx(rep["CD"] * rep["q"] * rep["S_ref"])
    assert rep["CD_pressure"] + rep["CD_viscous"] == pytest.approx(rep["CD"], rel=1e-6)
    assert [c["name"] for c in rep["components"]] == ["fuselage", "nozzle"]
    disp = client.get(f"/api/aero/jobs/{jid}/surface?mesh=display").json()
    assert {"cp", "mach", "cf", "cf_x"} <= set(disp["fields"])
    assert client.get(f"/api/aero/jobs/{jid}/export/display_cf.glb").content[:4] == b"glTF"
    assert "report" in client.get(f"/api/aero/jobs/{jid}/export/display_fields.json").json()["meta"]
    assert client.get(f"/api/aero/jobs/{jid}/export/nope.glb").status_code == 404
    sid = client.post("/api/aero/stress", json={"cfd_job_id": jid, "material": "AL2024-T3", "thickness_mm": 1.5,
                                                "mesh_size_mm": 30, "backend": "internal"}).json()["job_id"]
    assert "event: end" in client.get(f"/api/aero/jobs/{sid}/stream").text
    sj = client.get(f"/api/aero/jobs/{sid}").json()
    assert sj["state"] == "done", sj["error"]
    assert sj["result"]["stress"]["safety_factor_yield"] > 0
    assert client.get(f"/api/aero/jobs/{sid}/export/von_mises.glb").content[:4] == b"glTF"
    fid = client.post("/api/aero/fsi", json={
        "cfd_job_id": jid, "thickness_mm": 1.5, "mesh_size_mm": 30, "backend": "internal", "load_factor": 2.0,
        "custom_material": {"E": 110e9, "nu": 0.31, "yield_strength": 800e6, "rho": 4400},
        "hardpoints": [{"point": [0.5 * g["length"], 0.0, 0.0], "radius": 0.3 * g["length"], "name": "lug"}],
    }).json()["job_id"]
    assert "event: end" in client.get(f"/api/aero/jobs/{fid}/stream").text
    fj = client.get(f"/api/aero/jobs/{fid}").json()
    assert fj["state"] == "done", fj["error"]
    fs = fj["result"]["stress"]
    assert fs["material"]["E"] == 110e9 and fs["conservation"]["ok"] and fs["conservation"]["applied_error"] < 1e-6
    assert fs["supports"]["hardpoints"][0]["name"] == "lug" and not fs["supports"]["free_flight"]
    assert fs["safety_factor"] > 0 and {"dx", "dy", "dz"} <= set(fs["max_skin_deflection"])
    assert {"deformed", "safety_factor", "von_mises", "displacement"} <= set(fj["result"]["fields"])
    assert client.get(f"/api/aero/jobs/{fid}/export/deformed.glb").content[:4] == b"glTF"
    assert "safety_factor" in client.get(f"/api/aero/jobs/{fid}/surface").json()["fields"]
    bad = client.post("/api/aero/fsi", json={"cfd_job_id": jid, "wing_box": {"patch": "wing"}})
    assert bad.status_code == 422
    assert client.get("/aero/").status_code == 200


# ---------------------------------------------------------------- real OpenFOAM
@pytest.mark.skipif(not HAVE_OPENFOAM, reason="OpenFOAM not installed")
def test_openfoam_body_drag_and_loads(body, tmp_path):
    from aero_structural.openfoam import post
    study = AeroStructuralStudy(body, FlightCondition(mach=0.2, altitude=0), str(tmp_path))
    study.setup(CaseSettings(preset="draft", n_procs=2))
    recs = []
    aero = study.run_cfd(on_iteration=recs.append)
    assert aero["completed"] and aero["solver"] == "simpleFoam"
    assert 0.05 < aero["Cd"] < 0.4 and abs(aero["Cl"]) < 0.02
    assert len(recs) > 20 and {"Ux", "p"} <= set(recs[-1]["residuals"])
    assert sum(p["drag"] for p in aero["patches"].values()) == pytest.approx(aero["drag"], rel=1e-3)
    surf = study.surface()
    integ = post.integrate_surface(surf, aero["reference"]["cofr"])
    forces = post.read_forces(study.case_dir)
    assert integ["total"] == pytest.approx(forces["total"][-1], rel=2e-3, abs=1e-3 * abs(forces["total"][-1]).max())
    rep = study.report()
    assert rep.component_source == "force_objects" and rep.drag == pytest.approx(aero["drag"], rel=1e-6)
    assert abs(rep.closure["drag"]) < 5e-3 and rep.closure["component_drag_max"] < 0.03
    assert rep.drag_pressure + rep.drag_viscous == pytest.approx(rep.drag, rel=1e-3)
    assert sum(c.drag_share for c in rep.components) == pytest.approx(1.0, rel=1e-3)
    assert rep.drag_viscous > 0 and 0.2 < rep.mach_max < 0.5 and rep.wave_drag_onset is False
    ex = study.export_aero()
    assert all(os.path.getsize(ex[k]) > 1000 for k in ("display_cp", "display_mach", "display_cf", "display_cf_x"))
    res = study.stress("AL7075-T6", 0.001, mesh_size=0.03, backend="internal")
    assert res.summary["loads"][0]["loaded_fraction"] > 0.99
    assert res.summary["applied_force"][0] == pytest.approx(1.5 * aero["drag"], rel=0.02)


# ----------------------------------------------------------------------------------------------
# spec section 2: case generator and runner (aero_structural/openfoam_runner.py)
# ----------------------------------------------------------------------------------------------
def _assembly():
    import cadquery as cq
    from aero_structural.samples import uav
    _, parts = uav(return_parts=True)
    assy = cq.Assembly(name="uav")
    for k, v in parts.items():
        assy.add(v, name="Vertical Fin #1" if k == "fin" else k)
    return assy


def test_assembly_bodies_become_patches(tmp_path):
    from aero_structural import load_geometry
    from aero_structural import openfoam_runner as ofr
    assy = _assembly()
    geom = load_geometry(assy)
    assert geom.patch_names == ["fuselage", "wing", "taileron", "Vertical_Fin_1"]
    assert geom.is_closed()                                   # bodies fused into one skin
    areas = geom.patch_areas()
    assert all(a > 0 for a in areas.values()) and abs(sum(areas.values()) - geom.wetted_area) < 1e-9
    meta = ofr.generate_case(str(tmp_path / "case"), assy, "transonic_maneuver")
    assert meta["solver"] == "rhoSimpleFoam" and set(meta["wall_patches"]) == set(geom.patch_names)
    for f in ofr.CASE_FILES + ofr.COMPRESSIBLE_FILES:
        assert (tmp_path / "case" / f).exists(), f
    stl = (tmp_path / "case/constant/triSurface/airframe.stl").read_text()
    assert [ln.split()[1] for ln in stl.splitlines() if ln.startswith("solid")] == geom.patch_names
    snappy = (tmp_path / "case/system/snappyHexMeshDict").read_text()
    for key in ("castellatedMesh", "snap ", "addLayers", "Vertical_Fin_1"):
        assert key in snappy
    control = (tmp_path / "case/system/controlDict").read_text()
    assert "forceCoeffs" in control and "yPlus" in control


def test_assembly_locations_and_dict():
    import cadquery as cq
    from aero_structural import load_geometry
    assy = cq.Assembly(name="a")
    assy.add(cq.Workplane().box(1000, 100, 100), name="fuselage")
    sub = cq.Assembly(name="tail", loc=cq.Location(cq.Vector(400, 0, 0)))
    sub.add(cq.Workplane().box(100, 600, 20), name="taileron", loc=cq.Location(cq.Vector(0, 0, 40)))
    assy.add(sub)
    geom = load_geometry(assy, forward=(-1, 0, 0))
    tail = geom.vertices[geom.triangles[geom.tri_patch == geom.patch_names.index("taileron")]].reshape(-1, 3)
    assert abs(tail[:, 0].max() - 0.45) < 1e-6 and abs(tail[:, 1].max() - 0.3) < 1e-6
    geom2 = load_geometry({"wing": cq.Workplane().box(200, 900, 20), "fuselage": cq.Workplane().box(1000, 100, 100)})
    assert set(geom2.patch_names) == {"wing", "fuselage"} and geom2.is_closed()


@pytest.mark.skipif(not HAVE_OPENFOAM, reason="OpenFOAM not installed")
def test_async_run_telemetry_and_cancel(tmp_path):
    import asyncio
    import subprocess
    import cadquery as cq
    from aero_structural import openfoam_runner as ofr
    case = str(tmp_path / "case")
    ofr.generate_case(case, cq.Workplane().sphere(200), "high_aoa_landing")

    async def main():
        run, seen, ticks = ofr.OpenFOAMRun(case), [], 0

        async def ticker():                   # the event loop stays free while OpenFOAM runs
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1
        tick = asyncio.create_task(ticker())
        async for ev in run.events():
            seen.append(ev)
            if ev["type"] == "iteration" and ev["iter"] == 20:
                run.cancel()
        tick.cancel()
        return run, seen, ticks

    run, seen, ticks = asyncio.run(main())
    its = [e for e in seen if e["type"] == "iteration"]
    assert seen[-1]["type"] == "cancelled" and run.state == "cancelled" and ticks > 20
    assert [e["iter"] for e in its[:20]] == list(range(1, 21)) and len(its) < 60
    for e in its[:20]:
        assert set(ofr.RESIDUAL_FIELDS) <= set(e["residuals"])
        assert all(k in e for k in ("Cl", "Cd", "Cm"))
    assert {"mesh", "solve"} <= {e["stage"] for e in seen if e["type"] == "stage"}
    left = subprocess.run(["pgrep", "-f", f"-case {case}"], capture_output=True, text=True).stdout
    assert not left.strip()


# ----------------------------------------------------------------------------------------------
# spec section 3: drag breakdown and post-processing (aero_structural/post_aero.py)
# ----------------------------------------------------------------------------------------------
def test_post_aero_breakdown_and_contours(tmp_path):
    import cadquery as cq
    from aero_structural import load_geometry, post_aero
    geom = load_geometry({"wing": cq.Workplane().box(200, 900, 20), "fuselage": cq.Workplane().box(1000, 100, 100)})
    volume = (200 * 900 * 20 + 1000 * 100 * 100 - 200 * 100 * 20) * 1e-9
    cond = FlightCondition(mach=0.5, altitude=5000.0, alpha=0.0)
    q, k, tau0, s_ref = cond.q, -4000.0, 12.0, 0.18
    v = geom.vertices[geom.triangles]
    cen = v.mean(1)
    nrm = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])           # outward
    area = np.linalg.norm(nrm, axis=1)
    p = k * (cen[:, 0] - cen[:, 0].min())                                # linear in x: force = -grad(p) * volume
    surf = {"points": geom.vertices, "triangles": geom.triangles, "tri_cell": np.arange(len(area)), "centres": cen,
            "area_vectors": -nrm, "areas": area, "p": p, "tau": np.tile([tau0, 0.0, 0.0], (len(area), 1)),
            "cp": p / q, "q": q}
    dp, dv = -k * volume, tau0 * area.sum()
    summary = {"Cd": (dp + dv) / (q * s_ref), "Cl": 0.02, "CmPitch": -0.01, "solver": "synthetic"}
    rep = post_aero.build_report(summary, surf, cond.to_dict(), {"area": s_ref, "length": 0.2, "span": 0.9}, geom)
    assert rep.drag_pressure == pytest.approx(dp, rel=1e-6) and rep.drag_viscous == pytest.approx(dv, rel=1e-9)
    assert rep.CD == pytest.approx(rep.CD_pressure + rep.CD_viscous) and abs(rep.closure["drag"]) < 1e-9
    assert rep.lift == pytest.approx(0.02 * q * s_ref) and rep.L_over_D == pytest.approx(0.02 / rep.CD)
    assert rep.Cm == -0.01 and rep.component_source == "wall_fields"
    areas = geom.patch_areas()
    comp = {c.name: c for c in rep.components}
    assert set(comp) == {"wing", "fuselage"}
    for n, c in comp.items():
        assert c.wetted_area == pytest.approx(areas[n], rel=1e-9)
        assert c.drag_viscous == pytest.approx(tau0 * areas[n], rel=1e-9) and c.mean_cf == pytest.approx(tau0 / q)
    assert sum(c.drag for c in rep.components) == pytest.approx(rep.drag, rel=1e-9)
    assert "CD,p" in rep.table() and "fuselage" in rep.table()
    # critical Cp at M 0.5 is -2.133 (isentropic); nothing supersonic here
    assert rep.critical_cp == pytest.approx(-2.133, abs=2e-3) and rep.wave_drag_onset is False

    disp = post_aero.display_fields(surf, geom, cond.to_dict())
    assert len(disp["fields"]["cp"]) == len(geom.vertices)
    assert np.allclose(disp["fields"]["cf"], tau0 / q) and np.allclose(disp["fields"]["cf_x"], tau0 / q)
    assert disp["fields"]["cp"].min() >= surf["cp"].min() - 1e-12 and disp["fields"]["cp"].max() <= 1e-12
    out = post_aero.export_contours(str(tmp_path), surf, geom, cond.to_dict(), report=rep)
    assert open(out["cp"], "rb").read(4) == b"glTF" and {"cp", "mach", "cf", "cf_x", "json"} <= set(out)
    doc = json.load(open(out["json"]))
    assert doc["location"] == "vertex" and doc["meta"]["patch_names"] == geom.patch_names
    assert doc["meta"]["report"]["CD"] == pytest.approx(rep.CD)
    # a half model gives the same full-vehicle numbers
    half = cen[:, 1] > 1e-9
    hs = {kk: (vv[half] if isinstance(vv, np.ndarray) and len(vv) == len(area) else vv) for kk, vv in surf.items()}
    wf = post_aero.wall_forces(hs, cond.u_inf, q, symmetry=True)
    assert wf["total"]["drag_viscous"] == pytest.approx(tau0 * area[np.abs(cen[:, 1]) > 1e-9].sum(), rel=1e-9)


# ----------------------------------------------------------------------------------------------
# spec section 4: one-way FSI stress and deflection (aero_structural/fsi_stress.py)
# ----------------------------------------------------------------------------------------------
def _box_beam():
    import cadquery as cq
    from aero_structural import load_geometry
    return load_geometry(cq.Workplane("XY").box(200, 1200, 60).translate((0, 600, 0)), forward=(-1, 0, 0))


@pytest.mark.parametrize("backend", ["internal", "calculix"])
def test_fsi_box_beam_with_shear_web(backend):
    """Cantilever box beam, tip load: skin alone and with a tied internal web, against beam theory."""
    from aero_structural.fsi_stress import AirframeStructure, FSIStress
    if backend == "calculix" and not HAVE_CCX:
        pytest.skip("CalculiX (ccx) not installed")
    geom = _box_beam()
    L, b, h, t, tw, E, P = 1.2, 0.2, 0.06, 0.001, 0.010, 70e9, 200.0
    mat = {"E": E, "nu": 0.3, "sigma_y": 300e6, "rho": 2700.0}
    got = {}
    for web in (False, True):
        structure = None
        if web:
            structure = AirframeStructure(geom)
            m = structure.add_spar((0.0, 0.0), (0.0, L), tw)
            assert m.kind == "spar" and m.area == pytest.approx(L * h, rel=1e-6)
        fsi = FSIStress(geom, structure, mat, t, mesh_size=0.02, backend=backend)
        assert fsi.material.yield_strength == 300e6 and fsi.material.E == E
        assert fsi.fix_root(("y", 0.0)) > 10
        st = fsi.study
        tip = np.abs(st.nodes[:, 1] - L) < 1e-6
        if web:
            assert fsi.tie_info["tied_nodes"] > 50 and fsi.tie_info["max_gap"] < 1e-9
            tip &= ~np.isin(np.arange(len(st.nodes)), st.ties[0])
        st.F[tip, 2] += P / tip.sum()
        res = fsi.solve()
        inertia = 2 * b * t * (h / 2) ** 2 + 2 * t * h ** 3 / 12 + (tw * h ** 3 / 12 if web else 0.0)
        shear_area = 2 * h * t + (h * tw if web else 0.0)
        beam = P * L ** 3 / (3 * E * inertia) + P * L / (E / 2.6 * shear_area)
        dz = res.summary["tip_deflection"]["right"]["dz"]
        # linear triangles make a 3-element-deep web about 6 % too stiff in bending; S6 is within 1 %
        assert dz == pytest.approx(beam, rel=0.08 if backend == "internal" else 0.02)
        assert res.summary["reaction_force"][2] == pytest.approx(-P, rel=1e-6)
        assert res.safety_factor.min() == pytest.approx(300e6 / res.von_mises.max(), rel=1e-9)
        assert res.summary["groups"]["skin"]["von_mises_p999"] > P * L * (h / 2) / inertia * 0.8
        got[web] = dz
        if web:
            assert set(res.summary["groups"]) == {"skin", "spars"} and res.summary["members"][0]["name"] == "spar"
            assert res.summary["structural_mass"] == pytest.approx(2700 * (geom.wetted_area * t + L * h * tw), rel=0.01)
    assert got[True] < 0.75 * got[False]


def test_fsi_load_transfer_supports_and_export(tmp_path):
    from aero_structural.fsi_stress import AirframeStructure, FSIStress, make_material
    geom = load_sample("uav")
    structure = AirframeStructure(geom)
    made = structure.wing_box("wing", ribs=3, spars=(0.3,), rib_thickness=0.001, spar_thickness=0.002)
    assert sum(m.kind == "rib" for m in made) == 6 and sum(m.kind == "spar" for m in made) >= 2
    with pytest.raises(ValueError):
        structure.add_rib(y=50.0, thickness=0.001)                       # outside the airframe
    cond = FlightCondition(velocity=60.0, altitude=1000.0, alpha=4.0)
    load = SurfaceLoad.from_function(geom, lambda x, n: 3000.0 * n[:, 2] + 40.0 * (x[:, 0] - 1.0))
    fsi = FSIStress(geom, structure, "AL2024-T3", 0.0012, mesh_size=0.04, backend="internal")
    assert fsi.study.skin.sum() > 0 and (fsi.group > 0).sum() > 50
    n_hp = fsi.add_hardpoint((float(geom.bbox[0][0] + 0.45 * (geom.bbox[1][0] - geom.bbox[0][0])), 0.0, 0.0), 0.12, "pylon")
    assert n_hp > 3
    c = fsi.apply_cfd(load, load_factor=2.0)
    assert c["ok"] and c["applied_error"] < 1e-9 and c["applied_moment_error"] < 1e-9 and c["raw_error"] < 0.1
    assert c["loaded_fraction"] > 0.97 and np.allclose(c["applied_force"], c["cfd_force"], atol=1e-6)
    assert np.allclose(fsi.study.F[np.unique(fsi.study.tris[fsi.group > 0])][~np.isin(
        np.unique(fsi.study.tris[fsi.group > 0]), np.unique(fsi.study.tris[fsi.group == 0]))], 0.0)   # members unloaded
    res = fsi.solve()
    s = res.summary
    assert np.allclose(s["reaction_force"], -np.array(c["cfd_force"]), rtol=1e-5, atol=1e-3)
    assert s["supports"]["hardpoints"][0]["name"] == "pylon" and not s["supports"]["free_flight"]
    assert set(s["groups"]) == {"skin", "ribs", "spars"} and s["safety_factor"] > 0
    tips = s["tip_deflection"]
    assert set(tips) == {"right", "left"} and tips["right"]["dz"] == pytest.approx(tips["left"]["dz"], rel=0.1)
    assert abs(tips["right"]["dz"]) > 1e-4 and abs(tips["right"]["y"]) > 1.0
    files = fsi.export(res, str(tmp_path))
    assert {"von_mises", "safety_factor", "displacement", "deformed", "internal", "json"} <= set(files)
    assert all(open(files[k], "rb").read(4) == b"glTF" for k in ("von_mises", "safety_factor", "deformed", "internal"))
    doc = json.load(open(files["json"]))
    assert doc["meta"]["deformation_scale"] >= 1.0 and len(doc["displacement_vectors"]) == len(res.nodes)
    assert len(doc["meta"]["group"]) == len(res.tris) and doc["meta"]["summary"]["conservation"]["ok"]
    assert not np.allclose(res.deformed(10.0), res.nodes)
    with pytest.raises(ValueError):
        make_material(E=70e9, rho=2700.0)                                # yield strength missing
    assert make_material({"E": 70e9, "sigma_y": 250e6, "rho": 2700.0}).nu == 0.33


def test_assembly_ribs_and_spars_are_internal_structure():
    import cadquery as cq
    from aero_structural import load_geometry
    from aero_structural.fsi_stress import AirframeStructure
    assy = cq.Assembly(name="panel")
    assy.add(cq.Workplane().box(300, 1000, 40), name="wing")
    assy.add(cq.Workplane().box(280, 2, 60).translate((0, 200, 0)), name="rib_1")          # 2 mm plate, oversize
    assy.add(cq.Workplane().box(3, 900, 60), name="Spar front")
    geom = load_geometry(assy)
    assert geom.patch_names == ["wing"] and [i["name"] for i in geom.internal] == ["rib_1", "Spar_front"]
    assert geom.is_closed() and geom.wetted_area == pytest.approx(2 * (0.3 * 1.0 + 0.3 * 0.04 + 1.0 * 0.04), rel=1e-6)
    s = AirframeStructure(geom)
    rib, spar = s.members
    assert rib.kind == "rib" and rib.thickness == pytest.approx(0.002, rel=1e-6)
    assert rib.area == pytest.approx(0.28 * 0.04, rel=1e-6)                                # trimmed to the skin
    assert spar.kind == "spar" and spar.thickness == pytest.approx(0.003, rel=1e-6)
    assert spar.area == pytest.approx(0.9 * 0.04, rel=1e-6)
