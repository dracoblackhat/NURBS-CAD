import json
import math
import subprocess

import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("gmsh")

from structural_packaging.cad.normal_frame import build_frame
from structural_packaging.fea import calculix as cx
from structural_packaging.fea.loads import equivalent_forces, fea_cases, isa_dynamic_pressure
from structural_packaging.fea.stress_solver import principal, run_fea, von_mises
from structural_packaging.mesh.gmsh_model import GROUPS, SKIN
from structural_packaging.packaging.conformal_packer import pack
from structural_packaging.schemas import G0

from test_normal_frame import frame_config

needs_ccx = pytest.mark.skipif(cx.ccx_path() is None, reason="CalculiX not installed")


def fea_config():
    return frame_config(
        load_cases=[{"name": "g1", "load_factor": [0, 0, 1]},
                    {"name": "g2", "load_factor": [0, 0, 2]},
                    {"name": "pull", "load_factor": [0, 0, 4],
                     "aero": {"mach": 0.5, "altitude": 2000}}],
        fea={"mesh_size": 0.07, "mesh_size_min": 0.01, "fuel_states": "full_and_empty"})


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    if cx.ccx_path() is None:
        pytest.skip("CalculiX not installed")
    out = tmp_path_factory.mktemp("fea")
    cfg = fea_config()
    packing = pack(cfg, out_dir=out)
    frame = build_frame(cfg, packing, out_dir=out)
    return cfg, packing, frame, run_fea(cfg, packing, frame, out_dir=out), out


def test_equivalent_forces_keep_resultant_and_moment():
    rng = np.random.default_rng(0)
    nodes = rng.normal(size=(7, 3))
    F, point = np.array([10.0, -3.0, 25.0]), np.array([0.4, 1.2, -0.7])
    f, rest = equivalent_forces(F, point, nodes)
    assert f.sum(axis=0) == pytest.approx(F)
    assert np.cross(nodes - point, f).sum(axis=0) == pytest.approx(np.zeros(3), abs=1e-9)
    assert np.linalg.norm(rest) < 1e-9
    f, rest = equivalent_forces(F, point, nodes[:1])          # one node keeps the moment
    assert f[0] == pytest.approx(F) and rest == pytest.approx(np.cross(point - nodes[0], F))


def test_stress_invariants():
    s = np.array([[100.0, 0, 0, 0, 0, 0], [0, 0, 0, 50.0, 0, 0], [30.0, 30.0, 30.0, 0, 0, 0]])
    assert von_mises(s) == pytest.approx([100.0, 50.0 * math.sqrt(3), 0.0])
    pv, d1, d3 = principal(s)
    assert pv[0] == pytest.approx([100.0, 0, 0]) and abs(d1[0, 0]) == pytest.approx(1.0)
    assert pv[1] == pytest.approx([50.0, 0, -50.0])
    assert abs(d1[1]) == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0])
    assert isa_dynamic_pressure(0.8, 0.0) == pytest.approx(0.7 * 101325 * 0.64)


@needs_ccx
def test_ccx_cantilever_plate(tmp_path):
    """Deck conventions and the .frd reader against beam theory."""
    nx, ny, L, W, t = 12, 2, 1.0, 0.2, 0.01
    xs, ys = np.linspace(0, L, 2 * nx + 1), np.linspace(0, W, 2 * ny + 1)
    nid = lambda i, j: i * (2 * ny + 1) + j + 1
    d = ["*NODE"] + [f"{nid(i, j)}, {x}, {y}, 0" for i, x in enumerate(xs)
                     for j, y in enumerate(ys)]
    d.append("*ELEMENT, TYPE=S6, ELSET=EALL")
    e = 1
    for i in range(nx):
        for j in range(ny):
            n = lambda a, b: nid(2 * i + a, 2 * j + b)
            d.append(f"{e}, {n(0,0)}, {n(2,0)}, {n(2,2)}, {n(1,0)}, {n(2,1)}, {n(1,1)}")
            d.append(f"{e+1}, {n(0,0)}, {n(2,2)}, {n(0,2)}, {n(1,1)}, {n(1,2)}, {n(0,1)}")
            e += 2
    root = ", ".join(str(nid(0, j)) for j in range(2 * ny + 1))
    d += ["*MATERIAL, NAME=M", "*ELASTIC", "70e9, 0.3", "*DENSITY", "2700.",
          "*SHELL SECTION, ELSET=EALL, MATERIAL=M", str(t), "*NSET, NSET=ROOT_FIX", root,
          "*BOUNDARY", "ROOT_FIX, 1, 6", "*STEP", "*STATIC", "*DLOAD",
          "EALL, GRAV, 9.81, 0., 0., -1.", "*NODE FILE, OUTPUT=3D", "U", "*EL FILE, OUTPUT=3D",
          "S", "*NODE PRINT, NSET=ROOT_FIX, TOTALS=ONLY", "RF", "*END STEP"]
    (tmp_path / "plate.inp").write_text("\n".join(d) + "\n")
    cx.run_ccx(tmp_path / "plate", threads=1)
    frd = cx.read_frd(tmp_path / "plate.frd")
    w = 2700 * W * t * 9.81
    EI = 70e9 * W * t**3 / 12
    _, u = frd["steps"][0]["DISP"]
    assert np.abs(u[:, 2]).max() == pytest.approx(w * L**4 / (8 * EI), rel=0.08)
    _, s = frd["steps"][0]["STRESS"]
    assert np.abs(s[:, 0]).max() == pytest.approx(w * L**2 / 2 * (t / 2) / (W * t**3 / 12), rel=0.25)
    assert cx.read_reactions(tmp_path / "plate.dat")[0][2] == pytest.approx(w * L, rel=0.03)


def test_physical_groups_and_conformity(solved):
    cfg, packing, frame, res, out = solved
    import meshio
    msh = meshio.read(out / "structure.msh")
    assert set(GROUPS) <= set(msh.field_data)
    assert {msh.field_data[g][1] for g in ("OML_SKIN", "AERO_LOAD", "RIB_SPAR_WEBS")} == {2}
    assert {msh.field_data[g][1] for g in ("FLANGES_CAPS", "JOINT_HUBS", "SYSTEM_MOUNTS",
                                           "ROOT_FIX")} == {1}
    mesh = res["mesh"]
    skin_nodes = set(np.unique(mesh.tris[mesh.tri_kind == SKIN]))
    web_nodes = set(np.unique(mesh.tris[mesh.tri_kind != SKIN]))
    caps = mesh.lines[mesh.line_kind <= 1]
    assert len(caps) > 50
    assert set(caps.ravel()) <= skin_nodes and set(caps.ravel()) <= web_nodes   # shared nodes
    hubs = mesh.lines[mesh.line_kind == 2]
    assert len(hubs) and set(hubs.ravel()) <= web_nodes
    area, _ = mesh.tri_area_normal()
    edge = np.linalg.norm(mesh.nodes[mesh.tris[:, 0]] - mesh.nodes[mesh.tris[:, 1]], axis=1)
    assert area.min() > 0 and edge.min() > 0.2 * cfg.fea.mesh_size_min
    g = res["summary"]["mesh"]["physical_groups"]
    assert g["ROOT_FIX"]["nodes"] > 10 and g["ROOT_FIX"]["plane"] == "y = 0"
    assert set(g["SYSTEM_MOUNTS"]["attachment_nodes"]) == {"bottle", "box", "duct", "jack"}
    assert g["SYSTEM_MOUNTS"]["attachment_nodes"]["box"] == 4


def test_cases_and_loads(solved):
    cfg, packing, frame, res, out = solved
    cases = res["summary"]["cases"]
    assert [c["name"] for c in cases] == [f"{n}__{f}" for n in ("g1", "g2", "pull")
                                         for f in ("full", "empty")]
    assert len(fea_cases(cfg, packing.report)) == 6
    full, empty = cases[0], cases[1]
    fuel = next(s for s in full["subsystem_loads"] if s["name"] == "tank")
    assert fuel["force"][2] == pytest.approx(-fuel["mass"] * G0)
    assert fuel["mass"] > 90 and not any(s["name"] == "tank" for s in empty["subsystem_loads"])
    kinds = res["summary"]["attachments"]
    assert kinds["box"]["kind"] == "hardpoint" and kinds["jack"]["kind"] == "clevis"
    assert kinds["bottle"]["kind"] == "cradle" and kinds["tank"]["kind"] == "bay_walls"
    pull = cases[4]
    assert pull["aero"]["applied"]
    assert pull["aero"]["resultant"][2] == pytest.approx(4 * G0 * pull["all_up_mass"], rel=1e-9)
    assert not full["aero"]["applied"]
    for c in cases:                                   # ccx agrees with global equilibrium
        scale = abs(c["applied_resultant"][2]) + abs(c["structure_inertial_force"][2])
        assert abs(c["root_reaction_ccx"][2] - c["root_reaction"][2]) < 0.05 * scale


def test_results(solved):
    cfg, packing, frame, res, out = solved
    s = res["summary"]
    assert s["format"] == "nurbs-cad.fea-results" and s["config_fingerprint"] == cfg.fingerprint()
    cases = {c["name"]: c for c in s["cases"]}
    # linear: twice the load factor, twice the response
    assert cases["g2__full"]["max_displacement"] == pytest.approx(
        2 * cases["g1__full"]["max_displacement"], rel=1e-3)
    a, b = res["fields"]["g1__full"], res["fields"]["g2__full"]
    assert np.allclose(b["von_mises"], 2 * a["von_mises"], rtol=2e-3, atol=1.0)
    assert cases["g1__full"]["max_displacement"] > cases["g1__empty"]["max_displacement"] > 0
    for c in s["cases"]:
        assert set(c["groups"]) >= {"OML_SKIN", "RIB_SPAR_WEBS", "FLANGES_CAPS", "JOINT_HUBS"}
        for g in c["groups"].values():
            assert g["von_mises_max"] >= g["von_mises_p999"] > 0
            assert g["max_principal"] >= g["min_principal"]
        assert c["safety_factor"] == pytest.approx(
            cfg.material.yield_strength / c["groups"][c["critical_group"]]["von_mises_p999"])
        assert c["ok"] == (c["safety_factor"] >= c["required_safety_factor"])
    f = res["fields"]["pull__full"]
    assert np.isfinite(f["U"]).all() and np.isfinite(f["s1_path"]).all()
    assert (f["s1"] >= f["s2"] - 1e-3).all() and (f["s2"] >= f["s3"] - 1e-3).all()
    assert np.allclose(np.linalg.norm(f["s1_path"], axis=1), np.abs(f["s1"]), rtol=1e-4, atol=1e-2)
    # clamped root does not move
    root = res["mesh"].nodes[res["mesh"].root_nodes]
    from scipy.spatial import cKDTree
    d, i = cKDTree(res["nodes"]).query(root)
    assert np.abs(f["U"][i[d < 2e-3]]).max() < 1e-7


def test_exports(solved):
    cfg, packing, frame, res, out = solved
    files = json.loads((out / "fea_summary.json").read_text())["files"]
    for name in ("structure.msh", "fea_model.inp", "fea_model.frd", "fea_results.npz"):
        assert (out / name).stat().st_size > 1000
    npz = np.load(out / "fea_results.npz")
    assert list(npz["cases"]) == [c["name"] for c in res["summary"]["cases"]]
    assert npz["g1__full__elem_von_mises"].shape == (len(res["mesh"].tris),)
    import meshio
    m = meshio.read(out / files["vtu"][0])
    assert {"U", "von_mises", "s1", "s3", "s1_path", "s3_path"} <= set(m.point_data)
    assert len(m.points) == len(res["nodes"])
