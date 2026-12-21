import json

import numpy as np
import pytest

pytest.importorskip("OCP")

from structural_packaging.cad.normal_frame import _props, _solids, build_frame, main
from structural_packaging.packaging.conformal_packer import PackingResult, pack
from structural_packaging.schemas import PipelineConfig
from structural_packaging.slicer.cartesian_slice import slice_structure

from test_conformal_packer import base_config


def frame_config(**over):
    subsystems = [
        {"kind": "fuel_tank", "name": "tank", "target_volume": 0.12, "priority": 2,
         "min_wall_clearance": 0.03, "position": [2.9, 0.0, 0.0]},
        {"kind": "duct", "name": "duct", "target_volume": 0.02, "priority": 1,
         "min_wall_clearance": 0.005, "inlet": [0.6, 0.0, -0.2], "outlet": [2.2, 0.0, -0.2]},
        {"kind": "cryo_tank", "name": "bottle", "priority": 1, "min_wall_clearance": 0.01,
         "insulation_thickness": 0.01, "position": [1.4, 0.0, 0.1],
         "envelope": {"shape": "cylinder", "diameter": 0.2, "length": 0.7}},
        {"kind": "avionics", "name": "box", "density": 1500.0, "priority": 2,
         "min_wall_clearance": 0.01, "min_service_clearance": 0.01, "position": [2.15, 0.0, 0.12],
         "envelope": {"shape": "box", "size": [0.3, 0.25, 0.1]}},
        {"kind": "actuator", "name": "jack", "density": 3000.0, "priority": 3,
         "min_wall_clearance": 0.003, "position": [0.75, 0.2, 0.05],
         "anchor": [0.6, 0.2, 0.05],
         "envelope": {"shape": "box", "size": [0.12, 0.04, 0.03]}},
    ]
    kw = dict(subsystems=subsystems,
              cg={"cg_target": [2.0, 0.0, 0.0], "tolerance": [0.5, 0.1, 0.2]},
              grid={"rib_spacing": 0.3, "spar_spacing": 0.25},
              packaging={"solve_voxels": 30000, "export_voxels": 250000, "z_refinement": 1.0,
                         "max_evaluations": 50},
              slicing={"resolution": 0.008})
    kw.update(over)
    return base_config(**kw)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("frame")
    cfg = frame_config()
    packing = pack(cfg, out_dir=out)
    return cfg, packing, build_frame(cfg, packing, out_dir=out), out


def test_layout_and_roles(built):
    cfg, packing, res, _ = built
    plan, rep = res["plan"], res["report"]
    ribs = [p for p in plan.plates if p.family == "rib"]
    spars = [p for p in plan.plates if p.family == "spar"]
    assert all(p.axis == 0 for p in ribs) and all(p.axis == 1 for p in spars)   # YZ ribs, XZ spars
    assert [round(p.station, 3) for p in ribs] == [round(0.3 * k, 3) for k in range(1, 14)]
    assert sorted(round(p.station, 3) for p in spars) == [-0.25, 0.0, 0.25]
    rib12 = next(p for p in ribs if abs(p.station - 1.2) < 1e-9)
    assert [pc.role for pc in rib12.pieces] == ["ring_frame"]
    assert rib12.pieces[0].cut_by == ["bottle", "duct"] and len(rib12.pieces[0].holes) == 2
    nose = next(p for p in ribs if abs(p.station - 0.3) < 1e-9)
    assert [pc.role for pc in nose.pieces] == ["full_web"]
    assert rep["layout"]["rib_plane"] == "YZ" and rep["layout"]["ribs"] == len(ribs)


def test_plates_keep_clear_of_systems(built):
    cfg, packing, res, _ = built
    plan = res["plan"]
    for plate in plan.plates:
        for pc in plate.pieces:
            for loop in [pc.outer] + pc.holes:
                P = plate.to3d(loop)
                for ko in plan.keepouts:
                    assert ko.distance(P).min() >= ko.clearance - plan.resolution
                assert packing.grid.sample(packing.phi_inner.astype(float), P).max() < 0.02
    for c in res["report"]["clearances"]["structure_to_subsystems"]:
        assert c["ok"]


def test_solid_is_watertight_and_exported(built):
    cfg, packing, res, out = built
    g = res["report"]["geometry"]
    assert g["watertight"] and g["valid"] and g["free_edges"] == 0 and g["fused"]
    assert g["solids"] == len(_solids(res["shape"])) >= 1
    assert g["mass"] == pytest.approx(cfg.material.density * _props(res["shape"])["volume"])
    assert 0 < g["volume"] < 0.05
    step = out / "baseline_ribs_spars.step"
    assert step.stat().st_size > 10_000
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    assert int(r.ReadFile(str(step))) == 1
    r.TransferRoots()
    back = _props(r.OneShape())
    assert back["volume"] == pytest.approx(g["volume"], rel=1e-4)      # mm round trip
    assert back["centroid"] == pytest.approx(g["cg"], abs=1e-4)


def test_mounts(built):
    rep = built[2]["report"]
    by = {}
    for m in rep["mounts"]:
        by.setdefault((m["type"], m["subsystem"]), []).append(m)
    assert all(m["attached"] for m in rep["mounts"])
    assert len(by[("cradle", "duct")]) >= 4 and len(by[("cradle", "bottle")]) >= 2
    hp = by[("hardpoint", "box")][0]
    assert len(hp["points"]) == 4
    assert {round(p[2], 6) for p in hp["points"]} == {round(0.12 - 0.05, 6)}   # box underside
    lug = by[("clevis", "jack")][0]
    assert lug["pin"][0] == pytest.approx(0.75 + 0.06)        # end away from the anchor
    assert not rep["clearances"]["mount_conflicts"]


def test_verification_json(built):
    cfg, packing, res, out = built
    rep = json.loads((out / "packaging_verification.json").read_text())
    assert rep["format"] == "nurbs-cad.packaging-verification"
    assert rep["config_fingerprint"] == cfg.fingerprint()
    assert rep["ok"] and rep["cg"]["ok"] and rep["containment"]["ok"]
    est = packing.report["structure_estimate"]["webs"]["mass"]
    for new, old in zip(rep["cg"]["states"], packing.report["states"]):
        assert new["mass"] == pytest.approx(old["mass"] - est + rep["geometry"]["mass"])
        I = np.array(new["inertia_cg"])
        assert np.allclose(I, I.T) and (np.linalg.eigvalsh(I) > 0).all()
    assert len(rep["plates"]) == len(res["plan"].plates)


def test_reload_packing_gives_same_frame(built, tmp_path):
    cfg, packing, res, out = built
    again = build_frame(cfg, PackingResult.load(out), out_dir=tmp_path)["report"]
    a = json.loads((out / "packaging_verification.json").read_text())
    for key in ("geometry", "cg", "mounts", "plates"):
        assert json.dumps(again[key], sort_keys=True) == json.dumps(a[key], sort_keys=True)


def test_upper_and_lower_bridge_frames():
    cfg = frame_config(
        subsystems=[{"kind": "avionics", "name": "bay", "density": 300.0, "priority": 1,
                     "min_wall_clearance": 0.01, "position": [2.0, 0.0, 0.0],
                     "envelope": {"shape": "box", "size": [0.5, 0.76, 0.2]}}],
        oml={"kind": "parametric",
             "fuselage": {"length": 4.0, "max_width": 0.8, "max_height": 0.7,
                          "section_exponent": 8}})
    packing = pack(cfg)
    plan = slice_structure(cfg, packing)
    rib = next(p for p in plan.plates if p.family == "rib" and abs(p.station - 2.1) < 1e-9)
    assert sorted(pc.role for pc in rib.pieces) == ["lower_bridge", "upper_bridge"]
    assert all(pc.cut_by == ["bay"] for pc in rib.pieces)
    upper = next(pc for pc in rib.pieces if pc.role == "upper_bridge")
    assert upper.centroid[1] > 0.1


def test_rib_plane_swap():
    cfg = frame_config(grid={"rib_spacing": 0.3, "spar_spacing": 0.25, "rib_plane": "xz"},
                       subsystems=[frame_config().model_dump(mode="json")["subsystems"][0]])
    plan = slice_structure(cfg, pack(cfg))
    assert {p.axis for p in plan.plates if p.family == "rib"} == {1}
    assert sorted(round(p.station, 3) for p in plan.plates if p.family == "rib") == [-0.3, 0.0, 0.3]


def test_cli(tmp_path, capsys):
    cfg = frame_config()
    cfg.to_file(tmp_path / "cfg.json")
    code = main([str(tmp_path / "cfg.json"), "--out", str(tmp_path / "out")])
    assert code == 0 and "watertight True" in capsys.readouterr().out
    assert (tmp_path / "out" / "baseline_ribs_spars.step").is_file()
    assert (tmp_path / "out" / "packing_result.json").is_file()
