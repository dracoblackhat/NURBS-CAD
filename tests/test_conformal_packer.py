import json
import math

import numpy as np
import pytest

from structural_packaging.geometry import oml_mesh, voxel
from structural_packaging.packaging.conformal_packer import pack
from structural_packaging.packaging.primitives import RigidShape
from structural_packaging.schemas import BoxEnvelope, CylinderEnvelope, PipelineConfig


def base_config(**over):
    cfg = {
        "name": "fuselage_only",
        "oml": {"kind": "parametric",
                "fuselage": {"length": 4.0, "max_width": 0.8, "max_height": 0.7,
                             "section_exponent": 2.5}},
        "cg": {"cg_target": [2.05, 0.0, 0.0], "tolerance": [0.04, 0.03, 0.06]},
        "subsystems": [
            {"kind": "fuel_tank", "name": "tank", "target_volume": 0.20, "priority": 1,
             "min_wall_clearance": 0.01, "cells": 2},
            {"kind": "avionics", "name": "box", "density": 1500.0, "priority": 2,
             "min_wall_clearance": 0.02, "min_service_clearance": 0.03,
             "envelope": {"shape": "box", "size": [0.3, 0.25, 0.15]}},
        ],
        "grid": {"rib_spacing": 0.3, "spar_spacing": 0.4},
        "material": "Al 7075-T6",
        "load_cases": [{"name": "pull_up", "load_factor": [0, 0, 6]}],
        "manufacturing": {"process": "cnc_5axis", "min_strut_thickness": 0.001,
                          "target_mass_reduction": 0.3},
        "packaging": {"solve_voxels": 30000, "export_voxels": 90000, "z_refinement": 1.0,
                      "max_evaluations": 1500},
    }
    cfg.update(over)
    return PipelineConfig.model_validate(cfg)


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    out = tmp_path_factory.mktemp("pack")
    return pack(base_config(), out_dir=out), out


def test_sphere_sdf_and_volume():
    th = np.linspace(0, np.pi, 41)
    ph = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    secs = [np.column_stack([np.full(80, -np.cos(t)), np.sin(t) * np.cos(ph),
                             np.sin(t) * np.sin(ph)]) for t in th]
    V, F = oml_mesh._loft(secs, False, False)
    g = voxel.make_grid([-1, -1, -1], [1, 1, 1], 60_000)
    sd = voxel.mesh_sdf(g, V, F, band=0.3)
    X, Y, Z = g.coords()
    exact = np.sqrt(X**2 + Y**2 + Z**2) - 1
    near = np.abs(exact) < 0.3
    assert np.abs(sd - exact)[near].max() < 0.01
    vol = voxel.occupancy(sd, voxel.interface_width(g, sd)).sum() * g.cell_volume
    assert vol == pytest.approx(4 / 3 * math.pi, rel=0.01)
    iso = voxel.isosurface(g, sd)
    assert voxel.mesh_volume(*iso) == pytest.approx(4 / 3 * math.pi, rel=0.02)


def test_wing_mesh_volume():
    from structural_packaging.schemas import SweptWing
    w = SweptWing(span=4.0, root_chord=1.0, root_airfoil="naca0012", n_sections=2)
    V, F = oml_mesh.wing_mesh(w)
    assert voxel.mesh_volume(V, F) == pytest.approx(0.685 * 0.12 * 4.0, rel=0.02)
    assert V[:, 1].min() == pytest.approx(-2.0) and V[:, 1].max() == pytest.approx(2.0)


@pytest.mark.parametrize("env", [
    BoxEnvelope(size=(0.4, 0.2, 0.1)),
    CylinderEnvelope(diameter=0.3, length=1.0),
    CylinderEnvelope(diameter=0.3, length=1.0, end_caps="hemispherical", axis="y"),
])
def test_primitives(env):
    s = RigidShape(env)
    V, F = s.mesh(n_theta=96)
    assert voxel.mesh_volume(V, F) == pytest.approx(env.volume, rel=0.01)
    assert np.abs(s.sdf_points(s.surface_points(), (0, 0, 0))).max() < 1e-9
    P = s.volume_points(20)
    assert (s.sdf_points(P, (0, 0, 0)) < 0).all()
    assert np.abs(P.mean(axis=0)).max() < 1e-9
    assert s.grown(0.05).sdf_points(s.surface_points(), (0, 0, 0)).max() == pytest.approx(-0.05)


def test_pack_converges_on_cg(packed):
    res, _ = packed
    rep = res.report
    assert rep["converged"] and rep["checks"]["ok"]
    assert [s["fill"] for s in rep["states"]] == [0.0, 1.0]
    for st in rep["states"]:
        assert st["within_tolerance"]
        I = np.array(st["inertia_cg"])
        assert np.allclose(I, I.T) and (np.linalg.eigvalsh(I) > 0).all()
    full, empty = rep["states"][1], rep["states"][0]
    fuel = 804.0 * 0.20 * 0.97
    assert full["mass"] - empty["mass"] == pytest.approx(fuel, rel=2e-3)


def test_volume_split_and_conformity(packed):
    res, _ = packed
    tank = next(s for s in res.report["subsystems"] if s["name"] == "tank")
    assert tank["volume"] == pytest.approx(0.20, rel=2e-3)
    assert len(tank["cells"]) == 2
    assert sum(c["volume"] for c in tank["cells"]) == pytest.approx(0.20, rel=2e-3)
    assert sum(c["share"] for c in tank["cells"]) == pytest.approx(1.0)
    i = res.names.index("tank") + 1
    # the tank never crosses the inner mould line less its wall clearance
    assert res.phi_inner[res.labels == i].max() <= -0.01 + 0.5 * res.grid.h
    assert (res.phi_inner[res.keepout > 0] <= 1e-6).all()
    V, F = res.meshes["tank"]["body"]
    assert voxel.mesh_volume(V, F) == pytest.approx(0.20, rel=0.06)
    Vk, Fk = res.meshes["tank"]["keepout"]
    assert voxel.mesh_volume(Vk, Fk) > voxel.mesh_volume(V, F)


def test_rigid_clearances(packed):
    res, _ = packed
    box = next(s for s in res.report["subsystems"] if s["name"] == "box")
    wall = next(c for c in res.report["checks"]["containment"] if c["name"] == "box")
    assert wall["wall_gap"] >= 0.02 - 0.1 * min(res.grid.spacing)
    gap = next(c for c in res.report["checks"]["clearances"] if {c["a"], c["b"]} == {"tank", "box"})
    assert gap["gap"] >= 0.03 - 1e-3
    assert box["mass_properties"][0]["mass"] == pytest.approx(1500 * 0.3 * 0.25 * 0.15, rel=1e-6)
    assert box["mass_properties"][0]["cg"] == pytest.approx(box["position"], abs=1e-9)


def test_export_files(packed):
    res, out = packed
    rep = json.loads((out / "packing_result.json").read_text())
    assert rep["format"] == "nurbs-cad.packing"
    assert rep["config_fingerprint"] == base_config().fingerprint()
    for name in ("tank.stl", "tank_keepout.stl", "box.stl", "box_keepout.stl",
                 "inner_mould_line.stl", "packing_fields.npz"):
        assert (out / name).stat().st_size > 84
    f = np.load(out / "packing_fields.npz")
    assert list(f["names"]) == res.names and f["labels"].shape == res.grid.shape


def test_deterministic(packed, tmp_path):
    res, out = packed
    pack(base_config(), out_dir=tmp_path)
    for name in ("packing_result.json", "tank.stl", "box.stl"):
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes()


def test_reports_infeasible_cg():
    cfg = base_config(cg={"cg_target": [0.5, 0.0, 0.0], "tolerance": 0.01},
                      packaging={"solve_voxels": 20000, "export_voxels": 20000,
                                 "z_refinement": 1.0, "max_evaluations": 150})
    rep = pack(cfg).report
    assert not rep["converged"]
    assert not all(s["within_tolerance"] for s in rep["states"])


def test_duct_and_step_oml(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.gp import gp_Pnt
    w = STEPControl_Writer()
    w.Transfer(BRepPrimAPI_MakeBox(gp_Pnt(0, -400, -200), 2000.0, 800.0, 400.0).Shape(),
               STEPControl_AsIs)
    w.Write(str(tmp_path / "hull.step"))
    cfg = base_config(
        oml={"kind": "file", "path": "hull.step", "unit": "mm"},
        cg={"cg_target": [1.0, 0.0, 0.0], "tolerance": [0.05, 0.03, 0.06]},
        subsystems=[
            {"kind": "duct", "name": "duct", "target_volume": 0.03, "priority": 1,
             "min_wall_clearance": 0.005, "inlet": [0.1, 0.0, -0.08], "outlet": [1.9, 0.0, -0.08],
             "min_diameter": 0.12},
            {"kind": "fuel_tank", "name": "tank", "target_volume": 0.15, "priority": 2,
             "min_wall_clearance": 0.01, "min_service_clearance": 0.02},
        ])
    res = pack(cfg, base_dir=tmp_path)
    rep = res.report
    assert rep["converged"]
    duct = rep["subsystems"][0]
    assert duct["name"] == "duct" and duct["volume"] == pytest.approx(0.03, rel=2e-3)
    assert duct["cells"][0]["radius"] == pytest.approx(math.sqrt(0.03 / (math.pi * 1.8)), rel=0.08)
    gap = next(c for c in rep["checks"]["clearances"] if {c["a"], c["b"]} == {"duct", "tank"})
    assert gap["ok"]
    # skin offset: inner volume of the box hull
    inner = (res.phi_inner <= 0).sum() * res.grid.cell_volume
    t = cfg.grid.skin_thickness
    assert inner == pytest.approx((2 - 2 * t) * (0.8 - 2 * t) * (0.4 - 2 * t), rel=0.08)
