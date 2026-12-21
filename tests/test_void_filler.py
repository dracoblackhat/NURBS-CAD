import json

import numpy as np
import pytest

pytest.importorskip("OCP")

from structural_packaging.geometry.voxel import VoxelGrid  # noqa: E402
from structural_packaging.packaging import void_filler as vf  # noqa: E402
from structural_packaging.schemas.subsystems import BoxEnvelope, CylinderEnvelope  # noqa: E402

from test_conformal_packer import base_config  # noqa: E402


def test_growth_needs_an_opening():
    body = np.zeros((40, 20, 20), bool)
    body[4:10, 6:14, 6:14] = True
    wall = np.zeros_like(body)
    wall[18:21] = True                                  # a web with clearance
    allowed = ~wall
    lab, level, n = vf._grow_cells(body, allowed | body, 60)
    assert n == 1 and not (lab[21:] > 0).any()          # blocked by the solid web
    allowed[18:21, 8:12, 8:12] = True                   # a pocket
    lab, level, n = vf._grow_cells(body, allowed | body, 60)
    assert (lab[21:] > 0).all()
    # layers count travel along the free path: the far side is reached through the pocket
    assert level[25, 10, 10] == 25 - 9
    assert level[25, 0, 0] > level[25, 10, 10]
    assert (level[body] == 0).all()


def test_faceted_and_rigid_solids():
    g = VoxelGrid((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), (40, 30, 30))
    m = np.zeros(g.shape, bool)
    m[5:15, 8:22, 8:22] = True
    m[22:34, 8:22, 8:22] = True
    solids = vf._faceted_solid(*vf._mesh_of(g, m))
    assert len(solids) == 2
    vols = sorted(vf.nf._props(s)["volume"] for s in solids)
    assert vols[0] == pytest.approx(0.1 * 0.14 * 0.14, rel=0.15) and vols[0] > 0
    assert vf._closed(vf.nf._compound(solids))["watertight"]
    box = vf._rigid_solid(BoxEnvelope(size=(0.3, 0.2, 0.1)), (1.0, 0.0, 0.0))
    assert vf.nf._props(box)["volume"] == pytest.approx(0.006)
    env = CylinderEnvelope(diameter=0.2, length=0.6, end_caps="hemispherical")
    cap = vf._rigid_solid(env, (0.0, 0.0, 0.0))
    assert vf.nf._props(cap)["volume"] == pytest.approx(env.volume, rel=1e-6)
    assert vf._closed(cap)["watertight"]
    flat = CylinderEnvelope(diameter=0.2, length=0.6, axis="y")
    assert vf.nf._props(vf._rigid_solid(flat, (0, 0, 0)))["volume"] == pytest.approx(flat.volume)


def _cell(x, layers=6, v0=0.05, dv=0.004):
    V = v0 + dv * np.arange(layers + 1)
    M = np.outer(V, [x, 0.0, 0.0])
    return {"V": V, "M": M, "max_level": layers, "available": float(V[-1])}


def test_levels_respect_cg():
    cfg = base_config(cg={"cg_target": [2.0, 0.0, 0.0], "tolerance": [0.02, 0.05, 0.05]})
    tank = cfg.subsystem("tank")
    states = [{"fill": 1.0, "constrained": True, "mass": 300.0,
               "moment": 300.0 * np.array([2.0, 0.0, 0.0])}]
    target, tol = np.array(cfg.cg.cg_target), np.array(cfg.cg.tolerance)
    # symmetric cells about the target: everything fits
    cells = [(tank, _cell(1.0)), (tank, _cell(3.0))]
    lv, info = vf._choose_levels(cfg, cells, states)
    assert lv == [6, 6] and info["method"] == "all cells at their cap"
    # a cell far aft alone would pull the CG out: it is held back, the forward one is not
    cells = [(tank, _cell(2.0)), (tank, _cell(4.0, dv=0.002))]
    lv, info = vf._choose_levels(cfg, cells, states)
    dV, worst, st = vf._evaluate(lv, cells, states, target, tol)
    assert lv[0] == 6 and 0 < lv[1] < 6
    assert worst <= cfg.void_fill.cg_margin + 1e-9 and st[0]["within_tolerance"]
    full = vf._evaluate([6, 6], cells, states, target, tol)
    assert full[1] > cfg.void_fill.cg_margin                 # the cap alone was not feasible
    more = lv.copy()
    more[1] += 1
    assert vf._evaluate(more, cells, states, target, tol)[1] > cfg.void_fill.cg_margin
    assert vf._choose_levels(cfg, cells, states)[0] == lv    # deterministic


def test_void_fill(pipeline):
    cfg, frame, domains, top, rec, out, packing = pipeline
    from structural_packaging.topopt import simp
    res = vf.fill_voids(cfg, packing, frame, simp.load_density(out), rec["report"], out_dir=out)
    rep = res["report"]
    assert rep["format"] == "nurbs-cad.void-fill" and rep["config_fingerprint"] == cfg.fingerprint()
    assert rep["expanded_subsystems"] == ["tank"]
    tank = rep["subsystems"][0]
    assert 1.0 < tank["expansion"] <= 1.3 + 1e-6
    assert rep["volume_after"] > rep["volume_before"] and rep["volume_gain"] > 0
    assert tank["min_gap_to_structure"] >= tank["clearance"]         # clear of the new struts
    assert tank["max_outside_wall_offset"] == 0.0                     # inside the mould line
    assert tank["opened_void_volume"] > 0
    assert rep["web_material_removed"] > 0
    assert rep["cg"]["ok"] and all(s["within_tolerance"] for s in rep["cg"]["states"]
                                   if s["constrained"])
    full = next(s for s in rep["cg"]["states"] if s["fill"] == 1.0)
    before = next(s for s in rep["cg"]["states_before"] if s["fill"] == 1.0)
    assert full["mass"] - before["mass"] == pytest.approx(tank["content_mass_gain_full"], rel=1e-6)
    # the grown body stays clear of the other subsystems
    ex = res["expansions"][0]
    grown = np.argwhere(ex["keep"] & ~ex["body0"])
    P = np.array(ex["grid"].origin) + grown * ex["grid"].spacing[0]
    for ko in frame["plan"].keepouts:
        if ko.name != "tank":
            assert ko.distance(P).min() >= max(ko.clearance, ex["clearance"])
    step = rep["step"]
    assert step["watertight"] and step["solids"] >= len(cfg.subsystems)
    assert {i["name"] for i in step["items"]} == {s.name for s in cfg.subsystems}
    assert (out / "expanded_systems.step").read_text(errors="ignore").startswith("ISO-10303-21")
    assert (out / "tank_expanded.stl").stat().st_size > 1000
    assert json.loads((out / "void_fill_report.json").read_text())["ok"] == rep["ok"]
