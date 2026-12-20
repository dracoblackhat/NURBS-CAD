"""3D blade lofting: sweep, lean, C2 surfaces, blisks and tagged exports (airfoils spec section 4)."""
import json
import struct

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_C2

from propulsion_core import EngineSpec, cad_ocp as cad

STACK = {"fan": dict(sweep=12.0, lean=8.0, bow=0.03), "hpc_stator": dict(lean=-10.0)}


@pytest.fixture(scope="module")
def geom():
    return EngineSpec.preset("adaptive_supersonic").design()["geometry"]


@pytest.fixture(scope="module")
def built(geom):
    """Swept and leaned build: blisks with fillets, flade shroud ring, face rows."""
    return cad.build_parts(geom, "faces", stacking=STACK)


def _row(geom, name, **stacking):
    r = dict(next(q for q in geom["rows"] if q["name"] == name))
    if stacking:
        r["stacking"] = stacking
    return r


def _centroid_at(blade, r_lo, r_hi):
    """Centroid (x, y) of the blade's vertices in a radius band, on the +z blade."""
    v = np.array([p.toTuple() for p in blade.Vertices()])
    return v


def test_stacking_offsets_and_selectors(geom):
    row = _row(geom, "fan_rotor_2", sweep=20.0, lean=10.0, bow=0.05)
    rh = 0.5 * sum(row["r_hub"]) * 1e3
    rt = 0.5 * sum(row["r_tip"]) * 1e3
    dx, dy = cad.stacking_offsets(row, [rh, 0.5 * (rh + rt), rt])
    assert dx[0] == 0 and dy[0] == 0                                    # the root stays put
    assert dx[2] == pytest.approx(np.tan(np.radians(20)) * (rt - rh))
    assert dy[2] == pytest.approx(np.tan(np.radians(10)) * (rt - rh))   # bow vanishes at the tip
    assert dy[1] == pytest.approx(0.5 * dy[2] + 0.05 * (rt - rh))
    g = dict(geom, rows=[dict(r) for r in geom["rows"]])
    notes = cad.apply_stacking(g, {"*": dict(lean=2.0), "rotor": dict(sweep=5.0), "fan": dict(sweep=30.0),
                                   "fan_rotor_1": dict(bow=0.02)})
    rows = {r["name"]: r for r in g["rows"]}
    assert rows["hpc_stator_2"]["stacking"] == dict(lean=2.0)
    assert rows["hpc_rotor_2"]["stacking"] == dict(lean=2.0, sweep=5.0)
    assert rows["fan_rotor_1"]["stacking"] == dict(lean=2.0, sweep=30.0, bow=0.02)
    assert any("sweep moves the tip" in n for n in notes)
    assert "stacking" not in geom["rows"][0]
    with pytest.raises(KeyError):
        cad.apply_stacking(g, {"propeller": dict(sweep=5.0)})
    with pytest.raises(ValueError):
        cad.apply_stacking(g, {"fan": dict(twist=5.0)})
    with pytest.raises(ValueError):
        cad.apply_stacking(g, {"fan": dict(sweep=80.0)})


@pytest.mark.parametrize("name", ["fan_rotor_2", "hpc_stator_3", "lpt_rotor_3"])
def test_swept_leaned_blade_is_a_watertight_c2_solid(geom, name):
    base = cad._blade(_row(geom, name))
    bb0 = base.BoundingBox()
    for st in (dict(sweep=20.0, lean=10.0), dict(sweep=-15.0, lean=-12.0, bow=0.06)):
        row = _row(geom, name, **st)
        b = cad._blade(row)
        assert b.isValid() and len(b.Solids()) == 1 and len(b.Shells()) == 1 and b.Shells()[0].wrapped.Closed()
        assert b.Volume() == pytest.approx(base.Volume(), rel=0.12)
        bb = b.BoundingBox()
        h = (0.5 * sum(row["r_tip"]) - 0.5 * sum(row["r_hub"])) * 1e3
        sx = np.tan(np.radians(st["sweep"])) * h
        # the tip moves axially by the sweep, the root stays where it was
        if sx > 0:
            assert bb.xmax - bb0.xmax == pytest.approx(sx, rel=0.25) and abs(bb.xmin - bb0.xmin) < 0.15 * abs(sx)
        else:
            assert bb.xmin - bb0.xmin == pytest.approx(sx, rel=0.25) and abs(bb.xmax - bb0.xmax) < 0.15 * abs(sx)
        sides = 0
        for f in b.Faces():
            a = BRepAdaptor_Surface(f.wrapped)
            if a.GetType() == GeomAbs_BSplineSurface:
                bs = a.BSpline()
                assert int(bs.Continuity()) >= int(GeomAbs_C2)            # C2 NURBS side surfaces
                assert bs.UDegree() >= 3 and bs.VDegree() >= 3
                sides += 1
        assert sides == cad.SPLIT
    # twist: the hub and tip sections sit at different stagger angles
    secs = cad.row_sections(_row(geom, name))
    assert abs(secs[0]["stagger"] - secs[-1]["stagger"]) > 3.0


def test_section_curves(geom):
    q = cad.row_sections(_row(geom, "fan_rotor_2"))[2]
    kw = dict(family=q["family"], params=q["params"], mix=q["mix"])
    wi = cad._section(60.0, q["stagger"], q["camber"], q["tc"], 300.0, 10.0, curve="interpolate", **kw)
    wf = cad._section(60.0, q["stagger"], q["camber"], q["tc"], 300.0, 10.0, curve="points_to_bspline", **kw)
    for w in (wi, wf):
        assert w.IsClosed() and len(w.Edges()) == cad.SPLIT
        for e in w.Edges():
            c = BRepAdaptor_Curve(e.wrapped)
            assert c.Degree() == 3 and int(c.Continuity()) >= int(GeomAbs_C2)   # cubic, C2 inside every edge
    import cadquery as cq
    ai, af = cq.Face.makeFromWires(wi).Area(), cq.Face.makeFromWires(wf).Area()
    assert af == pytest.approx(ai, rel=5e-4)                              # the fit lies on the loop
    assert sum(e.Length() for e in wf.Edges()) == pytest.approx(sum(e.Length() for e in wi.Edges()), rel=1e-4)
    # corners between edges are tangent continuous
    def corner_angles(w):
        ends = []
        for e in w.Edges():
            ends += [(e.startPoint(), e.tangentAt(0.0)), (e.endPoint(), e.tangentAt(1.0))]
        out = []
        for i, (p, t) in enumerate(ends):
            for q, u in ends[i + 1:]:
                if (p - q).Length < 1e-6:
                    out.append(t.cross(u).Length)                      # sine of the angle between the tangent lines
        return out
    ci, cf = corner_angles(wi), corner_angles(wf)
    assert len(ci) == len(cf) == cad.SPLIT
    assert max(ci) < 1e-6                                              # periodic spline: smooth all the way round
    assert max(cf) < 2e-2                                              # fitted curve: the seam is smooth to the fit tolerance
    # shifted section
    ws = cad._section(60.0, q["stagger"], q["camber"], q["tc"], 300.0, 10.0, y_mid=7.0, **kw)
    assert ws.Center().y - wi.Center().y == pytest.approx(7.0, abs=1e-6)
    with pytest.raises(ValueError):
        cad._section(60.0, 10.0, 10.0, 0.05, 300.0, 0.0, curve="polyline")
    b = cad._blade(_row(geom, "hpc_stator_3", sweep=10.0, lean=-8.0), curve="points_to_bspline")
    assert b.isValid() and b.Volume() == pytest.approx(cad._blade(_row(geom, "hpc_stator_3", sweep=10.0, lean=-8.0)).Volume(), rel=0.03)


def test_swept_blisks_shroud_and_checks(geom, built):
    by = {p.name: p for p in built}
    checks = {c["name"]: c for c in cad.check_parts(built)}
    assert all(c["watertight"] for c in checks.values())
    for name in ("adaptive_fan_1", "fan_blisk_1", "hpc_blisk_1"):
        p = by[name]
        assert p.meta["kind"] == "blisk" and len(p.shape.Solids()) == 1 and p.shape.isValid()
        assert p.meta["root_fillet_mm"] and p.meta["root_fillet_mm"] > 0      # monolithic, filleted roots
    assert by["fan_blisk_1"].meta["stacking"] == STACK["fan"] and by["hpc_blisk_1"].meta["stacking"] == {}
    assert by["adaptive_fan_1"].meta["tip_shroud"]                            # flade ring fused on the swept tips
    assert "adaptive_fan_2_shroud" in by
    # the swept blisk reaches further downstream than the unswept one would
    row = next(r for r in geom["rows"] if r["name"] == "fan_rotor_1")
    h = (0.5 * sum(row["r_tip"]) - 0.5 * sum(row["r_hub"])) * 1e3
    plain = cad._blade(dict(row))
    assert by["fan_blisk_1"].shape.BoundingBox().xmax > plain.BoundingBox().xmax + 0.5 * np.tan(np.radians(12)) * h


def test_tags_and_tagged_exports(geom, built, tmp_path):
    tags = {t["name"]: t for t in cad.part_tags(built, geom)}
    fb = tags["fan_blisk_1"]
    assert fb["aero_structural"]["rotating"] and fb["aero_structural"]["mrf_zone"] == "rotor_lp"
    assert fb["aero_structural"]["rpm"] == pytest.approx(geom["summary"]["rpm_lp"])
    assert fb["aero_structural"]["omega"] == pytest.approx(geom["summary"]["rpm_lp"] * 2 * np.pi / 60)
    assert fb["aero_structural"]["structural"]["density"] > 4000 and fb["cem"]["included"]
    assert tags["hpc_blisk_1"]["aero_structural"]["mrf_zone"] == "rotor_hp"
    assert not tags["core_casing"]["aero_structural"]["rotating"] and tags["core_casing"]["aero_structural"]["patch_type"] == "wall"
    assert "intake" in tags["intake_lip"]["cem"]["regions"] and "nozzle" in tags["nozzle_exit"]["cem"]["regions"]
    out = cad.export_tagged(built, tmp_path / "x", geom)
    # CEM file: labelled bodies
    cem = cad.read_step_labels(out["cem"])
    assert {"intake_lip", "fan_blisk_1", "adaptive_fan_1", "core_casing", "third_stream_shroud", "nozzle_exit"} <= set(cem)
    aero = cad.read_step_labels(out["aero_structural"])
    assert set(cem) <= set(aero)
    # GLB nodes carry the tags
    gt = cad.read_glb_tags(out["glb"])
    assert gt["fan_blisk_1"]["aero_structural"]["mrf_zone"] == "rotor_lp" and gt["fan_blisk_1"]["cem"]["included"]
    blade_nodes = [k for k in gt if k.endswith("_001")]
    assert blade_nodes and gt[blade_nodes[0]]["part"] == blade_nodes[0][:-4]
    raw = out["glb"].read_bytes()
    assert struct.unpack_from("<I", raw, 8)[0] == len(raw)                   # header length still right
    # OpenFOAM surface set in metres
    of = out["openfoam"]
    stl = of / "constant" / "triSurface" / "fan_blisk_1.stl"
    assert stl.exists() and (of / "constant" / "triSurface" / "core_casing.stl").exists()
    data = stl.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    assert n > 1000 and len(data) == 84 + 50 * n
    v = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"]
    bb = built[[p.name for p in built].index("fan_blisk_1")].shape.BoundingBox()
    assert v[..., 0].max() == pytest.approx(bb.xmax / 1e3, abs=2e-3) and np.abs(v).max() < 5.0   # metres
    geo = (of / "system" / "snappyHexMeshDict.geometry").read_text()
    assert "fan_blisk_1.stl { type triSurfaceMesh; name fan_blisk_1; }" in geo
    mrf = (of / "constant" / "MRFProperties.zones").read_text()
    assert "rotor_lp" in mrf and "rotor_hp" in mrf and f"{geom['summary']['rpm_lp'] * 2 * np.pi / 60:.4f}" in mrf
    tj = json.loads((of / "tags.json").read_text())
    assert tj["units"] == "m" and len(tj["parts"]) == len(built)
