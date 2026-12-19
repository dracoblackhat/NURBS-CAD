"""Spec section 4: parametric NURBS CAD generator (propulsion_core.cad_ocp)."""
import math

import numpy as np
import pytest

from propulsion_core import EngineSpec

cq = pytest.importorskip("cadquery")
from propulsion_core import cad_ocp as cad  # noqa: E402

LABELS = {"intake_lip", "fan_blisk_1", "adaptive_fan_1", "core_casing", "bypass_duct_2",
          "third_stream_shroud", "vabi_splitter", "nozzle_exit"}


def test_module_alias():
    from propulsion_core import cad as old
    assert old is cad


@pytest.mark.parametrize("family", ["naca", "naca65", "cda", "dca", "mca", "turbine"])
def test_sections_are_smooth_closed_curves(family):
    w = cad._section(100.0, 30.0, 35.0, 0.08, 0.0, 0.0, family=family)
    assert w.IsClosed() and len(w.Edges()) == cad.SPLIT
    edges, chain = w.Edges(), []
    cur = edges[0]
    for _ in edges:                 # walk the loop edge by edge
        chain.append(cur)
        end = cur.positionAt(1)
        cur = min(edges, key=lambda e: (e.positionAt(0) - end).Length)
    pts = np.array([e.positionAt(t).toTuple()[:2] for e in chain for t in np.linspace(0, 1, 200, endpoint=False)])
    # rotate back to the chord frame: chord as asked, thickness of tc = 0.08 on top of the camber rise
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    x, y = c * pts[:, 0] + s * pts[:, 1], -s * pts[:, 0] + c * pts[:, 1]
    assert x.max() - x.min() == pytest.approx(100.0, rel=0.02)
    assert 8.0 < y.max() - y.min() < 8.0 + 100 * math.tan(math.radians(35) / 4) * 1.6
    # stacked on the centroid
    face = cq.Face.makeFromWires(w)
    assert abs(face.Center().x) < 0.05 and abs(face.Center().y) < 0.05
    # no self-intersection: the turning angle of the loop adds up to one turn
    d = np.diff(np.vstack([pts, pts[:2]]), axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.angle(np.exp(1j * np.diff(ang)))
    assert abs(abs(turn.sum()) - 2 * math.pi) < 1e-6 and np.abs(turn).max() < 0.6
    with pytest.raises(ValueError):
        cad._section(100.0, 30.0, 35.0, 0.08, 0.0, 0.0, family="biconvex")


@pytest.fixture(scope="module")
def engine():
    spec = EngineSpec.preset("adaptive_supersonic").model_copy(update=dict(blisk_stages=["fan_1"]))
    g = spec.design()["geometry"]
    return g, cad.build_parts(g, "faces")


@pytest.mark.parametrize("family", ["auto", "naca", "dca"])
def test_blade_loft_follows_span_angles(engine, family):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    g, _ = engine
    row = next(r for r in g["rows"] if r["name"] == "fan_rotor_2")
    blade = cad._blade(row, family)
    assert blade.isValid() and len(blade.Solids()) == 1 and blade.Volume() > 0
    side = [BRepAdaptor_Surface(f.wrapped) for f in blade.Faces()]
    side = [a for a in side if a.GetType() == GeomAbs_BSplineSurface]
    # one smooth NURBS surface through the five stations (not ruled), split along the span only
    assert len(side) == cad.SPLIT and all(a.NbVPoles() == 5 and a.VDegree() >= 3 for a in side)
    # twist: the chord direction at 15 % and 85 % span differs by the free-vortex stagger change
    secs = cad.row_sections(row, family)
    rr = np.array([q["r"] for q in secs])

    def chord_angle(z):
        sec = blade.intersect(cq.Face.makePlane(4000, 4000, cq.Vector(row["x0"] * 1000, 0, z), cq.Vector(0, 0, 1)))
        p = np.array([v.toTuple()[:2] for e in sec.Edges() for v in [e.positionAt(t) for t in np.linspace(0, 1, 80)]])
        i, j = np.unravel_index(np.argmax(np.linalg.norm(p[:, None] - p[None], axis=2)), (len(p), len(p)))
        dx, dy = np.abs(p[i] - p[j])
        return math.degrees(math.atan2(dy, dx))
    for f in (0.2, 0.8):
        z = rr[0] + f * (rr[-1] - rr[0])
        want = abs(float(np.interp(z, rr, [q["stagger"] for q in secs])))
        assert chord_angle(z) == pytest.approx(want, abs=2.5)


def test_parts_and_shroud_rings(engine):
    g, parts = engine
    rep = cad.check_parts(parts)
    assert all(r["watertight"] for r in rep), [r["name"] for r in rep if not r["watertight"]]
    by = {p.name: p for p in parts}
    assert LABELS <= set(by)
    assert by["fan_blisk_1"].meta["root_fillet_mm"] > 0 and by["adaptive_fan_1"].count > 1
    # shroud ring sits at the blade tips of its adaptive stage, inside the casing
    for k in (1, 2):
        ring = by[f"adaptive_fan_{k}_shroud"].shape.BoundingBox()
        row = next(r for r in g["rows"] if r["name"] == f"adaptive_fan_rotor_{k}")
        assert ring.ymax < max(row["r_tip"]) * 1000 and ring.ymax > 0.95 * min(row["r_tip"]) * 1000
        assert ring.xmin >= row["x0"] * 1000 - 0.1 * row["cax"] * 1000
    # blades reach into the ring: blade and ring overlap
    blade = by["adaptive_fan_1"].shape
    assert blade.intersect(by["adaptive_fan_1_shroud"].shape).Volume() > 0
    # liner is a hollow annular shell between the core casing and the centrebody
    assert by["combustor_liner"].meta["kind"] == "body" and by["vabi_splitter"].meta["vabi_open"] == pytest.approx(1.0)


def test_labelled_step_for_cem(engine, tmp_path):
    g, parts = engine
    f = cad.export_step_labeled(parts, tmp_path / "engine_cem.step")
    labels = cad.read_step_labels(f)
    assert LABELS - {"adaptive_fan_1"} <= set(labels) and "adaptive_fan_1_001" in labels
    assert len(labels) == len(set(labels))
    bodies = cad.read_step_bodies(f)
    assert [n for n, _ in bodies] == labels and all(s.isValid() for _, s in bodies)
    by = {p.name: p for p in parts}
    got = dict(bodies)
    for name in ("intake_lip", "nozzle_exit", "fan_blisk_1", "third_stream_shroud"):
        assert got[name].Volume() == pytest.approx(by[name].shape.Volume(), rel=1e-3)
    # region files: intake has the lip and first fan stage, not the nozzle
    fi = cad.export_step_labeled(parts, tmp_path / "intake.step", region="intake", blades="none")
    li = cad.read_step_labels(fi)
    assert "intake_lip" in li and "nozzle_exit" not in li and "third_stream_shroud" in li
    fn = cad.export_step_labeled(parts, tmp_path / "nozzle.step", region="nozzle")
    ln = cad.read_step_labels(fn)
    assert {"nozzle_exit", "vabi_splitter", "tail_cone"} <= set(ln) and "intake_lip" not in ln
    assert any(n.startswith("lpt_rotor_") for n in ln)
    # the CEM importer takes the file as NURBS patches
    from cem_shape_opt import cad_io
    model = cad_io.load_cad(str(fi))
    assert len(model.patches) >= 3 * len(li)
    with pytest.raises(ValueError):
        cad.select_parts(parts, region="wing")


def test_multi_part_stl_and_part_store(engine, tmp_path):
    g, parts = engine
    walls = [p for p in parts if p.meta["kind"] == "body"]
    files = cad.export_stl_parts(walls, tmp_path / "stl")
    assert sorted(f.name for f in files) == sorted(f"{p.name}.stl" for p in walls)
    assert all(f.stat().st_size > 1000 and f.read_bytes()[:5] != b"solid" for f in files)
    back = cad.load_parts(cad.save_parts(walls, tmp_path / "parts"))
    assert [p.name for p in back] == [p.name for p in walls]
    assert back[0].shape.Volume() == pytest.approx(walls[0].shape.Volume(), rel=1e-9)
    assert back[0].meta == walls[0].meta


def test_dca_engine_builds():
    g = EngineSpec.preset("subsonic_cruise").model_copy(update=dict(blisk_stages=[])).design()["geometry"]
    parts = cad.build_parts(g, "faces", airfoil="dca")
    assert all(r["watertight"] for r in cad.check_parts(parts))
    assert all(p.meta.get("airfoil", "dca") == "dca" and set(p.meta.get("families", ["dca"])) == {"dca"} for p in parts)
    with pytest.raises(ValueError):
        cad.build_parts(g, "faces", airfoil="clark-y")


def test_three_stream_shrouds_are_concentric(engine):
    """Core casing, second bypass duct and third-stream shroud are coaxial rings nested in that order."""
    g, parts = engine
    by = {p.name: p for p in parts}
    names = ("core_casing", "bypass_duct_2", "third_stream_shroud")
    box = {n: by[n].shape.BoundingBox() for n in names}
    x = 0.5 * (max(b.xmin for b in box.values()) + min(b.xmax for b in box.values()))   # station inside all three
    rings = []
    for n in names:
        bb = box[n]
        assert abs(bb.ymin + bb.ymax) < 0.5 and abs(bb.zmin + bb.zmax) < 0.5, n      # centred on the engine axis [mm]
        sec = by[n].shape.intersect(cq.Face.makePlane(4000, 4000, cq.Vector(x, 0, 0), cq.Vector(1, 0, 0)))
        r = [math.hypot(v.Y, v.Z) for v in sec.Vertices()]
        assert sec.Area() == pytest.approx(math.pi * (max(r) ** 2 - min(r) ** 2), rel=1e-3), n   # a full annulus
        rings.append((min(r), max(r)))
    (c0, c1), (b0, b1), (t0, t1) = rings
    assert 0 < c0 < c1 < b0 < b1 < t0 < t1
    # the gaps are the second and third stream channels of the throughflow
    assert b0 - c1 > 0.01 * 1000 and t0 - b1 > 0.003 * 1000
