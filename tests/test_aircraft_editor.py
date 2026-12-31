"""Aircraft editor back end: IR, compiler, face resolver, exporters, API."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("fastapi")

from aircraft_editor import face_resolver as fr  # noqa: E402
from aircraft_editor import occ_utils as ou  # noqa: E402
from aircraft_editor import ocp_compiler as oc  # noqa: E402
from aircraft_editor import profiles as pf  # noqa: E402
from aircraft_editor import solver_exporters as se  # noqa: E402
from aircraft_editor.defaults import default_ir  # noqa: E402
from aircraft_editor.glb import read_glb  # noqa: E402
from aircraft_editor.ir import AirfoilSpec, SuperellipseParams, load_ir  # noqa: E402
from cem_shape_opt import cad_io  # noqa: E402


def small_ir(**extra):
    """Fuselage + wing: quick to compile, still has chines, a flap and imprinted zones."""
    d = json.loads(default_ir().model_dump_json())
    d["components"] = [c for c in d["components"] if c["id"] in ("fuselage", "wing")]
    d["keep_ins"] = []
    d["zone_rules"] = [r for r in d["zone_rules"] if r["component_id"] in ("fuselage", "wing")]
    d.update(extra)
    return load_ir(d)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return se.build(default_ir(), tmp_path_factory.mktemp("build"))


# ------------------------------------------------------------------------ IR


def test_ir_round_trip_and_no_face_indices():
    ir = default_ir()
    text = ir.model_dump_json()
    assert load_ir(json.loads(text)) == ir
    assert "face_index" not in text and "face_indices" not in text


def test_ir_rejects_bad_graphs():
    d = json.loads(default_ir().model_dump_json())
    bad = json.loads(json.dumps(d))
    bad["components"][1]["id"] = "fuselage"
    with pytest.raises(ValueError, match="duplicate ids"):
        load_ir(bad)
    bad = json.loads(json.dumps(d))
    intake = next(c for c in bad["components"] if c["id"] == "intake")
    nozzle = next(c for c in bad["components"] if c["id"] == "nozzle")
    intake["parent_id"], nozzle["parent_id"] = "nozzle", "intake"
    intake["socket_name"] = nozzle["socket_name"] = None
    with pytest.raises(ValueError, match="cycle"):
        load_ir(bad)
    bad = json.loads(json.dumps(d))
    bad["components"][0]["stations"][2]["x"] = 0.5
    with pytest.raises(ValueError, match="increasing x"):
        load_ir(bad)
    bad = json.loads(json.dumps(d))
    bad["schema_version"] = "9.0"
    with pytest.raises(ValueError, match="unsupported"):
        load_ir(bad)


# ------------------------------------------------------------------ profiles


def test_superellipse_and_chine():
    pts, sharp = pf.superellipse_loop(32, SuperellipseParams(width=2.0, height=1.0, n_top=2.0, n_bottom=2.0))
    assert not sharp.any()
    assert np.allclose((pts[:, 0] / 1.0) ** 2 + (pts[:, 1] / 0.5) ** 2, 1.0)
    assert np.allclose(pts[0], (0, 0.5)) and np.allclose(pts[8], (1.0, 0)) and np.allclose(pts[16], (0, -0.5))
    pts, sharp = pf.superellipse_loop(32, SuperellipseParams(width=2.0, height=1.0, chine_angle_deg=60.0))
    assert list(np.nonzero(sharp)[0]) == [8, 24]
    # the skins meet at the chine under the requested included angle
    q = 1.0 * np.tan(np.radians(30.0)) / 0.5
    slope = 0.5 * q / 1.0
    assert np.isclose(2 * np.degrees(np.arctan(slope)), 60.0)


def test_airfoils():
    up, lo, sharp = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="0012"), 81)
    assert not sharp
    assert np.isclose((up[:, 1] - lo[:, 1]).max(), 0.12, atol=2e-3)
    assert np.allclose(up[-1], (1, 0), atol=1e-9) and np.allclose(lo[-1], (1, 0), atol=1e-9)
    up, lo, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="2412"), 81)
    camber = 0.5 * (up[:, 1] + lo[:, 1])
    assert np.isclose(camber.max(), 0.02, atol=1e-3)
    up, lo, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca5", code="23012"), 81)
    assert 0.1 < (up[:, 1] - lo[:, 1]).max() < 0.125 and up[:, 1].max() > -lo[:, 1].min()
    up, lo, sharp = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="0006", le_radius_override=0.0), 81)
    assert sharp and np.isclose((up[:, 1] - lo[:, 1]).max(), 0.06, atol=2e-3)
    assert up[1, 1] / up[1, 0] < 1.0  # finite nose slope, not a round nose
    up, lo, sharp = pf.airfoil_surfaces(AirfoilSpec(type="biconvex_wedge", thickness=0.04), 41)
    assert sharp and np.isclose(up[:, 1].max(), 0.02)
    # nose radius override: y ~ sqrt(2 r x) near the leading edge
    r = 0.004
    up, _, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="0012", le_radius_override=r), 201)
    assert np.isclose(up[1, 1] ** 2 / (2 * up[1, 0]), r, rtol=0.05)


def test_custom_dat_selig_and_lednicer():
    up, lo, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="2412"), 41)
    selig = np.vstack([up[::-1], lo[1:]])
    text = "NACA 2412\n" + "\n".join(f"{x:.6f} {z:.6f}" for x, z in selig)
    coords = pf.parse_dat(text)
    assert len(coords) == len(selig)
    u2, l2, _ = pf.airfoil_surfaces(AirfoilSpec(type="custom_dat", coordinates=coords), 41)
    assert np.abs(u2[:, 1] - np.interp(u2[:, 0], up[:, 0], up[:, 1])).max() < 2e-3
    led = "NACA 2412\n 41. 41.\n\n" + "\n".join(f"{x:.6f} {z:.6f}" for x, z in up) + "\n\n" + \
          "\n".join(f"{x:.6f} {z:.6f}" for x, z in lo)
    c2 = pf.parse_dat(led)
    assert np.allclose(np.asarray(c2), selig, atol=1e-6)


# ------------------------------------------------------------------ compiler


def test_default_compiles_to_closed_bodies():
    c = oc.compile_ir(default_ir())
    assert c.errors == []
    assert len(c.bodies) == 16
    for b in c.bodies:
        assert oc.is_closed_solid(b.shape), b.body_id
        assert ou.volume(b.shape) > 0, b.body_id
        assert len(b.origins) == len(ou.faces(b.shape))
    assert len(c.origins) == len(ou.faces(c.shape))
    assert [k.status for k in c.keep_ins] == ["ok", "ok", "ok"]
    parts = {o.part for o in c.origins if o.component_id == "wing"}
    assert {"upper", "lower", "cap:root", "cap:tip", "hinge_cut"} <= parts
    assert {o.interface for o in c.origins if o.interface} == {"engine_face", "nozzle_exit"}


def _edge_angles(shape, pick):
    """Angle (deg) between the normals of the two faces meeting at the edges ``pick`` accepts."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.gp import gp_Pnt, gp_Vec

    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        fs = [TopoDS.Face_s(f) for f in m.FindFromIndex(i)]
        if BRep_Tool.Degenerated_s(e) or len(fs) != 2 or fs[0].IsSame(fs[1]):
            continue
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if not pick(np.array([p.X(), p.Y(), p.Z()])):
            continue
        ns = []
        for f in fs:
            proj = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(f))
            u, v = proj.LowerDistanceParameters()
            q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            BRepAdaptor_Surface(f, True).D1(u, v, q, du, dv)
            n = du.Crossed(dv)
            n = np.array([n.X(), n.Y(), n.Z()])
            ns.append(n / np.linalg.norm(n) * (-1 if f.Orientation().name == "TopAbs_REVERSED" else 1))
        out.append(np.degrees(np.arccos(np.clip(np.dot(ns[0], ns[1]), -1, 1))))
    return out


def test_chine_is_a_crisp_edge_and_smooth_split_is_tangent():
    d = json.loads(default_ir().model_dump_json())
    d["components"] = d["components"][:1]
    d["keep_ins"], d["zone_rules"] = [], []
    chined = oc.compile_ir(load_ir(d)).bodies[0].shape
    side = lambda p: 5.0 < p[0] < 9.0 and abs(p[1]) > 0.8  # noqa: E731  the long edges at max width
    ang = _edge_angles(chined, side)
    assert len(ang) == 2 and all(a > 60 for a in ang)  # ~105 deg turn for a 75 deg chine
    for s in d["components"][0]["stations"]:
        s["superellipse"]["chine_angle_deg"] = None
    smooth = oc.compile_ir(load_ir(d)).bodies[0].shape
    crown = lambda p: 5.0 < p[0] < 9.0 and abs(p[1]) < 1e-6  # noqa: E731  top / bottom centre split
    ang = _edge_angles(smooth, crown)
    assert len(ang) == 2 and all(a < 0.5 for a in ang)


def test_sharp_vertex_on_one_station_only():
    d = json.loads(default_ir().model_dump_json())
    d["components"] = d["components"][:1]
    d["keep_ins"], d["zone_rules"] = [], []
    for s in d["components"][0]["stations"]:
        s["superellipse"]["chine_angle_deg"] = None
    st = d["components"][0]["stations"][3]
    st["profile_mode"] = "hybrid"
    st["vertices"] = [dict(index=k, y=0.0, z=0.0, crease="sharp" if k == 4 else "smooth") for k in range(32)]
    st["vertices"][4]["y"], st["vertices"][4]["z"] = 0.15, 0.15
    c = oc.compile_ir(load_ir(d))
    assert c.errors == [] and oc.is_closed_solid(c.bodies[0].shape)
    # the crease index and its mirror image cut every station wire
    assert pf.fuselage_split_indices(load_ir(d).components[0]) == [4, 28]
    assert len(ou.faces(c.bodies[0].shape)) == 3


def test_component_failure_is_isolated():
    d = json.loads(default_ir().model_dump_json())
    wing = next(c for c in d["components"] if c["id"] == "wing")
    wing["stations"][0]["airfoil"] = dict(type="naca4", code="12")
    c = oc.compile_ir(load_ir(d), check_keep_in=False)
    assert [e["component_id"] for e in c.errors] == ["wing"]
    assert {b.component_id for b in c.bodies} == {"fuselage", "tail", "fin", "intake", "nozzle"}


def test_keep_in_collision_is_reported():
    d = json.loads(default_ir().model_dump_json())
    d["keep_ins"][0]["size"] = [1.5, 0.56, 1.6]  # cockpit tub far too tall
    d["keep_ins"][1]["transform"]["translation"] = [10.3, 3.0, 0.03]  # engine core out in the open
    res = {k.id: k for k in oc.compile_ir(load_ir(d)).keep_ins}
    tub = res["cockpit"]
    assert tub.status == "protrudes" and 0.05 < tub.protrusion_fraction < 0.9
    assert np.isclose(tub.region_min[2], -0.6, atol=1e-3) and np.isclose(tub.region_max[2], 1.0, atol=1e-3)
    assert 0 < tub.protrusion_volume < 1.5 * 0.56 * 1.6
    assert tub.region_max[0] - tub.region_min[0] <= 1.5 + 1e-3
    assert res["engine_core"].status == "outside"
    assert res["fuel"].status == "ok" and res["fuel"].clearance > 0.0


# ------------------------------------------------------------ face resolver


def test_indices_match_what_cad_io_reads(built):
    """The whole point: resolved indices are positions in the patch list cad_io builds."""
    model = cad_io.load_cad(str(built.step_path))
    assert len(model.patches) == built.resolution.patch_count == len(ou.faces(built.shape))
    assert [p.face_index for p in model.patches] == list(range(built.resolution.patch_count))
    for face, r in zip(ou.faces(model.shape), built.resolution.faces):  # default reader: millimetres
        c, a = ou.face_props(face)
        assert np.linalg.norm(c / 1000.0 - np.asarray(r.centroid)) < 1e-6
        assert np.isclose(a / 1e6, r.area, rtol=1e-6)
    converted = ou.faces(cad_io.BRepBuilderAPI_NurbsConvert(model.shape, True).Shape())
    for face, r in zip(converted, built.resolution.faces):  # the order extract_patches iterates
        assert np.linalg.norm(ou.face_props(face)[0] / 1000.0 - np.asarray(r.centroid)) < 1e-5


def test_resolution_is_deterministic_and_complete(built, tmp_path):
    again = se.build(default_ir(), tmp_path)
    assert [f.to_json() for f in again.resolution.faces] == [f.to_json() for f in built.resolution.faces]
    assert built.resolution.warnings == []
    assert all(f.lineage == "signature" for f in built.resolution.faces)
    assert all(f.component_id for f in built.resolution.faces)


def test_zone_rules_resolve_by_geometry(built):
    res = built.resolution
    radome = res.rule_hits["radome"]
    assert radome and all(res.faces[i].centroid[0] < 1.6 and res.faces[i].component_id == "fuselage" for i in radome)
    assert all(f.rcs_material == "FSS_RADOME" for f in res.faces if f.face_index in radome)
    le = res.rule_hits["wing_le_ram"]
    assert len(le) == 8 and {res.faces[i].side for i in le} == {"starboard", "port"}
    assert {res.faces[i].part for i in le} == {"upper", "lower", "cap:root", "cap:tip"}
    assert all(res.faces[i].rcs_material == "RAM" for i in le)
    ef = res.indices(aero_patch_type="engine_face")
    assert len(ef) == 2 and all(res.faces[i].rcs_material == "ABSORBER_CAVITY" for i in ef)
    assert len(res.indices(aero_patch_type="nozzle_exit")) == 1
    assert sum(len(r["face_indices"]) for r in res.table()) == res.patch_count


def test_tags_survive_renumbering(tmp_path):
    """Edits that renumber the faces must not move the tags: same rules, new indices."""
    base = small_ir()
    a = se.build(base, tmp_path / "a")
    d = json.loads(base.model_dump_json())
    d["components"].reverse()  # wing first: every face index shifts
    d["components"][0]["control_surfaces"].append(
        dict(id="spoiler", eta_start=0.2, eta_end=0.4, hinge_chord_fraction=0.5))
    b = se.build(load_ir(d), tmp_path / "b")
    assert a.resolution.rule_hits["radome"] != b.resolution.rule_hits["radome"]
    for build in (a, b):
        for rid, mat in (("radome", "FSS_RADOME"), ("wing_le_ram", "RAM")):
            hit = build.resolution.rule_hits[rid]
            assert hit and all(build.resolution.faces[i].rcs_material == mat for i in hit)
    area = lambda bld, rid: sum(bld.resolution.faces[i].area for i in bld.resolution.rule_hits[rid])  # noqa: E731
    assert np.isclose(area(a, "radome"), area(b, "radome"), rtol=1e-6)
    assert np.isclose(area(a, "wing_le_ram"), area(b, "wing_le_ram"), rtol=1e-6)


def test_painted_anchor_follows_the_surface(tmp_path):
    base = small_ir()
    probe = se.build(base, tmp_path / "p")
    target = next(f for f in probe.resolution.faces
                  if f.component_id == "wing" and f.part == "upper" and f.side == "starboard"
                  and f.control_surface_id is None and "wing_le_ram" not in f.rule_ids)
    d = json.loads(base.model_dump_json())
    d["zone_rules"].append(dict(rule_id="paint1", selector_type="face_centroid_anchor",
                                anchor_points=[list(target.centroid)], mirror=True, rcs_material="DIELECTRIC",
                                color="#22aa66"))
    d["zone_rules"].append(dict(rule_id="lost", selector_type="face_centroid_anchor",
                                anchor_points=[[50.0, 0.0, 0.0]], rcs_material="RAM"))
    a = se.build(load_ir(d), tmp_path / "a")
    hit = a.resolution.rule_hits["paint1"]
    assert len(hit) == 2 and {a.resolution.faces[i].side for i in hit} == {"starboard", "port"}
    assert all(a.resolution.faces[i].part == "upper" and a.resolution.faces[i].rcs_material == "DIELECTRIC" for i in hit)
    assert a.resolution.rule_hits["lost"] == [] and any("lost" in w for w in a.resolution.warnings)
    d["components"].reverse()
    d["components"][0]["stations"][1]["sweep_le_deg"] = 41.0  # re-loft the wing a little
    b = se.build(load_ir(d), tmp_path / "b")
    hit_b = b.resolution.rule_hits["paint1"]
    assert hit_b != hit and len(hit_b) == 2
    assert all(b.resolution.faces[i].part == "upper" and b.resolution.faces[i].component_id == "wing" for i in hit_b)


def test_tags_survive_a_boolean_union(tmp_path):
    ir = small_ir()
    sep = se.build(ir, tmp_path / "s")
    uni = se.build(ir, tmp_path / "u", union=True)
    assert len(ou.solids(uni.shape)) == 1 and oc.is_closed_solid(uni.shape)
    assert uni.resolution.patch_count != sep.resolution.patch_count
    assert uni.resolution.warnings == []
    assert {f.component_id for f in uni.resolution.faces} == {"fuselage", "wing"}
    for rid, mat in (("radome", "FSS_RADOME"), ("wing_le_ram", "RAM")):
        hit = uni.resolution.rule_hits[rid]
        assert hit and all(uni.resolution.faces[i].rcs_material == mat for i in hit)
    # the radome is clear of the wing, so its area is untouched by the fuse
    area = lambda bld: sum(bld.resolution.faces[i].area for i in bld.resolution.rule_hits["radome"])  # noqa: E731
    assert np.isclose(area(sep), area(uni), rtol=1e-6)
    model = cad_io.load_cad(str(uni.step_path))
    assert len(model.patches) == uni.resolution.patch_count


def test_planar_box_rule(tmp_path):
    d = json.loads(small_ir().model_dump_json())
    d["zone_rules"] = [dict(rule_id="aft", selector_type="planar_box", box_min=[13.9, -2, -2], box_max=[14.1, 2, 2],
                            aero_patch_type="symmetry", rcs_material="RAM")]
    b = se.build(load_ir(d), tmp_path)
    hit = b.resolution.rule_hits["aft"]
    assert len(hit) == 1 and b.resolution.faces[hit[0]].part == "cap:tail"
    assert b.resolution.faces[hit[0]].aero_patch_type == "symmetry"


# ----------------------------------------------------------------- exporters


def test_rcs_export(built, tmp_path):
    out = se.export_rcs(built, tmp_path)
    cfg = json.loads(out["config"].read_text())
    n = cfg["patch_count"]
    assert n == len(cfg["body_names"]) == len(cfg["face_tags"]) == len(cad_io.load_cad(str(out["step"])).patches)
    assert set(cfg["body_names"]) == {"fuselage", "wing", "tail"}
    assert set(cfg["face_tags"].values()) == {"PEC", "RAM", "FSS_RADOME", "ABSORBER_CAVITY"}
    assert cfg["unit"] == "m" and "SI_UNIT($,.METRE.)" in out["step"].read_text()
    xb = cfg["xband_stealth_opt"]
    assert xb["length_unit"] == "mm" and xb["nose_axis"] == "-x"
    assert set(xb["boundary"]["face_tags"].values()) == {"RAM", "FSS_RADOME", "ABSORBING_CAVITY", "TURBINE_FACE"}
    assert cfg["interfaces"]["engine_face"] and cfg["interfaces"]["nozzle_exit"]
    for i in cfg["rules"]["radome"]:
        assert cfg["face_tags"][str(i)] == "FSS_RADOME" and cfg["body_names"][i] == "fuselage"


def _stl_triangles(path):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    assert len(raw) == 84 + 50 * n
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw, dtype=rec, offset=84, count=n)["v"]


def test_openfoam_export(built, tmp_path):
    out = se.export_openfoam(built, tmp_path)
    man = json.loads(out["manifest"].read_text())
    assert man["format"] == "aero_structural.patches" and man["unit"] == "m"
    assert man["frame"] == {"forward": [-1, 0, 0], "up": [0, 0, 1]}
    names = {p["name"]: p for p in man["patches"]}
    assert {"wall_fuselage", "wall_wing", "wall_tail", "wall_vertical_tail", "wall_nacelle", "engine_face",
            "nozzle_exit"} == set(names)
    assert names["engine_face"]["type"] == "engine_face" and names["wall_wing"]["type"] == "wall"
    listed = sorted(i for p in man["patches"] for i in p["step_face_indices"])
    assert listed == list(range(built.resolution.patch_count))  # every face in exactly one patch
    v = _stl_triangles(tmp_path / "wall_wing.stl")
    assert len(v) > 100 and 4.5 < v[..., 1].max() < 5.0 and np.isclose(v[..., 1].min(), -v[..., 1].max(), atol=1e-3)
    ef = _stl_triangles(tmp_path / "engine_face.stl")
    assert len(ef) > 10 and np.ptp(ef[..., 0]) < 1e-5  # two flat discs at one station
    se.export_openfoam(built, tmp_path / "ascii", ascii=True)
    assert (tmp_path / "ascii" / "nozzle_exit.stl").read_text().lstrip().startswith("solid")


def test_structural_export(tmp_path):
    out = se.export_structural(small_ir(), tmp_path)
    info = out["info"]
    assert info["unit"] == "m" and info["watertight"] and info["fused_single_solid"] and info["solids"] == 1
    assert set(info["gmsh_physical_groups"]) == {"OML_SKIN", "AERO_LOAD", "ROOT_FIX"}
    shape = fr.read_step(out["step"], "M")
    assert oc.is_closed_solid(shape) and out["brep"].stat().st_size > 1000
    parts = oc.compile_ir(small_ir()).bodies
    assert ou.volume(shape) < sum(ou.volume(b.shape) for b in parts)  # overlaps counted once


def test_forward_x_convention(built, tmp_path):
    fwd = se.build(default_ir(), tmp_path, x_axis="forward")
    lo, hi = ou.bbox(fwd.shape, tight=True)
    assert hi[0] < 1e-3 and lo[0] < -14.0
    assert fwd.axes["forward"] == [1, 0, 0]
    count = lambda b: sorted((f.component_id, f.side, f.part, f.rcs_material, f.aero_patch_type)  # noqa: E731
                             for f in b.resolution.faces)
    assert count(fwd) == count(built)
    for f in fwd.resolution.faces:
        if f.side == "starboard":
            assert f.centroid[1] > 0  # Y is still starboard
    for i in fwd.resolution.rule_hits["radome"]:
        assert fwd.resolution.faces[i].centroid[0] > -1.6
    for face, r in zip(ou.faces(fwd.shape), fwd.resolution.faces):
        assert np.linalg.norm(ou.face_props(face)[0] - np.asarray(r.centroid)) < 1e-6


def test_glb_carries_resolved_tags(built):
    doc, binary = read_glb(se.glb_bytes(built))
    prim = doc["meshes"][0]["primitives"][0]
    assert set(prim["attributes"]) == {"POSITION", "NORMAL", "_FACE_INDEX"}
    faces = doc["meshes"][0]["extras"]["faces"]
    assert [f["face_index"] for f in faces] == list(range(built.resolution.patch_count))
    assert all(f["tri_count"] > 0 for f in faces)
    for key in ("body_role", "rcs_material", "aero_patch_type", "component_id"):
        assert key in faces[0]
    acc, views = doc["accessors"], doc["bufferViews"]
    fid = np.frombuffer(binary, "<f4", acc[2]["count"], views[2]["byteOffset"])
    idx = np.frombuffer(binary, "<u4", acc[3]["count"], views[3]["byteOffset"]).reshape(-1, 3)
    assert idx.max() < acc[0]["count"] and len(idx) == sum(f["tri_count"] for f in faces)
    f7 = faces[7]
    tri = idx[f7["tri_start"]: f7["tri_start"] + f7["tri_count"]]
    assert set(fid[tri].ravel()) == {7.0}


# ---------------------------------------------------------------- propulsion


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from aircraft_editor.api import create_app

    monkeypatch.setenv("AIRCRAFT_EDITOR_DATA", str(tmp_path / "data"))
    return TestClient(create_app())


def _engine_step(path):
    """Stand-in for a propulsion_core export: a 3 m x 0.9 m engine written in millimetres."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    w = STEPControl_Writer()
    w.Transfer(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), 450.0, 3000.0).Solid(), STEPControl_AsIs)
    w.Write(str(path))


def test_propulsion_import_registers_interfaces(client, tmp_path):
    _engine_step(tmp_path / "engine.step")
    manifest = dict(format="nurbs-cad.propulsion-manifest", units="mm", axis="x",
                    parts=[dict(name="core_casing", group="core", material="Inconel 718")])
    tags = dict(format="nurbs-cad.propulsion-tags", units="mm", axis="x", parts=[dict(name="core_casing")])
    r = client.post("/api/aircraft/import/propulsion", files={
        "step": ("engine.step", (tmp_path / "engine.step").read_bytes(), "application/step"),
        "manifest": ("engine.manifest.json", json.dumps(manifest), "application/json"),
        "tags": ("tags.json", json.dumps(tags), "application/json")})
    assert r.status_code == 200, r.text
    imp = r.json()
    assert np.allclose(imp["bbox_max"], [3.0, 0.45, 0.45], atol=1e-3) and imp["units"] == "mm"
    assert [i["role"] for i in imp["interfaces"]] == ["engine_face", "nozzle_exit"]
    d = json.loads(small_ir().model_dump_json())
    d["components"].append(dict(kind="attachment", id="engine", name="Engine", part_type="propulsion",
                                parent_id="fuselage", transform=dict(translation=[9.0, 0.0, 0.0]), propulsion=imp))
    r = client.post("/api/aircraft/export", json={"ir": d, "kind": "bundle"})
    assert r.status_code == 200, r.text
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(z.namelist())
    assert {"rcs/aircraft.step", "rcs/rcs_config.json", "openfoam/manifest.json", "openfoam/engine_face.stl",
            "openfoam/nozzle_exit.stl", "structural/oml.step", "structural/oml.brep", "structural/oml_meta.json",
            "propulsion/engine/manifest.json", "propulsion/engine/tags.json", "propulsion/engine/engine.step",
            "aircraft_design.json", "bundle.json"} <= names
    cfg = json.loads(z.read("rcs/rcs_config.json"))
    prop = cfg["propulsion"][0]
    assert len(prop["interfaces"]["engine_face"]) == 1 and len(prop["interfaces"]["nozzle_exit"]) == 1
    assert cfg["aero_patch_types"][str(prop["interfaces"]["engine_face"][0])] == "engine_face"
    man = json.loads(z.read("openfoam/manifest.json"))
    assert {"engine_face", "nozzle_exit"} <= {p["name"] for p in man["patches"]}
    assert json.loads(z.read("propulsion/engine/manifest.json")) == manifest
    # full mode: the real solids plus the two interface discs
    d["components"][-1]["propulsion"]["mode"] = "full"
    r = client.post("/api/aircraft/compile", json={"ir": d, "keep_in": False})
    assert r.status_code == 200, r.text
    eng = [f for f in r.json()["faces"] if f["component_id"] == "engine"]
    assert sorted(f["part"] for f in eng) == ["imported"] * 3 + ["interface:engine_face", "interface:nozzle_exit"]


# ----------------------------------------------------------------------- API


def test_api_compile_and_stream(client):
    ir = client.get("/api/aircraft/default").json()
    assert client.post("/api/aircraft/validate", json=ir).json()["ok"]
    bad = json.loads(json.dumps(ir))
    bad["components"][0]["stations"] = bad["components"][0]["stations"][:1]
    v = client.post("/api/aircraft/validate", json=bad).json()
    assert not v["ok"] and "two stations" in v["errors"][0]["message"]
    assert client.post("/api/aircraft/compile", json={"ir": bad}).status_code == 422
    r = client.post("/api/aircraft/compile", json={"ir": ir})
    assert r.status_code == 200
    out = r.json()
    assert out["canonical"] and out["patch_count"] == len(out["faces"]) == 100 and out["errors"] == []
    glb = client.get(out["glb_url"]).content
    assert glb[:4] == b"glTF"
    with client.websocket_connect("/api/aircraft/ws") as ws:
        ir["components"][0]["stations"][3]["superellipse"]["width"] = 2.45
        ws.send_json({"type": "compile", "seq": 7, "ir": ir})
        seen, binary = [], 0
        while True:
            m = ws.receive()
            if m.get("bytes"):
                binary += 1
                assert m["bytes"][:4] == b"glTF"
                continue
            d = json.loads(m["text"])
            assert d["seq"] == 7
            seen.append(d["type"])
            if d["type"] == "mesh":
                assert d["canonical"] is False and d["has_glb"] and d["patch_count"] == 100
            if d["type"] == "resolved":
                assert d["canonical"] is True and d["has_glb"] is False  # order survived the round trip
            if d["type"] == "keep_ins":
                assert [k["status"] for k in d["keep_ins"]] == ["ok", "ok", "ok"]
                break
        assert seen == ["mesh", "resolved", "keep_ins"] and binary == 1
        ws.send_json({"type": "compile", "seq": 8, "ir": bad})
        assert json.loads(ws.receive()["text"])["type"] == "error"


def test_api_airfoil_and_schema(client):
    up, lo, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="4415"), 31)
    text = "NACA 4415\n" + "\n".join(f"{x:.6f} {z:.6f}" for x, z in np.vstack([up[::-1], lo[1:]]))
    r = client.post("/api/aircraft/airfoil/parse", files={"dat": ("naca4415.dat", text, "text/plain")})
    assert r.status_code == 200 and len(r.json()["coordinates"]) == 61 and r.json()["name"] == "naca4415"
    schema = client.get("/api/aircraft/schema").json()
    assert "SurfaceZoneRule" in schema["$defs"] and "face_index" not in json.dumps(schema)


def test_blueprint_scale_from_real_dimension(client):
    """Drawing extent is measured ignoring specks and tick marks; the scale follows from a real size."""
    from PIL import Image, ImageDraw

    from aircraft_editor.blueprint_scale import axis_for

    im = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(im)
    d.polygon([(100, 300), (400, 250), (800, 280), (800, 320), (400, 350)], fill="black")  # 701 px long
    d.point((20, 20), fill="black")  # a speck
    d.line([(60, 450), (860, 450)], fill="black", width=1)  # a thin dimension line, longer than the drawing
    buf = io.BytesIO()
    im.save(buf, "PNG")
    r = client.post("/api/aircraft/assets/blueprint", files={"image": ("side.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    m = client.post("/api/aircraft/blueprint/measure", json={"image_url": r.json()["image_url"]})
    assert m.status_code == 200, m.text
    box = m.json()["box"]
    # along x the speck and the thin dimension line are left out; the margin also trims the last
    # few pixels of the needle nose, which is why the editor shows the box and takes an override
    assert 100 <= box[0] <= 108 and box[2] == 800 and 250 <= box[1] <= 252
    assert axis_for("side", "length") == "x" and axis_for("top", "length") == "y" and axis_for("front", "span") == "x"
    loose = client.post("/api/aircraft/blueprint/measure", json={"image_url": r.json()["image_url"], "margin": 1}).json()
    assert loose["box"][0] == 60 and loose["box"][2] == 860  # margin 1 keeps the dimension line
    assert client.post("/api/aircraft/blueprint/measure", json={"image_url": "/x/none.png"}).status_code == 404
    # one view cut out of a sheet becomes its own image
    c = client.post("/api/aircraft/blueprint/crop", json={"image_url": r.json()["image_url"], "box": [90, 240, 810, 360]})
    assert c.status_code == 200 and c.json()["image_size"] == [721, 121], c.text
    assert client.get(c.json()["image_url"]).status_code == 200
    assert client.post("/api/aircraft/blueprint/crop", json={"image_url": r.json()["image_url"], "box": [5, 5, 6, 6]}).status_code == 422
    b = load_ir({**json.loads(default_ir().model_dump_json()), "blueprints": [dict(
        id="bp", view="top", rotation_deg=90, measured_box=box, real_dimension="length", real_length_m=15.03)]}).blueprints[0]
    assert b.rotation_deg == 90 and b.real_length_m == 15.03


def test_ring_pull_stays_local():
    """Pulling one ring out must not move the skin spans away (no loft ripple at nose or tail)."""
    from aircraft_editor import ocp_compiler as oc
    from aircraft_editor import profiles as pf
    from aircraft_editor.glb import tessellate

    def build(pull):
        f = default_ir().components[0]
        d = json.loads(f.model_dump_json())
        n = f.n_vertices_per_ring
        pts, _ = pf.station_loop(f.stations[3], n, f.symmetry_y)
        k = 2
        u = pts[k] / np.linalg.norm(pts[k])
        offs = {k - 1: 0.5, k: 1.0, k + 1: 0.5}
        d["stations"][3]["profile_mode"] = "hybrid"
        d["stations"][3]["vertices"] = [dict(index=j, y=float(u[0] * pull * offs.get(j, 0)), z=float(u[1] * pull * offs.get(j, 0)))
                                        for j in range(n)]
        comp = type(f).model_validate(d)
        v = np.vstack([m[0] for m in tessellate(oc._build_fuselage(comp, [])[0].shape, linear=0.003)])
        xs = [0.5, 1.0, 2.5, 11.0, 12.5, 13.5]  # all more than one span away from the pulled ring at x = 6.2
        return np.array([(v[np.abs(v[:, 0] - x) < 0.08][:, 1:] @ u).max() for x in xs]), \
            (v[np.abs(v[:, 0] - 6.2) < 0.08][:, 1:] @ u).max()

    far0, at0 = build(0.0)
    far1, at1 = build(0.4)
    assert at1 - at0 > 0.3  # the pull itself is there
    assert np.abs(far1 - far0).max() < 0.02  # and the rest of the body did not ripple


def test_pointed_nose_loft_falls_back_to_a_micro_ring():
    """A smooth traced section that differs slightly top to bottom made the loft to the nose point fail."""
    import json
    from pathlib import Path

    from aircraft_editor.ir import AircraftDesignIR
    from aircraft_editor.ocp_compiler import compile_ir, is_closed_solid

    comp = json.loads((Path(__file__).parent / "data" / "traced_body_lopsided_section.json").read_text())
    d = AircraftDesignIR().model_dump()
    d["components"] = [comp]
    c = compile_ir(AircraftDesignIR.model_validate(d), check_keep_in=False)
    assert not c.errors
    assert is_closed_solid(c.shape)
