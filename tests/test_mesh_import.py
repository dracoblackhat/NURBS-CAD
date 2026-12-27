"""GLB / glTF -> NURBS -> STEP converter (cem_shape_opt/mesh_import.py)."""

import base64
import json
import struct

import numpy as np
import pytest

from cem_shape_opt import mesh_import as mi
from cem_shape_opt.cad_io import check_continuity, is_watertight, load_cad


# -- tiny glTF writers ------------------------------------------------------


def _doc(V, F, node=None, extra=None):
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.uint32)
    vb, ib = V.tobytes(), F.tobytes()
    doc = dict(
        asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, **(node or {}))],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1)])],
        buffers=[dict(byteLength=len(vb) + len(ib))],
        bufferViews=[dict(buffer=0, byteOffset=0, byteLength=len(vb)),
                     dict(buffer=0, byteOffset=len(vb), byteLength=len(ib))],
        accessors=[dict(bufferView=0, componentType=5126, count=len(V), type="VEC3"),
                   dict(bufferView=1, componentType=5125, count=int(F.size), type="SCALAR")],
    )
    doc.update(extra or {})
    return doc, vb + ib


def glb_bytes(V, F, node=None, extra=None) -> bytes:
    doc, blob = _doc(V, F, node, extra)
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob))
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + blob)


def ellipsoid(r=(1.0, 0.25, 0.15), n=64, m=32):
    V = [[0, 0, 1.0]]
    for i in range(1, m):
        ph = np.pi * i / m
        V += [[np.sin(ph) * np.cos(t), np.sin(ph) * np.sin(t), np.cos(ph)] for t in 2 * np.pi * np.arange(n) / n]
    V.append([0, 0, -1.0])
    F = [[0, 1 + j, 1 + (j + 1) % n] for j in range(n)]
    for i in range(m - 2):
        for j in range(n):
            a, b = 1 + i * n + j, 1 + i * n + (j + 1) % n
            F += [[a, a + n, b], [b, a + n, b + n]]
    last = len(V) - 1
    F += [[last, 1 + (m - 2) * n + (j + 1) % n, 1 + (m - 2) * n + j] for j in range(n)]
    # unit sphere (pole on z) -> ellipsoid with its long axis on x
    V = np.asarray(V)[:, [2, 0, 1]] * np.asarray(r)
    return V, np.asarray(F)


def box(size=(2.0, 1.0, 0.5)):
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * np.asarray(size) / 2
    F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return V, np.asarray(F)


# -- reader -------------------------------------------------------------------


def test_reader_units_axes_and_node_transform():
    V, F = box()
    v, f = mi.read_gltf(glb_bytes(V, F))
    assert f.shape == (12, 3)
    # metres -> mm, Y-up -> Z-up: file (x, y, z) extents (2, 1, .5) -> model (2000, 500, 1000)
    assert np.allclose(np.ptp(v, 0), [2000, 500, 1000])
    v2, _ = mi.read_gltf(glb_bytes(V, F), scale=1.0, up="z")
    assert np.allclose(v2, V)
    # TRS node: 90 deg about file-z then translate
    q = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    v3, _ = mi.read_gltf(glb_bytes(V, F, node=dict(rotation=q, translation=[10, 0, 0], scale=[1, 1, 2])),
                         scale=1.0, up="z")
    assert np.allclose(np.ptp(v3, 0), [1, 2, 1]) and np.allclose(v3.mean(0), [10, 0, 0])


def test_reader_gltf_json_with_data_uri_and_sidecar(tmp_path):
    V, F = box()
    doc, blob = _doc(V, F)
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
    v, f = mi.read_gltf(json.dumps(doc).encode(), scale=1.0, up="z")
    assert np.allclose(v, V) and len(f) == 12
    # sidecar .bin next to the .gltf file; not allowed from raw bytes or outside the folder
    doc["buffers"][0]["uri"] = "mesh.bin"
    (tmp_path / "mesh.bin").write_bytes(blob)
    (tmp_path / "m.gltf").write_text(json.dumps(doc))
    assert np.allclose(mi.read_gltf(str(tmp_path / "m.gltf"), scale=1.0, up="z")[0], V)
    with pytest.raises(mi.MeshImportError, match="external"):
        mi.read_gltf(json.dumps(doc).encode())
    doc["buffers"][0]["uri"] = "../mesh.bin"
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "m.gltf").write_text(json.dumps(doc))
    with pytest.raises(mi.MeshImportError, match="escapes"):
        mi.read_gltf(str(tmp_path / "sub" / "m.gltf"))


def test_reader_rejects_bad_input():
    V, F = box()
    for bad in (b"", b"glTF", b"not a mesh at all", b"glTF" + b"\0" * 40):
        with pytest.raises(mi.MeshImportError):
            mi.read_gltf(bad)
    with pytest.raises(mi.MeshImportError, match="Draco"):
        mi.read_gltf(glb_bytes(V, F, extra=dict(extensionsRequired=["KHR_draco_mesh_compression"])))
    with pytest.raises(mi.MeshImportError, match="index out of range"):
        mi.read_gltf(glb_bytes(V, F + 5))
    doc, blob = _doc(V, F)
    doc["accessors"][0]["count"] = 10_000  # points past the buffer
    doc["buffers"][0]["uri"] = "data:;base64," + base64.b64encode(blob).decode()
    with pytest.raises(mi.MeshImportError, match="accessor"):
        mi.read_gltf(json.dumps(doc).encode())


# -- fitting ------------------------------------------------------------------


def test_smooth_body_fits_tightly_and_exports_watertight_step(tmp_path):
    V, F = ellipsoid()
    out = tmp_path / "ell.step"
    patches, rep = mi.glb_to_step(glb_bytes(V, F), str(out))
    assert len(patches) == 1 and patches[0].periodic_u and not patches[0].periodic_v
    assert rep.converged and rep.watertight and not rep.warnings
    # 2 m ellipsoid: sub-millimetre rms, far below the 0.1 % target
    assert rep.surface_rms_rel < 5e-4 and rep.mesh_rms / rep.diagonal < 5e-4
    assert rep.coverage > 0.999
    # the report is measured on the real geometry: check against the analytic ellipsoid
    model = load_cad(str(out))
    assert len(model.patches) == 1 and is_watertight(model.shape)
    p = model.patches[0]
    pts = np.array([p.evaluate(u, v) for u in np.linspace(0, 1, 23, endpoint=False) for v in np.linspace(0.02, 0.98, 17)])
    # glTF (x, y, z) -> model (x, -z, y), mm
    lvl = (pts[:, 0] / 1000) ** 2 + (pts[:, 2] / 250) ** 2 + (pts[:, 1] / 150) ** 2
    assert np.abs(lvl - 1).max() < 0.03
    # smooth across the periodic seam and at the poles (no creases)
    c = check_continuity(model.shape)
    assert c["G0"] and c["G1"] and c["pole_max_normal_spread_deg"] < 0.5


def test_fit_is_independent_of_pose():
    V, F = ellipsoid(n=48, m=24)
    R, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    R *= np.sign(np.linalg.det(R))
    _, a = mi.fit_mesh(V * 1000, F)
    _, b = mi.fit_mesh(V * 1000 @ R.T + [500, -300, 80], F)
    assert b.surface_rms == pytest.approx(a.surface_rms, rel=0.5, abs=0.2)
    assert b.converged and abs(abs(np.dot(b.patches[0]["axis"], R[:, 0])) - 1) < 1e-6


def test_sharp_box_is_smoothed_and_reported():
    V, F = box()
    patches, rep = mi.fit_mesh(V * 1000, F)
    assert rep.n_triangles == 12 and rep.coverage > 0.95 and rep.converged
    assert np.allclose(np.abs(rep.patches[0]["axis"]), [1, 0, 0])  # long edge of the box
    # edges cannot be reproduced: error is larger than for a smooth body but bounded
    assert 1e-4 < rep.surface_max / rep.diagonal < 0.02
    # flat end caps still close in a tangent-continuous pole
    from cem_shape_opt.cad_io import build_shape

    assert check_continuity(build_shape(patches))["pole_max_normal_spread_deg"] < 0.5
    coarse, rc = mi.fit_mesh(V * 1000, F, n_around=12, n_along=10)
    assert coarse[0].shape == (12, 10) and rc.surface_rms > rep.surface_rms
    assert not rc.converged and any("exceeds" in w for w in rc.warnings)


def test_components_mode_and_envelope_warning():
    V1, F1 = ellipsoid((1.0, 0.12, 0.12), 48, 24)
    V2, F2 = ellipsoid((0.2, 0.75, 0.03), 48, 24)  # wing through the fuselage
    Vt, Ft = ellipsoid((0.01, 0.01, 0.01), 8, 4)  # tiny loose part
    V = np.vstack([V1, V2, Vt + [3, 3, 3]]) * 1000
    F = np.vstack([F1, F2 + len(V1), Ft + len(V1) + len(V2)])
    patches, rep = mi.fit_mesh(V, F, mode="components")
    assert rep.n_components == 3 and len(patches) == 2 and rep.n_dropped == 1
    assert rep.surface_rms_rel < 1e-3
    assert any("dropped" in w for w in rep.warnings) and any("occlusion" in w for w in rep.warnings)
    shape, ok = mi.build_solids(patches)
    assert ok
    from cem_shape_opt.cad_io import extract_patches
    from OCP.BRepCheck import BRepCheck_Analyzer

    assert BRepCheck_Analyzer(shape).IsValid() and len(extract_patches(shape)) == 2
    # the optimiser's export path (all patches at once) also yields separate valid solids
    from cem_shape_opt.cad_io import build_shape, is_watertight

    assert is_watertight(build_shape(extract_patches(shape)))
    one, rep1 = mi.fit_mesh(np.vstack([V1, V2]) * 1000, np.vstack([F1, F2 + len(V1)]), mode="envelope")
    assert len(one) == 1 and any("separate components" in w for w in rep1.warnings)
    assert rep1.surface_rms_rel < 2e-3  # the skin itself stays on the mesh


def test_round_trip_of_tessellated_default_shell():
    """NURBS shell -> triangles -> refit: the skin returns to the original surface."""
    from cem_shape_opt.cad_io import build_shape, make_default_shell
    from webapp.server import tessellate

    src = make_default_shell(length=600, width=300, height=150)
    m = tessellate(build_shape(src), rel_deflection=0.0005, ang_deflection=0.1)
    V, F = np.asarray(m["positions"]).reshape(-1, 3), np.asarray(m["indices"]).reshape(-1, 3)
    patches, rep = mi.fit_mesh(V, F, tol_rel=2e-4)
    assert rep.converged and rep.surface_rms < 0.15 and rep.surface_max < 1.5  # mm, on a 600 mm body
    surf = src[0].to_occ()
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt

    pts = [patches[0].evaluate(u, v) for u in (0.05, 0.3, 0.55, 0.8) for v in (0.1, 0.35, 0.6, 0.9)]
    d = [GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, q)), surf).LowerDistance() for q in pts]
    assert max(d) < 1.0


def test_converted_model_runs_in_po_solver(tmp_path):
    from cem_shape_opt import curved_cem as cc

    V, F = ellipsoid((0.15, 0.06, 0.04), 48, 24)
    out = tmp_path / "e.step"
    mi.glb_to_step(glb_bytes(V, F), str(out))
    model = load_cad(str(out))
    az = np.array([0.0, 90.0])
    res = cc.monostatic_rcs(model.patches, [6e9], az, np.zeros(2), length_scale=1e-3)
    s = np.asarray(res.pol("HH")).ravel()
    assert np.isfinite(s).all() and (s > 0).all()
    # geometric-optics RCS of an ellipsoid along a principal axis: pi * (b c / a)^2
    a, b, c = 0.15, 0.04, 0.06  # model x, y, z semi-axes (m)
    go = np.pi * np.array([(b * c / a) ** 2, (a * c / b) ** 2])
    assert np.allclose(10 * np.log10(s), 10 * np.log10(go), atol=2.5)


def test_cli_and_load_cad_accept_glb(tmp_path, capsys):
    V, F = ellipsoid(n=32, m=16)
    src = tmp_path / "part.glb"
    src.write_bytes(glb_bytes(V, F))
    assert mi.main([str(src), "--json", str(tmp_path / "rep.json")]) == 0
    assert (tmp_path / "part.step").exists() and "surface -> mesh" in capsys.readouterr().out
    assert json.loads((tmp_path / "rep.json").read_text())["watertight"] is True
    assert len(load_cad(str(src)).patches) == 1
    (tmp_path / "bad.glb").write_bytes(b"nope")
    assert mi.main([str(tmp_path / "bad.glb")]) == 2


# --------------------------------------------------------------------------
# B-Rep (STEP / IGES) re-skin
# --------------------------------------------------------------------------


def _box_with_sphere():
    """Two touching solids with sharp edges: many trimmed faces, like raw CAD."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt

    box = BRepPrimAPI_MakeBox(gp_Pnt(-200, -40, -30), gp_Pnt(200, 40, 30)).Shape()
    sph = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 20), 45.0).Shape()
    return BRepAlgoAPI_Fuse(box, sph).Shape()


def test_tessellate_shape_welds_faces_into_one_body():
    V, F = mi.tessellate_shape(_box_with_sphere())
    assert len(np.unique(mi._components(len(V), F))) == 1
    assert np.allclose([V[:, 0].min(), V[:, 0].max(), V[:, 2].min()], [-200, 200, -30], atol=0.5)
    # no welding: every face is its own island
    V0, F0 = mi.tessellate_shape(_box_with_sphere(), weld_rel=0)
    assert len(np.unique(mi._components(len(V0), F0))) > 3


def test_reskin_default_shell_step_returns_the_same_surface(tmp_path):
    from cem_shape_opt.cad_io import build_shape, make_default_shell, write_step_shape

    src = tmp_path / "shell.step"
    write_step_shape(build_shape(make_default_shell(length=600, width=300, height=150)), str(src))
    out = tmp_path / "skin.step"
    patches, rep = mi.cad_to_skin(str(src), str(out), tol_rel=2e-4)
    assert len(patches) == 1 and rep.converged and rep.watertight
    assert rep.surface_rms < 0.15 and rep.coverage > 0.99
    assert len(load_cad(str(out)).patches) == 1


def test_reskin_multi_face_cad_cli_and_load_cad(tmp_path, capsys):
    from cem_shape_opt.cad_io import write_step_shape

    src = tmp_path / "part.step"
    write_step_shape(_box_with_sphere(), str(src))
    assert len(load_cad(str(src)).patches) > 6  # the CAD's own faces
    assert mi.main([str(src), "--json", str(tmp_path / "rep.json")]) == 0
    assert (tmp_path / "part_skin.step").exists() and "surface -> mesh" in capsys.readouterr().out
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["n_fitted"] == 1 and rep["watertight"] is True
    assert rep["surface_rms_rel"] < 0.02  # sharp box edges are rounded, the skin still hugs the part
    skinned = load_cad(str(src), reskin=True)
    assert len(skinned.patches) == 1
    assert mi.main([str(tmp_path / "missing.step")]) == 2


def test_split_mesh_cuts_exactly_on_the_plane():
    V, F = ellipsoid((300, 100, 60), 48, 24)
    area = mi._tri_areas(V, F).sum()
    V2, lo, hi = mi.split_mesh(V, F, (50.0, 0, 0), (1, 0, 0))
    assert np.allclose(V2[: len(V)], V)  # original indices stay valid
    assert V2[np.unique(lo)][:, 0].max() <= 50 + 1e-6 and V2[np.unique(hi)][:, 0].min() >= 50 - 1e-6
    assert np.isclose(mi._tri_areas(V2, lo).sum() + mi._tri_areas(V2, hi).sum(), area, rtol=1e-9)


def test_parts_fit_wing_and_body_with_their_own_axes():
    """A body with a wing through it: cut the wings off and loft each along its own span."""
    Vb, Fb = ellipsoid((600, 80, 80), 64, 32)
    Vw, Fw = ellipsoid((120, 500, 12), 64, 32)  # thin wing along y
    V = np.concatenate([Vb, Vw])
    F = np.concatenate([Fb, Fw + len(Vb)])
    Fwing = Fw + len(Vb)
    V, left, rest = mi.split_mesh(V, Fwing, (0, -80.0, 0), (0, 1, 0))
    V, _, right = mi.split_mesh(V, rest, (0, 80.0, 0), (0, 1, 0))
    parts = [
        {"name": "body", "faces": Fb, "axis": "x"},
        {"name": "wing_right", "faces": right, "axis": "y"},
        {"name": "wing_left", "faces": left, "axis": "y"},
    ]
    patches, rep = mi.fit_mesh(V, F, parts=parts, tol_rel=1e-3)
    assert rep.mode == "parts" and [p["name"] for p in rep.patches] == ["body", "wing_right", "wing_left"]
    assert abs(abs(rep.patches[1]["axis"][1]) - 1) < 1e-9  # wing lofted along its span
    assert all(p["surface_rms"] < 3.0 for p in rep.patches)  # mm, on a 1.2 m model
    _, ok = mi.build_solids(patches)
    assert ok
