"""Tessellate a resolved B-Rep into a binary glTF for the viewport.

One mesh, one primitive. Vertices are not shared between B-Rep faces, so chines and
edges stay crisp, and every vertex carries ``_FACE_INDEX`` (the resolved solver face
index). ``mesh.extras.faces`` lists, for each face, its index, body role, materials and
triangle range, so a click on any triangle shows the exact resolved tags.
"""

from __future__ import annotations

import json
import struct
from typing import List, Optional, Sequence

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from . import occ_utils as ou


def face_mesh(face):
    """(vertices (n, 3), triangles (m, 3)) of an already meshed face, outward winding."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    trsf = loc.Transformation()
    n = tri.NbNodes()
    v = np.empty((n, 3))
    for i in range(1, n + 1):
        p = tri.Node(i).Transformed(trsf)
        v[i - 1] = (p.X(), p.Y(), p.Z())
    t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=np.int64).reshape(-1, 3) - 1
    flip = (face.Orientation() == TopAbs_REVERSED) != (trsf.IsNegative())
    if flip:
        t = t[:, [0, 2, 1]]
    return v, t


def tessellate(shape, linear: Optional[float] = None, angular: float = 0.35):
    """Mesh ``shape`` and return one (vertices, triangles) pair per face in explorer order."""
    if linear is None:
        lo, hi = ou.bbox(shape)
        linear = max(float(np.linalg.norm(hi - lo)) * 1.5e-3, 1e-5)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)
    return [face_mesh(f) for f in ou.faces(shape)]


def _normals(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    if len(t):
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        for k in range(3):
            np.add.at(n, t[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(ln > 1e-20, ln, 1.0)


def _pad(b: bytes, fill: bytes = b"\0") -> bytes:
    return b + fill * (-len(b) % 4)


def build_glb(meshes: Sequence[tuple], face_meta: Sequence[dict], extras: Optional[dict] = None) -> bytes:
    """meshes: per-face (vertices, triangles); face_meta: per-face JSON (must hold face_index)."""
    pos, nrm, fid, idx, metas = [], [], [], [], []
    v0 = t0 = 0
    for (v, t), meta in zip(meshes, face_meta):
        m = dict(meta)
        m["tri_start"], m["tri_count"] = t0, int(len(t))
        metas.append(m)
        if len(v) == 0:
            continue
        pos.append(v)
        nrm.append(_normals(v, t))
        fid.append(np.full(len(v), float(meta["face_index"])))
        idx.append(t + v0)
        v0 += len(v)
        t0 += len(t)
    P = np.concatenate(pos).astype("<f4") if pos else np.zeros((0, 3), "<f4")
    N = np.concatenate(nrm).astype("<f4") if nrm else np.zeros((0, 3), "<f4")
    F = np.concatenate(fid).astype("<f4") if fid else np.zeros((0,), "<f4")
    I = np.concatenate(idx).astype("<u4") if idx else np.zeros((0, 3), "<u4")
    chunks = [P.tobytes(), N.tobytes(), F.tobytes(), I.tobytes()]
    views, off = [], 0
    for c, target in zip(chunks, (34962, 34962, 34962, 34963)):
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(c), "target": target})
        off += len(_pad(c))
    doc = {
        "asset": {"version": "2.0", "generator": "nurbs-cad aircraft_editor"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "aircraft"}],
        "meshes": [{"name": "aircraft", "extras": {"faces": metas, **(extras or {})},
                    "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "_FACE_INDEX": 2}, "indices": 3,
                                    "mode": 4}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3",
             "min": P.min(axis=0).tolist() if len(P) else [0, 0, 0], "max": P.max(axis=0).tolist() if len(P) else [0, 0, 0]},
            {"bufferView": 1, "componentType": 5126, "count": len(N), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(F), "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5125, "count": int(I.size), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": off}],
    }
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    binary = b"".join(_pad(c) for c in chunks)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def read_glb(data: bytes):
    """(json document, binary chunk) of a GLB; used by the tests."""
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + n].decode())
    return doc, data[20 + n + 8:]


def keep_in_meshes(results) -> List[dict]:
    """Coarse meshes of keep-in volumes and of the parts of them that stick out (for the overlay)."""
    out = []
    for r in results:
        for kind, shp in (("volume", r.shape), ("collision", r.region_shape)):
            if shp is None or (kind == "collision" and r.status not in ("protrudes", "outside")):
                continue
            ms = tessellate(shp, None, 0.5)
            vs, ts, off = [], [], 0
            for v, t in ms:
                vs.append(v)
                ts.append(t + off)
                off += len(v)
            if not vs or not off:
                continue
            out.append(dict(id=r.id, kind=kind, positions=np.round(np.concatenate(vs), 5).reshape(-1).tolist(),
                            indices=np.concatenate(ts).reshape(-1).tolist()))
    return out
