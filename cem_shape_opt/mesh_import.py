"""GLB / glTF triangle mesh -> smooth NURBS -> STEP.

A mesh carries no surface definition, so it is *re-surfaced*: each body is
shrink-wrapped by one smooth B-spline patch with the same topology as the
default shell of :mod:`cad_io` (periodic around the body, clamped nose to
tail, both ends closing in a tangent-continuous pole). The result is a
watertight solid that the PO solver and the optimiser accept directly.

Method (per body):

1. body axis = longest principal axis of the mesh surface (or user choice);
2. the mesh is cut by planes normal to that axis at cosine-clustered stations
   (dense near the nose and tail, where the radius changes fastest);
3. in every cut, a dense fan of rays from the section centre finds the
   outermost mesh crossings; that outline is resampled by arc length (so
   wings and fins, long but narrow in angle, are followed), and rows are
   added where the section changes abruptly along the axis;
4. a periodic x clamped B-spline surface is least-squares fitted to the grid,
   refining the control net until the requested tolerance is met.

Because only the outermost crossing along each ray is kept, the patch is the
outer envelope: internal parts, re-entrant pockets and sharp edges are not
reproduced. :class:`FitReport` quantifies this (surface deviation from the
mesh, and the share of mesh area that lies on the fitted skin).

No third-party mesh library is used and nothing touches the network.

    patches, report = glb_to_step("part.glb", "part.step")
    python -m cem_shape_opt.mesh_import part.glb part.step

B-Rep input (STEP / IGES) can be re-skinned the same way: the CAD faces are
tessellated by OpenCascade, faces that touch are welded into bodies, and the
same fit runs on that mesh. Use it to overlay one smooth skin on a model made
of many trimmed faces, open surfaces or separate parts:

    patches, report = cad_to_skin("airframe.step", "airframe_skin.step")
    python -m cem_shape_opt.mesh_import airframe.step airframe_skin.step
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
from dataclasses import asdict, dataclass, field, replace
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

__all__ = [
    "MeshImportError",
    "FitOptions",
    "FitReport",
    "read_gltf",
    "fit_mesh",
    "build_solids",
    "glb_to_step",
    "split_mesh",
    "tessellate_shape",
    "reskin_shape",
    "cad_to_skin",
]

MESH_EXT = {".glb", ".gltf"}
CAD_EXT = {".step", ".stp", ".iges", ".igs"}
MAX_TRIANGLES = 8_000_000


class MeshImportError(ValueError):
    """The mesh file cannot be read or cannot be fitted."""


# --------------------------------------------------------------------------
# glTF 2.0 reader (GLB container, or .gltf JSON with embedded / sidecar buffers)
# --------------------------------------------------------------------------

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_UNSUPPORTED = {
    "KHR_draco_mesh_compression": "Draco-compressed",
    "EXT_meshopt_compression": "meshopt-compressed",
}


def _split_glb(data: bytes) -> Tuple[dict, Optional[bytes]]:
    if len(data) < 20:
        raise MeshImportError("file too short to be a GLB")
    magic, version, _length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        raise MeshImportError("not a GLB file (bad magic)")
    if version != 2:
        raise MeshImportError(f"unsupported GLB version {version}; only glTF 2.0 is supported")
    off, doc, blob = 12, None, None
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        chunk = data[off : off + clen]
        if len(chunk) < clen:
            raise MeshImportError("truncated GLB chunk")
        if ctype == _CHUNK_JSON and doc is None:
            doc = json.loads(chunk.decode("utf-8"))
        elif ctype == _CHUNK_BIN and blob is None:
            blob = chunk
        off += clen + (-clen % 4)
    if doc is None:
        raise MeshImportError("GLB has no JSON chunk")
    return doc, blob


def _load_buffers(doc: dict, blob: Optional[bytes], base_dir: Optional[str]) -> List[bytes]:
    out = []
    for i, b in enumerate(doc.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            if blob is None or i != 0:
                raise MeshImportError(f"buffer {i} has no data")
            out.append(blob)
        elif uri.startswith("data:"):
            try:
                out.append(base64.b64decode(uri.split(",", 1)[1]))
            except Exception as ex:
                raise MeshImportError(f"buffer {i}: bad data URI") from ex
        else:
            if base_dir is None:
                raise MeshImportError(
                    f"buffer {i} is an external file ({os.path.basename(uri)!r}); "
                    "export as a single .glb (or .gltf with embedded buffers)"
                )
            from urllib.parse import unquote

            p = os.path.realpath(os.path.join(base_dir, unquote(uri)))
            if os.path.commonpath([p, os.path.realpath(base_dir)]) != os.path.realpath(base_dir):
                raise MeshImportError(f"buffer {i}: path escapes the model folder")
            with open(p, "rb") as fh:
                out.append(fh.read())
    return out


def _accessor(doc: dict, buffers: List[bytes], idx: int) -> np.ndarray:
    try:
        acc = doc["accessors"][idx]
        if "sparse" in acc:
            raise MeshImportError("sparse accessors are not supported")
        dtype = np.dtype(_COMP[acc["componentType"]]).newbyteorder("<")
        ncomp = _NCOMP[acc["type"]]
        count = int(acc["count"])
        if "bufferView" not in acc:
            return np.zeros((count, ncomp))
        bv = doc["bufferViews"][acc["bufferView"]]
        buf = buffers[bv["buffer"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or dtype.itemsize * ncomp)
        if count == 0:
            return np.zeros((0, ncomp))
        arr = np.ndarray((count, ncomp), dtype=dtype, buffer=buf, offset=off, strides=(stride, dtype.itemsize))
    except MeshImportError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as ex:
        raise MeshImportError(f"malformed glTF accessor {idx}: {ex}") from ex
    out = arr.astype(np.float64 if dtype.kind == "f" else np.int64)
    if acc.get("normalized") and dtype.kind != "f":
        info = np.iinfo(dtype)
        out = np.maximum(out / float(info.max), -1.0) if dtype.kind == "i" else out / float(info.max)
    return out


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=float).reshape(4, 4).T  # column-major
    M = np.eye(4)
    if "scale" in node:
        M = np.diag(list(node["scale"]) + [1.0]) @ M
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
        x, y, z, w = x / n, y / n, z / n, w / n
        R = np.eye(4)
        R[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        M = R @ M
    if "translation" in node:
        T = np.eye(4)
        T[:3, 3] = node["translation"]
        M = T @ M
    return M


def _primitive_triangles(doc, buffers, prim) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    mode = prim.get("mode", 4)
    if mode not in (4, 5, 6) or "POSITION" not in prim.get("attributes", {}):
        return None  # points / lines carry no surface
    V = _accessor(doc, buffers, prim["attributes"]["POSITION"])[:, :3]
    if "indices" in prim:
        I = _accessor(doc, buffers, prim["indices"]).astype(np.int64).ravel()
    else:
        I = np.arange(len(V), dtype=np.int64)
    if mode == 4:
        F = I[: len(I) // 3 * 3].reshape(-1, 3)
    elif mode == 5:  # strip
        if len(I) < 3:
            return None
        F = np.stack([I[:-2], I[1:-1], I[2:]], axis=1)
        F[1::2] = F[1::2][:, [1, 0, 2]]
    else:  # fan
        if len(I) < 3:
            return None
        F = np.stack([np.full(len(I) - 2, I[0]), I[1:-1], I[2:]], axis=1)
    if len(F) and (F.min() < 0 or F.max() >= len(V)):
        raise MeshImportError("triangle index out of range")
    return V, F


def read_gltf(
    source: Union[str, bytes, os.PathLike],
    scale: float = 1000.0,
    up: str = "y",
) -> Tuple[np.ndarray, np.ndarray]:
    """Read every triangle of the default scene of a GLB / glTF file.

    Node transforms are applied. ``scale`` converts file units to model units
    (glTF is metres, the CAD side is mm -> 1000). ``up="y"`` (the glTF
    convention) is rotated to the Z-up frame used by the solver
    ((x, y, z) -> (x, -z, y)); ``up="z"`` keeps the axes as they are.

    Returns ``(vertices (n, 3) float, triangles (m, 3) int)``.
    """
    base_dir = None
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        base_dir = os.path.dirname(os.path.abspath(os.fspath(source)))
        with open(source, "rb") as fh:
            data = fh.read()
    if data[:4] == b"glTF":
        doc, blob = _split_glb(data)
    else:
        try:
            doc, blob = json.loads(data.decode("utf-8")), None
        except Exception as ex:
            raise MeshImportError("not a GLB or glTF file") from ex
    if not isinstance(doc, dict) or str(doc.get("asset", {}).get("version", "2.0"))[:1] != "2":
        raise MeshImportError("only glTF 2.0 is supported")
    for ext in doc.get("extensionsRequired", []):
        if ext in _UNSUPPORTED:
            raise MeshImportError(
                f"{_UNSUPPORTED[ext]} meshes are not supported; re-export the GLB without mesh compression"
            )
    buffers = _load_buffers(doc, blob, base_dir)
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    scenes = doc.get("scenes", [])
    if scenes:
        roots = scenes[min(int(doc.get("scene", 0)), len(scenes) - 1)].get("nodes", [])
    else:
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]

    Vs, Fs, off, ntri = [], [], 0, 0
    cache = {}
    stack = [(r, np.eye(4), 0) for r in roots]
    visited = 0
    while stack:
        ni, M, depth = stack.pop()
        visited += 1
        if depth > 64 or visited > 200_000 or not (0 <= ni < len(nodes)):
            raise MeshImportError("malformed glTF node hierarchy")
        node = nodes[ni]
        M = M @ _node_matrix(node)
        if "mesh" in node and 0 <= node["mesh"] < len(meshes):
            for pi, prim in enumerate(meshes[node["mesh"]].get("primitives", [])):
                key = (node["mesh"], pi)
                if key not in cache:
                    cache[key] = _primitive_triangles(doc, buffers, prim)
                if cache[key] is None:
                    continue
                V, F = cache[key]
                ntri += len(F)
                if ntri > MAX_TRIANGLES:
                    raise MeshImportError(f"mesh has more than {MAX_TRIANGLES:,} triangles; decimate it first")
                Vs.append(V @ M[:3, :3].T + M[:3, 3])
                Fs.append(F + off)
                off += len(V)
        stack.extend((c, M, depth + 1) for c in node.get("children", []))
    if not Fs or ntri == 0:
        raise MeshImportError("the file contains no triangles")
    V = np.concatenate(Vs) * float(scale)
    F = np.concatenate(Fs)
    if not np.isfinite(V).all():
        raise MeshImportError("mesh has non-finite vertex positions")
    if up.lower() == "y":
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    elif up.lower() != "z":
        raise MeshImportError("up must be 'y' or 'z'")
    return V, F


# --------------------------------------------------------------------------
# Mesh utilities
# --------------------------------------------------------------------------


def _clean_mesh(V: np.ndarray, F: np.ndarray, return_keep: bool = False):
    """Weld coincident vertices, drop degenerate triangles. Returns V, F, bbox
    diagonal (and, with ``return_keep``, the mask of triangles that were kept)."""
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if not diag > 0:
        raise MeshImportError("mesh has zero size")
    q = np.round((V - V.min(0)) / (diag * 1e-7)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    V, F = V[first], inv.reshape(-1)[F]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = area > (diag * 1e-9) ** 2
    if not keep.any():
        raise MeshImportError("mesh has no triangles with non-zero area")
    if return_keep:
        return V, F[keep], diag, keep
    return V, F[keep], diag


def _tri_areas(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _components(n_vert: int, F: np.ndarray) -> np.ndarray:
    """Connected-component label per triangle (triangles sharing a vertex)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i = np.concatenate([F[:, 0], F[:, 1]])
    j = np.concatenate([F[:, 1], F[:, 2]])
    g = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_vert, n_vert))
    _, lab = connected_components(g, directed=False)
    return lab[F[:, 0]]


def split_mesh(V: np.ndarray, F: np.ndarray, point, normal):
    """Cut a mesh by the plane through ``point`` with ``normal``.

    Triangles crossing the plane are split exactly on it. Returns ``(V2,
    F_below, F_above)``: ``V2`` is ``V`` with the new cut vertices appended (so
    existing indices stay valid), ``F_above`` lies on the side the normal
    points to. The cut is left open; the fitter closes each part smoothly.
    """
    V = np.asarray(V, dtype=float).reshape(-1, 3)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    s = (V - np.asarray(point, dtype=float)) @ n
    eps = 1e-9 * max(float(np.ptp(V, axis=0).max()), 1.0)
    s = np.where(np.abs(s) < eps, 0.0, s)
    sf = s[F]
    above, below = (sf >= 0).all(1), (sf <= 0).all(1)
    lo, hi = [F[below & ~above]], [F[above]]
    X = F[~above & ~below]
    if len(X):
        sx = s[X]
        # rotate each triangle so vertex 0 is the one alone on its side
        pos = sx > 0
        lone_pos = pos.sum(1) == 1
        # (a vertex exactly on the plane counts with the two-vertex side)
        lone = np.where(lone_pos[:, None], pos, sx < 0)
        ok = lone.sum(1) == 1
        X, sx, lone, lone_pos = X[ok], sx[ok], lone[ok], lone_pos[ok]
        k = np.argmax(lone, axis=1)
        r = np.arange(len(X))
        i0, i1, i2 = X[r, k], X[r, (k + 1) % 3], X[r, (k + 2) % 3]
        t1 = (s[i0] / (s[i0] - s[i1]))[:, None]
        t2 = (s[i0] / (s[i0] - s[i2]))[:, None]
        P1 = V[i0] + t1 * (V[i1] - V[i0])
        P2 = V[i0] + t2 * (V[i2] - V[i0])
        j1 = len(V) + np.arange(len(X))
        j2 = j1 + len(X)
        V = np.concatenate([V, P1, P2])
        tip = np.stack([i0, j1, j2], axis=1)
        quad = np.concatenate([np.stack([j1, i1, i2], axis=1), np.stack([j1, i2, j2], axis=1)])
        qmask = np.concatenate([lone_pos, lone_pos])
        hi += [tip[lone_pos], quad[~qmask]]
        lo += [tip[~lone_pos], quad[qmask]]
    return V, np.concatenate(lo), np.concatenate(hi)


def _sample_mesh(V, F, n: int, rng, return_tri: bool = False):
    """Area-weighted random points on the mesh (optionally with their triangle index)."""
    area = _tri_areas(V, F)
    t = rng.choice(len(F), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    a, b, c = V[F[t, 0]], V[F[t, 1]], V[F[t, 2]]
    pts = (1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b + (r1 * r2)[:, None] * c
    return (pts, t) if return_tri else pts


def _point_tri_dist2(P, A, B, C):
    """Squared distance from points P to triangles (A, B, C), broadcast (Ericson)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v = np.where(den != 0, vb / den, 0.0)
        w = np.where(den != 0, vc / den, 0.0)
        Q = A + ab * v[..., None] + ac * w[..., None]  # interior
        t = np.clip(np.nan_to_num(d1 / (d1 - d3)), 0, 1)
        Qab = A + ab * t[..., None]
        t = np.clip(np.nan_to_num(d2 / (d2 - d6)), 0, 1)
        Qac = A + ac * t[..., None]
        t = np.clip(np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6))), 0, 1)
        Qbc = B + (C - B) * t[..., None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (den > 0)
    dd = lambda X: ((P - X) ** 2).sum(-1)  # noqa: E731
    edge = np.minimum(np.minimum(dd(Qab), dd(Qac)), dd(Qbc))
    return np.where(inside, np.minimum(dd(Q), edge), edge)


class _MeshDistance:
    """Distance from points to a mesh: exact point-triangle distance over the
    triangles owning the k nearest surface samples."""

    def __init__(self, V, F, rng, n_samples: int = 200_000, k: int = 8):
        S, t = _sample_mesh(V, F, n_samples, rng, return_tri=True)
        S = np.concatenate([S, V[F].mean(1), V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]])
        self.tri = np.concatenate([t, np.tile(np.arange(len(F)), 4)])
        self.T = V[F]
        self.k = min(k, len(S))
        self.tree = cKDTree(S)

    def __call__(self, P: np.ndarray) -> np.ndarray:
        cand = self.tri[self.tree.query(P, k=self.k)[1]].reshape(len(P), self.k)
        T = self.T[cand]  # (n, k, 3, 3)
        d2 = _point_tri_dist2(P[:, None, :], T[:, :, 0], T[:, :, 1], T[:, :, 2])
        return np.sqrt(d2.min(1))


def _dist_to_grid(Q, G) -> np.ndarray:
    """Distance from points Q to a surface given as a dense (nu, nv, 3) grid
    (periodic in u): nearest sample, then projection on its tangent plane."""
    du = np.roll(G, -1, 0) - np.roll(G, 1, 0)
    dv = np.gradient(G, axis=1)
    n = np.cross(du, dv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln > 0, ln, 1), 0.0).reshape(-1, 3)
    h = np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1)).reshape(-1)
    d, i = cKDTree(G.reshape(-1, 3)).query(Q)
    dn = np.abs(((Q - G.reshape(-1, 3)[i]) * n[i]).sum(-1))
    lateral = np.sqrt(np.maximum(d**2 - dn**2, 0.0))
    return np.where((lateral <= h[i]) & (ln.reshape(-1)[i] > 0), dn, d)


def _frame(V, F, axis) -> np.ndarray:
    """Right-handed frame rows (e0 body axis, e1, e2) with e1 x e2 = e0."""
    if axis is None or (isinstance(axis, str) and axis.lower() == "auto"):
        # exact second moments of the surface: int x x^T dA over every triangle
        area = _tri_areas(V, F)
        T = V[F]
        mu = (T.mean(1) * area[:, None]).sum(0) / area.sum()
        T = T - mu
        sv = T.sum(1)
        M = np.einsum("t,tvi,tvj->ij", area, T, T) + np.einsum("t,ti,tj->ij", area, sv, sv)
        w, U = np.linalg.eigh(M / 12.0)
        e0 = U[:, -1]
        # snap to a world axis when nearly aligned, keeps symmetric models tidy
        k = int(np.argmax(np.abs(e0)))
        if abs(e0[k]) > 0.985:
            e0 = np.eye(3)[k]
        elif e0[k] < 0:
            e0 = -e0
    elif isinstance(axis, str):
        try:
            e0 = np.eye(3)["xyz".index(axis.lower())]
        except ValueError:
            raise MeshImportError("axis must be 'auto', 'x', 'y', 'z' or a 3-vector") from None
    else:
        e0 = np.asarray(axis, dtype=float).reshape(3)
        if not np.linalg.norm(e0) > 0:
            raise MeshImportError("axis vector has zero length")
        e0 = e0 / np.linalg.norm(e0)
    # e1: world axis least aligned with e0, made orthogonal (deterministic)
    k = int(np.argmin(np.abs(e0)))
    if np.allclose(np.abs(e0), [1, 0, 0]):
        k = 1  # x-axis body -> (x, y, z), same as the default shell
    e1 = np.eye(3)[k] - e0[k] * e0
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e0, e1)
    return np.stack([e0, e1, e2])


# --------------------------------------------------------------------------
# Outer-envelope sampling
# --------------------------------------------------------------------------


def _section_segments(h, Y, F, hj):
    """2-D segments (m, 2, 2) where the plane h = hj cuts the triangles."""
    hf = h[F] - hj
    hf[hf == 0.0] = 1e-300
    straddle = (hf.min(1) < 0) & (hf.max(1) > 0)
    if not straddle.any():
        return np.zeros((0, 2, 2))
    f, d = F[straddle], hf[straddle]
    pts = np.empty((len(f), 3, 2))
    valid = np.empty((len(f), 3), dtype=bool)
    for e, (p, q) in enumerate(((0, 1), (1, 2), (2, 0))):
        dp, dq = d[:, p], d[:, q]
        valid[:, e] = dp * dq < 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(valid[:, e], dp / (dp - dq), 0.0)
        pts[:, e] = Y[f[:, p]] + t[:, None] * (Y[f[:, q]] - Y[f[:, p]])
    order = np.argsort(~valid, axis=1, kind="stable")[:, :2]
    return np.take_along_axis(pts, order[:, :, None], axis=1)


def _outer_radius(seg, c, dirs, chunk=4000):
    """Largest ray parameter r >= 0 with c + r*dir on a segment, per direction (NaN = miss)."""
    r = np.full(len(dirs), -np.inf)
    for s in range(0, len(seg), chunk):
        P = seg[s : s + chunk, 0] - c
        E = seg[s : s + chunk, 1] - seg[s : s + chunk, 0]
        den = dirs[None, :, 0] * E[:, None, 1] - dirs[None, :, 1] * E[:, None, 0]
        wxe = (P[:, 0] * E[:, 1] - P[:, 1] * E[:, 0])[:, None]
        wxd = P[:, None, 0] * dirs[None, :, 1] - P[:, None, 1] * dirs[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = wxe / den
            ss = wxd / den
        ok = (np.abs(den) > 1e-300) & (ss >= -1e-9) & (ss <= 1 + 1e-9) & (rr >= 0)
        r = np.maximum(r, np.where(ok, rr, -np.inf).max(0))
    r[~np.isfinite(r)] = np.nan
    return r


def _fill_periodic(r):
    """Fill NaNs of a periodic 1-D array by linear interpolation; False if all NaN."""
    ok = np.isfinite(r)
    if ok.all():
        return True
    if not ok.any():
        return False
    n = len(r)
    k = np.arange(n)
    xp = np.concatenate([k[ok] - n, k[ok], k[ok] + n])
    r[~ok] = np.interp(k[~ok], xp, np.tile(r[ok], 3))
    return True


def _sample_envelope(V, F, frame, n_theta: int, n_stations: int):
    """Outer-mould-line grid in the body frame.

    Returns ``D`` (n_theta, n_rows, 3) in body coordinates (h, y, z) with the
    two poles as first / last column, the row parameters ``s`` in [0, 1]
    (normalised mean arc length nose to tail) and the fraction of rays that
    hit nothing.
    """
    X = V @ frame.T  # (n, 3): h, y, z
    h, Y = X[:, 0].copy(), X[:, 1:].copy()
    used = np.unique(F)
    h0, h1 = float(h[used].min()), float(h[used].max())
    L = h1 - h0
    if not L > 0:
        raise MeshImportError("body has zero length along its axis")
    half = 0.5 * (Y[used].max(0) - Y[used].min(0))
    half = np.maximum(half, 1e-6 * L)

    s = (np.arange(n_stations) + 0.5) / n_stations
    hs = h0 + L * 0.5 * (1 - np.cos(np.pi * s))
    # elliptical ray fan: uniform in the ellipse parameter of the body's cross
    # extents, so that flat sections (wings, fins) get rays towards their tips
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    dirs = np.stack([half[0] * np.cos(th), half[1] * np.sin(th)], axis=1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    segs, cen = [], np.full((n_stations, 2), np.nan)
    for j, hj in enumerate(hs):
        sg = _section_segments(h, Y, F, hj)
        segs.append(sg)
        if len(sg):
            ln = np.linalg.norm(sg[:, 1] - sg[:, 0], axis=1)
            if ln.sum() > 0:
                cen[j] = ((sg[:, 0] + sg[:, 1]) * 0.5 * ln[:, None]).sum(0) / ln.sum()
    # poles: centre of the extreme vertices
    eps = 1e-6 * L
    pole0 = Y[used][h[used] <= h0 + eps].mean(0)
    pole1 = Y[used][h[used] >= h1 - eps].mean(0)
    okc = np.isfinite(cen[:, 0])
    if not okc.any():
        raise MeshImportError("could not section the mesh along its axis")
    sx = np.concatenate([[0.0], s[okc], [1.0]])
    for k in range(2):
        cx = np.concatenate([[pole0[k]], cen[okc, k], [pole1[k]]])
        c = np.interp(s, sx, cx)
        # light smoothing of the centre line keeps the ray fans coherent
        w = max(1, n_stations // 40)
        pad = np.concatenate([np.full(w, pole0[k]), c, np.full(w, pole1[k])])
        cen[:, k] = np.convolve(pad, np.ones(2 * w + 1) / (2 * w + 1), mode="valid")

    # Outer contour of every section: a dense ray fan finds the outermost
    # crossings, and the resulting closed outline is resampled uniformly by arc
    # length (top to bottom on either side). Sampling by angle instead would
    # give a wing or fin, which is long but subtends a few degrees, almost no
    # points and the fit could not follow it.
    n_fan = max(8 * n_theta, 1440)
    ang = np.concatenate([np.arctan2(half[1] * np.sin(t), half[0] * np.cos(t))
                          for t in [2 * np.pi * np.arange(n_fan) / n_fan]]
                         + [2 * np.pi * np.arange(n_fan // 2) / (n_fan // 2) - np.pi])
    ang = np.unique(np.mod(ang - np.pi / 2, 2 * np.pi)) + np.pi / 2  # start at "up" (+e2)
    fan = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    i_half = int(np.searchsorted(ang, 1.5 * np.pi))
    nh = n_theta // 2
    G = np.full((n_theta, n_stations, 2), np.nan)
    n_miss = 0
    for it in range(2):
        for j in range(n_stations):
            if not len(segs[j]):
                continue
            r = _outer_radius(segs[j], cen[j], fan)
            ok = np.isfinite(r)
            if it == 1:
                n_miss += int((~ok).sum())
            if ok.sum() < 8:
                G[:, j] = np.nan
                continue
            P = cen[j] + r[:, None] * fan
            if it == 0:
                # re-centre on the area centroid of the outline (stays inside a
                # fuselage with wings, where the perimeter centroid may not)
                Q = P[ok]
                x0_, y0_, x1_, y1_ = Q[:, 0], Q[:, 1], np.roll(Q[:, 0], -1), np.roll(Q[:, 1], -1)
                cr = x0_ * y1_ - x1_ * y0_
                if abs(cr.sum()) > 1e-12:
                    cen[j] = [((x0_ + x1_) * cr).sum() / (3 * cr.sum()), ((y0_ + y1_) * cr).sum() / (3 * cr.sum())]
                continue
            for lo, hi, dst in ((0, i_half, slice(0, nh)), (i_half, len(ang), slice(nh, n_theta))):
                idx = np.concatenate([np.arange(lo, hi), [hi % len(ang)]])
                idx = idx[ok[idx]]
                if len(idx) < 2 or not (ok[lo] or ok[idx[0]]):
                    continue
                Q = P[idx]
                # close each half on the exact up / down rays so the halves meet
                arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
                if arc[-1] <= 0:
                    G[dst, j] = Q[0]
                    continue
                t = np.linspace(0, arc[-1], (dst.stop - dst.start) + 1)[:-1]
                G[dst, j] = np.stack([np.interp(t, arc, Q[:, 0]), np.interp(t, arc, Q[:, 1])], axis=1)
        if it == 0:  # smooth the re-centred axis before the final pass
            for k in range(2):
                w = max(1, n_stations // 40)
                pad = np.concatenate([np.full(w, cen[0, k]), cen[:, k], np.full(w, cen[-1, k])])
                cen[:, k] = np.convolve(pad, np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
    miss = n_miss / float(n_stations * len(ang))
    good = np.where(np.isfinite(G).all(axis=(0, 2)))[0]
    if not len(good):
        raise MeshImportError("no mesh surface found around the body axis")
    if len(good) < n_stations:  # stations in a gap along the axis: bridge between neighbours
        bad = np.setdiff1d(np.arange(n_stations), good)
        sg_ = np.concatenate([[0.0], s[good], [1.0]])
        for k, pole in ((0, (pole0[0], pole1[0])), (1, (pole0[1], pole1[1]))):
            for i in range(n_theta):
                G[i, bad, k] = np.interp(s[bad], sg_, np.concatenate([[pole[0]], G[i, good, k], [pole[1]]]))

    D = np.empty((n_theta, n_stations + 2, 3))
    D[:, 1:-1, 0] = hs[None, :]
    D[:, 1:-1, 1:] = G
    D[:, 0] = [h0, pole0[0], pole0[1]]
    D[:, -1] = [h1, pole1[0], pole1[1]]

    # Steps. Wherever consecutive rows are far apart, rows are added across the
    # gap by linear interpolation: at a blunt nose or tail (the first station
    # sits a hair from the end plane, so the pole jumps to a full-size ring)
    # this lays rows on the end face, and where a wing or fin ends abruptly
    # along the axis it builds the closing wall instead of leaving a jump that
    # the spline would overshoot.
    # The nose-to-tail parameter is arc length measured on the body scaled to
    # unit length / width / height: for an ellipsoidal end this is the
    # eccentric angle (the smoothest choice). A 4-norm over the section is
    # used, so a step that only part of the section takes still gets room.
    metric = np.array([1.0 / L, 0.5 / half[0], 0.5 / half[1]])

    def step_len(A, B):
        d2 = (((B - A) * metric) ** 2).sum(-1)
        return (d2**2).mean(0) ** 0.25

    st = np.atleast_1d(step_len(D[:, :-1], D[:, 1:]))
    ref = max(float(np.median(st[1:-1])) if len(st) > 2 else float(np.median(st)), 1e-9)
    rows = [D[:, :1]]
    for j in range(D.shape[1] - 1):
        n_ins = int(min(64, np.ceil(st[j] / (1.5 * ref)))) - 1
        if n_ins > 0:
            t = (np.arange(1, n_ins + 1) / (n_ins + 1))[None, :, None]
            rows.append(D[:, j : j + 1] * (1 - t) + D[:, j + 1 : j + 2] * t)
        rows.append(D[:, j + 1 : j + 2])
    D = np.concatenate(rows, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step_len(D[:, :-1], D[:, 1:]))])
    return D, arc / arc[-1], miss


# --------------------------------------------------------------------------
# B-spline least squares (periodic u, clamped v with tangent-continuous poles)
# --------------------------------------------------------------------------


def _periodic_basis(u: np.ndarray, n: int, p: int) -> np.ndarray:
    """(len(u), n) uniform periodic B-spline basis on [0, 1)."""
    t = np.arange(-p, n + p + 1) / n
    B = BSpline.design_matrix(np.mod(u, 1.0), t, p).toarray()  # (m, n + p)
    out = B[:, :n].copy()
    out[:, :p] += B[:, n:]
    return out


def _clamped_knots(n: int, p: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.linspace(0, 1, n - p + 1)
    m = np.ones(len(k), dtype=int)
    m[0] = m[-1] = p + 1
    return k, m, np.repeat(k, m)


def _clamped_basis(v: np.ndarray, n: int, p: int) -> np.ndarray:
    return BSpline.design_matrix(np.clip(v, 0.0, 1.0), _clamped_knots(n, p)[2], p).toarray()


def _second_diff(n: int, periodic: bool) -> np.ndarray:
    if periodic:
        return np.roll(np.eye(n), -1, 1) - 2 * np.eye(n) + np.roll(np.eye(n), 1, 1)
    return np.diff(np.eye(n), 2, axis=0)


def _fit_grid(D, s, nu: int, nv: int, p: int, smooth: float) -> np.ndarray:
    """Least-squares control net (nu, nv, 3) in body coordinates."""
    K = D.shape[0]
    u = np.arange(K) / K
    Bu = _periodic_basis(u, nu, p)
    Bv = _clamped_basis(s, nv, p)
    lam = float(smooth)
    # around the body: unconstrained periodic fit of every station
    Au = Bu.T @ Bu + lam * (K / nu) * _second_diff(nu, True).T @ _second_diff(nu, True)
    X = np.linalg.solve(Au + 1e-12 * np.eye(nu), Bu.T @ D.reshape(K, -1)).reshape(nu, len(s), 3)
    # along the body: rows 0 / -1 are the poles; rows 1 / -2 share the pole's
    # axial coordinate so the surface is tangent-plane continuous there
    Lv = _second_diff(nv, False)
    Av = Bv.T @ Bv + lam * (len(s) / nv) * Lv.T @ Lv
    C = np.empty((nu, nv, 3))
    for k in range(3):
        fixed = {0: X[:, 0, k], nv - 1: X[:, -1, k]}
        if k == 0:
            fixed[1] = X[:, 0, 0]
            fixed[nv - 2] = X[:, -1, 0]
        fi = sorted(fixed)
        fr = [i for i in range(nv) if i not in fixed]
        Cf = np.stack([fixed[i] for i in fi], axis=1)  # (nu, n_fixed)
        rhs = X[:, :, k] @ Bv - Cf @ Av[fi, :]
        C[:, fr, k] = np.linalg.solve(Av[np.ix_(fr, fr)] + 1e-12 * np.eye(len(fr)), rhs[:, fr].T).T
        C[:, fi, k] = Cf
    # exact poles (a single point each)
    C[:, 0] = D[0, 0]
    C[:, -1] = D[0, -1]
    return C


def _eval_grid(C, p: int, n_u: int, n_v: int) -> np.ndarray:
    nu, nv = C.shape[:2]
    Bu = _periodic_basis(np.arange(n_u) / n_u, nu, p)
    Bv = _clamped_basis(np.linspace(0, 1, n_v), nv, p)
    return np.einsum("ai,ijk,bj->abk", Bu, C, Bv)


def _to_patch(C_world, p: int, face_index: int):
    from .cad_io import NurbsPatch

    nu, nv = C_world.shape[:2]
    kv, mv, _ = _clamped_knots(nv, p)
    return NurbsPatch(
        degree_u=p,
        degree_v=p,
        ctrlpts=C_world,
        weights=np.ones((nu, nv)),
        knots_u=np.arange(nu + 1, dtype=float) / nu,
        knots_v=kv,
        mults_u=np.ones(nu + 1, dtype=int),
        mults_v=mv,
        periodic_u=True,
        periodic_v=False,
        natural=True,
        face_index=face_index,
    )


# --------------------------------------------------------------------------
# Public fitting API
# --------------------------------------------------------------------------


@dataclass
class FitOptions:
    """Controls for :func:`fit_mesh`.

    ``mode``: "components" (default) fits one patch per connected mesh body
    (largest first, at most ``max_components``; bodies smaller than
    ``min_component_frac`` of the total area are dropped); "envelope" wraps
    the whole mesh in one patch.
    ``tol_rel``: target RMS deviation as a fraction of the bounding-box
    diagonal; the control net is refined until it is met or ``max_ctrl`` is
    reached. Set ``n_around`` / ``n_along`` to force a fixed net instead.
    ``smooth``: fairing weight (0 = pure least squares).
    """

    mode: str = "components"
    axis: Union[str, Sequence[float]] = "auto"
    tol_rel: float = 1e-3
    n_around: Optional[int] = None
    n_along: Optional[int] = None
    max_ctrl: Tuple[int, int] = (64, 48)
    degree: int = 3
    smooth: float = 1e-4
    max_components: int = 16
    min_component_frac: float = 0.005
    seed: int = 0


@dataclass
class FitReport:
    """Fit quality. Lengths are model units (mm); ``*_rel`` are fractions of
    the mesh bounding-box diagonal.

    ``surface_*``: distance from the fitted NURBS skin to the mesh (how far
    the new surface strays from the original).
    ``mesh_*``: distance from the mesh to the skin; large values mean mesh
    geometry the skin does not follow (interior parts, pockets, sharp edges).
    ``coverage``: share of mesh area within ``coverage_tol`` of the skin.
    """

    n_vertices: int = 0
    n_triangles: int = 0
    bbox: List[float] = field(default_factory=list)
    diagonal: float = 0.0
    mode: str = "envelope"
    n_components: int = 0
    n_fitted: int = 0
    n_dropped: int = 0
    patches: List[dict] = field(default_factory=list)
    surface_rms: float = 0.0
    surface_p95: float = 0.0
    surface_max: float = 0.0
    surface_rms_rel: float = 0.0
    mesh_rms: float = 0.0
    mesh_p95: float = 0.0
    mesh_max: float = 0.0
    coverage: float = 0.0
    coverage_tol: float = 0.0
    ray_miss: float = 0.0
    tol: float = 0.0
    converged: bool = False
    watertight: Optional[bool] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        d = self.diagonal or 1.0
        pct = lambda x: f"{100 * x / d:.3f}%"  # noqa: E731
        lines = [
            f"mesh: {self.n_triangles:,} triangles, {self.n_components} component(s), diagonal {d:.4g} mm",
            f"fit:  {self.n_fitted} patch(es) "
            + ", ".join(f"{p['n_around']}x{p['n_along']}" for p in self.patches)
            + (f", {self.n_dropped} small component(s) dropped" if self.n_dropped else ""),
            f"surface -> mesh: rms {self.surface_rms:.4g} mm ({pct(self.surface_rms)}), "
            f"p95 {self.surface_p95:.4g}, max {self.surface_max:.4g} mm",
            f"mesh -> surface: rms {self.mesh_rms:.4g} mm ({pct(self.mesh_rms)}), "
            f"p95 {self.mesh_p95:.4g}, max {self.mesh_max:.4g} mm",
            f"coverage: {100 * self.coverage:.1f}% of mesh area within {self.coverage_tol:.3g} mm of the skin",
            f"target rms {self.tol:.4g} mm: {'met' if self.converged else 'NOT met'}",
        ]
        if self.watertight is not None:
            lines.append(f"watertight: {self.watertight}")
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


_LEVELS = [(12, 10), (16, 12), (24, 16), (32, 24), (48, 32), (64, 48), (96, 64), (128, 96)]


def _fit_body(V, F, opt: FitOptions, tol: float, face_index: int, rng):
    frame = _frame(V, F, opt.axis)
    p = int(opt.degree)
    fixed = opt.n_around is not None or opt.n_along is not None
    if fixed:
        levels = [(int(opt.n_around or 24), int(opt.n_along or 16))]
    else:
        mu, mv = opt.max_ctrl
        levels = [l for l in _LEVELS if l[0] <= mu and l[1] <= mv] or [(max(mu, p + 1), max(mv, p + 3))]
    levels = [(max(a, p + 1), max(b, p + 3)) for a, b in levels]
    n_theta = max(192, 4 * levels[-1][0])
    n_st = max(160, 4 * levels[-1][1])
    D, s, miss = _sample_envelope(V, F, frame, n_theta, n_st)
    dist = _MeshDistance(V, F, rng)
    C, rms = None, np.inf
    for nu, nv in levels:
        C = _fit_grid(D, s, nu, nv, p, opt.smooth)
        if len(levels) > 1:  # refine until the skin is within tolerance of the mesh
            rms = float(np.sqrt(np.mean(dist(_eval_grid(C, p, 72, 72).reshape(-1, 3) @ frame) ** 2)))
            if rms <= tol:
                break
    patch = _to_patch(C @ frame, p, face_index)
    dense = _eval_grid(C, p, 240, 240) @ frame
    info = dict(n_around=C.shape[0], n_along=C.shape[1], axis=frame[0].tolist(), ray_miss=miss)
    return patch, dense, info, dist


def _occ_points(patch, n_u=120, n_v=120) -> np.ndarray:
    """Points of the patch evaluated by OpenCascade (i.e. what the STEP holds)."""
    from OCP.TColgp import TColgp_Array2OfPnt  # noqa: F401  (ensures OCP is importable)

    surf = patch.to_occ()
    us = (np.arange(n_u) + 0.5) / n_u
    vs = np.linspace(0, 1, n_v)
    out = np.empty((n_u, n_v, 3))
    for i, uu in enumerate(us):
        for j, vv in enumerate(vs):
            q = surf.Value(float(uu), float(vv))
            out[i, j] = (q.X(), q.Y(), q.Z())
    return out.reshape(-1, 3)


def fit_mesh(V: np.ndarray, F: np.ndarray, options: Optional[FitOptions] = None, parts=None, **kw):
    """Fit smooth NURBS patches to a triangle mesh.

    Returns ``(patches, report)``; ``patches`` is a list of
    :class:`cad_io.NurbsPatch` ready for :func:`cad_io.export_step`.
    Keyword arguments override fields of ``options``.

    ``parts``: optional explicit bodies instead of the automatic ones; a list
    of ``(triangles, axis)`` or ``{"faces": triangles, "axis": axis, "name":
    str}`` where ``triangles`` is an (n, 3) index array into ``V`` and ``axis``
    is "auto", "x", "y", "z" or a vector. Use it with :func:`split_mesh` to
    give wings, fins and the fuselage of an aircraft their own skins, each
    lofted along its own span.
    """
    opt = options or FitOptions()
    if kw:
        opt = FitOptions(**{**asdict(opt), **kw})
    if opt.mode not in ("envelope", "components"):
        raise MeshImportError("mode must be 'envelope' or 'components'")
    if not (1 <= int(opt.degree) <= 5):
        raise MeshImportError("degree must be between 1 and 5")
    V = np.asarray(V, dtype=float).reshape(-1, 3)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    part_list = None
    if parts is not None:
        part_list = [p if isinstance(p, dict) else {"faces": p[0], "axis": p[1]} for p in parts]
        if not part_list:
            raise MeshImportError("parts is empty")
        sizes = [len(np.asarray(p["faces"]).reshape(-1, 3)) for p in part_list]
        F = np.concatenate([np.asarray(p["faces"], dtype=np.int64).reshape(-1, 3) for p in part_list])
        part_id = np.repeat(np.arange(len(part_list)), sizes)
        V, F, diag, kept = _clean_mesh(V, F, True)
        part_id = part_id[kept]
    else:
        V, F, diag = _clean_mesh(V, F)
    rng = np.random.default_rng(opt.seed)
    tol = float(opt.tol_rel) * diag
    rep = FitReport(n_vertices=len(V), n_triangles=len(F), diagonal=diag, mode=opt.mode, tol=tol,
                    bbox=np.concatenate([V.min(0), V.max(0)]).tolist())

    lab = _components(len(V), F)
    ids, inv = np.unique(lab, return_inverse=True)
    rep.n_components = len(ids)
    area = _tri_areas(V, F)
    bodies = [F]
    axes = [opt.axis]
    if part_list is not None:
        bodies = [F[part_id == k] for k in range(len(part_list))]
        axes = [p.get("axis", opt.axis) for p in part_list]
        keep = [k for k, Fb in enumerate(bodies) if len(Fb)]
        bodies, axes = [bodies[k] for k in keep], [axes[k] for k in keep]
        part_list = [part_list[k] for k in keep]
        rep.mode = "parts"
    elif opt.mode == "components" and len(ids) > 1:
        a = np.bincount(inv, weights=area)
        order = np.argsort(-a)
        keep = [k for k in order if a[k] >= opt.min_component_frac * a.sum()][: int(opt.max_components)]
        bodies = [F[inv == k] for k in keep]
        rep.n_dropped = len(ids) - len(keep)
        if rep.n_dropped:
            lost = 1 - sum(a[k] for k in keep) / a.sum()
            rep.warnings.append(f"{rep.n_dropped} small component(s) dropped ({100 * lost:.1f}% of mesh area)")
    elif len(ids) > 1:
        rep.warnings.append(
            f"mesh has {len(ids)} separate components; one envelope is wrapped around all of them "
            "(mode='components' fits the large ones individually)"
        )

    patches, dense, misses, dists, fitted = [], [], [], [], []
    for bi, Fb in enumerate(bodies):
        try:
            body_opt = opt if bi >= len(axes) or axes[bi] is opt.axis else replace(opt, axis=axes[bi])
            patch, pts, info, dist = _fit_body(V, Fb, body_opt, tol, bi, rng)
            if part_list is not None and part_list[bi].get("name"):
                info["name"] = str(part_list[bi]["name"])
        except MeshImportError as ex:
            if len(bodies) == 1:
                raise
            rep.warnings.append(f"component {bi} skipped: {ex}")
            rep.n_dropped += 1
            continue
        patches.append(patch)
        dense.append(pts)
        dists.append(dist)
        fitted.append(Fb)
        misses.append(info["ray_miss"])
        rep.patches.append(info)
    if not patches:
        raise MeshImportError("no component could be fitted")
    rep.n_fitted = len(patches)
    if len(patches) > 1:
        rep.warnings.append(
            f"{len(patches)} separate solids that may overlap; the PO solver does not model occlusion between parts"
        )
    rep.ray_miss = float(np.mean(misses))

    # ---- fit error, measured on what OpenCascade will write ----------------
    n_eval = 120 if len(patches) <= 4 else 64
    P = np.concatenate([_occ_points(p, n_eval, n_eval) for p in patches])
    d_s = dists[0](P) if len(dists) == 1 else _MeshDistance(V, np.concatenate(fitted), rng)(P)
    if len(patches) > 1:  # per-patch deviation from its own body
        for info, d_i in zip(rep.patches, np.split(d_s, len(patches))):
            info["surface_rms"] = float(np.sqrt(np.mean(d_i**2)))
            info["surface_max"] = float(d_i.max())
    rep.surface_rms = float(np.sqrt(np.mean(d_s**2)))
    rep.surface_p95 = float(np.percentile(d_s, 95))
    rep.surface_max = float(d_s.max())
    rep.surface_rms_rel = rep.surface_rms / diag
    Q = _sample_mesh(V, F, 60_000, rng)
    d_m = np.min([_dist_to_grid(Q, G) for G in dense], axis=0)
    rep.mesh_rms = float(np.sqrt(np.mean(d_m**2)))
    rep.mesh_p95 = float(np.percentile(d_m, 95))
    rep.mesh_max = float(d_m.max())
    rep.coverage_tol = max(3 * tol, 0.01 * diag)
    rep.coverage = float(np.mean(d_m <= rep.coverage_tol))
    rep.converged = rep.surface_rms <= tol * 1.25

    if not rep.converged:
        rep.warnings.append(
            f"surface deviation {100 * rep.surface_rms_rel:.2f}% of the model size exceeds the "
            f"{100 * opt.tol_rel:.2f}% target (sharp edges or fine detail are smoothed)"
        )
    if rep.coverage < 0.9:
        rep.warnings.append(
            f"only {100 * rep.coverage:.0f}% of the mesh area lies on the fitted skin; the rest is interior, "
            "re-entrant or detached geometry that an outer envelope cannot follow"
        )
    if rep.ray_miss > 0.05:
        rep.warnings.append(
            f"{100 * rep.ray_miss:.0f}% of sampling rays missed the mesh (open or strongly non-convex "
            "sections); gaps were bridged by interpolation"
        )
    return patches, rep


def build_solids(patches):
    """B-Rep of fitted patches: every patch is its own closed solid (one solid,
    or a compound of them). Returns ``(shape, all_watertight)``."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    from .cad_io import build_shape, is_watertight

    solids = [build_shape([p]) for p in patches]
    ok = all(is_watertight(s) for s in solids)
    if len(solids) == 1:
        return solids[0], ok
    bb, comp = BRep_Builder(), TopoDS_Compound()
    bb.MakeCompound(comp)
    for sd in solids:
        bb.Add(comp, sd)
    return comp, ok


def glb_to_step(
    source: Union[str, bytes, os.PathLike],
    out_path: str,
    options: Optional[FitOptions] = None,
    scale: float = 1000.0,
    up: str = "y",
    **kw,
):
    """Convert a GLB / glTF mesh to a STEP file of smooth NURBS solids.

    Returns ``(patches, report)``. ``scale`` and ``up`` as in
    :func:`read_gltf`; other keyword arguments override :class:`FitOptions`.
    """
    from .cad_io import write_step_shape

    V, F = read_gltf(source, scale=scale, up=up)
    patches, rep = fit_mesh(V, F, options, **kw)
    shape, rep.watertight = build_solids(patches)
    write_step_shape(shape, out_path)
    if not rep.watertight:
        rep.warnings.append("exported shape is not watertight")
    return patches, rep


# --------------------------------------------------------------------------
# B-Rep (STEP / IGES) -> smooth skin
# --------------------------------------------------------------------------


def _weld(V: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than ``tol`` (transitively). Returns the merged
    vertices (cluster means) and the old -> new index map."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(V)
    pairs = cKDTree(V).query_pairs(tol, output_type="ndarray")
    if len(pairs) == 0:
        return V, np.arange(n)
    g = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab, minlength=k).astype(float)
    W = np.stack([np.bincount(lab, weights=V[:, a], minlength=k) / cnt for a in range(3)], axis=1)
    return W, lab


def tessellate_shape(
    shape,
    deflection_rel: float = 2e-4,
    angular: float = 0.15,
    weld_rel: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate every face of an OpenCascade shape.

    ``deflection_rel``: chordal error as a fraction of the bounding-box
    diagonal; ``angular``: angular deflection in radians. Vertices of
    different faces closer than ``weld_rel`` x diagonal are merged, so faces
    that meet (even unsewn ones with small CAD gaps) form one connected body.
    Returns ``(V, F)`` in the units of the shape.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        raise MeshImportError("CAD shape is empty")
    x0, y0, z0, x1, y1, z1 = box.Get()
    diag = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))
    if not diag > 0:
        raise MeshImportError("CAD shape has zero size")
    from OCP.BRepTools import BRepTools

    def count() -> int:
        n, ex = 0, TopExp_Explorer(shape, TopAbs_FACE)
        while ex.More():
            tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(ex.Current()), TopLoc_Location())
            n += tri.NbTriangles() if tri is not None else 0
            ex.Next()
        return n

    # detail-heavy models (blade rows, fasteners) are coarsened until they fit the triangle budget
    defl, ang = float(deflection_rel), float(angular)
    for _ in range(4):
        BRepTools.Clean_s(shape)
        BRepMesh_IncrementalMesh(shape, defl * diag, False, ang, True)
        if count() <= MAX_TRIANGLES:
            break
        defl, ang = defl * 3.0, min(ang * 2.0, 0.8)
    else:
        raise MeshImportError(f"tessellation exceeds {MAX_TRIANGLES:,} triangles even at a "
                              f"{100 * defl / 3:.2g}% chordal error; simplify the model")

    Vs, Fs, off = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbTriangles() == 0:
            continue
        trsf = loc.Transformation()
        n = tri.NbNodes()
        P = np.empty((n, 3))
        for i in range(n):
            q = tri.Node(i + 1).Transformed(trsf)
            P[i] = (q.X(), q.Y(), q.Z())
        T = np.empty((tri.NbTriangles(), 3), dtype=np.int64)
        for i in range(len(T)):
            T[i] = tri.Triangle(i + 1).Get()
        Vs.append(P)
        Fs.append(T - 1 + off)
        off += n
    if not Fs:
        raise MeshImportError("CAD shape has no faces that could be triangulated")
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    if weld_rel and weld_rel > 0:
        V, lab = _weld(V, float(weld_rel) * diag)
        F = lab[F]
    return V, F


def reskin_shape(
    shape,
    options: Optional[FitOptions] = None,
    deflection_rel: float = 2e-4,
    angular: float = 0.15,
    weld_rel: float = 1e-4,
    **kw,
):
    """Fit smooth NURBS skins over an OpenCascade B-Rep. Returns ``(patches,
    report)`` as :func:`fit_mesh`; the report's deviations are measured against
    the tessellation, whose own chordal error is ``deflection_rel`` x diagonal."""
    V, F = tessellate_shape(shape, deflection_rel, angular, weld_rel)
    patches, rep = fit_mesh(V, F, options, **kw)
    if rep.n_components > 1:
        rep.warnings.append(
            f"the CAD model tessellates into {rep.n_components} disconnected bodies "
            "(separate parts or unsewn surfaces with gaps above the weld tolerance)"
        )
    return patches, rep


def cad_to_skin(
    source: Union[str, os.PathLike],
    out_path: Optional[str] = None,
    options: Optional[FitOptions] = None,
    deflection_rel: float = 2e-4,
    angular: float = 0.15,
    weld_rel: float = 1e-4,
    **kw,
):
    """Re-skin a STEP / IGES model: read it, fit smooth NURBS solids over its
    outer shape and (if ``out_path`` is given) write them as STEP.

    Returns ``(patches, report)``; keyword arguments override :class:`FitOptions`.
    """
    from .cad_io import read_shape, write_step_shape

    try:
        shape = read_shape(os.fspath(source))
    except (ValueError, IOError) as ex:
        raise MeshImportError(str(ex)) from ex
    patches, rep = reskin_shape(shape, options, deflection_rel, angular, weld_rel, **kw)
    solids, rep.watertight = build_solids(patches)
    if not rep.watertight:
        rep.warnings.append("exported shape is not watertight")
    if out_path:
        write_step_shape(solids, out_path)
    return patches, rep


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m cem_shape_opt.mesh_import",
        description="Convert a GLB / glTF mesh, or re-skin a STEP / IGES model, to a STEP file of smooth NURBS surfaces.",
    )
    ap.add_argument("input", help=".glb / .gltf mesh, or .step / .stp / .iges / .igs CAD model to re-skin")
    ap.add_argument("output", nargs="?",
                    help="STEP file to write (default: input name with .step, or _skin.step for CAD input)")
    ap.add_argument("--mode", choices=["components", "envelope"], default="components",
                    help="components: one skin per mesh body; envelope: one skin around everything")
    ap.add_argument("--axis", default="auto", help="body axis: auto, x, y or z (model frame, after --up)")
    ap.add_argument("--tol", type=float, default=0.1, help="target RMS deviation in %% of the model size")
    ap.add_argument("--n-around", type=int, default=None, help="fixed control points around the body")
    ap.add_argument("--n-along", type=int, default=None, help="fixed control points along the body")
    ap.add_argument("--scale", type=float, default=1000.0, help="file units to mm (glTF is metres: 1000)")
    ap.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the file (glTF: y)")
    ap.add_argument("--smooth", type=float, default=1e-4, help="fairing weight")
    ap.add_argument("--deflection", type=float, default=0.02,
                    help="CAD input: tessellation chordal error in %% of the model size")
    ap.add_argument("--weld", type=float, default=0.01,
                    help="CAD input: faces closer than this (%% of the model size) are joined into one body")
    ap.add_argument("--json", default=None, help="also write the fit report as JSON")
    a = ap.parse_args(argv)
    is_cad = os.path.splitext(a.input)[1].lower() in CAD_EXT
    out = a.output or os.path.splitext(a.input)[0] + ("_skin.step" if is_cad else ".step")
    try:
        from main import _quiet_occ

        _quiet_occ()
    except Exception:  # pragma: no cover
        pass
    try:
        fit = dict(mode=a.mode, axis=a.axis, tol_rel=a.tol / 100.0, n_around=a.n_around, n_along=a.n_along,
                   smooth=a.smooth)
        if is_cad:
            _, rep = cad_to_skin(a.input, out, deflection_rel=a.deflection / 100.0, weld_rel=a.weld / 100.0, **fit)
        else:
            _, rep = glb_to_step(a.input, out, scale=a.scale, up=a.up, **fit)
    except (MeshImportError, OSError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2
    print(rep.format())
    print(f"wrote {out}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep.to_dict(), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
