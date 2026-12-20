"""Web-ready result export: binary glTF (GLB) with vertex colours for the
Three.js viewport, plus the raw fields as JSON.

Fields: ``cp``, ``mach`` (isentropic surface Mach number from the wall
pressure), ``wall_shear`` (Pa), ``y_plus``; ``von_mises`` (MPa) and
``displacement`` (mm).  Geometry stays in the body frame (metres, z up); the
GLB root node rotates it to glTF's y-up convention.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

# compact "turbo"-like colour ramp (blue - cyan - green - yellow - red)
_RAMP = np.array([[48, 18, 59], [70, 107, 227], [40, 187, 236], [50, 242, 152], [164, 252, 60],
                  [238, 207, 58], [251, 128, 34], [210, 49, 5], [122, 4, 3]], float) / 255.0
# diverging ramp for signed fields (blue - white - red)
_DIV = np.array([[33, 60, 170], [110, 160, 230], [245, 245, 245], [235, 140, 110], [170, 25, 35]], float) / 255.0

FIELD_INFO = {
    "cp": {"label": "Pressure coefficient", "unit": "", "ramp": "diverging"},
    "mach": {"label": "Isentropic surface Mach", "unit": "", "ramp": "sequential"},
    "wall_shear": {"label": "Wall shear stress", "unit": "Pa", "ramp": "sequential"},
    "cf": {"label": "Skin-friction coefficient", "unit": "", "ramp": "sequential"},
    "cf_x": {"label": "Streamwise skin friction", "unit": "", "ramp": "diverging"},
    "y_plus": {"label": "Wall y+", "unit": "", "ramp": "sequential"},
    "von_mises": {"label": "von Mises stress", "unit": "MPa", "ramp": "sequential"},
    "membrane": {"label": "Membrane von Mises stress", "unit": "MPa", "ramp": "sequential"},
    "displacement": {"label": "Displacement", "unit": "mm", "ramp": "sequential"},
    "safety_factor": {"label": "Safety factor (yield / von Mises)", "unit": "", "ramp": "sequential"},
}


def field_range(name: str, values: np.ndarray, weights=None):
    """Display range: robust percentiles; symmetric about zero for Cp."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = np.percentile(v, [0.5, 99.5])
    if FIELD_INFO.get(name, {}).get("ramp") == "diverging":
        m = max(abs(lo), abs(hi), 1e-12)
        return -m, m
    if hi <= lo:
        hi = lo + 1e-12
    return float(min(lo, 0.0) if lo >= 0 and name != "mach" else lo), float(hi)


def colormap(values, vmin: float, vmax: float, ramp: str = "sequential") -> np.ndarray:
    """(n, 3) uint8 colours."""
    table = _DIV if ramp == "diverging" else _RAMP
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-300), 0.0, 1.0)
    t = np.nan_to_num(t) * (len(table) - 1)
    i = np.minimum(t.astype(int), len(table) - 2)
    f = (t - i)[:, None]
    return np.round(255 * (table[i] * (1 - f) + table[i + 1] * f)).astype(np.uint8)


def isentropic_mach(cp, mach_inf: float, gamma: float = 1.4):
    """Surface Mach number of the inviscid edge flow implied by the wall pressure."""
    cp = np.asarray(cp, float)
    if mach_inf < 1e-3:
        return np.zeros_like(cp)
    p_ratio = 1.0 + 0.5 * gamma * mach_inf ** 2 * cp                         # p / p_inf
    p0_ratio = (1.0 + 0.5 * (gamma - 1) * mach_inf ** 2) ** (gamma / (gamma - 1))
    x = np.maximum(p0_ratio / np.maximum(p_ratio, 1e-6), 1.0)
    return np.sqrt(2.0 / (gamma - 1) * (x ** ((gamma - 1) / gamma) - 1.0))


def aero_fields(surf: dict, mach_inf: float) -> dict:
    """Per-face fields of an aerodynamic surface dict."""
    out = {"cp": surf["cp"], "mach": isentropic_mach(surf["cp"], mach_inf),
           "wall_shear": np.linalg.norm(surf["tau"], axis=1)}
    if surf.get("q"):
        out["cf"] = out["wall_shear"] / surf["q"]
    if surf.get("yPlus") is not None:
        out["y_plus"] = surf["yPlus"]
    return out


def write_glb(path: str, points, triangles, colors, name: str = "airframe", extras: dict | None = None,
              per_face: bool = False) -> str:
    """Binary glTF 2.0 with ``COLOR_0``.  ``colors`` is per vertex, or per triangle with ``per_face``."""
    points = np.asarray(points, np.float32)
    triangles = np.asarray(triangles, np.uint32)
    colors = np.asarray(colors, np.uint8)
    if per_face:
        points = points[triangles].reshape(-1, 3)
        colors = np.repeat(colors, 3, axis=0)
        triangles = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    v = points[triangles]
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, triangles[:, k], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-30)[:, None]
    rgba = np.concatenate([colors, np.full((len(colors), 1), 255, np.uint8)], axis=1)

    chunks, views, off = [], [], 0
    for data, target in ((triangles.astype("<u4").tobytes(), 34963), (points.astype("<f4").tobytes(), 34962),
                         (normals.astype("<f4").tobytes(), 34962), (rgba.tobytes(), 34962)):
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        chunks.append(data + b"\x00" * pad)
        off += len(data) + pad
    binary = b"".join(chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "aero_structural"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        # body frame (z up) -> glTF (y up): rotate -90 deg about x
        "nodes": [{"name": name, "mesh": 0, "rotation": [-0.7071067811865476, 0, 0, 0.7071067811865476]}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2, "COLOR_0": 3},
                                                  "indices": 0, "material": 0, "mode": 4}]}],
        "materials": [{"name": "field", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                "roughnessFactor": 0.85}}],
        "buffers": [{"byteLength": len(binary)}], "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(triangles.size), "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": len(points), "type": "VEC3",
             "min": points.min(0).tolist(), "max": points.max(0).tolist()},
            {"bufferView": 2, "componentType": 5126, "count": len(points), "type": "VEC3"},
            {"bufferView": 3, "componentType": 5121, "count": len(points), "type": "VEC4", "normalized": True},
        ],
    }
    if extras:
        gltf["extras"] = extras
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(binary), b"BIN\x00") + binary)
    return path


def export_surface(outdir: str, prefix: str, points, triangles, fields: dict, per_face: bool,
                   displacement=None, meta: dict | None = None) -> dict:
    """Write ``<prefix>_<field>.glb`` for every field and ``<prefix>_fields.json`` with the raw data."""
    os.makedirs(outdir, exist_ok=True)
    written = {}
    ranges = {}
    for name, values in fields.items():
        info = FIELD_INFO.get(name, {"label": name, "unit": "", "ramp": "sequential"})
        lo, hi = field_range(name, values)
        ranges[name] = {"min": lo, "max": hi, **info}
        path = os.path.join(outdir, f"{prefix}_{name}.glb")
        write_glb(path, points, triangles, colormap(values, lo, hi, info["ramp"]), name=f"{prefix}_{name}",
                  extras={"field": name, "min": lo, "max": hi, **info}, per_face=per_face)
        written[name] = path
    doc = {"format": "aero_structural.fields", "version": 1, "frame": "body: x aft, y starboard, z up; metres",
           "location": "face" if per_face else "vertex",
           "points": np.round(np.asarray(points, float), 6).tolist(), "triangles": np.asarray(triangles).tolist(),
           "fields": {k: np.asarray(v, float).round(6).tolist() for k, v in fields.items()}, "ranges": ranges}
    if displacement is not None:
        doc["displacement_vectors"] = np.asarray(displacement, float).tolist()
    if meta:
        doc["meta"] = meta
    jpath = os.path.join(outdir, f"{prefix}_fields.json")
    with open(jpath, "w") as f:
        json.dump(doc, f)
    written["json"] = jpath
    return written


def expand_faces(surf: dict, symmetry: bool = False):
    """Triangle soup data of an aerodynamic surface: points, triangles and a face->triangle index."""
    pts, tris, cell = surf["points"], surf["triangles"], surf["tri_cell"]
    if symmetry:
        m = np.array([1.0, -1.0, 1.0])
        tris = np.vstack([tris, tris[:, [0, 2, 1]] + len(pts)])
        pts = np.vstack([pts, pts * m])
        cell = np.concatenate([cell, cell])
    return pts, tris, cell
