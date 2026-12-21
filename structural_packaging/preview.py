"""3D preview files: binary glTF (.glb) and legacy VTK polydata (.vtk), and an STL reader."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

PALETTE = [(0.56, 0.68, 0.80), (0.90, 0.55, 0.20), (0.35, 0.65, 0.40), (0.75, 0.35, 0.35),
           (0.55, 0.45, 0.75), (0.80, 0.75, 0.30), (0.35, 0.70, 0.75), (0.60, 0.60, 0.60)]


def read_stl(path: str | Path):
    """Binary STL -> (V, F) with coincident vertices merged."""
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    rec = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                        count=n, offset=84)
    pts = rec["v"].reshape(-1, 3).astype(np.float64)
    V, inv = np.unique(np.round(pts, 7), axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3).astype(np.int64)


def write_glb(path: str | Path, parts: list[dict], extras: dict | None = None) -> None:
    """``parts``: [{"name", "V" (n,3) metres, "F" (m,3), "color" (r,g,b), "alpha"?,
    "colors"? (n,3) per-vertex RGB in 0..1}]. ``extras`` goes on the glTF asset.

    The body frame (z up) is turned to glTF's y-up by the root node.
    """
    blob = bytearray()
    views, accessors, meshes, nodes, materials = [], [], [], [], []
    for k, part in enumerate(parts):
        V = np.ascontiguousarray(part["V"], dtype="<f4")
        F = np.ascontiguousarray(part["F"], dtype="<u4")
        if len(V) == 0 or len(F) == 0:
            continue
        for data, target in ((V, 34962), (F, 34963)):
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes,
                          "target": target})
            blob += data.tobytes()
        accessors.append({"bufferView": len(views) - 2, "componentType": 5126, "count": len(V),
                          "type": "VEC3", "min": V.min(axis=0).tolist(),
                          "max": V.max(axis=0).tolist()})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5125,
                          "count": int(F.size), "type": "SCALAR"})
        attributes = {"POSITION": len(accessors) - 2}
        if part.get("colors") is not None:
            C = np.ascontiguousarray(part["colors"], dtype="<f4")
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": C.nbytes,
                          "target": 34962})
            blob += C.tobytes()
            accessors.append({"bufferView": len(views) - 1, "componentType": 5126,
                              "count": len(C), "type": "VEC3"})
            attributes["COLOR_0"] = len(accessors) - 1
        idx = len(accessors) - (3 if "COLOR_0" in attributes else 2)
        attributes["POSITION"] = idx
        r, g, b = part.get("color", PALETTE[k % len(PALETTE)])
        alpha = float(part.get("alpha", 1.0))
        mat = {"name": part["name"], "doubleSided": True,
               "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, alpha],
                                        "metallicFactor": 0.2, "roughnessFactor": 0.7}}
        if alpha < 1.0:
            mat["alphaMode"] = "BLEND"
        materials.append(mat)
        meshes.append({"name": part["name"], "primitives": [{
            "attributes": attributes, "indices": idx + 1,
            "material": len(materials) - 1}]})
        nodes.append({"name": part["name"], "mesh": len(meshes) - 1})
    root = {"name": "body_frame_z_up", "children": list(range(len(nodes))),
            "rotation": [-0.7071067811865476, 0.0, 0.0, 0.7071067811865476]}
    asset = {"version": "2.0", "generator": "nurbs-cad structural_packaging"}
    if extras:
        asset["extras"] = extras
    doc = {"asset": asset,
           "scene": 0, "scenes": [{"nodes": [len(nodes)]}], "nodes": nodes + [root],
           "meshes": meshes, "materials": materials, "accessors": accessors,
           "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON"))
        fh.write(js)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        fh.write(bytes(blob))


def read_glb(path: str | Path) -> dict:
    """The JSON chunk of a .glb (for checks)."""
    raw = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or total != len(raw):
        raise ValueError("not a binary glTF file")
    n, kind = struct.unpack_from("<I4s", raw, 12)
    return json.loads(raw[20:20 + n])


def write_vtk(path: str | Path, parts: list[dict], title: str = "structural_packaging") -> None:
    """Legacy binary VTK polydata; cell scalar ``part`` is the index in ``parts``."""
    Vs, Fs, ids, off = [], [], [], 0
    for k, part in enumerate(parts):
        V, F = np.asarray(part["V"], float), np.asarray(part["F"], np.int64)
        if len(V) == 0 or len(F) == 0:
            continue
        Vs.append(V)
        Fs.append(F + off)
        ids.append(np.full(len(F), k))
        off += len(V)
    V = np.vstack(Vs) if Vs else np.zeros((0, 3))
    F = np.vstack(Fs) if Fs else np.zeros((0, 3), np.int64)
    ids = np.concatenate(ids) if ids else np.zeros(0, int)
    cells = np.column_stack([np.full(len(F), 3), F]).astype(">i4")
    with open(path, "wb") as fh:
        fh.write(b"# vtk DataFile Version 3.0\n" + title.encode("ascii", "replace")[:200]
                 + b"\nBINARY\nDATASET POLYDATA\n")
        fh.write(f"POINTS {len(V)} float\n".encode())
        fh.write(V.astype(">f4").tobytes())
        fh.write(f"\nPOLYGONS {len(F)} {cells.size}\n".encode())
        fh.write(cells.tobytes())
        fh.write(f"\nCELL_DATA {len(F)}\nSCALARS part int 1\nLOOKUP_TABLE default\n".encode())
        fh.write(ids.astype(">i4").tobytes())
        fh.write(b"\n")


STOPS = np.array([[0.19, 0.07, 0.23], [0.27, 0.42, 0.93], [0.10, 0.80, 0.80], [0.40, 0.90, 0.35],
                  [0.95, 0.85, 0.20], [0.95, 0.45, 0.10], [0.70, 0.05, 0.05]])


def colormap(t: np.ndarray) -> np.ndarray:
    """Values in 0..1 -> RGB (n,3), dark blue to red."""
    x = np.clip(np.asarray(t, float), 0.0, 1.0) * (len(STOPS) - 1)
    i = np.minimum(x.astype(int), len(STOPS) - 2)
    f = (x - i)[:, None]
    return STOPS[i] * (1 - f) + STOPS[i + 1] * f


def stress_glb(npz_path: str | Path, case: str, out_path: str | Path,
               yield_strength: float | None = None) -> dict:
    """Von Mises contour of one solved case as a GLB with per-vertex colours.

    Skin and webs are separate meshes; colour is the element mean, scaled from 0 to
    the 99.5th percentile of the case (higher elements take the top colour).
    """
    with np.load(npz_path) as d:
        if f"{case}__elem_von_mises" not in d.files:
            raise KeyError(case)
        nodes, tris = d["mid_nodes"].astype(float), d["mid_tris"][:, :3]
        kind, vm = d["shell_kind"], d[f"{case}__elem_von_mises"].astype(float)
    peak = float(vm.max()) if len(vm) else 1.0
    top = float(np.percentile(vm, 99.5)) if len(vm) else 1.0     # a few peaks would flatten the map
    parts = []
    for name, sel in (("skin", kind == 0), ("ribs_spars", kind != 0)):
        T = tris[sel]
        if not len(T):
            continue
        V = nodes[T].reshape(-1, 3)                      # flat: three own vertices per element
        C = np.repeat(colormap(vm[sel] / max(top, 1e-30)), 3, axis=0)
        parts.append({"name": name, "V": V, "F": np.arange(len(V)).reshape(-1, 3), "colors": C,
                      "color": (1.0, 1.0, 1.0)})
    extras = {"field": "von_mises", "unit": "Pa", "min": 0.0, "max": top, "peak": peak, "case": case,
              "yield_strength": yield_strength,
              "web_max": float(vm[kind != 0].max()) if (kind != 0).any() else None}
    write_glb(out_path, parts, extras)
    return extras
