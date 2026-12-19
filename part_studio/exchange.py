"""CAD data exchange.

Read and written here, with no outside tools: STEP, IGES, BREP, STL, OBJ, glTF / GLB, DXF.
Rhino 3DM goes through the open ``rhino3dm`` package when it is installed.

Parasolid (X_T), ACIS (SAT), SolidWorks, Creo, NX, CATIA, Inventor and DWG are proprietary
formats whose readers are licensed products; they cannot be implemented from scratch.  They
are handled through translators: ``register_translator`` plugs in a converter (a licensed
SDK or an external program) and the file then imports like any other.  DWG uses the ODA File
Converter when it is installed.  ``formats()`` reports what is available on this machine.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from . import kernel as k
from .sketch import Sketch

MAX_TRIANGLES = 300_000


class ExchangeError(ValueError):
    pass


NATIVE = {
    "step": ("STEP (AP214)", True, True), "stp": ("STEP (AP214)", True, True),
    "iges": ("IGES", True, True), "igs": ("IGES", True, True),
    "brep": ("OpenCascade BREP", True, True),
    "stl": ("STL mesh", True, True), "obj": ("Wavefront OBJ mesh", True, True),
    "glb": ("glTF 2.0 binary", True, True), "gltf": ("glTF 2.0", True, True),
    "dxf": ("DXF (2D)", True, True),
}
PROPRIETARY = {
    "x_t": "Parasolid", "x_b": "Parasolid", "sat": "ACIS", "sab": "ACIS",
    "sldprt": "SolidWorks", "sldasm": "SolidWorks", "prt": "Creo / NX", "asm": "Creo",
    "catpart": "CATIA V5", "catproduct": "CATIA V5", "ipt": "Inventor", "iam": "Inventor", "dwg": "DWG",
}
_TRANSLATORS: dict = {}       # extension -> {"import": fn(path, out_dir) -> path, "export": fn(src, path), "name"}


def register_translator(extensions, importer=None, exporter=None, name: str = "translator"):
    """Plug in a converter for formats this module cannot read itself.

    ``importer(path, out_dir)`` must return the path of a STEP (or other natively readable)
    file it wrote; ``exporter(step_path, target_path)`` converts the other way."""
    for ext in ([extensions] if isinstance(extensions, str) else extensions):
        _TRANSLATORS[ext.lower().lstrip(".")] = {"import": importer, "export": exporter, "name": name}


def command_translator(extensions, command: str, name: str = "external translator"):
    """Register an external program.  ``command`` is a template with {input} and {output},
    e.g. ``"/opt/conv/convert {input} {output}"``; it must write a STEP file to {output}."""
    def imp(path, out_dir):
        out = os.path.join(out_dir, "converted.step")
        subprocess.run([part.format(input=str(path), output=out) for part in command.split()], check=True,
                       capture_output=True, timeout=600)
        return out

    def exp(step_path, target):
        subprocess.run([part.format(input=str(step_path), output=str(target)) for part in command.split()], check=True,
                       capture_output=True, timeout=600)
    register_translator(extensions, imp, exp, name)


def _oda():
    return os.environ.get("NURBS_CAD_ODA") or shutil.which("ODAFileConverter")


def _have_rhino():
    try:
        import rhino3dm  # noqa: F401
        return True
    except ImportError:
        return False


def formats() -> list:
    """Every format with what can be done with it here and why not when it cannot."""
    out, seen = [], set()
    for ext, (name, imp, exp) in NATIVE.items():
        out.append({"extension": ext, "name": name, "import": imp, "export": exp, "via": "built in", "note": ""})
        seen.add(ext)
    rh = _have_rhino()
    out.append({"extension": "3dm", "name": "Rhino 3DM", "import": rh, "export": rh, "via": "rhino3dm",
                "note": "" if rh else "pip install rhino3dm"})
    for ext, name in PROPRIETARY.items():
        t = _TRANSLATORS.get(ext)
        if t:
            out.append({"extension": ext, "name": name, "import": t["import"] is not None,
                        "export": t["export"] is not None, "via": t["name"], "note": ""})
        elif ext == "dwg" and _oda():
            out.append({"extension": ext, "name": name, "import": True, "export": True, "via": "ODA File Converter", "note": ""})
        else:
            note = ("install the free ODA File Converter (or set NURBS_CAD_ODA)" if ext == "dwg" else
                    "proprietary format: needs a licensed translator, see register_translator")
            out.append({"extension": ext, "name": name, "import": False, "export": False, "via": None, "note": note})
    for ext, t in _TRANSLATORS.items():
        if ext not in PROPRIETARY and ext not in seen:
            out.append({"extension": ext, "name": t["name"], "import": t["import"] is not None,
                        "export": t["export"] is not None, "via": t["name"], "note": ""})
    return out


def _ext(path, fmt=None) -> str:
    return (fmt or os.path.splitext(str(path))[1]).lower().lstrip(".")


# --------------------------------------------------------------------------- meshes <-> shapes
def mesh_of(shapes, lin_defl=0.05, ang_defl=0.3):
    """(vertices Nx3, triangles Mx3) of one shape or a list, vertices merged per shape."""
    shapes = shapes if isinstance(shapes, (list, tuple)) else [shapes]
    vs, ts, off = [], [], 0
    for s in shapes:
        for v, t in k.tessellate(s, lin_defl, ang_defl):
            if len(t):
                vs.append(v)
                ts.append(t + off)
                off += len(v)
    if not vs:
        raise ExchangeError("nothing to export (no faces)")
    return np.vstack(vs), np.vstack(ts)


def shape_from_mesh(vertices, triangles, tolerance: float = 1e-6):
    """Triangles -> a sewn faceted shell, or a solid when the mesh is closed."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS
    v, t = np.asarray(vertices, float), np.asarray(triangles, int)
    if len(t) == 0:
        raise ExchangeError("the mesh has no triangles")
    if len(t) > MAX_TRIANGLES:
        raise ExchangeError(f"the mesh has {len(t)} triangles; the limit for conversion to faces is {MAX_TRIANGLES}")
    span = float(np.ptp(v, axis=0).max()) or 1.0
    sew = BRepBuilderAPI_Sewing(max(tolerance, span * 1e-7))
    n = 0
    for a, b, c in t:
        pa, pb, pc = v[a], v[b], v[c]
        if np.linalg.norm(np.cross(pb - pa, pc - pa)) < 1e-14 * span * span + 1e-300:
            continue
        poly = BRepBuilderAPI_MakePolygon(k.pnt(pa), k.pnt(pb), k.pnt(pc), True)
        f = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if f.IsDone():
            sew.Add(f.Face())
            n += 1
    if n == 0:
        raise ExchangeError("the mesh has no usable triangles")
    sew.Perform()
    shape = sew.SewedShape()
    shells = k.subshapes(shape, TopAbs_SHELL)
    if len(shells) == 1 and sew.NbFreeEdges() == 0:
        mk = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shells[0]))
        if mk.IsDone():
            solid = mk.Solid()
            return solid.Reversed() if k.volume(solid) < 0 else solid
    return shape


# --------------------------------------------------------------------------- STL / OBJ
def write_stl(path, v, t, binary=True):
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    if binary:
        rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, v[t]
        with open(path, "wb") as fh:
            fh.write(b"nurbs-cad binary STL".ljust(80, b" "))
            fh.write(struct.pack("<I", len(t)))
            fh.write(rec.tobytes())
    else:
        with open(path, "w") as fh:
            fh.write("solid model\n")
            for nn, tri in zip(n, v[t]):
                fh.write(f"facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n outer loop\n")
                for p in tri:
                    fh.write(f"  vertex {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
                fh.write(" endloop\nendfacet\n")
            fh.write("endsolid model\n")


def _weld(tri_pts):
    """(M,3,3) triangle soup -> welded (vertices, triangles)."""
    flat = np.asarray(tri_pts, float).reshape(-1, 3)
    span = float(np.ptp(flat, axis=0).max()) or 1.0
    keys = np.round(flat / (span * 1e-9)).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return flat[first], inv.reshape(-1, 3)


def read_stl(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) >= 84:
        n = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * n:
            rec = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n, offset=84)
            return _weld(rec["v"])
    pts = [list(map(float, line.split()[1:4])) for line in raw.decode("ascii", "replace").splitlines()
           if line.strip().startswith("vertex")]
    if not pts or len(pts) % 3:
        raise ExchangeError("not a valid STL file")
    return _weld(np.array(pts).reshape(-1, 3, 3))


def write_obj(path, v, t):
    with open(path, "w") as fh:
        fh.write("# nurbs-cad\n")
        fh.writelines(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n" for p in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in t)


def read_obj(path):
    v, t = [], []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                idx = [int(x.split("/")[0]) for x in p[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                t += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    if not t:
        raise ExchangeError("the OBJ file has no faces")
    return np.array(v, float), np.array(t, int)


# --------------------------------------------------------------------------- glTF
def write_gltf(path, parts: list, binary: bool | None = None):
    """``parts`` = [{"name", "vertices", "triangles", "color": (r, g, b) | None}], millimetres, Z up.
    Written in metres, Y up, as glTF expects."""
    binary = str(path).lower().endswith(".glb") if binary is None else binary
    blob = bytearray()
    doc = {"asset": {"version": "2.0", "generator": "nurbs-cad"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"name": "model", "children": [], "rotation": [-0.7071067811865476, 0, 0, 0.7071067811865476],
                      "scale": [0.001, 0.001, 0.001]}],
           "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": []}

    def view(data: bytes, target):
        while len(blob) % 4:
            blob.append(0)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        return len(doc["bufferViews"]) - 1

    for p in parts:
        v = np.asarray(p["vertices"], np.float32)
        t = np.asarray(p["triangles"], np.uint32)
        nrm = np.zeros_like(v)
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        for i in range(3):
            np.add.at(nrm, t[:, i], fn)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0).astype(np.float32)
        acc = len(doc["accessors"])
        doc["accessors"] += [
            {"bufferView": view(v.tobytes(), 34962), "componentType": 5126, "count": len(v), "type": "VEC3",
             "min": v.min(axis=0).tolist(), "max": v.max(axis=0).tolist()},
            {"bufferView": view(nrm.tobytes(), 34962), "componentType": 5126, "count": len(v), "type": "VEC3"},
            {"bufferView": view(t.tobytes(), 34963), "componentType": 5125, "count": int(t.size), "type": "SCALAR"}]
        color = list(p.get("color") or (0.72, 0.74, 0.78))
        doc["materials"].append({"name": p.get("name", "part"), "pbrMetallicRoughness": {
            "baseColorFactor": color[:3] + [1.0], "metallicFactor": float(p.get("metallic", 0.3)),
            "roughnessFactor": float(p.get("roughness", 0.5))}})
        doc["meshes"].append({"name": p.get("name", "part"), "primitives": [{
            "attributes": {"POSITION": acc, "NORMAL": acc + 1}, "indices": acc + 2, "material": len(doc["materials"]) - 1}]})
        doc["nodes"].append({"name": p.get("name", "part"), "mesh": len(doc["meshes"]) - 1})
        doc["nodes"][0]["children"].append(len(doc["nodes"]) - 1)
    while len(blob) % 4:
        blob.append(0)
    if binary:
        doc["buffers"] = [{"byteLength": len(blob)}]
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
            fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            fh.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    else:
        bin_name = os.path.splitext(os.path.basename(str(path)))[0] + ".bin"
        doc["buffers"] = [{"byteLength": len(blob), "uri": bin_name}]
        with open(os.path.join(os.path.dirname(str(path)) or ".", bin_name), "wb") as fh:
            fh.write(bytes(blob))
        with open(path, "w") as fh:
            json.dump(doc, fh)


def read_gltf(path) -> list:
    """-> [{"name", "vertices" (mm, Z up), "triangles"}] with node transforms applied."""
    import base64
    with open(path, "rb") as fh:
        raw = fh.read()
    buffers = []
    if raw[:4] == b"glTF":
        length = struct.unpack("<I", raw[8:12])[0]
        pos, doc, binchunk = 12, None, b""
        while pos < length:
            n, kind = struct.unpack("<II", raw[pos:pos + 8])
            chunk = raw[pos + 8:pos + 8 + n]
            if kind == 0x4E4F534A:
                doc = json.loads(chunk)
            elif kind == 0x004E4942:
                binchunk = chunk
            pos += 8 + n
        if doc is None:
            raise ExchangeError("not a valid GLB file")
    else:
        doc, binchunk = json.loads(raw), b""
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(binchunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            if os.path.isabs(uri) or ".." in uri.replace("\\", "/").split("/"):
                raise ExchangeError("the glTF file refers to a buffer outside its folder")
            with open(os.path.join(os.path.dirname(str(path)) or ".", uri), "rb") as fh:
                buffers.append(fh.read())
    ctype = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def accessor(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        dt, w = np.dtype(ctype[a["componentType"]]), width[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * w
        data = buffers[bv["buffer"]]
        if stride == dt.itemsize * w:
            arr = np.frombuffer(data, dt, a["count"] * w, start).reshape(a["count"], w)
        else:
            arr = np.array([np.frombuffer(data, dt, w, start + j * stride) for j in range(a["count"])])
        return arr.astype(float)

    def matrix(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m[:3, :3] = r * np.array(node.get("scale", [1, 1, 1]), float)
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    to_mm = np.diag([1000.0, 1000.0, 1000.0, 1.0]) @ np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    out = []

    def walk(i, parent, depth=0):
        if depth > 64:
            raise ExchangeError("glTF node tree is too deep")
        node = doc["nodes"][i]
        m = parent @ matrix(node)
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                v = accessor(prim["attributes"]["POSITION"])
                t = (accessor(prim["indices"]).astype(int).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(v)).reshape(-1, 3))
                v = (np.c_[v, np.ones(len(v))] @ m.T)[:, :3]
                if np.linalg.det(m[:3, :3]) < 0:
                    t = t[:, ::-1]
                out.append({"name": node.get("name") or doc["meshes"][node["mesh"]].get("name") or "mesh",
                            "vertices": v, "triangles": t})
        for c in node.get("children", []):
            walk(c, m, depth + 1)

    scenes = doc.get("scenes") or [{"nodes": list(range(len(doc.get("nodes", []))))}]
    for i in scenes[doc.get("scene", 0)]["nodes"]:
        walk(i, to_mm)
    if not out:
        raise ExchangeError("the glTF file has no triangle meshes")
    return out


# --------------------------------------------------------------------------- DXF (2D)
_INSUNITS = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}


def write_dxf(path, entities: list, layers: dict | None = None):
    """Minimal R12-style DXF.  ``entities`` = [{"type": "line" | "circle" | "arc" | "polyline" | "text",
    "layer", ...}] in millimetres; ``layers`` = {name: {"color": aci, "linetype": "CONTINUOUS" | "HIDDEN" | "CENTER"}}."""
    layers = {"0": {}, **(layers or {})}
    ltypes = {"CONTINUOUS": [], "HIDDEN": [3.0, -1.5], "CENTER": [8.0, -1.5, 1.5, -1.5], "PHANTOM": [8.0, -1.5, 1.5, -1.5, 1.5, -1.5]}
    o = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", "4", "9", "$MEASUREMENT", "70", "1", "0", "ENDSEC",
         "0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LTYPE", "70", str(len(ltypes))]
    for name, pat in ltypes.items():
        o += ["0", "LTYPE", "2", name, "70", "0", "3", name.lower(), "72", "65", "73", str(len(pat)),
              "40", f"{sum(abs(x) for x in pat):g}"]
        for x in pat:
            o += ["49", f"{x:g}"]
    o += ["0", "ENDTAB", "0", "TABLE", "2", "LAYER", "70", str(len(layers))]
    for name, spec in layers.items():
        o += ["0", "LAYER", "2", name, "70", "0", "62", str(spec.get("color", 7)), "6", spec.get("linetype", "CONTINUOUS")]
    o += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    f = lambda x: f"{float(x):.6f}"
    for e in entities:
        layer = e.get("layer", "0")
        if e["type"] == "line":
            o += ["0", "LINE", "8", layer, "10", f(e["x1"]), "20", f(e["y1"]), "11", f(e["x2"]), "21", f(e["y2"])]
        elif e["type"] == "circle":
            o += ["0", "CIRCLE", "8", layer, "10", f(e["cx"]), "20", f(e["cy"]), "40", f(e["r"])]
        elif e["type"] == "arc":
            o += ["0", "ARC", "8", layer, "10", f(e["cx"]), "20", f(e["cy"]), "40", f(e["r"]), "50", f(e["a1"]), "51", f(e["a2"])]
        elif e["type"] == "polyline":
            pts = e["points"]
            for a, b in zip(pts, pts[1:] + (pts[:1] if e.get("closed") else [])):
                o += ["0", "LINE", "8", layer, "10", f(a[0]), "20", f(a[1]), "11", f(b[0]), "21", f(b[1])]
        elif e["type"] == "text":
            o += ["0", "TEXT", "8", layer, "10", f(e["x"]), "20", f(e["y"]), "40", f(e.get("height", 3.5)),
                  "1", str(e["text"]).replace("\n", " "), "50", f(e.get("angle", 0)),
                  "72", str({"start": 0, "middle": 1, "end": 2}.get(e.get("anchor", "start"), 0)), "11", f(e["x"]), "21", f(e["y"])]
    o += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w") as fh:
        fh.write("\n".join(o) + "\n")


def write_dwg(path, entities: list, layers: dict | None = None):
    """DWG through the ODA File Converter (DWG has no open specification)."""
    if not _oda():
        raise ExchangeError("DWG export needs the free ODA File Converter (install it or set NURBS_CAD_ODA); "
                            "DXF export works without it")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(src)
        os.makedirs(dst)
        write_dxf(os.path.join(src, "drawing.dxf"), entities, layers)
        try:
            subprocess.run([_oda(), src, dst, "ACAD2018", "DWG", "0", "1"], check=True, capture_output=True, timeout=300)
        except (subprocess.SubprocessError, OSError) as e:
            raise ExchangeError(f"ODA File Converter failed: {e}") from e
        shutil.copy(os.path.join(dst, "drawing.dwg"), str(path))


def read_dxf(path) -> dict:
    """2D DXF -> {"entities": [...], "units_to_mm", "layers", "skipped": {type: count}}.
    Reads LINE, CIRCLE, ARC, LWPOLYLINE / POLYLINE (with bulges), ELLIPSE-free splines by fit or control points."""
    import math
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    pairs = [(lines[i].strip(), lines[i + 1].strip()) for i in range(0, len(lines) - 1, 2)]
    scale, section, ents, skipped, cur, i = 1.0, None, [], {}, None, 0
    records, head = [], False
    while i < len(pairs):
        code, val = pairs[i]
        if code == "0" and val == "SECTION" and i + 1 < len(pairs):
            section = pairs[i + 1][1]
            i += 2
            continue
        if code == "0" and val == "ENDSEC":
            section = None
        elif section == "HEADER" and code == "9":
            head = val == "$INSUNITS"
        elif section == "HEADER" and head and code == "70":
            scale = _INSUNITS.get(int(val), 1.0)
            head = False
        elif section == "ENTITIES":
            if code == "0":
                cur = [val, []]
                records.append(cur)
            elif cur is not None:
                cur[1].append((code, val))
        i += 1

    def bulge_arc(a, b, bulge):
        (x1, y1), (x2, y2) = a, b
        d = math.hypot(x2 - x1, y2 - y1)
        if d < 1e-12:
            return None
        r = d * (1 + bulge * bulge) / (4 * abs(bulge))
        h = (r - d / 2 * abs(bulge)) * (1 if bulge > 0 else -1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        cx, cy = mx - (y2 - y1) / d * h, my + (x2 - x1) / d * h
        s, e = (a, b) if bulge > 0 else (b, a)
        return {"type": "arc", "cx": cx, "cy": cy, "x1": s[0], "y1": s[1], "x2": e[0], "y2": e[1]}

    def chain(pts, bulges, closed, layer):
        n = len(pts)
        for j in range(n if closed else n - 1):
            a, b, bg = pts[j], pts[(j + 1) % n], bulges[j]
            e = bulge_arc(a, b, bg) if abs(bg) > 1e-12 else {"type": "line", "x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1]}
            if e:
                ents.append({**e, "layer": layer})

    poly = None
    for kind, data in records:
        g = lambda c, d=0.0: next((float(v) * (scale if c in ("10", "20", "11", "21", "40") else 1) for cc, v in data if cc == c), d)
        layer = next((v for c, v in data if c == "8"), "0")
        if kind == "LINE":
            ents.append({"type": "line", "x1": g("10"), "y1": g("20"), "x2": g("11"), "y2": g("21"), "layer": layer})
        elif kind == "CIRCLE":
            ents.append({"type": "circle", "cx": g("10"), "cy": g("20"), "r": g("40"), "layer": layer})
        elif kind == "ARC":
            cx, cy, r, a1, a2 = g("10"), g("20"), g("40"), math.radians(g("50")), math.radians(g("51"))
            ents.append({"type": "arc", "cx": cx, "cy": cy, "x1": cx + r * math.cos(a1), "y1": cy + r * math.sin(a1),
                         "x2": cx + r * math.cos(a2), "y2": cy + r * math.sin(a2), "layer": layer})
        elif kind == "LWPOLYLINE":
            pts, bulges = [], []
            for c, v in data:
                if c == "10":
                    pts.append([float(v) * scale, 0.0])
                    bulges.append(0.0)
                elif c == "20" and pts:
                    pts[-1][1] = float(v) * scale
                elif c == "42" and bulges:
                    bulges[-1] = float(v)
            chain(pts, bulges, int(g("70")) & 1 == 1, layer)
        elif kind == "POLYLINE":
            poly = {"pts": [], "bulges": [], "closed": int(g("70")) & 1 == 1, "layer": layer}
        elif kind == "VERTEX" and poly is not None:
            poly["pts"].append([g("10"), g("20")])
            poly["bulges"].append(g("42"))
        elif kind == "SEQEND" and poly is not None:
            chain(poly["pts"], poly["bulges"], poly["closed"], poly["layer"])
            poly = None
        elif kind == "SPLINE":
            xs = [float(v) * scale for c, v in data if c == "11"] or [float(v) * scale for c, v in data if c == "10"]
            ys = [float(v) * scale for c, v in data if c == "21"] or [float(v) * scale for c, v in data if c == "20"]
            if len(xs) >= 2:
                ents.append({"type": "spline", "points": [[x, y] for x, y in zip(xs, ys)], "layer": layer})
        else:
            skipped[kind] = skipped.get(kind, 0) + 1
    return {"entities": ents, "units_to_mm": scale, "layers": sorted({e["layer"] for e in ents}), "skipped": skipped}


def sketch_from_dxf(path, layers: list | None = None) -> Sketch:
    """A DXF drawing as sketch geometry (fixed in place, ready to extrude)."""
    sk = Sketch()
    for e in read_dxf(path)["entities"]:
        if layers and e["layer"] not in layers:
            continue
        if e["type"] == "line":
            sk.line(e["x1"], e["y1"], e["x2"], e["y2"])
        elif e["type"] == "circle":
            sk.circle(e["cx"], e["cy"], e["r"])
        elif e["type"] == "arc":
            sk.arc(e["cx"], e["cy"], e["x1"], e["y1"], e["x2"], e["y2"])
        elif e["type"] == "spline":
            sk.spline(e["points"])
    if not sk.entities:
        raise ExchangeError("the DXF file has no supported 2D geometry")
    return sk


# --------------------------------------------------------------------------- Rhino 3DM
def read_3dm(path) -> dict:
    """Meshes become faceted bodies, NURBS curves wires, Brep faces NURBS faces.  rhino3dm gives no
    access to trimming loops from Python, so trimmed faces come in on their full underlying surface;
    ``untrimmed`` counts them."""
    if not _have_rhino():
        raise ExchangeError("reading 3DM needs the rhino3dm package (pip install rhino3dm)")
    import rhino3dm as r3
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing
    from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
    model = r3.File3dm.Read(str(path))
    if model is None:
        raise ExchangeError("not a valid 3DM file")
    scale = {r3.UnitSystem.Millimeters: 1.0, r3.UnitSystem.Centimeters: 10.0, r3.UnitSystem.Meters: 1000.0,
             r3.UnitSystem.Inches: 25.4, r3.UnitSystem.Feet: 304.8}.get(model.Settings.ModelUnitSystem, 1.0)

    def knots(raw, degree):
        # openNURBS omits the first and last knot of the full vector
        full = [raw[0]] + list(raw) + [raw[-1]]
        vals, mults = [], []
        for x in full:
            if vals and abs(x - vals[-1]) < 1e-12:
                mults[-1] += 1
            else:
                vals.append(x)
                mults.append(1)
        kk, mm = TColStd_Array1OfReal(1, len(vals)), TColStd_Array1OfInteger(1, len(vals))
        for i, (a, b) in enumerate(zip(vals, mults), 1):
            kk.SetValue(i, a)
            mm.SetValue(i, min(b, degree + 1))
        return kk, mm

    def surface(ns):
        nu, nv = ns.Points.CountU, ns.Points.CountV
        poles, w = TColgp_Array2OfPnt(1, nu, 1, nv), TColStd_Array2OfReal(1, nu, 1, nv)
        for i in range(nu):
            for j in range(nv):
                p = ns.Points.GetControlPoint(i, j)
                ww, loc = p.Weight or 1.0, p.Location
                poles.SetValue(i + 1, j + 1, k.pnt(np.array([loc.X, loc.Y, loc.Z]) * scale))
                w.SetValue(i + 1, j + 1, ww)
        du, dv = ns.OrderU - 1, ns.OrderV - 1
        ku, mu = knots([ns.KnotsU[i] for i in range(len(ns.KnotsU))], du)
        kv, mv = knots([ns.KnotsV[i] for i in range(len(ns.KnotsV))], dv)
        return BRepBuilderAPI_MakeFace(Geom_BSplineSurface(poles, w, ku, kv, mu, mv, du, dv), 1e-6).Face()

    def curve(nc):
        n = len(nc.Points)
        poles, w = TColgp_Array1OfPnt(1, n), TColStd_Array1OfReal(1, n)
        for i in range(n):
            p = nc.Points[i]
            ww, loc = p.Weight or 1.0, p.Location
            poles.SetValue(i + 1, k.pnt(np.array([loc.X, loc.Y, loc.Z]) * scale))
            w.SetValue(i + 1, ww)
        kk, mm = knots([nc.Knots[i] for i in range(len(nc.Knots))], nc.Order - 1)
        return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(Geom_BSplineCurve(poles, w, kk, mm, nc.Order - 1)).Edge()).Wire()

    shapes, names, untrimmed, skipped = [], [], 0, {}
    for obj in model.Objects:
        g, name = obj.Geometry, obj.Attributes.Name or ""
        try:
            if isinstance(g, r3.Extrusion):
                g = g.ToBrep(True)
            if isinstance(g, r3.Mesh):
                v = np.array([[p.X, p.Y, p.Z] for p in g.Vertices]) * scale
                t = []
                for i in range(g.Faces.Count):
                    f = tuple(g.Faces[i])
                    t.append(f[:3])
                    if len(f) > 3 and f[2] != f[3]:
                        t.append((f[0], f[2], f[3]))
                shapes.append(shape_from_mesh(v, np.array(t)))
            elif isinstance(g, r3.Brep):
                sew = BRepBuilderAPI_Sewing(1e-4)
                for i in range(len(g.Faces)):
                    face = g.Faces[i]
                    sew.Add(surface(face.ToNurbsSurface()))
                    outer = face.OuterLoop
                    if not face.UnderlyingSurface().IsPlanar() or len(face.Loops) > 1 or outer is None:
                        untrimmed += 1
                sew.Perform()
                shapes.append(sew.SewedShape())
            elif isinstance(g, r3.Surface):
                shapes.append(surface(g.ToNurbsSurface()))
            elif isinstance(g, r3.Curve):
                shapes.append(curve(g.ToNurbsCurve()))
            else:
                skipped[type(g).__name__] = skipped.get(type(g).__name__, 0) + 1
                continue
            names.append(name or f"object{len(shapes)}")
        except ExchangeError:
            raise
        except Exception:
            skipped[type(g).__name__] = skipped.get(type(g).__name__, 0) + 1
    if not shapes:
        raise ExchangeError("the 3DM file has no geometry that could be read")
    return {"shapes": shapes, "names": names, "untrimmed": untrimmed, "skipped": skipped}


def write_3dm(path, parts: list):
    """Bodies as Rhino meshes (millimetres).  Exact NURBS export should go through STEP, which Rhino reads."""
    if not _have_rhino():
        raise ExchangeError("writing 3DM needs the rhino3dm package (pip install rhino3dm)")
    import rhino3dm as r3
    model = r3.File3dm()
    model.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    for p in parts:
        m = r3.Mesh()
        for x, y, z in np.asarray(p["vertices"], float):
            m.Vertices.Add(float(x), float(y), float(z))
        for a, b, c in np.asarray(p["triangles"], int):
            m.Faces.AddFace(int(a), int(b), int(c))
        m.Normals.ComputeNormals()
        attr = r3.ObjectAttributes()
        attr.Name = p.get("name", "part")
        model.Objects.AddMesh(m, attr)
    if not model.Write(str(path), 7):
        raise ExchangeError(f"could not write {path}")


# --------------------------------------------------------------------------- front door
def _translated(path, ext, tmp):
    t = _TRANSLATORS.get(ext)
    if t and t["import"]:
        try:
            return t["import"](str(path), tmp)
        except (subprocess.SubprocessError, OSError) as e:
            raise ExchangeError(f"{t['name']} failed on {os.path.basename(str(path))}: {e}") from e
    if ext == "dwg" and _oda():
        src = os.path.join(tmp, "in")
        dst = os.path.join(tmp, "out")
        os.makedirs(src)
        os.makedirs(dst)
        shutil.copy(str(path), os.path.join(src, "drawing.dwg"))
        try:
            subprocess.run([_oda(), src, dst, "ACAD2018", "DXF", "0", "1"], check=True, capture_output=True, timeout=300)
        except (subprocess.SubprocessError, OSError) as e:
            raise ExchangeError(f"ODA File Converter failed: {e}") from e
        return os.path.join(dst, "drawing.dxf")
    if ext in PROPRIETARY:
        hint = ("install the free ODA File Converter" if ext == "dwg" else
                "it needs a licensed translator; register one with part_studio.exchange.register_translator, "
                "or export STEP from the original CAD system")
        raise ExchangeError(f"{PROPRIETARY[ext]} (.{ext}) is a proprietary format: {hint}")
    raise ExchangeError(f"unsupported format '.{ext}'")


def import_file(path, fmt: str | None = None) -> dict:
    """Read any supported file.  -> {"kind": "solid" | "mesh" | "sketch", "shapes", "names", "notes", ...}"""
    if not os.path.isfile(str(path)):
        raise ExchangeError(f"no such file: {path}")
    ext = _ext(path, fmt)
    notes = []
    with tempfile.TemporaryDirectory() as tmp:
        if ext not in NATIVE and ext != "3dm":
            path = _translated(path, ext, tmp)
            notes.append(f"converted from .{ext}")
            ext = _ext(path)
        try:
            if ext in ("step", "stp", "iges", "igs", "brep"):
                return {"kind": "solid", "shapes": [k.read_cad(str(path))], "names": [os.path.basename(str(path))], "notes": notes}
            if ext == "stl":
                return {"kind": "mesh", "shapes": [shape_from_mesh(*read_stl(path))], "names": ["mesh"], "notes": notes}
            if ext == "obj":
                return {"kind": "mesh", "shapes": [shape_from_mesh(*read_obj(path))], "names": ["mesh"], "notes": notes}
            if ext in ("glb", "gltf"):
                parts = read_gltf(path)
                return {"kind": "mesh", "shapes": [shape_from_mesh(p["vertices"], p["triangles"]) for p in parts],
                        "names": [p["name"] for p in parts], "notes": notes}
            if ext == "3dm":
                r = read_3dm(path)
                if r["untrimmed"]:
                    notes.append(f"{r['untrimmed']} trimmed face(s) imported on their full surface")
                if r["skipped"]:
                    notes.append("skipped: " + ", ".join(f"{n} {t}" for t, n in r["skipped"].items()))
                return {"kind": "solid", "shapes": r["shapes"], "names": r["names"], "notes": notes}
            if ext == "dxf":
                d = read_dxf(path)
                if d["skipped"]:
                    notes.append("skipped: " + ", ".join(f"{n} {t}" for t, n in d["skipped"].items()))
                return {"kind": "sketch", "sketch": sketch_from_dxf(path), "shapes": [], "names": d["layers"], "notes": notes}
        except k.KernelError as e:
            raise ExchangeError(str(e)) from e
    raise ExchangeError(f"unsupported format '.{ext}'")


def load_shape(path, fmt: str | None = None):
    """One shape from any 3D file (used by the import feature)."""
    r = import_file(path, fmt)
    if r["kind"] == "sketch":
        raise ExchangeError("a DXF file is 2D: bring it in as a sketch (sketch_from_dxf)")
    return r["shapes"][0] if len(r["shapes"]) == 1 else k.compound(r["shapes"])


def export_shapes(shapes: list, path, fmt: str | None = None, names: list | None = None, colors: list | None = None,
                  lin_defl: float = 0.05, ang_defl: float = 0.3, binary: bool = True) -> str:
    """Write bodies to any supported 3D format, chosen by extension."""
    from OCP.IFSelect import IFSelect_RetDone
    ext = _ext(path, fmt)
    path = str(path)
    if not shapes:
        raise ExchangeError("nothing to export")
    names = list(names or [f"body{i + 1}" for i in range(len(shapes))])
    if ext in ("step", "stp"):
        k.write_step(shapes, path)
    elif ext in ("iges", "igs"):
        from OCP.IGESControl import IGESControl_Writer
        w = IGESControl_Writer("MM", 1)
        for s in shapes:
            w.AddShape(s)
        w.ComputeModel()
        if not w.Write(path):
            raise ExchangeError(f"could not write {path}")
    elif ext == "brep":
        from OCP.BRepTools import BRepTools
        if not BRepTools.Write_s(shapes[0] if len(shapes) == 1 else k.compound(shapes), path):
            raise ExchangeError(f"could not write {path}")
    elif ext == "stl":
        write_stl(path, *mesh_of(shapes, lin_defl, ang_defl), binary=binary)
    elif ext == "obj":
        write_obj(path, *mesh_of(shapes, lin_defl, ang_defl))
    elif ext in ("glb", "gltf", "3dm"):
        parts = []
        for i, s in enumerate(shapes):
            v, t = mesh_of(s, lin_defl, ang_defl)
            parts.append({"name": names[i], "vertices": v, "triangles": t, "color": (colors or [None] * len(shapes))[i]})
        write_3dm(path, parts) if ext == "3dm" else write_gltf(path, parts)
    elif ext in _TRANSLATORS and _TRANSLATORS[ext]["export"]:
        with tempfile.TemporaryDirectory() as tmp:
            step = os.path.join(tmp, "model.step")
            k.write_step(shapes, step)
            try:
                _TRANSLATORS[ext]["export"](step, path)
            except (subprocess.SubprocessError, OSError) as e:
                raise ExchangeError(f"{_TRANSLATORS[ext]['name']} failed: {e}") from e
    elif ext in PROPRIETARY:
        raise ExchangeError(f"{PROPRIETARY[ext]} (.{ext}) is a proprietary format: it needs a licensed translator "
                            "(register_translator). STEP is read by all of these systems.")
    elif ext == "dxf":
        raise ExchangeError("DXF is 2D: export a drawing or a sheet-metal flat pattern instead")
    else:
        raise ExchangeError(f"unsupported format '.{ext}'")
    return path
