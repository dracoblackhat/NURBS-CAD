"""Airframe geometry: CAD/mesh import, re-orientation to the body frame,
tessellation, STL export and reference quantities.

All geometry leaves this module in metres in the body frame of
:mod:`aero_structural.conditions` (x aft, y starboard, z up).
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np

PATCH_FORMAT = "aero_structural.patches"
PATCH_TYPES = ("wall", "engine_face", "nozzle_exit")
STANDARD_TAGS = ("fuselage", "wing", "taileron", "fin", "intake", "nozzle", "control_surfaces")


def check_patch_name(name: str):
    import re
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(f"patch name {name!r} must be a letter followed by letters, digits or underscores")


def _write_solid(f, name, normals, tris):
    f.write(f"solid {name}\n")
    for nn, tri in zip(normals, tris):
        f.write(f" facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n  outer loop\n")
        for p in tri:
            f.write(f"   vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}\n")
        f.write("  endloop\n endfacet\n")
    f.write(f"endsolid {name}\n")


UNIT_SCALE = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254, "ft": 0.3048}


def _frame(forward, up) -> np.ndarray:
    """Rotation taking source coordinates to the body frame."""
    f = np.asarray(forward, float)
    u = np.asarray(up, float)
    f = f / np.linalg.norm(f)
    u = u - f * (u @ f)
    if np.linalg.norm(u) < 1e-9:
        raise ValueError("forward and up are parallel")
    u = u / np.linalg.norm(u)
    x = -f
    y = np.cross(u, x)
    return np.vstack([x, y, u])


@dataclass
class Geometry:
    vertices: np.ndarray               # (n, 3) m
    triangles: np.ndarray              # (m, 3) int
    face_ids: np.ndarray               # (m,) CAD face index of each triangle
    shape: object = None               # OCP TopoDS_Shape in the body frame, metres (None for meshes)
    name: str = "airframe"
    patch_names: list = field(default_factory=lambda: ["airframe"])
    tri_patch: np.ndarray | None = None  # (m,) patch index of each triangle
    patch_meta: dict = field(default_factory=dict)   # name -> {"type": "wall" | "engine_face" | "nozzle_exit", ...}
    zones: list = field(default_factory=list)        # rotating (MRF) zones: dicts with name, vertices, triangles, ...
    bodies: list = field(default_factory=list)       # body names when loaded from an assembly
    internal: list = field(default_factory=list)     # internal structure bodies (ribs, spars, frames): name, shape

    def __post_init__(self):
        if self.tri_patch is None:
            self.tri_patch = np.zeros(len(self.triangles), int)

    # -- patches ---------------------------------------------------------------
    def tag(self, name: str, faces=None, box=None, patch_type: str = "wall", **params) -> int:
        """Assign triangles to the named patch by CAD face index and/or centroid inside ``box`` (min, max)."""
        check_patch_name(name)
        sel = np.ones(len(self.triangles), bool)
        if faces is not None:
            sel &= np.isin(self.face_ids, np.atleast_1d(faces))
        if box is not None:
            c = self.vertices[self.triangles].mean(1)
            sel &= np.all((c >= np.asarray(box[0])) & (c <= np.asarray(box[1])), axis=1)
        if name not in self.patch_names:
            self.patch_names.append(name)
        self.tri_patch[sel] = self.patch_names.index(name)
        if patch_type != "wall" or params:
            self.patch_meta[name] = {"type": patch_type, **params}
        self._drop_empty()
        return int(sel.sum())

    def _drop_empty(self):
        used = np.unique(self.tri_patch)
        if len(used) != len(self.patch_names):
            lut = np.full(len(self.patch_names), -1)
            lut[used] = np.arange(len(used))
            self.patch_names = [self.patch_names[i] for i in used]
            self.tri_patch = lut[self.tri_patch]

    def patch_type(self, name: str) -> str:
        return self.patch_meta.get(name, {}).get("type", "wall")

    def patch_areas(self) -> dict:
        _, a = self.tri_normals_areas()
        return {n: float(a[self.tri_patch == i].sum()) for i, n in enumerate(self.patch_names)}

    # -- measures ------------------------------------------------------------
    @property
    def bbox(self):
        return self.vertices.min(0), self.vertices.max(0)

    @property
    def length(self) -> float:
        lo, hi = self.bbox
        return float(hi[0] - lo[0])

    @property
    def span(self) -> float:
        lo, hi = self.bbox
        return float(hi[1] - lo[1])

    def tri_normals_areas(self):
        v = self.vertices[self.triangles]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        a = 0.5 * np.linalg.norm(n, axis=1)
        return n / np.maximum(2 * a, 1e-300)[:, None], a

    @property
    def wetted_area(self) -> float:
        return float(self.tri_normals_areas()[1].sum())

    @property
    def volume(self) -> float:
        v = self.vertices[self.triangles]
        return float(abs(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()) / 6.0)

    def is_closed(self, tol: float | None = None) -> bool:
        """True when every edge of the (vertex-merged) triangulation is shared by two triangles."""
        lo, hi = self.bbox
        tol = tol or 1e-6 * float(np.linalg.norm(hi - lo))
        key = np.round(self.vertices / tol).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        t = inv.reshape(-1)[self.triangles]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        return bool(np.all(counts == 2))

    def projected_area(self, direction=(1.0, 0.0, 0.0), resolution: int = 768) -> float:
        """Area of the silhouette seen along ``direction`` (rasterised, about 0.5 % accurate)."""
        d = np.asarray(direction, float)
        d /= np.linalg.norm(d)
        a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        p = np.stack([self.vertices @ a, self.vertices @ b], axis=1)
        lo, hi = p.min(0), p.max(0)
        h = float((hi - lo).max()) / resolution
        if h <= 0:
            return 0.0
        nx, ny = (np.ceil((hi - lo) / h).astype(int) + 2)
        grid = np.zeros((nx, ny), bool)
        q = (p - lo) / h + 0.5                       # pixel centres at integer + 0.5
        t = q[self.triangles]
        tmin = np.floor(t.min(1)).astype(int)
        tmax = np.floor(t.max(1)).astype(int)
        size = (tmax - tmin + 1)
        order = np.argsort(size[:, 0] * size[:, 1])
        for i in order:
            x0, y0 = tmin[i]
            x1, y1 = tmax[i]
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5, indexing="ij")
            (ax, ay), (bx, by), (cx, cy) = t[i]
            det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(det) < 1e-12:
                continue
            l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / det
            l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / det
            inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
            grid[x0:x1 + 1, y0:y1 + 1] |= inside
        return float(grid.sum() * h * h)

    @property
    def frontal_area(self) -> float:
        return self.projected_area((1.0, 0.0, 0.0))

    @property
    def planform_area(self) -> float:
        return self.projected_area((0.0, 0.0, 1.0))

    def reference(self, area: float | None = None, length: float | None = None, cofr=None,
                  span: float | None = None) -> dict:
        lo, hi = self.bbox
        return {
            "span": float(span) if span else self.span,
            "area": float(area) if area else self.frontal_area,
            "length": float(length) if length else self.length,
            "cofr": list(map(float, cofr)) if cofr is not None else
                    [float(lo[0] + 0.25 * (hi[0] - lo[0])), float(0.5 * (lo[1] + hi[1])), float(0.5 * (lo[2] + hi[2]))],
        }

    def summary(self) -> dict:
        lo, hi = self.bbox
        return {"name": self.name, "bbox_min": lo.tolist(), "bbox_max": hi.tolist(), "length": self.length,
                "span": self.span, "height": float(hi[2] - lo[2]), "wetted_area": self.wetted_area,
                "frontal_area": self.frontal_area, "planform_area": self.planform_area,
                "volume": self.volume, "closed": self.is_closed(), "triangles": int(len(self.triangles)),
                "cad_faces": int(self.face_ids.max() + 1) if len(self.face_ids) else 0,
                "patches": [{"name": n, "type": self.patch_type(n), "area": a}
                            for n, a in self.patch_areas().items()],
                "zones": [z["name"] for z in self.zones],
                "has_cad": self.shape is not None}

    # -- export --------------------------------------------------------------
    def write_stl(self, path: str, patch: str | None = None) -> str:
        """ASCII STL with one named ``solid`` per patch (snappyHexMesh regions), or a single patch."""
        n, _ = self.tri_normals_areas()
        v = self.vertices[self.triangles]
        with open(path, "w") as f:
            for i, name in enumerate(self.patch_names):
                if patch is not None and name != patch:
                    continue
                _write_solid(f, name, n[self.tri_patch == i], v[self.tri_patch == i])
        return path

    def write_patches(self, directory: str) -> str:
        """Write the tagged-patch exchange format: one STL per patch in metres plus ``manifest.json``.

        This is the format :func:`load_patches` reads and other modules should export.
        """
        import json
        os.makedirs(directory, exist_ok=True)
        patches = []
        for name in self.patch_names:
            self.write_stl(os.path.join(directory, f"{name}.stl"), patch=name)
            patches.append({"name": name, "file": f"{name}.stl", **{"type": "wall", **self.patch_meta.get(name, {})}})
        zones = []
        for z in self.zones:
            with open(os.path.join(directory, f"{z['name']}.stl"), "w") as f:
                v = z["vertices"][z["triangles"]]
                nn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-300)[:, None]
                _write_solid(f, z["name"], nn, v)
            zones.append({k: v for k, v in z.items() if k not in ("vertices", "triangles")} | {"file": f"{z['name']}.stl"})
        manifest = {"format": PATCH_FORMAT, "version": 1, "unit": "m",
                    "frame": {"forward": [-1, 0, 0], "up": [0, 0, 1]}, "patches": patches, "zones": zones}
        path = os.path.join(directory, "manifest.json")
        with open(path, "w") as f:
            json.dump(manifest, f, indent=1)
        return path

    def write_brep(self, path: str) -> str:
        if self.shape is None:
            raise ValueError("geometry has no CAD shape (mesh import); stress analysis needs STEP/IGES/BREP")
        from OCP.BRepTools import BRepTools
        BRepTools.Write_s(self.shape, path)
        return path


# ---------------------------------------------------------------------------
def _read_cad(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".step", ".stp"):
        from OCP.STEPControl import STEPControl_Reader
        r = STEPControl_Reader()
        if r.ReadFile(path) != 1:
            raise ValueError(f"cannot read STEP file {path}")
        r.TransferRoots()
        return r.OneShape()
    if ext in (".iges", ".igs"):
        from OCP.IGESControl import IGESControl_Reader
        r = IGESControl_Reader()
        if r.ReadFile(path) != 1:
            raise ValueError(f"cannot read IGES file {path}")
        r.TransferRoots()
        return r.OneShape()
    if ext in (".brep", ".brp"):
        from OCP.BRepTools import BRepTools
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Shape
        s = TopoDS_Shape()
        if not BRepTools.Read_s(s, path, BRep_Builder()):
            raise ValueError(f"cannot read BREP file {path}")
        return s
    raise ValueError(f"unsupported CAD format {ext}")


def _read_stl(path: str):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:                              # binary
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                            count=n, offset=84)
        v = rec["v"].astype(float).reshape(-1, 3)
    else:
        v = np.array([ln.split()[1:4] for ln in data.decode("ascii", "ignore").splitlines()
                      if ln.strip().startswith("vertex")], float)
    return v, np.arange(len(v)).reshape(-1, 3)


def tessellate(shape, deflection: float, angular: float = 0.3):
    """Triangulate every face of an OCP shape.  Returns vertices, triangles, face ids."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(shape, deflection, False, angular, True)
    verts, tris, fids = [], [], []
    off = 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    k = 0
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            pts = np.array([[*(lambda p: (p.X(), p.Y(), p.Z()))(tri.Node(i).Transformed(trsf))]
                            for i in range(1, tri.NbNodes() + 1)])
            tt = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], int) - 1
            if face.Orientation() == TopAbs_REVERSED:
                tt = tt[:, [0, 2, 1]]
            verts.append(pts)
            tris.append(tt + off)
            fids.append(np.full(len(tt), k))
            off += len(pts)
        k += 1
        ex.Next()
    if not verts:
        raise ValueError("shape has no faces to tessellate")
    return np.vstack(verts), np.vstack(tris), np.concatenate(fids)


def load_geometry(source, unit: str = "mm", forward=(-1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
                  deflection: float | None = None, name: str | None = None, tags: dict | None = None,
                  parts: dict | None = None, fuse: bool = True) -> Geometry:
    """Load an airframe.

    ``source`` is a STEP/IGES/BREP/STL path, a cadquery object or an OCP shape.
    ``forward`` and ``up`` give the nose and up directions in the source frame;
    ``unit`` is the source length unit.  ``deflection`` is the tessellation
    chord error in metres (default 0.02 % of the largest dimension).

    Patches: ``tags`` maps patch name -> CAD face indices; ``parts`` maps patch
    name -> the CAD part (cadquery / OCP shape, source frame) the faces came
    from, and each face of ``source`` is given to the part it lies on.  A
    directory or ``manifest.json`` in the tagged-patch format is read with
    :func:`load_patches`.  Untagged faces stay in the patch ``airframe``.
    """
    if isinstance(source, (str, os.PathLike)) and (os.path.isdir(source) or
                                                    os.fspath(source).lower().endswith(".json")):
        return load_patches(source, name=name)
    scale = UNIT_SCALE[unit]
    rot = _frame(forward, up)
    named = named_bodies(source)
    if named is not None:
        # an assembly (or a dict of named bodies): every body becomes a patch
        name = name or getattr(source, "name", None) or "assembly"
        # bodies named rib*, spar*, frame*, ... are internal structure: not part of the wetted surface
        inner = {k: v for k, v in named.items() if k.lower().startswith(INTERNAL_PREFIXES)}
        if inner and len(inner) < len(named):
            named = {k: v for k, v in named.items() if k not in inner}
        else:
            inner = {}
        parts = {**named, **{k: _unwrap(v) for k, v in (parts or {}).items()}}
        source = _union(list(named.values())) if fuse else _compound(list(named.values()))
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        name = name or os.path.splitext(os.path.basename(path))[0]
        if path.lower().endswith(".stl"):
            v, t = _read_stl(path)
            v = (v * scale) @ rot.T
            return Geometry(v, t, np.zeros(len(t), int), None, name)
        shape = _read_cad(path)
    else:
        shape = source
        if hasattr(shape, "val") and callable(shape.val):       # cadquery Workplane
            import cadquery as cq
            shape = cq.Compound.makeCompound(source.vals()).wrapped if len(source.vals()) > 1 else source.val().wrapped
        elif hasattr(shape, "wrapped"):
            shape = shape.wrapped
    name = name or "airframe"

    from OCP.gp import gp_Trsf
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    sc = gp_Trsf()
    sc.SetScaleFactor(scale)
    r = gp_Trsf()
    r.SetValues(*rot[0], 0.0, *rot[1], 0.0, *rot[2], 0.0)
    tr = r.Multiplied(sc)
    shape = BRepBuilderAPI_Transform(shape, tr, True).Shape()

    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    diag = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))
    v, t, f = tessellate(shape, deflection or 2e-4 * diag)
    geom = Geometry(v, t, f, shape, name)
    if parts:
        for pname, faces in _faces_by_part(geom, parts, tr, 1e-4 * diag).items():
            geom.tag(pname, faces=faces)
    if named is not None:
        geom.bodies = list(named)
        geom.internal = [{"name": k, "shape": BRepBuilderAPI_Transform(v, tr, True).Shape()} for k, v in inner.items()]
    for pname, faces in (tags or {}).items():
        geom.tag(pname, faces=faces)
    return geom


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    for shp in shapes:
        builder.Add(comp, shp)
    return comp


def _union(shapes):
    """Boolean union of the bodies, solid by solid (one outer skin); the plain compound when the
    bodies are not solids or the kernel fails."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    solids = []
    for shp in shapes:
        exp = TopExp_Explorer(shp, TopAbs_SOLID)
        found = False
        while exp.More():
            solids.append(exp.Current())
            found = True
            exp.Next()
        if not found:
            return _compound(shapes)
    try:
        body = solids[0]
        for other in solids[1:]:
            op = BRepAlgoAPI_Fuse(body, other)
            if not op.IsDone() or op.Shape().IsNull():
                return _compound(shapes)
            body = op.Shape()
        return body
    except Exception:                        # noqa: BLE001
        return _compound(shapes)


INTERNAL_PREFIXES = ("rib", "spar", "frame", "bulkhead", "web", "stringer", "longeron")


def patch_name(text: str) -> str:
    """A legal patch name from a free-form body name."""
    import re
    out = re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_") or "body"
    if not out[0].isalpha():
        out = "b_" + out
    return out + "_patch" if out in ("farfield", "symmetry") else out


def named_bodies(source) -> dict | None:
    """Named OCP shapes of a ``cadquery.Assembly`` (in world position) or of a ``{name: shape}`` dict;
    ``None`` for anything else.  Bodies whose names map to the same patch name share that patch."""
    items = []
    if isinstance(source, dict):
        items = [(k, _unwrap(v)) for k, v in source.items()]
    elif hasattr(source, "traverse") and hasattr(source, "loc") and hasattr(source, "children"):
        for nm, sub in source.traverse():
            shapes = getattr(sub, "shapes", None) or []
            if not shapes:
                continue
            loc, parent = sub.loc, sub.parent
            while parent is not None:
                loc = parent.loc * loc
                parent = parent.parent
            for shp in shapes:
                items.append((nm.split("/")[-1], shp.moved(loc).wrapped))
    else:
        return None
    if not items:
        raise ValueError("the assembly has no bodies")
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    out = {}
    for nm, shp in items:
        key = patch_name(nm)
        if key in out:                       # several bodies under one name: group them
            comp, builder = TopoDS_Compound(), BRep_Builder()
            builder.MakeCompound(comp)
            builder.Add(comp, out[key])
            builder.Add(comp, shp)
            out[key] = comp
        else:
            out[key] = shp
    return out


def _unwrap(obj):
    if hasattr(obj, "val") and callable(obj.val):
        obj = obj.val()
    return obj.wrapped if hasattr(obj, "wrapped") else obj


def _faces_by_part(geom: Geometry, parts: dict, trsf, tol: float) -> dict:
    """CAD face indices grouped by the part whose surface they lie on."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform, BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    moved = {k: BRepBuilderAPI_Transform(_unwrap(p), trsf, True).Shape() for k, p in parts.items()}
    cen = geom.vertices[geom.triangles].mean(1)
    _, area = geom.tri_normals_areas()
    out = {k: [] for k in parts}
    for fid in np.unique(geom.face_ids):
        idx = np.nonzero(geom.face_ids == fid)[0]
        # three well separated sample triangles vote
        picks = idx[np.argsort(area[idx])[::-1][:3]]
        score = {}
        for k, shp in moved.items():
            d = 0.0
            for i in picks:
                vtx = BRepBuilderAPI_MakeVertex(gp_Pnt(*cen[i])).Vertex()
                d = max(d, BRepExtrema_DistShapeShape(vtx, shp).Value())
            score[k] = d
        best = min(score, key=score.get)
        if score[best] <= max(tol, 5 * geom_deflection(geom)):
            out[best].append(int(fid))
    return {k: v for k, v in out.items() if v}


def geom_deflection(geom: Geometry) -> float:
    lo, hi = geom.bbox
    return 2e-4 * float(np.linalg.norm(hi - lo))


def load_patches(path, name: str | None = None) -> Geometry:
    """Read the tagged-patch format: a directory (or its ``manifest.json``) with one STL per patch.

    Without a manifest every ``*.stl`` in the directory is a wall patch named
    after the file, in metres, body frame.
    """
    import glob
    import json
    path = os.fspath(path)
    directory = path if os.path.isdir(path) else os.path.dirname(path)
    mpath = os.path.join(directory, "manifest.json") if os.path.isdir(path) else path
    if os.path.exists(mpath):
        with open(mpath) as f:
            man = json.load(f)
        if man.get("format") != PATCH_FORMAT:
            raise ValueError(f"{mpath} is not an {PATCH_FORMAT} manifest")
    else:
        files = sorted(glob.glob(os.path.join(directory, "*.stl")))
        if not files:
            raise ValueError(f"no STL patches in {directory}")
        man = {"unit": "m", "patches": [{"name": os.path.splitext(os.path.basename(p))[0],
                                         "file": os.path.basename(p)} for p in files]}
    scale = UNIT_SCALE[man.get("unit", "m")]
    fr = man.get("frame", {})
    rot = _frame(fr.get("forward", (-1, 0, 0)), fr.get("up", (0, 0, 1)))
    verts, tris, tp, names, meta = [], [], [], [], {}
    off = 0
    for i, p in enumerate(man["patches"]):
        check_patch_name(p["name"])
        ptype = p.get("type", "wall")
        if ptype not in PATCH_TYPES:
            raise ValueError(f"patch {p['name']}: type must be one of {PATCH_TYPES}")
        v, t = _read_stl(os.path.join(directory, p["file"]))
        verts.append((v * scale) @ rot.T)
        tris.append(t + off)
        tp.append(np.full(len(t), i))
        off += len(v)
        names.append(p["name"])
        extra = {k: val for k, val in p.items() if k not in ("name", "file")}
        if ptype != "wall":
            meta[p["name"]] = {"type": ptype, **extra}
    if len(set(names)) != len(names):
        raise ValueError("duplicate patch names in manifest")
    zones = []
    for z in man.get("zones", []):
        check_patch_name(z["name"])
        v, t = _read_stl(os.path.join(directory, z["file"]))
        zones.append({**{k: val for k, val in z.items() if k != "file"}, "vertices": (v * scale) @ rot.T, "triangles": t})
    t = np.vstack(tris)
    return Geometry(np.vstack(verts), t, np.concatenate(tp), None, name or os.path.basename(directory.rstrip("/")),
                    names, np.concatenate(tp), meta, zones)
