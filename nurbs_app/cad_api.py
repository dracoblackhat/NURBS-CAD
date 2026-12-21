"""HTTP API of the Part Studio page (prefix /api/cad).

Documents are ``part_studio.PartStudio`` JSON files in ``<workspace>/cad``. Every edit
regenerates the model and returns the feature tree with per-feature status, so the page
never holds state the server does not have.
"""
from __future__ import annotations

import copy
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from part_studio import PartStudio, Sketch
from part_studio import exchange
from part_studio.script.docs import NATIVE
from part_studio.studio import StudioError

ID = re.compile(r"^[0-9a-f]{12}$")
HIDDEN = ("brep",)                     # bulky embedded geometry, never sent to the page
EXPORTS = {"step": "model/step", "iges": "model/iges", "brep": "application/octet-stream", "stl": "model/stl",
           "obj": "text/plain", "glb": "model/gltf-binary"}
IMPORTS = (".step", ".stp", ".iges", ".igs", ".brep", ".brp", ".stl", ".obj", ".glb", ".gltf", ".3dm")
UNDO_DEPTH = 50

# starting parameters shown in the "add feature" form
TEMPLATES = {
    "extrude": {"profile": "<sketch id>", "depth": "10 mm", "operation": "new"},
    "revolve": {"profile": "<sketch id>", "axis": "y", "angle": "360 deg"},
    "sweep": {"profile": "<sketch id>", "path": "<sketch id>"},
    "loft": {"profiles": ["<sketch id>", "<sketch id>"]},
    "hole": {"location": {"points": [[0, 0, 0]], "direction": "-z"}, "standard": "ISO", "size": "M5", "end": "through"},
    "fillet": {"edges": {"type": "edge", "parallel": "z"}, "radius": "2 mm"},
    "chamfer": {"edges": {"type": "edge", "parallel": "z"}, "distance": "1 mm"},
    "shell": {"thickness": "2 mm", "faces": ["<face name>"]},
    "plane": {"kind": "offset", "base": "top", "offset": "20 mm"},
    "boolean": {"operation": "union", "tools": ["<body id>"], "targets": ["<body id>"]},
    "linear_pattern": {"features": ["<feature id>"], "direction": "x", "distance": "20 mm", "count": 3},
    "circular_pattern": {"features": ["<feature id>"], "axis": "z", "count": 6},
    "mirror": {"features": ["<feature id>"], "plane": "right"},
    "transform": {"bodies": ["<body id>"], "translate": [10, 0, 0]},
    "move_face": {"faces": ["<face name>"], "mode": "offset", "distance": "2 mm"},
    "delete_face": {"faces": ["<face name>"]},
    "thicken": {"faces": ["<face name>"], "thickness": "2 mm"},
    "variable": {"name": "width", "value": "40 mm"},
    "frame": {"profile": {"type": "square_tube", "size": 40, "wall": 3}, "path": "<sketch id>"},
    "sheet_metal": {"profile": "<sketch id>", "thickness": 2, "bend_radius": 3, "k_factor": 0.4},
}


class NewDocument(BaseModel):
    name: str = "Part Studio 1"
    template: str = "empty"


class DocumentPatch(BaseModel):
    name: Optional[str] = None
    rollback: Optional[int] = None
    clear_rollback: bool = False


class NewFeature(BaseModel):
    type: str
    params: dict[str, Any] = {}
    id: Optional[str] = None
    name: Optional[str] = None
    index: Optional[int] = None


class FeaturePatch(BaseModel):
    params: Optional[dict[str, Any]] = None
    name: Optional[str] = None
    suppressed: Optional[Any] = None
    index: Optional[int] = None


class NewSketch(BaseModel):
    plane: str = "top"
    shape: str = "rectangle"          # rectangle | circle | polygon | polyline
    x: float = 0.0                    # rectangle: corner; circle: centre
    y: float = 0.0
    width: float = 60.0
    height: float = 30.0
    radius: float = 15.0
    points: list[list[float]] = []
    id: Optional[str] = None
    name: Optional[str] = None


def _template(name: str, template: str) -> PartStudio:
    ps = PartStudio(name)
    if template == "bracket":
        ps.variable("length", "60 mm")
        ps.variable("t", "5 mm")
        s = Sketch()
        r = s.rectangle(0, 0, 60, 30)
        s.constrain("coincident", f"{r[0]}.start", "origin")
        s.constrain("length", r[0], value="#length")
        s.constrain("length", r[1], value="30 mm")
        sk = ps.add_sketch("top", s, id="base_sketch", name="Base sketch")
        ps.add("extrude", id="plate", name="Plate", profile=sk, depth="#t")
        p = Sketch()
        p.point(10, 15)
        ps.add_sketch("face:plate.end", p, id="hole_point", name="Hole position")
        ps.add("hole", id="hole", name="M5 hole", location="hole_point", standard="ISO", size="M5", end="through")
        ps.add("linear_pattern", id="holes", name="Hole pattern", features=["hole"], direction="x",
               distance="(#length - 20 mm) / 2", count=3)
        ps.add("fillet", id="corners", name="Corner fillets", edges={"type": "edge", "parallel": "z"}, radius="3 mm")
    elif template != "empty":
        raise HTTPException(422, "template is 'empty' or 'bracket'")
    return ps


class Store:
    """Open documents, one lock: the kernel is not thread safe per document and edits are short."""

    def __init__(self, root: Path):
        self.dir = root / "cad"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.docs: dict[str, PartStudio] = {}
        self.undo: dict[str, list] = {}
        self.lock = threading.RLock()

    def path(self, did: str) -> Path:
        return self.dir / f"{did}.partstudio.json"

    def get(self, did: str) -> PartStudio:
        if not ID.match(did):
            raise HTTPException(404, "unknown document")
        if did not in self.docs:
            if not self.path(did).is_file():
                raise HTTPException(404, "unknown document")
            try:
                self.docs[did] = PartStudio.load(self.path(did))
            except (StudioError, ValueError, OSError) as e:
                raise HTTPException(422, f"cannot open document: {e}")
        return self.docs[did]

    def new(self, ps: PartStudio) -> str:
        did = uuid.uuid4().hex[:12]
        self.docs[did] = ps
        ps.save(self.path(did))
        return did

    def list(self) -> list:
        import json
        out = []
        for f in sorted(self.dir.glob("*.partstudio.json"), key=lambda p: -p.stat().st_mtime):
            did = f.name.split(".")[0]
            try:
                if did in self.docs:
                    name, n = self.docs[did].name, len(self.docs[did].features)
                else:
                    d = json.loads(f.read_text())
                    name, n = d.get("name", did), len(d.get("features", []))
            except (OSError, ValueError):
                continue
            out.append({"id": did, "name": name, "features": n, "modified": f.stat().st_mtime})
        return out


def _public_feature(f: dict) -> dict:
    p = {k: v for k, v in f["params"].items() if k not in HIDDEN}
    return {"id": f["id"], "type": f["type"], "name": f.get("name", f["id"]), "suppressed": f.get("suppressed", False),
            "params": p}


def create_router(root: Path, app=None) -> APIRouter:
    store = Store(root)
    router = APIRouter(prefix="/api/cad", tags=["cad"])

    def state(did: str, ps: PartStudio) -> dict:
        res = ps.regenerate()
        s = res.summary()
        return {"id": did, "name": ps.name, "rollback": ps.rollback, "ok": s["ok"],
                "features": [{**_public_feature(f), **{k: st[k] for k in ("status", "message")}}
                             for f, st in zip(ps.features, s["features"])],
                "bodies": s["bodies"], "variables": s["variables"], "can_undo": bool(store.undo.get(did))}

    def edit(did: str, fn) -> dict:
        """Apply ``fn(ps)``; a rejected edit leaves the document as it was."""
        with store.lock:
            ps = store.get(did)
            before = ps.to_dict()
            try:
                fn(ps)
                out = state(did, ps)
            except HTTPException:
                _restore(ps, before)
                raise
            except (StudioError, KeyError, TypeError, ValueError, IndexError) as e:
                _restore(ps, before)
                raise HTTPException(400, str(e) or type(e).__name__)
            stack = store.undo.setdefault(did, [])
            stack.append(before)
            del stack[:-UNDO_DEPTH]
            ps.save(store.path(did))
            out["can_undo"] = True
            return out

    def _restore(ps: PartStudio, d: dict):
        ps.name, ps.features, ps.rollback = d["name"], copy.deepcopy(d["features"]), d["rollback"]
        ps.configuration, ps.scripts = copy.deepcopy(d["configuration"]), dict(d["scripts"])

    # ---- catalogue
    @router.get("/toolbar")
    def toolbar():
        out = []
        for t in PartStudio().toolbar():
            hint = NATIVE.get(t["type"], ("", "", ""))[2] if t["kind"] == "native" else ""
            tpl = TEMPLATES.get(t["type"])
            if tpl is None and t["kind"] == "custom":
                tpl = {p["name"]: p.get("default") for p in t.get("params", []) if isinstance(p, dict) and "name" in p}
            out.append({**t, "hint": hint, "template": tpl or {}})
        return {"features": out, "planes": ["top", "front", "right"],
                "exports": list(EXPORTS), "imports": list(IMPORTS), "formats": exchange.formats()}

    # ---- documents
    @router.get("/documents")
    def documents():
        with store.lock:
            return store.list()

    @router.post("/documents")
    def new_document(req: NewDocument):
        with store.lock:
            ps = _template(req.name.strip() or "Part Studio 1", req.template)
            did = store.new(ps)
            return state(did, ps)

    @router.get("/documents/{did}")
    def document(did: str):
        with store.lock:
            return state(did, store.get(did))

    @router.patch("/documents/{did}")
    def patch_document(did: str, req: DocumentPatch):
        def fn(ps):
            if req.name is not None and req.name.strip():
                ps.name = req.name.strip()
            if req.clear_rollback:
                ps.rollback = None
            elif req.rollback is not None:
                ps.rollback = max(0, min(int(req.rollback), len(ps.features)))
        return edit(did, fn)

    @router.delete("/documents/{did}")
    def delete_document(did: str):
        with store.lock:
            store.get(did)
            store.docs.pop(did, None)
            store.undo.pop(did, None)
            store.path(did).unlink(missing_ok=True)
        return {"deleted": did}

    @router.post("/documents/{did}/undo")
    def undo(did: str):
        with store.lock:
            ps = store.get(did)
            stack = store.undo.get(did) or []
            if not stack:
                raise HTTPException(409, "nothing to undo")
            _restore(ps, stack.pop())
            ps.save(store.path(did))
            return state(did, ps)

    # ---- features
    @router.post("/documents/{did}/features")
    def add_feature(did: str, req: NewFeature):
        if req.type == "import":
            raise HTTPException(422, "use the import endpoint to bring a CAD file in")
        return edit(did, lambda ps: ps.add(req.type, dict(req.params), id=req.id or None, name=req.name or None,
                                           index=req.index))

    @router.post("/documents/{did}/sketches")
    def add_sketch(did: str, req: NewSketch):
        s = Sketch()
        if req.shape == "rectangle":
            s.rectangle(req.x, req.y, req.x + req.width, req.y + req.height)
        elif req.shape == "circle":
            s.circle(req.x, req.y, req.radius)
        elif req.shape in ("polygon", "polyline"):
            if len(req.points) < (3 if req.shape == "polygon" else 2) or any(len(p) != 2 for p in req.points):
                raise HTTPException(422, "give the points as [[x, y], ...]")
            s.polyline([tuple(p) for p in req.points], close=req.shape == "polygon")
        else:
            raise HTTPException(422, "shape is rectangle, circle, polygon or polyline")
        kw = {k: v for k, v in (("id", req.id), ("name", req.name)) if v}
        return edit(did, lambda ps: ps.add_sketch(req.plane, s, **kw))

    @router.patch("/documents/{did}/features/{fid}")
    def patch_feature(did: str, fid: str, req: FeaturePatch):
        def fn(ps):
            f = ps.get(fid)
            if req.params is not None:
                keep = {k: v for k, v in f["params"].items() if k in HIDDEN}
                f["params"] = {**req.params, **keep}
            if req.name is not None and req.name.strip():
                f["name"] = req.name.strip()
            if req.suppressed is not None:
                f["suppressed"] = req.suppressed
            if req.index is not None:
                ps.move(fid, max(0, min(int(req.index), len(ps.features) - 1)))
        return edit(did, fn)

    @router.delete("/documents/{did}/features/{fid}")
    def delete_feature(did: str, fid: str):
        return edit(did, lambda ps: ps.remove(fid))

    # ---- geometry in and out
    @router.get("/documents/{did}/mesh")
    def mesh(did: str):
        with store.lock:
            ps = store.get(did)
            res = ps.regenerate()
            size = 0.0
            for b in res.summary()["bodies"]:
                lo, hi = np.array(b["bbox"][0]), np.array(b["bbox"][1])
                if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                    size = max(size, float(np.linalg.norm(hi - lo)))
            out = res.mesh(lin_defl=max(0.02, 1e-3 * size), ang_defl=0.3)
            out["sketches"] = _sketch_curves(res)
            return out

    @router.post("/documents/{did}/import")
    async def import_cad(did: str, file: UploadFile = File(...)):
        name = os.path.basename(file.filename or "model.step")
        ext = os.path.splitext(name)[1].lower()
        if ext not in IMPORTS:
            raise HTTPException(415, f"import one of {', '.join(IMPORTS)}")
        data = await file.read()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, re.sub(r"[^A-Za-z0-9_.\- ]", "_", name) or ("import" + ext))
            with open(path, "wb") as fh:
                fh.write(data)
            fid = re.sub(r"[^A-Za-z0-9_]", "_", os.path.splitext(name)[0])[:40] or "import"

            def fn(ps):
                used = {f["id"] for f in ps.features}
                i, new = 1, fid
                while new in used:
                    i += 1
                    new = f"{fid}_{i}"
                ps.import_cad(path, id=new, name=name)
            return edit(did, fn)

    def _export(did: str, fmt: str) -> tuple[str, str]:
        if fmt not in EXPORTS:
            raise HTTPException(422, f"format is one of {', '.join(EXPORTS)}")
        with store.lock:
            ps = store.get(did)
            res = ps.regenerate()
            fd, path = tempfile.mkstemp(suffix="." + fmt)
            os.close(fd)
            try:
                res.export(path)
            except StudioError as e:
                os.unlink(path)
                raise HTTPException(409, str(e))
            return path, re.sub(r"[^A-Za-z0-9_.\- ]", "_", ps.name) or "part"

    @router.get("/documents/{did}/export")
    def export(did: str, format: str = "step"):
        path, name = _export(did, format)
        return FileResponse(path, media_type=EXPORTS[format], filename=f"{name}.{format}",
                            background=BackgroundTask(os.unlink, path))

    @router.post("/documents/{did}/send/cem")
    def send_to_cem(did: str):
        """Hand the current model to the RCS tool: it appears in that page's model list."""
        reg = getattr(getattr(app, "state", None), "registry", None)
        if reg is None:
            raise HTTPException(503, "the RCS tool is not loaded in this server")
        path, name = _export(did, "step")
        mid, dest = reg.new_path(".step")
        os.replace(path, dest) if _same_fs(path, dest) else _copy_then_remove(path, dest)
        try:
            e = reg.add(mid, dest, name, "upload")
        except Exception as e:
            Path(dest).unlink(missing_ok=True)
            raise HTTPException(422, f"the RCS tool could not read the model: {e}")
        return {"model": e.public(), "open": "/cem/"}

    return router


def _sketch_curves(res) -> list:
    """Solved sketches as 3D polylines and points, so a sketch is visible before it is used."""
    from part_studio import kernel as k
    out = []
    for fid, geo in res.state.sketches.items():
        lines, points = [], []
        for eid, edge in geo.edges.items():
            try:
                lines.append({"id": eid, "points": k.edge_points(edge, 48).tolist(),
                              "construction": bool(geo.sketch.entities[eid].get("construction"))})
            except Exception:
                continue
        for eid, e in geo.sketch.entities.items():
            if e.get("type") == "point":
                points.append(np.asarray(geo.plane.to3d(e["x"], e["y"]), float).tolist())
        out.append({"id": fid, "lines": lines, "points": points})
    return out


def _same_fs(a, b) -> bool:
    try:
        return os.stat(a).st_dev == os.stat(os.path.dirname(b)).st_dev
    except OSError:
        return False


def _copy_then_remove(a, b):
    import shutil
    shutil.copyfile(a, b)
    os.unlink(a)
