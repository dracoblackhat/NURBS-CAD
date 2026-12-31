"""FastAPI service of the aircraft editor: REST + a WebSocket that streams geometry.

    python -m aircraft_editor            # http://127.0.0.1:8790

The router and ``mount_static`` follow the convention of the other tools in this
repository, so the combined app can include it with two lines.

WebSocket ``/api/aircraft/ws``: the client sends ``{"type": "compile", "seq": n, "ir": {...}}``
after each edit (debounced on mouse-up). The server answers in three steps and drops
any step that a newer request has overtaken:

1. ``mesh``      B-Rep compiled; JSON summary, then one binary frame with the GLB
2. ``resolved``  STEP written and read back; final face indices (a new GLB only if the
                 round trip changed the face order)
3. ``keep_ins``  interference report of the keep-in volumes
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from .ir import AircraftDesignIR, InterfaceDef, PropulsionImport, load_ir

FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"
_GEOM_LOCK = threading.Lock()  # OpenCascade work is serialised; requests queue here
_MAX_UPLOAD = 256 * 1024 * 1024


def data_dir() -> Path:
    d = Path(os.environ.get("AIRCRAFT_EDITOR_DATA", Path.home() / ".nurbs_cad" / "aircraft_editor"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def assets_dir() -> Path:
    d = data_dir() / "assets"
    d.mkdir(exist_ok=True)
    return d


def _safe(name: str, default: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or default).name)
    return name or default


class CompileRequest(BaseModel):
    ir: Dict[str, Any]
    union: bool = False
    keep_in: bool = True


class ExportRequest(BaseModel):
    ir: Dict[str, Any]
    kind: str = "bundle"  # bundle | rcs | openfoam | structural
    x_axis: str = "aft"
    union: bool = False
    ascii_stl: bool = False


def _parse(ir: Dict[str, Any]) -> AircraftDesignIR:
    try:
        return load_ir(ir)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, detail=_errors(exc))


def _errors(exc) -> list:
    if isinstance(exc, ValidationError):
        return [{"loc": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()]
    return [{"loc": "", "message": str(exc)}]


_GLBS: Dict[str, bytes] = {}


def _remember(glb: bytes) -> str:
    key = hashlib.sha1(glb).hexdigest()[:16]
    _GLBS[key] = glb
    while len(_GLBS) > 8:
        _GLBS.pop(next(iter(_GLBS)))
    return key


router = APIRouter(prefix="/api/aircraft", tags=["aircraft editor"])


@router.get("/default")
def get_default():
    from .defaults import default_ir

    return json.loads(default_ir().model_dump_json())


@router.get("/schema")
def get_schema():
    return AircraftDesignIR.model_json_schema()


@router.post("/validate")
def validate(body: Dict[str, Any]):
    try:
        ir = load_ir(body)
    except (ValidationError, ValueError) as exc:
        return {"ok": False, "errors": _errors(exc)}
    return {"ok": True, "ir": json.loads(ir.model_dump_json())}


@router.post("/compile")
def compile_(req: CompileRequest):
    """Blocking rebuild: compile, STEP round trip, resolve. The GLB is at ``glb_url``."""
    from . import solver_exporters as se

    ir = _parse(req.ir)
    with _GEOM_LOCK, tempfile.TemporaryDirectory() as tmp:
        try:
            b = se.build(ir, tmp, assets_dir(), union=req.union, keep_in=req.keep_in)
        except RuntimeError as exc:
            raise HTTPException(422, detail=[{"loc": "", "message": str(exc)}])
        out = se.summary(b)
        key = _remember(se.glb_bytes(b))
    out.update(canonical=True, glb_url=f"/api/aircraft/glb/{key}")
    return out


@router.get("/glb/{key}")
def get_glb(key: str):
    if key not in _GLBS:
        raise HTTPException(404, "that mesh is no longer cached; rebuild")
    return Response(_GLBS[key], media_type="model/gltf-binary")


@router.post("/export")
def export(req: ExportRequest):
    """Zip of the requested solver export (or of all of them for ``bundle``)."""
    from . import solver_exporters as se

    if req.kind not in ("bundle", "rcs", "openfoam", "structural"):
        raise HTTPException(422, "kind must be bundle, rcs, openfoam or structural")
    ir = _parse(req.ir)
    tmp = Path(tempfile.mkdtemp(prefix="aircraft_export_", dir=data_dir()))
    out = tmp / req.kind
    try:
        with _GEOM_LOCK:
            if req.kind == "bundle":
                se.export_bundle(ir, out, assets_dir(), req.x_axis, req.union, req.ascii_stl, make_zip=False)
            elif req.kind == "structural":
                se.export_structural(ir, out, assets_dir(), req.x_axis)
            else:
                b = se.build(ir, out, assets_dir(), union=req.union, x_axis=req.x_axis)
                if req.kind == "rcs":
                    se.export_rcs(b, out)
                else:
                    b.step_path.unlink(missing_ok=True)
                    se.export_openfoam(b, out, ascii=req.ascii_stl)
        zpath = shutil.make_archive(str(tmp / f"aircraft_{req.kind}"), "zip", out)
    except (RuntimeError, ValueError, IOError) as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(422, detail=[{"loc": "", "message": str(exc)}])
    from starlette.background import BackgroundTask

    return FileResponse(zpath, media_type="application/zip", filename=f"aircraft_{req.kind}.zip",
                        background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True))


async def _save(upload: UploadFile, dest: Path) -> int:
    n = 0
    with dest.open("wb") as fh:
        while chunk := await upload.read(1 << 20):
            n += len(chunk)
            if n > _MAX_UPLOAD:
                raise HTTPException(413, "file too large")
            fh.write(chunk)
    return n


def propulsion_from_files(folder: Path, step_name: str, manifest: Optional[dict], tags: Optional[dict],
                          asset_id: str) -> PropulsionImport:
    """Measure an imported propulsion STEP and derive its engine_face / nozzle_exit interfaces.
    Explicit ``interfaces`` in the manifest win; otherwise the intake is the front disc of the
    envelope and the nozzle the aft disc (engine axis = X, as propulsion_core writes it)."""
    from cem_shape_opt.cad_io import read_shape

    from . import occ_utils as ou

    shape = read_shape(str(folder / step_name))  # OCP reader: millimetres whatever the file unit
    lo, hi = ou.bbox(shape, tight=False)
    lo, hi = lo * 1e-3, hi * 1e-3
    cy, cz = 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])
    r = 0.5 * max(hi[1] - lo[1], hi[2] - lo[2])
    interfaces = []
    for it in (manifest or {}).get("interfaces", []):
        interfaces.append(InterfaceDef(**it))
    if not interfaces:
        interfaces = [InterfaceDef(role="engine_face", center=(lo[0], cy, cz), normal=(-1, 0, 0), radius=r),
                      InterfaceDef(role="nozzle_exit", center=(hi[0], cy, cz), normal=(1, 0, 0), radius=r)]
    units = (manifest or tags or {}).get("units", "mm")
    return PropulsionImport(asset_id=asset_id, step_file=step_name, units=units if units in ("mm", "cm", "m", "in") else "mm",
                            bbox_min=tuple(lo), bbox_max=tuple(hi), interfaces=interfaces, manifest=manifest, tags=tags)


@router.post("/import/propulsion")
async def import_propulsion(step: UploadFile = File(...), manifest: Optional[UploadFile] = File(None),
                            tags: Optional[UploadFile] = File(None)):
    """Store a propulsion STEP with its ``manifest.json`` / ``tags.json`` sidecars and return
    the ``PropulsionImport`` block for an attachment component."""
    asset_id = uuid.uuid4().hex[:12]
    folder = assets_dir() / asset_id
    folder.mkdir(parents=True)
    name = _safe(step.filename, "engine.step")
    if not name.lower().endswith((".step", ".stp")):
        raise HTTPException(422, "the propulsion model must be a STEP file")
    await _save(step, folder / name)
    side = {}
    for key, up in (("manifest", manifest), ("tags", tags)):
        if up is not None and up.filename:
            raw = await up.read()
            try:
                side[key] = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise HTTPException(422, f"{key} is not valid JSON")
            (folder / f"{key}.json").write_bytes(raw)

    def work():
        with _GEOM_LOCK:
            return propulsion_from_files(folder, name, side.get("manifest"), side.get("tags"), asset_id)

    try:
        imp = await asyncio.to_thread(work)
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, f"could not read the STEP file: {exc}")
    return json.loads(imp.model_dump_json())


@router.post("/assets/blueprint")
async def upload_blueprint(image: UploadFile = File(...)):
    ext = Path(image.filename or "x.png").suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        raise HTTPException(422, "blueprints must be PNG, JPEG, WebP or GIF images")
    folder = assets_dir() / "blueprints"
    folder.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex[:12]}{ext}"
    await _save(image, folder / name)
    size = [1024, 1024]
    try:
        from PIL import Image

        with Image.open(folder / name) as im:
            size = list(im.size)
    except Exception:
        pass
    return {"image_url": f"/api/aircraft/assets/blueprints/{name}", "image_size": size}


class MeasureRequest(BaseModel):
    image_url: str
    threshold: int = Field(128, ge=1, le=255)
    min_blob: float = Field(0.002, ge=0, le=1)
    margin: int = Field(3, ge=1, le=200)


@router.post("/blueprint/measure")
async def measure_blueprint(req: MeasureRequest):
    """Pixel extent of the drawing in an uploaded blueprint (see blueprint_scale.py)."""
    from .blueprint_scale import measure_file

    path = assets_dir() / "blueprints" / _safe(req.image_url.rsplit("/", 1)[-1], "x")
    if not path.is_file():
        raise HTTPException(404, "blueprint image not found; upload it again")
    try:
        return await asyncio.to_thread(measure_file, path, req.threshold, req.min_blob, req.margin)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


def _close(a, b) -> bool:
    """Equal, with floats compared to 1e-6 relative: a STEP round trip moves the last digits."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    return a == b


def _same_faces(a, b) -> bool:
    return _close(a, b)


class CropRequest(BaseModel):
    image_url: str
    box: Tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels, inclusive


@router.post("/blueprint/crop")
async def crop_blueprint(req: CropRequest):
    """Cut one view out of a multi-view sheet. The cut-out is stored as a new blueprint image."""
    from PIL import Image

    folder = assets_dir() / "blueprints"
    path = folder / _safe(req.image_url.rsplit("/", 1)[-1], "x")
    if not path.is_file():
        raise HTTPException(404, "blueprint image not found; upload it again")

    def cut() -> Dict[str, Any]:
        with Image.open(path) as im:
            w, h = im.size
            x0, x1 = sorted((max(0, min(w - 1, req.box[0])), max(0, min(w - 1, req.box[2]))))
            y0, y1 = sorted((max(0, min(h - 1, req.box[1])), max(0, min(h - 1, req.box[3]))))
            if x1 - x0 < 4 or y1 - y0 < 4:
                raise ValueError("the cut-out is too small; click two opposite corners around the view")
            out = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").crop((x0, y0, x1 + 1, y1 + 1))
            name = f"{uuid.uuid4().hex[:12]}.png"
            out.save(folder / name)
            return {"image_url": f"/api/aircraft/assets/blueprints/{name}", "image_size": list(out.size), "box": [x0, y0, x1, y1]}

    try:
        return await asyncio.to_thread(cut)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/assets/blueprints/{name}")
def get_blueprint(name: str):
    path = assets_dir() / "blueprints" / _safe(name, "x")
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@router.post("/airfoil/parse")
async def parse_airfoil(dat: UploadFile = File(...)):
    from .profiles import parse_dat

    try:
        coords = parse_dat((await dat.read()).decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"coordinates": coords, "name": Path(dat.filename or "airfoil.dat").stem}


# ----------------------------------------------------------------- streaming


class _Session:
    """One WebSocket client: keeps only the newest compile request."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.latest = 0
        self.pending: Optional[dict] = None
        self.wake = asyncio.Event()

    def stale(self, seq: int) -> bool:
        return seq != self.latest

    async def run(self):
        from . import solver_exporters as se
        from .face_resolver import canonicalize, resolve
        from .glb import keep_in_meshes
        from .ocp_compiler import check_keep_ins, compile_ir, union_bodies

        while True:
            await self.wake.wait()
            self.wake.clear()
            msg, self.pending = self.pending, None
            if msg is None:
                continue
            seq = msg.get("seq", 0)
            try:
                ir = load_ir(msg["ir"])
            except (ValidationError, ValueError, KeyError) as exc:
                await self.ws.send_json({"type": "error", "seq": seq, "errors": _errors(exc)})
                continue
            tmp = Path(tempfile.mkdtemp(prefix="aircraft_ws_"))
            t0 = time.perf_counter()
            try:
                def stage1():
                    with _GEOM_LOCK:
                        c = compile_ir(ir, assets_dir(), check_keep_in=False)
                        if msg.get("union"):
                            c = union_bodies(c)
                        b = se.Build(ir, c, c.shape, tmp / "aircraft.step", resolve(c.shape, c))
                        return b, se.summary(b), (se.glb_bytes(b) if c.face_count else b"")

                b, summ, glb = await asyncio.to_thread(stage1)
                if self.stale(seq):
                    continue
                await self.ws.send_json({"type": "mesh", "seq": seq, "canonical": False, "has_glb": bool(glb),
                                         "elapsed": round(time.perf_counter() - t0, 3), **summ})
                if glb:
                    await self.ws.send_bytes(glb)
                if not b.compiled.face_count:
                    continue

                def stage2():
                    with _GEOM_LOCK:
                        shape = canonicalize(b.compiled.shape, b.step_path)
                        b2 = se.Build(ir, b.compiled, shape, b.step_path, resolve(shape, b.compiled))
                        s2 = se.summary(b2)
                        same = _same_faces(s2["faces"], summ["faces"])
                        return s2, (b"" if same else se.glb_bytes(b2))

                s2, glb2 = await asyncio.to_thread(stage2)
                if self.stale(seq):
                    continue
                await self.ws.send_json({"type": "resolved", "seq": seq, "canonical": True, "has_glb": bool(glb2),
                                         "elapsed": round(time.perf_counter() - t0, 3), **s2})
                if glb2:
                    await self.ws.send_bytes(glb2)

                def stage3():
                    with _GEOM_LOCK:
                        res = check_keep_ins(ir, b.compiled.bodies, assets_dir())
                        return [r.to_json() for r in res], keep_in_meshes(res)

                keep, meshes = await asyncio.to_thread(stage3)
                if self.stale(seq):
                    continue
                await self.ws.send_json({"type": "keep_ins", "seq": seq, "keep_ins": keep, "keep_in_meshes": meshes})
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                await self.ws.send_json({"type": "error", "seq": seq, "errors": [{"loc": "", "message": str(exc)}]})
            finally:
                shutil.rmtree(tmp, ignore_errors=True)


@router.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = _Session(ws)
    worker = asyncio.create_task(session.run())
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "compile":
                session.latest = msg.get("seq", session.latest + 1)
                msg["seq"] = session.latest
                session.pending = msg
                session.wake.set()
            elif msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        worker.cancel()


def mount_static(app: FastAPI, prefix: str = "/aircraft") -> bool:
    """Serve the built front end (``npm run build`` in ``aircraft_editor/frontend``)."""
    if not (FRONTEND_DIST / "index.html").is_file():
        return False
    class _Fresh(StaticFiles):
        """The page itself is never cached, so a reload always picks up a new build (the hashed
        asset files it points to can be cached freely)."""

        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            if path in ("", ".", "index.html") or path.endswith(".html"):
                resp.headers["Cache-Control"] = "no-cache"
            return resp

    app.mount(prefix, _Fresh(directory=FRONTEND_DIST, html=True), name="aircraft_editor")
    return True


def create_app() -> FastAPI:
    app = FastAPI(title="NURBS-CAD aircraft design editor")
    app.include_router(router)
    if not mount_static(app, "/"):
        @app.get("/")
        def _no_frontend():
            return JSONResponse({"message": "API is up. Build the front end: cd aircraft_editor/frontend && npm install "
                                            "&& npm run build (or run `npm run dev` for the Vite dev server)."})
    return app
