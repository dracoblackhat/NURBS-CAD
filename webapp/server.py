"""FastAPI backend for the NURBS-CAD browser app.

Wraps the existing modules; no logic is duplicated:

* ``cem_shape_opt.cad_io``      STEP/IGES import, default shell, STEP export
* ``cem_shape_opt.curved_cem``  PO monostatic RCS sweeps
* ``main.run``                  full optimise pipeline (shape_optimizer)
* ``blueprint_3d``              3-view calibration and spline tracing

Everything is served from this process (static frontend included): no CDN,
no telemetry, no outbound network. Intended for on-prem / air-gapped hosts.

Configuration (environment variables):

* ``NURBS_CAD_DATA``        workspace folder (default ``./workspace``)
* ``NURBS_CAD_TOKEN``       if set, every ``/api`` call needs
                            ``Authorization: Bearer <token>``
* ``NURBS_CAD_MAX_UPLOAD_MB`` upload size cap (default 200)
* ``NURBS_CAD_MAX_NODES``    refuse sweeps/optimisations whose quadrature would
                            exceed this many nodes (default 2e7, roughly 4 GB RAM)
"""

from __future__ import annotations

import argparse
import hmac
import io
import json
import math
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .jobs import Job, JobManager

STATIC_DIR = Path(__file__).parent / "static"
CAD_EXT = {".step", ".stp", ".iges", ".igs"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".svg"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def clean(o):
    """JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)) and not isinstance(o, bool):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "__array__") and not isinstance(o, (str, bytes)):  # jax arrays
        return clean(np.asarray(o))
    return o


def _safe_name(name: str) -> str:
    base = os.path.basename(name or "upload")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:120] or "upload"


def _quiet_occ():
    try:
        from main import _quiet_occ as q

        q()
    except Exception:  # pragma: no cover
        pass


def tessellate(shape, rel_deflection: float = 0.002, ang_deflection: float = 0.3) -> dict:
    """Triangulate a B-Rep (trims respected) for three.js. Units as the model (mm)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    diag = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0])) or 1.0
    BRepMesh_IncrementalMesh(shape, rel_deflection * diag, False, ang_deflection, True)

    pos, idx, face_of_tri = [], [], []
    off = 0
    fi = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n = tri.NbNodes()
            for i in range(1, n + 1):
                p = tri.Node(i).Transformed(trsf)
                pos.extend((p.X(), p.Y(), p.Z()))
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if rev:
                    b, c = c, b
                idx.extend((off + a - 1, off + b - 1, off + c - 1))
                face_of_tri.append(fi)
            off += n
        fi += 1
        exp.Next()
    return dict(positions=pos, indices=idx, n_faces=fi, bbox=[x0, y0, z0, x1, y1, z1])


# --------------------------------------------------------------------------
# model registry (STEP files on disk + metadata json)
# --------------------------------------------------------------------------


@dataclass
class ModelEntry:
    id: str
    name: str
    path: str
    kind: str = "upload"  # upload | default | optimised | keep_in
    parent: Optional[str] = None
    created: float = field(default_factory=time.time)
    n_patches: int = 0
    n_ctrl: int = 0
    bbox: List[float] = field(default_factory=list)
    summary: Optional[dict] = None  # optimiser summary for optimised models

    def public(self):
        d = asdict(self)
        d.pop("path")
        return clean(d)


class Registry:
    def __init__(self, root: Path):
        self.root = root
        self.models_dir = root / "models"
        self.images_dir = root / "images"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.models: Dict[str, ModelEntry] = {}
        self._cad = {}
        self._mesh = {}
        self._images = {}
        self._lock = threading.RLock()
        for meta in sorted(self.models_dir.glob("*.json")):
            try:
                e = ModelEntry(**json.loads(meta.read_text()))
                if Path(e.path).exists():
                    self.models[e.id] = e
            except Exception:
                continue

    # -- models ---------------------------------------------------------
    def _save_meta(self, e: ModelEntry):
        (self.models_dir / f"{e.id}.json").write_text(json.dumps(clean(asdict(e)), indent=1))

    def new_path(self, ext=".step") -> Tuple[str, Path]:
        mid = uuid.uuid4().hex[:12]
        return mid, self.models_dir / f"{mid}{ext}"

    def add(self, mid: str, path: Path, name: str, kind: str, parent=None, summary=None) -> ModelEntry:
        from cem_shape_opt.cad_io import load_cad, pack_control_points

        model = load_cad(str(path))
        if not model.patches:
            raise ValueError("no surfaces found in the file")
        x0, _ = pack_control_points(model.patches)
        e = ModelEntry(id=mid, name=name, path=str(path), kind=kind, parent=parent,
                       n_patches=len(model.patches), n_ctrl=int(len(x0)),
                       bbox=np.concatenate([x0.min(0), x0.max(0)]).tolist(), summary=summary)
        with self._lock:
            self.models[mid] = e
            self._cad[mid] = model
            self._save_meta(e)
        return e

    def get(self, mid: str) -> ModelEntry:
        e = self.models.get(mid)
        if e is None:
            raise HTTPException(404, f"unknown model {mid}")
        return e

    def cad(self, mid: str):
        from cem_shape_opt.cad_io import load_cad

        e = self.get(mid)
        with self._lock:
            if mid not in self._cad:
                self._cad[mid] = load_cad(e.path)
            return self._cad[mid]

    def mesh(self, mid: str) -> dict:
        with self._lock:
            if mid not in self._mesh:
                self._mesh[mid] = tessellate(self.cad(mid).shape)
            return self._mesh[mid]

    def delete(self, mid: str):
        e = self.get(mid)
        with self._lock:
            self.models.pop(mid, None)
            self._cad.pop(mid, None)
            self._mesh.pop(mid, None)
        for p in (Path(e.path), self.models_dir / f"{mid}.json"):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

    # -- blueprint images -------------------------------------------------
    def image(self, iid: str):
        from blueprint_3d import ReferenceImage

        if not re.fullmatch(r"[0-9a-f]{12}", iid):
            raise HTTPException(404, "unknown image")
        with self._lock:
            if iid not in self._images:
                p = self.images_dir / f"{iid}.png"
                if not p.exists():
                    raise HTTPException(404, "unknown image")
                self._images[iid] = ReferenceImage.load(str(p))
            return self._images[iid]

    def add_image(self, data: bytes, filename: str) -> dict:
        from PIL import Image

        from blueprint_3d import ReferenceImage

        ext = Path(filename).suffix.lower()
        iid = uuid.uuid4().hex[:12]
        src = self.images_dir / f"{iid}.src{ext}"
        src.write_bytes(data)
        try:
            ref = ReferenceImage.load(str(src))
        finally:
            src.unlink(missing_ok=True)
        # store the grayscale raster the tracer sees, so browser pixels == tracer pixels
        Image.fromarray(np.clip(ref.gray() * 255.0, 0, 255).astype(np.uint8)).save(self.images_dir / f"{iid}.png")
        with self._lock:
            self._images[iid] = ref
        return dict(id=iid, width=ref.width_px, height=ref.height_px, name=_safe_name(filename))


# --------------------------------------------------------------------------
# request schemas
# --------------------------------------------------------------------------


class DefaultShellReq(BaseModel):
    length: float = Field(600.0, gt=0)
    width: float = Field(300.0, gt=0)
    height: float = Field(150.0, gt=0)
    squareness: float = Field(2.5, ge=2.0, le=10.0)
    name: Optional[str] = None


class RCSReq(BaseModel):
    model_id: str
    freq_ghz: List[float] = Field(default_factory=lambda: [2.0, 10.0], min_length=1, max_length=64)
    az_min: float = -180.0
    az_max: float = 180.0
    az_step: float = Field(2.0, gt=0)
    el: List[float] = Field(default_factory=lambda: [0.0], min_length=1, max_length=32)
    pols: List[Literal["HH", "VV", "HV", "VH"]] = Field(default_factory=lambda: ["HH", "VV"], min_length=1)
    length_scale: float = 1e-3
    quad_order: int = Field(6, ge=2, le=12)
    cell_size: float = Field(0.5, gt=0.05, le=2.0)


class KeepIn(BaseModel):
    type: Literal["box", "sphere", "cylinder", "model"]
    center: Optional[List[float]] = None  # box / sphere
    half_size: Optional[List[float]] = None  # box
    radius: Optional[float] = None  # sphere / cylinder
    a: Optional[List[float]] = None  # cylinder axis start
    b: Optional[List[float]] = None  # cylinder axis end
    model_id: Optional[str] = None  # component CAD already uploaded
    spacing: Optional[float] = None


class OptimizeReq(BaseModel):
    model_id: str
    freq_ghz: List[float] = Field(default_factory=lambda: [2.0, 10.0, 16.0], min_length=1, max_length=16)
    az_min: float = -30.0
    az_max: float = 30.0
    az_step: float = Field(2.0, gt=0)
    el: List[float] = Field(default_factory=lambda: [0.0], min_length=1, max_length=16)
    pols: List[Literal["HH", "VV", "HV", "VH"]] = Field(default_factory=lambda: ["HH", "VV"], min_length=1)
    aggregate: Literal["mean", "max"] = "mean"
    length_scale: float = 1e-3
    param: Literal["ffd", "direct", "direct_xyz"] = "ffd"
    max_iter: int = Field(60, ge=1, le=2000)
    max_disp: Optional[float] = Field(None, gt=0)
    quad_order: int = Field(6, ge=2, le=12)
    cell_size: float = Field(0.5, gt=0.05, le=2.0)
    keep_ins: List[KeepIn] = Field(default_factory=list)
    keep_in_auto: float = Field(0.5, ge=0.0, le=1.0)
    clearance: Optional[float] = Field(None, ge=0)
    name: Optional[str] = None


class Calib2Pt(BaseModel):
    mode: Literal["two_point"] = "two_point"
    p1_px: Tuple[float, float]
    p2_px: Tuple[float, float]
    p1_world: Tuple[float, float]
    p2_world: Tuple[float, float]
    flip_horizontal: bool = False


class CalibScale(BaseModel):
    mode: Literal["scale"] = "scale"
    p1_px: Tuple[float, float]
    p2_px: Tuple[float, float]
    distance: float = Field(gt=0)
    origin_px: Tuple[float, float]
    flip_horizontal: bool = False


class AutoTraceReq(BaseModel):
    image_id: str
    calibration: dict  # Calibration.model_dump() as returned by /api/blueprint/calibration
    view: Literal["top", "side", "front"]
    n_ctrl: int = Field(12, ge=4, le=200)
    degree: int = Field(3, ge=1, le=7)
    mirror_axis: Optional[Literal["x", "y", "z"]] = None
    mirror_offset: float = 0.0
    level: Optional[float] = Field(None, ge=0.0, le=1.0)
    method: Literal["skimage", "opencv"] = "skimage"
    blur_sigma: float = Field(1.0, ge=0.0, le=20.0)
    label: Optional[str] = None


class CurveReq(BaseModel):
    contour: dict  # SplineContour fields
    n_samples: int = Field(400, ge=16, le=5000)
    depth: float = 0.0


class ExtentsReq(BaseModel):
    contours: List[dict]


class EstimateReq(BaseModel):
    model_id: str
    freq_ghz: List[float] = Field(min_length=1)
    quad_order: int = Field(6, ge=2, le=12)
    cell_size: float = Field(0.5, gt=0.05, le=2.0)
    length_scale: float = 1e-3


BYTES_PER_NODE = 200  # measured order of magnitude for surface_geometry + PO batches (x64)


def estimate_run(model, freq_ghz, quad_order, cell_size, length_scale, max_nodes) -> dict:
    from cem_shape_opt import curved_cem as cc

    f_max = float(max(freq_ghz)) * 1e9
    n = cc.estimate_quadrature_points(model.patches, f_max, order=quad_order, cell_size=cell_size,
                                      length_scale=length_scale)
    # nodes ~ f^2: largest top frequency that fits the budget
    f_ok = f_max * math.sqrt(max_nodes / n) if n > 0 else f_max
    return dict(n_nodes=n, max_nodes=max_nodes, ok=n <= max_nodes, est_gb=n * BYTES_PER_NODE / 2**30,
                f_max_ghz=f_max / 1e9, f_max_ok_ghz=math.floor(f_ok / 1e9 * 100) / 100)


def check_budget(est: dict):
    if not est["ok"]:
        raise HTTPException(
            400,
            f"run refused: {est['n_nodes']:,} quadrature nodes at {est['f_max_ghz']:g} GHz "
            f"(~{est['est_gb']:.1f} GB) exceeds the server limit of {est['max_nodes']:,}. "
            f"Lower the top frequency to <= {est['f_max_ok_ghz']:g} GHz, raise cell size, "
            f"or raise NURBS_CAD_MAX_NODES on a bigger machine.")


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------


def calib_payload(cal) -> dict:
    a, b = cal._coeffs()
    return dict(calibration=cal.model_dump(), scale=cal.scale, rotation_deg=cal.rotation_deg,
                a=[a.real, a.imag], b=[b.real, b.imag], flip_horizontal=cal.flip_horizontal)


def curve_payload(contour, n_samples=400, depth=0.0) -> dict:
    from blueprint_3d import lift_to_3d, mirror_continuity

    curve = contour.curve()
    s = curve.sample(n_samples)
    out = dict(
        contour=contour.model_dump(mode="json"),
        samples=s,
        samples3d=lift_to_3d(contour.view, s, depth),
        full_points=contour.full_points(),
        polygon=np.asarray(curve.ctrlpts, float),
        mirror=[m.model_dump() for m in mirror_continuity(contour)] if contour.mirror_axis else [],
    )
    return clean(out)


def create_app(data_dir: Optional[str] = None, token: Optional[str] = None,
               max_upload_mb: Optional[float] = None, max_nodes: Optional[int] = None) -> FastAPI:
    _quiet_occ()
    root = Path(data_dir or os.environ.get("NURBS_CAD_DATA", "workspace")).resolve()
    token = token if token is not None else os.environ.get("NURBS_CAD_TOKEN") or None
    max_bytes = int(float(max_upload_mb or os.environ.get("NURBS_CAD_MAX_UPLOAD_MB", 200)) * 2**20)
    max_nodes = int(float(max_nodes if max_nodes is not None else os.environ.get("NURBS_CAD_MAX_NODES", 2e7)))

    reg = Registry(root)
    jobs = JobManager()
    app = FastAPI(title="NURBS-CAD", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.registry = reg
    app.state.jobs = jobs

    @app.middleware("http")
    async def auth_and_headers(request: Request, call_next):
        if token and request.url.path.startswith("/api") and request.url.path not in ("/api/health",):
            got = request.headers.get("authorization", "")
            q = request.query_params.get("token", "")  # for plain <a href> downloads
            ok = hmac.compare_digest(got, f"Bearer {token}") or (q and hmac.compare_digest(q, token))
            if not ok:
                return JSONResponse({"detail": "unauthorised"}, status_code=401)
        resp = await call_next(request)
        # self-contained page: forbid any third-party origin
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'",
        )
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    async def read_upload(f: UploadFile, allowed: set) -> Tuple[bytes, str]:
        name = _safe_name(f.filename or "upload")
        ext = Path(name).suffix.lower()
        if ext not in allowed:
            raise HTTPException(400, f"unsupported file type {ext!r}; allowed {sorted(allowed)}")
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"file larger than {max_bytes // 2**20} MB")
        return data, name

    # -- misc ---------------------------------------------------------------
    @app.get("/api/health")
    def health():
        import jax

        return dict(ok=True, auth=bool(token), jax_backend=jax.default_backend(),
                    devices=[str(d) for d in jax.devices()], workspace=str(root), max_nodes=max_nodes)

    # -- models -------------------------------------------------------------
    @app.get("/api/models")
    def list_models():
        return [e.public() for e in sorted(reg.models.values(), key=lambda e: e.created)]

    @app.post("/api/models")
    async def upload_model(file: UploadFile = File(...), kind: str = "upload"):
        data, name = await read_upload(file, CAD_EXT)
        mid, path = reg.new_path(Path(name).suffix.lower())
        path.write_bytes(data)
        try:
            e = reg.add(mid, path, name, kind="keep_in" if kind == "keep_in" else "upload")
        except Exception as ex:
            path.unlink(missing_ok=True)
            raise HTTPException(400, f"could not read CAD file: {ex}")
        return e.public()

    @app.post("/api/models/default")
    def default_model(req: DefaultShellReq):
        from cem_shape_opt.cad_io import export_step, make_default_shell

        patches = make_default_shell(length=req.length, width=req.width, height=req.height,
                                     squareness=req.squareness)
        mid, path = reg.new_path()
        export_step(patches, str(path))
        name = req.name or f"default_shell_{req.length:g}x{req.width:g}x{req.height:g}mm.step"
        return reg.add(mid, path, _safe_name(name), kind="default").public()

    @app.get("/api/models/{mid}")
    def get_model(mid: str):
        return reg.get(mid).public()

    @app.delete("/api/models/{mid}")
    def delete_model(mid: str):
        reg.delete(mid)
        return dict(ok=True)

    @app.get("/api/models/{mid}/mesh")
    def model_mesh(mid: str):
        return JSONResponse(clean(reg.mesh(mid)))

    @app.get("/api/models/{mid}/control_net")
    def control_net(mid: str):
        m = reg.cad(mid)
        return clean([dict(shape=list(p.shape), points=np.asarray(p.ctrlpts).reshape(-1, 3)) for p in m.patches])

    @app.get("/api/models/{mid}/file")
    def model_file(mid: str):
        e = reg.get(mid)
        name = e.name if Path(e.name).suffix.lower() == Path(e.path).suffix.lower() else e.name + Path(e.path).suffix
        return FileResponse(e.path, filename=name, media_type="application/octet-stream")

    # -- jobs ---------------------------------------------------------------
    @app.get("/api/jobs")
    def list_jobs():
        return [dict(id=j.id, kind=j.kind, status=j.status, created=j.created, params=j.params)
                for j in sorted(jobs.jobs.values(), key=lambda j: j.created)]

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str, since: int = 0):
        j = jobs.get(jid)
        if j is None:
            raise HTTPException(404, "unknown job")
        return JSONResponse(clean(j.to_dict(since)))

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str):
        j = jobs.cancel(jid)
        if j is None:
            raise HTTPException(404, "unknown job")
        return dict(id=j.id, status=j.status, cancel_requested=j.cancel_requested)

    # -- cost estimate ------------------------------------------------------
    @app.post("/api/estimate")
    def estimate(req: EstimateReq):
        model = reg.cad(req.model_id)
        return estimate_run(model, req.freq_ghz, req.quad_order, req.cell_size, req.length_scale, max_nodes)

    # -- RCS ----------------------------------------------------------------
    @app.post("/api/rcs")
    def rcs(req: RCSReq):
        e = reg.get(req.model_id)
        check_budget(estimate_run(reg.cad(e.id), req.freq_ghz, req.quad_order, req.cell_size,
                                  req.length_scale, max_nodes))

        def work(job: Job):
            from cem_shape_opt import curved_cem as cc

            model = reg.cad(e.id)
            freqs = np.asarray(sorted(req.freq_ghz), float) * 1e9
            a0, a1 = sorted((req.az_min, req.az_max))
            n_az = max(1, int(round((a1 - a0) / req.az_step)) + 1)
            az = np.linspace(a0, a1, n_az)
            el = np.asarray(req.el, float)
            quad = cc.build_quadrature(model.patches, freqs.max(), order=req.quad_order,
                                       cell_size=req.cell_size, length_scale=req.length_scale)
            job.emit(f"{e.name}: {quad.n_points:,} quadrature nodes, {len(freqs)} freq x {n_az} az x {len(el)} el")
            job.check_cancel()
            AZ, EL = np.meshgrid(az, el, indexing="ij")
            r = cc.monostatic_rcs(model.patches, freqs, AZ, EL, quad=quad)
            return dict(model_id=e.id, model_name=e.name, freq_ghz=freqs / 1e9, az=az, el=el,
                        n_nodes=quad.n_points,
                        dbsm={p: cc.to_dbsm(r.pol(p)) for p in req.pols})  # (F, n_az, n_el)

        j = jobs.submit("rcs", req.model_dump(), work)
        return dict(job_id=j.id)

    # -- optimiser ----------------------------------------------------------
    @app.post("/api/optimize")
    def optimize(req: OptimizeReq):
        e = reg.get(req.model_id)
        check_budget(estimate_run(reg.cad(e.id), req.freq_ghz, req.quad_order, req.cell_size,
                                  req.length_scale, max_nodes))
        argv = ["--input", e.path, "--freq-ghz", *map(str, req.freq_ghz),
                "--az-range", str(req.az_min), str(req.az_max), "--az-step", str(req.az_step),
                "--el", *map(str, req.el), "--pols", *req.pols, "--aggregate", req.aggregate,
                "--length-scale", str(req.length_scale), "--param", req.param, "--max-iter", str(req.max_iter),
                "--quad-order", str(req.quad_order), "--cell-size", str(req.cell_size),
                "--keep-in-auto", str(req.keep_in_auto), "--quiet"]
        if req.max_disp is not None:
            argv += ["--max-disp", str(req.max_disp)]
        if req.clearance is not None:
            argv += ["--clearance", str(req.clearance)]
        for k in req.keep_ins:
            try:
                if k.type == "box":
                    argv += ["--keep-in-box", *map(str, [*k.center, *k.half_size])]
                elif k.type == "sphere":
                    argv += ["--keep-in-sphere", *map(str, [*k.center, k.radius])]
                elif k.type == "cylinder":
                    argv += ["--keep-in-cylinder", *map(str, [*k.a, *k.b, k.radius])]
                else:
                    argv += ["--keep-in-step", reg.get(k.model_id).path]
                    if k.spacing:
                        argv += ["--keep-in-step-spacing", str(k.spacing)]
            except TypeError:
                raise HTTPException(422, f"incomplete {k.type} keep-in")

        def work(job: Job):
            import main

            args = main.build_parser().parse_args(argv)
            mid, out = reg.new_path()
            args.output = str(out)

            def cb(rec):
                job.report(dict(it=len(job.progress) + 1, **rec))

            s = main.run(args, log=job.emit, callback=cb)
            summary = s.to_dict()
            summary["output"] = None
            summary["input"] = e.name
            stem = Path(e.name).stem
            name = _safe_name(req.name or f"{stem}_opt.step")
            ne = reg.add(mid, out, name, kind="optimised", parent=e.id, summary=clean(summary))
            s.output = name  # don't leak server paths into the table
            return dict(model=ne.public(), summary=summary, table=main.format_table(s))

        j = jobs.submit("optimize", req.model_dump(), work)
        return dict(job_id=j.id)

    # -- blueprint ----------------------------------------------------------
    @app.post("/api/images")
    async def upload_image(file: UploadFile = File(...)):
        data, name = await read_upload(file, IMG_EXT)
        try:
            return reg.add_image(data, name)
        except Exception as ex:
            raise HTTPException(400, f"could not read image: {ex}")

    @app.get("/api/images/{iid}.png")
    def image_png(iid: str):
        reg.image(iid)  # validates id
        return FileResponse(reg.images_dir / f"{iid}.png", media_type="image/png")

    @app.post("/api/blueprint/calibration")
    def calibration(req: dict):
        from blueprint_3d import Calibration

        try:
            if req.get("mode") == "scale":
                r = CalibScale(**req)
                cal = Calibration.from_scale(r.p1_px, r.p2_px, r.distance, r.origin_px, unit="mm",
                                             flip_horizontal=r.flip_horizontal)
            else:
                r = Calib2Pt(**req)
                cal = Calibration(p1_px=r.p1_px, p2_px=r.p2_px, p1_world=r.p1_world, p2_world=r.p2_world,
                                  unit="mm", flip_horizontal=r.flip_horizontal)
        except (ValueError, TypeError) as ex:
            raise HTTPException(422, str(ex))
        return clean(calib_payload(cal))

    @app.post("/api/blueprint/auto_trace")
    def auto_trace_ep(req: AutoTraceReq):
        from blueprint_3d import Calibration, auto_trace

        img = reg.image(req.image_id)
        try:
            cal = Calibration(**req.calibration)
            c = auto_trace(img, cal, req.view, n_ctrl=req.n_ctrl, degree=req.degree, mirror_axis=req.mirror_axis,
                           mirror_offset=req.mirror_offset, unit="mm", level=req.level, method=req.method,
                           blur_sigma=req.blur_sigma, label=req.label)
        except (ValueError, TypeError) as ex:
            raise HTTPException(422, str(ex))
        return curve_payload(c)

    @app.post("/api/blueprint/curve")
    def curve_ep(req: CurveReq):
        from blueprint_3d import SplineContour

        try:
            c = SplineContour(**req.contour)
        except (ValueError, TypeError) as ex:
            raise HTTPException(422, str(ex))
        return curve_payload(c, req.n_samples, req.depth)

    @app.post("/api/blueprint/extents")
    def extents_ep(req: ExtentsReq):
        from blueprint_3d import BlueprintSet, SplineContour

        bp = BlueprintSet(unit="mm")
        try:
            for c in req.contours:
                sc = SplineContour(**c)
                bp.view(sc.view).contours.append(sc)
        except (ValueError, TypeError) as ex:
            raise HTTPException(422, str(ex))
        return clean(dict(extents=bp.extents(), mismatch=bp.extent_mismatch()))

    # -- frontend -----------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m webapp", description="NURBS-CAD browser app server")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (127.0.0.1 = this machine only; 0.0.0.0 to serve the LAN)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--data", default=None, help="workspace folder (env NURBS_CAD_DATA, default ./workspace)")
    p.add_argument("--token", default=None, help="require this bearer token on /api (env NURBS_CAD_TOKEN)")
    p.add_argument("--max-nodes", type=float, default=None,
                   help="refuse runs above this many quadrature nodes (env NURBS_CAD_MAX_NODES, default 2e7 ~ 4 GB)")
    a = p.parse_args(argv)
    if a.host not in ("127.0.0.1", "localhost", "::1") and not (a.token or os.environ.get("NURBS_CAD_TOKEN")):
        print("WARNING: serving beyond localhost without --token; anyone on the network can use the server.")
    import uvicorn

    uvicorn.run(create_app(a.data, a.token, max_nodes=a.max_nodes), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
