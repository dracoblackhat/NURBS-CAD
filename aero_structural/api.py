"""FastAPI router for the aero-structural workbench (prefix /api/aero) and its static page.

Mount in the platform app with::

    from aero_structural.api import router, mount_static
    app.include_router(router); mount_static(app)

or run standalone: ``python -m aero_structural serve``.
"""
from __future__ import annotations

import base64
import io
import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .schemas import PRESET_SPECS, SimulationSpec
from .estimate import drag_estimate
from .geometry import load_geometry, UNIT_SCALE
from .materials import MATERIALS
from .openfoam import CaseSettings, OpenFOAMRunner, PRESETS, find_openfoam
from .openfoam.case import body_levels, domain, estimate_cells, plan_layers
from .workbench import AeroStructuralStudy

router = APIRouter(prefix="/api/aero", tags=["aero_structural"])

DATA = os.environ.get("AERO_STRUCTURAL_DATA") or os.path.join(tempfile.gettempdir(), "aero_structural")
_geoms: dict = {}
_jobs: dict = {}
_lock = threading.Lock()            # one heavy job at a time
_AXES = {"-x": (-1, 0, 0), "+x": (1, 0, 0), "-y": (0, -1, 0), "+y": (0, 1, 0), "-z": (0, 0, -1), "+z": (0, 0, 1)}


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def _clean(o):
    """Make numpy content JSON-safe."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


class SetupIn(BaseModel):
    geometry_id: str
    spec: SimulationSpec
    engine: str = Field("auto", pattern="^(auto|openfoam|panel)$",
                        description="aerodynamic engine: OpenFOAM, the analytical panel fallback, or auto")


class TagIn(BaseModel):
    name: str = Field(pattern="^[A-Za-z][A-Za-z0-9_]*$")
    faces: list[int] | None = None
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    type: str = Field("wall", pattern="^(wall|engine_face|nozzle_exit)$")
    mass_flow: float | None = None
    total_temperature: float | None = None


class CustomMaterial(BaseModel):
    name: str = "custom"
    E: float = Field(gt=0, description="Young's modulus, Pa")
    nu: float = Field(0.33, gt=-1.0, lt=0.5)
    yield_strength: float = Field(gt=0, description="Pa")
    rho: float = Field(gt=0, description="kg/m^3")
    ultimate_strength: float | None = Field(None, gt=0)


class WingBoxIn(BaseModel):
    patch: str = "wing"
    ribs: int = Field(6, ge=0, le=60)
    spars: list[float] = Field([0.25, 0.65], max_length=6)
    rib_thickness_mm: float = Field(1.5, gt=0)
    spar_thickness_mm: float = Field(2.5, gt=0)
    carry_through: bool = True


class PlaneIn(BaseModel):
    axis: str = Field("y", pattern="^[xyz]$")
    value: float = 0.0


class HardpointIn(BaseModel):
    point: tuple[float, float, float]
    radius: float = Field(gt=0)
    name: str | None = None


class StressIn(BaseModel):
    cfd_job_id: str
    material: str = "AL7075-T6"
    thickness_mm: float = Field(2.0, gt=0)
    load_factor: float = Field(1.5, gt=0)
    total_mass: float | None = Field(None, gt=0)
    mesh_size_mm: float | None = Field(None, gt=0)
    backend: str = Field("auto", pattern="^(auto|calculix|internal)$")
    mapping: str = Field("nearest", pattern="^(nearest|rbf)$")
    support_plane_x: float | None = None     # clamp nodes on this x station (m); free flight when omitted
    custom_material: CustomMaterial | None = None      # overrides ``material``
    wing_box: WingBoxIn | None = None                  # internal ribs and spars of a tagged lifting surface
    root_plane: PlaneIn | None = None                  # clamp every node on this plane (root / symmetry cut)
    hardpoints: list[HardpointIn] = []                 # clamped attachment points


def _geom(gid):
    if gid not in _geoms:
        raise HTTPException(404, "unknown geometry")
    return _geoms[gid]


def _job(jid):
    if jid not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[jid]


def _register(geom, source):
    gid = uuid.uuid4().hex[:12]
    _geoms[gid] = geom
    return {"id": gid, "source": source, **geom.summary()}


@router.get("/status")
def status():
    of = find_openfoam()
    from .fem.calculix import find_ccx
    from .geometry import STANDARD_TAGS
    return {"openfoam": of, "calculix": find_ccx(), "standard_tags": STANDARD_TAGS, "presets": PRESETS, "materials": {k: m.to_dict() for k, m in MATERIALS.items()},
            "units": sorted(UNIT_SCALE), "samples": ["uav", "body"], "cpus": os.cpu_count(),
            "flight_presets": sorted(PRESET_SPECS)}


@router.get("/presets")
def presets():
    """Built-in flight envelope presets as complete simulation specs."""
    return {k: v.model_dump() for k, v in PRESET_SPECS.items()}


@router.post("/geometry")
async def upload_geometry(file: UploadFile = File(...), unit: str = Form("mm"), forward: str = Form("-x"),
                          up: str = Form("+z")):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".step", ".stp", ".iges", ".igs", ".brep", ".brp", ".stl"):
        raise HTTPException(415, "upload STEP, IGES, BREP or STL")
    if unit not in UNIT_SCALE or forward not in _AXES or up not in _AXES:
        raise HTTPException(422, "bad unit or axis")
    os.makedirs(os.path.join(DATA, "uploads"), exist_ok=True)
    path = os.path.join(DATA, "uploads", uuid.uuid4().hex + ext)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        geom = load_geometry(path, unit=unit, forward=_AXES[forward], up=_AXES[up],
                             name=os.path.splitext(os.path.basename(file.filename))[0])
    except Exception as e:
        raise HTTPException(422, f"could not read geometry: {e}")
    return _register(geom, file.filename)


@router.post("/geometry/patches")
async def upload_patches(file: UploadFile = File(...)):
    """A zip in the tagged-patch format: one STL per patch (metres) and an optional manifest.json."""
    os.makedirs(os.path.join(DATA, "uploads"), exist_ok=True)
    d = os.path.join(DATA, "uploads", uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(io.BytesIO(await file.read())) as z:
            for info in z.infolist():
                base = os.path.basename(info.filename)
                if info.is_dir() or not base or not base.lower().endswith((".stl", ".json")):
                    continue
                os.makedirs(d, exist_ok=True)
                with z.open(info) as src, open(os.path.join(d, base), "wb") as dst:
                    shutil.copyfileobj(src, dst)
        geom = load_geometry(d, name=os.path.splitext(os.path.basename(file.filename or "patches"))[0])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, f"could not read patch archive: {e}")
    return _register(geom, file.filename)


@router.post("/geometry/sample/{name}")
def sample_geometry(name: str):
    from .samples import SAMPLES, load_sample
    if name not in SAMPLES:
        raise HTTPException(404, "unknown sample")
    return _register(load_sample(name), f"sample:{name}")


@router.post("/geometry/{gid}/tag")
def tag_geometry(gid: str, body: TagIn):
    """Assign CAD faces and/or a box of the surface to a named patch."""
    g = _geom(gid)
    if body.faces is None and body.box is None:
        raise HTTPException(422, "give faces or box")
    params = {k: v for k, v in (("mass_flow", body.mass_flow), ("total_temperature", body.total_temperature))
              if v is not None}
    n = g.tag(body.name, faces=body.faces, box=body.box, patch_type=body.type, **params)
    return {"tagged_triangles": n, **g.summary()}


@router.get("/geometry/{gid}/patches.zip")
def geometry_patches(gid: str):
    """The geometry in the tagged-patch exchange format."""
    g = _geom(gid)
    with tempfile.TemporaryDirectory() as tmp:
        g.write_patches(tmp)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for fn in sorted(os.listdir(tmp)):
                z.write(os.path.join(tmp, fn), fn)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{g.name}_patches.zip"'})


@router.get("/geometry/{gid}/mesh")
def geometry_mesh(gid: str):
    g = _geom(gid)
    return {"points": _b64(g.vertices, "<f4"), "triangles": _b64(g.triangles, "<u4"),
            "faces": _b64(g.face_ids, "<u4"), "patch": _b64(g.tri_patch, "<u4"), "patch_names": g.patch_names}


@router.post("/setup")
def setup(body: SetupIn):
    """Preview of the case without writing or running it."""
    g = _geom(body.geometry_id)
    cond = body.spec.condition()
    s = body.spec.case_settings().resolved()
    dmin, dmax, n, h, size = domain(g, s)
    ref = g.reference(s.reference_area, s.reference_length, s.cofr, s.reference_span)
    return _clean({"condition": cond.to_dict(), "solver": body.spec.application, "regime": body.spec.regime.value,
                   "reference": ref, "body_levels": body_levels(g, s),
                   "reynolds": cond.reynolds(ref["length"]), "domain": {"min": dmin, "max": dmax, "cells": n},
                   "estimated_cells": estimate_cells(g, s), "layers": plan_layers(g, cond, s),
                   "iterations": s.iterations, "estimate": drag_estimate(g, cond, ref["area"])})


def _start(kind, fn):
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "kind": kind, "state": "queued", "stage": "", "progress": 0.0, "message": "",
           "result": None, "error": None, "created": time.time(), "stream": []}
    _jobs[jid] = job

    def work():
        with _lock:
            if job["state"] == "cancelled":
                return
            job["state"] = "running"
            try:
                job["result"] = _clean(fn(job))
                job["state"] = "done"
                job["progress"] = 1.0
            except Exception as e:                      # noqa: BLE001 - reported to the client
                job["state"] = "cancelled" if str(e) == "cancelled" else "error"
                job["error"] = str(e)
                job["trace"] = traceback.format_exc()
    threading.Thread(target=work, daemon=True).start()
    return {"job_id": jid}


@router.post("/run")
def run(body: SetupIn):
    g = _geom(body.geometry_id)
    cond = body.spec.condition()
    settings = body.spec.case_settings()
    runner = OpenFOAMRunner()
    solver = body.engine if body.engine != "auto" else ("openfoam" if runner.available else "panel")
    if solver == "openfoam" and not runner.available:
        raise HTTPException(503, "OpenFOAM was not found on the server. Install OpenFOAM.com v2312 or later, set "
                                 "AERO_OPENFOAM_BASHRC / AERO_OPENFOAM_DOCKER, or use the panel solver.")

    def fn(job):
        study = AeroStructuralStudy(g, cond, os.path.join(DATA, "runs", job["id"]), runner)
        job["study"] = study
        job["runner"] = runner
        meta = study.setup(settings)

        def cb(stage, frac, msg):
            job.update(stage=stage, message=msg,
                       progress=0.25 * frac if stage == "mesh" else 0.25 + 0.75 * frac if stage == "solve" else 1.0)
        aero = study.run_cfd(callback=cb, on_iteration=job["stream"].append, solver=solver)
        report = study.report().model_dump()
        job["exports"] = study.export_aero()
        return {"aero": aero, "report": report, "history": study.history(),
                "fields": [k for k in job["exports"] if not k.endswith("json")],
                "spec": body.spec.model_dump(),
                "case": {**{k: meta[k] for k in ("domain", "layers", "reynolds", "estimated_cells", "condition")},
                         "solver": aero["solver"], "symmetry": study.half_model}}
    return _start("cfd", fn)


@router.post("/stress")
def stress(body: StressIn):
    cfd = _job(body.cfd_job_id)
    if cfd["kind"] != "cfd" or cfd["state"] != "done":
        raise HTTPException(409, "the CFD job has not finished")
    study = cfd["study"]
    if study.geom.shape is None:
        raise HTTPException(422, "stress analysis needs CAD geometry (STEP, IGES or BREP), not STL")
    if body.custom_material is None and body.material.upper() not in MATERIALS:
        raise HTTPException(422, f"unknown material; known: {sorted(MATERIALS)}")
    if body.wing_box is not None and body.wing_box.patch not in study.geom.patch_names:
        raise HTTPException(422, f"wing box: no patch {body.wing_box.patch!r}; patches: {study.geom.patch_names}")

    def fn(job):
        from . import fsi_stress
        job.update(stage="stress", message="meshing the structure", progress=0.1)
        structure = None
        if body.wing_box is not None or study.geom.internal:
            structure = fsi_stress.AirframeStructure(study.geom)
            if body.wing_box is not None:
                wb = body.wing_box
                structure.wing_box(wb.patch, wb.ribs, tuple(wb.spars), wb.rib_thickness_mm * 1e-3,
                                   wb.spar_thickness_mm * 1e-3, wb.carry_through)
        material = body.custom_material.model_dump() if body.custom_material else body.material
        fsi = fsi_stress.FSIStress(study.geom, structure, material, body.thickness_mm * 1e-3,
                                   body.mesh_size_mm * 1e-3 if body.mesh_size_mm else None, body.backend, body.mapping)
        if body.support_plane_x is not None:
            fsi.fix(plane=("x", body.support_plane_x))
        if body.root_plane is not None:
            fsi.fix_root((body.root_plane.axis, body.root_plane.value))
        for hp in body.hardpoints:
            fsi.add_hardpoint(hp.point, hp.radius, hp.name)
        job.update(message="mapping the CFD load", progress=0.3)
        fsi.apply_cfd(study.surface_load(), body.load_factor)
        if body.total_mass:
            fsi.set_total_mass(body.total_mass)
        job.update(message="solving", progress=0.5)
        res = fsi.solve()
        res.summary["load_factor"] = body.load_factor
        job["stress_result"] = res.stress
        job["fsi_result"] = res
        job["study"] = study
        job["exports"] = fsi.export(res, os.path.join(study.workdir, "export_" + job["id"]))
        return {"stress": res.summary, "fields": [k for k in job["exports"] if k != "json"]}
    return _start("stress", fn)


@router.post("/fsi")
def fsi(body: StressIn):
    """One-way FSI stress and deflection (same as ``/stress``)."""
    return stress(body)


@router.get("/jobs/{jid}")
def job_status(jid: str):
    j = _job(jid)
    out = {k: j[k] for k in ("id", "kind", "state", "stage", "progress", "message", "result", "error")}
    out["iterations_streamed"] = len(j["stream"])
    return out


@router.get("/jobs/{jid}/stream")
def job_stream(jid: str, start: int = 0):
    """Server-sent events: one ``residual`` event per solver iteration as it is written, ``progress``
    events in between, and a final ``end`` event."""
    import json as _json
    j = _job(jid)

    def gen():
        i = max(start, 0)
        last = None
        while True:
            recs = j["stream"]
            while i < len(recs):
                yield f"id: {i}\nevent: residual\ndata: {_json.dumps(recs[i])}\n\n"
                i += 1
            state = (j["state"], j["stage"], round(j["progress"], 3), j["message"])
            if state != last:
                last = state
                yield "event: progress\ndata: " + _json.dumps(dict(zip(("state", "stage", "progress", "message"),
                                                                        state))) + "\n\n"
            if j["state"] in ("done", "error", "cancelled") and i >= len(j["stream"]):
                yield "event: end\ndata: " + _json.dumps({"state": j["state"], "error": j["error"]}) + "\n\n"
                return
            time.sleep(0.3)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/jobs/{jid}/residuals")
def job_residuals(jid: str, start: int = 0):
    """Polling alternative to the event stream."""
    j = _job(jid)
    return {"state": j["state"], "next": len(j["stream"]), "records": j["stream"][max(start, 0):]}


@router.get("/jobs/{jid}/export/{name}")
def job_export(jid: str, name: str):
    """``<field>.glb`` (vertex-coloured, e.g. cp.glb, mach.glb, wall_shear.glb, von_mises.glb,
    displacement.glb) or ``fields.json`` (raw data)."""
    j = _job(jid)
    ex = j.get("exports")
    if j["state"] != "done" or not ex:
        raise HTTPException(409, "job not finished")
    key = {"fields.json": "json", "display_fields.json": "display_json"}.get(name) or (
        name[:-4] if name.endswith(".glb") else None)
    if key not in ex:
        raise HTTPException(404, f"available: {[k + '.glb' for k in ex if not k.endswith('json')] + ['fields.json', 'display_fields.json']}")
    return FileResponse(ex[key], media_type="application/json" if key.endswith("json") else "model/gltf-binary",
                        filename=f"{j['kind']}_{name}")


@router.post("/jobs/{jid}/cancel")
def job_cancel(jid: str):
    j = _job(jid)
    if j["state"] == "queued":
        j["state"] = "cancelled"
    elif j["state"] == "running" and j.get("runner"):
        j["runner"].cancel()
    return {"state": j["state"]}


@router.get("/jobs/{jid}/report")
def job_report(jid: str):
    """Drag breakdown of a CFD job: L, D, CL, CD, L/D, Cm, pressure / viscous split, per component."""
    j = _job(jid)
    if j["state"] != "done" or j["kind"] != "cfd":
        raise HTTPException(409, "no finished CFD job")
    return j["result"]["report"]


@router.get("/jobs/{jid}/surface")
def job_surface(jid: str, mesh: str = "cfd"):
    """Surface fields per triangle.  CFD jobs: ``mesh=cfd`` (wall faces of the CFD mesh) or
    ``mesh=display`` (CAD display mesh: cp, mach, cf, cf_x).  Stress jobs: von Mises stress."""
    j = _job(jid)
    if j["state"] != "done":
        raise HTTPException(409, "job not finished")
    if j["kind"] == "cfd" and mesh == "display":
        d = j["study"].display_surface()
        tris = np.asarray(d["triangles"])
        return {"points": _b64(d["points"], "<f4"), "triangles": _b64(tris, "<u4"),
                "fields": {k: _b64(np.asarray(v)[tris].mean(1), "<f4") for k, v in d["fields"].items()}}
    if j["kind"] == "cfd":
        from . import export
        study = j["study"]
        surf = study.surface()
        pts, tris, cell = export.expand_faces(surf, study.half_model)
        fields = export.aero_fields(surf, study.cond.mach)
        return {"points": _b64(pts, "<f4"), "triangles": _b64(tris, "<u4"),
                "fields": {k: _b64(np.asarray(v)[cell], "<f4") for k, v in fields.items()}}
    r = j["stress_result"]
    fr = j.get("fsi_result")
    tris = r.tris
    extra = {}
    if fr is not None:
        extra["safety_factor"] = _b64(np.minimum(fr.safety_factor, 10.0), "<f4")
        if mesh == "internal":                     # internal members only (hidden by the skin otherwise)
            sel = fr.group > 0
            if not sel.any():
                raise HTTPException(404, "the model has no internal members")
            return {"points": _b64(r.nodes, "<f4"), "triangles": _b64(tris[sel], "<u4"),
                    "displacement": _b64(r.displacement, "<f4"),
                    "fields": {"von_mises": _b64(r.von_mises[sel] / 1e6, "<f4"),
                               "safety_factor": _b64(np.minimum(fr.safety_factor[sel], 10.0), "<f4")}}
    return {"points": _b64(r.nodes, "<f4"), "triangles": _b64(r.tris, "<u4"),
            "displacement": _b64(r.displacement, "<f4"),
            "fields": {**extra, "von_mises": _b64(r.von_mises / 1e6, "<f4"),
                       "membrane": _b64(r.von_mises_membrane / 1e6, "<f4"),
                       "displacement": _b64(np.linalg.norm(r.displacement, axis=1)[r.tris].mean(1) * 1e3, "<f4")}}


@router.get("/jobs/{jid}/case.zip")
def job_case(jid: str):
    """The generated OpenFOAM case (dictionaries, geometry, Allrun, post-processing; no fields or mesh)."""
    j = _job(jid)
    if j["kind"] != "cfd" or "study" not in j:
        raise HTTPException(409, "no case for this job")
    case = j["study"].case_dir
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(case):
            rel = os.path.relpath(root, case)
            top = rel.split(os.sep)[0]
            if top.startswith("processor") or rel.startswith(os.path.join("constant", "polyMesh")) or \
                    (top.replace(".", "").isdigit() and top != "0"):
                continue
            for fn in files:
                z.write(os.path.join(root, fn), os.path.join("case", rel, fn))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="aero_case_{jid}.zip"'})


def mount_static(app, path: str = "/aero"):
    from fastapi.staticfiles import StaticFiles
    app.mount(path, StaticFiles(directory=os.path.join(os.path.dirname(__file__), "frontend"), html=True),
              name="aero_structural")


def create_app():
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse
    app = FastAPI(title="aero_structural")
    app.include_router(router)

    @app.get("/")
    def root():
        return RedirectResponse("/aero/")
    mount_static(app)
    return app
