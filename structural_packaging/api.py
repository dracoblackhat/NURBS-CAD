"""HTTP API of the structural packaging pipeline.

    uvicorn structural_packaging.api:app --port 8030
    python -m structural_packaging.cli serve

A run is identified by the first 16 hex digits of the config fingerprint, so
posting the same config again reuses the stored outputs. The pipeline itself
runs in a child process (``cli.py``); the endpoints only read its files.

    POST /api/structural/runs                         {"config": {...}, "upto": "fill-voids"}
    GET  /api/structural/runs                         list
    GET  /api/structural/runs/{id}                    status of every stage
    GET  /api/structural/runs/{id}/slices             2D rib and spar outlines
    GET  /api/structural/runs/{id}/cg                 CG reports of stages 2, 3 and 6
    GET  /api/structural/runs/{id}/reports/{name}     any stage report
    GET  /api/structural/runs/{id}/preview/{before|after}.{glb|vtk}
    GET  /api/structural/runs/{id}/fea                load cases with a .vtu result
    GET  /api/structural/runs/{id}/fea/{case}.vtu     ?optimized=true for the re-check
    GET  /api/structural/runs/{id}/step/{name}.step   baseline_ribs_spars, optimized_ribs_spars,
                                                      expanded_systems
    GET  /api/structural/runs/{id}/fea/{case}.glb     von Mises contour for the viewer
    GET  /                                            the browser front end (static/index.html)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError

from . import pipeline
from .schemas import PipelineConfig

INDEX = Path(__file__).resolve().parent / "static" / "index.html"
ID = re.compile(r"^[0-9a-f]{16}$")
CASE = re.compile(r"^[A-Za-z0-9_.+\-]{1,120}$")


class RunRequest(BaseModel):
    config: dict[str, Any]
    upto: Literal["pack-cg", "slice", "build-frame", "simulate", "optimize",
                  "fill-voids"] = "fill-voids"
    verify: bool = True


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def create_router(runs_dir: str | Path | None = None) -> APIRouter:
    """The API alone, for a host app that serves several tools (``app.include_router``)."""
    root = Path(runs_dir or os.environ.get("STRUCTURAL_PACKAGING_RUNS")
                or Path(tempfile.gettempdir()) / "structural_packaging_runs")
    root.mkdir(parents=True, exist_ok=True)
    router = APIRouter(prefix="/api/structural")
    jobs: dict[str, asyncio.Task] = {}
    slot = asyncio.Semaphore(1)          # one pipeline at a time: every stage uses all cores

    def run_dir(run_id: str) -> Path:
        if not ID.match(run_id) or not (root / run_id / "config.json").is_file():
            raise HTTPException(404, "unknown run")
        return root / run_id

    def status_of(run_id: str) -> dict:
        d = root / run_id
        st = _read(d / "pipeline_status.json") or {
            "id": run_id, "state": "queued", "stages": {}, "error": None}
        task = jobs.get(run_id)
        if task is not None and not task.done():
            if st["state"] not in ("running",):
                st["state"] = "queued" if not st.get("stages") else "running"
        elif st["state"] in ("running", "queued"):
            # the child ended without a final status
            st["state"] = "failed" if task is not None else "interrupted"
            st["error"] = st.get("error") or _tail(d / "run.log")
        st["files"] = available(d)
        return st

    def _tail(path: Path, n: int = 1500) -> str | None:
        try:
            return path.read_text(errors="replace")[-n:]
        except OSError:
            return None

    def available(d: Path) -> dict:
        return {
            "reports": [k for k, f in pipeline.REPORTS.items() if (d / f).is_file()],
            "step": [k for k, f in pipeline.STEP_FILES.items() if (d / f).is_file()],
            "previews": [f"{w}.{e}" for w in pipeline.PREVIEWS for e in ("glb", "vtk")
                         if (d / f"preview_{w}.{e}").is_file()],
            "fea": sorted(f.stem[4:] for f in d.glob("fea_*.vtu")),
        }

    async def execute(run_id: str, upto: str, verify: bool) -> None:
        d = root / run_id
        cmd = {"fill-voids": "run-all"}.get(upto, upto)
        args = [sys.executable, "-m", "structural_packaging.cli", cmd,
                str(d / "config.json"), "--out", str(d)]
        if cmd in ("run-all", "optimize") and not verify:
            args.append("--no-verify")
        async with slot:
            with open(d / "run.log", "ab") as log:
                proc = await asyncio.create_subprocess_exec(
                    *args, stdout=log, stderr=log,
                    cwd=str(Path(__file__).resolve().parent.parent))
                try:
                    await proc.wait()
                except asyncio.CancelledError:
                    proc.terminate()
                    raise

    @router.post("/runs", status_code=202)
    async def start_run(req: RunRequest):
        try:
            cfg = PipelineConfig.model_validate(req.config)
        except ValidationError as e:
            raise HTTPException(422, json.loads(e.json(include_url=False, include_input=False)))
        run_id = cfg.fingerprint()[:16]
        d = root / run_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(req.config, indent=2) + "\n")
        task = jobs.get(run_id)
        if task is None or task.done():
            (d / "pipeline_status.json").write_text(json.dumps({
                "id": run_id, "name": cfg.name, "config_fingerprint": cfg.fingerprint(),
                "state": "queued", "stages": {}, "error": None, "upto": req.upto}) + "\n")
            jobs[run_id] = asyncio.create_task(execute(run_id, req.upto, req.verify))
        return {"id": run_id, "state": status_of(run_id)["state"],
                "status": f"/api/structural/runs/{run_id}"}

    @router.get("/runs")
    async def list_runs():
        out = []
        for d in sorted(root.iterdir()):
            if ID.match(d.name) and (d / "config.json").is_file():
                st = status_of(d.name)
                out.append({"id": d.name, "name": st.get("name"), "state": st["state"]})
        return {"runs": out}

    @router.get("/runs/{run_id}")
    async def run_status(run_id: str):
        run_dir(run_id)
        return status_of(run_id)

    def report(run_id: str, name: str):
        d = run_dir(run_id)
        if name not in pipeline.REPORTS:
            raise HTTPException(404, f"unknown report; one of {', '.join(pipeline.REPORTS)}")
        data = _read(d / pipeline.REPORTS[name])
        if data is None:
            raise HTTPException(409, f"{name} is not available yet")
        return data

    @router.get("/runs/{run_id}/slices")
    async def slices(run_id: str, plate: str | None = None,
                     family: Literal["rib", "spar"] | None = None):
        data = report(run_id, "slices")
        if plate is not None or family is not None:
            data["plates"] = [p for p in data["plates"]
                              if (plate is None or p["id"] == plate)
                              and (family is None or p["family"] == family)]
            if plate is not None and not data["plates"]:
                raise HTTPException(404, "unknown plate")
        return data

    @router.get("/runs/{run_id}/cg")
    async def cg(run_id: str):
        d = run_dir(run_id)
        pk = _read(d / pipeline.REPORTS["packing"])
        if pk is None:
            raise HTTPException(409, "the packing stage has not finished")
        fr = _read(d / pipeline.REPORTS["frame"])
        vf = _read(d / pipeline.REPORTS["void_fill"])
        return {
            "id": run_id, "cg_target": pk["cg_target"], "tolerance": pk["cg_tolerance"],
            "pre_optimization": {"converged": pk["converged"], "states": pk["states"],
                                 "structure_estimate": pk["structure_estimate"]},
            "baseline_frame": None if fr is None else fr["cg"],
            "post_void_fill": None if vf is None else vf["cg"],
        }

    @router.get("/runs/{run_id}/reports/{name}")
    async def get_report(run_id: str, name: str):
        return report(run_id, name)

    def send(path: Path, media: str, name: str):
        if not path.is_file():
            raise HTTPException(409, f"{name} is not available yet")
        return FileResponse(path, media_type=media, filename=name)

    @router.get("/runs/{run_id}/preview/{which}.{ext}")
    async def get_preview(run_id: str, which: Literal["before", "after"],
                          ext: Literal["glb", "vtk"]):
        media = "model/gltf-binary" if ext == "glb" else "application/octet-stream"
        return send(run_dir(run_id) / f"preview_{which}.{ext}", media, f"{which}.{ext}")

    @router.get("/runs/{run_id}/fea")
    async def fea_cases(run_id: str):
        d = run_dir(run_id)
        return {"baseline": sorted(f.stem[4:] for f in d.glob("fea_*.vtu")),
                "optimized": sorted(f.stem[4:] for f in (d / "verify").glob("fea_*.vtu"))}

    @router.get("/runs/{run_id}/fea/{case}.vtu")
    async def fea_vtu(run_id: str, case: str, optimized: bool = Query(False)):
        d = run_dir(run_id)
        if not CASE.match(case) or ".." in case:
            raise HTTPException(404, "unknown load case")
        return send((d / "verify" if optimized else d) / f"fea_{case}.vtu",
                    "application/xml", f"{case}.vtu")

    @router.get("/runs/{run_id}/fea/{case}.glb")
    async def fea_glb(run_id: str, case: str, optimized: bool = Query(False)):
        """Von Mises contour for the viewer (built on first request)."""
        d = run_dir(run_id)
        if not CASE.match(case) or ".." in case:
            raise HTTPException(404, "unknown load case")
        src = (d / "verify" if optimized else d) / "fea_results.npz"
        if not src.is_file():
            raise HTTPException(409, "the simulation has not finished")
        dst = src.parent / f"stress_{case}.glb"
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            from . import preview
            summary = _read(src.parent / "fea_summary.json") or {}
            sy = (summary.get("material") or {}).get("yield_strength")
            try:
                await asyncio.to_thread(preview.stress_glb, src, case, dst, sy)
            except KeyError:
                raise HTTPException(404, "unknown load case")
        return send(dst, "model/gltf-binary", f"stress_{case}.glb")

    @router.get("/runs/{run_id}/config")
    async def get_config(run_id: str):
        return _read(run_dir(run_id) / "config.json")

    @router.get("/runs/{run_id}/log")
    async def get_log(run_id: str):
        return {"log": _tail(run_dir(run_id) / "run.log", 6000) or ""}

    @router.get("/example")
    async def example():
        """The example config shipped with the repository."""
        data = _read(Path(__file__).resolve().parent.parent / "examples"
                     / "structural_packaging" / "uav_config.json")
        if data is None:
            raise HTTPException(404, "the example config is not installed")
        return data

    @router.get("/runs/{run_id}/step/{name}.step")
    async def step(run_id: str, name: str):
        if name not in pipeline.STEP_FILES:
            raise HTTPException(404, f"unknown file; one of {', '.join(pipeline.STEP_FILES)}")
        return send(run_dir(run_id) / pipeline.STEP_FILES[name], "model/step", f"{name}.step")

    router.runs_dir = root
    router.jobs = jobs
    return router


def create_app(runs_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Structural packaging pipeline", version="1.0")
    router = create_router(runs_dir)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(INDEX, media_type="text/html", headers={"Cache-Control": "no-cache"})

    app.state.runs_dir = router.runs_dir
    app.state.jobs = router.jobs
    return app


app = create_app()
