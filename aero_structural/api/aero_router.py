"""Pipeline endpoints of the aero-structural workbench.

``POST /api/aero/run``
    Generate the OpenFOAM case from an uploaded CAD part or assembly, run the CFD
    (or the analytical fallback) and then the one-way FSI stress analysis.  Returns
    ``{"job_id": ...}`` at once; the work runs in the background.
``GET /api/aero/status/{job_id}``
    Progress, residual history and live CL / CD / Cm history.  JSON snapshot by
    default (``since`` = first iteration index wanted); a server-sent event stream
    with ``?stream=true`` or ``Accept: text/event-stream`` (``residual``,
    ``progress`` and ``end`` events, the same as ``/jobs/{id}/stream``).
``GET /api/aero/results/{job_id}``
    Drag breakdown, peak stress, safety factor and the GLB / JSON overlays
    (``cp``, ``mach``, ``cf``, ``von_mises``, ``displacement``, ...).

They share the job store of :mod:`aero_structural.api`, so every ``/jobs/{id}/...``
route (cancel, surface, export, case.zip) works on these jobs too.
"""
from __future__ import annotations

import json
import os

from fastapi import HTTPException, Request
from pydantic import Field

import aero_structural.api as core
from ..openfoam import OpenFOAMRunner

router = core.router


class RunIn(core.SetupIn):
    fsi: core.FsiIn | None = Field(
        default_factory=core.FsiIn,
        description="structural step; defaults are used when omitted, null runs the aerodynamics only")


@router.post("/run")
def run(body: RunIn):
    """CFD + FSI stress pipeline on an uploaded geometry (``geometry_id`` from ``POST /geometry``)."""
    g = core._geom(body.geometry_id)
    cond = body.spec.condition()
    settings = body.spec.case_settings()
    runner = OpenFOAMRunner()
    solver = body.engine if body.engine != "auto" else ("openfoam" if runner.available else "panel")
    if solver == "openfoam" and not runner.available:
        raise HTTPException(503, "OpenFOAM was not found on the server. Install OpenFOAM.com v2312 or later, set "
                                 "AERO_OPENFOAM_BASHRC / AERO_OPENFOAM_DOCKER, or use the panel solver.")
    fsi = body.fsi
    skipped = None
    if fsi is not None and g.shape is None:
        if "fsi" in body.model_fields_set:
            core.check_fsi(g, fsi)                       # asked for explicitly: say why it cannot run
        fsi, skipped = None, "the geometry is a triangle mesh without CAD faces: aerodynamics only"
    if fsi is not None:
        core.check_fsi(g, fsi)
    cfd_share = 0.8 if fsi is not None else 1.0

    def fn(job):
        study = core.AeroStructuralStudy(g, cond, os.path.join(core.DATA, "runs", job["id"]), runner)
        job["study"] = study
        job["runner"] = runner
        meta = study.setup(settings)

        def cb(stage, frac, msg):
            p = 0.25 * frac if stage == "mesh" else 0.25 + 0.75 * frac if stage == "solve" else 1.0
            job.update(stage=stage, message=msg, progress=cfd_share * p)
        aero = study.run_cfd(callback=cb, on_iteration=job["stream"].append, solver=solver)
        report = study.report().model_dump()
        job["exports"] = study.export_aero()
        out = {"aero": aero, "report": report, "history": study.history(),
               "spec": body.spec.model_dump(), "stress": None, "stress_skipped": skipped,
               "case": {**{k: meta[k] for k in ("domain", "layers", "reynolds", "estimated_cells", "condition")},
                        "solver": aero["solver"], "symmetry": study.half_model}}
        if fsi is not None:
            if job["state"] == "cancelled":
                raise RuntimeError("cancelled")
            out["stress"] = core.run_fsi_job(job, study, fsi, cfd_share, 1.0 - cfd_share)
            job["exports"].update({("stress_json" if k == "json" else k): v for k, v in job["stress_exports"].items()})
        out["fields"] = [k for k in job["exports"] if not k.endswith("json")]
        return out
    return core._start("cfd", fn)


@router.get("/status/{job_id}")
def job_status(job_id: str, request: Request, since: int = 0, stream: bool = False):
    """Convergence residuals and live force-coefficient history of a job."""
    if stream or "text/event-stream" in request.headers.get("accept", ""):
        return core.job_stream(job_id, since)
    j = core._job(job_id)
    recs = list(j["stream"])
    part = recs[max(since, 0):]
    names = []
    for r in part:
        for k in r.get("residuals", {}):
            if k not in names:
                names.append(k)
    return {
        "job_id": job_id, "kind": j["kind"], "state": j["state"], "stage": j["stage"],
        "progress": j["progress"], "message": j["message"], "error": j["error"],
        "iterations": len(recs), "since": max(since, 0), "next": len(recs),
        "latest": part[-1] if part else (recs[-1] if recs else None),
        "history": {
            "iter": [r.get("iter") for r in part], "time": [r.get("time") for r in part],
            "CL": [r.get("Cl") for r in part], "CD": [r.get("Cd") for r in part], "Cm": [r.get("Cm") for r in part],
            "residuals": {k: [r.get("residuals", {}).get(k) for r in part] for k in names},
        },
        "stream": f"/api/aero/status/{job_id}?stream=true",
        "results": f"/api/aero/results/{job_id}" if j["state"] == "done" else None,
    }


_OVERLAYS = {            # name in the response: (export key, fallback export key)
    "cp": ("display_cp", "cp"), "mach": ("display_mach", "mach"), "cf": ("display_cf", None),
    "cf_x": ("display_cf_x", None), "wall_shear": ("wall_shear", None), "y_plus": ("y_plus", None),
    "von_mises": ("von_mises", None), "safety_factor": ("safety_factor", None),
    "displacement": ("displacement", None), "deformed": ("deformed", None), "internal": ("internal", None),
}
_JSON = {"json": "fields.json", "display_json": "display_fields.json", "stress_json": "stress_fields.json"}


def _ranges(job) -> dict:
    """Colour ranges of the exported fields (read once from the JSON exports)."""
    if "ranges" not in job:
        out = {}
        for key in ("json", "display_json", "stress_json"):
            path = job["exports"].get(key)
            if path and os.path.exists(path):
                with open(path) as f:
                    doc = json.load(f)
                prefix = "display_" if key == "display_json" else ""
                for name, r in doc.get("ranges", {}).items():
                    out.setdefault(prefix + name, r)
        job["ranges"] = out
    return job["ranges"]


@router.get("/results/{job_id}")
def job_results(job_id: str):
    """Drag breakdown, peak stress, safety factor and field overlays of a finished job."""
    j = core._job(job_id)
    if j["state"] in ("error", "cancelled"):
        raise HTTPException(409, f"job {j['state']}: {j['error'] or ''}".strip())
    if j["state"] != "done":
        raise HTTPException(409, f"job not finished ({j['state']}, {100 * j['progress']:.0f} %); "
                                 f"poll /api/aero/status/{job_id}")
    res, ex = j["result"], j.get("exports") or {}
    base = f"/api/aero/jobs/{job_id}/export"
    ranges = _ranges(j)
    overlays = {}
    for name, (key, alt) in _OVERLAYS.items():
        use = key if key in ex else alt if alt in ex else None
        if use is None:
            continue
        item = {"glb": f"{base}/{use}.glb", **ranges.get(use, {})}
        if use.startswith("display_"):
            item["mesh"] = "display"
            if alt in ex:
                item["cfd_mesh_glb"] = f"{base}/{alt}.glb"
        overlays[name] = item
    if j["kind"] == "stress":
        data = {"json": f"{base}/fields.json"}
    else:
        data = {k.replace("_json", "") if k != "json" else "aero": f"{base}/{_JSON[k]}" for k in _JSON if k in ex}
    out = {"job_id": job_id, "kind": j["kind"], "state": j["state"], "overlays": overlays, "fields_json": data,
           "surface": f"/api/aero/jobs/{job_id}/surface"}
    aero, st = res.get("aero"), res.get("stress")
    if aero is not None:
        rep = res["report"]
        out.update(
            solver=aero["solver"], fallback=bool(aero.get("fallback")), converged=aero.get("converged"),
            coefficients={"CL": rep["CL"], "CD": rep["CD"], "Cm": rep["Cm"], "L_over_D": rep["L_over_D"],
                          "CD_pressure": rep["CD_pressure"], "CD_viscous": rep["CD_viscous"]},
            forces={"lift": rep["lift"], "drag": rep["drag"], "drag_pressure": rep["drag_pressure"],
                    "drag_viscous": rep["drag_viscous"]},
            drag_breakdown=rep, history=res.get("history"), case=res.get("case"))
    out["stress"] = None
    if st is not None:
        out["stress"] = {
            "peak_von_mises": st["peak_von_mises"], "max_von_mises": st["max_von_mises"],
            "safety_factor": st["safety_factor"], "safety_factor_min": st["safety_factor_min"],
            "governing_group": st["governing_group"], "yield_strength": st["material"]["yield_strength"],
            "max_displacement": st["max_displacement"], "max_skin_deflection": st["max_skin_deflection"],
            "tip_deflection": st["tip_deflection"], "force_conservation": st["conservation"],
            "groups": st["groups"], "structural_mass": st["structural_mass"], "backend": st["backend"],
            "summary": st,
        }
    elif res.get("stress_skipped"):
        out["stress_skipped"] = res["stress_skipped"]
    out["warnings"] = list((aero or {}).get("warnings", [])) + list((res.get("report") or {}).get("notes", [])) + \
        list((st or {}).get("warnings", []))
    return out
