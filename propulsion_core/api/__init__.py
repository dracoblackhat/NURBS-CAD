"""FastAPI router and standalone app for the engine design wizard.

The wizard's own endpoints (presets, solve, auto-balance, generate-cad) are in
``propulsion_router.py``; the lower-level cycle studio endpoints are here. Both
are served by the one ``router``.

Mount in a host app with ``app.include_router(propulsion_core.api.router)``
and ``propulsion_core.api.mount_static(app)``, or run the module on its own:
``python -m propulsion_core``.
"""
from __future__ import annotations

import math
import hashlib
import json
import os
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import cad_ocp as cad
from ..cycle import DEFAULTS, PRESETS, Architecture, _cycle, analyze, full_params
from ..design import design_point
from ..optimize import DEFAULT_BOUNDS, OBJECTIVES, optimize
from ..optimizer import auto_balance, auto_balance_engine
from ..schemas import USE_CASES, EngineSpec

STATIC = Path(__file__).parent.parent / "frontend"
router = APIRouter(prefix="/api/propulsion", tags=["propulsion"])

# name: (label, unit, min, max, step, group)
PARAM_META = {
    "alt": ("Altitude", "m", 0, 20000, 100, "flight"),
    "mach": ("Flight Mach number", "", 0, 2.5, 0.01, "flight"),
    "dtisa": ("ISA temperature offset", "K", -30, 40, 1, "flight"),
    "mdot": ("Inlet air mass flow", "kg/s", 5, 1000, 1, "size"),
    "thrust_req": ("Required net thrust", "N", 2000, 500000, 500, "size"),
    "opr": ("Overall pressure ratio", "", 8, 60, 0.5, "cycle"),
    "fpr": ("Fan pressure ratio", "", 1.2, 6, 0.02, "cycle"),
    "fpr3": ("Front fan pressure ratio (third stream)", "", 1.1, 3, 0.02, "cycle3"),
    "bpr3": ("Third-stream bypass ratio", "", 0, 1.5, 0.01, "cycle3"),
    "bpr": ("Bypass ratio BPR1", "", 0.05, 15, 0.05, "cycle_sep"),
    "vabi": ("VABI open fraction", "", 0.2, 1, 0.01, "cycle_vabi"),
    "third_stream_open": ("Third-stream flow fraction", "", 0, 1, 0.05, "mode"),
    "m16_open": ("Bypass Mach number, VABI fully open", "", 0.15, 0.6, 0.01, "cycle_vabi_adv"),
    "tt4": ("Turbine inlet temperature", "K", 1200, 2100, 10, "cycle"),
    "tt7": ("Afterburner exit temperature", "K", 1500, 2300, 10, "cycle_ab"),
    "mixer_pt_ratio": ("Mixer Pt16/Pt6", "", 0.9, 1.1, 0.005, "cycle_mix"),
    "m6": ("Mixer core Mach number", "", 0.2, 0.6, 0.01, "cycle_mix"),
    "e_f": ("Fan polytropic efficiency", "", 0.8, 0.95, 0.005, "adv"),
    "e_c": ("HPC polytropic efficiency", "", 0.8, 0.95, 0.005, "adv"),
    "e_th": ("HPT polytropic efficiency", "", 0.8, 0.95, 0.005, "adv"),
    "e_tl": ("LPT polytropic efficiency", "", 0.8, 0.95, 0.005, "adv"),
    "eta_b": ("Burner efficiency", "", 0.9, 1, 0.001, "adv"),
    "eta_m": ("Shaft mechanical efficiency", "", 0.95, 1, 0.001, "adv"),
    "pi_d": ("Inlet pressure recovery", "", 0.85, 1, 0.005, "adv"),
    "pi_b": ("Burner pressure ratio", "", 0.9, 1, 0.005, "adv"),
    "pi_duct": ("Bypass duct pressure ratio", "", 0.9, 1, 0.005, "adv"),
    "pi_duct3": ("Third-stream duct pressure ratio", "", 0.85, 1, 0.005, "adv"),
    "pi_n": ("Nozzle pressure ratio", "", 0.9, 1, 0.005, "adv"),
    "m2": ("Fan face Mach number", "", 0.4, 0.7, 0.01, "adv"),
    "htr_fan": ("Fan hub/tip ratio", "", 0.25, 0.6, 0.01, "adv"),
}


class ArchModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    streams: Literal[2, 3] = 2
    mixed: bool = True
    afterburner: bool = False
    nozzle: Literal["cd", "conv", "ejector"] = "cd"
    sizing: Literal["mdot", "thrust"] = "mdot"
    bpr_input: bool = False

    @model_validator(mode="after")
    def _consistent(self):
        self.to_arch()
        return self

    def to_arch(self) -> Architecture:
        return Architecture(**self.model_dump())


class HardwareOptions(BaseModel):
    """Stage counts (None = automatic), blisk stages and design tip speeds."""
    model_config = ConfigDict(extra="forbid")
    fan_stages: int | None = Field(None, ge=1, le=6)
    adaptive_fan_stages: int | None = Field(None, ge=1, le=4)
    hpc_stages: int | None = Field(None, ge=1, le=20)
    hpt_stages: int | None = Field(None, ge=1, le=4)
    lpt_stages: int | None = Field(None, ge=1, le=12)
    blisks: list[str] = Field(default_factory=list)
    u_tip_fan: float | None = Field(None, ge=200, le=650)
    u_tip_fan_hbpr: float | None = Field(None, ge=200, le=650)
    u_tip_hpc: float | None = Field(None, ge=200, le=650)
    work_split: dict[Literal["fan_front", "fan_rear", "hpc"], list[float]] | None = None

    def to_options(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v not in (None, [], {})}


class DesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arch: ArchModel = Field(default_factory=ArchModel)
    params: dict[str, float] = Field(default_factory=dict)
    options: HardwareOptions = Field(default_factory=HardwareOptions)

    @field_validator("params")
    @classmethod
    def _known(cls, v):
        bad = sorted(set(v) - set(DEFAULTS))
        if bad:
            raise ValueError(f"unknown parameters: {bad}")
        for k, x in v.items():
            if not np.isfinite(x):
                raise ValueError(f"{k} must be finite")
            if k in PARAM_META and not (PARAM_META[k][2] <= x <= PARAM_META[k][3]):
                raise ValueError(f"{k}={x} outside {PARAM_META[k][2]}..{PARAM_META[k][3]}")
        return v


class ConstraintModel(BaseModel):
    key: str
    lower: float | None = None
    upper: float | None = None


class OptimizeRequest(DesignRequest):
    variables: dict[str, tuple[float, float]] | list[str] | None = None
    objective: str | dict[str, float] = "tsfc"
    constraints: list[ConstraintModel] = Field(default_factory=list)
    method: Literal["SLSQP", "L-BFGS-B"] = "SLSQP"
    maxiter: int = Field(200, ge=1, le=2000)


class BalanceRequest(DesignRequest):
    objective: Literal["tsfc", "frontal_area"] = "tsfc"
    method: Literal["SLSQP", "L-BFGS-B"] = "SLSQP"
    psi_max: float = Field(0.42, gt=0.1, le=1.0)
    variables: list[str] | None = None
    allow_stage_changes: bool = True


class SpecBalanceRequest(BaseModel):
    spec: EngineSpec
    objective: Literal["tsfc", "frontal_area"] = "tsfc"
    method: Literal["SLSQP", "L-BFGS-B"] = "SLSQP"
    psi_max: float = Field(0.42, gt=0.1, le=1.0)


class SweepRequest(DesignRequest):
    variable: str
    lower: float
    upper: float
    n: int = Field(41, ge=2, le=401)
    outputs: list[str] = Field(default_factory=lambda: ["tsfc_mg", "specific_thrust", "bpr"])


class SensitivityRequest(DesignRequest):
    output: str = "tsfc"
    variables: list[str] = Field(default_factory=lambda: ["opr", "fpr", "tt4", "e_f", "e_c",
                                                          "e_th", "e_tl", "pi_b", "pi_d"])


class CadRequest(DesignRequest):
    blades: Literal["all", "faces", "none"] = "all"
    airfoil: Literal["auto", "naca65", "cda", "dca", "mca", "turbine", "naca4", "naca"] = "auto"
    fillets: bool = True


def _clean(o):
    """JSON-safe: non-finite floats become None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):                       # (also np.float64)
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


@router.get("/meta")
def meta():
    cases = {}
    for k, u in USE_CASES.items():
        spec = EngineSpec.preset(k)
        arch, p, opts = spec.to_cycle()
        cases[k] = dict(label=u["label"], note=u["note"], spec=spec.model_dump(mode="json"),
                        arch=ArchModel(**arch.__dict__).model_dump(), params=p,
                        options=HardwareOptions(**opts).model_dump(),
                        dash_fraction=spec.dash_third_stream_fraction)
    return dict(
        use_cases=cases, presets=PRESETS, defaults=DEFAULTS, bounds=DEFAULT_BOUNDS,
        objectives={k: ("min" if v > 0 else "max") for k, v in OBJECTIVES.items()},
        params={k: dict(label=v[0], unit=v[1], min=v[2], max=v[3], step=v[4], group=v[5])
                for k, v in PARAM_META.items()})


@router.post("/analyze")
def api_analyze(req: DesignRequest):
    return _clean(analyze(req.arch.to_arch(), req.params))


@router.post("/sensitivity")
def api_sensitivity(req: SensitivityRequest):
    """Exact logarithmic sensitivities d ln(output) / d ln(variable)."""
    arch = req.arch.to_arch()
    p = full_params(req.params)
    for v in req.variables:
        if v not in p:
            raise HTTPException(422, f"unknown variable {v}")
    try:
        val, grad = jax.value_and_grad(lambda q: _cycle(arch, q)[req.output])(
            {k: jnp.asarray(v) for k, v in p.items()})
    except KeyError:
        raise HTTPException(422, f"unknown output {req.output}")
    val = float(val)
    return _clean(dict(output=req.output, value=val, sensitivities={
        v: dict(gradient=float(grad[v]),
                elasticity=float(grad[v]) * p[v] / val if val else None)
        for v in req.variables}))


@router.post("/sweep")
def api_sweep(req: SweepRequest):
    arch = req.arch.to_arch()
    p = full_params(req.params)
    if req.variable not in p:
        raise HTTPException(422, f"unknown variable {req.variable}")
    base = {k: jnp.asarray(v) for k, v in p.items()}
    xs = jnp.linspace(req.lower, req.upper, req.n)
    out = jax.vmap(lambda x: _cycle(arch, {**base, req.variable: x}))(xs)
    missing = [k for k in req.outputs if k not in out]
    if missing:
        raise HTTPException(422, f"unknown outputs {missing}")
    return _clean(dict(variable=req.variable, x=np.asarray(xs).tolist(),
                       outputs={k: np.asarray(out[k]).tolist() for k in req.outputs}))


@router.post("/optimize")
def api_optimize(req: OptimizeRequest):
    try:
        res = optimize(req.arch.to_arch(), req.params, req.variables, req.objective,
                       [(c.key, c.lower, c.upper) for c in req.constraints],
                       req.method, req.maxiter)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    return _clean(res)


@router.post("/balance")
def api_balance(req: BalanceRequest):
    """Auto-balance: remove loading and VABI violations, then minimise TSFC or frontal area."""
    try:
        r = auto_balance(req.arch.to_arch(), req.params, req.options.to_options(), req.objective,
                         req.method, req.psi_max, req.variables,
                         allow_stage_changes=req.allow_stage_changes)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    r["options"] = HardwareOptions(**r["options"]).model_dump()
    return _clean(r)


@router.post("/spec/balance")
def api_spec_balance(req: SpecBalanceRequest):
    try:
        r = auto_balance_engine(req.spec, req.objective, req.method, req.psi_max)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    r["spec"] = r["spec"].model_dump(mode="json")
    r["options"] = HardwareOptions(**r["options"]).model_dump()
    return _clean(r)


@router.post("/geometry")
def api_geometry(req: DesignRequest):
    try:
        d = design_point(req.arch.to_arch(), req.params, req.options.to_options())
    except ValueError as e:
        raise HTTPException(422, str(e))
    geom = dict(d["geometry"])
    geom["warnings"] = d["warnings"]        # cycle and hardware guardrails together
    return _clean(dict(cycle=d["cycle"], **geom))


@router.post("/spec/design")
def api_spec_design(spec: EngineSpec):
    """Design from an EngineSpec: cycle, geometry, guardrail warnings, operating modes."""
    try:
        return _clean(spec.design())
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/spec/resolve")
def api_spec_resolve(spec: EngineSpec):
    """Translate an EngineSpec to the arch / params / options the other endpoints take."""
    arch, p, opts = spec.to_cycle()
    return dict(arch=ArchModel(**arch.__dict__).model_dump(), params=p,
                options=HardwareOptions(**opts).model_dump())


# ---- CAD builds are cached on disk by a hash of the request
_CACHE = Path(os.environ.get("PROPULSION_CACHE", Path(tempfile.gettempdir()) / "propulsion_core"))
_LOCK = threading.Lock()
_FILES = {"engine.step": "application/step", "engine_cem.step": "application/step",
          "engine_intake.step": "application/step", "engine_nozzle.step": "application/step",
          "engine.glb": "model/gltf-binary", "engine.stl": "model/stl",
          "engine_stl_parts.zip": "application/zip",
          "engine_aero_structural.step": "application/step", "engine_openfoam.zip": "application/zip",
          "tags.json": "application/json",
          "engine.manifest.json": "application/json", "report.json": "application/json"}
_LAZY = ("engine.stl", "engine_stl_parts.zip", "engine_aero_structural.step", "engine_openfoam.zip")


def build_cad(arch: Architecture, arch_dump: dict, params: dict, options: dict,
              blades: str = "all", airfoil: str = "naca", fillets: bool = True, extra: dict | None = None,
              catalogue: list[dict] | None = None, stacking: dict | None = None,
              section_curve: str | None = None) -> dict:
    """Build (or fetch from the cache) the B-Rep model; returns the report with file URLs.
    ``catalogue``: rows to replace by catalogue blades, each dict(entry, target, part, fit)."""
    key = hashlib.sha256(json.dumps(
        [arch_dump, full_params(params), options, blades, airfoil, fillets] + ([catalogue] if catalogue else [])
        + ([stacking, section_curve] if stacking or section_curve else []),
        sort_keys=True, default=float).encode()).hexdigest()[:20]
    d = _CACHE / key
    with _LOCK:
        if not (d / "report.json").exists():
            try:
                dp = design_point(arch, params, options)
                cyc, geom = dp["cycle"], dp["geometry"]
                cat_notes = []
                for c in catalogue or []:
                    from ..airfoils.catalogue import get as cat_get, instantiate_catalogue_stage
                    if c.get("morph") or cat_get(c["entry"]).cascade is not None:
                        from ..airfoils.selector import morph_seed
                        kw = dict(part=c.get("part"), fit=c.get("fit", "axial_chord")) if cat_get(c["entry"]).cascade is None else {}
                        r = morph_seed(c["entry"], geom, c["target"], c.get("pressure_ratio"), c.get("mass_flow"), **kw)
                    else:
                        r = instantiate_catalogue_stage(c["entry"], geom, c["target"], c.get("part"), c.get("fit", "axial_chord"))
                    geom, cat_notes = r["geometry"], cat_notes + r["warnings"]
                if stacking:
                    cat_notes = cat_notes + cad.apply_stacking(geom, stacking)
                parts = cad.build_parts(geom, blades, airfoil, fillets, section_curve=section_curve)
            except (ValueError, RuntimeError, KeyError) as e:
                raise HTTPException(422, str(e).strip("'\""))
            d.mkdir(parents=True, exist_ok=True)
            info = dict(architecture=arch_dump, cycle=_clean(cyc), summary=_clean(geom["summary"]),
                        **(extra or {}))
            cad.export_step(parts, d / "engine.step", extra=info)
            tags = cad.part_tags(parts, geom)
            cad.tag_glb(cad.export_glb(parts, d / "engine.glb"), tags)
            (d / "tags.json").write_text(json.dumps(_clean(dict(format="nurbs-cad.propulsion-tags", units="mm",
                                                                 axis="x", parts=tags)), indent=1))
            # flat labelled files for the CEM importer: whole engine (radar-facing
            # blade rows only), intake cavity, nozzle cavity
            cad.export_step_labeled(parts, d / "engine_cem.step")
            cad.export_step_labeled(parts, d / "engine_intake.step", region="intake")
            cad.export_step_labeled(parts, d / "engine_nozzle.step", region="nozzle")
            cad.save_parts(parts, d / "parts")
            checks = cad.check_parts(parts)
            (d / "report.json").write_text(json.dumps(_clean(dict(
                id=key, parts=checks, watertight=all(c["watertight"] for c in checks),
                solids=sum(c["count"] for c in checks), summary=geom["summary"],
                cycle=cyc, params=full_params(params), architecture=arch_dump, blades=blades,
                airfoil=airfoil, fillets=fillets, labels=[c["name"] for c in checks],
                stacking=stacking or {}, section_curve=section_curve or cad.SECTION_CURVE,
                mass_properties=cad.mass_properties(parts),
                options=options, warnings=list(dp["warnings"]) + cat_notes, catalogue=catalogue or [])), indent=1))
    rep = json.loads((d / "report.json").read_text())
    rep["files"] = {n: f"/api/propulsion/cad/{key}/{n}" for n in _FILES}
    return rep


@router.post("/cad")
def api_cad(req: CadRequest):
    """Build the B-Rep model; returns the watertightness report and file URLs."""
    return build_cad(req.arch.to_arch(), req.arch.model_dump(), req.params, req.options.to_options(),
                     req.blades, req.airfoil, req.fillets)


@router.get("/cad/{key}/{name}")
def api_cad_file(key: str, name: str):
    if name not in _FILES or not key.isalnum():
        raise HTTPException(404)
    d = _CACHE / key
    if not (d / "report.json").exists():
        raise HTTPException(404, "build this design first with POST /api/propulsion/cad")
    if name in _LAZY and not (d / name).exists():
        with _LOCK:
            parts = cad.load_parts(d / "parts")
            if name == "engine.stl":
                cad.export_stl(parts, d / name)
            elif name == "engine_aero_structural.step":
                cad.export_step_labeled(parts, d / name, blades="all")
            elif name == "engine_openfoam.zip":
                rep = json.loads((d / "report.json").read_text())
                res = cad.export_openfoam(parts, d / "openfoam", dict(summary=rep["summary"]))
                with zipfile.ZipFile(d / name, "w", zipfile.ZIP_DEFLATED) as z:
                    for f in sorted(res["folder"].rglob("*")):
                        if f.is_file():
                            z.write(f, f.relative_to(res["folder"]))
            else:
                files = cad.export_stl_parts(parts, d / "stl_parts")
                with zipfile.ZipFile(d / name, "w", zipfile.ZIP_DEFLATED) as z:
                    for f in files:
                        z.write(f, f.name)
    return FileResponse(d / name, media_type=_FILES[name], filename=name)


from .propulsion_router import router as wizard_router  # noqa: E402  (needs the names above)

router.include_router(wizard_router)


def mount_static(app: FastAPI, path: str = "/propulsion"):
    app.mount(path, StaticFiles(directory=STATIC, html=True), name="propulsion")


def create_app() -> FastAPI:
    app = FastAPI(title="propulsion_core", version="0.1")
    app.include_router(router)
    mount_static(app, "/")
    return app
