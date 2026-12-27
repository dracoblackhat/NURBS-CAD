"""Wizard endpoints: presets, solve, auto-balance, generate-cad.

All four take the user-facing ``EngineSpec`` (see ``schemas.py``).

GET  /api/propulsion/presets        use-case presets and field ranges
POST /api/propulsion/solve          cycle + throughflow + 2D meridional flowpath
POST /api/propulsion/auto-balance   gradient optimiser that removes violations
POST /api/propulsion/generate-cad   B-Rep build, STEP + GLB, mass properties
"""
from __future__ import annotations

import sys
import time

import numpy as np
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..optimizer import auto_balance_engine
from ..airfoils import catalogue as af_catalogue
from ..airfoils import design as af_design
from ..airfoils import generators as af_generators
from ..airfoils import selector as af_selector
from ..airfoils import sections as af_sections
from ..schemas import USE_CASES, EngineArchitecture, EngineSpec
from ..sizing import SIZING_DEFAULTS

base = sys.modules[__package__]          # shared helpers: cache, JSON cleaning, CAD build
router = APIRouter()

PSI_BALANCED, PSI_LIMIT = 0.42, 0.45
TIT_COOLED, TIT_FILM = 1300.0, 1600.0


# ------------------------------------------------------------------- presets
@router.get("/presets")
def presets():
    """Use-case presets (complete EngineSpec each) and the ranges the UI needs."""
    fields = EngineSpec.model_json_schema()["properties"]
    rng = {}
    for k, f in fields.items():
        opts = [f] + f.get("anyOf", [])
        lo = next((o[a] for o in opts for a in ("minimum", "exclusiveMinimum") if a in o), None)
        hi = next((o[a] for o in opts for a in ("maximum", "exclusiveMaximum") if a in o), None)
        if lo is not None or hi is not None:
            rng[k] = dict(min=lo, max=hi, description=f.get("description"))
    return dict(
        presets={k: dict(label=u["label"], note=u["note"],
                         spec=EngineSpec.preset(k).model_dump(mode="json")) for k, u in USE_CASES.items()},
        architectures={"LBP": "2-stream low-bypass turbofan, mixed exhaust",
                       "HBP": "2-stream high-bypass turbofan, separate exhausts",
                       "3STREAM_ADAPTIVE": "3-stream adaptive / variable cycle"},
        nozzles=["convergent", "convergent_divergent", "three_stream_ejector"],
        operating_modes=["high_efficiency_cruise", "high_thrust_dash"],
        ranges=rng,
        limits=dict(psi_balanced=PSI_BALANCED, psi_limit=PSI_LIMIT, tit_cooled_k=TIT_COOLED,
                    tit_film_k=TIT_FILM,
                    tip_speed={k: dict(alloy=v[0], limit=v[1]) for k, v in SIZING_DEFAULTS["tip_speed_limit"].items()}))


# --------------------------------------------------------------------- solve
def _level(value, warn, bad):
    return "bad" if value > bad else "warn" if value > warn else "ok"


def _badges(spec: EngineSpec, cyc: dict, geom: dict) -> list[dict]:
    """Guardrail status lights: stall margin, tip speed, TIT, VABI."""
    tf = geom["throughflow"]
    psi = {c: max(tf[c]["psi"]) for c in ("fan_front", "fan_rear", "hpc") if c in tf}
    worst = max(psi, key=psi.get)
    out = [dict(key="stall", label="Stage loading", level=_level(psi[worst], PSI_BALANCED, PSI_LIMIT),
                value=psi[worst], text=f"ψ max {psi[worst]:.2f} ({worst.replace('_', ' ')})",
                limit=PSI_LIMIT, detail=psi)]
    lim = {k: v[1] for k, v in SIZING_DEFAULTS["tip_speed_limit"].items()}
    tips = geom["summary"]["tip_speeds"]
    ratio = {k: tips[k] / lim[k] for k in tips}
    w = max(ratio, key=ratio.get)
    out.append(dict(key="tip_speed", label="Tip speed", level=_level(ratio[w], 0.97, 1.0),
                    value=tips[w], text=f"{w} {tips[w]:.0f} m/s of {lim[w]:.0f}", limit=lim[w], detail=tips))
    tit = spec.tit_k
    out.append(dict(key="tit", label="TIT", level=_level(tit, TIT_COOLED, TIT_FILM), value=tit, limit=TIT_FILM,
                    text=f"{tit:.0f} K, " + ("uncooled blades" if tit <= TIT_COOLED else
                                             "internal cooling" if tit <= TIT_FILM else "film cooling needed")))
    tb, tlim, dtp = cyc["t_blade"], spec.blade_metal_limit_k, cyc["dt_precool"]
    out.append(dict(key="blade_metal", label="Blade metal (single crystal)",
                    level="bad" if tb > tlim + 1.0 else "warn" if dtp > 0.5 else "ok", value=tb, limit=tlim,
                    text=f"{tb:.0f} K of {tlim:.0f}" + (f", LN2 pre-cooler -{dtp:.0f} K at {cyc['ln2_flow']:.1f} kg/s"
                                                        if dtp > 0.5 else ", pre-cooler idle")))
    if "vabi_backflow" in cyc:
        b, m6 = cyc["vabi_backflow"], cyc["m6"]
        level = "bad" if b >= 1.0 or cyc["vabi_choke"] >= 1.0 else "warn" if (b > 0.95 or m6 > 0.8 or m6 < 0.15) else "ok"
        out.append(dict(key="vabi", label="VABI match", level=level, value=b, limit=1.0,
                        text=f"P16/Pt5 {b:.2f}, M6 {m6:.2f}, M16 {cyc['m16']:.2f}"))
    return out


def _meridional(geom: dict, mixed: bool) -> dict:
    """2D meridional section (x, r in metres): wall contours, blade-row quads
    and one filled polygon per stream channel along the turbomachinery."""
    tf = geom["throughflow"]
    rows = geom["rows"]
    walls = [dict(name=b["name"], group=b["group"], color=b["color"],
                  loop=b["loop"] or (b["outer"] + (b["inner"][::-1] if b["inner"]
                                                   else [[b["outer"][-1][0], 0.0], [b["outer"][0][0], 0.0]])))
             for b in geom["bodies"]]
    blades = [dict(name=r["name"], component=r["component"], kind=r["kind"], blisk=bool(r.get("blisk")),
                   shroud=bool(r.get("shroud")),
                   quad=[[r["x0"], r["r_hub"][0]], [r["x0"] + r["cax"], r["r_hub"][1]],
                         [r["x0"] + r["cax"], r["r_tip"][1]], [r["x0"], r["r_tip"][0]]]) for r in rows]
    # nested channel radii at every stage face: channels[face][stream] = [hub, tip]
    faces = []
    order = [c for c in ("fan_front", "fan_rear", "hpc", "hpt", "lpt") if c in tf]
    rot = {}
    for r in rows:
        if r["kind"] == "rotor":
            comp = r["component"]
            if comp == "fan":
                comp = "fan_front" if (r["name"].startswith("adaptive") or "fan_rear" not in tf) else "fan_rear"
            rot.setdefault(comp, []).append(r)
    for comp in order:
        ch = tf[comp]["channels"]
        for i, row in enumerate(rot.get(comp, [])):
            x = row["x0"]
            face = dict(component=comp, stage=i + 1, x=x)
            for k, s in enumerate(("core", "byp2", "byp3")):
                hub, tip = ch[i][k]
                on = tip - hub > 1e-6
                face[s] = [hub, tip] if on else None
            faces.append(face)
    return dict(walls=walls, blades=blades, faces=faces, streams=_stream_regions(geom, mixed),
                extent=geom["extent"], stations=geom["stations"], nozzles=geom["nozzles"])


HUBS = ("spinner_fan_hub", "core_centerbody", "tail_cone", "exhaust_plug")
STREAM_COLORS = {"inlet": "#7f8fa6", "core": "#e0703a", "byp2": "#4da3ff", "byp3": "#5fd38d", "mixed": "#b07cd8"}
STREAM_LABELS = {"inlet": "Inlet (all streams)", "core": "Core", "byp2": "Second stream (bypass)",
                 "byp3": "Third stream", "mixed": "Mixed exhaust"}


def _stream_regions(geom: dict, mixed: bool, n: int = 180) -> dict:
    """Gas channels between the walls, as closed (x, r) polygons per stream.

    At each axial station the wall sections are stacked radially; the gaps
    between them are the channels, named by the walls on either side."""
    walls = []
    for b in geom["bodies"]:
        if b["name"] == "combustor_liner":            # stands inside the core channel
            continue
        if b["loop"]:
            walls.append((b["name"], np.asarray(b["loop"], float), None))
        else:
            o = np.asarray(b["outer"], float)
            walls.append((b["name"], o, np.asarray(b["inner"], float) if b["inner"] else None))
    ext = geom["extent"]
    x_split = min((o[0, 0] for nme, o, _ in walls if nme == "core_casing"), default=ext["x_max"])
    xs = np.linspace(ext["x_min"] + 1e-4, ext["x_max"] - 1e-4, n)
    strips: dict[str, list[list]] = {}
    last: dict[str, int] = {}
    for ix, x in enumerate(xs):
        cut = []
        for nme, o, inner in walls:
            if inner is None and o.shape[0] and (abs(o[0][0] - o[-1][0]) > 1e-8 or abs(o[0][1] - o[-1][1]) > 1e-8) and nme in HUBS:
                if o[0, 0] <= x <= o[-1, 0]:
                    cut.append((0.0, float(np.interp(x, o[:, 0], o[:, 1])), nme))
            elif inner is not None:
                if o[0, 0] <= x <= o[-1, 0]:
                    cut.append((float(np.interp(x, inner[:, 0], inner[:, 1])),
                                float(np.interp(x, o[:, 0], o[:, 1])), nme))
            else:                                       # closed loop: crossings of the line x = const
                q = np.vstack([o, o[:1]])
                a, b2 = q[:-1], q[1:]
                hit = (a[:, 0] - x) * (b2[:, 0] - x) < 0
                if hit.sum() >= 2:
                    t = (x - a[hit, 0]) / (b2[hit, 0] - a[hit, 0])
                    r = a[hit, 1] + t * (b2[hit, 1] - a[hit, 1])
                    cut.append((float(r.min()), float(r.max()), nme))
        cut.sort()
        if not cut:
            continue
        if cut[0][0] > 1e-6:                            # nothing on the axis here
            cut.insert(0, (0.0, 0.0, "axis"))
        for (_, r_in, inner_name), (r_out, _, outer_name) in zip(cut[:-1], cut[1:]):
            if r_out - r_in < 1e-5:
                continue
            if inner_name in HUBS or inner_name == "axis":
                if outer_name in ("core_casing", "vabi_splitter") or (outer_name == "nozzle_exit" and not mixed):
                    s = "core"
                else:
                    s = "inlet" if x < x_split else "mixed"
            elif inner_name in ("core_casing", "vabi_splitter") or (inner_name == "nozzle_exit" and not mixed):
                s = "byp2"
            else:
                s = "byp3"
            if last.get(s) != ix - 1:                   # a new strip of this stream starts
                strips.setdefault(s, []).append([])
            strips[s][-1].append((float(x), r_in, r_out))
            last[s] = ix
    return {s: dict(label=STREAM_LABELS[s], color=STREAM_COLORS[s],
                    polygons=[[[x, a] for x, a, _ in st] + [[x, b3] for x, _, b3 in reversed(st)]
                              for st in parts if len(st) >= 2])
            for s, parts in strips.items()}


@router.post("/solve")
def solve(spec: EngineSpec):
    """Cycle + throughflow at the design point. Typically 15 ms once the
    stage layout has been compiled (the first call for a new layout takes ~1 s)."""
    t0 = time.perf_counter()
    try:
        d = spec.design()
    except ValueError as e:
        raise HTTPException(422, str(e))
    c, g = d["cycle"], d["geometry"]
    tf = g["throughflow"]
    flow = _meridional(g, spec.architecture is not EngineArchitecture.HBP)
    names = ["0", "2", "12", "13", "3", "4", "45", "5", "6a", "7", "9", "39"]
    stations = [dict(name=n.upper(), tt=c[f"tt{n}"], pt=c[f"pt{n}"]) for n in names if f"tt{n}" in c and f"pt{n}" in c]
    turbo = {k: {q: tf[k][q] for q in ("psi", "phi", "u_mean", "u_tip", "dh", "r_hub", "r_tip", "reaction",
                                       "r", "beta1", "beta2", "alpha1", "alpha2")}
             for k in ("fan_front", "fan_rear", "hpc", "hpt", "lpt") if k in tf}
    return base._clean(dict(
        spec=d["spec"],
        performance={k: c[k] for k in (
            "thrust", "tsfc", "tsfc_mg", "tsfc_lb", "specific_thrust", "fuel_flow", "mdot", "mdot_core",
            "mdot_byp2", "mdot_byp3", "bpr", "bpr3", "bpr_total", "eta_thermal", "eta_propulsive",
            "eta_overall", "fan_diameter") if k in c},
        stations=stations, cycle={k: v for k, v in c.items() if k != "warnings"},
        rpm=dict(lp=tf["rpm_lp"], hp=tf["rpm_hp"]),
        radii=flow["faces"], turbomachinery=turbo,
        stages=g["stages"], layout=dict(zip(("three_stream", "fan_front", "fan_rear", "hpc", "hpt", "lpt"), g["layout"])),
        summary=g["summary"], frontal_area=tf["frontal_area"],
        flowpath=flow, geometry=dict(bodies=g["bodies"], rows=g["rows"], extent=g["extent"]),
        airfoils=dict(rows=g["airfoils"]["rows"], warnings=g["airfoils"]["warnings"],
                      sections={r["name"]: r["sections"] for r in g["rows"]}),
        warnings=d["warnings"], badges=_badges(spec, c, g), modes=d.get("modes"),
        solve_ms=(time.perf_counter() - t0) * 1e3))


# -------------------------------------------------------------- auto-balance
class AutoBalanceRequest(BaseModel):
    spec: EngineSpec
    objective: Literal["tsfc", "frontal_area"] = "tsfc"
    method: Literal["SLSQP", "L-BFGS-B"] = "SLSQP"
    psi_max: float = Field(PSI_BALANCED, gt=0.1, le=1.0)
    tit_max_k: float | None = Field(None, ge=1200, le=2100, description="cap TIT (thermal limit); TIT becomes a variable")
    t3_max_k: float | None = Field(None, ge=600, le=1100, description="cap compressor delivery temperature; OPR becomes a variable")
    allow_stage_changes: bool = True


@router.post("/auto-balance")
def auto_balance(req: AutoBalanceRequest):
    """Fix stage-loading (surge/stall), VABI pressure-match and, when limits are
    given, thermal violations, then minimise TSFC or frontal area at the target thrust."""
    try:
        r = auto_balance_engine(req.spec, req.objective, req.method, req.psi_max,
                                allow_stage_changes=req.allow_stage_changes,
                                limits=dict(tt4=req.tit_max_k, tt3=req.t3_max_k))
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    r["spec"] = r["spec"].model_dump(mode="json")
    r.pop("options", None)
    return base._clean(r)


# -------------------------------------------------------------- generate-cad
class CatalogueUse(BaseModel):
    entry: str = Field(..., description="catalogue id, e.g. nasa_stage_37")
    target: str = Field(..., description="stage (fan_1, hpc_2, adaptive_fan_1) or row name (fan_rotor_1)")
    part: Literal["rotor", "stator", "stage"] | None = None
    fit: Literal["axial_chord", "aspect_ratio"] = "axial_chord"
    morph: bool = Field(False, description="morph camber, stagger and t/c onto the target (always on for turbine cascades)")
    pressure_ratio: float | None = Field(None, gt=1.0, le=6.0, description="target; default the engine's")
    mass_flow: float | None = Field(None, gt=0.0, description="target [kg/s]; default the engine's")


class GenerateCadRequest(BaseModel):
    spec: EngineSpec
    blades: Literal["all", "faces", "none"] = "all"
    airfoil: Literal["auto", "naca65", "cda", "dca", "mca", "turbine", "naca4", "naca"] = "auto"
    fillets: bool = True
    catalogue: list[CatalogueUse] = Field(default_factory=list, description="catalogue blades to put in place of engine rows")
    stacking: dict[str, dict[str, float]] = Field(
        default_factory=dict, description="sweep [deg], lean [deg], bow [span fraction] per row name, "
                                          "<component>_rotor/_stator, component, rotor/stator or *")
    section_curve: Literal["interpolate", "points_to_bspline"] = "interpolate"


@router.post("/generate-cad")
def generate_cad(req: GenerateCadRequest):
    """Build the B-Rep assembly, save tagged STEP + GLB, return URLs and mass properties."""
    arch, p, opts = req.spec.to_cycle()
    rep = base.build_cad(arch, base.ArchModel(**arch.__dict__).model_dump(), p, opts,
                         req.blades, req.airfoil, req.fillets,
                         extra=dict(spec=req.spec.model_dump(mode="json")),
                         catalogue=[c.model_dump() for c in req.catalogue] or None,
                         stacking=req.stacking or None,
                         section_curve=None if req.section_curve == "interpolate" else req.section_curve)
    f = rep["files"]
    return dict(id=rep["id"], watertight=rep["watertight"], solids=rep["solids"], parts=rep["parts"],
                labels=rep["labels"], mass_properties=rep["mass_properties"], warnings=rep["warnings"],
                step_url=f["engine.step"], cem_step_url=f["engine_cem.step"], glb_url=f["engine.glb"],
                manifest_url=f["engine.manifest.json"], files=f)


# ------------------------------------------- catalogue + live section preview
@router.get("/catalogue")
def catalogue_all():
    """Everything the blade wizard can pick from: the NASA rotors and stages,
    VKI LS89, T106 and E3 presets, and the section generator families."""
    from dataclasses import asdict
    entries = af_catalogue.list_entries()
    for e in entries:
        full = af_catalogue.get(e["id"])
        e["design"] = {k: dict(value=v.value, unit=v.unit, checked=v.checked) for k, v in full.design.items()}
        if full.flowpath is not None:
            e["flowpath"] = full.flowpath.model_dump()
        if full.cascade is not None:
            e["cascade"] = dict(pitch_to_chord=full.cascade.pitch_to_chord, exit_mach_design=full.cascade.exit_mach_design,
                                coordinates=full.cascade.coordinates.provenance)
    gens = [dict(id=k, name=c.__name__, fields=c()._asdict(), doc=(c.__doc__ or "").strip().split("\n\n")[0])
            for k, c in af_generators.GENERATORS.items()]
    return base._clean(dict(entries=entries, groups=af_catalogue.groups(), generators=gens,
                            families=[dict(id=f, label=af_sections.LABELS[f]) for f in af_sections.FAMILIES],
                            rules=asdict(af_design.RULES), seed_hints=af_selector.SEED_HINTS,
                            count=len(entries)))


class PreviewRequest(BaseModel):
    """Either flow conditions (the auto-designer picks and sizes the section) or
    explicit generator ``params``; both may be given (params override)."""
    family: Literal["auto", "naca65", "cda", "dca", "mca", "turbine"] = "auto"
    flow_in: float | None = Field(None, ge=-80, le=80, description="inlet flow angle [deg], positive against rotation")
    flow_out: float | None = Field(None, ge=-80, le=80)
    mach: float = Field(0.7, ge=0.05, le=2.5, description="inlet Mach number seen by the blade")
    solidity: float = Field(1.2, gt=0.2, le=4)
    span: float = Field(0.5, ge=0, le=1)
    turbine: bool = False
    rotor: bool = True
    chord: float = Field(1.0, gt=0)
    params: dict[str, float | list[float] | None] = Field(default_factory=dict)
    n: int = Field(121, ge=41, le=401)


def _camber_thickness(up: np.ndarray, lo: np.ndarray):
    """Camber line and thickness from the two sides: for every upper point the
    nearest lower point; the mid point is on the camber line, the gap is the thickness."""
    d = np.linalg.norm(up[:, None, :] - lo[None, :, :], axis=2)
    j = d.argmin(1)
    cam = 0.5 * (up + lo[j])
    t = d[np.arange(len(up)), j]
    chord_vec = up[-1] - up[0]
    c = float(np.linalg.norm(chord_vec))
    xc = (cam - up[0]) @ chord_vec / c ** 2
    order = np.argsort(xc)
    return cam[order], xc[order], t[order], c


_COORD_JIT: dict = {}


def _fast_coordinates(family: str, g, n: int):
    """Generator coordinates through a per-family jitted function (milliseconds once compiled)."""
    import jax
    import jax.numpy as jnp
    key = (family, n, None if family != "cda" else (len(g.suction), g.stagger is None))
    if key not in _COORD_JIT:
        _COORD_JIT[key] = jax.jit(lambda q: q.coordinates(n))
    q = g._replace(**{f: jnp.asarray(getattr(g, f), float) for f in g._fields if getattr(g, f) is not None})
    up, lo = (np.array(a) for a in _COORD_JIT[key](q))
    lo[0], lo[-1] = up[0], up[-1]          # a compiled graph may round the shared tail point twice (1e-20)
    return up, lo


@router.post("/preview-airfoil")
def preview_airfoil(req: PreviewRequest):
    """2D section for live plotting: closed upper/lower coordinates, camber line,
    thickness distribution and the Mach / loading data behind the choice."""
    meta: dict = dict(mach=req.mach, solidity=req.solidity, span=req.span, turbine=req.turbine, rotor=req.rotor)
    try:
        if req.flow_in is not None and req.flow_out is not None:
            fam = None if req.family == "auto" else req.family
            turbine = req.turbine or fam == "turbine"
            sec = af_design.section_for(req.flow_in, req.flow_out, req.mach, req.solidity, req.span, turbine,
                                        req.rotor, fam)
            g = af_generators.from_section(sec, req.chord, req.chord / req.solidity)
            meta.update({k: sec[k] for k in ("flow_in", "flow_out", "turning", "incidence", "deviation", "metal_in",
                                              "metal_out", "camber", "stagger", "tc", "diffusion_factor", "de_haller",
                                              "zweifel") if k in sec})
            meta["selected_by"] = "mach_and_loading" if fam is None else "user"
            meta["limits"] = dict(diffusion_factor=af_selector.GUARD.df_limit, subsonic_max=af_design.RULES.cda_max,
                                  dca_max=af_design.RULES.dca_max)
            if "diffusion_factor" in sec:
                meta["diffusion_ok"] = bool(sec["diffusion_factor"] <= af_selector.GUARD.df_limit)
            family = sec["family"]
        else:
            if req.family == "auto":
                raise KeyError("family 'auto' needs flow_in and flow_out; or name a family and give its params")
            family = req.family
            g = af_generators.GENERATORS[family]()
            if family not in ("turbine",) and "chord" not in req.params:
                g = g._replace(chord=req.chord)
            meta["selected_by"] = "user"
        bad = set(req.params) - set(type(g)._fields)
        if bad:
            raise KeyError(f"{family} has no parameter {sorted(bad)}; it takes {list(type(g)._fields)}")
        g = g._replace(**req.params)
        if family == "cda":
            g = g._replace(suction=np.asarray(g.suction, float), pressure=np.asarray(g.pressure, float))
        up, lo = _fast_coordinates(family, g, req.n)
        props = {k: (v if isinstance(v, str) else np.asarray(v).tolist()) for k, v in g.info().items()}
    except (KeyError, TypeError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    if not (np.isfinite(up).all() and np.isfinite(lo).all()):
        raise HTTPException(422, "these parameters do not give a valid section")
    cam, xc, t, chord = _camber_thickness(up, lo)
    loop = np.r_[up, lo[-2:0:-1]]
    props.update(max_thickness=float(t.max()), tc=float(t.max() / float(props["chord"])),
                 area=float(0.5 * abs(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]))))
    return base._clean(dict(
        family=family, generator=type(g).__name__, parameters=g.to_dict(), upper=up, lower=lo,
        outline=np.asarray(af_generators.outline(up, lo)), closed=True, camber_line=cam,
        thickness=dict(x_over_c=xc, t_over_c=t / chord, max=float(t.max() / chord), at=float(xc[int(t.argmax())])),
        properties=props, metadata=meta))


# ------------------------------------------------------------------ airfoils
@router.get("/airfoils/families")
def airfoil_families():
    """Section families, their shape parameters and the auto-selection rules."""
    from dataclasses import asdict
    return dict(families=[dict(id=f, label=af_sections.LABELS[f], params=af_sections.DEFAULT_PARAMS[f])
                          for f in af_sections.FAMILIES],
                rules=asdict(af_design.RULES))


class SectionRequest(BaseModel):
    family: Literal["naca65", "cda", "dca", "mca", "turbine", "naca4"] = "dca"
    camber: float = Field(20.0, ge=-125, le=125, description="camber-line turning [deg], signed")
    tc: float = Field(0.06, gt=0.01, le=0.35)
    chord: float = Field(1.0, gt=0)
    stagger: float = Field(0.0, ge=-80, le=80)
    params: dict[str, float] = Field(default_factory=dict)
    n: int = Field(41, ge=11, le=201)


@router.post("/airfoils/section")
def airfoil_section(req: SectionRequest):
    """Coordinates and properties of one parametric section."""
    bad = set(req.params) - set(af_sections.DEFAULT_PARAMS[req.family])
    if bad:
        raise HTTPException(422, f"{req.family} has no parameter {sorted(bad)}; it takes {sorted(af_sections.DEFAULT_PARAMS[req.family])}")
    xy = af_sections.coordinates(req.family, req.camber, req.tc, req.chord, req.stagger, req.params, req.n)
    xc, yc, _ = af_sections.camber_line(req.family, req.camber, req.params, 61)
    return base._clean(dict(family=req.family, coordinates=xy, camber_line=np.c_[xc, yc],
                            properties=af_sections.properties(req.family, req.camber, req.tc, req.params)))


class BladingRequest(BaseModel):
    spec: EngineSpec
    mode: Literal["auto", "catalogue"] = "auto"
    seeds: list[CatalogueUse] = Field(default_factory=list, description="catalogue mode: baseline per row or stage")
    family: Literal["naca65", "cda", "dca", "mca"] | None = Field(None, description="force one compressor family")
    generators: bool = Field(False, description="include the generator parameters of every section")


@router.post("/design-blading")
def design_blading(req: BladingRequest):
    """Physics-driven blade selection for the whole engine, with guardrails.

    auto: families from the spanwise relative Mach number and loading.
    catalogue: the seeded rows are morphed (JAX + SLSQP) onto their pressure
    ratio and mass flow; the rest as in auto mode."""
    try:
        d = req.spec.design()
        seeds = []
        for sd in req.seeds:
            q = sd.model_dump(exclude_none=True)
            q.pop("morph", None)
            if af_catalogue.get(q["entry"]).cascade is not None:
                q.pop("part", None), q.pop("fit", None)
            seeds.append(q)
        out = af_selector.design_engine_blading(d["geometry"], req.mode, seeds or None, req.family)
    except KeyError as e:
        raise HTTPException(422, str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(422, str(e))
    rows = out["rows"] if req.generators else [{k: v for k, v in r.items() if k != "generators"} for r in out["rows"]]
    return base._clean(dict(mode=out["mode"], rows=rows, seeds=out["seeds"], warnings=out["warnings"],
                            rules=out["rules"], guardrails=out["guardrails"], seed_hints=af_selector.SEED_HINTS))


class GenerateRequest(BaseModel):
    family: Literal["naca65", "cda", "dca", "mca", "turbine"] = "dca"
    params: dict[str, float | list[float] | None] = Field(default_factory=dict,
                                                           description="generator fields; see /airfoils/generators")
    flow: dict[str, float] | None = Field(None, description="beta1, beta2, solidity, tc: size the blade angles "
                                                            "with Lieblein's rules (naca65, cda, dca)")
    n: int = Field(121, ge=41, le=401)


@router.get("/airfoils/generators")
def airfoil_generators():
    """Differentiable section generators: fields and defaults."""
    return base._clean(dict(generators=[dict(id=k, fields=c()._asdict() if k != "cda" else dict(c()._asdict(), stagger=None),
                                             doc=(c.__doc__ or "").strip().split("\n\n")[0])
                                        for k, c in af_generators.GENERATORS.items()]))


@router.post("/airfoils/generate")
def airfoil_generate(req: GenerateRequest):
    """Closed upper/lower coordinates of one section from the JAX generators."""
    cls = af_generators.GENERATORS[req.family]
    try:
        if req.flow is not None:
            if not hasattr(cls, "from_flow"):
                raise KeyError(f"{req.family} has no flow-angle sizing; give its fields in params")
            g = cls.from_flow(**req.flow)
            g = g._replace(**{k: v for k, v in req.params.items() if k in cls._fields})
            bad = set(req.params) - set(cls._fields)
            if bad:
                raise KeyError(f"{req.family} has no parameter {sorted(bad)}; it takes {list(cls._fields)}")
        else:
            g = af_generators.generate(req.family, **req.params)
        if req.family == "cda":
            g = g._replace(suction=np.asarray(g.suction, float), pressure=np.asarray(g.pressure, float))
        up, lo = g.coordinates(req.n)
        props = g.properties(req.n)
    except (KeyError, TypeError) as e:
        raise HTTPException(422, str(e).strip("'\""))
    if not (np.isfinite(np.asarray(up)).all() and np.isfinite(np.asarray(lo)).all()):
        raise HTTPException(422, "these parameters do not give a valid section")
    return base._clean(dict(family=req.family, parameters=g.to_dict(), upper=np.asarray(up), lower=np.asarray(lo),
                            closed=True, properties=props))


class SelectRequest(BaseModel):
    flow_in: float = Field(..., ge=-80, le=80, description="inlet flow angle [deg], positive against rotation")
    flow_out: float = Field(..., ge=-80, le=80)
    mach: float = Field(..., ge=0.05, le=2.5, description="inlet Mach number seen by the blade")
    solidity: float = Field(1.2, gt=0.2, le=4)
    span: float = Field(0.5, ge=0, le=1)
    turbine: bool = False
    rotor: bool = True
    family: Literal["naca65", "cda", "dca", "mca", "turbine", "naca4"] | None = None


@router.post("/airfoils/select")
def airfoil_select(req: SelectRequest):
    """Auto-design one section from flow angles, Mach number and solidity."""
    s = af_design.section_for(req.flow_in, req.flow_out, req.mach, req.solidity, req.span,
                              req.turbine, req.rotor, req.family)
    s["coordinates"] = af_sections.coordinates(s["family"], s["camber"], s["tc"], 1.0, s["stagger"], s["params"])
    return base._clean(s)


@router.get("/airfoils/catalogue")
def airfoil_catalogue():
    return dict(entries=af_catalogue.list_entries())


@router.get("/airfoils/catalogue/{entry_id}")
def airfoil_catalogue_entry(entry_id: str, reconstruct: bool = True):
    """Design data, benchmarks and references; with a parametric reconstruction where one is defined."""
    try:
        e = af_catalogue.get(entry_id)
    except KeyError as ex:
        raise HTTPException(404, str(ex).strip("'\""))
    out = af_catalogue.to_dict(e)
    out.pop("recipe")
    out["reconstruction"] = af_catalogue.reconstruct(entry_id) if (reconstruct and e.recipe) else None
    tables = {}
    for row in e.rows:
        t = af_catalogue.blade_table(entry_id, row)
        st = af_catalogue.table_stations(entry_id, row)
        tab = dict(provenance=t.provenance, source=t.source, table=t.table, blades=t.blades, quality_note=t.quality_note,
                   notes=t.notes, corrections=t.corrections, check=af_catalogue.check_table(entry_id, row),
                   filled=st["filled"], derived=st["derived"],
                   stations={k: st[k] for k in ("span", "r_in", "r_out", "r_over_rtip", "chord", "stagger", "kappa_in",
                                                 "kappa_tc", "kappa_out", "camber", "tc", "le_radius", "te_radius", "solidity")},
                   design_elements=t.design_elements, sections=None)
        if reconstruct and len(t.stations) >= 3:
            tab["sections"] = af_catalogue.table_sections(entry_id, row, [0.0, 0.25, 0.5, 0.75, 1.0])["sections"]
        tables[row] = tab
    out["rows"] = tables
    out["profile"] = af_catalogue.cascade_profile(entry_id) if (e.cascade and reconstruct) else None
    return base._clean(out)


class InstantiateRequest(BaseModel):
    spec: EngineSpec
    target: str = Field(..., description="stage (fan_1, hpc_2, adaptive_fan_1) or row name (fan_rotor_1)")
    part: Literal["rotor", "stator", "stage"] | None = None
    fit: Literal["axial_chord", "aspect_ratio"] = "axial_chord"


@router.post("/airfoils/catalogue/{entry_id}/instantiate")
def airfoil_catalogue_instantiate(entry_id: str, req: InstantiateRequest):
    """Scale a catalogue rotor, stator or stage into the engine's annulus; returns the new rows,
    the similarity report and warnings. Pass the same choice to /generate-cad as ``catalogue``."""
    try:
        g = req.spec.design()["geometry"]
        r = af_catalogue.instantiate_catalogue_stage(entry_id, g, req.target, req.part, req.fit)
    except KeyError as ex:
        raise HTTPException(404, str(ex).strip("'\""))
    except ValueError as ex:
        raise HTTPException(422, str(ex))
    rows = {k: {f: v[f] for f in ("name", "count", "cax", "chord", "x0", "r_hub", "r_tip", "sections")} for k, v in r["rows"].items()}
    return base._clean(dict(entry=entry_id, part=r["part"], fit=r["fit"], rows=rows, similarity=r["similarity"], warnings=r["warnings"],
                            use=dict(entry=entry_id, target=req.target, part=r["part"], fit=r["fit"])))


@router.get("/airfoils/surrogate/{entry_id}")
def airfoil_surrogate(entry_id: str):
    """Schema of the external CFD data set an entry can be scored against, and the 1D estimate at design."""
    try:
        return base._clean(dict(schema=af_catalogue.surrogate_schema(entry_id), meanline_design=af_catalogue.meanline_rotor(entry_id)))
    except KeyError as ex:
        raise HTTPException(404, str(ex).strip("'\""))
    except ValueError as ex:
        raise HTTPException(404, str(ex))
