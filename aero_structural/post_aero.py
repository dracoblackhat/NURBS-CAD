"""Drag breakdown and aerodynamic post-processing.

* :func:`aero_report` turns a solved case into an :class:`AeroReport`: lift and drag
  (N and coefficients), L/D, pitching moment, the split of drag into pressure
  (form + lift-induced + wave) and viscous skin friction, and the same per
  component (fuselage, wing, taileron, ...).
* :func:`display_fields` / :func:`export_contours` map the wall fields onto the CAD
  display mesh (the tessellation the Three.js viewport already shows) as
  per-vertex ``cp``, local ``mach``, skin-friction coefficient ``cf`` and its
  streamwise component ``cf_x`` (negative where the wall flow is reversed), and
  write them as vertex-coloured GLB plus raw JSON.

Two independent sources are used and compared:

``forceCoeffs`` / ``forces`` function objects
    the solver's own integration, averaged over the last iterations: the totals.
sampled wall fields ``p`` and ``wallShearStress``
    integrated here face by face: the pressure / viscous split per component and a
    closure check against the totals (``AeroReport.closure``).

Pressure drag cannot be separated further into form, induced and wave drag from
wall data alone, so it is reported as one number; ``wave_drag_onset`` says whether
supersonic flow is present on the surface at all.
"""
from __future__ import annotations

import json
import os

import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial import cKDTree

from . import export
from .geometry import Geometry

MIRROR = np.array([1.0, -1.0, 1.0])


class ComponentDrag(BaseModel):
    """Forces on one tagged component; coefficients on the vehicle reference area."""
    name: str
    wetted_area: float = Field(description="m^2 of CFD wall assigned to the component (full vehicle)")
    drag: float = Field(description="N")
    drag_pressure: float
    drag_viscous: float
    lift: float
    CD: float
    CD_pressure: float
    CD_viscous: float
    CL: float
    drag_share: float = Field(description="fraction of the total drag")
    mean_cf: float = Field(description="area-mean skin-friction coefficient")


class AeroReport(BaseModel):
    source: str = Field(description="'openfoam' or 'panel'")
    solver: str
    mach: float
    alpha: float
    beta: float
    q: float = Field(description="free-stream dynamic pressure, Pa")
    S_ref: float
    c_ref: float
    b_ref: float | None = None
    lift: float = Field(description="L, N")
    drag: float = Field(description="D, N")
    side_force: float
    CL: float
    CD: float
    CS: float
    L_over_D: float | None
    Cm: float = Field(description="pitching moment coefficient about the reference point, on c_ref")
    Cm_roll: float | None = None
    Cm_yaw: float | None = None
    drag_pressure: float = Field(description="pressure drag (form + induced + wave), N")
    drag_viscous: float = Field(description="skin-friction drag, N")
    CD_pressure: float
    CD_viscous: float
    components: list[ComponentDrag] = []
    component_source: str | None = Field(None, description="'wall_fields' or 'force_objects'")
    closure: dict = Field(default_factory=dict, description="wall-field integration relative to the force objects")
    cp_min: float | None = None
    cp_max: float | None = None
    mach_max: float | None = Field(None, description="largest local (isentropic) surface Mach number")
    critical_cp: float | None = Field(None, description="Cp at which the local flow is sonic")
    supersonic_area_fraction: float | None = None
    wave_drag_onset: bool | None = Field(None, description="supersonic flow on the surface: pressure drag contains wave drag")
    converged: bool | None = None
    notes: list[str] = []

    def table(self) -> str:
        """Plain-text breakdown."""
        ld = "-" if self.L_over_D is None else f"{self.L_over_D:.2f}"
        rows = [f"M {self.mach:.3f}  alpha {self.alpha:.2f} deg  q {self.q:.1f} Pa  S_ref {self.S_ref:.4f} m^2",
                f"L {self.lift:10.2f} N   CL {self.CL:8.5f}",
                f"D {self.drag:10.2f} N   CD {self.CD:8.5f}   L/D {ld}   Cm {self.Cm:.5f}",
                f"  pressure {self.drag_pressure:10.2f} N   CD,p {self.CD_pressure:8.5f}",
                f"  viscous  {self.drag_viscous:10.2f} N   CD,v {self.CD_viscous:8.5f}"]
        if self.components:
            rows.append(f"{'component':<18}{'CD':>10}{'CD,p':>10}{'CD,v':>10}{'D, N':>10}{'share':>8}")
            for c in self.components:
                rows.append(f"{c.name:<18}{c.CD:>10.5f}{c.CD_pressure:>10.5f}{c.CD_viscous:>10.5f}{c.drag:>10.2f}"
                            f"{100 * c.drag_share:>7.1f}%")
        return "\n".join(rows)


# ---------------------------------------------------------------------------------------------
# axes and wall-field integration
# ---------------------------------------------------------------------------------------------
def wind_axes(u_inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit drag, lift and side directions in the body frame (x aft, y starboard, z up)."""
    d = np.asarray(u_inf, float)
    d = d / np.linalg.norm(d)
    lift = np.cross(np.cross(d, [0.0, 0.0, 1.0]), d)
    lift /= max(np.linalg.norm(lift), 1e-300)
    return d, lift, np.cross(lift, d)


def _samples(geom: Geometry):
    """Points spread over every display triangle (centroid, near-corners, edge mid-points) and their patch."""
    v = geom.vertices[geom.triangles]
    c = v.mean(1)
    pts = [c]
    for k in range(3):
        pts.append(0.7 * v[:, k] + 0.3 * c)
        pts.append(0.5 * (v[:, k] + v[:, (k + 1) % 3]))
    patch = geom.tri_patch if geom.tri_patch is not None and len(geom.patch_names) else np.zeros(len(v), int)
    return np.vstack(pts), np.tile(np.asarray(patch), 7)


def assign_components(surf: dict, geom: Geometry) -> np.ndarray:
    """Patch index of ``geom`` for every CFD wall face (nearest point of the display surface)."""
    pts, patch = _samples(geom)
    cen = surf["centres"]
    tree = cKDTree(pts)
    d1, i1 = tree.query(cen)
    d2, i2 = tree.query(cen * MIRROR)        # half models may sit on either side
    return np.where(d1 <= d2, patch[i1], patch[i2])


def wall_forces(surf: dict, u_inf, q: float, component=None, names=None, symmetry: bool = False,
                cofr=(0.0, 0.0, 0.0)) -> dict:
    """Integrate wall pressure and shear.  Returns totals and, with ``component`` (index per face) and
    ``names``, the per-component split.  Forces are for the full vehicle when ``symmetry`` is set."""
    d, lift, side = wind_axes(u_inf)
    mult = 2.0 if symmetry else 1.0
    fp = surf["p"][:, None] * surf["area_vectors"] * mult
    fv = surf["tau"] * surf["areas"][:, None] * mult
    area = surf["areas"] * mult
    cf = np.linalg.norm(surf["tau"], axis=1) / q
    r = surf["centres"] - np.asarray(cofr, float)
    mom = np.cross(r, fp + fv).sum(0)
    if symmetry:
        mom[0] = mom[2] = 0.0

    def block(sel):
        p, v = fp[sel].sum(0), fv[sel].sum(0)
        if symmetry:
            p[1] = v[1] = 0.0
        a = float(area[sel].sum())
        return {"wetted_area": a, "drag_pressure": float(p @ d), "drag_viscous": float(v @ d),
                "drag": float((p + v) @ d), "lift": float((p + v) @ lift), "side": float((p + v) @ side),
                "mean_cf": float((cf[sel] * area[sel]).sum() / a) if a > 0 else 0.0}
    out = {"total": block(slice(None)), "moment": mom.tolist(), "components": {}}
    if component is not None:
        for i, n in enumerate(names):
            sel = component == i
            if sel.any():
                out["components"][n] = block(sel)
    return out


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------
def build_report(summary: dict, surf: dict | None, condition: dict, reference: dict, geometry: Geometry | None = None,
                 symmetry: bool = False, source: str = "openfoam") -> AeroReport:
    """Assemble the report from a coefficient summary (``openfoam.post.summarise`` layout) and wall fields."""
    q, mach = float(condition["q"]), float(condition["mach"])
    s_ref, c_ref = float(reference["area"]), float(reference["length"])
    qs = q * s_ref
    notes = []
    cd, cl = float(summary["Cd"]), float(summary.get("Cl", 0.0))
    cdp, cdv = summary.get("Cd_pressure"), summary.get("Cd_viscous")
    comps, comp_source, closure = {}, None, {}
    wf = None
    if surf is not None:
        multi = geometry is not None and len(geometry.patch_names) > 1
        comp = assign_components(surf, geometry) if multi else None
        wf = wall_forces(surf, condition["u_inf"], q, comp, geometry.patch_names if multi else None, symmetry,
                         reference.get("cofr", (0.0, 0.0, 0.0)))
        tot = wf["total"]
        if cdp is None:                       # no forces object: the wall fields are the only split there is
            cdp, cdv = tot["drag_pressure"] / qs, tot["drag_viscous"] / qs
        scale = max(abs(cd) * qs, 1e-12)
        closure = {"drag": (tot["drag"] - cd * qs) / scale,
                   "drag_pressure": (tot["drag_pressure"] - cdp * qs) / scale,
                   "drag_viscous": (tot["drag_viscous"] - cdv * qs) / scale,
                   "lift": (tot["lift"] - cl * qs) / max(abs(cl) * qs, scale)}
        extra = summary.get("form_drag_allowance")
        if extra:
            closure["note"] = "the fallback adds a handbook form-drag allowance that is not in the wall fields"
        elif abs(closure["drag"]) > 0.03:
            notes.append(f"Wall-field integration differs from the force object by {100 * closure['drag']:.1f} % of drag; "
                         "the run is probably not converged or the surface sample is from another iteration.")
        if wf["components"]:
            comps, comp_source = wf["components"], "wall_fields"
    if summary.get("patches"):
        # the solver's per-patch force objects know the exact patch of every face: they give the forces,
        # the wall fields (when assigned) add wetted area and mean cf and serve as a check
        worst = 0.0
        merged = {}
        for n, p in summary["patches"].items():
            w = comps.get(n, {})
            if w:
                worst = max(worst, abs(w["drag"] - p["drag"]) / max(abs(cd) * qs, 1e-12))
            merged[n] = {"wetted_area": w.get("wetted_area", float("nan")), "drag": p["drag"],
                         "drag_pressure": p["drag_pressure"], "drag_viscous": p["drag_viscous"],
                         "lift": p.get("lift", 0.0), "mean_cf": w.get("mean_cf", float("nan"))}
        if comps:
            closure["component_drag_max"] = worst
        comps, comp_source = merged, "force_objects"
    if cdp is None:
        raise ValueError("no pressure / viscous split: the case has neither a forces object nor a sampled surface")
    drag = cd * qs
    clist = []
    for n, c in comps.items():
        area = c["wetted_area"]
        if geometry is not None and not np.isfinite(area):
            area = geometry.patch_areas().get(n, 0.0)
        clist.append(ComponentDrag(
            name=n, wetted_area=float(np.nan_to_num(area)), drag=c["drag"], drag_pressure=c["drag_pressure"],
            drag_viscous=c["drag_viscous"], lift=c["lift"], CD=c["drag"] / qs, CD_pressure=c["drag_pressure"] / qs,
            CD_viscous=c["drag_viscous"] / qs, CL=c["lift"] / qs, drag_share=c["drag"] / drag if drag else 0.0,
            mean_cf=float(np.nan_to_num(c["mean_cf"]))))
    rep = dict(source=source, solver=summary.get("solver", source), mach=mach, alpha=float(condition.get("alpha", 0.0)),
               beta=float(condition.get("beta", 0.0)), q=q, S_ref=s_ref, c_ref=c_ref, b_ref=reference.get("span"),
               lift=cl * qs, drag=drag, side_force=float(summary.get("Cs", 0.0)) * qs, CL=cl, CD=cd,
               CS=float(summary.get("Cs", 0.0)), L_over_D=cl / cd if abs(cd) > 1e-12 else None,
               Cm=float(summary.get("CmPitch", 0.0)), Cm_roll=summary.get("CmRoll"), Cm_yaw=summary.get("CmYaw"),
               drag_pressure=cdp * qs, drag_viscous=cdv * qs, CD_pressure=cdp, CD_viscous=cdv, components=clist,
               component_source=comp_source, closure=closure, converged=summary.get("converged"))
    if surf is not None:
        local = export.isentropic_mach(surf["cp"], mach)
        rep.update(cp_min=float(surf["cp"].min()), cp_max=float(surf["cp"].max()), mach_max=float(local.max()))
        if mach > 0.05:
            g = 1.4
            rep["critical_cp"] = float(2.0 / (g * mach ** 2) * (((2 + (g - 1) * mach ** 2) / (g + 1)) ** (g / (g - 1)) - 1))
            frac = float(surf["areas"][local > 1.0].sum() / surf["areas"].sum())
            rep["supersonic_area_fraction"] = frac
            rep["wave_drag_onset"] = bool(mach >= 1.0 or frac > 0.002)
            if rep["wave_drag_onset"] and source == "openfoam":
                notes.append("Supersonic flow on the surface: CD,p includes wave drag (not separable from wall data).")
    if source == "panel":
        notes.append("Fallback panel solver: no lift, induced or wave drag; CD,p is a handbook form-drag allowance.")
    if summary.get("converged") is False:
        notes.append("Coefficients are not converged.")
    rep["notes"] = notes
    return AeroReport(**rep)


def aero_report(case_dir: str, geometry: Geometry | None = None) -> AeroReport:
    """Report for a solved OpenFOAM case directory (``forceCoeffs`` + sampled ``p`` / ``wallShearStress``).

    ``geometry`` (the tagged model the case was written from) gives the per-component split from the wall
    fields; without it the per-patch ``forces_<patch>`` objects are used."""
    from .openfoam import post
    with open(os.path.join(case_dir, "case.json")) as f:
        meta = json.load(f)
    summary = post.summarise(case_dir)
    try:
        surf = post.read_surface(case_dir)
    except FileNotFoundError:
        surf = None
    return build_report(summary, surf, meta["condition"], meta["reference"], geometry, bool(meta["symmetry"]))


# ---------------------------------------------------------------------------------------------
# contours on the display mesh
# ---------------------------------------------------------------------------------------------
def display_fields(surf: dict, geometry: Geometry, condition: dict, symmetry: bool = False, neighbours: int = 4) -> dict:
    """Per-vertex fields on the display mesh of ``geometry``: inverse-distance blend of the nearest CFD
    wall faces.  Returns ``{"points", "triangles", "fields": {cp, mach, cf, cf_x}, "distance"}``."""
    cen, cp, tau = surf["centres"], np.asarray(surf["cp"], float), np.asarray(surf["tau"], float)
    if symmetry:
        cen = np.vstack([cen, cen * MIRROR])
        cp = np.concatenate([cp, cp])
        tau = np.vstack([tau, tau * MIRROR])
    k = min(neighbours, len(cen))
    dist, idx = cKDTree(cen).query(geometry.vertices, k=k)
    dist, idx = dist.reshape(len(geometry.vertices), k), idx.reshape(len(geometry.vertices), k)
    w = 1.0 / np.maximum(dist, 1e-9 * (dist.max() + 1e-300)) ** 2
    w /= w.sum(1, keepdims=True)
    q = float(condition["q"])
    d, _, _ = wind_axes(condition["u_inf"])
    tau_v = (tau[idx] * w[..., None]).sum(1)
    cp_v = (cp[idx] * w).sum(1)
    fields = {"cp": cp_v, "mach": export.isentropic_mach(cp_v, float(condition["mach"])),
              "cf": (np.linalg.norm(tau[idx], axis=2) * w).sum(1) / q, "cf_x": tau_v @ d / q}
    return {"points": geometry.vertices, "triangles": geometry.triangles, "fields": fields, "distance": dist[:, 0]}


def export_contours(outdir: str, surf: dict, geometry: Geometry, condition: dict, symmetry: bool = False,
                    report: AeroReport | None = None, prefix: str = "display") -> dict:
    """``<prefix>_cp.glb``, ``_mach.glb``, ``_cf.glb``, ``_cf_x.glb`` (vertex colours on the display mesh) and
    ``<prefix>_fields.json`` with the raw per-vertex values, patch index per triangle and the report."""
    disp = display_fields(surf, geometry, condition, symmetry)
    meta = {"condition": condition, "patch_names": list(geometry.patch_names),
            "triangle_patch": np.asarray(geometry.tri_patch).tolist() if geometry.tri_patch is not None else None}
    if report is not None:
        meta["report"] = report.model_dump()
    return export.export_surface(outdir, prefix, disp["points"], disp["triangles"], disp["fields"], per_face=False,
                                 meta=meta)


__all__ = ["AeroReport", "ComponentDrag", "aero_report", "build_report", "wall_forces", "assign_components",
           "wind_axes", "display_fields", "export_contours"]
