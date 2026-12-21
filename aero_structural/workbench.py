"""High-level workflow: geometry -> OpenFOAM case -> drag -> skin stress."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from .conditions import FlightCondition
from .estimate import drag_estimate
from .geometry import Geometry, load_geometry
from .loads import SurfaceLoad
from .openfoam import CaseSettings, OpenFOAMRunner, write_case
from .openfoam import post
from .structure import StressStudy, StressResult


def aero_warnings(summary: dict, meta: dict) -> list:
    w = []
    if not summary.get("completed", True):
        w.append("The solver stopped before the last iteration; see the solver log.")
    elif not summary.get("converged", True):
        w.append(f"Drag is still moving ({100 * summary.get('Cd_drift', 0):.1f} % over the averaging window); "
                 "run more iterations.")
    yp = summary.get("yplus")
    if yp:
        if yp["mean"] > 300:
            w.append(f"Mean wall y+ is {yp['mean']:.0f}, above the wall-function range (30 to 300); "
                     "friction drag is approximate. Use a finer preset or more layers.")
        elif 5 < yp["mean"] < 30:
            w.append(f"Mean wall y+ is {yp['mean']:.0f}, inside the buffer layer; friction drag is less reliable.")
    mesh = summary.get("mesh", {})
    if mesh and not mesh.get("mesh_ok", True):
        w.append("checkMesh reported failed quality checks.")
    if meta.get("transient"):
        w.append("Time-accurate sonicFoam run: coefficients are averaged over the last fifth of the simulated "
                 "time; extend flow_throughs if the drag history has not levelled off.")
    elif meta["condition"]["mach"] >= 1.0:
        w.append("Supersonic free stream with a steady pressure-based solver: shocks are smeared; "
                 "treat wave drag as indicative.")
    if meta["settings"]["preset"] == "draft":
        w.append("Draft mesh: use for trends only.")
    return w


class AeroStructuralStudy:
    """One airframe at one flight condition.

    >>> study = AeroStructuralStudy("airframe.step", FlightCondition(mach=0.5, altitude=3000, alpha=2), "run1")
    >>> study.setup(CaseSettings(preset="coarse", n_procs=8))
    >>> aero = study.run_cfd()
    >>> stress = study.stress("AL7075-T6", thickness=0.0015, load_factor=1.5, total_mass=85.0)
    """

    def __init__(self, geometry, condition: FlightCondition, workdir: str, runner: OpenFOAMRunner | None = None,
                 **load_kw):
        self.geom = geometry if isinstance(geometry, Geometry) else load_geometry(geometry, **load_kw)
        self.cond = condition
        self.workdir = os.path.abspath(workdir)
        self.case_dir = os.path.join(self.workdir, "case")
        self.runner = runner
        self.meta = None
        self.aero = None
        self.backend = "openfoam"
        self._surface = None
        os.makedirs(self.workdir, exist_ok=True)

    @classmethod
    def from_spec(cls, geometry, spec, workdir: str, runner: OpenFOAMRunner | None = None, **load_kw):
        """Study from a :class:`~aero_structural.schemas.SimulationSpec` (or the name of a built-in
        flight envelope preset); the case is written straight away."""
        from .schemas import flight_preset
        if isinstance(spec, str):
            spec = flight_preset(spec)
        study = cls(geometry, spec.condition(), workdir, runner, **load_kw)
        study.spec = spec
        study.setup(spec.case_settings())
        return study

    def setup(self, settings: CaseSettings | None = None) -> dict:
        if os.path.isdir(self.case_dir):
            shutil.rmtree(self.case_dir)
        self.meta = write_case(self.case_dir, self.geom, self.cond, settings)
        self.meta["estimate"] = drag_estimate(self.geom, self.cond, self.meta["reference"]["area"])
        return self.meta

    def run_cfd(self, callback=None, mesh: bool = True, on_iteration=None, solver: str = "auto") -> dict:
        """Run the aerodynamics.

        ``solver``: ``openfoam``, ``panel`` (analytical fallback) or ``auto`` (OpenFOAM when installed).
        ``on_iteration`` receives the residuals of every solver iteration as they are written.
        """
        if self.meta is None:
            self.setup()
        self.runner = self.runner or OpenFOAMRunner()
        if solver == "auto":
            solver = "openfoam" if self.runner.available else "panel"
        if solver == "panel":
            aero = self.run_panel(callback)
            if on_iteration:                 # one record, so status streams look the same as with OpenFOAM
                on_iteration({"iter": 1, "time": 1.0, "residuals": {}, "Cd": aero["Cd"], "Cl": aero["Cl"],
                              "Cm": aero["CmPitch"], "Cs": aero.get("Cs", 0.0)})
            return aero
        self.backend = "openfoam"
        self.runner.run(self.case_dir, callback=callback, mesh=mesh, on_iteration=on_iteration)
        return self.results()

    def run_panel(self, callback=None, max_panels: int = 2500) -> dict:
        """Analytical fallback (source panels + flat-plate friction); see :mod:`aero_structural.panel`."""
        from .panel import panel_solve
        if self.meta is None:
            self.setup()
        if callback:
            callback("solve", 0.0, "panel solver")
        ref = self.meta["reference"]
        self.aero, self._surface = panel_solve(self.geom, self.cond, ref["area"], ref["length"], ref["cofr"],
                                               max_panels)
        self.backend = "panel"
        with open(os.path.join(self.workdir, "aero.json"), "w") as f:
            json.dump(self.aero, f, indent=1)
        if callback:
            callback("done", 1.0, "finished")
        return self.aero

    def results(self) -> dict:
        with open(os.path.join(self.case_dir, "case.json")) as f:
            meta = json.load(f)
        self.aero = post.summarise(self.case_dir)
        self.aero["warnings"] = aero_warnings(self.aero, meta)
        self.aero["estimate"] = drag_estimate(self.geom, self.cond, meta["reference"]["area"])
        with open(os.path.join(self.workdir, "aero.json"), "w") as f:
            json.dump(self.aero, f, indent=1)
        return self.aero

    def history(self) -> dict:
        if self.backend == "panel":
            return {"iter": [1], "Cd": [self.aero["Cd"]], "Cl": [self.aero["Cl"]], "residuals": {}}
        co = post.read_coefficients(self.case_dir)
        res = post.read_residuals(self.case_dir)
        return {"iter": co["iter"].tolist(), "Cd": co["Cd"].tolist(), "Cl": co.get("Cl", co["Cd"] * 0).tolist(),
                "residuals": {k: v.tolist() for k, v in res.items()}}

    def surface(self) -> dict:
        """Aerodynamic surface data (points, triangles, per-face p, tau, cp, ...)."""
        if self.backend == "panel":
            return self._surface
        return post.read_surface(self.case_dir)

    def report(self):
        """Lift, drag, L/D, Cm, pressure / viscous split and per-component drag (:mod:`aero_structural.post_aero`)."""
        from . import post_aero
        if self.aero is None:
            raise RuntimeError("run the aerodynamics first")
        self.aero_report = post_aero.build_report(
            self.aero, self.surface(), self.cond.to_dict(), self.meta["reference"], self.geom, self.half_model,
            source=self.backend)
        with open(os.path.join(self.workdir, "aero_report.json"), "w") as f:
            f.write(self.aero_report.model_dump_json(indent=1))
        return self.aero_report

    def display_surface(self) -> dict:
        """Cp, local Mach and skin friction per vertex of the CAD display mesh."""
        from . import post_aero
        return post_aero.display_fields(self.surface(), self.geom, self.cond.to_dict(), self.half_model)

    @property
    def half_model(self) -> bool:
        return bool(self.backend == "openfoam" and self.meta and self.meta["symmetry"])

    def surface_load(self) -> SurfaceLoad:
        return SurfaceLoad.from_surface(self.surface(), symmetry=self.half_model)

    def export_aero(self, outdir: str | None = None) -> dict:
        """GLB per field (Cp, Mach, wall shear, y+) and the raw fields as JSON."""
        from . import export
        surf = self.surface()
        pts, tris, cell = export.expand_faces(surf, self.half_model)
        fields = {k: np.asarray(v)[cell] for k, v in export.aero_fields(surf, self.cond.mach).items()}
        outdir = outdir or os.path.join(self.workdir, "export")
        out = export.export_surface(outdir, "aero", pts, tris, fields,
                                    per_face=True, meta={"condition": self.cond.to_dict(),
                                                         "solver": self.aero.get("solver") if self.aero else None})
        # the same contours on the CAD display mesh (smooth, per vertex), with the drag report attached
        from . import post_aero
        disp = post_aero.export_contours(outdir, surf, self.geom, self.cond.to_dict(), self.half_model,
                                         getattr(self, "aero_report", None))
        out.update({("display_json" if k == "json" else "display_" + k): v for k, v in disp.items()})
        return out

    def export_stress(self, result: StressResult, outdir: str | None = None) -> dict:
        """GLB for von Mises stress (MPa) and displacement (mm), and the raw fields as JSON."""
        from . import export
        outdir = outdir or os.path.join(self.workdir, "export")
        out = export.export_surface(outdir, "stress", result.nodes, result.tris,
                                    {"von_mises": result.von_mises / 1e6, "membrane": result.von_mises_membrane / 1e6},
                                    per_face=True, meta={"summary": result.summary})
        dmag = np.linalg.norm(result.displacement, axis=1) * 1e3
        out.update({"displacement": export.export_surface(
            outdir, "deflection", result.nodes, result.tris, {"displacement": dmag}, per_face=False,
            displacement=result.displacement)["displacement"]})
        return out

    def fsi(self, material="AL7075-T6", skin_thickness: float = 0.0015, structure=None, load_factor: float = 1.5,
            root_plane=None, hardpoints=(), total_mass: float | None = None, mesh_size: float | None = None,
            backend: str = "auto", mapping: str = "nearest", wing_box: dict | None = None, outdir: str | None = None):
        """One-way FSI stress and deflection under this study's CFD load (:mod:`aero_structural.fsi_stress`).

        ``structure``: an ``AirframeStructure``; or ``wing_box`` = keyword arguments of
        ``AirframeStructure.wing_box``.  Rib / spar bodies of the CAD assembly are always included.
        Returns ``(FSIResult, exported files)``."""
        from . import fsi_stress
        if structure is None and (wing_box is not None or self.geom.internal):
            structure = fsi_stress.AirframeStructure(self.geom)
            if wing_box is not None:
                structure.wing_box(**wing_box)
        outdir = outdir or os.path.join(self.workdir, "fsi")
        return fsi_stress.run_fsi(self.geom, self.surface_load(), material, skin_thickness, structure, load_factor,
                                  root_plane, hardpoints, total_mass, mesh_size, backend, mapping, outdir=outdir)

    def sweep(self, alphas, callback=None) -> list:
        """Angle-of-attack sweep on the mesh of this study (which must have been run)."""
        out = []
        settings = CaseSettings(**self.meta["settings"])
        for a in alphas:
            cond = FlightCondition(mach=self.cond.mach, altitude=self.cond.altitude, alpha=float(a),
                                   beta=self.cond.beta, delta_t=self.cond.delta_t,
                                   turbulence_intensity=self.cond.turbulence_intensity,
                                   viscosity_ratio=self.cond.viscosity_ratio)
            sub = AeroStructuralStudy(self.geom, cond, os.path.join(self.workdir, f"alpha_{a:+.2f}"), self.runner)
            sub.setup(settings)
            shutil.copytree(os.path.join(self.case_dir, "constant", "polyMesh"),
                            os.path.join(sub.case_dir, "constant", "polyMesh"))
            r = sub.run_cfd(callback=callback, mesh=False, solver="openfoam")
            out.append({"alpha": float(a), **{k: r.get(k) for k in ("Cd", "Cl", "CmPitch", "converged", "drag")}})
        return out

    def stress(self, material="AL7075-T6", thickness: float = 0.002, load_factor: float = 1.5,
               total_mass: float | None = None, mesh_size: float | None = None, supports: list | None = None,
               thickness_regions: list | None = None, load: SurfaceLoad | None = None,
               backend: str = "auto", mapping: str = "nearest") -> StressResult:
        """Skin stress under the CFD surface load times ``load_factor``.

        Without ``supports`` the airframe is in free flight and the unbalanced
        aerodynamic force is reacted by its inertia (inertia relief).
        ``supports`` is a list of dicts with ``box``, ``faces`` or ``plane`` keys;
        ``thickness_regions`` a list of dicts with ``thickness`` and ``box``/``faces``.
        """
        st = StressStudy(self.geom, material, thickness, mesh_size, backend=backend, mapping=mapping)
        for reg in thickness_regions or []:
            st.set_thickness(reg["thickness"], faces=reg.get("faces"), box=reg.get("box"))
        for sup in supports or []:
            st.fix(box=sup.get("box"), faces=sup.get("faces"), plane=sup.get("plane"))
        st.add_surface_load(load or self.surface_load(), factor=load_factor)
        if total_mass:
            st.set_total_mass(total_mass)
        res = st.solve()
        res.summary["load_factor"] = load_factor
        with open(os.path.join(self.workdir, "stress.json"), "w") as f:
            json.dump(res.summary, f, indent=1)
        return res
