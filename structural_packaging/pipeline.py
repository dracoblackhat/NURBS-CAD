"""End-to-end runner: every stage, cached in one output directory.

A run directory holds the outputs of all stages for one config fingerprint.
Each stage reuses what the directory already has for that fingerprint and
computes the rest, so ``run-all`` after ``simulate`` only adds the later
stages. Used by ``cli.py`` and ``api.py``.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import preview
from .schemas import PipelineConfig

STAGES = ("pack-cg", "slice", "build-frame", "simulate", "optimize", "fill-voids")
STEP_FILES = {"baseline_ribs_spars": "baseline_ribs_spars.step",
              "optimized_ribs_spars": "optimized_ribs_spars.step",
              "expanded_systems": "expanded_systems.step"}
PREVIEWS = ("before", "after")
REPORTS = {"packing": "packing_result.json", "frame": "packaging_verification.json",
           "intersections": "intersections.json", "fea": "fea_summary.json",
           "topopt": "topopt_summary.json", "optimized": "optimized_frame.json",
           "verification": "optimized_verification.json", "void_fill": "void_fill_report.json",
           "slices": "slices.json", "status": "pipeline_status.json"}


def slices_json(cfg: PipelineConfig, plan) -> dict:
    """2D outline of every rib and spar piece in its plane coordinates."""
    plates = []
    for p in plan.plates:
        plates.append({
            "id": p.id, "family": p.family, "plane": "YZ" if p.axis == 0 else "XZ",
            "normal_axis": "xyz"[p.axis], "station": p.station, "thickness": p.thickness,
            "u_axis": "xyz"[p.iu], "v_axis": "z",
            "pieces": [{"role": pc.role, "area": pc.area, "cut_by": pc.cut_by,
                        "outer": np.round(pc.outer, 6).tolist(),
                        "holes": [np.round(h, 6).tolist() for h in pc.holes]}
                       for pc in p.pieces],
            "removed": p.removed})
    return {"format": "nurbs-cad.slices", "version": 1, "name": cfg.name,
            "config_fingerprint": cfg.fingerprint(), "units": "m",
            "frame": "x aft, y starboard, z up; outlines are (u, v) in the plate plane",
            "resolution": plan.resolution,
            "ribs": sum(1 for p in plan.plates if p.family == "rib" and p.pieces),
            "spars": sum(1 for p in plan.plates if p.family == "spar" and p.pieces),
            "plates": plates}


def intersection_report(cfg: PipelineConfig, packing, plan, shape) -> dict:
    """Overlap of every placed subsystem with a frame solid.

    Rigid items: volume of the boolean common with their exact envelope.
    Conformal items: deepest point of the frame surface inside the body level set.
    """
    from .cad import normal_frame as nf
    from .packaging.void_filler import _rigid_solid
    P = nf._surface_points(shape, 0.01)
    kos = {k.name: k for k in plan.keepouts}
    items = []
    for sub in packing.report["subsystems"]:
        name = sub["name"]
        item = cfg.subsystem(name)
        rec = {"subsystem": name, "fit": sub["fit"]}
        if "position" in sub:
            from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
            env = _rigid_solid(item.envelope, sub["position"])
            common = BRepAlgoAPI_Common(shape, env)
            common.Build()
            vol = nf._props(common.Shape())["volume"] if common.IsDone() else float("nan")
            rec.update({"method": "boolean common with the exact envelope",
                        "common_volume": float(max(vol, 0.0)),
                        "intersects": bool(not vol <= 1e-9)})
        else:
            d = kos[name].distance(P) if len(P) else np.ones(1)
            depth = float(max(-d.min(), 0.0))
            rec.update({"method": "frame surface sampled in the body level set",
                        "penetration_depth": depth,
                        "intersects": bool(depth > 0.5 * plan.resolution)})
        items.append(rec)
    return {"format": "nurbs-cad.intersections", "version": 1,
            "config_fingerprint": cfg.fingerprint(),
            "ok": bool(not any(i["intersects"] for i in items)), "subsystems": items}


class Run:
    """One config in one directory."""

    def __init__(self, cfg: PipelineConfig, out_dir: str | Path, base_dir: str | Path | None = None,
                 log=None):
        self.cfg, self.out = cfg, Path(out_dir)
        self.base = Path(base_dir) if base_dir is not None else None
        self.out.mkdir(parents=True, exist_ok=True)
        self.fp = cfg.fingerprint()
        self.log = log or (lambda msg: None)
        self._packing = self._plan = self._frame = self._fea = None
        self._recon = None
        self.status = {"id": self.fp[:16], "name": cfg.name, "config_fingerprint": self.fp,
                       "state": "idle", "stages": {}, "error": None}

    # ---- helpers
    def _json(self, name: str):
        f = self.out / name
        return json.loads(f.read_text()) if f.is_file() else None

    def current(self, name: str) -> bool:
        d = self._json(name)
        return bool(d) and d.get("config_fingerprint") == self.fp

    def _save_status(self):
        (self.out / "pipeline_status.json").write_text(json.dumps(self.status, indent=2) + "\n")

    def _stage(self, name: str, fn):
        st = {"state": "running", "seconds": None, "summary": None}
        self.status["stages"][name] = st
        self._save_status()
        t = time.time()
        self.log(f"[{name}] ...")
        try:
            st["summary"] = fn()
            st["state"] = "done"
        except Exception as e:
            st["state"] = "failed"
            self.status["state"], self.status["error"] = "failed", f"{name}: {e}"
            raise
        finally:
            st["seconds"] = round(time.time() - t, 2)
            self._save_status()
        self.log(f"[{name}] {st['seconds']} s  {json.dumps(st['summary'])}")
        return st["summary"]

    def _systems(self, expanded: bool) -> list[dict]:
        parts = []
        done = self._json("void_fill_report.json") if expanded else None
        grown = (done or {}).get("files", {}).get("meshes", {}) if done else {}
        for k, sub in enumerate(self.packing().report["subsystems"]):
            f = self.out / (grown.get(sub["name"]) or f"{sub['name']}.stl")
            if f.is_file():
                V, F = preview.read_stl(f)
                parts.append({"name": sub["name"], "V": V, "F": F,
                              "color": preview.PALETTE[(k + 1) % len(preview.PALETTE)],
                              "alpha": 0.6})
        return parts

    def _write_preview(self, which: str, frame_mesh, expanded: bool):
        parts = [{"name": "ribs_spars", "V": frame_mesh[0], "F": frame_mesh[1],
                  "color": preview.PALETTE[0]}] + self._systems(expanded)
        preview.write_glb(self.out / f"preview_{which}.glb", parts)
        preview.write_vtk(self.out / f"preview_{which}.vtk", parts, f"{self.cfg.name} {which}")

    # ---- stages
    def packing(self):
        from .packaging.conformal_packer import PackingResult, pack
        if self._packing is None:
            if self.current("packing_result.json") and (self.out / "packing_fields.npz").is_file():
                self._packing = PackingResult.load(self.out)
            else:
                self._packing = pack(self.cfg, base_dir=self.base, out_dir=self.out)
        return self._packing

    def pack_cg(self) -> dict:
        r = self.packing().report
        return {"converged": r["converged"], "ok": bool(r["checks"]["ok"]),
                "cg_ok": all(s["within_tolerance"] for s in r["states"] if s["constrained"]),
                "states": [{"fill": s["fill"], "cg": s["cg"], "cg_error": s["cg_error"]}
                           for s in r["states"] if s["constrained"]]}

    def plan(self):
        from .slicer.cartesian_slice import slice_structure
        if self._plan is None:
            self._plan = slice_structure(self.cfg, self.packing(), self.base)
            (self.out / "slices.json").write_text(
                json.dumps(slices_json(self.cfg, self._plan)) + "\n")
        return self._plan

    def slice(self) -> dict:
        if not self.current("slices.json"):
            self.plan()
        d = self._json("slices.json")
        return {"ribs": d["ribs"], "spars": d["spars"],
                "pieces": sum(len(p["pieces"]) for p in d["plates"])}

    def frame(self):
        from .cad import normal_frame as nf
        if self._frame is None:
            self._frame = nf.build_frame(self.cfg, self.packing(), plan=self.plan(),
                                         base_dir=self.base, out_dir=self.out)
            self._write_preview("before", nf._tessellate(self._frame["shape"], 0.2), False)
            inter = intersection_report(self.cfg, self.packing(), self.plan(),
                                        self._frame["plates_shape"])
            (self.out / "intersections.json").write_text(json.dumps(inter, indent=2) + "\n")
        return self._frame

    def build_frame(self) -> dict:
        if not (self.current("packaging_verification.json")
                and self.current("intersections.json")
                and (self.out / "baseline_ribs_spars.step").is_file()
                and (self.out / "preview_before.glb").is_file()):
            self.frame()
        rep = self._json("packaging_verification.json")
        inter = self._json("intersections.json")
        g = rep["geometry"]
        return {"ok": bool(rep["ok"]), "watertight": g["watertight"], "solids": g["solids"],
                "mass": g["mass"], "cg_ok": rep["cg"]["ok"], "intersections": not inter["ok"]}

    def fea(self):
        from .fea.stress_solver import run_fea
        from .topopt.domain import FeaData
        if self._fea is None:
            if self.current("fea_summary.json") and (self.out / "fea_results.npz").is_file():
                self._fea = FeaData.load(self.out)
            else:
                self._fea = FeaData.from_result(run_fea(
                    self.cfg, self.packing(), self.frame(), base_dir=self.base, out_dir=self.out))
        return self._fea

    def simulate(self) -> dict:
        if not (self.current("fea_summary.json") and (self.out / "fea_results.npz").is_file()):
            self.fea()
        return _fea_brief(self._json("fea_summary.json"))

    def optimize(self, verify: bool = True) -> dict:
        from .reconstruct.brep import reconstruct
        from .topopt.simp import load_density, run_topopt
        if not (self.current("topopt_summary.json")
                and (self.out / "topopt_fields.npz").is_file()):
            frame = self.frame()
            run_topopt(self.cfg, frame["plan"], frame["report"]["mounts"], self.fea(),
                       out_dir=self.out)
        if not (self.current("optimized_frame.json")
                and (self.out / "optimized_ribs_spars.step").is_file()
                and (self.out / "preview_after.glb").is_file()):
            self._recon = reconstruct(self.cfg, self.frame(), load_density(self.out),
                                      out_dir=self.out)
            self._write_preview("after", self._recon["mesh"], False)
        if verify and not self.current("optimized_verification.json"):
            verify_optimized(self.cfg, self.packing(), self.frame(), load_density(self.out),
                             self.out)
        top, rep = self._json("topopt_summary.json"), self._json("optimized_frame.json")
        ver = self._json("optimized_verification.json") if verify else None
        return {"ok": bool(top["ok"] and rep["ok"] and (ver is None or ver["ok"])),
                "optimised_plates": top["optimised_plates"], "plates": top["plates"],
                "web_mass_reduction": rep["web_mass_reduction"], "mass": rep["geometry"]["mass"],
                "watertight": rep["geometry"]["watertight"],
                "verified": None if ver is None else ver["ok"],
                "safety_factor": None if ver is None else ver["min_safety_factor"]}

    def fill_voids(self) -> dict:
        from .packaging.void_filler import fill_voids
        from .topopt.simp import load_density
        if not self.current("optimized_frame.json"):
            self.optimize(verify=False)
        if not self.current("void_fill_report.json"):
            fill_voids(self.cfg, self.packing(), self.frame(), load_density(self.out),
                       self._json("optimized_frame.json"), out_dir=self.out)
            self._write_preview("after", preview.read_stl(self.out / "optimized_ribs_spars.stl"),
                                True)
        r = self._json("void_fill_report.json")
        return {"ok": bool(r["ok"]), "volume_before": r["volume_before"],
                "volume_after": r["volume_after"], "cg_ok": r["cg"]["ok"],
                "expanded": r["expanded_subsystems"]}

    def run(self, upto: str = "fill-voids", verify: bool = True) -> dict:
        """Run every stage up to and including ``upto``."""
        if upto not in STAGES:
            raise ValueError(f"unknown stage {upto!r}; one of {', '.join(STAGES)}")
        fns = {"pack-cg": self.pack_cg, "slice": self.slice, "build-frame": self.build_frame,
               "simulate": self.simulate, "optimize": lambda: self.optimize(verify),
               "fill-voids": self.fill_voids}
        self.status.update({"state": "running", "error": None, "upto": upto})
        for name in STAGES[:STAGES.index(upto) + 1]:
            self._stage(name, fns[name])
        self.status["state"] = "done"
        self.status["ok"] = all(s["summary"].get("ok", True)
                                for s in self.status["stages"].values())
        self._save_status()
        return self.status


def _fea_brief(s: dict) -> dict:
    gov = next(c for c in s["cases"] if c["name"] == s["governing_case"])
    g = gov["groups"][gov["critical_group"]]
    return {"ok": bool(s["ok"]), "governing_case": s["governing_case"],
            "safety_factor": gov["safety_factor"],
            "required_safety_factor": gov["required_safety_factor"],
            "von_mises_p999": g["von_mises_p999"], "von_mises_max": g["von_mises_max"],
            "max_displacement": max(c["max_displacement"] for c in s["cases"])}


def verify_optimized(cfg: PipelineConfig, packing, frame: dict, fields: dict,
                     out_dir: str | Path) -> dict:
    """Rerun the stage-4 simulation on the optimised frame, with all loads.

    The shell model is rebuilt with the stage-5 pockets cut from the webs; the
    result goes to ``<out>/verify/`` and its summary to
    ``optimized_verification.json``.
    """
    from scipy import ndimage
    from .fea.stress_solver import run_fea
    from .reconstruct.brep import pocket_mask
    from .slicer.cartesian_slice import SlicePlan
    out = Path(out_dir)
    plan, ts = frame["plan"], cfg.topopt
    plates = []
    for p in plan.plates:
        m = pocket_mask(p, fields.get(p.id), ts.min_pocket_area, ts.taubin_iterations)
        cut = None
        if m.any():
            res = p.u[1] - p.u[0]
            cut = (ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)) * res
            # round the voxel staircase, or every step becomes a corner node of the mesh
            cut = ndimage.gaussian_filter(cut, 1.5)
        plates.append(replace(p, extra_cut=cut))
    plan2 = SlicePlan(plates, plan.keepouts, plan.resolution, plan.meshes)
    fs = cfg.fea
    res = run_fea(cfg, packing, {**frame, "plan": plan2}, out_dir=out / "verify")
    s = res["summary"]
    sy = cfg.material.yield_strength
    peak = max(g["von_mises_max"] for c in s["cases"] for g in c["groups"].values())
    cases = []
    for c in s["cases"]:
        g = c["groups"].get("RIB_SPAR_WEBS") or c["groups"][c["critical_group"]]
        allow = sy / c["required_safety_factor"]
        cases.append({
            "name": c["name"], "required_safety_factor": c["required_safety_factor"],
            "allowable": allow, "safety_factor": c["safety_factor"],
            "critical_group": c["critical_group"],
            "web_von_mises_p999": g["von_mises_p999"], "web_von_mises_max": g["von_mises_max"],
            "web_below_allowable": bool(g["von_mises_p999"] <= allow),
            "web_peak_below_yield": bool(g["von_mises_max"] <= sy),
            "max_displacement": c["max_displacement"], "ok": c["ok"]})
    base = json.loads((out / "fea_summary.json").read_text()) \
        if (out / "fea_summary.json").is_file() else None
    report = {
        "format": "nurbs-cad.optimized-verification", "version": 1, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "method": "stage-4 shell model with the stage-5 pockets cut from the webs; same "
                  "aerodynamic and subsystem inertial loads, full and empty fuel",
        "mesh": {"nodes": s["mesh"]["nodes"], "shell_elements": s["mesh"]["shell_elements"],
                 "mesh_size": fs.mesh_size, "mesh_size_min": fs.mesh_size_min},
        "ok": bool(s["ok"]), "governing_case": s["governing_case"],
        "min_safety_factor": min(c["safety_factor"] for c in cases),
        "yield_strength": sy, "peak_von_mises": peak, "peak_below_yield": bool(peak < sy),
        "web_peak_von_mises": max(c["web_von_mises_max"] for c in cases),
        "web_shell_mass": s["mesh"]["structure_mass"].get("webs"),
        "baseline": None if base is None else {
            "web_shell_mass": base["mesh"]["structure_mass"].get("webs"),
            "min_safety_factor": min(c["safety_factor"] for c in base["cases"]),
            "max_displacement": max(c["max_displacement"] for c in base["cases"])},
        "max_displacement": max(c["max_displacement"] for c in cases),
        "cases": cases, "warnings": s["warnings"], "directory": "verify",
    }
    (out / "optimized_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_all(config: str | Path | PipelineConfig, out_dir: str | Path, upto: str = "fill-voids",
            verify: bool = True, log=None) -> dict:
    """Run the pipeline for a config file (or object) into ``out_dir``."""
    if isinstance(config, PipelineConfig):
        cfg, base = config, None
    else:
        cfg, base = PipelineConfig.from_file(config), Path(config).parent
    return Run(cfg, out_dir, base, log).run(upto, verify)
