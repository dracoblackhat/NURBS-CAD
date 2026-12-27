"""Shape optimisation loop: radar cross section down, aerodynamics and packaging held.

    minimise   J(theta) = w_mean * log10(mean sigma) + w_peak * log10(peak sigma)
                          + w_alignment * P_edge_alignment
    subject to volume, overall dimensions, keep-in clearances, move budget   (geometry)
               lift-to-drag, static margin, trim angle, minimum chord        (aerodynamics)
               bounds on every design variable                               (stealth rules)

``theta`` are the variables of :class:`..cad.parameterization.DesignSpace`.
The radar term and its gradient come from the streaming engine (two passes,
exact), everything else is differentiated by JAX; SciPy's SLSQP takes the
steps. Every evaluation is logged, intermediate shapes are written as STEP.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ..aero.aircraft import AeroModel
from ..cad.parameterization import DesignSpace
from ..geometry.constraints import GeometryModel, keep_in_from_config
from ..geometry.frame import axis_vector, detect_frame
from .objective import RcsObjective

__all__ = ["ShapeOptimizer", "OptimizationResult"]


@dataclass
class OptimizationResult:
    theta: np.ndarray
    x: np.ndarray
    baseline: dict
    final: dict
    history: List[dict] = field(default_factory=list)
    success: bool = False
    message: str = ""
    iterations: int = 0
    evaluations: int = 0
    seconds: float = 0.0
    files: dict = field(default_factory=dict)

    @property
    def rcs_change_db(self) -> float:
        return self.final["rcs"]["mean_dbsm"] - self.baseline["rcs"]["mean_dbsm"]


class ShapeOptimizer:
    """Everything needed to optimise one aircraft under one :class:`..schemas.RunConfig`.

    ``keep_in`` adds keep-in objects (model units) to the boxes in
    ``cfg.aero.keep_in``. ``log`` receives one-line progress strings.
    """

    def __init__(self, model, cfg, keep_in=(), design: Optional[DesignSpace] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.model, self.cfg = model, cfg
        self.log = log or (lambda s: None)
        t0 = time.time()
        if cfg.patch_tags:
            tags = list(model.tags) if model.tags else ["fuselage"] * len(model.patches)
            for i, t in cfg.patch_tags.items():
                tags[int(i)] = t
            model.tags = tags
        x0 = np.concatenate([p.ctrlpts.reshape(-1, 3) for p in model.patches])
        frame = design.frame if design is not None else detect_frame(x0, axis_vector(cfg.nose_axis), axis_vector(cfg.up_axis))
        self.frame = frame
        L = cfg.length_scale
        self.design = design or DesignSpace(model, cfg.rules, frame, ffd_shape=cfg.ffd_shape,
                                            chine_stations=cfg.chine_stations, length_scale=L)
        self.geom = GeometryModel(model, cfg.rules, frame, list(keep_in_from_config(cfg.aero.keep_in)) + list(keep_in),
                                  length_scale=L, sharp_deg=cfg.solver.sharp_edge_deg)
        self.aero = AeroModel(model, self.design.regions, self.geom, cfg.aero)
        if not self.aero.available:
            self.log("no lifting surface is tagged: aerodynamic constraints are off")
        solver = cfg.solver if cfg.solver.shadow_width > 0 else cfg.solver.model_copy(update=dict(shadow_width=0.05))
        self.rcs = RcsObjective(model, cfg, frame, solver)
        self.names = self.geom.constraint_names() + self.aero.constraint_names()
        d, g, a = self.design, self.geom, self.aero

        def cons(theta):
            x = d.apply(theta)
            return jnp.concatenate([g.constraints(x), a.constraints(x)])

        self._cons = jax.jit(cons)
        self._cons_jac = jax.jit(jax.jacrev(cons))
        # planform alignment: on the sharp edges of the B-Rep where there are any, otherwise
        # (smooth skins) on the leading- and trailing-edge lines of the lifting surfaces
        if g._has_planform_edges or not a.available:
            self.alignment = g.alignment_penalty
            self.alignment_source = "sharp edges"
        else:
            self.alignment = lambda x: a.planform_alignment(x, cfg.rules)
            self.alignment_source = "leading and trailing edge lines"
        self._align = jax.jit(jax.value_and_grad(lambda th: self.alignment(d.apply(th))))
        self._pull = jax.jit(lambda th, gx: jax.vjp(d.apply, th)[1](gx)[0])
        self.history: List[dict] = []
        self._thetas: List[np.ndarray] = []
        self._cache = {}
        for note in self.design.notes:
            self.log(note)
        self.log(f"set up in {time.time() - t0:.0f} s: {d.n} design variables, {len(self.names)} constraints, "
                 f"{self.rcs.engine.stats['nodes']:,} surface nodes, {self.rcs.directions.n} look angles, "
                 f"{len(self.rcs.freqs)} frequencies")

    # ------------------------------------------------------------------
    def objective(self, theta):
        """J and dJ/dtheta, cached on theta; logs the evaluation."""
        key = np.asarray(theta, float).tobytes()
        if key in self._cache:
            return self._cache[key]
        t0 = time.time()
        th = jnp.asarray(theta, float)
        x = np.asarray(self.design.apply_jit(th))
        j_rcs, gx, info = self.rcs.value_and_grad(x)
        p, gp = self._align(th)
        w = self.cfg.objective.w_alignment
        J = j_rcs + w * float(p)
        grad = np.asarray(self._pull(th, jnp.asarray(gx))) + w * np.asarray(gp)
        c = np.asarray(self._cons(th))
        rec = dict(evaluation=len(self.history), J=J, mean_dbsm=info["mean_dbsm"], peak_dbsm=info["peak_dbsm"],
                   alignment=float(p), min_constraint=float(c.min()) if c.size else 0.0,
                   worst=self.names[int(np.argmin(c))] if c.size else "", seconds=time.time() - t0)
        if self.aero.available:
            a = self.aero.report(x)
            rec.update(L_D=a["L_D"], static_margin=a["static_margin"], alpha_deg=a["alpha_deg"])
        rec["volume_ratio"] = float(self.geom.volume(jnp.asarray(x))) / self.geom.volume0
        self.history.append(rec)
        self._thetas.append(np.asarray(theta, float).copy())
        self.log(f"eval {rec['evaluation']:3d}  J {J:8.4f}  mean {rec['mean_dbsm']:7.2f} dBsm  peak {rec['peak_dbsm']:7.2f}"
                 f"  align {rec['alignment']:6.3f}  L/D {rec.get('L_D', float('nan')):6.2f}"
                 f"  worst {rec['worst']} {rec['min_constraint']:+.4f}  ({rec['seconds']:.0f} s)")
        self._cache = {key: (J, grad)}
        return J, grad

    def state(self, theta, hard_shadow_engine=None) -> dict:
        """Full report of one design: radar, aerodynamics, geometry, variables."""
        x = np.asarray(self.design.apply_jit(jnp.asarray(theta, float)))
        rcs = (hard_shadow_engine or self.rcs).evaluate(x)
        c = np.asarray(self._cons(jnp.asarray(theta, float)))
        geometry = self.geom.report(x)
        geometry["alignment_penalty"] = float(self.alignment(jnp.asarray(x)))
        if self.aero.available:
            geometry["planform_sweeps"] = self.aero.edge_sweeps(x)
        return dict(rcs=rcs, aero=self.aero.report(x), geometry=geometry,
                    variables=self.design.describe(theta), constraints={n: float(v) for n, v in zip(self.names, c)},
                    edges=self.geom.edge_report(x))

    # ------------------------------------------------------------------
    def run(self, out_dir: Optional[Path] = None, max_iterations: Optional[int] = None, theta0=None,
            verify: bool = True) -> OptimizationResult:
        cfg, d = self.cfg, self.design
        out = Path(out_dir or cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        t_start = time.time()
        lo, span = d.lower, np.where(d.scale > 0, d.scale, 1.0)
        to_theta = lambda t: lo + np.asarray(t) * span  # noqa: E731
        theta_start = np.clip(d.theta0 if theta0 is None else np.asarray(theta0, float), d.lower, d.upper)
        files = {}
        cfg.save(out / "config.yaml")
        d.export_step(np.zeros(d.n), out / "baseline.step")
        files["baseline"] = str(out / "baseline.step")
        log_path = out / "history.jsonl"
        log_path.write_text("")
        it = {"n": 0}

        def fun(t):
            J, g = self.objective(to_theta(t))
            with log_path.open("a") as fh:
                fh.write(json.dumps(self.history[-1]) + "\n")
            return J, g * span

        def callback(t):
            it["n"] += 1
            if cfg.checkpoint_every and it["n"] % cfg.checkpoint_every == 0:
                path = out / f"checkpoint_{it['n']:03d}.step"
                try:
                    d.export_step(to_theta(t), path)
                    files.setdefault("checkpoints", []).append(str(path))
                except Exception as err:  # a checkpoint must never stop the run
                    self.log(f"checkpoint {it['n']} not written: {err}")

        constraints = []
        if self.names:
            constraints.append(dict(type="ineq", fun=lambda t: np.asarray(self._cons(jnp.asarray(to_theta(t)))),
                                    jac=lambda t: np.asarray(self._cons_jac(jnp.asarray(to_theta(t)))) * span[None, :]))
        res = minimize(fun, (theta_start - lo) / span, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * d.n,
                       constraints=constraints, callback=callback,
                       options=dict(maxiter=int(max_iterations or cfg.max_iterations), ftol=1e-5))
        theta = np.clip(to_theta(res.x), d.lower, d.upper)
        # SLSQP may stop on an infeasible or worse point: fall back to the best feasible design it evaluated
        tol = 1e-3
        last = self.objective(theta)[0]
        c = np.asarray(self._cons(jnp.asarray(theta))) if self.names else np.zeros(0)
        ok = [i for i, h in enumerate(self.history) if h["min_constraint"] > -tol]
        if ok:
            best = min(ok, key=lambda i: self.history[i]["J"])
            if (c.size and c.min() < -tol) or self.history[best]["J"] < last - 1e-9:
                theta = self._thetas[best]
                c = np.asarray(self._cons(jnp.asarray(theta))) if self.names else np.zeros(0)
                self.log(f"using evaluation {best}, the best design that meets every constraint")
        x = np.asarray(d.apply_jit(jnp.asarray(theta)))

        hard = None
        if verify:  # report with the hard lit / shadow switch, not the smoothed one used for gradients
            solver = cfg.solver.model_copy(update=dict(shadow_width=0.0))
            hard = RcsObjective(self.model, cfg, self.frame, solver)
        try:
            baseline = self.state(np.zeros(d.n), hard)
            final = self.state(theta, hard)
        finally:
            if hard is not None:
                hard.close()
        d.export_step(theta, out / "optimized.step")
        files["optimized"] = str(out / "optimized.step")
        unit = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}[cfg.length_unit]
        dev = self.geom.save_deviation_map(x, out / "deviation.png", unit, "mm")
        files["deviation"] = str(out / "deviation.png")
        final["deviation_mm"] = dict(max=dev["max"] * unit, rms=dev["rms"] * unit,
                                     max_outward=dev["max_outward"] * unit, max_inward=dev["max_inward"] * unit)
        files["rcs_plot"] = str(self._plot(baseline, final, out / "rcs_compare.png"))
        result = OptimizationResult(theta, x, baseline, final, self.history, bool(res.success), str(res.message),
                                    int(res.nit), len(self.history), time.time() - t_start, files)
        summary = dict(success=result.success, message=result.message, iterations=result.iterations,
                       evaluations=result.evaluations, seconds=result.seconds, feasible=bool(c.size == 0 or c.min() > -1e-3),
                       rcs_change_db=result.rcs_change_db, baseline=_slim(baseline), final=_slim(final),
                       design_variables={n: float(v) for n, v in zip(d.names, theta)}, files=files)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        np.save(out / "theta.npy", theta)
        files["summary"] = str(out / "summary.json")
        return result

    def _plot(self, baseline, final, path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        az, el = self.rcs.directions.az, self.rcs.directions.el
        els = np.unique(np.round(el, 6))
        fig, axes = plt.subplots(len(els), 1, figsize=(9, 2.6 * len(els)), sharex=True, squeeze=False, constrained_layout=True)
        b, f = np.asarray(baseline["rcs"]["per_angle_dbsm"]), np.asarray(final["rcs"]["per_angle_dbsm"])
        for ax, e in zip(axes[:, 0], els[::-1]):
            m = np.isclose(el, e)
            o = np.argsort(az[m])
            ax.plot(az[m][o], b[m][o], color="0.45", lw=1.2, label="original")
            ax.plot(az[m][o], f[m][o], color="C3", lw=1.4, label="optimised")
            ax.set_ylabel(f"el {e:g} deg\n[dBsm]")
            ax.grid(alpha=0.3)
        axes[0, 0].legend(loc="upper right", ncol=2, fontsize=8)
        axes[0, 0].set_title(f"RCS averaged over frequency and polarisation: mean {baseline['rcs']['mean_dbsm']:.1f} dBsm "
                             f"to {final['rcs']['mean_dbsm']:.1f} dBsm")
        axes[-1, 0].set_xlabel("azimuth from the nose [deg]")
        fig.savefig(str(path), dpi=140)
        plt.close(fig)
        return path

    def close(self):
        self.rcs.close()


def _slim(state: dict) -> dict:
    s = dict(state)
    s["rcs"] = {k: v for k, v in state["rcs"].items() if k != "per_angle_dbsm"}
    return s
