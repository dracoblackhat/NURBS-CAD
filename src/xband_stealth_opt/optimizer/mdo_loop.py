"""Shape optimisation loop: radar cross section down, aerodynamics and packaging held.

    minimise   J(theta) = w_mean * log10(mean sigma) + w_peak * log10(peak sigma)
                          + w_alignment * P_edge_alignment
    subject to volume, overall dimensions, keep-in clearances, move budget   (geometry)
               lift-to-drag, static margin, trim angle, minimum chord        (aerodynamics)
               bounds on every design variable
               planform alignment, dihedral guard, fuselage aspect and chine
               angle, tail cant, cavity line of sight                        (hard stealth rules)

Before the radar descent a restoration step moves the shape as close to the hard rules as
the other constraints allow, without any radar solve. A rule that cannot be reached is then
held at the value restoration found and reported as such. With an RCS goal in the config the
descent stops at the first design that meets the goal and every constraint.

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
from ..geometry.stealth_rules import StealthRules, external_stores, remove_external_stores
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
    goal: Optional[dict] = None  # target, achieved and whether the RCS goal of the config was met

    @property
    def rcs_change_db(self) -> float:
        return self.final["rcs"]["mean_dbsm"] - self.baseline["rcs"]["mean_dbsm"]


class _GoalMet(Exception):
    pass


def _remap_faces(cfg, remap: dict):
    """``cfg`` with its face-indexed entries renumbered after faces were removed."""
    def table(d):
        return {remap[int(k)]: v for k, v in d.items() if int(k) in remap}

    return cfg.model_copy(update=dict(
        patch_tags=table(cfg.patch_tags),
        solver=cfg.solver.model_copy(update=dict(ram_zones=table(cfg.solver.ram_zones))),
        boundary=cfg.boundary.model_copy(update=dict(
            face_tags=table(cfg.boundary.face_tags),
            sealed_seams=[(remap[a], remap[b]) for a, b in cfg.boundary.sealed_seams if a in remap and b in remap]))))


class ShapeOptimizer:
    """Everything needed to optimise one aircraft under one :class:`..schemas.RunConfig`.

    ``keep_in`` adds keep-in objects (model units) to the boxes in
    ``cfg.aero.keep_in``. ``log`` receives one-line progress strings.
    """

    def __init__(self, model, cfg, keep_in=(), design: Optional[DesignSpace] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.log = log or (lambda s: None)
        t0 = time.time()
        cfg = cfg.model_copy(update=dict(rules=cfg.rules.effective()))
        if cfg.patch_tags:
            tags = list(model.tags) if model.tags else ["fuselage"] * len(model.patches)
            for i, t in cfg.patch_tags.items():
                tags[int(i)] = t
            model.tags = tags
        x0 = np.concatenate([p.ctrlpts.reshape(-1, 3) for p in model.patches])
        frame = design.frame if design is not None else detect_frame(x0, axis_vector(cfg.nose_axis), axis_vector(cfg.up_axis))
        self.frame = frame
        self.stores_removed = 0
        if cfg.rules.remove_external_stores and design is None:
            n_store = len(external_stores(model, frame))
            if 0 < n_store < len(model.patches):
                model, remap = remove_external_stores(model, frame)
                cfg = _remap_faces(cfg, remap)
                self.stores_removed = n_store
                self.log(f"external store ban: removed {n_store} faces of pylons, rails and pods; "
                         "the comparison baseline is the aircraft without them")
        self.model, self.cfg = model, cfg
        L = cfg.length_scale
        self.design = design or DesignSpace(model, cfg.rules, frame, ffd_shape=cfg.ffd_shape,
                                            chine_stations=cfg.chine_stations, length_scale=L)
        self.geom = GeometryModel(model, cfg.rules, frame, list(keep_in_from_config(cfg.aero.keep_in)) + list(keep_in),
                                  length_scale=L, sharp_deg=cfg.solver.sharp_edge_deg)
        self.aero = AeroModel(model, self.design.regions, self.geom, cfg.aero)
        if not self.aero.available:
            self.log("no lifting surface is tagged: aerodynamic constraints are off")
        solver = cfg.solver if cfg.solver.shadow_width > 0 else cfg.solver.model_copy(update=dict(shadow_width=0.05))
        # leading- and trailing-edge lines of the lifting surfaces: where the RAM edge taper goes on
        # skins whose rounded edges are not B-Rep edges
        self.edge_lines = None
        if cfg.boundary.ram_edge_taper and self.aero.available:
            pick = [k for k, fam in enumerate(("leading", "trailing")) if fam in cfg.boundary.ram_edge_families]
            lines = [np.asarray(e[k]) for e in self.aero._edges(jnp.asarray(self.geom.x0)) for k in pick]
            if lines:
                self.edge_lines = _densify(lines, 0.25 * cfg.boundary.taper_distance_m / L, frame)
        self.rcs = RcsObjective(model, cfg, frame, solver, self.edge_lines)
        for note in self.geom.notes + self.rcs.engine.problem.notes:
            self.log(note)
        self.rule = StealthRules(model, cfg.rules, self.geom, self.design, self.aero, cfg.boundary.face_tags)
        self.base_names = self.geom.constraint_names() + self.aero.constraint_names()
        self.enforce = bool(cfg.rules.enforce and self.rule.n)
        self.names = self.base_names + (self.rule.names if self.enforce else [])
        self.relax = np.zeros(self.rule.n)  # < 0 where a rule is held at its best reachable value
        self.hold_slack = 0.15
        d, g, a, rule = self.design, self.geom, self.aero, self.rule

        def base(theta):
            x = d.apply(theta)
            return jnp.concatenate([g.constraints(x), a.constraints(x)])

        def cons_all(theta, relax):
            x = d.apply(theta)
            parts = [g.constraints(x), a.constraints(x)]
            if self.enforce:
                parts.append(rule.constraints(x) - relax)
            return jnp.concatenate(parts)

        cons_j, jac_j = jax.jit(cons_all), jax.jit(jax.jacrev(cons_all))
        self._cons = lambda th: cons_j(th, jnp.asarray(self.relax))
        self._cons_jac = lambda th: jac_j(th, jnp.asarray(self.relax))
        self._base = jax.jit(base)
        self._base_jac = jax.jit(jax.jacrev(base))
        self._rule_c = jax.jit(lambda th: rule.constraints(d.apply(th)))
        self._rule_jac = jax.jit(jax.jacrev(lambda th: rule.constraints(d.apply(th))))
        self._gap = jax.jit(jax.value_and_grad(lambda th: jnp.sum(jnp.minimum(rule.constraints(d.apply(th)), 0.0) ** 2)))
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
        for note in self.design.notes + self.rule.notes:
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
                   max_dbsm=info["max_dbsm"],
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
                    edges=self.geom.edge_report(x), rules=self.rule.report(x, self.relax))

    # ------------------------------------------------------------------
    def restore_rules(self, theta_start, max_iterations: int = 150) -> np.ndarray:
        """Move the design as close to the hard stealth rules as volume, dimensions, keep-ins,
        move budget and aerodynamics allow (least squares on the rule violations; no radar solve).
        No rule is allowed to end farther from its limit than it starts. Rules still violated afterwards are relaxed to the value reached (less ``hold_slack`` of the
        progress made), so the radar descent holds them there instead of fighting an infeasible
        constraint. Returns the restored design."""
        d = self.design
        lo, span = d.lower, np.where(d.scale > 0, d.scale, 1.0)
        to_theta = lambda t: lo + np.asarray(t) * span  # noqa: E731
        t0 = (np.asarray(theta_start, float) - lo) / span
        self.relax = np.zeros(self.rule.n)

        def fun(t):
            v, g = self._gap(jnp.asarray(to_theta(t)))
            return float(v), np.asarray(g) * span

        constraints = []
        if self.base_names:
            constraints.append(dict(type="ineq", fun=lambda t: np.asarray(self._base(jnp.asarray(to_theta(t)))),
                                    jac=lambda t: np.asarray(self._base_jac(jnp.asarray(to_theta(t)))) * span[None, :]))
        # no rule may end farther from its limit than it starts
        # (rules no variable can change, e.g. the cant of a centreline fin, are left out: a constraint
        # row with no gradient stalls SLSQP; the floor sits a little below the start so it is not active there)
        c_start = np.asarray(self._rule_c(jnp.asarray(to_theta(t0))))
        j_start = np.asarray(self._rule_jac(jnp.asarray(to_theta(t0)))) * span[None, :]
        live = np.where(np.linalg.norm(j_start, axis=1) > 1e-9)[0]
        floor = (np.minimum(c_start, 0.0) - 0.02 * np.abs(c_start) - 1e-3)[live]
        if len(live):
            constraints.append(dict(
                type="ineq", fun=lambda t: np.asarray(self._rule_c(jnp.asarray(to_theta(t))))[live] - floor,
                jac=lambda t: (np.asarray(self._rule_jac(jnp.asarray(to_theta(t)))) * span[None, :])[live]))
        gap0 = fun(t0)[0]
        res = minimize(fun, t0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * d.n, constraints=constraints,
                       options=dict(maxiter=int(max_iterations), ftol=1e-9))
        theta = np.clip(to_theta(res.x), d.lower, d.upper)
        b = np.asarray(self._base(jnp.asarray(theta))) if self.base_names else np.zeros(0)
        if (b.size and b.min() < -1e-3) or fun((theta - lo) / span)[0] > gap0:
            self.log(f"rule restoration discarded ({res.message}; least base constraint {b.min() if b.size else 0.0:+.2e})")
            theta = np.asarray(theta_start, float)  # restoration broke another constraint or gained nothing
        c = np.asarray(self._rule_c(jnp.asarray(theta)))
        # an unreachable rule is held near the value reached: the radar descent may give back
        # ``hold_slack`` of the progress restoration made on it, so it is not pinned on every such rule at once
        c_start = np.asarray(self._rule_c(jnp.asarray(np.asarray(theta_start, float))))
        slack = np.maximum(2e-3, self.hold_slack * np.maximum(c - c_start, 0.0))
        self.relax = np.where(c < -1e-3, c - slack, 0.0)
        held = [n for n, r in zip(self.rule.names, self.relax) if r < 0]
        self.log(f"rule restoration: violation {gap0:.4g} to {fun((theta - lo) / span)[0]:.4g}; "
                 f"{self.rule.n - len(held)} of {self.rule.n} rule items met"
                 + (f"; held at best reachable value: {', '.join(held)}" if held else ""))
        return theta

    def apply_rules(self, out_dir: Path, union: bool = False) -> dict:
        """Reshape the aircraft to the hard stealth rules only (restoration, no radar descent) and
        write ``rules_applied.step``, ``rules.json`` (every rule before and after), ``theta.npy`` and
        ``deviation.png`` into ``out_dir``. Returns the content of ``rules.json``. The STEP holds the
        watertight closed bodies (fuselage, wings, tails) as they overlap; ``union`` unites them into one solid."""
        d, cfg = self.design, self.cfg
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        x0 = np.asarray(d.apply_jit(jnp.zeros(d.n)))
        before = self.rule.report(x0)
        theta = self.restore_rules(np.clip(d.theta0, d.lower, d.upper))
        np.save(out / "theta.npy", theta)
        x = np.asarray(d.apply_jit(jnp.asarray(theta)))
        after = self.rule.report(x, self.relax)
        unit = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}[cfg.length_unit]
        g = self.geom.report(x)
        c = np.asarray(self._base(jnp.asarray(theta))) if self.base_names else np.zeros(0)
        info = dict(
            rules=[dict(rule=b["rule"], limit=b["limit"], original=b["value"], applied=a["value"], met=a["met"],
                        held_at_best=a["held_at_best"]) for b, a in zip(before, after)],
            rules_met=sum(a["met"] for a in after), rules_total=len(after), stores_removed=self.stores_removed,
            notes=self.geom.notes + self.rule.notes,
            volume_ratio=g["volume_ratio"], dimension_change=g["dimension_change"], max_move_mm=g["max_move"] * unit,
            aero_before=self.aero.report(x0), aero_after=self.aero.report(x),
            held_constraints={n: float(v) for n, v in zip(self.base_names, c)},
            design_variables={n: float(v) for n, v in zip(d.names, theta)},
        )
        (out / "rules.json").write_text(json.dumps(info, indent=2))
        self.geom.save_deviation_map(x, out / "deviation.png", unit, "mm")
        # closed bodies first (seconds); uniting them into one solid can take very long on a full aircraft
        d.export_step(theta, out / "rules_applied.step", fuse=bool(union))
        return info

    def _goal_values(self, baseline_mean: Optional[float]) -> dict:
        g = self.cfg.goal
        mean = [v for v in (g.mean_dbsm, None if g.reduction_db is None or baseline_mean is None
                            else baseline_mean - abs(g.reduction_db)) if v is not None]
        return dict(mean_dbsm=min(mean) if mean else None, max_dbsm=g.peak_dbsm)

    @staticmethod
    def _meets(goal: dict, rcs: dict) -> bool:
        return all(v is None or rcs[k] <= v + 1e-9 for k, v in goal.items())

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
        if self.enforce:
            theta_start = self.restore_rules(theta_start)
        goal = None
        if cfg.goal.active:
            base_mean = self.rcs.evaluate(np.asarray(d.apply_jit(jnp.zeros(d.n))))["mean_dbsm"] \
                if cfg.goal.reduction_db is not None else None
            goal = self._goal_values(base_mean)
            self.log("RCS goal: " + ", ".join(f"{k} <= {v:.2f}" for k, v in goal.items() if v is not None))

        def fun(t):
            J, g = self.objective(to_theta(t))
            rec = self.history[-1]
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if goal is not None and rec["min_constraint"] > -1e-3 and self._meets(goal, rec):
                raise _GoalMet(len(self.history) - 1)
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
        success, message, nit, goal_eval = False, "", it["n"], None
        try:
            res = minimize(fun, (theta_start - lo) / span, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * d.n,
                           constraints=constraints, callback=callback,
                           options=dict(maxiter=int(max_iterations or cfg.max_iterations), ftol=1e-5))
            theta = np.clip(to_theta(res.x), d.lower, d.upper)
            success, message, nit = bool(res.success), str(res.message), int(res.nit)
        except _GoalMet as hit:
            goal_eval = int(hit.args[0])
            theta = self._thetas[goal_eval]
            success, message, nit = True, f"RCS goal met at evaluation {goal_eval}", it["n"]
            self.log(message)
        # SLSQP may stop on an infeasible or worse point: fall back to the best feasible design it evaluated
        tol = 1e-3
        last = self.history[goal_eval]["J"] if goal_eval is not None else self.objective(theta)[0]
        c = np.asarray(self._cons(jnp.asarray(theta))) if self.names else np.zeros(0)
        ok = [i for i, h in enumerate(self.history) if h["min_constraint"] > -tol]
        if ok and goal_eval is None:
            best = min(ok, key=lambda i: self.history[i]["J"])
            if (c.size and c.min() < -tol) or self.history[best]["J"] < last - 1e-9:
                theta = self._thetas[best]
                c = np.asarray(self._cons(jnp.asarray(theta))) if self.names else np.zeros(0)
                self.log(f"using evaluation {best}, the best design that meets every constraint")
        x = np.asarray(d.apply_jit(jnp.asarray(theta)))

        hard = None
        if verify:  # report with the hard lit / shadow switch, not the smoothed one used for gradients
            solver = cfg.solver.model_copy(update=dict(shadow_width=0.0))
            hard = RcsObjective(self.model, cfg, self.frame, solver, self.edge_lines)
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
        result = OptimizationResult(theta, x, baseline, final, self.history, success, message,
                                    nit, len(self.history), time.time() - t_start, files)
        goal_report = None
        if cfg.goal.active:
            # judged on the final hard-shadow numbers, against the original aircraft's hard-shadow mean
            target = self._goal_values(baseline["rcs"]["mean_dbsm"])
            goal_report = dict(target=target, achieved={k: final["rcs"][k] for k in target},
                               met=self._meets(target, final["rcs"]))
            self.log("RCS goal " + ("met" if goal_report["met"] else "NOT met") + ": "
                     + ", ".join(f"{k} {final['rcs'][k]:.2f} (goal {v:.2f})" for k, v in target.items() if v is not None))
        result.goal = goal_report
        summary = dict(success=result.success, message=result.message, iterations=result.iterations,
                       evaluations=result.evaluations, seconds=result.seconds, feasible=bool(c.size == 0 or c.min() > -1e-3),
                       rcs_change_db=result.rcs_change_db, goal=goal_report,
                       rules_met=sum(r["met"] for r in final["rules"]), rules_total=len(final["rules"]),
                       rules_held_at_best=[r["rule"] for r in final["rules"] if r["held_at_best"]],
                       stores_removed=self.stores_removed,
                       boundary_notes=list(self.rcs.engine.problem.notes), notes=self.geom.notes + self.rule.notes,
                       baseline=_slim(baseline), final=_slim(final),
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


def _densify(lines, step: float, frame) -> np.ndarray:
    """Points every ``step`` [model units] along the polylines ``lines`` (body axes), in model axes."""
    out = []
    for line in lines:
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        q = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1] / max(step, 1e-300))) + 1, 2))
        out.append(np.stack([np.interp(q, s, line[:, k]) for k in range(3)], 1))
    return frame.to_model(np.concatenate(out))


def _slim(state: dict) -> dict:
    s = dict(state)
    s["rcs"] = {k: v for k, v in state["rcs"].items() if k != "per_angle_dbsm"}
    return s
