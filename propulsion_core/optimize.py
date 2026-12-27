"""Cycle optimisation with SciPy, driven by exact JAX gradients.

Variables are scaled to [0, 1] by their bounds. SLSQP receives the
constraints and their Jacobian directly; L-BFGS-B folds them into a
quadratic penalty that is tightened over a few outer rounds.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .cycle import Architecture, _cycle, analyze, full_params
from .cycle_jax import freeze_precooler

# objective key -> +1 minimise, -1 maximise
OBJECTIVES = {"tsfc": 1, "fuel_flow": 1, "fan_diameter": 1, "mdot": 1,
              "specific_thrust": -1, "thrust": -1, "eta_overall": -1,
              "eta_thermal": -1}

DEFAULT_BOUNDS = {
    "opr": (8.0, 60.0), "fpr": (1.2, 6.0), "fpr3": (1.1, 3.0),
    "bpr": (0.1, 15.0), "bpr3": (0.0, 1.5), "tt4": (1200.0, 2100.0),
    "tt7": (1500.0, 2300.0), "mixer_pt_ratio": (0.9, 1.1), "m6": (0.2, 0.6),
    "mdot": (5.0, 1000.0), "vabi": (0.3, 1.0),
}


def implicit_constraints(arch: Architecture) -> list[tuple[str, float | None, float | None]]:
    """Limits that keep the cycle physical; always applied."""
    c = [("f", 0.005, None), ("npr9", 1.1, None)]
    if arch.bpr_input:
        c += [("m6", 0.15, 0.8), ("vabi_choke", None, 0.98)]
    elif arch.mixed:
        c += [("bpr", 0.05, None), ("m16", 0.15, 0.85)]
    else:
        c += [("npr19", 1.1, None)]
    if arch.streams == 3:
        c += [("npr39", 1.1, None), ("fpr_split", 1.15, None)]
    c += [("pi_c", 1.5, None)]
    return c


def optimize(arch: Architecture, params: dict | None = None,
             variables: dict[str, tuple[float, float]] | list[str] | None = None,
             objective: str | dict[str, float] = "tsfc",
             constraints: list[tuple[str, float | None, float | None]] | None = None,
             method: str = "SLSQP", maxiter: int = 200, tol: float = 1e-9) -> dict:
    """Optimise cycle variables.

    variables    names (default bounds) or {name: (lo, hi)}
    objective    a key of OBJECTIVES, or {key: weight} for a weighted sum of
                 the objectives, each normalised by its starting value
    constraints  [(output_key, lower|None, upper|None)]
    method       "SLSQP" or "L-BFGS-B"
    """
    method = {"slsqp": "SLSQP", "l-bfgs-b": "L-BFGS-B", "lbfgsb": "L-BFGS-B"}.get(
        method.lower(), method)
    if method not in ("SLSQP", "L-BFGS-B"):
        raise ValueError("method must be SLSQP or L-BFGS-B")
    p0 = full_params(params)
    if variables is None:
        variables = ["opr", "fpr", "tt4"] + (["bpr"] if arch.bpr_input or not arch.mixed else []) + (
            ["fpr3", "bpr3"] if arch.streams == 3 else [])
    if not isinstance(variables, dict):
        variables = {n: DEFAULT_BOUNDS[n] for n in variables}
    names = list(variables)
    for n in names:
        if n not in p0:
            raise KeyError(f"unknown variable {n}")
    lo = np.array([variables[n][0] for n in names], float)
    hi = np.array([variables[n][1] for n in names], float)
    if np.any(hi <= lo):
        raise ValueError("each variable needs upper bound > lower bound")
    weights = {objective: 1.0} if isinstance(objective, str) else dict(objective)
    for k in weights:
        if k not in OBJECTIVES:
            raise KeyError(f"unknown objective {k}; choose from {sorted(OBJECTIVES)}")
    cons = list(constraints or []) + implicit_constraints(arch)

    base = {k: jnp.asarray(v) for k, v in freeze_precooler(arch, p0).items()}
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    def outputs(z):
        x = lo_j + z * (hi_j - lo_j)
        p = dict(base)
        for i, n in enumerate(names):
            p[n] = x[i]
        o = _cycle(arch, p)
        o["fpr_split"] = p["fpr"] / p["fpr3"]
        return o

    start = analyze(arch, p0)
    ref = {k: abs(start[k]) if np.isfinite(start[k]) and start[k] != 0 else 1.0
           for k in weights}

    def obj(z):
        o = outputs(z)
        return sum(w * OBJECTIVES[k] * o[k] / ref[k] for k, w in weights.items())

    def cons_vec(z):
        """All constraints as g(z) >= 0, each scaled by its limit."""
        o = outputs(z)
        g = []
        for key, lower, upper in cons:
            if lower is not None:
                g.append((o[key] - lower) / max(abs(lower), 1e-3))
            if upper is not None:
                g.append((upper - o[key]) / max(abs(upper), 1e-3))
        return jnp.stack(g)

    obj_vg = jax.jit(jax.value_and_grad(obj))
    cons_f = jax.jit(cons_vec)
    cons_j = jax.jit(jax.jacfwd(cons_vec))

    x0 = np.array([p0[n] for n in names])
    z0 = np.clip((x0 - lo) / (hi - lo), 0.0, 1.0)
    history: list[dict] = []
    nfev = [0]

    def safe(v, g, big=1e6):
        v = float(v)
        g = np.asarray(g, float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return big, np.zeros_like(g)
        return v, g

    def record(z):
        x = lo + np.asarray(z) * (hi - lo)
        history.append({"x": x.tolist(), "objective": float(obj_vg(jnp.asarray(z))[0])})

    t_start = time.perf_counter()
    if method == "SLSQP":
        def fun(z):
            nfev[0] += 1
            return safe(*obj_vg(jnp.asarray(z)))

        res = minimize(
            fun, z0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * len(names),
            constraints=[{"type": "ineq",
                          "fun": lambda z: np.nan_to_num(np.asarray(cons_f(jnp.asarray(z))), nan=-1e3),
                          "jac": lambda z: np.nan_to_num(np.asarray(cons_j(jnp.asarray(z))))}],
            callback=record, options={"maxiter": maxiter, "ftol": tol})
        z = res.x
        msg, ok, nit = res.message, bool(res.success), int(res.nit)
    else:
        def pen(z, mu):
            g = cons_vec(z)
            return obj(z) + mu * jnp.sum(jnp.minimum(g, 0.0) ** 2)

        pen_vg = jax.jit(jax.value_and_grad(pen))
        z, nit, mu = z0, 0, 10.0
        for _ in range(7):
            def fun(zz, mu=mu):
                nfev[0] += 1
                return safe(*pen_vg(jnp.asarray(zz), mu))

            res = minimize(fun, z, jac=True, method="L-BFGS-B",
                           bounds=[(0.0, 1.0)] * len(names), callback=record,
                           options={"maxiter": maxiter, "ftol": tol, "gtol": 1e-10})
            z, nit = res.x, nit + int(res.nit)
            if float(jnp.min(cons_f(jnp.asarray(z)))) > -1e-5:
                break
            mu *= 10.0
        msg, ok = res.message, bool(res.success)
    elapsed = time.perf_counter() - t_start

    x = lo + np.clip(z, 0.0, 1.0) * (hi - lo)
    p_opt = dict(p0)
    p_opt.update({n: float(v) for n, v in zip(names, x)})
    final = analyze(arch, p_opt)
    g = np.asarray(cons_f(jnp.asarray(z)))
    feasible = bool(np.all(g > -1e-4))
    return {
        "method": method, "success": ok and feasible, "feasible": feasible,
        "message": str(msg), "iterations": nit, "evaluations": nfev[0],
        "seconds": elapsed,
        "variables": {n: float(v) for n, v in zip(names, x)},
        "at_bound": [n for n, zz in zip(names, z) if zz < 1e-6 or zz > 1 - 1e-6],
        "params": p_opt, "start": start, "result": final,
        "max_constraint_violation": float(max(0.0, -g.min())),
        "history": history,
    }
