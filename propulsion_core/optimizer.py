"""Gradient-based auto-balancer.

``auto_balance_engine`` takes an engine that may violate the surge / stall
loading limit or the VABI pressure match and moves it to the nearest good
design: it adjusts fan pressure ratio, FPR3, the VABI open fraction, the inlet
hub-to-tip ratio and the stage work splits so that every compressor stage has
psi <= psi_max and the mixer balances, while minimising TSFC or frontal area
at the user's target thrust.

The objective and constraints are one JAX function (cycle -> throughflow), so
``scipy.optimize.minimize`` runs with ``jac=True`` on ``jax.value_and_grad``
for both SLSQP (constraint Jacobian from ``jax.jacfwd``) and L-BFGS-B
(constraints as a quadratic penalty). Stage counts are integers, so they sit
outside the gradient loop: if the loading limit cannot be met with the current
counts, a stage is added to the offending compressor and the search repeats.
"""
from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .cycle_jax import Architecture, _cycle, full_params
from .sizing import size_engine
from .throughflow_jax import Layout, throughflow

OBJECTIVES = ("tsfc", "frontal_area")
BOUNDS = {"fpr": (1.15, 6.0), "fpr3": (1.1, 3.5), "vabi": (0.3, 1.0), "htr_fan": (0.25, 0.6),
          "bpr": (0.05, 15.0), "opr": (8.0, 60.0), "tt4": (1200.0, 2100.0), "bpr3": (0.0, 1.5)}
LOGIT = 1.2                        # work-split logits live in [-LOGIT, LOGIT]
COMPRESSORS = ("fan_front", "fan_rear", "hpc")
STAGE_KEY = {"fan_front": None, "fan_rear": "fan_stages", "hpc": "hpc_stages"}
STAGE_CAP = {"fan_front": 6, "fan_rear": 5, "hpc": 20}


def _stage_option(arch: Architecture, comp: str) -> str:
    if comp == "fan_front":
        return "adaptive_fan_stages" if arch.streams == 3 else "fan_stages"
    return STAGE_KEY[comp]


def auto_balance(arch: Architecture, params: dict | None = None, options: dict | None = None,
                 objective: str = "tsfc", method: str = "SLSQP", psi_max: float = 0.42,
                 variables: list[str] | None = None, balance_work_split: bool = True,
                 allow_stage_changes: bool = True, maxiter: int = 300,
                 limits: dict | None = None) -> dict:
    """Balance a design given as (architecture, cycle parameters, sizing options).

    Returns dict(params, options, before, after, changes, violations_before,
    violations_after, feasible, ...). ``options`` carries the stage counts and
    ``work_split`` to pass straight back to ``design_point`` / ``size_engine``.

    ``limits`` adds thermal limits: ``{"tt4": K}`` caps the turbine inlet
    temperature and ``{"tt3": K}`` the compressor delivery temperature. TIT and
    OPR then join the variables, so the balancer may lower them.
    """
    limits = {k: float(v) for k, v in (limits or {}).items() if v is not None}
    if set(limits) - {"tt4", "tt3"}:
        raise KeyError(f"limits can be set on tt4 and tt3, not {sorted(set(limits) - {'tt4', 'tt3'})}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    method = {"slsqp": "SLSQP", "l-bfgs-b": "L-BFGS-B", "lbfgsb": "L-BFGS-B"}.get(method.lower(), method)
    if method not in ("SLSQP", "L-BFGS-B"):
        raise ValueError("method must be SLSQP or L-BFGS-B")
    p0 = full_params(params)
    opts = dict(options or {})
    three = arch.streams == 3
    by_mdot = arch.sizing != "thrust"
    if by_mdot:
        # hold the thrust this design delivers now; mass flow becomes the result
        from dataclasses import replace
        from .cycle_jax import analyze
        p0["thrust_req"] = analyze(arch, p0)["thrust"]
        arch = replace(arch, sizing="thrust")
    if variables is None:
        variables = ["fpr", "htr_fan"] + (["fpr3"] if three else []) + (
            ["vabi"] if three and arch.bpr_input else [])
    variables = list(variables)
    for lim, var in (("tt4", "tt4"), ("tt3", "opr")):
        if lim in limits and var not in variables:
            variables.append(var)
    for v in variables:
        if v not in BOUNDS:
            raise KeyError(f"cannot balance with '{v}'; choose from {sorted(BOUNDS)}")

    from .cycle_jax import freeze_precooler
    precool = {k: p0[k] for k in ("precool_auto", "dt_precool")}
    p0 = freeze_precooler(arch, p0)          # searched frozen, reported automatic again

    t_start = time.perf_counter()
    rounds, stage_changes = [], []
    p_cur, res = dict(p0), None
    geom0 = size_engine(arch, p0, options=opts)
    for _ in range(8):
        geom = size_engine(arch, p_cur, options={**opts, "work_split": None})
        res = _solve(arch, p_cur, geom, variables, objective, method, psi_max,
                     balance_work_split, maxiter, early_exit=allow_stage_changes, limits=limits)
        rounds.append(dict(stages=geom["layout"][1:4], iterations=res["iterations"],
                           evaluations=res["evaluations"], feasible=res["feasible"],
                           objective=res["objective"]))
        if res["feasible"] or not allow_stage_changes:
            break
        added = False
        for comp, psi in res["psi"].items():
            if psi and max(psi) > psi_max * (1 + 2e-3):
                key = _stage_option(arch, comp)
                n = len(psi)
                if n < STAGE_CAP[comp]:
                    opts[key] = n + 1
                    stage_changes.append(f"{key}: {n} -> {n + 1}")
                    added = True
        if not added:
            break

    lay = res["layout"]
    opts_out = {**opts, "work_split": res["work_split"]}
    names = {"fan_front": _stage_option(arch, "fan_front"), "fan_rear": "fan_stages", "hpc": "hpc_stages"}
    for comp, n in (("fan_front", lay.n_front), ("fan_rear", lay.n_rear), ("hpc", lay.n_hpc)):
        if n:
            opts_out[names[comp]] = n
    res["params"].update(precool)
    p0 = {**p0, **precool}
    before = _report(arch, p0, geom0, psi_max, limits)
    geom1 = size_engine(arch, res["params"], options=opts_out)
    after = _report(arch, res["params"], geom1, psi_max, limits)
    if by_mdot:
        res["params"]["mdot"] = after["mdot"]
    changes = {k: dict(before=p0[k], after=res["params"][k]) for k in variables
               if abs(res["params"][k] - p0[k]) > 1e-9 * max(abs(p0[k]), 1.0)}
    return dict(
        objective=objective, method=method, psi_max=psi_max,
        feasible=not after["violations"], success=bool(res["converged"]) and not after["violations"],
        message=res["message"], params=res["params"], options=opts_out,
        variables={k: res["params"][k] for k in variables + (["mdot"] if by_mdot else [])},
        changes=changes,
        stage_changes=stage_changes, work_split=res["work_split"],
        before=before, after=after, violations_before=before["violations"],
        violations_after=after["violations"], rounds=rounds,
        iterations=sum(r["iterations"] for r in rounds),
        evaluations=sum(r["evaluations"] for r in rounds),
        seconds=time.perf_counter() - t_start)


def _report(arch, p, geom, psi_max, limits=None) -> dict:
    from .cycle_jax import analyze
    o = analyze(arch, p)
    tf = geom["throughflow"]
    psi = {c: tf[c]["psi"] for c in COMPRESSORS if c in tf}
    v = []
    for c, vals in psi.items():
        hot = [i + 1 for i, x in enumerate(vals) if x > psi_max * (1 + 2e-3)]
        if hot:
            v.append(f"{c.replace('_', ' ')} stage loading above {psi_max:.2f} on stage(s) "
                     f"{', '.join(map(str, hot))} (max {max(vals):.3f})")
    v += [w for w in o["warnings"] if w.startswith("VABI") or "Mixer" in w or "cannot drive" in w]
    full = full_params(p)
    for key, label in (("tt4", "Turbine inlet temperature"), ("tt3", "Compressor delivery temperature")):
        val = full["tt4"] if key == "tt4" else o["tt3"]
        if limits and key in limits and val > limits[key] * (1 + 2e-3):
            v.append(f"{label} {val:.0f} K is above the limit of {limits[key]:.0f} K")
    return dict(tsfc_mg=o["tsfc_mg"], frontal_area=tf["frontal_area"], thrust=o["thrust"],
                tt4=full["tt4"], tt3=o["tt3"],
                mdot=o["mdot"], fan_diameter=o["fan_diameter"], specific_thrust=o["specific_thrust"],
                bpr=o["bpr"], psi=psi, psi_max={c: max(x) for c, x in psi.items()},
                m6=o.get("m6"), m16=o.get("m16"), vabi_backflow=o.get("vabi_backflow"),
                stages=dict(zip(("fan_front", "fan_rear", "hpc", "hpt", "lpt"), geom["layout"][1:])),
                violations=v)


def _solve(arch, p0, geom, variables, objective, method, psi_max, balance_split, maxiter,
           early_exit=False, limits=None) -> dict:
    layout = Layout(*geom["layout"])
    consts = {k: jnp.asarray(v) for k, v in geom["throughflow_constants"].items()}
    comps = [(c, n) for c, n in (("fan_front", layout.n_front), ("fan_rear", layout.n_rear),
                                 ("hpc", layout.n_hpc)) if n > 1 and balance_split]
    n_var = len(variables)
    n_log = sum(n for _, n in comps)
    lo = np.array([BOUNDS[v][0] for v in variables])
    hi = np.array([BOUNDS[v][1] for v in variables])
    base = {k: jnp.asarray(v) for k, v in p0.items()}
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)
    three = arch.streams == 3

    def unpack(z):
        p = dict(base)
        x = lo_j + z[:n_var] * (hi_j - lo_j)
        for i, v in enumerate(variables):
            p[v] = x[i]
        c = dict(consts)
        k = n_var
        for comp, n in comps:
            logits = (2.0 * z[k:k + n] - 1.0) * LOGIT
            c["split_" + comp] = jax.nn.softmax(logits)
            k += n
        return p, c

    def model(z):
        p, c = unpack(z)
        o = _cycle(arch, p)
        return p, o, throughflow(layout, o, p, c)

    ref = {}

    def both(z):
        _, o, tf = model(z)
        return (o["tsfc"], tf["frontal_area"]) if objective == "tsfc" else (tf["frontal_area"], o["tsfc"])

    def obj_raw(z):
        return both(z)[0]

    def cons(z):
        """Every entry must be >= 0."""
        p, o, tf = model(z)
        g = [(psi_max - tf[c]["psi"]) / psi_max for c in COMPRESSORS if c in tf]
        g.append(jnp.stack([
            (p["opr"] / p["fpr"] - 1.5) / 1.5,              # leave an HPC
            (o["npr9"] - 1.1) / 1.1,
            (o["f"] - 0.005) / 0.005,
            (tf["hpc"]["r_hub"][0] - 0.25 * tf["hpc"]["r_tip"][0]) / tf["hpc"]["r_tip"][0],
        ]))
        if three:
            g.append(jnp.stack([(p["fpr"] / p["fpr3"] - 1.15) / 1.15, (o["npr39"] - 1.1) / 1.1,
                                (p["fpr3"] - 1.1)]))
        if arch.bpr_input:
            # VABI static-pressure match: the core must enter the mixer subsonically
            # and the bypass must not push back into the turbine exit
            g.append(jnp.stack([(o["m6"] - 0.15) / 0.15, (0.8 - o["m6"]) / 0.8,
                                (0.95 - o["vabi_backflow"]) / 0.95, (0.98 - o["vabi_choke"]) / 0.98]))
        elif arch.mixed:
            g.append(jnp.stack([(o["m16"] - 0.15) / 0.15, (0.85 - o["m16"]) / 0.85,
                                (o["bpr"] - 0.05)]))
        else:
            g.append(jnp.stack([(o["npr19"] - 1.1) / 1.1]))
        for key, lim in (limits or {}).items():          # thermal limits
            g.append(jnp.stack([(lim - (p["tt4"] if key == "tt4" else o["tt3"])) / lim]))
        return jnp.concatenate([jnp.ravel(x) for x in g])

    x0 = np.array([p0[v] for v in variables])
    z0 = np.concatenate([np.clip((x0 - lo) / (hi - lo), 0.0, 1.0), 0.5 * np.ones(n_log)])
    ref["f"], ref["g"] = (abs(float(v)) or 1.0 for v in both(jnp.asarray(z0)))
    z0_j = jnp.asarray(z0)
    # Small tie-breakers keep the problem well posed where the main objective is
    # flat: 2 % weight on the other objective (hub-to-tip ratio does not change
    # TSFC at all), a weak pull towards the starting design, and equal work split.
    TIE, NEAR, EQUAL = 0.02, 1e-3, 1e-4

    def obj(z):
        f, g = both(z)
        return (f / ref["f"] + TIE * g / ref["g"] + NEAR * jnp.sum((z[:n_var] - z0_j[:n_var]) ** 2)
                + EQUAL * jnp.sum((z[n_var:] - 0.5) ** 2))

    obj_vg = jax.jit(jax.value_and_grad(obj))
    cons_f = jax.jit(cons)
    cons_j = jax.jit(jax.jacfwd(cons))
    bounds = [(0.0, 1.0)] * len(z0)
    nfev = [0]

    def safe(v, g):
        v, g = float(v), np.asarray(g, float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e6, np.zeros_like(g)
        return v, g

    def finish(z, nit, msg, conv):
        z = np.clip(z, 0.0, 1.0)
        zj = jnp.asarray(z)
        p, c = unpack(zj)
        _, o, tf = model(zj)
        g = np.asarray(cons_f(zj))
        params = dict(p0)
        params.update({v: float(p[v]) for v in variables})
        split = {comp: np.asarray(c["split_" + comp]).tolist() for comp, _ in comps}
        ok = bool(np.all(np.isfinite(g)) and g.min() > -2e-3)
        return dict(params=params, work_split=split or None, layout=layout,
                    psi={cmp: np.asarray(tf[cmp]["psi"]).tolist() for cmp in COMPRESSORS if cmp in tf},
                    feasible=ok, objective=float(obj_raw(zj)), iterations=nit,
                    evaluations=nfev[0], message=msg, converged=conv and ok)

    # ---- phase 1: restore feasibility (smallest move that removes every violation)
    feas_vg = jax.jit(jax.value_and_grad(
        lambda z: 1e3 * jnp.sum(jnp.minimum(cons(z), 0.0) ** 2)
        + NEAR * jnp.sum((z[:n_var] - z0_j[:n_var]) ** 2) + EQUAL * jnp.sum((z[n_var:] - 0.5) ** 2)))

    def fun1(z):
        nfev[0] += 1
        return safe(*feas_vg(jnp.asarray(z)))

    r1 = minimize(fun1, z0, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-12})
    z1, nit1 = r1.x, int(r1.nit)
    start = finish(z1, nit1, "feasibility restored", True)
    if not start["feasible"] and early_exit:
        start["message"] = "loading or mixer limits cannot be met with these stage counts"
        return start

    # ---- phase 2: minimise the objective from the feasible point
    z0 = z1
    if method == "SLSQP":
        def fun(z):
            nfev[0] += 1
            return safe(*obj_vg(jnp.asarray(z)))

        r = minimize(fun, z0, jac=True, method="SLSQP", bounds=bounds,
                     constraints=[{"type": "ineq",
                                   "fun": lambda z: np.nan_to_num(np.asarray(cons_f(jnp.asarray(z))), nan=-1e3),
                                   "jac": lambda z: np.nan_to_num(np.asarray(cons_j(jnp.asarray(z))))}],
                     options={"maxiter": maxiter, "ftol": 1e-10})
        z, nit, msg, conv = r.x, int(r.nit), str(r.message), bool(r.success)
    else:
        pen_vg = jax.jit(jax.value_and_grad(
            lambda z, mu: obj(z) + mu * jnp.sum(jnp.minimum(cons(z), 0.0) ** 2)))
        z, nit, mu = z0, 0, 10.0
        for _ in range(8):
            def fun(zz, mu=mu):
                nfev[0] += 1
                return safe(*pen_vg(jnp.asarray(zz), mu))

            r = minimize(fun, z, jac=True, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-10})
            z, nit = r.x, nit + int(r.nit)
            if float(jnp.min(cons_f(jnp.asarray(z)))) > -1e-4:
                break
            mu *= 10.0
        msg, conv = str(r.message), bool(r.success)

    out = finish(z, nit + nit1, msg, conv)
    if not out["feasible"] and start["feasible"]:
        # the search left the feasible region and did not return: keep the restored design
        start.update(iterations=nit + nit1, evaluations=nfev[0],
                     message="kept the feasibility-restored design; " + msg, converged=False)
        return start
    if out["feasible"] and start["feasible"] and out["objective"] > start["objective"]:
        return start            # a failed line search ended above its starting point
    return out


def auto_balance_engine(spec, objective: str = "tsfc", method: str = "SLSQP",
                        psi_max: float = 0.42, **kw) -> dict:
    """Balance an ``EngineSpec``. Returns the report of ``auto_balance`` plus
    ``spec``: a new, validated EngineSpec with the balanced fan pressure ratio,
    FPR3, VABI fraction, hub-to-tip ratio, stage counts and work splits."""
    from .schemas import EngineArchitecture, EngineSpec

    arch, p, opts = spec.to_cycle()
    out = auto_balance(arch, p, opts, objective, method, psi_max, **kw)
    q, o = out["params"], out["options"]
    three = spec.architecture is EngineArchitecture.THREE_STREAM
    ws = out["work_split"] or {}
    names = {"fan_front": "adaptive" if three else "fan", "fan_rear": "fan", "hpc": "hpc"}
    upd = dict(fpr=q["fpr"], hub_tip_ratio=q["htr_fan"], bpr1=q["bpr"], opr=q["opr"], tit_k=q["tt4"],
               hpc_stages=o.get("hpc_stages"), fan_stages=o.get("fan_stages"),
               stage_work_split={names[k]: v for k, v in ws.items()})
    if three:
        upd.update(fpr3=q["fpr3"], vabi_open=min(q["vabi"], 1.0), bpr3=q["bpr3"],
                   adaptive_fan_stages=o.get("adaptive_fan_stages"))
    data = {**spec.model_dump(mode="json"), **upd}
    out["spec"] = EngineSpec(**data)
    return out
