"""Stage 5a: stress-constrained SIMP topology optimisation of every rib and spar web.

Per plate (see ``domain.py`` for the design domain and loads):

    design variables  ->  frozen cells set solid  ->  Helmholtz PDE filter
    ->  smoothed Heaviside projection  ->  additive overhang filter
    ->  SIMP stiffness  ->  plane-stress solve per load case

    minimise    sum over load cases of compliance
    subject to  kept fraction of the plate <= 1 - target mass reduction
                p-norm of (von Mises x required safety factor / yield) <= 1

solved with the Method of Moving Asymptotes; all sensitivities come from JAX
reverse-mode differentiation (float64).

CLI:  python -m structural_packaging.topopt.simp config.json --out out/
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..schemas import PipelineConfig
from . import fem
from .domain import GROUP_BITS, FeaData, PlateDomain, build_domains

FORMAT, VERSION = "nurbs-cad.topopt", 1
EMIN = 1e-6


def plate_parameters(cfg: PipelineConfig) -> dict:
    ts, mat, mf = cfg.topopt, cfg.material, cfg.manufacturing
    return {
        "E": mat.youngs_modulus, "nu": mat.poisson_ratio, "yield": mat.yield_strength,
        "penal": ts.penal, "iterations": ts.iterations, "beta_max": ts.beta_max,
        "filter_radius": ts.filter_radius, "min_strut": mf.min_strut_thickness,
        "volume_fraction": ts.volume_fraction if ts.volume_fraction is not None
        else 1.0 - mf.target_mass_reduction,
        "stress": ts.stress_constraint, "stress_p": ts.stress_p, "move": ts.move,
        "solver": ts.solver,
        "overhang_width": max(1, int(round(1.0 / math.tan(math.radians(mf.overhang_angle_deg))))),
    }


def _layers(a, build):
    """View a (nx, ny) field as (layer, across), first layer at the build plate."""
    axis, sign = build
    b = a if axis == 0 else a.T
    return b if sign > 0 else b[::-1]


def _unlayers(b, build):
    axis, sign = build
    a = b if sign > 0 else b[::-1]
    return a if axis == 0 else a.T


def make_model(dom: PlateDomain, par: dict):
    """JAX functions of one plate: physical density, compliance, stress measure, volume."""
    import jax
    import jax.numpy as jnp
    from . import filters

    nx, ny = dom.active.shape
    design = dom.design
    didx = jnp.asarray(np.flatnonzero(design))
    active, frozen = jnp.asarray(dom.active), jnp.asarray(dom.frozen)
    ci, cj = jnp.asarray(dom.cells[:, 0]), jnp.asarray(dom.cells[:, 1])
    radius = par["filter_radius"] or max(par["min_strut"], 2.5 * dom.h)
    sym = filters.helmholtz_symbol((nx, ny), radius / dom.h)
    weight = jnp.maximum(filters.helmholtz(jnp.asarray(dom.active, float), sym), 1e-3)

    build = dom.build
    if build is not None:
        act_l = _layers(dom.active, build)
        w = par["overhang_width"]
        below = np.zeros_like(act_l)
        padded = np.pad(act_l[:-1], ((0, 0), (w, w)))
        below[1:] = sum(padded[:, k:k + act_l.shape[1]] for k in range(2 * w + 1)) > 0
        exempt_l = jnp.asarray(act_l & ~below)       # rests on a plate edge
        frozen_l = jnp.asarray(_layers(dom.frozen, build))

    KE = fem.q4_stiffness(par["nu"])
    ndof = 2 * len(dom.node_ij)
    solve = fem.make_solver(dom.edof, KE, ndof, dom.fixed, par["solver"])
    edof = jnp.asarray(dom.edof)
    F = jnp.asarray(dom.loads)
    S = jnp.asarray(par["E"] * fem.plane_stress_matrix(par["nu"]) @ fem.q4_centre_strain(dom.h))
    edesign = jnp.asarray(design[dom.cells[:, 0], dom.cells[:, 1]])
    nde = int(design.sum())
    scale = jnp.asarray(1.0 / dom.allowable)[:, None]          # 1 / allowable per case
    Et = par["E"] * dom.thickness
    P = par["stress_p"]

    @jax.jit
    def physical(x, beta):
        rho = jnp.zeros(nx * ny).at[didx].set(x).reshape(nx, ny)
        rho = jnp.where(frozen, 1.0, rho)
        rho = filters.helmholtz(rho, sym) / weight
        rho = filters.project(jnp.clip(rho, 0.0, 1.0), beta)
        rho = jnp.where(frozen, 1.0, jnp.where(active, rho, 0.0))
        if build is not None:
            lay = filters.overhang(_layers(rho, build), frozen_l, exempt_l,
                                   par["overhang_width"])
            rho = jnp.where(active, _unlayers(lay, build), 0.0)
        return rho

    @jax.jit
    def moduli(x, beta):
        xe = physical(x, beta)[ci, cj]
        return xe, Et * (EMIN + (1 - EMIN) * xe ** par["penal"])

    # the solve stays outside jit: its host callback then runs in the calling thread
    def state(x, beta):
        xe, E = moduli(x, beta)
        return xe, solve(E, F)

    def compliance(x, beta):
        _, U = state(x, beta)
        return jnp.sum(F * U)

    @jax.jit
    def utilisation(xe, U):
        """Relaxed von Mises / allowable per case and element."""
        s = jnp.einsum("ij,cej->cei", S, U[:, edof])
        vm = jnp.sqrt(s[..., 0] ** 2 - s[..., 0] * s[..., 1] + s[..., 1] ** 2
                      + 3 * s[..., 2] ** 2 + 1e-6)
        return jnp.sqrt(xe)[None, :] * vm * scale

    @jax.jit
    def aggregate(xe, U):
        r = jnp.where(edesign[None, :], utilisation(xe, U), 0.0)
        return (jnp.sum(r ** P) / max(nde * F.shape[0], 1)) ** (1.0 / P), jnp.max(r)

    def stress(x, beta):
        return aggregate(*state(x, beta))

    @jax.jit
    def volume(x, beta):
        return jnp.sum(physical(x, beta)) / dom.active.sum()

    return {
        "n": nde, "physical": physical,
        "compliance": jax.value_and_grad(compliance),
        "stress": jax.value_and_grad(stress, has_aux=True),
        "volume": jax.jit(jax.value_and_grad(volume)),
        "state": state, "utilisation": utilisation,
        "edesign": np.asarray(edesign),
    }


def optimise_plate(dom: PlateDomain, par: dict) -> dict:
    """Optimise one plate; returns the physical density (nx, ny) and a record."""
    import jax.numpy as jnp
    from .mma import MMA

    rec = {"id": dom.plate_id, "family": dom.family, "station": dom.station,
           "cell_size": dom.h, "cells": int(dom.active.sum()),
           "frozen_cells": {g: int(((dom.groups & b) > 0).sum()) for g, b in GROUP_BITS.items()},
           "frozen_fraction": float(dom.frozen.sum() / dom.active.sum()),
           "overhang_axis": None if dom.build is None else
           ("-" if dom.build[1] < 0 else "+") + "uv"[dom.build[0]], **dom.info}
    solid = np.where(dom.active, 1.0, 0.0)
    nd = int(dom.design.sum())
    if nd == 0 or not np.abs(dom.loads).max() > 0:
        rec.update({"optimised": False, "volume_fraction": 1.0, "reason":
                    "no design cells" if nd == 0 else "no load on this plate"})
        return {"density": solid, "record": rec}

    model = make_model(dom, par)
    ff = rec["frozen_fraction"]
    vf = max(par["volume_fraction"], ff + 0.12 * (1 - ff))
    if vf > par["volume_fraction"] + 1e-9:
        rec["volume_note"] = "frozen interfaces exceed the target; kept fraction raised"
    one = jnp.ones(nd)
    c0, _ = model["compliance"](one, 1.0)
    c0 = float(c0)
    xe1, U1 = model["state"](one, 1.0)
    util1 = float(np.asarray(model["utilisation"](xe1, U1))[:, model["edesign"]].max())
    limit = max(1.0, util1)
    if util1 > 1.0:
        rec["stress_note"] = ("the solid plate already exceeds the allowable in this model; "
                              "the limit is set to its own peak")

    x = np.full(nd, np.clip((vf - ff) / max(1 - ff, 1e-9), 0.05, 1.0))
    m = 2 if par["stress"] else 1
    opt = MMA(nd, m, 1e-3, 1.0, par["move"])
    its = par["iterations"]
    betas = [1.0]
    while betas[-1] < par["beta_max"]:
        betas.append(min(2 * betas[-1], par["beta_max"]))
    first = int(0.4 * its) if len(betas) > 1 else its
    step = max(1, (its - first) // max(len(betas) - 1, 1))
    cn, history = 1.0, []
    for it in range(its):
        beta = betas[0] if it < first else betas[min(1 + (it - first) // step, len(betas) - 1)]
        c, dc = model["compliance"](jnp.asarray(x), beta)
        v, dv = model["volume"](jnp.asarray(x), beta)
        f = [float(v) / vf - 1.0]
        df = [np.asarray(dv) / vf]
        peak = None
        if par["stress"]:
            (pn, peak), dpn = model["stress"](jnp.asarray(x), beta)
            pn, peak = float(pn), float(peak)
            cn = peak / pn if it == 0 else 0.5 * cn + 0.5 * peak / max(pn, 1e-30)
            f.append(cn * pn / limit - 1.0)
            df.append(cn * np.asarray(dpn) / limit)
        history.append({"iteration": it, "beta": beta, "compliance": float(c) / c0,
                        "volume": float(v), "utilisation": peak})
        xn = opt.update(x, 10.0 * float(c) / c0, 10.0 * np.asarray(dc) / c0, f, df)
        change = float(np.abs(xn - x).max())
        x = xn
        if beta == betas[-1] and change < 5e-3:
            break

    beta = betas[-1]
    rho = np.asarray(model["physical"](jnp.asarray(x), beta))
    xe, U = model["state"](jnp.asarray(x), beta)
    util = np.asarray(model["utilisation"](xe, U))
    util_design = util[:, model["edesign"]].max(axis=1)
    c = float(jnp.sum(jnp.asarray(dom.loads) * U))
    grey = float((4 * rho * (1 - rho))[dom.active].mean())
    worst = int(util_design.argmax())
    rec.update({
        "optimised": True, "iterations": len(history), "volume_fraction": float(rho.sum() /
                                                                              dom.active.sum()),
        "volume_fraction_target": vf, "compliance_ratio": c / c0,
        "peak_utilisation": float(util_design.max()), "peak_utilisation_solid": util1,
        "utilisation_limit": limit,
        "min_safety_factor": float(par["yield"] / (util_design.max() * dom.allowable[worst]))
        if util_design.max() > 0 else None,
        "governing_case": dom.cases[worst], "greyness": grey,
        "constraints_met": bool(rho.sum() / dom.active.sum() <= vf * 1.02
                                and util_design.max() <= limit * 1.05),
        "history": history[:: max(1, len(history) // 20)] + history[-1:],
    })
    if not rec["constraints_met"]:
        rec.update({"optimised": False, "volume_fraction": 1.0,
                    "reason": "constraints not met; plate kept as built"})
        return {"density": solid, "record": rec}
    return {"density": rho, "record": rec}


def _worker(args):
    dom, par = args
    return optimise_plate(dom, par)


def run_topopt(cfg: PipelineConfig, plan, mounts: list[dict], fea: FeaData,
               out_dir: str | Path | None = None, domains: list[PlateDomain] | None = None) -> dict:
    """Optimise every plate. Returns ``{"summary", "domains", "density"}``."""
    domains = domains if domains is not None else build_domains(cfg, plan, mounts, fea)
    par = plate_parameters(cfg)
    jobs = [(d, par) for d in domains]
    workers = min(cfg.topopt.workers, len(jobs))
    if workers > 1:
        import multiprocessing as mp
        order = sorted(range(len(jobs)), key=lambda i: -int(domains[i].active.sum()))
        with mp.get_context("spawn").Pool(workers) as pool:
            done = pool.map(_worker, [jobs[i] for i in order], chunksize=1)
        results = [None] * len(jobs)
        for i, r in zip(order, done):
            results[i] = r
    else:
        results = [_worker(j) for j in jobs]

    density = {d.plate_id: r["density"] for d, r in zip(domains, results)}
    records = [r["record"] for r in results]
    rho_m = cfg.material.density
    base = sum(d.active.sum() * d.h**2 * d.thickness for d in domains) * rho_m
    kept = sum(density[d.plate_id].sum() * d.h**2 * d.thickness for d in domains) * rho_m
    opt = [r for r in records if r["optimised"]]
    summary = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(), "units": "SI",
        "method": "SIMP, Helmholtz PDE filter, Heaviside projection, "
                  "additive overhang filter, MMA; JAX float64",
        "settings": {k: v for k, v in par.items() if k not in ("E", "nu", "yield")},
        "non_design": ["OML_SKIN (outside every plate)"] + list(GROUP_BITS),
        "ok": bool(opt) and all(r["constraints_met"] for r in opt),
        "plates": len(records), "optimised_plates": len(opt),
        "web_mass_before": float(base), "web_mass_after": float(kept),
        "web_mass_reduction": float(1 - kept / base) if base > 0 else 0.0,
        "target_mass_reduction": cfg.manufacturing.target_mass_reduction,
        "min_safety_factor": min((r["min_safety_factor"] for r in opt
                                  if r.get("min_safety_factor")), default=None),
        "records": records,
        "notes": [
            "loads are the in-plane interface forces of the baseline stage-4 solution, "
            "held fixed during the optimisation",
            "stress is checked in each plate's plane-stress model on design cells; "
            "min_safety_factor is yield over the peak relaxed von Mises stress",
        ],
        "warnings": [f"{r['id']}: {r[k]}" for r in records
                     for k in ("warning", "volume_note", "stress_note") if k in r]
        + [f"{r['id']}: {r['reason']}" for r in records
           if not r["optimised"] and "constraints" in r.get("reason", "")],
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for d in domains:
            arrays[f"{d.plate_id}__density"] = density[d.plate_id].astype(np.float32)
            arrays[f"{d.plate_id}__active"] = d.active
            arrays[f"{d.plate_id}__groups"] = d.groups
            arrays[f"{d.plate_id}__grid"] = np.array([d.u0, d.v0, d.h])
        np.savez_compressed(out / "topopt_fields.npz", plates=np.array([d.plate_id for d in domains]),
                            **arrays)
        summary["files"] = {"fields": "topopt_fields.npz", "summary": "topopt_summary.json"}
        try:
            _preview(domains, density, summary, out / "topopt_density.png")
            summary["files"]["preview"] = "topopt_density.png"
        except ImportError:
            pass
        (out / "topopt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"summary": summary, "domains": domains, "density": density}


def load_density(directory: str | Path) -> dict:
    """``{plate_id: {"density", "active", "groups", "u0", "v0", "h"}}`` from a stage-5a run."""
    z = np.load(Path(directory) / "topopt_fields.npz")
    out = {}
    for pid in z["plates"]:
        u0, v0, h = z[f"{pid}__grid"]
        out[str(pid)] = {"density": z[f"{pid}__density"].astype(float),
                         "active": z[f"{pid}__active"], "groups": z[f"{pid}__groups"],
                         "u0": float(u0), "v0": float(v0), "h": float(h)}
    return out


def _preview(domains, density, summary, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = sorted(domains, key=lambda d: -int(d.design.sum()))[:6]
    fig, axes = plt.subplots(len(pick), 1, figsize=(13, 2.6 * len(pick)), squeeze=False)
    for ax, d in zip(axes[:, 0], pick):
        img = np.where(d.active, density[d.plate_id], np.nan)
        ext = [d.u0, d.u0 + d.active.shape[0] * d.h, d.v0, d.v0 + d.active.shape[1] * d.h]
        ax.imshow(img.T, origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.contour(np.linspace(ext[0], ext[1], d.active.shape[0]),
                   np.linspace(ext[2], ext[3], d.active.shape[1]),
                   d.frozen.T.astype(float), levels=[0.5], colors="tab:red", linewidths=0.4)
        rec = next(r for r in summary["records"] if r["id"] == d.plate_id)
        ax.set_title(f"{d.plate_id}: kept {rec['volume_fraction']:.2f}"
                     + (f", safety factor {rec['min_safety_factor']:.2f}"
                        if rec.get("min_safety_factor") else ""), fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{summary['name']}: optimised web density (red: frozen interfaces), "
                 f"web mass -{100 * summary['web_mass_reduction']:.0f}%", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def prepare(cfg: PipelineConfig, base_dir, out_dir) -> dict:
    """Stages 2 to 4 for ``cfg``: reuse what ``out_dir`` holds for this fingerprint."""
    from ..cad.normal_frame import build_frame
    from ..fea.stress_solver import run_fea
    from ..packaging.conformal_packer import PackingResult, pack
    out = Path(out_dir)
    packing = None
    if (out / "packing_result.json").is_file():
        packing = PackingResult.load(out)
        if packing.report["config_fingerprint"] != cfg.fingerprint():
            packing = None
    if packing is None:
        packing = pack(cfg, base_dir=base_dir, out_dir=out)
    frame = build_frame(cfg, packing, base_dir=base_dir, out_dir=out)
    fea = None
    if (out / "fea_summary.json").is_file() and (out / "fea_results.npz").is_file():
        if json.loads((out / "fea_summary.json").read_text())["config_fingerprint"] \
                == cfg.fingerprint():
            fea = FeaData.load(out)
    if fea is None:
        fea = FeaData.from_result(run_fea(cfg, packing, frame, base_dir=base_dir, out_dir=out))
    return {"packing": packing, "frame": frame, "fea": fea}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="SIMP topology optimisation (stage 5a)")
    ap.add_argument("config")
    ap.add_argument("--out", default="topopt_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    ctx = prepare(cfg, Path(a.config).parent, a.out)
    s = run_topopt(cfg, ctx["frame"]["plan"], ctx["frame"]["report"]["mounts"], ctx["fea"],
                   out_dir=a.out)["summary"]
    print(f"{'ok' if s['ok'] else 'CONSTRAINT NOT MET'}: {s['optimised_plates']} of "
          f"{s['plates']} plates optimised, web mass {s['web_mass_before']:.1f} -> "
          f"{s['web_mass_after']:.1f} kg (-{100 * s['web_mass_reduction']:.1f}%), "
          f"min safety factor {s['min_safety_factor']}; output in {a.out}")
    for r in s["records"]:
        if r["optimised"]:
            print(f"  {r['id']:<16} kept {r['volume_fraction']:.2f}  compliance x"
                  f"{r['compliance_ratio']:.2f}  SF {r['min_safety_factor']:.2f} "
                  f"({r['governing_case']})")
    for w in s["warnings"]:
        print("  warning:", w)
    return 0 if s["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
