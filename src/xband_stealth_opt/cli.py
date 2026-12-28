"""Command line: ``xband-stealth-opt validate | analyze | optimize``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Differentiable X-band NURBS RCS solver and shape optimiser.")


@app.command()
def validate():
    """Run the analytic benchmark checks (sphere, plate, wedge, dihedral, gradients)."""
    from .validation import run_all

    def show(c):
        mark = "PASS" if c.passed else "FAIL"
        typer.echo(f"[{mark}] {c.name}: {c.value:.3g} {c.unit} (limit {c.limit:g}) {('- ' + c.detail) if c.detail else ''}")

    checks = run_all(show)
    bad = [c for c in checks if not c.passed]
    typer.echo(f"{len(checks) - len(bad)} of {len(checks)} checks passed")
    raise typer.Exit(1 if bad else 0)


@app.command()
def analyze(
    cad: Optional[Path] = typer.Argument(None, help="STEP or IGES file (omit to use --config)"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="RunConfig YAML / JSON"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="output folder"),
    unit: str = typer.Option("mm", help="length unit of the CAD file: mm, cm, m, in"),
    az: List[float] = typer.Option([-180.0, 180.0, 1.0], help="azimuth start stop step [deg]"),
    el: float = typer.Option(0.0, help="elevation of the polar cut [deg]"),
    hrrp_az: Optional[float] = typer.Option(0.0, help="azimuth of the range profile [deg]; omit with --no-hrrp"),
    hrrp: bool = typer.Option(True, help="also compute the range profile"),
    two_bounce: bool = typer.Option(False, help="include the two-bounce term"),
):
    """Baseline RCS: polar plots per frequency and a high-resolution range profile."""
    import numpy as np

    from .cad import load_cad
    from .em.directions import Directions
    from .em.po_ptd_solver import range_profile, solve_rcs
    from .schemas import RunConfig

    cfg = RunConfig.load(config) if config else RunConfig()
    if cad is not None:
        cfg.cad_file, cfg.length_unit = cad, unit
    if cfg.cad_file is None:
        raise typer.BadParameter("give a CAD file or a config with cad_file")
    if two_bounce:
        cfg.solver.two_bounce = True
    out = out or cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    model = load_cad(str(cfg.cad_file))
    azs = np.arange(az[0], az[1] + 0.5 * az[2], az[2])
    freqs = np.asarray(cfg.sweep.frequencies_hz)
    typer.echo(f"{cfg.cad_file}: {len(model.patches)} NURBS faces, {len(freqs)} frequencies, {len(azs)} azimuths")
    res = solve_rcs(model, freqs, Directions.monostatic_grid(azs, [el]), cfg.length_scale, cfg.solver, cfg.boundary)
    typer.echo(f"surface nodes: {res.stats['nodes']:,} (at most {res.stats['batch_nodes']:,} in memory at once)")
    np.savez_compressed(out / "rcs.npz", freqs=freqs, az=azs, el=el, sigma=res.sigma, amplitudes=res.amplitudes)
    summary = {p: {f"{f/1e9:g} GHz": float(10 * np.log10(max(res.pol(p)[i].mean(), 1e-30))) for i, f in enumerate(freqs)}
               for p in cfg.sweep.polarizations}
    (out / "summary.json").write_text(json.dumps(dict(mean_dbsm=summary, stats=res.stats), indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(cfg.sweep.polarizations), subplot_kw=dict(projection="polar"),
                             figsize=(6 * len(cfg.sweep.polarizations), 6), squeeze=False)
    for ax, p in zip(axes[0], cfg.sweep.polarizations):
        for i, f in enumerate(freqs):
            ax.plot(np.deg2rad(azs), res.dbsm(p)[i, :, 0], lw=0.9, label=f"{f/1e9:g} GHz")
        ax.set_title(f"{p} RCS [dBsm], elevation {el:g} deg")
        ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "rcs_polar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    if hrrp and hrrp_az is not None:
        x, prof = range_profile(model, float(freqs.min()), float(freqs.max()), hrrp_az, el, cfg.length_scale, config=cfg.solver,
                                boundary=cfg.boundary)
        np.savez_compressed(out / "hrrp.npz", x=x, profile=prof)
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, (i, j) in (("HH", (0, 0)), ("VV", (1, 1))):
            ax.plot(x, 10 * np.log10(np.maximum(prof[:, i, j], 1e-12)), label=name)
        ax.set_xlabel("down-range position [m] (towards the radar is positive)")
        ax.set_ylabel("range profile [dBsm]")
        ax.set_title(f"HRRP, azimuth {hrrp_az:g} deg, {freqs.min()/1e9:g}-{freqs.max()/1e9:g} GHz")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.savefig(out / "hrrp.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    for p, row in summary.items():
        typer.echo(f"mean {p}: " + ", ".join(f"{k} {v:.1f} dBsm" for k, v in row.items()))
    typer.echo(f"wrote {out}/rcs.npz, summary.json, rcs_polar.png" + (", hrrp.png" if hrrp else ""))


@app.command()
def optimize(
    config: Optional[Path] = typer.Argument(None, help="RunConfig YAML / JSON (see the README)"),
    cad: Optional[Path] = typer.Option(None, "--cad", help="STEP or IGES file, overrides cad_file in the config"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="output folder"),
    toy: bool = typer.Option(False, help="optimise the built-in toy aircraft instead of a CAD file"),
    toy_scale: float = typer.Option(1.0, help="size factor of the toy aircraft (1 = 1.2 m long)"),
    iterations: Optional[int] = typer.Option(None, help="maximum SLSQP iterations (default: from the config)"),
):
    """Shape optimisation: lower the RCS in the threat sectors while holding aerodynamics, volume and keep-ins."""
    from .cad import load_cad
    from .optimizer.mdo_loop import ShapeOptimizer
    from .schemas import RunConfig

    cfg = RunConfig.load(config) if config else RunConfig()
    if cad is not None:
        cfg.cad_file = cad
    if out is not None:
        cfg.output_dir = out
    if toy:
        from .cad.toy_aircraft import scaled_toy

        model = scaled_toy(toy_scale)
        cfg.length_unit = "m"
    elif cfg.cad_file is not None:
        model = load_cad(str(cfg.cad_file))
    else:
        raise typer.BadParameter("give a config with cad_file, --cad, or --toy")
    opt = ShapeOptimizer(model, cfg, log=typer.echo)
    try:
        res = opt.run(max_iterations=iterations)
    finally:
        opt.close()
    b, f = res.baseline, res.final
    typer.echo(f"\n{res.message} after {res.iterations} iterations, {res.evaluations} evaluations, {res.seconds / 60:.1f} min")
    typer.echo(f"mean RCS in the threat sectors: {b['rcs']['mean_dbsm']:.2f} to {f['rcs']['mean_dbsm']:.2f} dBsm "
               f"({res.rcs_change_db:+.2f} dB), peak {b['rcs']['peak_dbsm']:.2f} to {f['rcs']['peak_dbsm']:.2f} dBsm")
    if f["aero"]:
        typer.echo(f"L/D {b['aero']['L_D']:.2f} to {f['aero']['L_D']:.2f}, static margin {b['aero']['static_margin']:.3f} "
                   f"to {f['aero']['static_margin']:.3f}")
    g = f["geometry"]
    typer.echo(f"volume x{g['volume_ratio']:.4f}, length / span / height change "
               + " / ".join(f"{100 * v:+.3f} %" for v in g["dimension_change"])
               + f", largest skin move {f['deviation_mm']['max']:.2f} mm, symmetry error {g['symmetry_error']:.1e}")
    bad = {n: v for n, v in f["constraints"].items() if v < -1e-3}
    typer.echo("all constraints met" if not bad else f"constraints not met: {bad}")
    typer.echo(f"wrote {cfg.output_dir}/optimized.step, summary.json, history.jsonl, rcs_compare.png, deviation.png")


@app.command("apply-rules")
def apply_rules(
    config: Optional[Path] = typer.Argument(None, help="RunConfig YAML / JSON (rules, tags, keep-ins)"),
    cad: Optional[Path] = typer.Option(None, "--cad", help="STEP or IGES file, overrides cad_file in the config"),
    unit: Optional[str] = typer.Option(None, help="length unit of the CAD file: mm, cm, m or in"),
    nose: Optional[str] = typer.Option(None, help='axis the nose points along, e.g. "+z"'),
    up: Optional[str] = typer.Option(None, help='axis that points up, e.g. "+y"'),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="output folder"),
    toy: bool = typer.Option(False, help="use the built-in toy aircraft"),
    union: bool = typer.Option(False, help="unite the closed bodies into one solid (slow on a full aircraft)"),
):
    """Reshape the model to the hard stealth rules and export it, without any radar solve."""
    from .cad import load_cad
    from .optimizer.mdo_loop import ShapeOptimizer
    from .schemas import FrequencySweepConfig, RunConfig, ThreatSectorConfig

    cfg = RunConfig.load(config) if config else RunConfig()
    if cad is not None:
        cfg.cad_file = cad
    for name, v in (("length_unit", unit), ("nose_axis", nose), ("up_axis", up), ("output_dir", out)):
        if v is not None:
            setattr(cfg, name, v)
    if toy:
        from .cad.toy_aircraft import toy_aircraft

        model = toy_aircraft()
        cfg.length_unit = "m"
    elif cfg.cad_file is not None:
        model = load_cad(str(cfg.cad_file))
    else:
        raise typer.BadParameter("give a config with cad_file, --cad, or --toy")
    # the rules need no radar solve: keep the engine the optimiser builds as small as possible
    light = cfg.model_copy(update=dict(
        sweep=FrequencySweepConfig(frequencies_hz=[1e9], polarizations=["HH"]),
        sectors=[ThreatSectorConfig(az_min_deg=0, az_max_deg=0, el_min_deg=0, el_max_deg=0)],
        solver=cfg.solver.model_copy(update=dict(shadowing=False, two_bounce=False)),
        boundary=cfg.boundary.model_copy(update=dict(ram_edge_taper=False))))
    opt = ShapeOptimizer(model, light, log=typer.echo)
    try:
        info = opt.apply_rules(cfg.output_dir, union=union)
    finally:
        opt.close()
    typer.echo("")
    for r in info["rules"]:
        mark = "met" if r["met"] else "held at best" if r["held_at_best"] else "NOT met"
        typer.echo(f"{r['rule']:34s} {r['original']:>28s}  ->  {r['applied']:<28s} limit {r['limit']:<16s} {mark}")
    typer.echo(f"\n{info['rules_met']} of {info['rules_total']} rule items met; volume x{info['volume_ratio']:.4f}, "
               f"largest skin move {info['max_move_mm']:.0f} mm")
    typer.echo(f"wrote {cfg.output_dir}/rules_applied.step, rules.json, deviation.png, theta.npy")


if __name__ == "__main__":
    app()
