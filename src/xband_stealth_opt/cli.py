"""Command line: ``xband-stealth-opt validate | analyze`` (``optimize`` arrives with the optimiser)."""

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
    res = solve_rcs(model, freqs, Directions.monostatic_grid(azs, [el]), cfg.length_scale, cfg.solver)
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
        x, prof = range_profile(model, float(freqs.min()), float(freqs.max()), hrrp_az, el, cfg.length_scale, config=cfg.solver)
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


if __name__ == "__main__":
    app()
