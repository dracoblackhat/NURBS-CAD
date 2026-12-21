"""Command line of the structural packaging pipeline.

    python -m structural_packaging.cli run-all config.json --out run_dir

Every command runs its stage and the stages before it; outputs already in the
output directory for the same config fingerprint are reused.
"""
from __future__ import annotations

import json
from pathlib import Path

import typer

from . import pipeline

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Structural and systems-packaging pipeline (stages 2 to 6).")

CONFIG = typer.Argument(..., exists=True, dir_okay=False, readable=True,
                        help="Pipeline config (.json, .yaml)")
OUT = typer.Option(Path("structural_packaging_out"), "--out", "-o", help="Output directory")
QUIET = typer.Option(False, "--quiet", "-q", help="Print only the final JSON")


def _run(config: Path, out: Path, upto: str, quiet: bool, verify: bool = True) -> None:
    log = (lambda msg: None) if quiet else (lambda msg: typer.echo(msg, err=True))
    try:
        status = pipeline.run_all(config, out, upto, verify, log)
    except Exception as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2)
    stage = status["stages"][upto]
    typer.echo(json.dumps({"id": status["id"], "stage": upto, "ok": status["ok"],
                           "out": str(out), "seconds": {k: v["seconds"]
                                                        for k, v in status["stages"].items()},
                           "summary": stage["summary"]}, indent=2))
    if not status["ok"]:
        raise typer.Exit(1)


@app.command("pack-cg")
def pack_cg(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET):
    """Stage 2: place the subsystems and solve the centre of gravity."""
    _run(config, out, "pack-cg", quiet)


@app.command("slice")
def slice_(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET):
    """Stage 3a: slice the inner mould line into rib and spar outlines (slices.json)."""
    _run(config, out, "slice", quiet)


@app.command("build-frame")
def build_frame(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET):
    """Stage 3b: baseline rib and spar frame (baseline_ribs_spars.step)."""
    _run(config, out, "build-frame", quiet)


@app.command("simulate")
def simulate(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET):
    """Stage 4: mesh and solve every load case in CalculiX."""
    _run(config, out, "simulate", quiet)


@app.command("optimize")
def optimize(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET,
             verify: bool = typer.Option(True, help="Rerun the simulation on the optimised frame")):
    """Stage 5: topology optimisation and optimized_ribs_spars.step."""
    _run(config, out, "optimize", quiet, verify)


@app.command("fill-voids")
def fill_voids(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET):
    """Stage 6: expand the conformal subsystems (expanded_systems.step)."""
    _run(config, out, "fill-voids", quiet, verify=False)


@app.command("run-all")
def run_all(config: Path = CONFIG, out: Path = OUT, quiet: bool = QUIET,
            verify: bool = typer.Option(True, help="Rerun the simulation on the optimised frame")):
    """Every stage, in order."""
    _run(config, out, "fill-voids", quiet, verify)


@app.command("serve")
def serve(host: str = "127.0.0.1", port: int = 8030,
          runs: Path = typer.Option(None, help="Directory that holds the runs")):
    """Start the HTTP API."""
    import uvicorn
    from .api import create_app
    uvicorn.run(create_app(runs), host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
