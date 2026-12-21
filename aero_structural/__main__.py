"""Command line: ``python -m aero_structural {run,case,serve} ...``"""
from __future__ import annotations

import argparse
import json
import sys


def _common(p):
    p.add_argument("geometry", help="STEP, IGES, BREP or STL file")
    p.add_argument("--unit", default="mm")
    p.add_argument("--forward", default="-x", help="nose direction in the file frame, e.g. -x")
    p.add_argument("--up", default="+z")
    p.add_argument("--flight-preset", choices=["subsonic_cruise", "transonic_maneuver", "supersonic_mach3_dash",
                                               "high_aoa_landing"], help="flight envelope preset")
    p.add_argument("--mach", type=float)
    p.add_argument("--altitude", type=float, help="m")
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--preset", default="coarse", choices=["draft", "coarse", "medium", "fine"])
    p.add_argument("--iterations", type=int)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--symmetry", action="store_true", help="half model about y = 0")
    p.add_argument("--sref", type=float, help="reference area, m^2 (default frontal area)")
    p.add_argument("--cref", type=float, help="reference chord, m (default body length)")
    p.add_argument("--bref", type=float, help="reference span, m (default span)")
    p.add_argument("--engine", default="auto", choices=["auto", "openfoam", "panel"])
    p.add_argument("--out", default="aero_run")


def _study(a):
    from . import AeroStructuralStudy
    from .api import _AXES
    from .schemas import (DomainSettings, FlightConditionSpec, MeshSettings, ReferenceGeometry, SimulationSpec,
                          SolverSettings, flight_preset)
    flight = {k: getattr(a, k) for k in ("mach", "altitude", "alpha", "beta") if getattr(a, k) is not None}
    if a.flight_preset:
        base = flight_preset(a.flight_preset, **flight).flight
    elif "mach" in flight:
        base = FlightConditionSpec(**flight)
    else:
        raise SystemExit("give --mach or --flight-preset")
    spec = SimulationSpec(
        name=a.flight_preset or "custom", flight=base,
        reference=ReferenceGeometry(S_ref=a.sref, c_ref=a.cref, b_ref=a.bref),
        mesh=MeshSettings(preset=a.preset, domain=DomainSettings(symmetry=a.symmetry)),
        solver=SolverSettings(iterations=a.iterations, n_procs=a.procs))
    study = AeroStructuralStudy.from_spec(a.geometry, spec, a.out, unit=a.unit, forward=_AXES[a.forward],
                                          up=_AXES[a.up])
    return study, study.meta


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aero_structural")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("case", help="write the OpenFOAM case only")
    _common(pc)
    pr = sub.add_parser("run", help="mesh, solve, report drag and (optionally) skin stress")
    _common(pr)
    pr.add_argument("--material", help="run the stress analysis with this material, e.g. AL7075-T6")
    pr.add_argument("--thickness", type=float, default=2.0, help="skin thickness, mm")
    pr.add_argument("--load-factor", type=float, default=1.5, help="multiplier on the aerodynamic load")
    pr.add_argument("--mass", type=float, help="all-up mass, kg (inertia relief)")
    ps = sub.add_parser("serve", help="start the browser workbench")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8020)
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(), host=a.host, port=a.port)
        return 0
    study, meta = _study(a)
    print(f"case written to {study.case_dir}: {meta['solver']}, about {meta['estimated_cells']:,} cells, "
          f"{meta['layers']['layers']} layers (expected y+ {meta['layers']['expected_y_plus']:.0f})")
    if a.cmd == "case":
        return 0

    def cb(stage, frac, msg):
        print(f"\r[{stage:5s}] {100 * frac:5.1f} %  {msg:40s}", end="", file=sys.stderr, flush=True)
    aero = study.run_cfd(callback=cb, solver=a.engine)
    print(file=sys.stderr)
    print(f"Cd = {aero['Cd']:.5f} (pressure {aero['Cd_pressure']:.5f}, friction {aero['Cd_viscous']:.5f}), "
          f"Cl = {aero.get('Cl', 0):.5f}, drag = {aero['drag']:.2f} N, converged = {aero['converged']}")
    print(study.report().table())
    for w in aero["warnings"]:
        print("warning:", w)
    if a.material:
        res = study.stress(a.material, a.thickness * 1e-3, a.load_factor, a.mass)
        s = res.summary
        print(f"skin stress: peak von Mises {s['von_mises_p999'] / 1e6:.1f} MPa (99.9 % area), "
              f"yield safety factor {s['safety_factor_yield']:.2f}, max deflection {1e3 * s['max_displacement']:.2f} mm, "
              f"skin mass {s['skin_mass']:.2f} kg")
    print(json.dumps({"aero": f"{a.out}/aero.json", "case": study.case_dir}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
