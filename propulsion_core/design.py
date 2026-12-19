"""One call from (architecture, parameters, hardware options) to cycle,
geometry and warnings. Shared by the API and by schemas.EngineSpec."""
from __future__ import annotations

from dataclasses import replace

from .cycle import Architecture, analyze, full_params
from .sizing import size_engine


def design_point(arch: Architecture, params: dict | None = None,
                 options: dict | None = None, geometry: bool = True) -> dict:
    """Returns dict(cycle, geometry, warnings).

    When the third stream is throttled (third_stream_open < 1) the cycle is
    reported in that mode, but the hardware is sized for the same inlet air
    flow with the third stream fully open, since that is the larger duct.
    """
    p = full_params(params)
    cyc = analyze(arch, p)
    out = dict(cycle=cyc, geometry=None, warnings=list(cyc["warnings"]))
    if not geometry:
        return out
    if arch.streams == 3 and p["third_stream_open"] < 1.0:
        a_open = replace(arch, sizing="mdot")
        p_open = {**p, "third_stream_open": 1.0, "mdot": cyc["mdot"]}
        if cyc["thrust"] <= 0:
            raise ValueError("the cycle is not physical: " + " ".join(cyc["warnings"]))
        geom = size_engine(a_open, p_open, options=options)
    else:
        geom = size_engine(arch, p, cyc, options)
    out["geometry"] = geom
    out["warnings"] += geom["warnings"]
    return out
