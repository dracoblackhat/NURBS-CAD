"""Auto-designer: pick and size a blade section at every span station.

For each blade row and each of the throughflow's span stations this module
works out the inlet Mach number seen by the blade (relative for rotors), the
loading (Lieblein diffusion factor for compressors, Zweifel coefficient for
turbines), then

* selects the section family from Mach number and loading (``SelectionRules``),
* sets thickness from Mach number and span position,
* turns flow angles into metal angles (design incidence, Carter deviation),
* derives camber and stagger for the chosen family.

Angles use one tangential direction for the whole engine: positive against
rotor rotation, so a compressor rotor has positive inlet angle and positive
camber (convex towards +y), and turbine rotors and compressor stators come
out with negative camber, i.e. curved the other way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import sections as S

R_GAS = 287.05


@dataclass(frozen=True)
class SelectionRules:
    """Inlet Mach number limits between compressor section families."""
    naca65_max: float = 0.65       # below: NACA 65-series
    cda_max: float = 0.80          # below: controlled diffusion (subsonic limit)
    dca_max: float = 1.05          # below: double circular arc; from here up: multiple circular arc
    df_cda: float = 0.45           # a subsonic section loaded above this diffusion factor becomes a CDA
    df_limit: float = 0.55         # Lieblein limit, flagged in warnings
    de_haller_min: float = 0.72
    zweifel_max: float = 1.10


RULES = SelectionRules()


def select_family(mach: float, diffusion_factor: float = 0.0, turbine: bool = False,
                  rules: SelectionRules = RULES) -> str:
    """Section family for an inlet (relative) Mach number and loading."""
    if turbine:
        return "turbine"
    if mach < rules.naca65_max:
        return "cda" if diffusion_factor > rules.df_cda else "naca65"
    if mach < rules.cda_max:
        return "cda"
    if mach < rules.dca_max:
        return "dca"
    return "mca"


def thickness_ratio(mach: float, span: float, turbine: bool, rotor: bool) -> float:
    """Maximum thickness / chord: thinner with Mach number and towards the tip."""
    if turbine:
        return (0.22 - 0.09 * span) if rotor else (0.20 - 0.04 * span)
    base = 0.10 - 0.06 * max(mach - 0.4, 0.0) / 0.9
    if rotor:
        base -= 0.015 * span
    return float(np.clip(base, 0.03, 0.10))


def carter_deviation(turning: float, solidity: float, outlet_angle: float, a_c: float = 0.5) -> float:
    """Deviation [deg] by Carter's rule for the metal camber that gives ``turning``.

    delta = m theta / sqrt(sigma), m = 0.23 (2 a/c)^2 + 0.1 |outlet| / 50, with
    theta = turning + delta (zero incidence)."""
    m = 0.23 * (2 * a_c) ** 2 + 0.1 * abs(outlet_angle) / 50.0
    k = min(m / math.sqrt(max(solidity, 0.3)), 0.6)
    return abs(turning) * k / (1 - k)


def family_params(family: str, mach: float) -> dict:
    """Mach-dependent shape parameters."""
    if family == "mca":
        # the stronger the bow shock, the less turning ahead of it
        return dict(front_camber=float(np.clip(0.45 - 0.5 * (mach - 1.2), 0.10, 0.45)),
                    x_tmax=float(np.clip(0.50 + 0.25 * (mach - 1.2), 0.50, 0.65)))
    if family == "cda":
        return dict(x_tmax=float(np.clip(0.40 - 0.15 * (mach - 0.7) / 0.25, 0.25, 0.40)))
    return {}


def section_for(flow_in: float, flow_out: float, mach: float, solidity: float, span: float,
                turbine: bool, rotor: bool, family: str | None = None, incidence: float = 0.0,
                rules: SelectionRules = RULES) -> dict:
    """Design one section from flow angles (common frame, degrees)."""
    ci, co = math.cos(math.radians(flow_in)), math.cos(math.radians(flow_out))
    ti, to = math.tan(math.radians(flow_in)), math.tan(math.radians(flow_out))
    turning = flow_in - flow_out
    sgn = 1.0 if turning >= 0 else -1.0
    out = dict(mach=mach, flow_in=flow_in, flow_out=flow_out, turning=turning, solidity=solidity, span=span)
    if turbine:
        out["zweifel"] = 2.0 / max(solidity, 1e-6) * co * co * abs(ti - to) * co_ax(flow_in, flow_out)
        dev = 0.0
        df = 0.0
    else:
        out["de_haller"] = ci / max(co, 1e-6)
        df = 1.0 - ci / max(co, 1e-6) + abs(ti - to) * ci / (2 * max(solidity, 1e-6))
        out["diffusion_factor"] = df
    fam = family or select_family(mach, df, turbine, rules)
    prm = family_params(fam, mach)
    if not turbine:
        a_c = {"mca": 0.55, "cda": 0.42}.get(fam, 0.5)
        dev = carter_deviation(turning, solidity, flow_out, a_c)
    metal_in = flow_in - sgn * incidence
    metal_out = flow_out - sgn * dev
    camber = float(np.clip(metal_in - metal_out, -125.0, 125.0))
    if abs(camber) < 1.0:
        camber = 1.0 * sgn
    le, _ = S.edge_angles(fam, camber, prm)
    out.update(family=fam, params=prm, tc=thickness_ratio(mach, span, turbine, rotor), incidence=incidence,
               deviation=dev, metal_in=metal_in, metal_out=metal_in - camber, camber=camber,
               stagger=metal_in - le)
    return out


def co_ax(flow_in: float, flow_out: float) -> float:
    """Chord / axial chord estimate for the Zweifel coefficient (stagger near the mean angle)."""
    return 1.0 / max(math.cos(math.radians(0.5 * (flow_in + flow_out))), 0.35)


def design_rows(rows: list[dict], tf: dict, gamma_c: float = 1.4, gamma_t: float = 1.3,
                family: str | None = None, rules: SelectionRules = RULES) -> list[dict]:
    """Attach ``row["sections"]`` (one dict per span station) to every row and
    return a per-row summary. ``tf`` is the throughflow result of ``size_engine``."""
    summary = []
    for row in rows:
        comp = row["component"]
        turbine = comp in ("hpt", "lpt")
        if comp == "fan":
            # row["stage"] counts through the whole fan; the rear block starts after the front one
            n_front = len(tf["fan_front"]["psi"])
            key = "fan_front" if row["stage"] <= n_front or "fan_rear" not in tf else "fan_rear"
            i = row["stage"] - 1 - (n_front if key == "fan_rear" else 0)
        else:
            key, i = comp, row["stage"] - 1
        d = tf[key]
        gam = gamma_t if turbine else gamma_c
        cp = gam * R_GAS / (gam - 1)
        r = np.asarray(d["r"][i], float)
        vx = d["phi"][i] * d["u_mean"][i]
        b1, b2 = np.asarray(d["beta1"][i], float), np.asarray(d["beta2"][i], float)
        a1, a2 = np.asarray(d["alpha1"][i], float), np.asarray(d["alpha2"][i], float)
        tt = np.asarray(d["tt"], float)
        rotor = row["kind"] == "rotor"
        cosd = lambda a: np.cos(np.radians(a))
        if not turbine and rotor:
            fin, fout = b1, b2
            t_in = tt[i] - (vx / cosd(a1)) ** 2 / (2 * cp)
            w = vx / cosd(b1)
        elif not turbine:                       # stator behind the rotor
            fin, fout = -a2, -a1
            t_in = tt[min(i + 1, len(tt) - 1)] - (vx / cosd(a2)) ** 2 / (2 * cp)
            w = vx / cosd(a2)
        elif not rotor:                         # turbine vane ahead of the rotor
            fin, fout = -a1, -a2
            t_in = tt[i] - (vx / cosd(a1)) ** 2 / (2 * cp)
            w = vx / cosd(a1)
        else:
            fin, fout = -b1, -b2
            t_in = tt[i] - (vx / cosd(a2)) ** 2 / (2 * cp)
            w = vx / cosd(b1)
        mach = w / np.sqrt(gam * R_GAS * np.maximum(t_in, 150.0))
        # exit Mach number matters for turbine rows (they accelerate)
        sol = row["chord"] * row["count"] / (2 * math.pi * r)
        span = (r - r[0]) / max(r[-1] - r[0], 1e-9)
        secs = []
        for k in range(len(r)):
            sdict = section_for(float(fin[k]), float(fout[k]), float(mach[k]), float(sol[k]), float(span[k]),
                                turbine, rotor, family, rules=rules)
            sdict["r"] = float(r[k])
            secs.append(sdict)
        row["sections"] = secs
        fams = [s["family"] for s in secs]
        item = dict(row=row["name"], component=comp, kind=row["kind"], families=fams,
                    mach_hub=float(mach[0]), mach_tip=float(mach[-1]), mach_max=float(mach.max()),
                    tc_hub=secs[0]["tc"], tc_tip=secs[-1]["tc"], camber_mean=secs[len(secs) // 2]["camber"])
        if turbine:
            item["zweifel_mean"] = secs[len(secs) // 2]["zweifel"]
        else:
            item["diffusion_factor_max"] = max(s["diffusion_factor"] for s in secs)
            item["de_haller_min"] = min(s["de_haller"] for s in secs)
        summary.append(item)
    return summary


def loading_warnings(summary: list[dict], rules: SelectionRules = RULES) -> list[str]:
    out = []
    hot = [s["row"] for s in summary if s.get("diffusion_factor_max", 0) > rules.df_limit]
    if hot:
        out.append(f"Diffusion factor above {rules.df_limit:.2f} on {len(hot)} blade row(s) "
                   f"({', '.join(hot[:4])}{' ...' if len(hot) > 4 else ''}): raise solidity or add a stage.")
    return out


def fallback_sections(row: dict, family: str = "dca") -> list[dict]:
    """Sections for a row that carries only mean-line or span angles (no throughflow design)."""
    if "span" in row:
        rr, st, cam = row["span"]["r"], row["span"]["stagger"], row["span"]["camber"]
    else:
        rr = np.linspace(min(row["r_hub"]), max(row["r_tip"]), 5).tolist()
        st, cam = [row["stagger"]] * 5, [row["camber"]] * 5
    fam = "turbine" if row["component"] in ("hpt", "lpt") and family == "dca" else family
    return [dict(r=float(r), family=fam, params={}, tc=row["tc"], camber=float(c),
                 stagger=float(s) + 0.5 * float(c) - S.edge_angles(fam, float(c))[0], mach=float("nan"))
            for r, s, c in zip(rr, st, cam)]
