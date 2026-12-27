"""Design-point cycle analysis for 2-stream and 3-stream turbofans, in JAX.

Model: calorically perfect gas with separate cold / hot / afterburner
properties, polytropic turbomachinery efficiencies, two spools, constant-area
mixer with static-pressure matching, convergent or convergent-divergent
nozzles. All flows are per unit core air flow until the final scaling.

Net thrust is the sum over the exhaust streams (core, second bypass, third)
of mdot_e*V_e + (P_e - P0)*A_e, minus the ram drag mdot_0*V0. Outputs carry
each stream's exit state as mdot<k>, v<k>, pe<k>, a9_<k> with k = 9 (core, or
core + second bypass when mixed), 19 (second bypass, separate flow) and 39
(third stream); choke<k> >= 1 means that nozzle is choked. With sizing =
"thrust" the three mass flows mdot_core, mdot_byp2, mdot_byp3 are scaled to
meet thrust_req exactly.

The third stream is modulated continuously by third_stream_open in [0, 1]
(closed: high specific thrust; open: high mass flow and a cool outer stream),
so gradients exist across the whole range, not just at the two modes.

Stations: 0 free stream, 2 fan face, 12 first fan stage exit (3-stream),
13 fan exit (bypass), 21 fan exit (core), 3 HPC exit, 4 burner exit,
45 HPT exit, 5 LPT exit, 6/16 mixer entry, 6A mixer exit, 7 afterburner exit,
9 main nozzle, 19 bypass nozzle, 39 third-stream nozzle.

Turbine blades are single crystal: metal temperature is
T_gas,rel - phi_cool*(T_gas,rel - Tt3) with T_gas,rel = k_rel*Tt4 and Tt3 the
cooling air. When that exceeds t_metal_max, or Tt3 exceeds tt3_max, an LN2
pre-cooler ahead of the fan lowers Tt2 by exactly the amount needed
(precool_auto = 0 turns it off, dt_precool forces a value). It cools the whole
inlet flow, costs dp_precool in total pressure, and its nitrogen is vented.

For mixed architectures the inner bypass ratio is an output: it is the value
that gives the requested Pt16/Pt6 at the mixer (closed form, differentiable).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .atmosphere import G0, R_AIR, isa  # noqa: F401  (re-exported)


@dataclass(frozen=True)
class Architecture:
    streams: int = 2            # 2 or 3
    mixed: bool = True          # core + inner bypass mixed (always True for 3)
    afterburner: bool = False
    nozzle: str = "cd"          # "cd" (fully expanded), "conv", or "ejector"
    sizing: str = "mdot"        # "mdot" or "thrust" (uses thrust_req)
    bpr_input: bool = False     # mixed only: bpr is given and the VABI sets the mixer

    def __post_init__(self):
        if self.streams not in (2, 3):
            raise ValueError("streams must be 2 or 3")
        if self.streams == 3 and not self.mixed:
            raise ValueError("the 3-stream model mixes core and inner bypass")
        if self.afterburner and not self.mixed:
            raise ValueError("afterburner needs a mixed exhaust")
        if self.nozzle not in ("cd", "conv", "ejector"):
            raise ValueError("nozzle must be 'cd', 'conv' or 'ejector'")
        if self.nozzle == "ejector" and self.streams != 3:
            raise ValueError("the ejector nozzle needs a third stream")
        if self.bpr_input and not self.mixed:
            raise ValueError("bpr_input applies to mixed exhausts")
        if self.sizing not in ("mdot", "thrust"):
            raise ValueError("sizing must be 'mdot' or 'thrust'")


DEFAULTS: dict[str, float] = dict(
    alt=0.0, mach=0.0, dtisa=0.0,
    mdot=100.0, thrust_req=80e3,
    opr=25.0, fpr=3.2, fpr3=1.8, bpr=0.5, bpr3=0.3,
    tt4=1750.0, tt7=2100.0,
    e_f=0.89, e_c=0.90, e_th=0.89, e_tl=0.90,
    eta_b=0.995, eta_ab=0.95, eta_m=0.99,
    pi_d=0.97, pi_b=0.95, pi_duct=0.98, pi_duct3=0.97, pi_mix=0.97,
    pi_ab=0.95, pi_ab_dry=0.98, pi_n=0.98, cv=0.985,
    m6=0.4, mixer_pt_ratio=1.0, m2=0.55, htr_fan=0.32,
    vabi=1.0, m16_open=0.3, third_stream_open=1.0,
    hpr=42.8e6,
    gamma_c=1.4, cp_c=1004.7, gamma_t=1.3, cp_t=1239.0,
    gamma_ab=1.3, cp_ab=1243.0,
    # turbine blade thermal limit and LN2 inlet pre-cooler (see the module docstring)
    t_metal_max=1373.0, phi_cool=0.60, k_rel=0.92, tt3_max=1000.0,
    precool_auto=1.0, dt_precool=0.0, dp_precool=0.03, tt2_min=200.0, ln2_pinch=20.0,
)

LN2_T_SAT = 77.36          # K at 1 atm
LN2_H_FG = 199.2e3         # J/kg latent heat
N2_CP = 1040.0             # J/(kg K) gas

PRESETS: dict[str, dict] = {
    "hbpr_2s": dict(
        label="2-stream separate-flow high-bypass turbofan",
        arch=dict(streams=2, mixed=False, afterburner=False, nozzle="conv"),
        params=dict(alt=10668.0, mach=0.8, mdot=180.0, opr=36.0, fpr=1.6,
                    bpr=8.0, tt4=1600.0, e_f=0.91, pi_d=0.99, pi_n=0.99),
    ),
    "lbpr_2s": dict(
        label="2-stream mixed-flow low-bypass turbofan",
        arch=dict(streams=2, mixed=True, afterburner=False, nozzle="cd"),
        params=dict(alt=0.0, mach=0.0, mdot=110.0, opr=28.0, fpr=3.4,
                    tt4=1800.0),
    ),
    "lbpr_2s_ab": dict(
        label="2-stream mixed-flow turbofan with afterburner",
        arch=dict(streams=2, mixed=True, afterburner=True, nozzle="cd"),
        params=dict(alt=0.0, mach=0.0, mdot=110.0, opr=28.0, fpr=3.4,
                    tt4=1800.0, tt7=2100.0),
    ),
    "adaptive_3s": dict(
        label="3-stream adaptive cycle",
        arch=dict(streams=3, mixed=True, afterburner=False, nozzle="cd"),
        params=dict(alt=0.0, mach=0.0, mdot=130.0, opr=32.0, fpr=3.8,
                    fpr3=2.0, bpr3=0.35, tt4=1850.0),
    ),
}


def mfp(m, gam, r):
    """Mass flow parameter mdot*sqrt(Tt)/(Pt*A)."""
    return m * jnp.sqrt(gam / r) * (1.0 + 0.5 * (gam - 1.0) * m * m) ** (
        -(gam + 1.0) / (2.0 * (gam - 1.0)))


def mach_from_mfp(target, gam, r):
    """Subsonic Mach number for a mass flow parameter (fixed Newton steps,
    differentiable). The target is capped just below the choking value."""
    target = jnp.minimum(target, 0.9995 * mfp(1.0, gam, r))
    m = 0.6 * target / mfp(1.0, gam, r)
    for _ in range(30):
        f = mfp(m, gam, r)
        df = f / m * (1.0 - m * m) / (1.0 + 0.5 * (gam - 1.0) * m * m)
        m = jnp.clip(m - (f - target) / df, 1e-4, 0.9999)
    return m


def _phi(m, gam):
    return m * m * (1.0 + 0.5 * (gam - 1.0) * m * m) / (1.0 + gam * m * m) ** 2


def _nozzle(pt, tt, gam, r, p0, conv, cv):
    """Returns thrust per unit mass, exit velocity, exit Mach, P9,
    throat area and exit area per unit mass flow."""
    npr = jnp.maximum(pt / p0, 1.0 + 1e-9)
    k = 0.5 * (gam - 1.0)
    m_full = jnp.sqrt((npr ** ((gam - 1.0) / gam) - 1.0) / k)
    m9 = jnp.minimum(m_full, 1.0) if conv else m_full
    t9 = tt / (1.0 + k * m9 * m9)
    p9 = pt / (1.0 + k * m9 * m9) ** (gam / (gam - 1.0))
    v9 = cv * m9 * jnp.sqrt(gam * r * t9)
    fs = v9 + r * t9 / jnp.maximum(v9, 1e-6) * (1.0 - p0 / p9)
    # effective exit area per unit mass flow, so that fs = V9 + (P9 - P0) * a9
    a9 = r * t9 / (p9 * jnp.maximum(v9, 1e-6))
    m8 = jnp.minimum(m_full, 1.0)
    a8 = jnp.sqrt(tt) / (pt * mfp(m8, gam, r))
    crit = (0.5 * (gam + 1.0)) ** (gam / (gam - 1.0))
    return fs, v9, m9, p9, a8, a9, npr / crit


def _cycle(arch: Architecture, p: dict):
    gc, cpc, gt, cpt = p["gamma_c"], p["cp_c"], p["gamma_t"], p["cp_t"]
    rc = cpc * (gc - 1.0) / gc
    rt = cpt * (gt - 1.0) / gt
    three = arch.streams == 3
    conv = arch.nozzle == "conv"
    conv3 = arch.nozzle in ("conv", "ejector")     # third stream: plain convergent exit
    o = {}

    # --- free stream and inlet
    t0, p0, rho0 = isa(p["alt"], p["dtisa"])
    m0 = p["mach"]
    a0 = jnp.sqrt(gc * rc * t0)
    v0 = m0 * a0
    tau_r = 1.0 + 0.5 * (gc - 1.0) * m0 * m0
    tt0 = t0 * tau_r
    pt0 = p0 * tau_r ** (gc / (gc - 1.0))
    dm = jnp.where(m0 > 1.0, m0 - 1.0, 0.0)
    eta_r = 1.0 - 0.075 * dm ** 1.35          # MIL-E-5007D, 1 < M0 < 5 (C1 at M0 = 1)
    # --- turbine blade limit and LN2 pre-cooler. Tt3 is proportional to Tt2 at
    # fixed pressure ratios, so the inlet temperature that holds both the blade
    # metal limit and the compressor delivery limit is closed form.
    k3 = p["fpr"] ** ((gc - 1.0) / (gc * p["e_f"])) * (p["opr"] / p["fpr"]) ** ((gc - 1.0) / (gc * p["e_c"]))
    t_gas = p["k_rel"] * p["tt4"]                       # rotor relative gas temperature
    t_cool_req = t_gas - (t_gas - p["t_metal_max"]) / p["phi_cool"]
    tt3_lim = jnp.minimum(t_cool_req, p["tt3_max"])
    dt_auto = p["precool_auto"] * jnp.maximum(tt0 - tt3_lim / k3, 0.0)
    dt_pc = jnp.minimum(jnp.maximum(dt_auto, p["dt_precool"]), jnp.maximum(tt0 - p["tt2_min"], 0.0))
    pi_pc = 1.0 - p["dp_precool"] * jnp.tanh(dt_pc / 10.0)
    tt2, pt2 = tt0 - dt_pc, pt0 * p["pi_d"] * eta_r * pi_pc

    # --- fan
    ex_f = (gc - 1.0) / (gc * p["e_f"])
    tau_f = p["fpr"] ** ex_f
    tt13, pt13 = tt2 * tau_f, pt2 * p["fpr"]
    a3 = p["bpr3"] * p["third_stream_open"] if three else 0.0
    if three:
        tau_f1 = p["fpr3"] ** ex_f
        tt12, pt12 = tt2 * tau_f1, pt2 * p["fpr3"]
    else:
        tau_f1 = 1.0
        tt12, pt12 = tt2, pt2

    # --- HPC, burner, HPT
    pi_c = p["opr"] / p["fpr"]
    tt3 = tt13 * pi_c ** ((gc - 1.0) / (gc * p["e_c"]))
    pt3 = pt13 * pi_c
    tt4 = p["tt4"]
    pt4 = pt3 * p["pi_b"]
    f = (cpt * tt4 - cpc * tt3) / (p["eta_b"] * p["hpr"] - cpt * tt4)
    w_hpc = cpc * (tt3 - tt13)
    tt45 = tt4 - w_hpc / (p["eta_m"] * (1.0 + f) * cpt)
    pt45 = pt4 * (tt45 / tt4) ** (gt / ((gt - 1.0) * p["e_th"]))

    # --- LPT and bypass ratio
    solve_bpr = arch.mixed and not arch.bpr_input
    if solve_bpr:
        pt16 = pt13 * p["pi_duct"]
        pt5 = pt16 / p["mixer_pt_ratio"]
        tau_tl = (pt5 / pt45) ** ((gt - 1.0) * p["e_tl"] / gt)
        tt5 = tt45 * tau_tl
        w_lpt = p["eta_m"] * (1.0 + f) * cpt * (tt45 - tt5)
        # work = cp*Tt2*[(tau_f1-1)*a3 + (tau_f-1)*(1+alpha)]
        alpha = (w_lpt / (cpc * tt2) - (tau_f1 - 1.0) * a3) / (tau_f - 1.0) - 1.0
    else:
        alpha = p["bpr"]
        w_lpt = cpc * tt2 * ((tau_f1 - 1.0) * a3 + (tau_f - 1.0) * (1.0 + alpha))
        tt5 = tt45 - w_lpt / (p["eta_m"] * (1.0 + f) * cpt)
        pt5 = pt45 * (tt5 / tt45) ** (gt / ((gt - 1.0) * p["e_tl"]))

    m_total = 1.0 + alpha + a3          # inlet air per unit core air
    f_ab = 0.0
    nozzles = []                        # (mass per core air, pt, tt, gamma, R)

    if arch.mixed:
        # --- constant-area mixer, static pressure matched at entry
        ap = alpha / (1.0 + f)
        if arch.bpr_input:
            # VABI: the injector area is `vabi` times its full-open value,
            # which passes the bypass flow at m16_open. That fixes M16 and
            # the static pressure the core stream has to match.
            pt16 = pt13 * p["pi_duct"]
            want = mfp(p["m16_open"], gc, rc) / jnp.maximum(p["vabi"], 1e-3)
            o["vabi_choke"] = want / mfp(1.0, gc, rc)        # >= 1: injector choked
            m16 = mach_from_mfp(want, gc, rc)
            p16 = pt16 / (1.0 + 0.5 * (gc - 1.0) * m16 * m16) ** (gc / (gc - 1.0))
            o["vabi_backflow"] = p16 / pt5                   # >= 1: bypass air enters the core
            x6 = jnp.maximum(pt5 / p16, 1.0 + 1e-9)
            m6 = jnp.sqrt((x6 ** ((gt - 1.0) / gt) - 1.0) / (0.5 * (gt - 1.0)))
        else:
            m6 = p["m6"]
            p6_ratio = (1.0 + 0.5 * (gt - 1.0) * m6 * m6) ** (gt / (gt - 1.0))
            x = jnp.maximum(pt16 / pt5 * p6_ratio, 1.0 + 1e-9)
            m16 = jnp.sqrt((x ** ((gc - 1.0) / gc) - 1.0) / (0.5 * (gc - 1.0)))
        cp6a = (cpt + ap * cpc) / (1.0 + ap)
        r6a = (rt + ap * rc) / (1.0 + ap)
        g6a = cp6a / (cp6a - r6a)
        tt6a = (cpt * tt5 + ap * cpc * tt13) / ((1.0 + ap) * cp6a)
        # impulse balance: sum m*sqrt(R*Tt/gamma)/sqrt(phi) is conserved
        imp = (jnp.sqrt(rt * tt5 / gt) / jnp.sqrt(_phi(m6, gt))
               + ap * jnp.sqrt(rc * tt13 / gc) / jnp.sqrt(_phi(m16, gc)))
        phi6a = ((1.0 + ap) * jnp.sqrt(r6a * tt6a / g6a) / imp) ** 2
        disc = jnp.sqrt(jnp.maximum(1.0 - 2.0 * (g6a + 1.0) * phi6a, 0.0))
        m6a = jnp.sqrt(2.0 * phi6a / (1.0 - 2.0 * g6a * phi6a + disc))
        a6 = jnp.sqrt(tt5) / (pt5 * mfp(m6, gt, rt)) * (1.0 + f)
        a16 = jnp.sqrt(tt13) / (pt16 * mfp(m16, gc, rc)) * alpha
        a6a = a6 + a16
        pt6a_ideal = (1.0 + f + alpha) * jnp.sqrt(tt6a) / (a6a * mfp(m6a, g6a, r6a))
        pt6a = pt6a_ideal * p["pi_mix"]
        o.update(m6=m6, mixer_pt=pt16 / pt5, m16=m16, m6a=m6a, tt6a=tt6a, pt6a=pt6a, a6=a6, a16=a16,
                 pi_mixer=pt6a / pt5)
        m_gas = 1.0 + f + alpha
        if arch.afterburner:
            cpab, gab = p["cp_ab"], p["gamma_ab"]
            rab = cpab * (gab - 1.0) / gab
            tt7 = p["tt7"]
            f_ab = m_gas * (cpab * tt7 - cp6a * tt6a) / (
                p["eta_ab"] * p["hpr"] - cpab * tt7)
            pt7 = pt6a * p["pi_ab"]
            nozzles.append((m_gas + f_ab, pt7 * p["pi_n"], tt7, gab, rab))
        else:
            tt7, pt7 = tt6a, pt6a * p["pi_ab_dry"]
            nozzles.append((m_gas, pt7 * p["pi_n"], tt7, g6a, r6a))
        o.update(tt7=tt7, pt7=pt7)
    else:
        nozzles.append((1.0 + f, pt5 * p["pi_n"], tt5, gt, rt))
        nozzles.append((alpha, pt13 * p["pi_duct"] * p["pi_n"], tt13, gc, rc))
    if three:
        nozzles.append((a3, pt12 * p["pi_duct3"] * p["pi_n"], tt12, gc, rc))

    # --- thrust
    gross = 0.0
    ke = 0.0
    names = ["9", "19" if not arch.mixed else "39", "39"]
    for name, (mm, pt, tt, gam, r) in zip(names, nozzles):
        fs, v9, m9, p9, a8, a9, chk = _nozzle(pt, tt, gam, r, p0,
                                              conv3 if name == "39" else conv, p["cv"])
        o.update({f"mdot{name}_pc": mm, f"pe{name}": p9, f"choke{name}": chk})
        gross = gross + mm * fs
        ke = ke + 0.5 * mm * fs * fs
        o.update({f"npr{name}": pt / p0, f"v{name}": v9, f"m{name}": m9,
                  f"a8_{name}_pc": a8 * mm, f"a9_{name}_pc": a9 * mm,
                  f"tt{name}": tt, f"pt{name}": pt})
    f_net = gross - m_total * v0        # N per (kg/s) of core air
    f_tot = f + f_ab
    spec_thrust = f_net / m_total
    tsfc = f_tot / f_net                # kg/(N s)

    # --- scale
    mdot = (p["thrust_req"] / spec_thrust) if arch.sizing == "thrust" else p["mdot"]
    mc = mdot / m_total
    a2 = mdot * jnp.sqrt(tt2) / (pt2 * mfp(p["m2"], gc, rc))
    d_fan = jnp.sqrt(4.0 * a2 / (jnp.pi * (1.0 - p["htr_fan"] ** 2)))
    for k in list(o):
        if k.endswith("_pc"):
            o[k[:-3]] = o.pop(k) * mc
    if arch.mixed:
        o["a6"] = o["a6"] * mc
        o["a16"] = o["a16"] * mc

    e_fuel = f_tot * p["hpr"]
    # nitrogen leaves as gas 'ln2_pinch' below the incoming air and is dumped overboard
    q_ln2 = LN2_H_FG + N2_CP * jnp.maximum(tt0 - p["ln2_pinch"] - LN2_T_SAT, 0.0)
    ln2 = mdot * cpc * dt_pc / q_ln2
    o.update(dt_precool=dt_pc, pi_precool=pi_pc, ln2_flow=ln2, ln2_per_fuel=ln2 / (f_tot * mc),
             t_gas_rel=t_gas, t_coolant=tt3, t_coolant_req=t_cool_req,
             t_blade=t_gas - p["phi_cool"] * (t_gas - tt3))
    dke = ke - 0.5 * m_total * v0 * v0
    o.update(
        t0=t0, p0=p0, rho0=rho0, v0=v0, ram_recovery=eta_r,
        mdot_byp2=alpha * mc, mdot_byp3=a3 * mc,
        dh_hpc=w_hpc, dh_fan=cpc * (tt13 - tt12) * (1.0 + alpha),
        dh_fan3=cpc * (tt12 - tt2) * m_total if three else 0.0 * w_hpc,
        dh_turb=p["eta_m"] * (1.0 + f) * cpt * (tt4 - tt5), tt0=tt0, pt0=pt0, tt2=tt2, pt2=pt2,
        tt12=tt12, pt12=pt12, tt13=tt13, pt13=pt13, tt3=tt3, pt3=pt3,
        tt4=tt4, pt4=pt4, tt45=tt45, pt45=pt45, tt5=tt5, pt5=pt5,
        pi_c=pi_c, pi_th=pt45 / pt4, pi_tl=pt5 / pt45,
        f=f, f_ab=f_ab, bpr=alpha, bpr3=a3, bpr_total=alpha + a3,
        w_hpc=w_hpc, w_lpt=w_lpt, w_hpt=w_hpc / p["eta_m"],
        specific_thrust=spec_thrust, tsfc=tsfc, tsfc_mg=tsfc * 1e6,
        tsfc_lb=tsfc * G0 * 3600.0,
        mdot=mdot, mdot_core=mc, thrust=f_net * mc, fuel_flow=f_tot * mc,
        a2=a2, fan_diameter=d_fan,
        eta_thermal=dke / e_fuel,
        eta_propulsive=f_net * v0 / jnp.where(dke != 0, dke, 1.0),
        eta_overall=f_net * v0 / e_fuel,
    )
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in o.items()}


@lru_cache(maxsize=None)
def cycle_fn(arch: Architecture):
    """Jitted cycle function: dict of parameters -> dict of outputs."""
    return jax.jit(lambda p: _cycle(arch, p))


def full_params(params: dict | None = None) -> dict:
    p = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown cycle parameters: {sorted(unknown)}")
        p.update(params)
    return {k: float(v) for k, v in p.items()}


def freeze_precooler(arch: Architecture, p: dict) -> dict:
    """Parameters with the pre-cooler held at what this design needs now. The
    optimisers search with it frozen: the automatic one clamps Tt3 and the blade
    temperature flat (no gradient for a thermal limit) and its LN2 is not in TSFC."""
    dt = float(cycle_fn(arch)(full_params(p))["dt_precool"])
    return {**p, "precool_auto": 0.0, "dt_precool": dt}


def analyze(arch: Architecture, params: dict | None = None) -> dict:
    """Run the cycle and return plain floats plus a list of warnings."""
    p = full_params(params)
    out = {k: float(v) for k, v in cycle_fn(arch)(p).items()}
    out["warnings"] = check(arch, p, out)
    return out


def check(arch: Architecture, p: dict, o: dict) -> list[str]:
    w = []
    if not all(np.isfinite(v) for v in o.values() if isinstance(v, float)):
        w.append("Cycle did not close (non-finite result).")
        return w
    if p["fpr"] >= p["opr"]:
        w.append("Fan pressure ratio is not below the overall pressure ratio.")
    if arch.streams == 3 and p["fpr3"] >= p["fpr"]:
        w.append("First fan stage pressure ratio must be below the fan pressure ratio.")
    if o["bpr"] < 0.02:
        w.append("The turbine cannot drive this fan: inner bypass ratio is at or below zero. "
                 "Lower the fan pressure ratio or raise turbine inlet temperature.")
    if o["f"] <= 0:
        w.append("Compressor exit is hotter than the turbine inlet temperature.")
    if arch.bpr_input:
        if o["vabi_backflow"] >= 0.995:
            w.append("VABI mismatch: bypass static pressure is at or above the core total "
                     "pressure at the mixer, so bypass air would flow back into the turbine "
                     "exit. Open the VABI, lower the fan pressure ratio or lower the bypass ratio.")
        elif o["m6"] > 0.8:
            w.append(f"VABI mismatch: core-side mixer Mach number is {o['m6']:.2f}. The core "
                     "pressure is far above the bypass pressure; close the VABI or raise the "
                     "bypass ratio.")
        elif o["m6"] < 0.12:
            w.append(f"VABI mismatch: core-side mixer Mach number is only {o['m6']:.2f}, "
                     "close to backflow.")
        if o["vabi_choke"] >= 1.0:
            w.append("VABI is choked at this open fraction; the bypass flow cannot pass. Open it further.")
    elif arch.mixed and not (0.1 < o["m16"] < 0.9):
        w.append(f"Mixer bypass-side Mach number {o['m16']:.2f} is outside 0.1 to 0.9.")
    if o["dt_precool"] > 0.5:
        why = ("the single-crystal blade metal limit" if o["t_coolant_req"] < p["tt3_max"]
               else "the compressor delivery limit")
        w.append(f"LN2 pre-cooler active: inlet air cooled by {o['dt_precool']:.0f} K "
                 f"(Tt2 {o['tt0']:.0f} to {o['tt2']:.0f} K) to hold {why}. "
                 f"LN2 flow {o['ln2_flow']:.1f} kg/s, {o['ln2_per_fuel']:.1f} times the fuel flow.")
    if o["t_blade"] > p["t_metal_max"] + 1.0:
        w.append(f"Single-crystal blade metal temperature {o['t_blade']:.0f} K is above the "
                 f"{p['t_metal_max']:.0f} K limit" + (" with the pre-cooler off" if not p["precool_auto"]
                 else " even with the pre-cooler at its minimum inlet temperature")
                 + ": lower the turbine inlet temperature or the pressure ratio.")
    if p["tt4"] > 1600.0:
        w.append(f"Turbine inlet temperature {p['tt4']:.0f} K needs active film cooling "
                 "(above about 1600 K for single-crystal blades). Cooling air is not in the cycle, "
                 "so thrust and fuel burn are optimistic.")
    elif p["tt4"] > 1300.0:
        w.append(f"Turbine inlet temperature {p['tt4']:.0f} K is above the uncooled limit "
                 "(about 1300 K); internal blade cooling is needed.")
    if o["thrust"] <= 0:
        w.append("Net thrust is not positive.")
    for k in ("npr9", "npr19", "npr39"):
        if k in o and o[k] < 1.05:
            w.append(f"Nozzle pressure ratio at station {k[3:]} is below 1.05.")
    if o["tt3"] > 1000.0:
        w.append(f"Compressor exit temperature {o['tt3']:.0f} K exceeds 1000 K.")
    return w
