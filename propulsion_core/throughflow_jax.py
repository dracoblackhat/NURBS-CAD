"""Nested concentric-stream throughflow in pure JAX.

For a given set of stage counts this computes, from the cycle result:

* hub and tip radii of the three concentric channels (core, second bypass,
  third stream) at every stage face, from compressible continuity. Where the
  streams still share one annulus (the fan), the channel boundaries are the
  dividing stream surfaces; behind a splitter they are duct walls.
* spool speeds, and per stage the loading psi = dh_stage / U_mean^2 and flow
  coefficient phi = Vx / U_mean.
* free-vortex (r * V_theta = const, constant Vx) blade metal angles at
  ``N_SPAN`` stations from hub to tip: beta1, beta2 for rotors and alpha1,
  alpha2 for stators. Compressor mean reaction is 0.5, raised where the hub
  of a low hub-to-tip stage would otherwise fall below 5 % reaction.

Everything is differentiable with respect to the cycle parameters; stage
counts are static integers (``Layout``). Radial rules match ``sizing.py``,
which draws the CAD contours through the same stations.

Angle convention (degrees, from the axial direction, positive in the
direction of rotation):
  compressors  alpha1 rotor inlet absolute (= stator exit), beta1 rotor inlet
               relative, beta2 rotor exit relative, alpha2 stator inlet.
  turbines     alpha1 vane inlet, alpha2 vane exit (= rotor inlet absolute),
               beta1 rotor inlet relative, beta2 rotor exit relative.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp

from .cycle_jax import Architecture, _cycle, mfp

N_SPAN = 5

CONSTANTS: dict[str, float] = dict(
    u_tip_fan=470.0, u_tip_hpc=470.0,
    m12=0.48, m13=0.45, m25=0.45, m3=0.28, m4=0.25, m45=0.40, m5=0.45,
    htr_hpc=0.55, wall=0.012, te=0.003, reaction=0.5,
)


@dataclass(frozen=True)
class Layout:
    """Static stage counts. n_front: fan stages ahead of the third-stream
    splitter (all fan stages of a 2-stream engine); n_rear: fan stages behind it."""
    three: bool
    n_front: int
    n_rear: int
    n_hpc: int
    n_hpt: int
    n_lpt: int


def _area(mdot, tt, pt, m, gam, r):
    return mdot * jnp.sqrt(tt) / (pt * mfp(m, gam, r))


def _lin(a, b, n):
    return a + (b - a) * jnp.linspace(0.0, 1.0, n + 1)


def _angles(comp_is_turbine, omega, psi, vx, r_hub, r_tip, reaction):
    """Free-vortex angles for stages given mean-line psi; arrays (n, N_SPAN)."""
    s = jnp.linspace(0.0, 1.0, N_SPAN)
    r = r_hub[:, None] + (r_tip - r_hub)[:, None] * s[None, :]
    rm = 0.5 * (r_hub + r_tip)
    um = omega * rm
    if comp_is_turbine:
        vt_in_m = um * (psi / 2 + 1.0 - reaction)     # rotor inlet swirl (vane exit)
        vt_out_m = vt_in_m - psi * um                 # rotor exit swirl
    else:
        # A free vortex drives hub reaction down as (r_mean / r_hub)^2. Raise the
        # mean reaction where needed to keep the hub at 5 % or more, but never
        # past the value that gives axial inflow at the mean radius.
        reaction = jnp.minimum(jnp.maximum(reaction, 1.0 - 0.95 * (r_hub / rm) ** 2),
                               1.0 - psi / 2)
        vt_in_m = um * (1.0 - reaction - psi / 2)     # rotor inlet swirl (stator exit)
        vt_out_m = um * (1.0 - reaction + psi / 2)    # rotor exit swirl
    vt_in = (vt_in_m * rm)[:, None] / r
    vt_out = (vt_out_m * rm)[:, None] / r
    u = omega * r
    vx = vx[:, None]
    deg = 180.0 / jnp.pi
    if comp_is_turbine:
        beta1 = jnp.arctan((vt_in - u) / vx) * deg
        beta2 = jnp.arctan((vt_out - u) / vx) * deg
        alpha1 = jnp.arctan(vt_out / vx) * deg        # vane inlet: swirl left by a rotor
        alpha2 = jnp.arctan(vt_in / vx) * deg         # vane exit
    else:
        beta1 = jnp.arctan((u - vt_in) / vx) * deg
        beta2 = jnp.arctan((u - vt_out) / vx) * deg
        alpha1 = jnp.arctan(vt_in / vx) * deg
        alpha2 = jnp.arctan(vt_out / vx) * deg
    # local reaction from the mean swirl: compressor 1 - Vt_mean/U, turbine 1 - Vt_mean/U + ... same form
    react = 1.0 - (vt_in + vt_out) / (2.0 * u)
    return dict(r=r, beta1=beta1, beta2=beta2, alpha1=alpha1, alpha2=alpha2, reaction=react)


def throughflow(layout: Layout, o: dict, p: dict, c: dict | None = None) -> dict:
    """o: cycle outputs, p: cycle parameters, c: CONSTANTS overrides (all JAX-traceable)."""
    c = {**CONSTANTS, **(c or {})}
    gc, cpc, gt, cpt = p["gamma_c"], p["cp_c"], p["gamma_t"], p["cp_t"]
    rc, rt = cpc * (gc - 1) / gc, cpt * (gt - 1) / gt
    mc, alpha, a3, f = o["mdot_core"], o["bpr"], o["bpr3"], o["f"]
    d = o["fan_diameter"]
    t_w = jnp.maximum(0.004, c["wall"] * d)
    te = c["te"]
    pi = jnp.pi
    if not layout.three:
        a3 = 0.0 * a3
    three = layout.three

    # ---- radial anchors (same rules as sizing.py)
    r_t2, r_h2 = d / 2, p["htr_fan"] * d / 2
    w_lp = c["u_tip_fan"] / r_t2
    m_all = (1 + alpha + a3) * mc
    if three:
        r_t12 = 0.98 * r_t2
        a_3 = _area(a3 * mc, o["tt12"], o["pt12"], c["m13"], gc, rc)
        r_s3 = jnp.sqrt(r_t12 ** 2 - a_3 / pi)
        r_t13 = (r_s3 - 2 * te) * 0.98
    else:
        a_3 = 0.0 * d
        r_t13 = 0.97 * r_t2
    a13 = _area((1 + alpha) * mc, o["tt13"], o["pt13"], c["m13"], gc, rc)
    r_h13 = jnp.sqrt(jnp.maximum(r_t13 ** 2 - a13 / pi, (1.08 * r_h2) ** 2))
    a21 = _area(mc, o["tt13"], o["pt13"], c["m25"], gc, rc)
    r_s = jnp.minimum(jnp.sqrt(r_h13 ** 2 + a21 / pi), r_t13 - 2.5 * t_w)
    r_t25 = jnp.minimum(r_s, jnp.sqrt(a21 / (pi * (1 - c["htr_hpc"] ** 2))))
    r_h25 = jnp.sqrt(jnp.maximum(r_t25 ** 2 - a21 / pi, (0.3 * r_t25) ** 2))
    r_mc = 0.5 * (r_t25 + r_h25)
    w_hp = c["u_tip_hpc"] / r_t25
    mg = (1 + f) * mc
    r_mt = 1.06 * r_mc
    a5 = _area(mg, o["tt5"], o["pt5"], c["m5"], gt, rt)
    r_ml = jnp.maximum(jnp.maximum(1.1 * r_mt, 0.5 * r_t2),
                       0.775 * jnp.sqrt(a5 / (pi * (1 - 0.55 ** 2))))
    r_l0 = r_mt + (r_ml - r_mt) * (0.5 if layout.n_lpt > 1 else 1.0)
    # ducts behind the splitters (constant area at the fan-exit Mach number)
    a_b2 = _area(alpha * mc, o["tt13"], o["pt13"] * p["pi_duct"], c["m13"], gc, rc)

    def faces_compressor(n, tt_a, pt_a, tt_b, e, m_a, m_b, mdot, frac):
        tt = tt_a + (tt_b - tt_a) * jnp.concatenate([jnp.zeros(1), jnp.cumsum(frac)])
        pt = pt_a * (tt / tt_a) ** (gc * e / (gc - 1))
        m = _lin(m_a, m_b, n)
        return tt, pt, m, _area(mdot, tt, pt, m, gc, rc)

    def faces_turbine(n, tt_a, pt_a, tt_b, e, m_a, m_b):
        tt = _lin(tt_a, tt_b, n)
        pt = pt_a * (tt / tt_a) ** (gt / ((gt - 1) * e))
        m = _lin(m_a, m_b, n)
        return tt, pt, m, _area(mg, tt, pt, m, gt, rt)

    def vx_of(tt, m, gam, r):
        return m * jnp.sqrt(gam * r * tt / (1 + 0.5 * (gam - 1) * m * m))

    def stage_avg(x):
        return 0.5 * (x[:-1] + x[1:])

    def channels(r_hub, r_tip, shared, core_frac=None, b2_frac=None):
        """(n_faces, 3, 2) hub/tip radii of core, bypass 2, third stream.
        shared: which streams flow inside (r_hub, r_tip) at these faces."""
        span = r_tip ** 2 - r_hub ** 2
        if shared == "all":
            r1 = jnp.sqrt(r_hub ** 2 + core_frac * span)
            r2 = jnp.sqrt(r_hub ** 2 + (core_frac + b2_frac) * span)
            core, b2, b3 = (r_hub, r1), (r1, r2), (r2, r_tip)
        elif shared == "core+b2":
            r1 = jnp.sqrt(r_hub ** 2 + core_frac * span)
            b3_in = r_tip + t_w
            core, b2 = (r_hub, r1), (r1, r_tip)
            b3 = (b3_in, jnp.sqrt(b3_in ** 2 + a_3 / pi))
        else:                                   # core alone; ducts outside
            b2_in = jnp.maximum(r_s + te, r_tip + t_w)
            b2_out = jnp.sqrt(b2_in ** 2 + a_b2 / pi)
            b3_in = b2_out + t_w
            core, b2 = (r_hub, r_tip), (b2_in, b2_out)
            b3 = (b3_in, jnp.sqrt(b3_in ** 2 + a_3 / pi))
        return jnp.stack([jnp.stack(core, -1), jnp.stack(b2, -1), jnp.stack(b3, -1)], 1)

    out = {}
    x_c = 1.0 / (1 + alpha + a3)
    x_b = alpha / (1 + alpha + a3)

    def compressor(name, n, tt_a, pt_a, tt_b, e, m_a, m_b, mdot, omega, rt_a, rt_b,
                   mean_radius, shared, cf, bf, dh_total):
        # work split: fraction of the component's enthalpy rise done by each stage
        frac = c.get("split_" + name)
        frac = jnp.ones(n) / n if frac is None else jnp.asarray(frac) / jnp.sum(jnp.asarray(frac))
        tt, pt, m, area = faces_compressor(n, tt_a, pt_a, tt_b, e, m_a, m_b, mdot, frac)
        if mean_radius is None:
            r_tip = _lin(rt_a, rt_b, n)
            r_hub = jnp.sqrt(jnp.maximum(r_tip ** 2 - area / pi, (0.05 * r_tip) ** 2))
        else:
            h = area / (2 * pi * mean_radius)
            r_hub, r_tip = mean_radius - h / 2, mean_radius + h / 2
        rm = stage_avg(0.5 * (r_hub + r_tip))
        um = omega * rm
        dh = dh_total * frac
        psi = dh / um ** 2
        vx = stage_avg(vx_of(tt, m, gc, rc))
        ang = _angles(False, omega, psi, vx, stage_avg(r_hub), stage_avg(r_tip), c["reaction"])
        out[name] = dict(tt=tt, pt=pt, mach=m, area=area, r_hub=r_hub, r_tip=r_tip,
                         channels=channels(r_hub, r_tip, shared, cf, bf),
                         psi=psi, phi=vx / um, u_mean=um, u_tip=omega * stage_avg(r_tip),
                         dh=dh, work_split=frac, **ang)

    def turbine(name, n, tt_a, pt_a, tt_b, e, m_a, m_b, omega, rm_a, rm_b, dh_total):
        tt, pt, m, area = faces_turbine(n, tt_a, pt_a, tt_b, e, m_a, m_b)
        rmf = _lin(rm_a, rm_b, n)
        h = area / (2 * pi * rmf)
        r_hub, r_tip = rmf - h / 2, rmf + h / 2
        rm = stage_avg(rmf)
        um = omega * rm
        dh = dh_total / n
        psi = dh / um ** 2
        vx = stage_avg(vx_of(tt, m, gt, rt))
        ang = _angles(True, omega, psi, vx, stage_avg(r_hub), stage_avg(r_tip), c["reaction"])
        out[name] = dict(tt=tt, pt=pt, mach=m, area=area, r_hub=r_hub, r_tip=r_tip,
                         channels=channels(r_hub, r_tip, "core"),
                         psi=psi, phi=vx / um, u_mean=um, u_tip=omega * stage_avg(r_tip),
                         dh=dh * jnp.ones(n), **ang)

    if three:
        compressor("fan_front", layout.n_front, o["tt2"], o["pt2"], o["tt12"], p["e_f"],
                   p["m2"], c["m12"], m_all, w_lp, r_t2, r_t12, None, "all", x_c, x_b,
                   cpc * (o["tt12"] - o["tt2"]))
        compressor("fan_rear", layout.n_rear, o["tt12"], o["pt12"], o["tt13"], p["e_f"],
                   c["m12"], c["m13"], (1 + alpha) * mc, w_lp, r_s3 - 2 * te, r_t13, None,
                   "core+b2", 1.0 / (1 + alpha), None, cpc * (o["tt13"] - o["tt12"]))
    else:
        compressor("fan_front", layout.n_front, o["tt2"], o["pt2"], o["tt13"], p["e_f"],
                   p["m2"], c["m13"], m_all, w_lp, r_t2, r_t13, None, "all", x_c, x_b,
                   cpc * (o["tt13"] - o["tt2"]))
    compressor("hpc", layout.n_hpc, o["tt13"], o["pt13"], o["tt3"], p["e_c"], c["m25"],
               c["m3"], mc, w_hp, None, None, r_mc, "core", None, None, o["w_hpc"])
    turbine("hpt", layout.n_hpt, o["tt4"], o["pt4"], o["tt45"], p["e_th"], c["m4"], c["m45"],
            w_hp, r_mt, r_mt, o["w_hpc"] / (p["eta_m"] * (1 + f)))
    turbine("lpt", layout.n_lpt, o["tt45"], o["pt45"], o["tt5"], p["e_tl"], c["m45"], c["m5"],
            w_lp, r_l0, r_ml, o["w_lpt"] / (p["eta_m"] * (1 + f)))
    r_out = jnp.stack([jnp.max(out[k]["channels"][:, 2, 1]) for k in out] + [r_t2])
    out["r_max"] = jnp.max(r_out)
    out["frontal_area"] = pi * out["r_max"] ** 2      # flow-path envelope, without casing
    out["rpm_lp"] = w_lp * 30.0 / pi
    out["rpm_hp"] = w_hp * 30.0 / pi
    out["splitters"] = dict(core=r_s, third=r_s3 if three else jnp.nan * d)
    return out


@lru_cache(maxsize=None)
def throughflow_fn(layout: Layout):
    """Jitted (cycle outputs, parameters, constants) -> throughflow."""
    return jax.jit(lambda o, p, c: throughflow(layout, o, p, c))


@lru_cache(maxsize=None)
def cycle_throughflow_fn(arch: Architecture, layout: Layout):
    """Jitted end-to-end map: cycle parameters -> (cycle outputs, throughflow).
    Differentiate this for gradients of radii, loading or blade angles with
    respect to any cycle parameter."""
    def run(p, c):
        o = _cycle(arch, p)
        return o, throughflow(layout, o, p, c)
    return jax.jit(run)
