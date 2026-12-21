"""Preliminary flowpath sizing: annulus radii, stage counts, spool speeds,
mean-line blade angles and the axisymmetric contours the CAD is built from.

Lengths are in metres, x is the engine axis (0 at the fan face, aft
positive). This is conceptual sizing from continuity at assumed axial Mach
numbers and stage loading limits; it is the starting geometry for detailed
aero design, not a substitute for it.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .cycle import Architecture, analyze, full_params

SIZING_DEFAULTS = dict(
    fan_spr_max=1.9, hpc_spr_max=1.38, psi_hpt=1.9, psi_lpt=2.4,
    u_tip_fan=470.0, u_tip_fan_hbpr=430.0, u_tip_hpc=470.0,
    m13=0.45, m25=0.45, m3=0.28, m4=0.25, m45=0.40, m5=0.45,
    htr_hpc=0.55, phi_c=0.5, phi_t=0.6,
    ar_fan=2.3, ar_hpc=(2.2, 1.2), ar_hpt=1.4, ar_lpt=(2.2, 4.0),
    wall=0.012,          # casing thickness / fan diameter
    te=0.003,            # trailing edge thickness [m]
    inlet_length=0.30,   # inlet duct length / fan diameter
    ab_length=1.3,       # afterburner length / tailpipe diameter
    # user hardware choices (None = sized automatically)
    fan_stages=None, adaptive_fan_stages=None, hpc_stages=None, hpt_stages=None,
    lpt_stages=None, blisks=(),
    _auto=(),            # internal: stage counts that were raised automatically
    # share of each compressor's work per stage: {"fan_front": [...], "fan_rear": [...],
    # "hpc": [...]} (fan_front = stages ahead of the third-stream splitter); None = equal
    work_split=None,
    # guardrails
    psi_warn=0.45,
    tip_speed_limit=dict(fan=("Ti-6Al-4V", 490.0), hpc=("Ti-6Al-4V / Inconel 718", 500.0),
                         hpt=("CMSX-4", 520.0), lpt=("Inconel 718", 430.0)),
)


def blisk_rows(arch, n_front, n_rear, counts, blisks) -> set[tuple[str, int]]:
    """Translate names like fan_1 / adaptive_1 / hpc_2 to (component, stage).
    In a 3-stream engine adaptive_k is the k-th front (third-stream) fan stage
    and fan_k the k-th stage behind the third-stream splitter."""
    out = set()
    for name in blisks or ():
        comp, _, k = str(name).rpartition("_")
        if not k.isdigit() or comp not in ("fan", "adaptive", "hpc", "hpt", "lpt"):
            raise ValueError(f"blisk stage '{name}' is not of the form fan_1, adaptive_1, hpc_1, hpt_1, lpt_1")
        k = int(k)
        if comp == "adaptive":
            if arch.streams != 3:
                raise ValueError(f"blisk stage '{name}': only a 3-stream engine has adaptive fan stages")
            lim, key = n_front, ("fan", k)
        elif comp == "fan":
            lim = n_rear if arch.streams == 3 else n_front
            key = ("fan", k + (n_front if arch.streams == 3 else 0))
        else:
            lim, key = counts[comp], (comp, k)
        if not 1 <= k <= lim:
            raise ValueError(f"blisk stage '{name}' does not exist: there are {lim} such stages")
        out.add(key)
    return out


def _area(mdot, tt, pt, m, gam, r):
    mfp = m * math.sqrt(gam / r) * (1 + 0.5 * (gam - 1) * m * m) ** (-(gam + 1) / (2 * (gam - 1)))
    return mdot * math.sqrt(tt) / (pt * mfp)


class _Contour:
    """Piecewise-monotone radius curve through control points."""

    def __init__(self):
        self.pts: list[tuple[float, float]] = []

    def add(self, x, r):
        if self.pts and x <= self.pts[-1][0] + 1e-6:
            x = self.pts[-1][0] + 1e-4
        self.pts.append((float(x), float(r)))

    def fn(self):
        x, r = zip(*self.pts)
        return PchipInterpolator(x, r, extrapolate=True)

    @property
    def x0(self):
        return self.pts[0][0]

    @property
    def x1(self):
        return self.pts[-1][0]


def _sample(f, x0, x1, n=40):
    x = x0 + (x1 - x0) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    return [[float(a), float(b)] for a, b in zip(x, f(x))]


def size_engine(arch: Architecture, params: dict | None = None,
                cycle: dict | None = None, options: dict | None = None) -> dict:
    p = full_params(params)
    o = cycle or analyze(arch, p)
    s = dict(SIZING_DEFAULTS)
    s.update({k: v for k, v in (options or {}).items() if k in s})
    unknown = set(options or {}) - set(s)
    if unknown:
        raise ValueError(f"unknown sizing options: {sorted(unknown)}")

    def pick(key, auto, lo=1, hi=20):
        v = s[key]
        if v is None:
            return auto
        if not lo <= int(v) <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        return int(v)
    if o["thrust"] <= 0 or o["bpr"] <= 0 or o["f"] <= 0 or not all(
            math.isfinite(v) for v in o.values() if isinstance(v, float)):
        raise ValueError("the cycle is not physical, so no geometry can be sized: "
                         + " ".join(o.get("warnings", [])))
    three = arch.streams == 3
    gc, cpc, gt, cpt = p["gamma_c"], p["cp_c"], p["gamma_t"], p["cp_t"]
    rc, rt = cpc * (gc - 1) / gc, cpt * (gt - 1) / gt
    mc, alpha, a3, f = o["mdot_core"], o["bpr"], o["bpr3"], o["f"]
    D = o["fan_diameter"]
    t_w = max(0.004, s["wall"] * D)
    te = s["te"]
    rows: list[dict] = []
    stages: list[dict] = []

    # ---------------- radial sizing
    r_t2, r_h2 = D / 2, p["htr_fan"] * D / 2
    hbpr = alpha + a3 > 3.0
    u_fan = s["u_tip_fan_hbpr"] if hbpr else s["u_tip_fan"]
    w_lp = u_fan / r_t2
    if three:
        if p["fpr3"] >= p["fpr"]:
            raise ValueError("the adaptive fan pressure ratio FPR3 must be below the fan pressure ratio")
        n_f1 = pick("adaptive_fan_stages", max(1, math.ceil(math.log(p["fpr3"]) / math.log(s["fan_spr_max"]) - 1e-9)), 1, 4)
        n_f2 = pick("fan_stages", max(1, math.ceil(math.log(p["fpr"] / p["fpr3"]) / math.log(s["fan_spr_max"]) - 1e-9)), 1, 5)
    else:
        n_f1 = pick("fan_stages", max(1, math.ceil(math.log(p["fpr"]) / math.log(s["fan_spr_max"]) - 1e-9)), 1, 6)
        n_f2 = 0

    def n_loaded(n0, dh, omega, rm_in, rm_out, cap):
        """Smallest stage count >= n0 that keeps every stage at or below psi_warn."""
        n = n0
        while n < cap:
            rm = [rm_in + (i + 0.5) / n * (rm_out - rm_in) for i in range(n)]
            if max(dh / n / (omega * r) ** 2 for r in rm) <= s["psi_warn"]:
                break
            n += 1
        return n

    # station 12 (3-stream): all flow, then the outer part leaves
    if three:
        r_t12 = 0.98 * r_t2
        a12 = _area((1 + alpha + a3) * mc, o["tt12"], o["pt12"], 0.48, gc, rc)
        r_h12 = math.sqrt(max(r_t12 ** 2 - a12 / math.pi, (1.05 * r_h2) ** 2))
        a_3 = _area(a3 * mc, o["tt12"], o["pt12"], s["m13"], gc, rc)
        r_s3 = math.sqrt(r_t12 ** 2 - a_3 / math.pi)       # third-stream inner wall
        r_t13 = (r_s3 - 2 * te) * 0.98
    else:
        r_t13 = 0.97 * r_t2
    a13 = _area((1 + alpha) * mc, o["tt13"], o["pt13"], s["m13"], gc, rc)
    r_h13 = math.sqrt(max(r_t13 ** 2 - a13 / math.pi, (1.08 * r_h2) ** 2))
    rm2 = 0.5 * (r_t2 + r_h2)
    if three:
        rm12 = 0.5 * (r_t12 + r_h12)
        if s["adaptive_fan_stages"] is None:
            n_f1 = n_loaded(n_f1, cpc * (o["tt12"] - o["tt2"]), w_lp, rm2, rm12, 4)
        if s["fan_stages"] is None:
            n_f2 = n_loaded(n_f2, cpc * (o["tt13"] - o["tt12"]), w_lp, rm12, 0.5 * (r_t13 + r_h13), 5)
    elif s["fan_stages"] is None:
        n_f1 = n_loaded(n_f1, cpc * (o["tt13"] - o["tt2"]), w_lp, rm2, 0.5 * (r_t13 + r_h13), 6)
    a21 = _area(mc, o["tt13"], o["pt13"], s["m25"], gc, rc)
    r_s = math.sqrt(r_h13 ** 2 + a21 / math.pi)             # core splitter
    r_s = min(r_s, r_t13 - 2.5 * t_w)
    # HPC
    r_t25 = min(r_s, math.sqrt(a21 / (math.pi * (1 - s["htr_hpc"] ** 2))))
    r_h25 = math.sqrt(max(r_t25 ** 2 - a21 / math.pi, (0.3 * r_t25) ** 2))
    r_mc = 0.5 * (r_t25 + r_h25)
    a_3x = _area(mc, o["tt3"], o["pt3"], s["m3"], gc, rc)
    h3 = a_3x / (2 * math.pi * r_mc)
    n_hpc = pick("hpc_stages", max(1, math.ceil(math.log(o["pi_c"]) / math.log(s["hpc_spr_max"]) - 1e-9)), 1, 20)
    w_hp = s["u_tip_hpc"] / r_t25
    if s["hpc_stages"] is None:
        n_hpc = n_loaded(n_hpc, o["w_hpc"], w_hp, r_mc, r_mc, 20)
    # turbines
    mg = (1 + f) * mc
    r_mt = 1.06 * r_mc
    h4 = _area(mg, o["tt4"], o["pt4"], s["m4"], gt, rt) / (2 * math.pi * r_mt)
    a45 = _area(mg, o["tt45"], o["pt45"], s["m45"], gt, rt)
    h45 = a45 / (2 * math.pi * r_mt)
    dh_hpt = o["w_hpc"] / (p["eta_m"] * (1 + f))
    n_hpt = pick("hpt_stages", min(3, max(1, math.ceil(dh_hpt / (s["psi_hpt"] * (w_hp * r_mt) ** 2) - 1e-9))), 1, 4)
    a5 = _area(mg, o["tt5"], o["pt5"], s["m5"], gt, rt)
    r_ml = max(1.1 * r_mt, 0.5 * r_t2, 0.775 * math.sqrt(a5 / (math.pi * (1 - 0.55 ** 2))))
    h5 = a5 / (2 * math.pi * r_ml)
    dh_lpt = o["w_lpt"] / (p["eta_m"] * (1 + f))
    n_lpt = pick("lpt_stages", min(9, max(1, math.ceil(dh_lpt / (s["psi_lpt"] * (w_lp * r_ml) ** 2) - 1e-9))), 1, 12)
    blisk = blisk_rows(arch, n_f1, n_f2, dict(hpc=n_hpc, hpt=n_hpt, lpt=n_lpt), s["blisks"])
    split = {}
    for key, n in (("fan_front", n_f1), ("fan_rear", n_f2), ("hpc", n_hpc)):
        w = (s["work_split"] or {}).get(key)
        if w is None or n == 0:
            split[key] = [1.0 / max(n, 1)] * n
            continue
        if len(w) != n or min(w) <= 0:
            raise ValueError(f"work_split['{key}'] needs {n} positive values, one per stage")
        split[key] = [float(v) / sum(w) for v in w]
    bad = set(s["work_split"] or {}) - {"fan_front", "fan_rear", "hpc"}
    if bad:
        raise ValueError(f"work_split keys must be fan_front, fan_rear or hpc, not {sorted(bad)}")
    h45l = a45 / (2 * math.pi * (0.5 * (r_mt + r_ml)))

    # ---------------- axial layout and contours
    hub, tip_core, fan_tip = _Contour(), _Contour(), _Contour()
    L_in = s["inlet_length"] * D
    L_sp = 1.1 * r_h2
    for th in np.linspace(0, math.pi / 2, 9)[:-1]:
        hub.add(-L_sp * math.cos(th), r_h2 * math.sin(th))
    hub.add(0.0, r_h2)
    fan_tip.add(-L_in, r_t2 * 1.03)
    fan_tip.add(-0.4 * L_in, r_t2 * 1.005)
    fan_tip.add(0.0, r_t2)

    def stage_rows(comp, idx, x, rh0, rt0, rh1, rt1, ar_r, ar_s, spool, omega,
                   dh, turbine, vx, label=None, lidx=None):
        """Append rotor+stator (or vane+rotor) rows; returns exit x."""
        h = 0.5 * ((rt0 - rh0) + (rt1 - rh1))
        rm = 0.25 * (rt0 + rh0 + rt1 + rh1)
        c_r, c_s = h / ar_r, h / ar_s
        u = omega * rm
        psi = dh / u ** 2
        phi = vx / u
        if turbine:
            b2 = math.atan((psi / 2 - 0.5) / phi)
            b3 = math.atan((psi / 2 + 0.5) / phi)
            rotor = dict(stagger=math.degrees((b3 - b2) / 2), camber=math.degrees(b2 + b3), tc=0.16)
            vane = dict(stagger=-math.degrees(b3) * 0.6, camber=math.degrees(b3 + b2) * 0.75, tc=0.14)
            order = [("stator", vane, c_s), ("rotor", rotor, c_r)]
            sol = 1.1
        else:
            b1 = math.atan((0.5 + psi / 2) / phi)
            b2 = math.atan(max(0.5 - psi / 2, -0.2) / phi)
            rotor = dict(stagger=math.degrees((b1 + b2) / 2), camber=math.degrees(b1 - b2), tc=0.06)
            vane = dict(stagger=-math.degrees((b1 + b2) / 2) * 0.5, camber=math.degrees(b1 - b2), tc=0.07)
            order = [("rotor", rotor, c_r), ("stator", vane, c_s)]
            sol = 1.3
        L = 0.0
        specs = []
        for kind, ang, c in order:
            cax = c * max(math.cos(math.radians(ang["stagger"])), 0.45)
            specs.append((kind, ang, c, cax))
            L += cax * 1.3
        xx = x
        for kind, ang, c, cax in specs:
            frac0 = (xx - x) / L
            frac1 = (xx + cax - x) / L
            n = int(round(2 * math.pi * rm * sol / c))
            n = max(9, min(n, 160))
            if kind == "rotor":
                n += (n % 2 == 0)          # odd rotor counts
            rows.append(dict(
                name=f"{label or comp}_{kind}_{lidx or idx}", component=comp, kind=kind,
                shroud=label == "adaptive_fan" and kind == "rotor",
                spool=spool if kind == "rotor" else None, stage=idx,
                x0=xx, cax=cax, chord=c, count=n,
                r_hub=(rh0 + frac0 * (rh1 - rh0), rh0 + frac1 * (rh1 - rh0)),
                r_tip=(rt0 + frac0 * (rt1 - rt0), rt0 + frac1 * (rt1 - rt0)),
                r_mean=rm, **ang))
            xx += cax * 1.3
        stages.append(dict(component=comp, stage=idx, psi=psi, phi=phi, u_mean=u,
                           dh=dh, r_mean=rm, height=h))
        return x + L

    a0c = math.sqrt(gc * rc * o["tt2"])
    # fan
    x = 0.0
    n_fan = n_f1 + n_f2
    dh_f1 = cpc * (o["tt12"] - o["tt2"]) if three else cpc * (o["tt13"] - o["tt2"])
    dh_f2 = cpc * (o["tt13"] - o["tt12"]) if three else 0.0
    rt_end1 = r_t12 if three else r_t13
    rh_end1 = r_h12 if three else r_h13
    for i in range(n_f1):
        a, b = i / n_f1, (i + 1) / n_f1
        x = stage_rows("fan", i + 1, x,
                       r_h2 + a * (rh_end1 - r_h2), r_t2 + a * (rt_end1 - r_t2),
                       r_h2 + b * (rh_end1 - r_h2), r_t2 + b * (rt_end1 - r_t2),
                       s["ar_fan"], s["ar_fan"] * 1.3, "lp", w_lp, dh_f1 * split["fan_front"][i],
                       False, 0.5 * a0c, "adaptive_fan" if three else "fan", i + 1)
        hub.add(x, r_h2 + b * (rh_end1 - r_h2))
        fan_tip.add(x, r_t2 + b * (rt_end1 - r_t2))
    mid_tip = None
    x12 = x
    if three:
        x_s3 = x + 0.02 * D
        mid_tip = _Contour()
        mid_tip.add(x_s3, r_s3 - 0.5 * te)
        x = x_s3 + 0.04 * D
        mid_tip.add(x, r_s3 - 2 * te)
        for i in range(n_f2):
            a, b = i / n_f2, (i + 1) / n_f2
            rt_a = r_s3 - 2 * te + a * (r_t13 - r_s3 + 2 * te)
            rt_b = r_s3 - 2 * te + b * (r_t13 - r_s3 + 2 * te)
            x = stage_rows("fan", n_f1 + i + 1, x,
                           r_h12 + a * (r_h13 - r_h12), rt_a,
                           r_h12 + b * (r_h13 - r_h12), rt_b,
                           s["ar_fan"], s["ar_fan"] * 1.3, "lp", w_lp, dh_f2 * split["fan_rear"][i],
                           False, 0.5 * a0c, "fan", i + 1)
            hub.add(x, r_h12 + b * (r_h13 - r_h12))
            mid_tip.add(x, rt_b)
    x13 = x
    main_tip = mid_tip if three else fan_tip     # outer wall of core + bypass
    # core splitter and gooseneck
    x_s = x13 + 0.02 * D
    tip_core.add(x_s, r_s - 0.5 * te)
    x25 = x_s + 0.06 * D + 1.6 * abs(r_s - r_t25)
    hub.add(x25, r_h25)
    tip_core.add(x25, r_t25)
    # HPC at constant mean radius
    x = x25
    a25s = math.sqrt(gc * rc * o["tt13"])
    for i in range(n_hpc):
        a, b = i / n_hpc, (i + 1) / n_hpc
        ha = (r_t25 - r_h25) + a * (h3 - (r_t25 - r_h25))
        hb = (r_t25 - r_h25) + b * (h3 - (r_t25 - r_h25))
        ar = s["ar_hpc"][0] + a * (s["ar_hpc"][1] - s["ar_hpc"][0])
        x = stage_rows("hpc", i + 1, x, r_mc - ha / 2, r_mc + ha / 2,
                       r_mc - hb / 2, r_mc + hb / 2, ar, ar * 1.2, "hp", w_hp,
                       o["w_hpc"] * split["hpc"][i], False, 0.45 * a25s)
        hub.add(x, r_mc - hb / 2)
        tip_core.add(x, r_mc + hb / 2)
    x3 = x
    # combustor
    L_b = 0.16 + 0.10 * math.sqrt(mc / 50.0)
    h_b = max(2.6 * h3, 0.05)
    r_mb = 0.5 * (r_mc + r_mt)
    hub.add(x3 + 0.45 * L_b, r_mb - h_b / 2)
    tip_core.add(x3 + 0.45 * L_b, r_mb + h_b / 2)
    x4 = x3 + L_b
    hub.add(x4, r_mt - h4 / 2)
    tip_core.add(x4, r_mt + h4 / 2)
    # HPT
    x = x4
    a4s = math.sqrt(gt * rt * o["tt4"])
    for i in range(n_hpt):
        a, b = i / n_hpt, (i + 1) / n_hpt
        ha, hb = h4 + a * (h45 - h4), h4 + b * (h45 - h4)
        x = stage_rows("hpt", i + 1, x, r_mt - ha / 2, r_mt + ha / 2,
                       r_mt - hb / 2, r_mt + hb / 2, s["ar_hpt"], s["ar_hpt"],
                       "hp", w_hp, dh_hpt / n_hpt, True, 0.45 * a4s)
        hub.add(x, r_mt - hb / 2)
        tip_core.add(x, r_mt + hb / 2)
    x45 = x
    # LPT
    x = x45 + 0.03 * D + 1.2 * (r_ml - r_mt) / max(n_lpt, 2) * 1.0
    r_l0 = r_mt + (r_ml - r_mt) * (0.5 if n_lpt > 1 else 1.0)
    h_l0 = a45 / (2 * math.pi * r_l0)
    hub.add(x, r_l0 - h_l0 / 2)
    tip_core.add(x, r_l0 + h_l0 / 2)
    a45s = math.sqrt(gt * rt * o["tt45"])
    for i in range(n_lpt):
        a, b = i / n_lpt, (i + 1) / n_lpt
        ra, rb = r_l0 + a * (r_ml - r_l0), r_l0 + b * (r_ml - r_l0)
        ha, hb = h_l0 + a * (h5 - h_l0), h_l0 + b * (h5 - h_l0)
        ar = s["ar_lpt"][0] + a * (s["ar_lpt"][1] - s["ar_lpt"][0])
        x = stage_rows("lpt", i + 1, x, ra - ha / 2, ra + ha / 2, rb - hb / 2,
                       rb + hb / 2, ar, ar, "lp", w_lp, dh_lpt / n_lpt, True,
                       0.45 * a45s)
        hub.add(x, rb - hb / 2)
        tip_core.add(x, rb + hb / 2)
    x5 = x
    r_h5, r_t5 = r_ml - h5 / 2, r_ml + h5 / 2
    L_cone = r_h5 / math.tan(math.radians(20.0))
    x_c = x5 + L_cone

    def cone(xq):
        return max(r_h5 * (1 - (xq - x5) / L_cone), 0.0)

    cowl_out, case_in = _Contour(), _Contour()
    third = None
    nozzles = {}
    if arch.mixed:
        x6 = x5 + 0.35 * L_cone
        r6o = math.sqrt(cone(x6) ** 2 + o["a6"] / math.pi)
        tip_core.add(x6, r6o)
        r16i = r6o + te
        r16o = math.sqrt(r16i ** 2 + o["a16"] / math.pi)
        a6a = o["a6"] + o["a16"]
        r8 = math.sqrt(o["a8_9"] / math.pi)
        r9 = math.sqrt(o["a9_9"] / math.pi)
        r_tp = max(math.sqrt(a6a / math.pi), 1.08 * r8)
        x7 = max(x_c, x6 + 1.2 * r_tp) + (s["ab_length"] * 2 * r_tp if arch.afterburner else 0.1 * r_tp)
        x8 = x7 + max((r_tp - r8) / math.tan(math.radians(22.0)), 0.25 * r8)
        x9 = x8 + (max((r9 - r8) / math.tan(math.radians(10.0)), 0.3 * r8) if arch.nozzle != "conv" else 0.0)
        x_end_cowl = x6
        nozzles["main"] = dict(x_throat=x8, x_exit=x9, r_throat=r8, r_exit=max(r9, r8),
                               a_throat=o["a8_9"], a_exit=o["a9_9"])
    else:
        x9c = x5 + 0.45 * L_cone
        r_o9 = math.sqrt(cone(x9c) ** 2 + o["a9_9"] / math.pi)
        tip_core.add(x9c, r_o9)
        x_end_cowl = x9c
        x19 = min(max(x_s + 0.5 * D, x25 + 0.3 * (x3 - x25)), x5)
        nozzles["core"] = dict(x_exit=x9c, r_inner=cone(x9c), r_outer=r_o9, a_exit=o["a9_9"])
    f_tc = tip_core.fn()
    f_hub_pre = hub.fn()

    # bypass inner wall (cowl outer surface)
    r_bi0 = r_s + 0.5 * te
    r_bi1 = (r6o + te) if arch.mixed else (r_o9 + te)
    xs_c = x_s + (x_end_cowl - x_s) * 0.5 * (1 - np.cos(np.linspace(0, math.pi, 48)))
    for i, xq in enumerate(xs_c):
        tt = i / (len(xs_c) - 1)
        thick = te + (t_w - te) * math.sin(math.pi * tt) ** 0.5 if 0 < tt < 1 else 0.5 * te
        lin = r_bi0 + tt * (r_bi1 - r_bi0)
        r = max(lin, float(f_tc(xq)) + thick) if 0 < tt < 1 else (r_bi0 if tt == 0 else r_bi1)
        cowl_out.add(xq, r)
    f_bi = cowl_out.fn()

    # bypass outer wall = main case inner contour
    a_b0 = math.pi * (r_t13 ** 2 - (r_s + 0.5 * te) ** 2)
    for cp_ in main_tip.pts:
        case_in.add(*cp_)
    if arch.mixed:
        for xq in np.linspace(x_s, x6, 12)[1:]:
            tt = (xq - x_s) / (x6 - x_s)
            ab = a_b0 + tt * (o["a16"] - a_b0)
            case_in.add(xq, math.sqrt(float(f_bi(xq)) ** 2 + ab / math.pi))
        for xq in np.linspace(x6, x7, 6)[1:]:
            tt = (xq - x6) / (x7 - x6)
            r_here = math.sqrt(a6a / math.pi + cone(xq) ** 2)
            case_in.add(xq, r_here + tt * (r_tp - math.sqrt(a6a / math.pi)))
        case_in.add(x8, r8)
        if x9 > x8:
            case_in.add(x9, max(r9, r8))
        x_exit = x9
    else:
        a19 = o["a9_19"]
        for xq in np.linspace(x_s, x19, 8)[1:]:
            tt = (xq - x_s) / (x19 - x_s)
            ab = a_b0 + tt * (a19 - a_b0)
            case_in.add(xq, math.sqrt(float(f_bi(xq)) ** 2 + ab / math.pi))
        x_exit = x19
        nozzles["bypass"] = dict(x_exit=x19, r_inner=float(f_bi(x19)),
                                 r_outer=case_in.pts[-1][1], a_exit=a19)
    f_ci = case_in.fn()

    def shell_outer(f_in, x0, x1, n=64, t=t_w, front_ramp=True):
        c = _Contour()
        for xq in x0 + (x1 - x0) * 0.5 * (1 - np.cos(np.linspace(0, math.pi, n))):
            tt = (xq - x0) / (x1 - x0)
            thick = te + (t - te) * min(1.0, 6 * tt if front_ramp else 1.0, 6 * (1 - tt)) ** 0.7
            c.add(xq, float(f_in(xq)) + thick)
        return c

    case_out = shell_outer(f_ci, case_in.x0, x_exit, front_ramp=three)   # 2-stream: joins the intake lip
    f_co = case_out.fn()
    if three:
        third = _Contour()
        for cp_ in fan_tip.pts:
            third.add(*cp_)
        # third stream leaves at the main throat plane; with the ejector nozzle
        # its outer wall carries on as a shroud around the divergent section
        x8 = nozzles["main"]["x_exit" if arch.nozzle == "ejector" else "x_throat"]
        a39 = o["a9_39"]
        for xq in np.linspace(x_s3, x8, 14)[1:]:
            tt = (xq - x_s3) / (x8 - x_s3)
            a_here = a_3 + min(1.0, tt / 0.9) ** 2 * (a39 - a_3)
            third.add(xq, math.sqrt(float(f_co(xq)) ** 2 + a_here / math.pi))
        f_3i = third.fn()
        outer_out = shell_outer(f_3i, third.x0, x8, front_ramp=False)
        nozzles["third"] = dict(x_exit=x8, r_inner=float(f_co(x8)),
                                r_outer=third.pts[-1][1], a_exit=a39)

    # hub aft: tail cone / plug
    hub.add(x5 + 0.5 * L_cone, cone(x5 + 0.5 * L_cone))
    hub.add(x_c, 0.0)
    f_hub = hub.fn()

    # attach final radii to blade rows from the true contours
    for r in rows:
        r["blisk"] = r["kind"] == "rotor" and (r["component"], r["stage"]) in blisk
        xa, xb = r["x0"], r["x0"] + r["cax"]
        if r["component"] == "fan":
            f_t = fan_tip.fn() if (not three or r["stage"] <= n_f1) else mid_tip.fn()
        else:
            f_t = f_tc
        r["r_hub"] = [float(f_hub(xa)), float(f_hub(xb))]
        r["r_tip"] = [float(f_t(xa)), float(f_t(xb))]

    # ---------------- throughflow: nested channel radii and spanwise blade angles
    import jax.numpy as jnp

    from .throughflow_jax import CONSTANTS as TF_CONST, Layout, throughflow_fn
    layout = Layout(three, n_f1, n_f2, n_hpc, n_hpt, n_lpt)
    tf_c = {**TF_CONST, **{k: s[k] for k in ("m13", "m25", "m3", "m4", "m45", "m5", "htr_hpc", "wall", "te")},
            "u_tip_fan": u_fan, "u_tip_hpc": s["u_tip_hpc"]}
    tf_in = {k: jnp.asarray(float(v)) for k, v in tf_c.items()}
    tf_in.update({"split_" + k: jnp.asarray(v) for k, v in split.items() if v})
    tf = throughflow_fn(layout)({k: jnp.asarray(v) for k, v in o.items() if isinstance(v, float)},
                                {k: jnp.asarray(v) for k, v in p.items()}, tf_in)
    tf = {k: ({q: np.asarray(v).tolist() for q, v in d.items()} if isinstance(d, dict)
              else float(d)) for k, d in tf.items()}
    # The throughflow is the reference for stage loading. If a count that was
    # chosen automatically still leaves a stage above the limit, add one and resize.
    auto_keys = {"fan_front": "adaptive_fan_stages" if three else "fan_stages",
                 "fan_rear": "fan_stages", "hpc": "hpc_stages"}
    for comp, cap in (("fan_front", 4 if three else 6), ("fan_rear", 5), ("hpc", 20)):
        key = auto_keys[comp]
        n = len(tf.get(comp, {}).get("psi", []))
        was_auto = (options or {}).get(key) is None or key in s["_auto"]
        if n and was_auto and n < cap and not s["work_split"] and max(tf[comp]["psi"]) > s["psi_warn"]:
            return size_engine(arch, params, cycle, {**(options or {}), key: n + 1,
                                                     "_auto": tuple(set(s["_auto"]) | {key})})
    for q in stages:
        key = q["component"] if q["component"] != "fan" else (
            "fan_front" if q["stage"] <= n_f1 else "fan_rear")
        i = q["stage"] - 1 - (n_f1 if key == "fan_rear" else 0)
        q.update(psi=tf[key]["psi"][i], phi=tf[key]["phi"][i], u_mean=tf[key]["u_mean"][i],
                 dh=tf[key]["dh"][i] if "dh" in tf[key] else q["dh"])
    for r in rows:
        if r["component"] == "fan":
            key, i = ("fan_front", r["stage"] - 1) if r["stage"] <= n_f1 else ("fan_rear", r["stage"] - 1 - n_f1)
        else:
            key, i = r["component"], r["stage"] - 1
        d = tf[key]
        b1, b2 = np.array(d["beta1"][i]), np.array(d["beta2"][i])
        a1, a2 = np.array(d["alpha1"][i]), np.array(d["alpha2"][i])
        turb = r["component"] in ("hpt", "lpt")
        if r["kind"] == "rotor":
            stag, cam = (b1 + b2) / 2 * (-1 if turb else 1), b1 - b2
        else:                       # stator turns alpha2 -> alpha1; turbine vane alpha1 -> alpha2
            stag, cam = -(a1 + a2) / 2, (a2 - a1)
        r["span"] = dict(r=d["r"][i], stagger=stag.tolist(), camber=np.abs(cam).tolist(),
                         inlet=(b1 if r["kind"] == "rotor" else (a1 if turb else a2)).tolist(),
                         outlet=(b2 if r["kind"] == "rotor" else (a2 if turb else a1)).tolist())

    # ---------------- bodies (closed r-x profiles: outer contour, inner contour)
    bodies = []

    def body(name, group, outer, inner, color, material, moving=None):
        bodies.append(dict(name=name, group=group, outer=outer, inner=inner, loop=None,
                           color=color, material=material, spool=moving, meta={}))

    body("spinner_fan_hub", "lp_rotor", _sample(f_hub, hub.x0, x13, 36), None,
         "#9aa4b1", "Ti-6Al-4V", "lp")
    body("core_centerbody", "core", _sample(f_hub, x13, x5, 70), None,
         "#7d8794", "Inconel 718")
    body("tail_cone" if arch.mixed else "exhaust_plug", "exhaust",
         _sample(f_hub, x5, x_c, 14), None, "#6b6f75", "Inconel 625")

    def shell(name, group, f_out, f_in, xa, xb, color, material, n=50):
        body(name, group, _sample(f_out, xa, xb, n), _sample(f_in, xa, xb, n), color, material)

    # inner core casing, with the VABI ring (mixed) or the core nozzle (separate) at its aft end
    shell("core_casing", "core", f_bi, f_tc, x_s, x5, "#c08a3e", "Inconel 718", 60)
    if arch.mixed:
        shell("vabi_splitter", "mixer", f_bi, f_tc, x5, x_end_cowl, "#e0c060", "Inconel 625", 16)
        bodies[-1]["meta"] = dict(vabi_open=p["vabi"] if arch.bpr_input else None,
                                  bypass_area_m2=o["a16"], core_area_m2=o["a6"])
    else:
        shell("nozzle_exit", "exhaust", f_bi, f_tc, x5, x_end_cowl, "#8a8f96", "Inconel 625", 20)
        bodies[-1]["meta"] = dict(stream="core", exit_area_m2=o["a9_9"])

    # outermost wall: intake lip, then the duct / shroud
    x_in, xf = fan_tip.x0, 0.1 * fan_tip.x0
    f_oi, f_oo = (f_3i, outer_out.fn()) if three else (f_ci, f_co)
    t_f, t_lip, a_n = float(f_oo(xf) - f_oi(xf)), 2.2 * t_w, 0.3
    xi = 0.5 * (1 - np.cos(np.linspace(0, math.pi, 44)))
    xs_l = x_in + xi * (xf - x_in)
    thick_l = np.where(xi < a_n, t_lip * np.sqrt(np.clip(1 - (1 - xi / a_n) ** 2, 0, 1)),
                       t_lip + (t_f - t_lip) * (xi - a_n) / (1 - a_n))
    lip = [[float(x), float(f_oi(x))] for x in xs_l[::-1]] + [
        [float(x), float(f_oi(x) + t)] for x, t in zip(xs_l[1:], thick_l[1:])]
    bodies.append(dict(name="intake_lip", group="intake", outer=None, inner=None, loop=lip,
                       loop_kind="spline", color="#d7dde4", material="Ti-6Al-4V / PMC", spool=None,
                       meta=dict(highlight_radius_m=float(f_oi(x_in)), throat_radius_m=r_t2)))
    if three:
        shell("bypass_duct_2", "case", f_co, f_ci, case_in.x0, x7, "#4f7fa8", "Ti-6Al-4V", 60)
        shell("nozzle_exit", "exhaust", f_co, f_ci, x7, x_exit, "#8a8f96", "Inconel 625 / CMC", 24)
        shell("third_stream_shroud", "case", f_oo, f_oi, xf, third.x1, "#b9c2cc", "Ti-6Al-4V / PMC", 60)
        bodies[-1]["meta"] = dict(exit_area_m2=o["a9_39"], ejector=arch.nozzle == "ejector")
    elif arch.mixed:
        shell("bypass_duct_2", "case", f_co, f_ci, xf, x7, "#b9c2cc", "Ti-6Al-4V / PMC", 60)
        shell("nozzle_exit", "exhaust", f_co, f_ci, x7, x_exit, "#8a8f96", "Inconel 625 / CMC", 24)
    else:
        shell("bypass_duct_2", "case", f_co, f_ci, xf, x_exit, "#b9c2cc", "Ti-6Al-4V / PMC", 60)
        bodies[-1]["meta"] = dict(exit_area_m2=o["a9_19"])
    for b in bodies:
        if b["name"] == "nozzle_exit" and arch.mixed:
            b["meta"] = dict(stream="core + bypass 2", throat_area_m2=o["a8_9"],
                             exit_area_m2=o["a9_9"], type=arch.nozzle)

    # annular combustor liner: U-section (dome forward, open to the turbine)
    xl0, xl1 = x3 + 0.18 * L_b, x3 + 0.93 * L_b
    xq = np.linspace(xl0, xl1, 15)
    gap_c = 0.5 * (f_tc(xq) + f_hub_pre(xq))
    rc_l = float(np.mean(gap_c))
    h_l = 2 * 0.72 * float(np.min(np.minimum(f_tc(xq) - rc_l, rc_l - f_hub_pre(xq))))
    t_l = max(0.0012, 0.05 * h_l)
    if h_l > 4 * t_l:
        def arc(r, a0, a1):
            return [[xl0 + h_l / 2 + r * math.cos(a), rc_l + r * math.sin(a)]
                    for a in np.linspace(a0, a1, 13)]
        liner = ([[xl1, rc_l + h_l / 2]] + arc(h_l / 2, math.pi / 2, 3 * math.pi / 2)
                 + [[xl1, rc_l - h_l / 2], [xl1, rc_l - h_l / 2 + t_l]]
                 + arc(h_l / 2 - t_l, 3 * math.pi / 2, math.pi / 2) + [[xl1, rc_l + h_l / 2 - t_l]])
        bodies.append(dict(name="combustor_liner", group="core", outer=None, inner=None,
                           loop=[[float(a), float(b)] for a, b in liner], loop_kind="polygon",
                           color="#b5532a", material="Hastelloy X / CMC", spool=None,
                           meta=dict(height_m=h_l, wall_m=t_l, length_m=xl1 - xl0)))

    x_min = fan_tip.x0
    x_max = max(x_exit, x_c if not arch.mixed else x_exit)
    r_max = max(max(q[1] for q in (b["outer"] or b["loop"])) for b in bodies)
    summary = dict(
        n_fan=n_fan, n_fan_front=n_f1, n_fan_rear=n_f2, n_hpc=n_hpc, n_hpt=n_hpt,
        n_lpt=n_lpt, rpm_lp=w_lp * 30 / math.pi, rpm_hp=w_hp * 30 / math.pi,
        length=x_max - x_min, max_diameter=2 * r_max, fan_diameter=D,
        hub_tip_fan=p["htr_fan"], blade_rows=len(rows),
        blades=sum(r["count"] for r in rows),
        an2_lpt=a5 * (w_lp * 30 / math.pi) ** 2,
        hpc_exit_height=h3, wall_thickness=t_w,
        blisk_stages=sorted(str(b) for b in s["blisks"]),
        nozzle_throat_area=o["a8_9"], nozzle_exit_area=o["a9_9"],
    )
    st = [("2", 0.0, r_h2, r_t2), ("13", x13, r_h13, r_t13), ("25", x25, r_h25, r_t25),
          ("3", x3, r_mc - h3 / 2, r_mc + h3 / 2), ("4", x4, r_mt - h4 / 2, r_mt + h4 / 2),
          ("45", x45, r_mt - h45 / 2, r_mt + h45 / 2), ("5", x5, r_h5, r_t5)]
    if three:
        st.insert(1, ("12", x12, r_h12, r_t12))
    stations = [dict(name=n, x=xx, r_hub=a, r_tip=b, area=math.pi * (b * b - a * a))
                for n, xx, a, b in st]
    warnings = []
    # with the third stream throttled the flow it would carry is not swallowed here
    tips = dict(fan=w_lp * r_t2, hpc=w_hp * r_t25, hpt=w_hp * (r_mt + h45 / 2), lpt=w_lp * r_t5)
    summary["tip_speeds"] = tips
    label = dict(fan="Fan", hpc="HPC", hpt="HPT", lpt="LPT")
    for comp in ("fan", "hpc"):
        hot = [q for q in stages if q["component"] == comp and q["psi"] > s["psi_warn"]]
        if hot:
            worst = max(hot, key=lambda q: q["psi"])
            warnings.append(
                f"{label[comp]} stage loading is above {s['psi_warn']:.2f} on "
                f"{len(hot)} of {sum(q['component'] == comp for q in stages)} stages "
                f"(highest {worst['psi']:.2f} at stage {worst['stage']}): surge and stall risk. "
                "Add stages or lower the pressure ratio.")
    for comp, u in tips.items():
        alloy, lim = s["tip_speed_limit"][comp]
        if u > lim:
            warnings.append(f"{label[comp]} tip speed {u:.0f} m/s is above the {lim:.0f} m/s "
                            f"limit used for {alloy}.")
    if h3 < 0.012:
        warnings.append(f"HPC exit blade height is {h3 * 1000:.1f} mm; below about 12 mm "
                        "tip-clearance losses become severe. Raise mass flow or lower OPR.")
    if n_lpt >= 9:
        warnings.append("LPT stage count hit the limit of 9; loading is above the target.")
    # blade sections: family, thickness, metal angles, camber and stagger per span station
    from .airfoils.design import design_rows, loading_warnings
    blade_summary = design_rows(rows, tf, float(p["gamma_c"]), float(p["gamma_t"]))
    airfoils = dict(rows=blade_summary, warnings=loading_warnings(blade_summary))
    return dict(summary=summary, stations=stations, rows=rows, stages=stages, airfoils=airfoils,
                bodies=bodies, nozzles=nozzles, warnings=warnings, throughflow=tf,
                throughflow_constants={k: float(v) for k, v in tf_c.items()},
                layout=[three, n_f1, n_f2, n_hpc, n_hpt, n_lpt], work_split=split,
                extent=dict(x_min=x_min, x_max=x_max, r_max=r_max))
