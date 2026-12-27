"""Physics-driven blade auto-designer and selector.

``design_engine_blading(geometry, mode=...)`` takes the sized engine (the
``geometry`` dict of ``size_engine`` / ``EngineSpec.design()``) and uses the
throughflow's spanwise relative Mach numbers, turning and Lieblein diffusion
factors to give every blade row its sections.

auto       NACA 65 or CDA where the relative inlet Mach number is below 0.80,
           DCA from 0.80 to 1.05, MCA from 1.05 up (fan and adaptive-flade
           tips); turbine cascade profiles on HPT/LPT rotors and vanes. The
           family may change along one blade (spanwise hybrid); the CAD loft
           blends neighbouring families.
catalogue  one or more rows start from a catalogue baseline (NASA Stage 37 for
           an HPC stage, VKI LS89 for an HPT vane, T106A for an LPT row ...)
           and JAX + SLSQP morph camber, stagger and t/c until the row gives
           the wanted pressure ratio at the wanted mass flow.

Guardrails: Lieblein diffusion factor above 0.55, a blade passage that chokes
before the design flow, centrifugal root stress above the material allowable
and trailing edges thinner than can be made.

The row models are mean-line / strip models on the throughflow stations (see
``compressor_rotor_model`` and ``morph_turbine_seed``); they are meant to put
a seeded blade on the engine's design point, not to replace a CFD check.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import catalogue as C
from . import design as D
from . import generators as G
from . import sections as S

jax.config.update("jax_enable_x64", True)

R_GAS = 287.05
RAD = math.pi / 180.0


@dataclass(frozen=True)
class Guardrails:
    df_limit: float = 0.55                 # Lieblein diffusion factor
    choke_margin: float = 0.0              # throat must exceed the choking throat by this fraction
    te_min_compressor: float = 0.30e-3     # trailing-edge thickness [m]
    te_min_turbine: float = 0.60e-3
    # (density [kg/m3], allowable centrifugal root stress [Pa]) per component
    materials: dict = field(default_factory=lambda: dict(
        fan=("Ti-6Al-4V", 4430.0, 480e6), hpc=("Ti-6Al-4V / IN718", 4430.0, 480e6),
        hpt=("single-crystal nickel", 8700.0, 380e6), lpt=("single-crystal nickel", 8700.0, 420e6)))


GUARD = Guardrails()

#: catalogue entries that make sense as a seed for each kind of row
SEED_HINTS = dict(fan=["nasa_rotor_67", "nasa_stage_35", "nasa_stage_37"],
                  hpc=["nasa_stage_37", "nasa_stage_35", "nasa_stage_36", "nasa_stage_38"],
                  hpt=["vki_ls89"], lpt=["t106a", "t106c"])


# ------------------------------------------------------------ row flow data
def row_context(row: dict, tf: dict, gamma_c: float = 1.4, gamma_t: float = 1.3) -> SimpleNamespace:
    """Flow seen by one blade row at the throughflow span stations (SI, degrees).

    Angles are in the common frame (positive against rotation) and in the
    row's own frame of reference: relative for rotors, absolute for vanes."""
    comp = row["component"]
    turbine = comp in ("hpt", "lpt")
    if comp == "fan":
        n_front = len(tf["fan_front"]["psi"])
        key = "fan_front" if row["stage"] <= n_front or "fan_rear" not in tf else "fan_rear"
        i = row["stage"] - 1 - (n_front if key == "fan_rear" else 0)
    else:
        key, i = comp, row["stage"] - 1
    d = tf[key]
    gam = gamma_t if turbine else gamma_c
    cp = gam * R_GAS / (gam - 1)
    r = np.asarray(d["r"][i], float)
    vx = float(d["phi"][i] * d["u_mean"][i])
    a1, a2 = np.asarray(d["alpha1"][i], float), np.asarray(d["alpha2"][i], float)
    b1, b2 = np.asarray(d["beta1"][i], float), np.asarray(d["beta2"][i], float)
    tt, pt = np.asarray(d["tt"], float), np.asarray(d["pt"], float)
    rotor = row["kind"] == "rotor"
    t = lambda a: np.tan(np.radians(a))                                   # noqa: E731
    c = lambda a: np.cos(np.radians(a))                                   # noqa: E731
    # absolute state at the row inlet face and the absolute swirl there
    if not turbine and rotor:
        fin, fout, a_in, face = b1, b2, a1, i
    elif not turbine:
        fin, fout, a_in, face = -a2, -a1, a2, min(i + 1, len(tt) - 1)
    elif not rotor:
        fin, fout, a_in, face = -a1, -a2, a1, i
    else:
        fin, fout, a_in, face = -b1, -b2, a2, i
    tt_abs, pt_abs = float(tt[face]), float(pt[face])
    v_abs = vx / c(a_in)
    ts = tt_abs - v_abs ** 2 / (2 * cp)
    ps = pt_abs * (ts / tt_abs) ** (gam / (gam - 1))
    w_in, w_out = vx / c(fin), vx / c(fout)
    tt_frame = ts + w_in ** 2 / (2 * cp)                                  # total state in the row's frame
    pt_frame = ps * (tt_frame / ts) ** (gam / (gam - 1))
    mach_in = w_in / np.sqrt(gam * R_GAS * np.maximum(ts, 120.0))
    ts_out = np.maximum(tt_frame - w_out ** 2 / (2 * cp), 120.0)
    mach_out = w_out / np.sqrt(gam * R_GAS * ts_out)
    area = float(d["area"][face])
    rho = float(np.mean(ps / (R_GAS * ts)))
    mass_flow = rho * vx * area
    if turbine:                                                           # exit continuity in the row's frame
        p_out = pt_frame * (ts_out / tt_frame) ** (gam / (gam - 1))
        mass_flow = float(np.mean(p_out / (R_GAS * ts_out))) * vx * area
    rpm = float(tf["rpm_lp"] if row.get("spool", "lp") == "lp" else tf["rpm_hp"])
    # blade speed from the velocity triangles (compressors) so the strip model closes on the throughflow
    u = vx * (t(a1) + t(b1)) if not turbine else rpm * 2 * math.pi / 60 * r
    span = (r - r[0]) / max(r[-1] - r[0], 1e-9)
    stage_pr = float(pt[min(i + 1, len(pt) - 1)] / pt[i])
    return SimpleNamespace(key=key, stage=i, turbine=turbine, rotor=rotor, gam=gam, cp=cp, r=r, span=span, vx=vx,
                           u=np.asarray(u, float), omega=rpm * 2 * math.pi / 60, alpha_in=np.asarray(a_in, float),
                           flow_in=np.asarray(fin, float), flow_out=np.asarray(fout, float), mach_in=mach_in,
                           mach_out=mach_out, tt_abs=tt_abs, pt_abs=pt_abs, tt_frame=tt_frame, pt_frame=pt_frame,
                           ts=ts, ps=ps, area=area, mass_flow=mass_flow, stage_pr=stage_pr,
                           chord=float(row["chord"]), count=int(row["count"]),
                           pitch=2 * math.pi * r / int(row["count"]))


# ------------------------------------------------------------- guardrails
def _area_ratio(m, gam):
    """A*/A for Mach number ``m`` (<= 1 everywhere, 1 at Mach 1)."""
    return m * ((gam + 1) / 2) ** ((gam + 1) / (2 * (gam - 1))) * (1 + 0.5 * (gam - 1) * m * m) ** (-(gam + 1) / (2 * (gam - 1)))


def _normal_shock_pt(m, gam):
    m = jnp.maximum(m, 1.0)
    return (((gam + 1) * m * m) / ((gam - 1) * m * m + 2)) ** (gam / (gam - 1)) * \
        ((gam + 1) / (2 * gam * m * m - (gam - 1))) ** (1 / (gam - 1))


def _metrics_fn(family: str):
    def f(gen, pitch):
        up, lo = gen.coordinates(81)
        p = G.outline(up, lo)
        q = p + jnp.stack([0.0 * pitch, pitch])
        gap = jnp.min(jnp.sqrt(jnp.sum((p[:, None, :] - q[None, :, :]) ** 2, -1)))
        return G.area(up, lo), G.max_thickness(up, lo), gap
    return jax.jit(f)


_METRICS: dict = {}


def section_generator(sec: dict, chord: float, pitch: float):
    """The JAX generator of one section dict (stored parameters win over the recipe)."""
    if "generator" in sec:
        prm = {k: v for k, v in sec["generator"].items() if v is not None}
        cls = G.GENERATORS[sec["family"]]
        if sec["family"] == "cda":
            prm = dict(prm, suction=jnp.asarray(prm["suction"]), pressure=jnp.asarray(prm["pressure"]))
        return cls(**prm)
    g = G.from_section(sec, chord, pitch)
    if sec["family"] == "cda":
        g = g._replace(suction=jnp.asarray(g.suction), pressure=jnp.asarray(g.pressure))
    return g


def match_turbine_throats(row: dict, ctx: SimpleNamespace, margin: float = 0.0) -> None:
    """Throat-area matching: give every turbine section of the row a generator
    whose throat follows the gauging rule for the station's exit flow angle,
    ``o = s cos(alpha2)``. Sections that already carry a generator (catalogue
    seeds) are left alone; a section whose exit wedge would leave -3 to 15
    degrees keeps the default throat."""
    need = ctx.pitch * np.cos(np.radians(ctx.flow_out)) * (1.0 + margin)
    for k, sec in enumerate(row["sections"]):
        if "generator" in sec or sec["family"] != "turbine":
            continue
        gen = G.from_section(sec, ctx.chord, float(ctx.pitch[k]))
        gen = gen._replace(radius=float(ctx.r[k]), n_blades=float(ctx.count))
        new = gen._replace(throat=float(need[k]))
        w = float(new.info()["wedge_out"])
        if -3.0 <= w <= 15.0:
            gen = new
        sec["generator"] = gen.to_dict()


def row_guardrails(row: dict, ctx: SimpleNamespace, guard: Guardrails = GUARD) -> dict:
    """Throat, root-stress and trailing-edge checks of one row on its generator sections."""
    areas, gaps, te, tmax = [], [], [], []
    for k, sec in enumerate(row["sections"]):
        gen = section_generator(sec, ctx.chord, float(ctx.pitch[k]))
        fam = sec["family"] if sec["family"] in G.GENERATORS else "naca65"
        if fam not in _METRICS:
            _METRICS[fam] = _metrics_fn(fam)
        a, t, gap = _METRICS[fam](gen._replace(**{f: jnp.asarray(getattr(gen, f), float) for f in gen._fields
                                                   if getattr(gen, f) is not None}), float(ctx.pitch[k]))
        areas.append(float(a)); tmax.append(float(t)); gaps.append(float(gap))
        te.append(2.0 * float(gen.info()["r_te"]))
    gam = ctx.gam
    if ctx.turbine:
        # the passage must pass the exit flow: o >= s cos(a2) A*/A(M2)
        need = ctx.pitch * np.cos(np.radians(ctx.flow_out)) * np.asarray(_area_ratio(np.minimum(ctx.mach_out, 1.0), gam))
    else:
        # inlet stream tube s cos(b1) must fit through the throat; behind a normal shock when supersonic
        ar = np.asarray(_area_ratio(np.minimum(ctx.mach_in, 1.0), gam)) / np.asarray(_normal_shock_pt(ctx.mach_in, gam))
        need = ctx.pitch * np.cos(np.radians(ctx.flow_in)) * ar
    margin = np.asarray(gaps) / np.maximum(need, 1e-12) - 1.0
    out = dict(throat=gaps, throat_required=need.tolist(), throat_margin=margin.tolist(), te_thickness=te,
               max_thickness=tmax, section_area=areas)
    warnings = []
    k = int(np.argmin(margin))
    if margin[k] < guard.choke_margin:
        warnings.append(f"{row['name']}: passage chokes before the design flow at {ctx.span[k] * 100:.0f} % span "
                        f"(throat {gaps[k] * 1e3:.2f} mm, {need[k] * 1e3:.2f} mm needed at Mach "
                        f"{(ctx.mach_out if ctx.turbine else ctx.mach_in)[k]:.2f}): thin the section, open the stagger or lower solidity.")
    te_min = guard.te_min_turbine if ctx.turbine else guard.te_min_compressor
    if min(te) < te_min:
        warnings.append(f"{row['name']}: trailing edge {min(te) * 1e3:.2f} mm thick, below the {te_min * 1e3:.2f} mm "
                        "manufacturing limit: raise the trailing-edge radius or the chord.")
    if ctx.rotor:
        name, rho, allow = guard.materials[row["component"]]
        a, r = np.asarray(areas), ctx.r
        pull = rho * ctx.omega ** 2 * float(np.sum(0.5 * (a[1:] * r[1:] + a[:-1] * r[:-1]) * np.diff(r)))
        stress = pull / max(a[0], 1e-12)
        out.update(root_stress=stress, root_stress_allowable=allow, material=name)
        if stress > allow:
            warnings.append(f"{row['name']}: centrifugal root stress {stress / 1e6:.0f} MPa above the {allow / 1e6:.0f} MPa "
                            f"allowable for {name}: taper the blade (thinner tip, thicker root) or lower the tip speed.")
    out["warnings"] = warnings
    return out


# ----------------------------------------------- compressor rotor strip model
def compressor_rotor_model(x, c):
    """Differentiable strip model of a compressor rotor on the span stations.

    ``x`` = [stagger change hub, tip, camber change hub, tip (deg), ln(t/c scale)];
    ``c`` holds the seed blade and the flow (JAX arrays). Euler work with
    Carter deviation, Lieblein profile loss on the diffusion factor, an
    incidence bucket and a normal-shock share above Mach 1. Returns a dict."""
    ds = x[0] + (x[1] - x[0]) * c.span
    dc = x[2] + (x[3] - x[2]) * c.span
    tcs = jnp.exp(x[4])
    k1 = c.k1 + ds + 0.5 * dc
    k2 = c.k2 + ds - 0.5 * dc
    vx = c.vx * c.flow_scale
    ta = jnp.tan(c.alpha_in * RAD)
    b1 = jnp.arctan((c.u - vx * ta) / vx)
    inc = b1 / RAD - k1
    theta = k1 - k2
    dev = (0.23 + 0.1 * jnp.abs(k2) / 50.0) * theta / jnp.sqrt(c.sigma)
    b2 = (k2 + dev) * RAD
    ct1, ct2 = vx * ta, c.u - vx * jnp.tan(b2)
    dh = c.u * (ct2 - ct1)
    gam, cp = c.gam, c.cp
    ts = c.tt - (vx * vx + ct1 * ct1) / (2 * cp)
    m1 = vx / jnp.cos(b1) / jnp.sqrt(gam * R_GAS * ts)
    cb1, cb2 = jnp.cos(b1), jnp.cos(b2)
    df = 1.0 - cb1 / cb2 + (jnp.tan(b1) - jnp.tan(b2)) * cb1 / (2.0 * c.sigma)
    dfc = jnp.clip(df, 0.0, 0.9)
    omega_p = 2.0 * c.sigma / cb2 * (cb1 / cb2) ** 2 * 0.0035 * (1.0 + 3.5 * dfc + 37.0 * dfc ** 4)
    omega = omega_p * (1.0 + ((inc - c.inc_design) / 6.0) ** 2)
    shock = _normal_shock_pt(m1, gam) ** 0.7
    q_ratio = 1.0 - (1.0 + 0.5 * (gam - 1) * m1 * m1) ** (-gam / (gam - 1))
    pr_k = (1.0 + dh / (cp * c.tt)) ** (gam / (gam - 1)) * (1.0 - omega * q_ratio) * shock
    w = c.r / jnp.sum(c.r)
    tc = c.tc * tcs
    # passage throat against the choking throat (covered-passage entrance estimate)
    o_est = c.pitch * jnp.cos(k1 * RAD) - 0.6 * tc * c.chord
    need = c.pitch * cb1 * _area_ratio(jnp.minimum(m1, 1.0), gam) / _normal_shock_pt(m1, gam)
    return dict(pressure_ratio=jnp.sum(w * pr_k), work=jnp.sum(w * dh), incidence=inc, deviation=dev, kappa1=k1,
                kappa2=k2, tc=tc, diffusion_factor=df, mach=m1, flow_in=b1 / RAD, flow_out=b2 / RAD,
                choke_margin=o_est / need - 1.0, alpha_out=jnp.arctan(ct2 / vx) / RAD,
                efficiency=(jnp.sum(w * pr_k) ** ((gam - 1) / gam) - 1.0) * cp * c.tt / jnp.sum(w * dh))


def _slsqp(obj, eqs, x0, bounds, maxiter=200, ftol=1e-12):
    """SLSQP with exact JAX gradients for the objective and the equality constraints."""
    vg = jax.jit(jax.value_and_grad(obj))
    ce = jax.jit(eqs)
    cj = jax.jit(jax.jacfwd(eqs))

    def fun(x):
        v, g = vg(jnp.asarray(x))
        return float(v), np.asarray(g, float)
    res = minimize(fun, np.asarray(x0, float), jac=True, method="SLSQP", bounds=bounds,
                   constraints=[dict(type="eq", fun=lambda x: np.atleast_1d(np.asarray(ce(jnp.asarray(x)), float)),
                                     jac=lambda x: np.atleast_2d(np.asarray(cj(jnp.asarray(x)), float)))],
                   options=dict(maxiter=maxiter, ftol=ftol))
    return res


def morph_compressor_seed(entry_id: str, geometry: dict, target: str, pressure_ratio: float | None = None,
                          mass_flow: float | None = None, part: str | None = None, fit: str = "axial_chord",
                          guard: Guardrails = GUARD) -> dict:
    """Drop a catalogue rotor or stage into the engine and morph it onto a target.

    The catalogue blade is first scaled into the row (``instantiate_catalogue_stage``),
    then SLSQP changes the rotor's stagger and camber (each linear hub to tip)
    and its t/c so that the strip model gives ``pressure_ratio`` (rotor total
    pressure ratio; default the engine stage's) with design incidence at mid
    span at ``mass_flow`` (default the engine's flow through the row). A stator
    of a seeded stage is re-cambered to take the morphed rotor's exit swirl."""
    inst = C.instantiate_catalogue_stage(entry_id, geometry, target, part, fit)
    g, tf = inst["geometry"], geometry["throughflow"]
    tc_const = geometry.get("throughflow_constants", {})
    gam_c = float(tc_const.get("gamma_c", 1.4))
    warnings = list(inst["warnings"])
    report = dict(entry=entry_id, target=target, similarity=inst["similarity"])
    if "rotor" not in inst["rows"]:
        raise ValueError(f"'{entry_id}' was instantiated without a rotor; the morph needs one")
    row = inst["rows"]["rotor"]
    ctx = row_context(row, tf, gam_c)
    secs = row["sections"]
    pr_t = float(pressure_ratio if pressure_ratio is not None else ctx.stage_pr)
    md_t = float(mass_flow if mass_flow is not None else ctx.mass_flow)
    mach = np.array([s["mach"] for s in secs])
    c = SimpleNamespace(span=jnp.asarray(ctx.span), k1=jnp.asarray([s["metal_in"] for s in secs]),
                        k2=jnp.asarray([s["metal_out"] for s in secs]), tc=jnp.asarray([s["tc"] for s in secs]),
                        sigma=jnp.asarray([s["solidity"] for s in secs]), u=jnp.asarray(ctx.u), vx=ctx.vx,
                        flow_scale=md_t / ctx.mass_flow, alpha_in=jnp.asarray(ctx.alpha_in), tt=ctx.tt_abs,
                        gam=ctx.gam, cp=ctx.cp, r=jnp.asarray(ctx.r), pitch=jnp.asarray(ctx.pitch), chord=ctx.chord,
                        inc_design=jnp.asarray(np.clip((mach - 0.8) / 0.4, 0.0, 1.0) * 3.0))
    mid = len(secs) // 2

    def obj(x):
        m = compressor_rotor_model(x, c)
        return (jnp.sum((m["incidence"] - c.inc_design) ** 2) / 9.0
                + 1e-3 * jnp.sum(x[:4] ** 2) + 5.0 * x[4] ** 2
                + 400.0 * jnp.sum(jax.nn.relu(m["diffusion_factor"] - guard.df_limit) ** 2)
                + 400.0 * jnp.sum(jax.nn.relu(-m["choke_margin"]) ** 2))

    def eqs(x):
        m = compressor_rotor_model(x, c)
        return jnp.stack([m["pressure_ratio"] - pr_t, (m["incidence"][mid] - c.inc_design[mid]) / 10.0])
    x0 = np.zeros(5)
    seed = {k: np.asarray(v).tolist() for k, v in compressor_rotor_model(jnp.asarray(x0), c).items()}
    res = _slsqp(obj, eqs, x0, [(-30, 30), (-30, 30), (-40, 40), (-40, 40), (-0.4, 0.4)])
    x = jnp.asarray(res.x)
    m = {k: np.asarray(v).tolist() for k, v in compressor_rotor_model(x, c).items()}
    resid = np.abs(np.asarray(eqs(x)))
    ok = bool(resid[0] < 1e-6 * pr_t and resid[1] < 1e-6)
    if not ok:
        warnings.append(f"{row['name']}: the morph did not reach the target (pressure ratio {m['pressure_ratio']:.4f} "
                        f"against {pr_t:.4f}); the seed is too far from this duty: {res.message}")
    for k, s in enumerate(secs):
        cam = m["kappa1"][k] - m["kappa2"][k]
        le, _ = S.edge_angles(s["family"], cam, s["params"])
        s.update(metal_in=m["kappa1"][k], metal_out=m["kappa2"][k], camber=cam, tc=m["tc"][k],
                 stagger=m["kappa1"][k] - le, incidence=m["incidence"][k], deviation=m["deviation"][k],
                 diffusion_factor=m["diffusion_factor"][k], mach=m["mach"][k], flow_in=m["flow_in"][k],
                 flow_out=m["flow_out"][k], turning=m["flow_in"][k] - m["flow_out"][k], morphed=True)
    row.update(stagger=abs(secs[mid]["stagger"]), camber=abs(secs[mid]["camber"]), tc=secs[mid]["tc"])
    if max(m["diffusion_factor"]) > guard.df_limit:
        warnings.append(f"{row['name']}: diffusion factor {max(m['diffusion_factor']):.2f} above {guard.df_limit:.2f} "
                        "after the morph: this pressure ratio is too much for one row at this speed.")
    report["rotor"] = dict(row=row["name"], converged=ok, iterations=int(res.nit), optimizer=str(res.message), target_pressure_ratio=pr_t,
                           target_mass_flow=md_t, pressure_ratio=m["pressure_ratio"], efficiency=m["efficiency"],
                           seed_pressure_ratio=seed["pressure_ratio"], seed_incidence=seed["incidence"],
                           incidence=m["incidence"], diffusion_factor=m["diffusion_factor"],
                           stagger_change=[float(res.x[0]), float(res.x[1])], camber_change=[float(res.x[2]), float(res.x[3])],
                           tc_scale=float(math.exp(res.x[4])), mach=m["mach"], choke_margin=m["choke_margin"])
    if "stator" in inst["rows"]:
        st = inst["rows"]["stator"]
        for k, s in enumerate(st["sections"]):
            fin = -m["alpha_out"][k]                                     # common frame: stators mirrored
            turning = fin - s["flow_out"]
            dev = D.carter_deviation(turning, s["solidity"], s["flow_out"])
            sg = 1.0 if turning >= 0 else -1.0
            k1, k2 = fin, s["flow_out"] - sg * dev
            le, _ = S.edge_angles(s["family"], k1 - k2, s["params"])
            s.update(flow_in=fin, turning=turning, metal_in=k1, metal_out=k2, camber=k1 - k2, stagger=k1 - le,
                     incidence=0.0, deviation=dev, morphed=True)
        q = st["sections"][len(st["sections"]) // 2]
        st.update(stagger=abs(q["stagger"]), camber=abs(q["camber"]))
        report["stator"] = dict(row=st["name"], recambered=True, camber_mid=q["camber"])
    return dict(geometry=g, rows=inst["rows"], report=report, warnings=warnings)


# ------------------------------------------------------- turbine seed morph
def _seed_turbine(entry_id: str) -> dict:
    """Per-chord Pritchard parameters of a cascade entry."""
    e = C.get(entry_id)
    if e.cascade is None:
        raise ValueError(f"'{entry_id}' is not a turbine cascade entry")
    v = lambda k, dflt=None: e.design[k].value if k in e.design else dflt     # noqa: E731
    chord, pitch = float(v("chord")), float(v("pitch"))
    stg, a_in, a_out = float(v("stagger")), float(v("inlet_angle")), float(v("exit_angle"))
    zeta = 10.0 if "ls89" in entry_id else 12.0
    r_le = float(v("le_radius_over_chord", 0.030))
    r_te = float(v("te_radius_over_chord", 0.009))
    s_c = pitch / chord
    if "throat" in e.design:
        o_c = float(v("throat")) / chord
        wedge = -a_out + math.degrees(math.acos(min((o_c + 2 * r_te) * math.cos(math.radians(zeta / 2)) / s_c, 1.0))) + zeta / 2
        wedge = float(np.clip(wedge, 1.0, 9.0))
    else:
        wedge = 3.0
    cx = math.cos(math.radians(stg))
    zw = float(v("zweifel")) if "zweifel" in e.design else \
        2 * s_c / cx * math.cos(math.radians(a_out)) ** 2 * abs(math.tan(math.radians(a_in)) + math.tan(math.radians(a_out)))
    return dict(entry=entry_id, pitch_to_chord=s_c, stagger=stg, inlet_angle=a_in, exit_angle=a_out, r_le=r_le,
                r_te=r_te, wedge_in=8.0 + 80.0 * r_le, wedge_out=wedge, unguided_turning=zeta, zweifel=zw,
                exit_mach=e.cascade.exit_mach_design)


def _turbine_gen(seed, chord, r, count, kin, kout, stagger, ts, mirror):
    """Generator of one station in the canonical sense (turning clockwise), then mirrored."""
    pitch = 2 * jnp.pi * r / count
    r_te = seed["r_te"] * chord
    o = G.TurbineCascadeGenerator.throat_for_wedge(pitch, kout, r_te, seed["wedge_out"], seed["unguided_turning"])
    return G.TurbineCascadeGenerator(r, float(count), chord * jnp.cos(stagger * RAD), chord * jnp.sin(stagger * RAD),
                                     mirror * kin, seed["wedge_in"] * ts, seed["r_le"] * chord * ts, mirror * kout, r_te,
                                     seed["unguided_turning"], o, 1.0)


def morph_turbine_seed(entry_id: str, geometry: dict, target: str, pressure_ratio: float | None = None,
                       mass_flow: float | None = None, guard: Guardrails = GUARD) -> dict:
    """Seed a turbine row with a catalogue cascade and morph it onto a target.

    ``target`` is a row name (``hpt_stator_1``, ``lpt_rotor_2``). The cascade's
    pitch/chord, edge radii, wedge angles and Zweifel loading are kept; the
    inlet blade angle follows the engine's inlet flow. SLSQP then changes, per
    span station, the exit blade angle (camber), the stagger and a thickness
    scale so that

    * the throats together pass ``mass_flow`` at the row's total-to-static
      expansion ratio ``pressure_ratio`` (choked above the critical ratio),
    * the Zweifel coefficient stays at the seed's value, and
    * t/c stays at the seed's value.

    Defaults: the engine's flow through the row and its design expansion ratio
    (both in the row's own frame: relative for rotors)."""
    seed = _seed_turbine(entry_id)
    g = copy.deepcopy(geometry)
    rows = {r["name"]: r for r in g["rows"]}
    if target not in rows:
        raise KeyError(f"the engine has no row '{target}'; turbine rows are "
                       f"{sorted(n for n, r in rows.items() if r['component'] in ('hpt', 'lpt'))}")
    row = rows[target]
    if row["component"] not in ("hpt", "lpt"):
        raise ValueError(f"'{entry_id}' is a turbine cascade; '{target}' is a {row['component']} row")
    tcn = geometry.get("throughflow_constants", {})
    ctx = row_context(row, g["throughflow"], gamma_t=float(tcn.get("gamma_t", 1.3)))
    gam = ctx.gam
    ns = len(ctx.r)
    mirror = 1.0 if float(np.mean(ctx.flow_in - ctx.flow_out)) >= 0 else -1.0
    # scale: chord fills the axial slot at the seed stagger, count from the seed pitch/chord
    chord = row["cax"] / math.cos(math.radians(seed["stagger"]))
    r_mean = float(np.mean(ctx.r))
    count = max(3, round(2 * math.pi * r_mean / (seed["pitch_to_chord"] * chord)))
    pitch = 2 * math.pi * ctx.r / count
    pr_engine = float(np.mean((1 + 0.5 * (gam - 1) * ctx.mach_out ** 2) ** (gam / (gam - 1))))
    pr_t = float(pressure_ratio if pressure_ratio is not None else pr_engine)
    md_t = float(mass_flow if mass_flow is not None else ctx.mass_flow)
    m_is = math.sqrt(max(2 / (gam - 1) * (pr_t ** ((gam - 1) / gam) - 1), 1e-9))
    m_th = min(m_is, 1.0)
    ptf, ttf = float(np.mean(ctx.pt_frame)), float(np.mean(ctx.tt_frame))
    rho_v = ptf / math.sqrt(ttf) * math.sqrt(gam / R_GAS) * m_th * (1 + 0.5 * (gam - 1) * m_th ** 2) ** (-(gam + 1) / (2 * (gam - 1)))
    o_s = md_t / (ctx.area * rho_v)                                       # throat / pitch that passes the flow
    if not 0.05 < o_s < 0.95:
        raise ValueError(f"{target}: mass flow {md_t:.2f} kg/s at expansion ratio {pr_t:.2f} needs throat/pitch {o_s:.2f}; "
                         "no turbine row passes that through this annulus")
    kin = jnp.asarray(mirror * ctx.flow_in)                               # canonical: zero incidence
    kout0 = -abs(seed["exit_angle"])
    st0 = -abs(seed["stagger"])
    rj = jnp.asarray(ctx.r)

    def gens(x):
        return [_turbine_gen(seed, chord, rj[k], count, kin[k], kout0 + x[k], -(st0 + x[ns + k]), jnp.exp(x[2 * ns + k]), mirror)
                for k in range(ns)]

    def tcs(x):
        return jnp.stack([G.max_thickness(*q.coordinates(61)) for q in gens(x)]) / chord

    tc_seed = float(tcs(jnp.zeros(3 * ns))[ns // 2])
    a1 = np.radians(np.asarray(kin))
    a2 = math.acos(o_s)

    def zweifel(x):
        cx = chord * jnp.cos((st0 + x[ns:2 * ns]) * RAD)
        return 2 * jnp.asarray(pitch) / cx * math.cos(a2) ** 2 * jnp.abs(jnp.tan(jnp.asarray(a1)) + math.tan(a2))

    def obj(x):
        return (jnp.sum((zweifel(x) / seed["zweifel"] - 1.0) ** 2) + 400.0 * jnp.sum((tcs(x) / tc_seed - 1.0) ** 2)
                + 1e-4 * jnp.sum(x[:2 * ns] ** 2))

    def eqs(x):
        o = jnp.stack([q.throat for q in gens(x)])
        return o / jnp.asarray(pitch) - o_s
    lo = [(-40.0, 40.0)] * ns + [(-25.0, 25.0)] * ns + [(-0.3, 0.3)] * ns
    # start from the exit angle that gives the throat in closed form
    z = math.radians(seed["unguided_turning"] / 2)
    r_s = seed["r_te"] * chord / pitch
    k_need = -(np.degrees(np.arccos(np.clip((o_s + 2 * r_s) * math.cos(z), -1, 1))) + math.degrees(z) - seed["wedge_out"])
    x0 = np.zeros(3 * ns)
    x0[:ns] = np.clip(k_need - kout0, -39.0, 39.0)
    res = _slsqp(obj, eqs, x0, lo, maxiter=250, ftol=1e-9)
    x = jnp.asarray(res.x)
    out_g = gens(x)
    resid = float(np.abs(np.asarray(eqs(x))).max())
    ok = resid < 1e-7
    warnings = []
    if not ok:
        warnings.append(f"{target}: the morph did not reach the throat for {md_t:.2f} kg/s (residual {resid:.2e}): {res.message}")
    tc_out, zw_out = np.asarray(tcs(x)), np.asarray(zweifel(x))
    throat = np.array([float(q.throat) for q in out_g])
    cap = float(count * np.sum(0.5 * (throat[1:] + throat[:-1]) * np.diff(ctx.r)) * rho_v)
    span_h = float(ctx.r[-1] - ctx.r[0])
    cap *= ctx.area / (count * float(np.mean(pitch)) * span_h)            # annulus against the strip sum
    secs = []
    for k, old in enumerate(row["sections"]):
        gk = out_g[k]
        k1, k2 = float(gk.kappa_in), float(gk.kappa_out)
        stg = mirror * float(st0 + res.x[ns + k])
        sec = dict(old, family="turbine", params={}, tc=float(tc_out[k]), metal_in=k1, metal_out=k2, camber=k1 - k2,
                   incidence=0.0, deviation=float(ctx.flow_out[k] - k2), solidity=chord / float(pitch[k]),
                   zweifel=float(zw_out[k]), catalogue=entry_id, morphed=True, generator=gk.to_dict())
        le, _ = S.edge_angles("turbine", sec["camber"], {})
        sec["stagger"] = k1 - le
        sec["stagger_generator"] = stg
        secs.append(sec)
    x_mid = row["x0"] + 0.5 * row["cax"]
    cax = chord * math.cos(math.radians(abs(st0 + float(res.x[ns + ns // 2]))))
    row.update(count=int(count), chord=chord, cax=cax, x0=x_mid - 0.5 * cax, sections=secs, catalogue=entry_id,
               stagger=abs(secs[ns // 2]["stagger"]), camber=abs(secs[ns // 2]["camber"]), tc=secs[ns // 2]["tc"])
    row.pop("span", None)
    if m_is >= 1.0:
        warnings.append(f"{target}: expansion ratio {pr_t:.2f} is above critical, the row is choked "
                        f"(isentropic exit Mach {m_is:.2f}); the throat alone sets the flow.")
    wedge = float(out_g[ns // 2].info()["wedge_out"])
    report = dict(entry=entry_id, target=target, row=target, converged=bool(ok), iterations=int(res.nit),
                  optimizer=str(res.message),
                  target_pressure_ratio=pr_t, target_mass_flow=md_t, mass_flow=cap, exit_mach_isentropic=m_is,
                  choked=bool(m_is >= 1.0), throat_over_pitch=o_s, throat=throat.tolist(), blades=int(count),
                  chord=chord, exit_angle_change=np.asarray(res.x[:ns]).tolist(),
                  stagger_change=np.asarray(res.x[ns:2 * ns]).tolist(),
                  thickness_scale=np.exp(np.asarray(res.x[2 * ns:])).tolist(), tc=tc_out.tolist(), tc_seed=tc_seed,
                  zweifel=zw_out.tolist(), zweifel_seed=seed["zweifel"], wedge_out=wedge, seed=seed,
                  exit_mach_seed=seed["exit_mach"])
    if "airfoils" in g:
        g["airfoils"] = dict(g["airfoils"], catalogue={**g["airfoils"].get("catalogue", {}), target: entry_id})
    return dict(geometry=g, rows={row["kind"]: row}, report=report, warnings=warnings)


def morph_seed(entry_id: str, geometry: dict, target: str, pressure_ratio: float | None = None,
               mass_flow: float | None = None, part: str | None = None, fit: str = "axial_chord") -> dict:
    """Catalogue-seeded design of one row or stage (compressor tables or turbine cascades)."""
    entry_id = C.resolve(entry_id)
    e = C.get(entry_id)
    if e.cascade is not None:
        return morph_turbine_seed(entry_id, geometry, target, pressure_ratio, mass_flow)
    return morph_compressor_seed(entry_id, geometry, target, pressure_ratio, mass_flow, part, fit)


# ------------------------------------------------------------- entry point
def design_engine_blading(geometry: dict, mode: str = "auto", seeds: list[dict] | None = None,
                          family: str | None = None, rules: D.SelectionRules = D.RULES, guard: Guardrails = GUARD,
                          guardrails: bool = True) -> dict:
    """Assign and size the blade sections of every row of a sized engine.

    geometry: ``size_engine`` / ``EngineSpec.design()['geometry']``.
    mode:     "auto" (Mach- and loading-driven families) or "catalogue"
              (rows named in ``seeds`` start from a catalogue baseline and are
              morphed; the others are designed as in auto mode).
    seeds:    [dict(entry="nasa_stage_37", target="hpc_1", pressure_ratio=None,
              mass_flow=None, part=None, fit="axial_chord"), ...]
    family:   force one family on every compressor row (auto mode only).

    Returns dict(mode, geometry, rows, seeds, warnings, rules). ``geometry`` is
    a copy whose rows carry the new sections; it goes straight to the CAD
    builder. ``rows`` holds per row: families, relative Mach number, turning
    and diffusion factor per span station, generator parameters and the
    guardrail numbers."""
    if mode not in ("auto", "catalogue"):
        raise ValueError("mode must be 'auto' or 'catalogue'")
    if mode == "catalogue" and not seeds:
        raise ValueError("catalogue mode needs seeds=[dict(entry=..., target=...), ...]")
    g = copy.deepcopy(geometry)
    tf = g["throughflow"]
    tcn = g.get("throughflow_constants", {})
    gam_c, gam_t = float(tcn.get("gamma_c", 1.4)), float(tcn.get("gamma_t", 1.3))
    summary = D.design_rows(g["rows"], tf, gam_c, gam_t, family=family, rules=rules)
    warnings, seed_reports = [], []
    if mode == "catalogue":
        for sd in seeds:
            sd = dict(sd)
            res = morph_seed(sd.pop("entry"), g, sd.pop("target"), **sd)
            g = res["geometry"]
            seed_reports.append(res["report"])
            warnings += res["warnings"]
    by_summary = {s["row"]: s for s in summary}
    rows_out = []
    for row in g["rows"]:
        ctx = row_context(row, tf, gam_c, gam_t)
        secs = row["sections"]
        item = dict(by_summary[row["name"]])
        item.update(families=[s["family"] for s in secs], span=ctx.span.tolist(), radius=ctx.r.tolist(),
                    mach_rel=[float(s["mach"]) for s in secs], mach_exit=ctx.mach_out.tolist(),
                    turning=[float(s["turning"]) for s in secs], tc=[float(s["tc"]) for s in secs],
                    camber=[float(s["camber"]) for s in secs], stagger=[float(s["stagger"]) for s in secs],
                    seeded=row.get("catalogue"), hybrid=len({s["family"] for s in secs}) > 1,
                    chord=ctx.chord, blades=ctx.count)
        if ctx.turbine:
            item["zweifel"] = [float(s.get("zweifel", float("nan"))) for s in secs]
        else:
            df = [float(s["diffusion_factor"]) for s in secs]
            item.update(diffusion_factor=df, diffusion_factor_max=max(df))
            k = int(np.argmax(df))
            if df[k] > guard.df_limit:
                warnings.append(f"{row['name']}: Lieblein diffusion factor {df[k]:.2f} at {ctx.span[k] * 100:.0f} % span, above "
                                f"{guard.df_limit:.2f}: raise solidity, lower the stage loading or add a stage.")
        if ctx.turbine:
            match_turbine_throats(row, ctx)
        if guardrails:
            gr = row_guardrails(row, ctx, guard)
            warnings += gr.pop("warnings")
            item.update(gr)
            item["generators"] = [section_generator(s, ctx.chord, float(ctx.pitch[k])).to_dict()
                                  for k, s in enumerate(secs)]
        rows_out.append(item)
    g["airfoils"] = dict(g.get("airfoils", {}), rows=[{k: v for k, v in r.items() if k != "generators"} for r in rows_out],
                         warnings=warnings, mode=mode)
    return dict(mode=mode, geometry=g, rows=rows_out, seeds=seed_reports, warnings=warnings, rules=asdict(rules),
                guardrails={k: v for k, v in asdict(guard).items()})
