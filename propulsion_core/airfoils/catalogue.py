"""Catalogue of canonical turbomachinery rigs and cascade test cases.

Each entry holds published design data, validation benchmarks and references.
Every number is a ``Datum`` with its source and a ``checked`` flag:

checked=True   compared against the cited report or test-case page when this
               file was written;
checked=False  quoted from the open literature from memory and not re-read.
               Confirm against the reference before using it to validate a
               solver.

The measured blade coordinates of these rigs are NOT stored here: they are
tables in the cited reports. ``reconstruct`` builds parametric sections from
the design data with this package's generators (clearly a reconstruction),
and ``load_coordinates`` reads the official tables once you have them.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import sections as S
from .design import section_for, select_family


@dataclass(frozen=True)
class Datum:
    value: float | int | str
    unit: str = ""
    source: str = ""
    checked: bool = False


@dataclass(frozen=True)
class Benchmark:
    """One validation point: a named condition and the quantities measured at it."""
    name: str
    conditions: dict
    results: dict
    note: str = ""


@dataclass(frozen=True)
class Entry:
    id: str
    name: str
    kind: str                       # fan_rotor | compressor_rotor | compressor_stage | multistage | turbine_cascade
    application: str
    blade_family: str               # family used by the original design (or its closest generator here)
    design: dict
    benchmarks: tuple = ()
    references: tuple = ()
    notes: str = ""
    recipe: dict = field(default_factory=dict)     # inputs of ``reconstruct``


def D(value, unit="", source="", checked=False) -> Datum:
    return Datum(value, unit, source, checked)


TP1337 = "Reid, L. and Moore, R. D., Design and Overall Performance of Four Highly Loaded, High-Speed Inlet Stages for an Advanced High-Pressure-Ratio Core Compressor, NASA TP-1337, 1978"
TP1338 = "Reid, L. and Moore, R. D., Performance of Single-Stage Axial-Flow Transonic Compressor with Rotor and Stator Aspect Ratios of 1.19 and 1.26 and with Design Pressure Ratio of 1.82, NASA TP-1338, 1978"
TP1659 = "Moore, R. D. and Reid, L., Performance of Single-Stage Axial-Flow Transonic Compressor with Rotor and Stator Aspect Ratios of 1.19 and 1.26, Respectively, and with Design Pressure Ratio of 2.05, NASA TP-1659, 1980"
AGARD = "Dunham, J. (ed.), CFD Validation for Propulsion System Components, AGARD-AR-355, 1998"
TP1493 = "Urasek, D. C., Gorrell, W. T. and Cunnan, W. S., Performance of Two-Stage Fan Having Low-Aspect-Ratio First-Stage Rotor Blading, NASA TP-1493, 1979"
TP2879 = "Strazisar, A. J., Wood, J. R., Hathaway, M. D. and Suder, K. L., Laser Anemometer Measurements in a Transonic Axial-Flow Fan Rotor, NASA TP-2879, 1989"
TN174 = "Arts, T., Lambert de Rouvroit, M. and Rutherford, A. W., Aero-Thermal Investigation of a Highly Loaded Transonic Linear Turbine Guide Vane Cascade, VKI Technical Note 174, 1990"
ERCOFTAC = "ERCOFTAC Knowledge Base Wiki, AC 6-06 Gas turbine nozzle cascade"
HOHEISEL = "Hoheisel, H., Kiock, R., Lichtfuss, H. J. and Fottner, L., Influence of Free-Stream Turbulence and Blade Pressure Gradient on Boundary Layer and Loss Behavior of Turbine Cascades, ASME J. Turbomachinery 109, 1987"
T106_DNS = "Koschichow, D. et al., T106A linear cascade set-up as used in arXiv:1907.09904"
CR168245 = "Cline, S. J. et al., Energy Efficient Engine High Pressure Compressor Component Performance Report, NASA CR-168245, 1983"
CR168070 = "Cline, S. J. et al., Energy Efficient Engine Fan and Quarter-Stage Component Performance Report, NASA CR-168070, 1982"
E3_HPT = "Timko, L. P., Energy Efficient Engine High Pressure Turbine Component Test Performance Report, NASA CR-168289, 1984"
E3_LPT = "Bridgeman, M. J., Cherry, D. G. and Pedersen, J., NASA/GE Energy Efficient Engine Low Pressure Turbine Scaled Test Vehicle Performance Report, NASA CR-168290, 1983"

CATALOGUE: dict[str, Entry] = {}


def _add(e: Entry):
    CATALOGUE[e.id] = e


_add(Entry(
    id="nasa_rotor_37", name="NASA Rotor 37", kind="compressor_rotor",
    application="Transonic core-compressor inlet rotor; the AGARD / ASME blind CFD test case",
    blade_family="mca",
    design=dict(
        blades=D(36, "", TP1659, True), aspect_ratio=D(1.19, "", TP1659, True),
        tip_solidity=D(1.3, "", TP1659, True), hub_tip_ratio=D(0.70, "", TP1338, True),
        mass_flow=D(20.19, "kg/s", TP1659, True), tip_speed=D(454.0, "m/s", TP1659, True),
        speed=D(17188.7, "rpm", TP1337), stage_pressure_ratio=D(2.05, "", TP1659, True),
        rotor_pressure_ratio=D(2.106, "", TP1337), tip_radius_inlet=D(0.252, "m", TP1337),
        tip_relative_mach=D(1.48, "", AGARD), tip_clearance=D(0.356, "mm", AGARD)),
    benchmarks=(
        Benchmark("design speed, near peak efficiency", dict(speed_fraction=1.0),
                  dict(choke_mass_flow=D(20.93, "kg/s", AGARD), pressure_ratio=D(2.05, "", AGARD),
                       adiabatic_efficiency=D(0.876, "", AGARD)),
                  "Radial profiles of total pressure and temperature at station 4 and laser data are in AGARD-AR-355."),),
    references=(TP1337, TP1659, AGARD),
    notes="Rotor of Stage 37, one of four inlet stages for an eight-stage 20:1 core compressor. Multiple-circular-arc blading.",
    recipe=dict(type="rotor", gamma=1.4, efficiency=0.88)))

_add(Entry(
    id="nasa_stage_35", name="NASA Stage 35 (Rotor 35 / Stator 35)", kind="compressor_stage",
    application="Transonic core-compressor inlet stage with lower loading than Stage 37",
    blade_family="mca",
    design=dict(
        blades=D(36, "", TP1338, True), stator_vanes=D(46, "", TP1338, True),
        aspect_ratio=D(1.19, "", TP1338, True), stator_aspect_ratio=D(1.26, "", TP1338, True),
        tip_solidity=D(1.3, "", TP1338, True), hub_tip_ratio=D(0.70, "", TP1338, True),
        mass_flow=D(20.188, "kg/s", TP1338, True), tip_speed=D(454.456, "m/s", TP1338, True),
        speed=D(17188.7, "rpm", TP1337), stage_pressure_ratio=D(1.82, "", TP1338, True),
        rotor_pressure_ratio=D(1.865, "", TP1338, True), tip_radius_inlet=D(0.252, "m", TP1337)),
    benchmarks=(
        Benchmark("design speed overall performance", dict(speed_fraction=1.0),
                  dict(stage_pressure_ratio=D(1.82, "", TP1338, True)),
                  "The speed lines (50 to 100 % speed) and blade-element data are tabulated in TP-1338."),),
    references=(TP1337, TP1338),
    notes="Multiple-circular-arc rotor and stator.",
    recipe=dict(type="rotor", gamma=1.4, efficiency=0.87)))

_add(Entry(
    id="nasa_rotor_67", name="NASA Rotor 67", kind="fan_rotor",
    application="Low-aspect-ratio transonic fan rotor (first stage of a two-stage fan); laser-anemometer data set",
    blade_family="mca",
    design=dict(
        blades=D(22, "", TP2879), aspect_ratio=D(1.56, "", TP1493, True),
        hub_tip_ratio=D(0.375, "", TP1493, True), mass_flow=D(33.248, "kg/s", TP1493, True),
        tip_speed=D(428.896, "m/s", TP1493, True), speed=D(16042.8, "rpm", TP1493, True),
        rotor_pressure_ratio=D(1.629, "", TP1493, True), tip_relative_mach=D(1.38, "", TP2879, True),
        tip_radius_inlet=D(0.2553, "m", "from tip speed and rotational speed in " + TP1493, True),
        tip_solidity=D(1.29, "", TP2879), tip_clearance=D(1.0, "mm", TP2879)),
    benchmarks=(
        Benchmark("design speed, near peak efficiency", dict(speed_fraction=1.0),
                  dict(mass_flow=D(34.57, "kg/s", TP2879), choke_mass_flow=D(34.96, "kg/s", TP2879),
                       pressure_ratio=D(1.642, "", TP2879), adiabatic_efficiency=D(0.930, "", TP2879)),
                  "Blade-to-blade laser anemometer surveys at near peak efficiency and near stall are tabulated in TP-2879."),),
    references=(TP1493, TP2879),
    notes="Tested without inlet guide vanes or stator for the laser measurements.",
    recipe=dict(type="rotor", gamma=1.4, efficiency=0.92)))

_add(Entry(
    id="ge_e3_fan", name="NASA/GE E3 fan and quarter-stage booster", kind="fan_rotor",
    application="High-bypass fan of the Energy Efficient Engine",
    blade_family="mca",
    design=dict(
        bypass_pressure_ratio=D(1.65, "", CR168070, True), core_pressure_ratio=D(1.67, "", CR168070, True),
        bypass_ratio=D(6.8, "", CR168070, True), mass_flow=D(643.7, "kg/s (corrected)", CR168070, True),
        tip_speed=D(411.5, "m/s (corrected)", CR168070, True), hub_tip_ratio=D(0.342, "", CR168070, True),
        blades=D(32, "", CR168070), rotor_pressure_ratio=D(1.65, "", CR168070, True)),
    benchmarks=(
        Benchmark("maximum climb", dict(), dict(bypass_efficiency_goal=D(0.879, "", CR168070, True),
                                               bypass_efficiency_test_goal=D(0.869, "", CR168070, True))),),
    references=(CR168070,),
    notes="About 22 % of the flow supercharges the core through the quarter stage.",
    recipe=dict(type="rotor", gamma=1.4, efficiency=0.88)))

_add(Entry(
    id="ge_e3_hpc", name="NASA/GE E3 high-pressure compressor", kind="multistage",
    application="Ten-stage 23:1 core compressor of the Energy Efficient Engine",
    blade_family="cda",
    design=dict(
        stages=D(10, "", CR168245, True), pressure_ratio=D(23.0, "", CR168245, True),
        mass_flow=D(53.5, "kg/s (corrected, maximum cruise)", CR168245, True),
        adiabatic_efficiency_goal=D(0.861, "", CR168245, True),
        polytropic_efficiency=D(0.906, "", CR168245, True)),
    benchmarks=(
        Benchmark("design point goal", dict(), dict(pressure_ratio=D(23.0, "", CR168245, True),
                                                    adiabatic_efficiency=D(0.861, "", CR168245, True))),),
    references=(CR168245,),
    notes="Low-aspect-ratio, long-chord blading. Front stages are transonic, rear stages subsonic."))

_add(Entry(
    id="ge_e3_hpt", name="NASA/GE E3 high-pressure turbine", kind="multistage",
    application="Two-stage cooled HPT of the Energy Efficient Engine",
    blade_family="turbine",
    design=dict(stages=D(2, "", E3_HPT)),
    references=(E3_HPT,), notes="Design data here are not re-read from the report; treat as a pointer to it."))

_add(Entry(
    id="ge_e3_lpt", name="NASA/GE E3 low-pressure turbine", kind="multistage",
    application="Five-stage LPT of the Energy Efficient Engine",
    blade_family="turbine",
    design=dict(stages=D(5, "", E3_LPT)),
    references=(E3_LPT,), notes="Design data here are not re-read from the report; treat as a pointer to it."))

_add(Entry(
    id="vki_ls89", name="VKI LS89 turbine nozzle guide vane", kind="turbine_cascade",
    application="Highly loaded transonic HPT vane; aero-thermal (heat transfer) cascade test case",
    blade_family="turbine",
    design=dict(
        chord=D(67.647, "mm", ERCOFTAC, True), pitch=D(57.5, "mm", ERCOFTAC, True),
        stagger=D(55.0, "deg from axial", ERCOFTAC, True), inlet_angle=D(0.0, "deg", ERCOFTAC, True),
        exit_angle=D(74.0, "deg (about)", TN174), le_radius_over_chord=D(0.061, "", ERCOFTAC, True),
        te_radius_over_chord=D(0.0105, "", ERCOFTAC, True), throat=D(14.93, "mm", TN174),
        exit_mach_range=D("0.70 to 1.10", "isentropic", ERCOFTAC, True),
        inlet_total_temperature=D(420.0, "K", ERCOFTAC, True)),
    benchmarks=(
        Benchmark("MUR43", dict(), dict(exit_mach_isentropic=D(0.84, "", TN174), exit_reynolds=D(1.0e6, "", TN174),
                                        turbulence=D(1.0, "%", TN174)), "Blade isentropic Mach distribution."),
        Benchmark("MUR129", dict(), dict(exit_mach_isentropic=D(0.84, "", TN174), exit_reynolds=D(1.13e6, "", TN174),
                                         turbulence=D(0.8, "%", TN174)), "Wall heat transfer, low turbulence."),
        Benchmark("MUR235", dict(), dict(exit_mach_isentropic=D(0.927, "", TN174), exit_reynolds=D(1.15e6, "", TN174),
                                         turbulence=D(6.0, "%", TN174)), "Wall heat transfer, high turbulence."),
        Benchmark("MUR47", dict(), dict(exit_mach_isentropic=D(1.02, "", TN174)), "Slightly transonic exit flow."),),
    references=(TN174, "Arts, T. and Lambert de Rouvroit, M., ASME paper 90-GT-358, 1990", ERCOFTAC),
    notes="Linear cascade of 5 profiles. Blade coordinates are tabulated in TN 174.",
    recipe=dict(type="cascade")))

_add(Entry(
    id="t106a", name="T106A low-pressure turbine cascade", kind="turbine_cascade",
    application="Aft-loaded LPT profile (MTU / PW2037 heritage); separation and transition test case",
    blade_family="turbine",
    design=dict(
        chord=D(100.0, "mm", T106_DNS, True), axial_chord=D(85.88, "mm", T106_DNS, True),
        pitch=D(79.9, "mm", T106_DNS, True), pitch_to_chord=D(0.799, "", T106_DNS, True),
        stagger=D(30.72, "deg from axial (59.28 from the cascade front)", T106_DNS, True),
        inlet_angle=D(37.7, "deg", T106_DNS, True), exit_angle=D(63.2, "deg", HOHEISEL),
        exit_mach=D(0.59, "isentropic", HOHEISEL), exit_reynolds=D(5.0e5, "", HOHEISEL),
        zweifel=D(1.05, "", HOHEISEL)),
    benchmarks=(
        Benchmark("design", dict(), dict(exit_mach_isentropic=D(0.59, "", HOHEISEL), exit_reynolds=D(5.0e5, "", HOHEISEL)),
                  "Surface pressure distribution and wake loss."),
        Benchmark("low Reynolds number DNS/LES", dict(), dict(inlet_reynolds=D(5.0e4, "", T106_DNS, True)),
                  "Laminar separation on the aft suction side."),),
    references=(HOHEISEL, T106_DNS),
    notes="Original chord in the Hoheisel tests differs from the 100 mm of the DNS set-ups; the cascade is defined by its ratios.",
    recipe=dict(type="cascade")))


# ------------------------------------------------------------------ access
def list_entries() -> list[dict]:
    return [dict(id=e.id, name=e.name, kind=e.kind, application=e.application, blade_family=e.blade_family,
                 references=len(e.references), benchmarks=len(e.benchmarks)) for e in CATALOGUE.values()]


def get(entry_id: str) -> Entry:
    if entry_id not in CATALOGUE:
        raise KeyError(f"unknown catalogue entry '{entry_id}'; choose from {sorted(CATALOGUE)}")
    return CATALOGUE[entry_id]


def to_dict(entry: Entry) -> dict:
    d = asdict(entry)
    d["unchecked"] = sorted(k for k, v in entry.design.items() if not v.checked)
    return d


def _v(entry: Entry, key: str) -> float:
    return float(entry.design[key].value)


def reconstruct(entry_id: str, n_span: int = 5) -> dict:
    """Parametric sections rebuilt from the design data (NOT the published coordinates).

    Cascades: one section from chord, stagger and flow angles.
    Rotors: hub-to-tip sections from mass flow, speed, radii and pressure ratio
    with axial inflow, free-vortex work and this package's selection rules.
    Returns dict(reconstructed=True, sections=[...], assumptions=[...])."""
    e = get(entry_id)
    kind = e.recipe.get("type")
    if kind == "cascade":
        a_in, a_out = _v(e, "inlet_angle"), -_v(e, "exit_angle")
        sol = _v(e, "chord") / _v(e, "pitch")
        mach = 0.15 if entry_id == "vki_ls89" else 0.3
        s = section_for(a_in, a_out, mach, sol, 0.5, True, False)
        if "le_radius_over_chord" in e.design:
            s["params"] = dict(le_factor=math.sqrt(_v(e, "le_radius_over_chord") / 1.1019) / s["tc"])
        # the published stagger is kept; camber follows from the flow angles
        s["stagger_from_design"] = s["stagger"]
        s["stagger"] = -math.copysign(_v(e, "stagger"), s["camber"])
        s.update(chord=_v(e, "chord"), pitch=_v(e, "pitch"))
        xy = S.coordinates(s["family"], s["camber"], s["tc"], s["chord"], s["stagger"], s["params"])
        return dict(id=e.id, reconstructed=True, sections=[dict(s, coordinates=xy.tolist())],
                    assumptions=["turbine-cascade family with camber from the inlet and exit flow angles",
                                 "published stagger and chord; thickness from the family rule, not the real profile"])
    if kind == "rotor":
        gam, eta = e.recipe["gamma"], e.recipe["efficiency"]
        cp = gam * 287.05 / (gam - 1)
        t0, p0 = 288.15, 101325.0
        u_tip = _v(e, "tip_speed")
        r_tip = _v(e, "tip_radius_inlet") if "tip_radius_inlet" in e.design else \
            math.sqrt(_v(e, "mass_flow") / (math.pi * (1 - _v(e, "hub_tip_ratio") ** 2) * 200.0))
        omega = u_tip / r_tip
        r_hub = _v(e, "hub_tip_ratio") * r_tip
        area = math.pi * (r_tip ** 2 - r_hub ** 2)
        # axial inlet Mach number from continuity
        mdot, m = _v(e, "mass_flow"), 0.5
        for _ in range(60):
            f = math.sqrt(gam / (287.05 * t0)) * p0 * m * (1 + 0.5 * (gam - 1) * m * m) ** (-(gam + 1) / (2 * (gam - 1)))
            m += 0.5 * (mdot / area - f) / max(f / m, 1e-9) * (1 - m * m) if m < 0.95 else -0.01
            m = min(max(m, 0.05), 0.95)
        ts = t0 / (1 + 0.5 * (gam - 1) * m * m)
        a = math.sqrt(gam * 287.05 * ts)
        vx = m * a
        pr = _v(e, "rotor_pressure_ratio")
        dh = cp * t0 * (pr ** ((gam - 1) / gam) - 1) / eta
        n_blades = int(_v(e, "blades"))
        chord = (r_tip - r_hub) / _v(e, "aspect_ratio") if "aspect_ratio" in e.design else 0.4 * (r_tip - r_hub)
        secs = []
        for k, r in enumerate(np.linspace(r_hub, r_tip, n_span)):
            u = omega * r
            vt2 = dh / u                               # free vortex, no inlet swirl
            b1 = math.degrees(math.atan(u / vx))
            b2 = math.degrees(math.atan((u - vt2) / vx))
            mrel = math.hypot(u, vx) / a
            sol = chord * n_blades / (2 * math.pi * r)
            s = section_for(b1, b2, mrel, sol, k / (n_span - 1), False, True)
            s.update(r=float(r), chord=chord)
            s["coordinates"] = S.coordinates(s["family"], s["camber"], s["tc"], chord, s["stagger"], s["params"]).tolist()
            secs.append(s)
        return dict(id=e.id, reconstructed=True, sections=secs, inlet_mach=m, axial_velocity=vx,
                    tip_radius=r_tip, hub_radius=r_hub, specific_work=dh,
                    assumptions=["sea-level standard inlet, axial inflow, constant axial velocity through the rotor",
                                 f"free-vortex work at rotor efficiency {eta}", "constant chord from the aspect ratio",
                                 "family, thickness, incidence and deviation from this package's rules"])
    raise ValueError(f"'{entry_id}' has no reconstruction recipe (design data only)")


def load_coordinates(path, skip_header: int | None = None) -> np.ndarray:
    """Read a published section table: two columns x, y per line (plain,
    comma-separated, or Selig .dat with a title line). Returns an (n, 2) array."""
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if skip_header is not None and i < skip_header:
            continue
        parts = line.replace(",", " ").split()
        try:
            if len(parts) >= 2:
                rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue                                   # title or comment line
    if len(rows) < 5:
        raise ValueError(f"{path}: fewer than five coordinate pairs found")
    return np.asarray(rows)


def compare_to_coordinates(spec: dict, xy: np.ndarray) -> dict:
    """How far a parametric section is from a measured one: both normalised to
    unit chord along their longest dimension; returns rms and maximum distance
    of the measured points from the parametric contour (fraction of chord)."""
    def norm(p):
        p = np.asarray(p, float)
        i, j = np.unravel_index(np.argmax(np.linalg.norm(p[:, None] - p[None], axis=2)), (len(p), len(p)))
        if p[i, 0] > p[j, 0]:
            i, j = j, i
        v = p[j] - p[i]
        L, ang = np.linalg.norm(v), math.atan2(v[1], v[0])
        c, s = math.cos(-ang), math.sin(-ang)
        q = (p - p[i]) / L
        return np.c_[c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]]
    ref = norm(S.coordinates(spec["family"], spec["camber"], spec["tc"], 1.0, 0.0, spec.get("params"), n=81))
    got = norm(xy)
    d = np.min(np.linalg.norm(got[:, None] - ref[None], axis=2), axis=1)
    return dict(rms=float(np.sqrt(np.mean(d ** 2))), max=float(d.max()), points=len(got))
