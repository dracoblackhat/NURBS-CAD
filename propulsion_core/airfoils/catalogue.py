"""Catalogue of canonical turbomachinery rigs and cascade test cases.

The entries are JSON files in ``data/`` (one per rig or cascade), validated by
the pydantic models below; ``PROPULSION_CATALOGUE_DIR`` may name a second
folder with your own entries, and ``load_entry`` reads a single file.

Every scalar is a ``Datum`` with its source and a ``checked`` flag
(checked=False: quoted from the literature and not compared with the report).

Blade rows of the NASA rigs carry the spanwise blade-element table of the
report (``BladeTable``): radii, blade angles, thicknesses, chord and setting
angle at 11 stations (13 for Rotor 67), transcribed from the page images of
the NTRS scans (provenance ``published``). ``check_table`` cross-checks a
table against itself; ``table_stations`` completes a table that has gaps
(provenance ``published_ocr``, e.g. one you add from a poor scan) and says
which cells it filled or derived.

Measured cascade profiles (LS89, T106) are not bundled: ``attach_coordinates``
registers a coordinate file you supply; until then ``reconstruct`` gives a
parametric stand-in, labelled as such.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import sections as S
from .design import section_for

DATA = Path(__file__).parent / "data"


# ----------------------------------------------------------------- schemas
class Datum(BaseModel):
    value: float | int | str
    unit: str = ""
    source: str = ""
    checked: bool = False


class Benchmark(BaseModel):
    """One validation point: a named condition and the quantities measured at it."""
    name: str
    conditions: dict = {}
    results: dict = {}
    note: str = ""


class Station(BaseModel):
    """One span station of a blade-element table, in the table's own units.
    Angles follow the NASA convention (from the axial direction, on the conical
    blade-element surface); t_le and t_te are edge thicknesses (edge circle diameters)."""
    span_from_tip_pct: float = Field(ge=0, le=100)
    r_in: float | None = None
    r_out: float | None = None
    t_le: float | None = None
    t_max: float | None = None
    t_te: float | None = None
    kappa_in: float | None = None        # blade angle at the leading edge
    kappa_tc: float | None = None        # at the transition point of the two arcs
    kappa_out: float | None = None       # at the trailing edge
    chord: float | None = None           # aerodynamic chord
    stagger: float | None = None         # setting angle
    camber: float | None = None
    solidity: float | None = None
    phiss: float | None = None           # suction-surface camber ahead of the passage shock


class BladeTable(BaseModel):
    provenance: Literal["published", "published_ocr", "published_ocr_partial", "user", "reconstructed"]
    source: str
    table: str = ""
    blades: int
    units: dict = {"length": "cm", "angle": "deg"}
    quality_note: str = ""
    notes: list[str] = []
    corrections: list[str] = []
    stations: list[Station]
    design_elements: dict | None = None  # design relative Mach number, D-factor, incidence, deviation per station


class RowRef(BaseModel):
    ref: str                             # the row of another entry (a stage points at its rotor)
    row: str = "rotor"


class Coordinates(BaseModel):
    provenance: Literal["not_included", "user", "published"] = "not_included"
    points: list[list[float]] | None = None
    source: str = ""
    note: str = ""


class Cascade(BaseModel):
    pitch_to_chord: float
    exit_mach_design: float | None = None
    envelope: dict = {}
    coordinates: Coordinates = Coordinates()


class Flowpath(BaseModel):
    component: Literal["fan", "hpc", "hpt", "lpt"]
    stages: int
    engine: dict = {}                    # EngineSpec fields this preset sets
    blade_counts: list | None = None
    note: str = ""


class SurrogateSchema(BaseModel):
    """Description of an external CFD/ML data set that predictions can be scored against."""
    model_config = ConfigDict(extra="allow")
    name: str
    input_scalars: list[dict]
    output_scalars: list[dict]
    fields: list[dict] = []
    url: str = ""
    licence: str = ""


class Entry(BaseModel):
    id: str
    name: str
    kind: Literal["fan_rotor", "compressor_rotor", "compressor_stage", "multistage", "turbine_cascade"]
    application: str
    blade_family: str
    design: dict[str, Datum]
    benchmarks: list[Benchmark] = []
    references: list[str] = []
    notes: str = ""
    recipe: dict = {}                    # inputs of ``reconstruct``
    rows: dict[str, BladeTable | RowRef] = {}
    cascade: Cascade | None = None
    flowpath: Flowpath | None = None
    surrogate: SurrogateSchema | None = None


CATALOGUE: dict[str, Entry] = {}


def load_entry(path) -> Entry:
    """Read and validate one catalogue JSON file."""
    return Entry.model_validate(json.loads(Path(path).read_text()))


def register(entry: Entry) -> Entry:
    CATALOGUE[entry.id] = entry
    return entry


def load_catalogue(folder=DATA) -> list[str]:
    """Register every ``*.json`` entry of a folder; returns the ids."""
    return [register(load_entry(p)).id for p in sorted(Path(folder).glob("*.json"))]


load_catalogue()
if os.environ.get("PROPULSION_CATALOGUE_DIR"):
    load_catalogue(os.environ["PROPULSION_CATALOGUE_DIR"])


# ------------------------------------------------------------------ access
def list_entries() -> list[dict]:
    return [dict(id=e.id, name=e.name, kind=e.kind, application=e.application, blade_family=e.blade_family,
                 references=len(e.references), benchmarks=len(e.benchmarks),
                 rows={k: blade_table(e.id, k).provenance for k in e.rows},
                 has=dict(cascade=e.cascade is not None, flowpath=e.flowpath is not None, surrogate=e.surrogate is not None))
            for e in CATALOGUE.values()]


def resolve(entry_id: str) -> str:
    """Canonical id of an entry; ids are case-insensitive (``NASA_ROTOR_37``)."""
    key = str(entry_id).strip().lower()
    if key not in CATALOGUE:
        raise KeyError(f"unknown catalogue entry '{entry_id}'; choose from {sorted(CATALOGUE)}")
    return key


def get(entry_id: str) -> Entry:
    return CATALOGUE[resolve(entry_id)]


def groups() -> dict[str, list[str]]:
    """Entry ids by family: nasa_rotors, nasa_stages, nasa_e3, vki, t106."""
    out = dict(nasa_rotors=[], nasa_stages=[], nasa_e3=[], vki=[], t106=[], other=[])
    for k in sorted(CATALOGUE):
        key = ("nasa_rotors" if k.startswith("nasa_rotor") else "nasa_stages" if k.startswith("nasa_stage")
               else "nasa_e3" if "_e3_" in k else "vki" if k.startswith("vki") else "t106" if k.startswith("t106")
               else "other")
        out[key].append(k)
    return {k: v for k, v in out.items() if v}


def group(name: str) -> list[Entry]:
    """Entries of one family, e.g. ``group("NASA_E3")``."""
    g = groups()
    key = str(name).strip().lower()
    if key not in g:
        raise KeyError(f"unknown catalogue group '{name}'; groups are {sorted(g)}")
    return [CATALOGUE[k] for k in g[key]]


def to_dict(entry: Entry) -> dict:
    d = entry.model_dump()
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
        mach = 0.15 if e.id == "vki_ls89" else 0.3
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


# ------------------------------------------------------- blade-element tables
_COLS = ("r_in", "r_out", "t_le", "t_max", "t_te", "kappa_in", "kappa_tc", "kappa_out", "chord", "stagger",
         "camber", "solidity", "phiss")
_LENGTH = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}


def blade_table(entry_id: str, row: str = "rotor") -> BladeTable:
    """The blade-element table of a row; a stage's rotor resolves to the rotor entry."""
    e = get(entry_id)
    if row not in e.rows:
        raise KeyError(f"'{entry_id}' has no '{row}' row; it has {sorted(e.rows) or 'no blade rows'}")
    t = e.rows[row]
    return blade_table(t.ref, t.row) if isinstance(t, RowRef) else t


def _raw(table: BladeTable) -> dict:
    st = sorted(table.stations, key=lambda q: -q.span_from_tip_pct)            # hub -> tip
    out = {c: np.array([np.nan if getattr(q, c) is None else getattr(q, c) for q in st], float) for c in _COLS}
    out["span"] = np.array([1 - q.span_from_tip_pct / 100 for q in st])
    return out


def _fill_line(span, v):
    """Fill gaps by linear interpolation in span, linear extrapolation at the ends."""
    ok = np.isfinite(v)
    if ok.all() or ok.sum() < 2:
        return v, []
    k = np.polyfit(span[ok][:3], v[ok][:3], 1), np.polyfit(span[ok][-3:], v[ok][-3:], 1)
    out = np.interp(span, span[ok], v[ok])
    lo, hi = span < span[ok][0], span > span[ok][-1]
    out[lo], out[hi] = np.polyval(k[0], span[lo]), np.polyval(k[1], span[hi])
    return out, np.flatnonzero(~ok).tolist()


def table_stations(entry_id: str, row: str = "rotor", fill: bool = True) -> dict:
    """The table in SI units, hub to tip, as arrays, plus normalised columns.

    Keys: span (0 hub, 1 tip), r_in, r_out, r (mean), r_over_rtip, chord,
    stagger, kappa_in, kappa_tc, kappa_out, camber, tc, le_radius, te_radius,
    solidity [m, deg]. With ``fill`` missing cells are completed and listed:
    ``filled`` (interpolated or extrapolated along the span) and ``derived``
    (computed from other columns or from the design data), each as
    {column: [station indices]}. Cells that cannot be completed stay NaN."""
    t = blade_table(entry_id, row)
    e = get(entry_id)
    a = _raw(t)
    L = _LENGTH[t.units.get("length", "cm")]
    for c in ("r_in", "r_out", "t_le", "t_max", "t_te", "chord"):
        a[c] = a[c] * L
    span, n = a["span"], len(a["span"])
    filled: dict[str, list] = {}
    derived: dict[str, list] = {}

    def note(book, col, idx):
        if len(idx):
            book[col] = sorted(set(book.get(col, [])) | set(int(i) for i in idx))

    if fill and n >= 3:
        # camber and trailing-edge angle from each other
        m = ~np.isfinite(a["camber"]) & np.isfinite(a["kappa_in"]) & np.isfinite(a["kappa_out"])
        a["camber"][m] = (a["kappa_in"] - a["kappa_out"])[m]
        note(derived, "camber", np.flatnonzero(m))
        m = ~np.isfinite(a["kappa_out"]) & np.isfinite(a["kappa_in"]) & np.isfinite(a["camber"])
        a["kappa_out"][m] = (a["kappa_in"] - a["camber"])[m]
        note(derived, "kappa_out", np.flatnonzero(m))
        for c in ("r_in", "r_out", "t_le", "t_max", "t_te", "kappa_in"):
            a[c], idx = _fill_line(span, a[c])
            note(filled, c, idx)
        r = 0.5 * (a["r_in"] + a["r_out"])
        # chord: from solidity where that was read, else along the span, else from the aspect ratio
        m = ~np.isfinite(a["chord"]) & np.isfinite(a["solidity"]) & np.isfinite(r)
        a["chord"][m] = (a["solidity"] * 2 * math.pi * r / t.blades)[m]
        note(derived, "chord", np.flatnonzero(m))
        if np.isfinite(a["chord"]).sum() >= 2:
            a["chord"], idx = _fill_line(span, a["chord"])
            note(filled, "chord", idx)
        elif np.isfinite(r).all():
            key = "stator_aspect_ratio" if row == "stator" else "aspect_ratio"
            height = 0.5 * ((a["r_in"][-1] - a["r_in"][0]) + (a["r_out"][-1] - a["r_out"][0]))
            if key in e.design:
                a["chord"][:] = height / float(e.design[key].value)
            elif "tip_solidity" in e.design:
                a["chord"][:] = float(e.design["tip_solidity"].value) * 2 * math.pi * r[-1] / t.blades
            note(derived, "chord", range(n))
        # setting angle: along the span, else the mean of the edge angles (chord of a circular arc)
        if np.isfinite(a["stagger"]).sum() >= 2:
            a["stagger"], idx = _fill_line(span, a["stagger"])
            note(filled, "stagger", idx)
        else:
            m = np.isfinite(a["kappa_in"]) & np.isfinite(a["kappa_out"])
            a["stagger"][m] = 0.5 * (a["kappa_in"] + a["kappa_out"])[m]
            note(derived, "stagger", np.flatnonzero(m))
            a["stagger"], idx = _fill_line(span, a["stagger"])
            note(filled, "stagger", idx)
        m = ~np.isfinite(a["kappa_out"]) & np.isfinite(a["stagger"]) & np.isfinite(a["kappa_in"])
        a["kappa_out"][m] = (2 * a["stagger"] - a["kappa_in"])[m]
        note(derived, "kappa_out", np.flatnonzero(m))
        m = ~np.isfinite(a["camber"])
        a["camber"][m] = (a["kappa_in"] - a["kappa_out"])[m]
        note(derived, "camber", np.flatnonzero(m))
        m = ~np.isfinite(a["solidity"])
        a["solidity"][m] = (t.blades * a["chord"] / (2 * math.pi * r))[m]
        note(derived, "solidity", np.flatnonzero(m))
    a["r"] = 0.5 * (a["r_in"] + a["r_out"])
    r_tip = np.nanmax(a["r_in"]) if np.isfinite(a["r_in"]).any() else np.nan
    a["r_over_rtip"] = a["r"] / r_tip
    with np.errstate(invalid="ignore"):
        a["tc"] = a["t_max"] / a["chord"]
        a["le_radius"], a["te_radius"] = 0.5 * a["t_le"], 0.5 * a["t_te"]
    a.update(filled=filled, derived=derived, blades=t.blades, provenance=t.provenance, source=t.source)
    return a


def check_table(entry_id: str, row: str = "rotor") -> dict:
    """Cross-check the printed columns of a table against each other.

    camber = kappa_in - kappa_out, solidity = blades * chord / (2 pi r_mean),
    radii falling from tip to hub. Returns the largest residuals and a list
    of the stations that break a tolerance (0.15 deg, 1.5 %): a way to catch
    reading errors in tables taken from scanned reports."""
    t = blade_table(entry_id, row)
    a = _raw(t)
    L = _LENGTH[t.units.get("length", "cm")]
    issues = []
    with np.errstate(invalid="ignore"):
        d_c = a["camber"] - (a["kappa_in"] - a["kappa_out"])
        r = 0.5 * (a["r_in"] + a["r_out"]) * L
        d_s = t.blades * a["chord"] * L / (2 * math.pi * r) / a["solidity"] - 1
    pct = [100 * (1 - s) for s in a["span"]]
    for i in np.flatnonzero(np.abs(d_c) > 0.15):
        issues.append(f"{pct[i]:.0f} % span from tip: camber {a['camber'][i]:.2f} but kappa_in - kappa_out = {a['kappa_in'][i] - a['kappa_out'][i]:.2f}")
    for i in np.flatnonzero(np.abs(d_s) > 0.015):
        issues.append(f"{pct[i]:.0f} % span from tip: solidity {a['solidity'][i]:.3f} but blades * chord / (2 pi r) = {a['solidity'][i] * (1 + d_s[i]):.3f}")
    for c in ("r_in", "r_out"):
        v = a[c][np.isfinite(a[c])]
        if len(v) > 1 and np.any(np.diff(v) <= 0):
            issues.append(f"{c} does not rise from hub to tip")
    missing = {c: int(np.isnan(a[c]).sum()) for c in _COLS if np.isnan(a[c]).any()}
    fin = lambda v: float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else None      # noqa: E731
    return dict(entry=entry_id, row=row, provenance=t.provenance, stations=len(t.stations), ok=not issues, issues=issues,
                camber_residual_deg=fin(d_c), solidity_residual=fin(d_s), missing=missing,
                checked_cells=int(np.isfinite(d_c).sum() + np.isfinite(d_s).sum()))


def _mca_params(k_in, k_tc, k_out) -> dict:
    """Shape parameters of this package's MCA family from the three blade angles."""
    cam = k_in - k_out
    if not np.isfinite(k_tc) or abs(cam) < 1e-6:
        return {}
    return dict(front_camber=float(np.clip((k_in - k_tc) / cam, -0.6, 1.0)))


def table_sections(entry_id: str, row: str = "rotor", spans=None, with_coordinates: bool = True) -> dict:
    """Sections built from the published table with the MCA generator.

    ``spans``: span fractions (0 hub, 1 tip); default the table's own stations.
    The angles, thickness, chord and setting angle are the table's; the shape
    between the edges is this package's MCA family, so this is close to, but
    not, the manufactured profile."""
    a = table_stations(entry_id, row)
    if len(a["span"]) < 3 or not np.isfinite(a["stagger"]).all() or not np.isfinite(a["chord"]).all():
        raise ValueError(f"the {row} table of '{entry_id}' is too incomplete to build sections from ({a['provenance']})")
    s_tab = a["span"]
    spans = s_tab if spans is None else np.asarray(spans, float)
    f = lambda c: np.interp(spans, s_tab, a[c])                                # noqa: E731
    ktc = np.interp(spans, s_tab[np.isfinite(a["kappa_tc"])], a["kappa_tc"][np.isfinite(a["kappa_tc"])]) \
        if np.isfinite(a["kappa_tc"]).sum() >= 2 else np.full(len(spans), np.nan)
    secs = []
    for i, sp in enumerate(spans):
        k1, k2 = float(f("kappa_in")[i]), float(f("kappa_out")[i])
        q = dict(span=float(sp), r=float(f("r")[i]), r_over_rtip=float(f("r_over_rtip")[i]), family="mca",
                 params=_mca_params(k1, ktc[i], k2), tc=float(f("tc")[i]), chord=float(f("chord")[i]),
                 stagger=float(f("stagger")[i]), kappa_in=k1, kappa_out=k2, camber=k1 - k2,
                 solidity=float(f("solidity")[i]), le_radius_over_chord=float(f("le_radius")[i] / f("chord")[i]),
                 te_radius_over_chord=float(f("te_radius")[i] / f("chord")[i]))
        if with_coordinates:
            q["coordinates"] = S.coordinates("mca", q["camber"], q["tc"], q["chord"], q["stagger"], q["params"]).tolist()
        secs.append(q)
    return dict(id=entry_id, row=row, basis="published_table", provenance=a["provenance"], source=a["source"],
                blades=a["blades"], filled=a["filled"], derived=a["derived"], sections=secs)


# ------------------------------------------------------- cascade coordinates
def attach_coordinates(entry_id: str, path, source: str = "") -> dict:
    """Register a measured profile for a cascade entry from a coordinate file
    (two columns x, y). It is kept in memory for this session; write the entry
    back with ``save_entry`` to keep it."""
    e = get(entry_id)
    if e.cascade is None:
        raise ValueError(f"'{entry_id}' is not a cascade entry")
    xy = load_coordinates(path)
    e.cascade.coordinates = Coordinates(provenance="user", points=xy.tolist(), source=source or str(path),
                                        note="Supplied by the user.")
    return cascade_profile(entry_id)


def save_entry(entry_id: str, folder) -> Path:
    """Write an entry as JSON (for a folder named by PROPULSION_CATALOGUE_DIR)."""
    p = Path(folder) / f"{entry_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(get(entry_id).model_dump(), indent=1) + "\n")
    return p


def cascade_profile(entry_id: str, n: int = 201) -> dict:
    """Profile of a cascade entry: the attached measured coordinates if there
    are any, else a dense parametric stand-in (``provenance='reconstructed'``).
    Also pitch/chord, design exit Mach number and the test envelope."""
    e = get(entry_id)
    if e.cascade is None:
        raise ValueError(f"'{entry_id}' is not a cascade entry")
    c = e.cascade
    out = dict(id=entry_id, pitch_to_chord=c.pitch_to_chord, exit_mach_design=c.exit_mach_design, envelope=c.envelope)
    if c.coordinates.points:
        xy = np.asarray(c.coordinates.points, float)
        out.update(provenance=c.coordinates.provenance, source=c.coordinates.source, coordinates=xy.tolist())
        s = reconstruct(entry_id)["sections"][0]
        out["stand_in_difference"] = compare_to_coordinates(s, xy)
    else:
        s = reconstruct(entry_id)["sections"][0]
        xy = S.coordinates(s["family"], s["camber"], s["tc"], s["chord"], s["stagger"], s["params"], n=n)
        out.update(provenance="reconstructed", source="parametric stand-in; " + c.coordinates.note, coordinates=xy.tolist())
    out["points"] = len(out["coordinates"])
    return out


# ----------------------------------------------------- scaling into an engine
def _target_rows(geometry: dict, target: str, part: str) -> dict:
    rows = {r["name"]: r for r in geometry["rows"]}
    if target in rows:
        base = target.rsplit("_", 2)
        comp, stage = base[0], base[2]
    else:
        comp, _, stage = target.rpartition("_")
    want = {"rotor": ["rotor"], "stator": ["stator"], "stage": ["rotor", "stator"]}[part]
    out = {}
    for k in want:
        name = f"{comp}_{k}_{stage}"
        if name not in rows:
            raise KeyError(f"the engine has no row '{name}'; rows are {sorted(rows)}")
        out[k] = rows[name]
    return out


def instantiate_catalogue_stage(entry_id: str, geometry: dict, target: str, part: str | None = None,
                                fit: str = "axial_chord") -> dict:
    """Drop a catalogue rotor, stator or stage into an engine design.

    geometry: the dict from ``size_engine`` / ``EngineSpec.design()['geometry']``.
    target:   a stage ("fan_1", "hpc_2", "adaptive_fan_1") or a row name ("fan_rotor_1").
    part:     "rotor", "stator" or "stage" (default: what the entry has).
    fit:      "axial_chord"  chord scaled so the blade fills the row's axial slot;
              "aspect_ratio" chord from the catalogue aspect ratio (the axial
                             chord then changes, a warning tells if it outgrows the slot).

    The catalogue blade is mapped by span fraction onto the row's annulus.
    Kept from the catalogue (non-dimensional): blade angles, setting angle,
    thickness/chord, edge radii/chord, the shape parameters and the solidity
    distribution; the blade count follows from solidity, chord and the new
    mean radius. Returns dict(geometry=<copy with the rows replaced>, rows,
    similarity, warnings); the returned geometry goes straight to
    ``cad_ocp.build_parts``."""
    entry_id = resolve(entry_id)
    e = get(entry_id)
    if not e.rows:
        raise ValueError(f"'{entry_id}' has no blade rows to instantiate (design data only)")
    if fit not in ("axial_chord", "aspect_ratio"):
        raise ValueError("fit must be 'axial_chord' or 'aspect_ratio'")
    part = part or ("stage" if {"rotor", "stator"} <= set(e.rows) else next(iter(e.rows)))
    targets = _target_rows(geometry, target, part)
    g = copy.deepcopy(geometry)
    by_name = {r["name"]: r for r in g["rows"]}
    report, warnings, new_rows = {}, [], {}
    for kind, old in targets.items():
        row = by_name[old["name"]]
        if kind not in e.rows:
            raise ValueError(f"'{entry_id}' has no {kind}; it has {sorted(e.rows)}")
        n_st = len(row["sections"])
        spans = np.array([q["span"] for q in row["sections"]])
        tab = blade_table(entry_id, kind)
        basis = "published_table"
        if len(tab.stations) >= 3:
            src = table_sections(entry_id, kind, spans, with_coordinates=False)
            cat, blades_cat = src["sections"], src["blades"]
            full = table_stations(entry_id, kind)
            h_cat = float(full["r"][-1] - full["r"][0])
            c_cat = float(np.mean(full["chord"]))
            r_ht_cat = float(full["r_in"][0] / full["r_in"][-1])
            filled, derived = src["filled"], src["derived"]
        else:                                             # partial table: parametric reconstruction
            basis = "reconstruction"
            rec = reconstruct(entry_id, n_span=n_st)
            cat = [dict(q, kappa_in=q["metal_in"], kappa_out=q["metal_out"]) for q in rec["sections"]]
            blades_cat, h_cat = tab.blades, rec["tip_radius"] - rec["hub_radius"]
            c_cat, r_ht_cat = float(np.mean([q["chord"] for q in cat])), rec["hub_radius"] / rec["tip_radius"]
            filled, derived = {}, {}
            warnings.append(f"{entry_id} {kind}: the published table is incomplete, so the parametric reconstruction was scaled instead")
        rh, rt = float(np.mean(row["r_hub"])), float(np.mean(row["r_tip"]))
        height, r_mean = rt - rh, 0.5 * (rt + rh)
        stag_mid = float(np.interp(0.5, spans, [q["stagger"] for q in cat]))
        if fit == "axial_chord":
            chord = row["cax"] / max(math.cos(math.radians(stag_mid)), 0.4)
            cax = row["cax"]
        else:
            chord = float(height / (h_cat / c_cat))
            cax = chord * math.cos(math.radians(stag_mid))
            if cax > 1.15 * row["cax"]:
                warnings.append(f"{row['name']}: axial chord {cax * 1e3:.1f} mm outgrows the {row['cax'] * 1e3:.1f} mm slot of the flowpath; "
                                "use fit='axial_chord' or lengthen the stage")
        sol_mid = float(np.interp(0.5, spans, [q["solidity"] for q in cat]))
        count = max(3, round(sol_mid * 2 * math.pi * r_mean / chord))
        sign = 1.0 if kind == "rotor" else -1.0           # engine frame: angles positive against rotation
        radii = [q["r"] for q in row["sections"]]
        secs = []
        for q, old_q, r in zip(cat, row["sections"], radii):
            metal_in = sign * q["kappa_in"]
            secs.append(dict(old_q, family=q["family"], params=q["params"], tc=q["tc"], camber=sign * q["camber"],
                             stagger=sign * q["stagger"], metal_in=metal_in, metal_out=sign * q["kappa_out"],
                             incidence=old_q["flow_in"] - metal_in, solidity=count * chord / (2 * math.pi * r),
                             deviation=old_q["flow_out"] - sign * q["kappa_out"], r=r, catalogue=entry_id))
        x_mid = row["x0"] + 0.5 * row["cax"]
        row.update(count=int(count), cax=cax, x0=x_mid - 0.5 * cax, chord=chord, sections=secs,
                   stagger=abs(stag_mid), camber=abs(float(np.interp(0.5, spans, [q["camber"] for q in cat]))),
                   tc=float(np.interp(0.5, spans, [q["tc"] for q in cat])), catalogue=entry_id)
        row.pop("span", None)
        inc = [q["incidence"] for q in secs]
        mach = [q["mach"] for q in secs]
        rep = dict(row=row["name"], basis=basis, provenance=tab.provenance, scale=chord / c_cat, blades=int(count), blades_catalogue=blades_cat,
                   chord=chord, aspect_ratio=height / chord, aspect_ratio_catalogue=h_cat / c_cat,
                   hub_tip_ratio=rh / rt, hub_tip_ratio_catalogue=r_ht_cat,
                   solidity_mid=count * chord / (2 * math.pi * r_mean), solidity_mid_catalogue=sol_mid,
                   incidence_hub_mid_tip=[inc[0], inc[len(inc) // 2], inc[-1]],
                   engine_mach_hub_mid_tip=[mach[0], mach[len(mach) // 2], mach[-1]], filled=filled, derived=derived)
        if kind == "rotor" and tab.design_elements:
            el = sorted(tab.design_elements["stations"], key=lambda s: -s["span_from_tip_pct"])
            m_cat = np.interp(spans, [1 - s["span_from_tip_pct"] / 100 for s in el], [s["rel_mach_in"] for s in el])
            rep["design_mach_catalogue_hub_mid_tip"] = [float(m_cat[0]), float(m_cat[len(m_cat) // 2]), float(m_cat[-1])]
            if abs(mach[-1] - m_cat[-1]) > 0.15:
                warnings.append(f"{row['name']}: tip relative Mach number {mach[-1]:.2f} in this engine against {m_cat[-1]:.2f} "
                                f"in the {e.name} design; the section shapes are not at their design point")
        if max(abs(i) for i in inc) > 8.0:
            warnings.append(f"{row['name']}: incidence up to {max(inc, key=abs):+.1f} deg on the catalogue blade angles; "
                            "the engine's flow angles differ from the rig's (change the stage loading or speed, or restagger)")
        if abs(rep["hub_tip_ratio"] - r_ht_cat) > 0.12:
            warnings.append(f"{row['name']}: hub/tip ratio {rep['hub_tip_ratio']:.2f} against {r_ht_cat:.2f} in the catalogue; "
                            "the blade is stretched along the span")
        report[kind], new_rows[kind] = rep, row
    if "airfoils" in g:
        g["airfoils"] = dict(g["airfoils"], catalogue={r["name"]: entry_id for r in new_rows.values()})
    return dict(entry=entry_id, part=part, fit=fit, geometry=g, rows=new_rows, similarity=report, warnings=warnings)


def flowpath_preset(entry_id: str) -> dict:
    """EngineSpec fields of a multi-stage flowpath preset (E3 components):
    pass them to ``EngineSpec.model_copy(update=...)``."""
    e = get(entry_id)
    if e.flowpath is None:
        raise ValueError(f"'{entry_id}' has no flowpath preset")
    return dict(e.flowpath.engine)


# ------------------------------------------------- surrogate / CFD benchmarks
def surrogate_schema(entry_id: str = "nasa_rotor_37") -> dict:
    e = get(entry_id)
    if e.surrogate is None:
        raise ValueError(f"'{entry_id}' has no surrogate data-set schema")
    return e.surrogate.model_dump()


class SurrogateSample(BaseModel):
    """One sample of a PLAID-style data set: input scalars, output scalars and
    optional surface checkpoints (field name -> list of values, or of
    [x, y, z, value] rows)."""
    inputs: dict[str, float]
    outputs: dict[str, float]
    checkpoints: dict[str, list] = {}
    id: str | int | None = None


def surrogate_sample(record: dict, entry_id: str = "nasa_rotor_37") -> SurrogateSample:
    """Validate a record against the entry's schema. Accepts either
    {inputs:{}, outputs:{}, checkpoints:{}} or a flat dict of the scalar names."""
    sch = get(entry_id).surrogate
    if sch is None:
        raise ValueError(f"'{entry_id}' has no surrogate data-set schema")
    ins = [s["name"] for s in sch.input_scalars]
    outs = [s["name"] for s in sch.output_scalars]
    if "inputs" not in record:
        record = dict(inputs={k: record[k] for k in ins if k in record}, outputs={k: record[k] for k in outs if k in record},
                      checkpoints={f["name"]: record[f["name"]] for f in sch.fields if f["name"] in record}, id=record.get("id"))
    s = SurrogateSample.model_validate(record)
    missing = [k for k in ins if k not in s.inputs] + [k for k in outs if k not in s.outputs]
    if missing:
        raise ValueError(f"sample lacks {missing}; the {sch.name} schema has inputs {ins} and outputs {outs}")
    unknown = set(s.checkpoints) - {f["name"] for f in sch.fields}
    if unknown:
        raise ValueError(f"unknown checkpoint fields {sorted(unknown)}")
    return s


def load_surrogate_samples(path, entry_id: str = "nasa_rotor_37") -> list[SurrogateSample]:
    """Read samples exported from the data set: a JSON list of records, or a
    CSV with a header naming the scalar columns."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        recs = json.loads(p.read_text())
    else:
        lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
        head = [h.strip() for h in lines[0].split(",")]
        recs = [dict(zip(head, map(float, ln.split(",")))) for ln in lines[1:]]
    return [surrogate_sample(r, entry_id) for r in recs]


def benchmark_surrogate(samples, predict, entry_id: str = "nasa_rotor_37") -> dict:
    """Score a 1D / throughflow model against data-set samples.

    predict(inputs: dict) -> dict with any of mass_flow, pressure_ratio,
    adiabatic_efficiency (the ``maps_to`` names of the schema). Returns the
    mean and maximum relative error per quantity and the per-sample values."""
    sch = get(entry_id).surrogate
    names = {s["name"]: s.get("maps_to", s["name"]) for s in sch.output_scalars}
    rows, err = [], {v: [] for v in names.values()}
    for s in samples:
        s = s if isinstance(s, SurrogateSample) else surrogate_sample(s, entry_id)
        got = predict(dict(s.inputs))
        rec = dict(id=s.id, inputs=s.inputs)
        for ext, mine in names.items():
            if mine in got and got[mine] is not None:
                rel = (got[mine] - s.outputs[ext]) / s.outputs[ext]
                err[mine].append(rel)
                rec[mine] = dict(reference=s.outputs[ext], predicted=got[mine], relative_error=rel)
        rows.append(rec)
    summary = {k: dict(n=len(v), mean_abs_relative_error=float(np.mean(np.abs(v))), max_abs_relative_error=float(np.max(np.abs(v))),
                       bias=float(np.mean(v))) for k, v in err.items() if v}
    return dict(dataset=sch.name, samples=len(rows), summary=summary, rows=rows)


def meanline_rotor(entry_id: str, speed_rpm: float | None = None, mass_flow: float | None = None,
                   p0: float = 101325.0, t0: float = 288.15, efficiency: float | None = None, gamma: float = 1.4) -> dict:
    """Radial-station velocity-triangle estimate of a catalogue rotor's
    pressure ratio from its blade table: axial inflow, uniform axial velocity
    at inlet and outlet from continuity, exit relative angle = trailing-edge
    blade angle + deviation (design deviation of the table if it has one, else
    Carter's rule), losses from the design element efficiency or ``efficiency``.
    A 1D yardstick to hold against rig or RANS data, not a performance map."""
    from .design import carter_deviation
    e = get(entry_id)
    a = table_stations(entry_id, "rotor")
    tab = blade_table(entry_id, "rotor")
    if len(a["span"]) < 3:
        raise ValueError(f"'{entry_id}' has no complete rotor table")
    rpm = float(e.design["speed"].value) if speed_rpm is None else speed_rpm
    mdot = float(e.design["mass_flow"].value) if mass_flow is None else mass_flow
    R = 287.05
    cp = gamma * R / (gamma - 1)
    om = rpm * math.pi / 30
    r1, r2, sp = a["r_in"], a["r_out"], a["span"]

    def axial(area, tt, pt, swirl2=0.0, lo=20.0, hi=None):
        """Uniform axial velocity passing mdot through ``area`` (subsonic root)."""
        hi = hi or 0.95 * math.sqrt(2 * gamma / (gamma + 1) * R * tt)
        f = lambda v: (pt / (R * tt)) * (1 - (v * v + swirl2) / (2 * cp * tt)) ** (1 / (gamma - 1)) * v * area - mdot   # noqa: E731
        if f(hi) < 0:
            return hi, True
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return 0.5 * (lo + hi), False

    vx1, choked = axial(math.pi * (r1[-1] ** 2 - r1[0] ** 2), t0, p0)
    u1, u2 = om * r1, om * r2
    beta1 = np.degrees(np.arctan(u1 / vx1))
    a1 = math.sqrt(gamma * R * (t0 - vx1 ** 2 / (2 * cp)))
    if tab.design_elements:
        el = sorted(tab.design_elements["stations"], key=lambda s: -s["span_from_tip_pct"])
        se = [1 - s["span_from_tip_pct"] / 100 for s in el]
        dev = np.interp(sp, se, [s["deviation"] for s in el])
        eta = np.interp(sp, se, [s["efficiency"] for s in el]) if efficiency is None else np.full(len(sp), efficiency)
    else:
        dev = np.array([carter_deviation(c, s, k) for c, s, k in zip(a["camber"], a["solidity"], a["kappa_out"])])
        eta = np.full(len(sp), 0.88 if efficiency is None else efficiency)
    beta2 = a["kappa_out"] + dev
    w = np.gradient(r2 ** 2)                                      # annulus area weights
    w = w / w.sum()
    area2 = math.pi * (r2[-1] ** 2 - r2[0] ** 2)
    vx2 = vx1
    for _ in range(40):                                           # outlet axial velocity from continuity
        vt2 = u2 - vx2 * np.tan(np.radians(beta2))
        tt2 = t0 + u2 * vt2 / cp
        pr = (1 + eta * (tt2 / t0 - 1)) ** (gamma / (gamma - 1))
        rho2 = pr * p0 / (R * tt2) * (1 - (vx2 ** 2 + vt2 ** 2) / (2 * cp * tt2)) ** (1 / (gamma - 1))
        new = mdot / (area2 * float(np.sum(w * rho2)))
        if abs(new - vx2) < 1e-6:
            break
        vx2 = 0.5 * (vx2 + new)
    pr_avg = float(np.sum(w * pr))
    tr_avg = float(np.sum(w * tt2)) / t0
    eta_avg = (pr_avg ** ((gamma - 1) / gamma) - 1) / (tr_avg - 1)
    return dict(entry=entry_id, speed_rpm=rpm, mass_flow=mdot, pressure_ratio=pr_avg, temperature_ratio=tr_avg,
                adiabatic_efficiency=float(eta_avg), inlet_axial_velocity=float(vx1), outlet_axial_velocity=float(vx2),
                inlet_choked=choked, tip_relative_mach=float(math.hypot(u1[-1], vx1) / a1),
                deviation_source="design table" if tab.design_elements else "Carter's rule (low for transonic sections: pressure ratio comes out high)",
                incidence=(beta1 - a["kappa_in"]).tolist(), span=sp.tolist(),
                relative_mach_in=(np.hypot(u1, vx1) / a1).tolist(), pressure_ratio_span=pr.tolist())
