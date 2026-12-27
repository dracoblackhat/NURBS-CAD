#!/usr/bin/env python
"""NURBS-CAD command line runner.

Imports a STEP/IGES model, evaluates broadband backscatter over an azimuth
sector (Physical Optics for a perfect conductor, impedance PO for real
materials / coatings, or curvilinear MoM-IBC as a full-wave check), readjusts the smooth NURBS outer surface to reduce it
(keeping clear of internal keep-in volumes and G2-smooth), prints a
before/after table and writes the readjusted STEP.

Example::

    python main.py --input model.step --freq-ghz 2.0 10.0 16.0 \
        --az-range -30 30 --output optimized_model.step

    # 0.8 mm titanium skin, or a coating, or a stack from a YAML/JSON file
    python main.py -i model.step --material titanium --metal-thickness-mm 0.8
    python main.py -i model.step --material salisbury:f0_ghz=10 --solver po-ibc
    python main.py -i model.step --material-file stack.yaml --solver mom-ibc --no-optimize
    python main.py --list-materials

    # radar visibility at distance, stealth goal and joint shape + coating thickness
    python main.py -i model.step --radar surveillance --ranges 50 100 150 300 --range-unit km --no-optimize
    python main.py -i model.step --material ram_multilayer --optimize-thickness \
        --radar airborne --stealth-range 40 --range-unit NM
    python main.py --list-radars

    # parametric baseline instead of a CAD file, visibility-vs-distance summary before / after
    python cli.py --template capsule --length 900 --diameter 200 --radar-preset airborne \
        --distances 5 10 20 --range-unit nm --undetected-beyond 10
    python cli.py --list-templates

Units: STEP/IGES geometry is read in millimetres (``--length-scale 1e-3``
converts to metres for the EM). Keep-in volumes and clearance are given in
model units (mm).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Broadband PO scattering analysis + smooth NURBS shape readjustment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", default=None,
                   help="STEP/IGES model (.step/.stp/.iges/.igs). Omit to use the built-in default smooth shell.")
    p.add_argument("--reskin", nargs="?", const="components", default=None, choices=["components", "envelope"],
                   help="STEP/IGES input: replace the model's faces by smooth fitted NURBS skins before analysis "
                        "(components: one skin per connected body, envelope: one skin around everything)")
    p.add_argument("--template", default=None, metavar="NAME[:k=v,...]",
                   help="synthesise the baseline from a parametric smooth NURBS template instead of --input "
                        "(shell, ellipsoid, sphere, capsule, teardrop, ogive, lifting_body; see --list-templates)")
    for _d in ("length", "width", "height", "diameter", "squareness"):
        p.add_argument(f"--{_d}", type=float, default=None, help=f"template {_d} (model units, mm)"
                       if _d != "squareness" else "template section squareness (2 = elliptical)")
    p.add_argument("--dim", action="append", default=[], metavar="KEY=VALUE",
                   help="any other template parameter, e.g. --dim nose_fraction=0.3 (repeatable)")
    p.add_argument("--save-baseline", default=None, metavar="FILE", help="write the template baseline as STEP")
    p.add_argument("--list-templates", action="store_true", help="print the parametric templates and exit")
    p.add_argument("--output", "-o", default="optimized_model.step", help="readjusted STEP file to write")
    p.add_argument("--freq-ghz", type=float, nargs="+", default=[2.0, 10.0, 16.0],
                   help="analysis / optimisation frequencies in GHz")
    p.add_argument("--az-range", type=float, nargs=2, default=[-30.0, 30.0], metavar=("AZ_MIN", "AZ_MAX"),
                   help="azimuth sector in degrees (from +x in the xy-plane)")
    p.add_argument("--az-step", type=float, default=2.0, help="azimuth sample spacing in degrees")
    p.add_argument("--el", type=float, nargs="+", default=[0.0], help="elevation cut(s) in degrees")
    p.add_argument("--pols", nargs="+", default=["HH", "VV"], help="polarisation pairs (rx tx)")
    p.add_argument("--aggregate", choices=["mean", "max"], default="mean",
                   help="per-frequency objective: mean energy or soft max (worst lobe)")
    p.add_argument("--length-scale", type=float, default=1e-3,
                   help="model unit -> metres (1e-3 for STEP/IGES in mm)")

    g = p.add_argument_group("optimiser")
    g.add_argument("--param", choices=["ffd", "direct", "direct_xyz"], default="ffd",
                   help="shape parameterisation")
    g.add_argument("--max-iter", type=int, default=60, help="total L-BFGS-B iterations")
    g.add_argument("--max-disp", type=float, default=None,
                   help="max displacement per design variable (model units); default from the parameterisation")
    g.add_argument("--quad-order", type=int, default=6, help="Gauss-Legendre nodes per cell edge")
    g.add_argument("--cell-size", type=float, default=0.5, help="quadrature cell size in wavelengths at f_max")
    g.add_argument("--no-optimize", action="store_true", help="only analyse, do not readjust or export")

    k = p.add_argument_group("keep-in volumes (model units)")
    k.add_argument("--keep-in-box", type=float, nargs=6, action="append", default=[],
                   metavar=("CX", "CY", "CZ", "HX", "HY", "HZ"), help="axis-aligned box: centre and half sizes")
    k.add_argument("--keep-in-sphere", type=float, nargs=4, action="append", default=[],
                   metavar=("CX", "CY", "CZ", "R"), help="sphere: centre and radius")
    k.add_argument("--keep-in-cylinder", type=float, nargs=7, action="append", default=[],
                   metavar=("AX", "AY", "AZ", "BX", "BY", "BZ", "R"), help="cylinder: axis end points and radius")
    k.add_argument("--keep-in-step", action="append", default=[],
                   help="component STEP/IGES whose volume must stay inside (sampled as spheres)")
    k.add_argument("--keep-in-step-spacing", type=float, default=None,
                   help="sampling spacing for --keep-in-step (default 2%% of the model size)")
    k.add_argument("--keep-in-auto", type=float, default=0.5,
                   help="if no keep-in is given: central box with half sizes = FRAC x the model half extents "
                        "(0 disables)")
    k.add_argument("--clearance", type=float, default=None,
                   help="min surface distance outside keep-ins (default 1%% of the model size)")

    m = p.add_argument_group("materials and solver")
    m.add_argument("--solver", type=lambda v: v.lower().replace("_", "-"),
                   choices=["auto", "po", "po-pec", "po-ibc", "mom-ibc"], default="auto",
                   metavar="{auto,po_pec,po_ibc,mom_ibc}",
                   help="po: PEC physical optics; po-ibc: impedance PO (materials, differentiable); "
                        "mom-ibc: curvilinear method of moments with impedance boundary (full wave, small bodies; "
                        "the shape update itself then uses po-ibc gradients). auto = po for PEC, else po-ibc")
    m.add_argument("--material", default=None, metavar="PRESET[:k=v,...]",
                   help="surface material preset, e.g. pec, aluminum:thickness_mm=0.5, resistive_sheet:rs=200, "
                        "salisbury:f0_ghz=10, magram:thickness_mm=2 (see --list-materials)")
    m.add_argument("--validate-solver", type=lambda v: v.lower().replace("_", "-"),
                   choices=["po", "po-pec", "po-ibc", "mom-ibc"], default=None, metavar="{po_pec,po_ibc,mom_ibc}",
                   help="after the run, re-evaluate the start and final shapes with this solver and print a second "
                        "table (typical: optimise with po_ibc, validate with mom_ibc)")
    m.add_argument("--material-file", "--material-config", dest="material_file", default=None,
                   help="YAML/JSON file with materials, layer stacks and optional per-patch assignment")
    m.add_argument("--stack", default=None, help="name of the stack to use from --material-file (default: its default)")
    m.add_argument("--metal-thickness-mm", type=float, default=None,
                   help="thickness of the metal skin for metal presets (aluminum, copper, titanium, steel, metal, "
                        "coated_metal)")
    m.add_argument("--list-materials", action="store_true", help="print material presets and exit")
    m.add_argument("--mom-cells-per-wavelength", type=float, default=10.0, help="MoM-IBC mesh density")
    m.add_argument("--mom-formulation", choices=["cfie", "efie"], default="cfie",
                   help="MoM-IBC integral equation (cfie has no interior resonances)")
    m.add_argument("--verify-mom", action="store_true",
                   help="post-optimisation MoM-IBC verification pass (same as --validate-solver mom_ibc); with "
                        "--radar the full-wave visibility report is printed too")
    m.add_argument("--mom-finetune", type=int, default=0, metavar="ITERS",
                   help="after the PO-IBC run, fine-tune for ITERS iterations with MoM-IBC gradients (small bodies; "
                        "skipped with a memory warning above --mom-finetune-max-unknowns)")
    m.add_argument("--mom-finetune-max-unknowns", type=int, default=400,
                   help="unknown cap of the MoM-IBC fine-tuning stage")
    m.add_argument("--mom-max-unknowns", type=int, default=8000, help="refuse MoM-IBC problems larger than this")

    g.add_argument("--optimize-thickness", action="store_true",
                   help="joint optimisation: the slab thicknesses of the material stack(s) become design variables "
                        "next to the control points (needs --material / --material-file with slab layers)")
    g.add_argument("--thickness-bounds-mm", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="bounds for every optimised layer thickness in mm (default 0.2x .. 3x the start value)")
    g.add_argument("--max-total-thickness-mm", type=float, default=None,
                   help="cap on the summed slab thickness of each stack in mm")
    g.add_argument("--w-thickness", type=float, default=0.0,
                   help="objective weight on the relative total coating thickness (trade RCS against weight)")

    v = p.add_argument_group("radar visibility")
    v.add_argument("--radar", "--radar-preset", dest="radar", default=None, metavar="PRESET[:k=v,...]|FILE",
                   help="radar profile: surveillance, airborne, naval (override e.g. airborne:pt_kw=20,snr_min_db=10) "
                        "or a YAML/JSON file; prints received power, SNR, margin, status and R_max")
    for _flag, _key, _help in (
            ("--radar-power-kw", "pt_kw", "peak transmit power P_t in kW"),
            ("--radar-gain-db", "gain_db", "antenna gain G in dB"),
            ("--radar-rx-gain-db", "rx_gain_db", "receive antenna gain in dB (default: same antenna)"),
            ("--radar-freq-ghz", "f_ghz", "radar frequency in GHz (reporting uses the RCS frequencies)"),
            ("--radar-losses-db", "losses_db", "system losses L in dB"),
            ("--radar-noise-figure-db", "noise_figure_db", "receiver noise figure in dB"),
            ("--radar-bandwidth-mhz", "bandwidth_mhz", "receiver bandwidth B in MHz"),
            ("--radar-snr-min-db", "snr_min_db", "minimum detectable SNR in dB"),
            ("--radar-integration-gain-db", "integration_gain_db", "integration / processing gain in dB")):
        v.add_argument(_flag, type=float, default=None, dest="radar_" + _key,
                       help=f"custom radar parameter: {_help}; overrides the preset, or defines a radar on its own")
    v.add_argument("--visibility-detail", action="store_true",
                   help="also print the detailed tables (received power, aspect fraction, R_max by case)")
    v.add_argument("--ranges", "--distances", dest="ranges", type=float, nargs="+", default=None, help="target ranges to evaluate")
    v.add_argument("--range-unit", default="km", type=lambda u: {"nm": "NM", "nmi": "NM"}.get(u.lower(), u.lower()),
                   choices=["km", "NM", "m"], metavar="{km,NM,m}", help="unit of --ranges / --stealth-range")
    v.add_argument("--visibility-stat", choices=["peak", "mean", "median"], default="peak",
                   help="RCS over the sector used for the range table (peak = worst aspect)")
    v.add_argument("--stealth-range", "--undetected-beyond", dest="stealth_range", type=float, nargs="+", default=None,
                   help="stealth goal for the optimiser: remain undetected by --radar at R >= this range")
    v.add_argument("--stealth-margin-db", type=float, default=0.0, help="required SNR margin below SNR_min")
    v.add_argument("--stealth-aggregate", choices=["each", "max", "mean"], default="each",
                   help="goal applies to every aspect sample, the soft maximum, or the sector-mean RCS")
    v.add_argument("--w-visibility", type=float, default=1.0, help="weight of the stealth-goal penalty")
    v.add_argument("--w-rcs", type=float, default=1.0,
                   help="weight of the plain RCS-reduction term (0: only work until the stealth goal is met)")
    v.add_argument("--list-radars", action="store_true", help="print radar presets and exit")

    p.add_argument("--json", default=None, help="also write the summary as JSON to this path")
    p.add_argument("--quiet", "-q", action="store_true", help="no optimiser progress")
    return p


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------


@dataclass
class BandSummary:
    freq_ghz: float
    mean_before: float  # dBsm, 10 log10 of the mean sigma over the sector (selected pols)
    mean_after: float
    peak_before: float  # dBsm, max over the sector
    peak_after: float

    @property
    def mean_delta(self):
        return self.mean_after - self.mean_before

    @property
    def peak_delta(self):
        return self.peak_after - self.peak_before


@dataclass
class RunSummary:
    input: str
    output: Optional[str]
    bands: List[BandSummary]
    broadband_before: float  # dBsm, mean sigma over all frequencies x angles x pols
    broadband_after: float
    min_clearance_before: float
    min_clearance_after: float
    clearance: float
    keep_ins: List[str]
    feasibility_scale: float
    iterations: int
    seconds: float
    max_displacement: float
    extra: dict = field(default_factory=dict)
    solver: str = "po"
    material: str = "pec"
    validation: Optional[dict] = None  # {"solver": name, "bands": [...], "broadband_before": .., "broadband_after": ..}
    visibility: Optional[dict] = None  # {"radar", "unit", "before", "after", "goal", "text"}
    thickness: Optional[dict] = None  # {"layers": [...], "before_mm": [...], "after_mm": [...]}

    @property
    def broadband_reduction_db(self):
        return self.broadband_before - self.broadband_after

    def to_dict(self):
        d = {k: v for k, v in self.__dict__.items() if k != "bands"}
        d["bands"] = [dict(b.__dict__, mean_delta=b.mean_delta, peak_delta=b.peak_delta) for b in self.bands]
        d["broadband_reduction_db"] = self.broadband_reduction_db
        if self.validation:
            d["validation"] = dict(self.validation, bands=[dict(b.__dict__, mean_delta=b.mean_delta,
                                                               peak_delta=b.peak_delta)
                                                          for b in self.validation["bands"]])
        return d


def _db(x, floor=1e-30):
    return float(10.0 * np.log10(max(float(x), floor)))


def _sector_sigma(patches, freqs_hz, az, el, pols, length_scale, quad_order, cell_size,
                  solver="po", material=None, mom_kw=None, log=None):
    """Monostatic sigma (F, A, P) in m^2 over the sector with the chosen solver."""
    from cem_shape_opt.solvers import compute_rcs

    AZ, EL = np.meshgrid(az, el, indexing="ij")
    kw = dict(mom_kw or {}, log=log) if solver == "mom-ibc" else dict(order=quad_order, cell_size=cell_size)
    r = compute_rcs(patches, freqs_hz, AZ.ravel(), EL.ravel(), solver=solver, material=material,
                    length_scale=length_scale, **kw)
    return np.stack([r.pol(p) for p in pols], axis=-1)


def _material_from_args(args, n_patches):
    """-> (stack or per-patch list of stacks or None for PEC, description)."""
    from cem_shape_opt import materials as mat

    if args.material and args.material_file:
        raise SystemExit("give either --material or --material-file, not both")
    if args.material_file:
        cfg = mat.load_material_config(args.material_file)
        if args.stack:
            if args.stack not in cfg.stacks:
                raise SystemExit(f"--stack {args.stack!r} not in {args.material_file}; have {sorted(cfg.stacks)}")
            cfg.default = args.stack
        if args.metal_thickness_mm is not None:
            raise SystemExit("--metal-thickness-mm applies to --material presets; set thicknesses in the file")
        stacks = cfg.for_patches(n_patches)
        if isinstance(stacks, list):
            used = sorted({s.name for s in stacks})
            return stacks, f"{args.material_file}: per-patch stacks {used}"
        return stacks, stacks.describe()
    if args.material is None:
        if args.metal_thickness_mm is not None:
            raise SystemExit("--metal-thickness-mm needs --material (e.g. --material aluminum)")
        return None, "pec"
    spec = args.material
    if args.metal_thickness_mm is not None:
        import inspect

        name = spec.partition(":")[0].strip().lower().replace("-", "_")
        name = mat._ALIASES.get(name, name)
        params = inspect.signature(mat.PRESETS[name]).parameters if name in mat.PRESETS else {}
        key = "metal_mm" if "metal_mm" in params else "thickness_mm" if "sigma" in params or name in (
            "aluminum", "copper", "titanium", "steel", "cfrp") else None
        if key is None:
            raise SystemExit(f"--metal-thickness-mm does not apply to preset {name!r}")
        if key + "=" not in spec:
            spec += ("," if ":" in spec else ":") + f"{key}={args.metal_thickness_mm:g}"
    stack = mat.parse_material_spec(spec)
    return (None, "pec") if stack.is_pec else (stack, stack.describe())


def _keep_ins_from_args(args, x0, log):
    from cem_shape_opt import shape_optimizer as so

    keep, desc = [], []
    for b in args.keep_in_box:
        keep.append(so.KeepInBox(center=b[:3], half_size=b[3:]))
        desc.append(f"box c={b[:3]} h={b[3:]}")
    for s in args.keep_in_sphere:
        keep.append(so.KeepInSphere(center=s[:3], radius=s[3]))
        desc.append(f"sphere c={s[:3]} r={s[3]}")
    for c in args.keep_in_cylinder:
        keep.append(so.KeepInCylinder(c[:3], c[3:6], radius=c[6]))
        desc.append(f"cylinder {c[:3]}->{c[3:6]} r={c[6]}")
    size = float(np.max(np.ptp(x0, axis=0)))
    for path in args.keep_in_step:
        sp = args.keep_in_step_spacing or 0.02 * size
        keep.append(so.keep_in_from_cad(path, spacing=sp))
        desc.append(f"cad {path} (spacing {sp:g})")
    if not keep and args.keep_in_auto > 0:
        lo, hi = x0.min(0), x0.max(0)
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * args.keep_in_auto
        keep.append(so.KeepInBox(center=c, half_size=h))
        desc.append(f"auto box c={np.round(c, 4).tolist()} h={np.round(h, 4).tolist()}")
        log(f"no keep-in given: using central box at {args.keep_in_auto:g} x half extents")
    return keep, desc


def run(args, log=print, callback=None) -> RunSummary:
    """Run the pipeline. ``callback(record)`` is called after every optimiser
    iteration (raise from it to abort)."""
    from cem_shape_opt import shape_optimizer as so
    from cem_shape_opt.cad_io import export_step, is_watertight, load_cad, pack_control_points, read_shape

    t0 = time.time()
    freqs = np.asarray(sorted(args.freq_ghz), float) * 1e9
    a0, a1 = sorted(args.az_range)
    n_az = max(1, int(round((a1 - a0) / args.az_step)) + 1)
    az = np.linspace(a0, a1, n_az)
    el = np.asarray(args.el, float)
    pols = tuple(p.upper() for p in args.pols)

    if args.template:
        from cem_shape_opt import parametric_cad as pc

        if args.input:
            raise SystemExit("give either --input or --template, not both")
        dims = {k: getattr(args, k) for k in ("length", "width", "height", "diameter", "squareness")}
        for item in args.dim:
            if "=" not in item:
                raise SystemExit(f"--dim {item!r} is not KEY=VALUE")
            k, val = item.split("=", 1)
            dims[k.strip()] = val.strip()
        try:
            model = pc.make_template(args.template, **dims)
        except ValueError as e:
            raise SystemExit(f"--template: {e}")
        if args.save_baseline:
            export_step(model, args.save_baseline)
            log(f"wrote baseline {args.save_baseline}")
    else:
        if any(getattr(args, k) is not None for k in ("length", "width", "height", "diameter", "squareness")) \
                or args.dim:
            raise SystemExit("--length / --width / --height / --diameter / --squareness / --dim need --template")
        if args.reskin and not args.input:
            raise SystemExit("--reskin needs --input")
        model = load_cad(args.input, reskin={"mode": args.reskin} if args.reskin else False)
    patches = model.patches
    x0, _ = pack_control_points(patches)
    log(f"model: {model.source}  ({len(patches)} NURBS patch(es), {len(x0)} control points, "
        f"bbox {np.round(np.ptp(x0, 0), 3).tolist()} model units)")
    log(f"sector: {len(freqs)} freq(s) {np.round(freqs / 1e9, 3).tolist()} GHz, az {a0:g}..{a1:g} deg "
        f"({n_az} pts), el {el.tolist()} deg, pols {list(pols)}")

    from cem_shape_opt.solvers import normalize_solver

    material, mat_desc = _material_from_args(args, len(patches))
    solver = normalize_solver(args.solver, material)
    if solver == "po" and material is not None:
        raise SystemExit("--solver po is PEC only; use po-ibc or mom-ibc with a material")
    log(f"solver: {solver}; surface: {mat_desc}")
    if material is not None:
        from cem_shape_opt import materials as mat

        for st in ({id(s): s for s in material}.values() if isinstance(material, list) else [material]):
            zs = np.asarray(mat.surface_impedance(st, freqs))
            r0 = 20 * np.log10(np.maximum(np.abs(np.asarray(mat.fresnel(st, freqs, 0.0)[0][:, 0])), 1e-15))
            log(f"  {st.name}: Zs = " + ", ".join(f"{z:.3g}" for z in zs) + " ohm; normal-incidence reflection "
                + ", ".join(f"{v:.1f}" for v in r0) + " dB")
    sig_kw = dict(length_scale=args.length_scale, quad_order=args.quad_order, cell_size=args.cell_size,
                  solver=solver, material=material, log=log,
                  mom_kw=dict(cells_per_wavelength=args.mom_cells_per_wavelength,
                              solver_kw=dict(max_unknowns=args.mom_max_unknowns, formulation=args.mom_formulation)))
    sig0 = _sector_sigma(patches, freqs, az, el, pols, **sig_kw)

    keep, keep_desc = _keep_ins_from_args(args, x0, log)
    size = float(np.max(np.ptp(x0, axis=0)))
    clearance = args.clearance if args.clearance is not None else 0.01 * size

    radar = goals = None
    custom = {k[len("radar_"):]: val for k, val in vars(args).items()
              if k.startswith("radar_") and val is not None}
    if args.radar or custom:
        from cem_shape_opt import visibility as vis

        try:
            radar = vis.load_radar(args.radar) if args.radar else vis.RadarProfile(name="custom")
            if custom:
                radar = vis.RadarProfile.from_dict(custom, base=radar)
        except ValueError as e:
            raise SystemExit(f"--radar: {e}")
        log(f"radar: {radar.describe()}")
        if args.stealth_range:
            goals = [vis.StealthGoal(radar, args.stealth_range, args.range_unit, margin_db=args.stealth_margin_db,
                                     aggregate=args.stealth_aggregate)]
            log(f"stealth goal: {goals[0].describe()}")
    elif args.stealth_range or args.ranges:
        raise SystemExit("--distances / --undetected-beyond need --radar-preset or custom --radar-* parameters")
    if args.optimize_thickness and material is None:
        raise SystemExit("--optimize-thickness needs --material or --material-file with slab layers")

    if args.no_optimize:
        sig1, res, out = sig0, None, None
    else:
        # one sector per frequency so every band counts equally in the objective
        sectors = [so.Sector(freqs=[f], az=az, el=el, pols=pols, aggregate=args.aggregate, name=f"{f / 1e9:g} GHz",
                             material=material)
                   for f in freqs]
        if solver == "mom-ibc":
            log("shape update uses po-ibc gradients; before/after figures are mom-ibc")
        pkw = {}
        if args.max_disp is not None:
            pkw["max_disp"] = args.max_disp
        if args.param == "ffd":
            pkw.setdefault("fixed_layers", 1)
        res = so.optimize_shape(model, sectors, param=args.param, keep_ins=keep, clearance=clearance,
                                length_scale=args.length_scale, max_iter=args.max_iter,
                                quad_order=args.quad_order, cell_size=args.cell_size, param_kw=pkw,
                                callback=callback, verbose=not args.quiet, optimize_thickness=args.optimize_thickness,
                                thickness_bounds=None if args.thickness_bounds_mm is None
                                else tuple(1e-3 * b for b in args.thickness_bounds_mm),
                                max_total_thickness=None if args.max_total_thickness_mm is None
                                else 1e-3 * args.max_total_thickness_mm,
                                w_thickness=args.w_thickness, visibility_goals=goals or (),
                                w_visibility=args.w_visibility, w_rcs=args.w_rcs,
                                mom_finetune_iters=args.mom_finetune,
                                mom_finetune_max_unknowns=args.mom_finetune_max_unknowns,
                                mom_kw=dict(cells_per_wavelength=args.mom_cells_per_wavelength,
                                            solver_kw=dict(formulation=args.mom_formulation)))
        if res.finetune:
            ft = res.finetune
            log(f"MoM-IBC fine-tuning: {ft['reason']}" if ft["skipped"] else
                f"MoM-IBC fine-tuning: {ft['n_dof']} unknowns, {ft['iterations']} iterations, "
                f"{'accepted' if ft['accepted'] else 'no full-wave gain, first-stage design kept'}")
        new_patches = res.model.patches if hasattr(res.model, "patches") else res.model
        if args.optimize_thickness:
            material_after = res.sector_materials[0]
            sig_kw = dict(sig_kw, material=material_after)
            for st in res.stacks:
                log(f"optimised stack {st.describe()}")
        # re-evaluate on the readjusted geometry with a fresh quadrature
        sig1 = _sector_sigma(new_patches, freqs, az, el, pols, **sig_kw)
        out = args.output
        shape = res.export_step(out)
        if not is_watertight(read_shape(out)):
            raise RuntimeError(f"exported {out} is not a closed solid")
        log(f"wrote {out} (closed solid: {is_watertight(shape)})")

    def _bands(s0, s1):
        return [BandSummary(freq_ghz=float(f / 1e9),
                            mean_before=_db(s0[i].mean()), mean_after=_db(s1[i].mean()),
                            peak_before=_db(s0[i].max()), peak_after=_db(s1[i].max()))
                for i, f in enumerate(freqs)]

    bands = _bands(sig0, sig1)
    validation = None
    if args.verify_mom and not args.validate_solver:
        args.validate_solver = "mom-ibc"
    v0 = v1 = None
    if args.validate_solver:
        vs = normalize_solver(args.validate_solver, material)
        if vs == "po" and material is not None:
            raise SystemExit("--validate-solver po_pec cannot be used with a material")
        log(f"validating with {vs}")
        vkw = dict(sig_kw, solver=vs)
        v0 = _sector_sigma(patches, freqs, az, el, pols, **dict(vkw, material=material))
        v1 = v0 if res is None else _sector_sigma(new_patches, freqs, az, el, pols, **vkw)
        validation = dict(solver=vs, bands=_bands(v0, v1), broadband_before=_db(v0.mean()),
                          broadband_after=_db(v1.mean()))
    summary = RunSummary(
        input=str(model.source), output=out, bands=bands,
        broadband_before=_db(sig0.mean()), broadband_after=_db(sig1.mean()),
        min_clearance_before=float(res.min_clearance_before) if res else float("nan"),
        min_clearance_after=float(res.min_clearance_after) if res else float("nan"),
        clearance=float(clearance), keep_ins=keep_desc,
        feasibility_scale=float(res.feasibility_scale) if res else 1.0,
        iterations=len(res.history) if res else 0,
        seconds=time.time() - t0,
        max_displacement=float(np.abs(res.x - res.x0).max()) if res else 0.0,
    )
    if res is not None:
        summary.extra = dict(fairness=res.fairness, g1=res.g1, g2=res.g2)
    summary.solver, summary.material, summary.validation = solver, mat_desc, validation
    if res is not None and res.thicknesses is not None and args.optimize_thickness:
        summary.thickness = dict(layers=list(res.thickness_names),
                                 before_mm=(1e3 * res.thicknesses_before).tolist(),
                                 after_mm=(1e3 * res.thicknesses).tolist())
    if radar is not None:
        from cem_shape_opt import visibility as vis

        rng = args.ranges or sorted(set((args.stealth_range or []) + [10.0, 50.0, 100.0, 200.0, 400.0]))
        AZ, EL = np.meshgrid(az, el, indexing="ij")
        kw = dict(unit=args.range_unit, freqs=freqs, az=AZ.ravel(), el=EL.ravel(), pols=pols)
        rep0 = vis.evaluate_visibility(sig0, radar, rng, **kw)
        stat = args.visibility_stat
        rep1 = vis.evaluate_visibility(sig1, radar, rng, **kw) if res is not None else None
        ttl = _TITLES.get(solver, solver)
        text = vis.visibility_summary_table(
            rep0, rep1, stat, args.range_unit,
            title=f"Visibility-vs-Distance Summary ({ttl}" + (", before -> after optimisation)" if rep1 else ")"))
        summary.visibility = dict(radar=radar.describe(), unit=args.range_unit, before=rep0.to_dict(stat))
        if rep1 is not None:
            summary.visibility["after"] = rep1.to_dict(stat)
        if args.visibility_detail:
            text += "\n" + rep0.table(stat, title=f"Radar visibility detail, start shape ({stat} RCS over the sector)")
            if rep1 is not None:
                text += "\n" + rep1.table(stat, title=f"Radar visibility detail, optimised ({stat} RCS over the sector)")
        if goals:
            f = np.asarray(freqs, float)
            g = goals[0]
            e0, e1 = g.worst_excess_db(sig0, f), g.worst_excess_db(sig1, f)
            summary.visibility["goal"] = dict(goal=g.describe(), excess_db_before=e0, excess_db_after=e1,
                                              met_before=e0 <= 0, met_after=e1 <= 0)
            text += (f"\nStealth goal: {g.describe()}\n  worst excess over the limit: {e0:+.2f} dB -> {e1:+.2f} dB "
                     f"({'MET' if e1 <= 0 else 'NOT MET'})")
        if validation is not None:  # full-wave (or other validation solver) visibility of the same designs
            vs = validation["solver"]
            vr0 = vis.evaluate_visibility(v0, radar, rng, **kw)
            vr1 = vis.evaluate_visibility(v1, radar, rng, **kw) if res is not None else None
            text += "\n" + vis.visibility_summary_table(
                vr0, vr1, stat, args.range_unit,
                title=f"Visibility-vs-Distance Summary ({_TITLES.get(vs, vs)} verification"
                      + (", before -> after optimisation)" if vr1 else ")"))
            summary.visibility["validation_before"] = vr0.to_dict(stat)
            if vr1 is not None:
                summary.visibility["validation_after"] = vr1.to_dict(stat)
            if goals:
                g = goals[0]
                e0, e1 = g.worst_excess_db(v0, np.asarray(freqs, float)), g.worst_excess_db(v1, np.asarray(freqs, float))
                summary.visibility["goal_validation"] = dict(solver=vs, excess_db_before=e0, excess_db_after=e1,
                                                             met_after=e1 <= 0)
                text += (f"\n  {_TITLES.get(vs, vs)} worst excess over the limit: {e0:+.2f} dB -> {e1:+.2f} dB "
                         f"({'MET' if e1 <= 0 else 'NOT MET'})")
        summary.visibility["text"] = text
    return summary


_TITLES = {"po": "PO (PEC)", "po-ibc": "PO-IBC", "mom-ibc": "MoM-IBC"}


def format_table(s: RunSummary) -> str:
    hdr = (f"{'Freq (GHz)':>10} | {'Mean before':>11} {'Mean after':>10} {'Delta':>7} | "
           f"{'Peak before':>11} {'Peak after':>10} {'Delta':>7}")
    sep = "-" * len(hdr)

    def block(title, bands, b0, b1):
        out = [title, sep, hdr, sep]
        for b in bands:
            out.append(f"{b.freq_ghz:>10.3f} | {b.mean_before:>11.2f} {b.mean_after:>10.2f} {b.mean_delta:>+7.2f} | "
                       f"{b.peak_before:>11.2f} {b.peak_after:>10.2f} {b.peak_delta:>+7.2f}")
        out += [sep, f"{'Broadband':>10} | {b0:>11.2f} {b1:>10.2f} {b1 - b0:>+7.2f} |", sep]
        return out

    lines = [f"Surface: {s.material}"]
    lines += block(f"Broadband monostatic {_TITLES.get(s.solver, s.solver)} scattering summary (dBsm)", s.bands,
                   s.broadband_before, s.broadband_after)
    if s.validation:
        v = s.validation
        lines += block(f"Validation with {_TITLES.get(v['solver'], v['solver'])} (dBsm)", v["bands"],
                       v["broadband_before"], v["broadband_after"])
    if s.thickness:
        t = s.thickness
        lines.append("Layer thickness (mm): " + "; ".join(
            f"{n} {a:.3f} -> {b:.3f}" for n, a, b in zip(t["layers"], t["before_mm"], t["after_mm"])))
    if s.visibility:
        lines.append(s.visibility["text"])
    if s.output:
        lines.append(f"Keep-ins: {'; '.join(s.keep_ins) or 'none'}")
        lines.append(f"Clearance (model units): required {s.clearance:.4g}, before {s.min_clearance_before:.4g}, "
                     f"after {s.min_clearance_after:.4g}")
        lines.append(f"Max control-point move: {s.max_displacement:.4g} model units; "
                     f"iterations {s.iterations}; feasibility scale {s.feasibility_scale:.3f}")
        lines.append(f"Broadband reduction: {s.broadband_reduction_db:.2f} dB -> {s.output}")
    lines.append(f"Run time: {s.seconds:.1f} s")
    return "\n".join(lines)


def _quiet_occ():
    """Silence OpenCascade's STEP transfer banners (errors still shown)."""
    try:
        from OCP.Message import Message, Message_Gravity

        printers = Message.DefaultMessenger_s().Printers()
        for i in range(1, printers.Size() + 1):
            (printers.First() if i == 1 else printers.Value(i)).SetTraceLevel(Message_Gravity.Message_Fail)
    except Exception:  # pragma: no cover - cosmetic only
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_materials:
        from cem_shape_opt import materials as mat

        print("Material presets (--material NAME[:key=value,...]):")
        print(mat.list_presets())
        return 0
    if args.list_templates:
        from cem_shape_opt import parametric_cad as pc

        print("Parametric templates (--template NAME[:key=value,...], dimensions in mm):")
        print(pc.list_templates())
        return 0
    if args.list_radars:
        from cem_shape_opt import visibility as vis

        print("Radar presets (--radar NAME[:key=value,...]; generic illustrative values):")
        print(vis.list_radars())
        return 0
    _quiet_occ()
    log = (lambda *a, **k: None) if args.quiet else print
    try:
        s = run(args, log=log)
    except (MemoryError, NotImplementedError) as e:  # MoM-IBC size / trimmed-face limits
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(format_table(s))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(s.to_dict(), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
