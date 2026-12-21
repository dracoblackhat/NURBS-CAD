"""Stage 5b: smooth watertight B-Rep and mesh from the optimised density fields.

Per plate:

1. the density is extended past the plate edges and turned into a signed
   distance field on a grid four times finer than the density cells;
2. the zero level is contoured (marching squares, the in-plane form of
   marching cubes: a plate is a prism, so its iso-surface is the extruded
   contour) and every closed void outline is Taubin-smoothed, which removes
   the cell staircase without shrinking the loop;
3. each outline becomes a periodic B-spline wire, extruded through the plate
   and cut from the exact stage-3 plate solid, so the inner mould line and
   keep-out edges stay exactly as built.

The plates are then fused with the exact stage-3 mounts (cradles, hardpoint
rails and bosses, clevis lugs) into ``optimized_ribs_spars.step``; the same
solid is tessellated to ``optimized_ribs_spars.stl``.

CLI:  python -m structural_packaging.reconstruct.brep config.json --out out/
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..cad import normal_frame as nf
from ..geometry import voxel
from ..schemas import PipelineConfig
from ..slicer.cartesian_slice import Plate

FORMAT, VERSION = "nurbs-cad.optimized-frame", 1
UPSAMPLE, PAD = 4, 3


def signed_distance(density: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Signed distance (in fine pixels, negative in material) of the 0.5 density level.

    The density is first carried outward from the active cells (nearest cell),
    so struts and pockets that meet a plate edge cross it instead of ending on it.
    """
    _, idx = ndimage.distance_transform_edt(~active, return_indices=True)
    ext = density[idx[0], idx[1]]
    ext = np.pad(ext, PAD, constant_values=1.0)
    nx, ny = ext.shape
    mu = (np.arange(nx * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5
    mv = (np.arange(ny * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5
    fine = ndimage.map_coordinates(ext, np.meshgrid(mu, mv, indexing="ij"), order=1,
                                   mode="nearest")
    solid = fine >= 0.5
    sdf = ndimage.distance_transform_edt(~solid) - ndimage.distance_transform_edt(solid)
    return ndimage.gaussian_filter(sdf, 0.6 * UPSAMPLE)


def taubin(loop: np.ndarray, iterations: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin smoothing of a closed polyline (n, 2), first point not repeated."""
    p = loop.copy()
    for _ in range(iterations):
        for f in (lam, mu):
            p = p + f * (0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) - p)
    return p


def resample(loop: np.ndarray, spacing: float) -> np.ndarray:
    """Closed polyline resampled at equal arc length."""
    q = np.vstack([loop, loop[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    n = max(8, int(round(s[-1] / spacing)))
    t = np.arange(n) * s[-1] / n
    return np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])


def _area(p: np.ndarray) -> float:
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


_VOID_SIGN = None


def _void_sign() -> float:
    """Sign of the signed area that find_contours gives a loop around high values."""
    global _VOID_SIGN
    if _VOID_SIGN is None:
        from skimage import measure
        g = -np.ones((9, 9))
        g[3:6, 3:6] = 1.0
        _VOID_SIGN = math.copysign(1.0, _area(measure.find_contours(g, 0.0)[0][:-1]))
    return _VOID_SIGN


def pocket_loops(plate: Plate, fld: dict, min_area: float, taubin_iterations: int) -> list:
    """Smoothed outlines (n, 2) in plate coordinates of the pockets to cut from ``plate``."""
    from matplotlib.path import Path as MplPath
    from skimage import measure
    h, u0, v0 = fld["h"], fld["u0"], fld["v0"]
    if not fld["active"].any() or (fld["density"][fld["active"]] >= 0.5).all():
        return []
    sdf = signed_distance(fld["density"], fld["active"])
    hf = h / UPSAMPLE
    res = plate.u[1] - plate.u[0]
    loops = []
    for c in measure.find_contours(sdf, 0.0):
        if len(c) < 8 or np.abs(c[0] - c[-1]).max() > 1e-9:
            continue
        c = c[:-1]
        if _area(c) * _void_sign() <= 0:
            continue                                  # outline of an island, not of a pocket
        uv = np.column_stack([u0 + ((c[:, 0] + 0.5) / UPSAMPLE - PAD) * h,
                              v0 + ((c[:, 1] + 0.5) / UPSAMPLE - PAD) * h])
        if abs(_area(uv)) < min_area:
            continue
        loops.append(uv)
    loops.sort(key=lambda p: -abs(_area(p)))
    kept, paths = [], []
    for uv in loops:
        if any(p.contains_point(uv[0]) for p in paths):
            continue                                  # void inside an island inside a pocket
        path = MplPath(uv)
        # part of the pocket that lies in baseline material
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        gu = np.arange(lo[0], hi[0] + hf, hf)
        gv = np.arange(lo[1], hi[1] + hf, hf)
        G = np.column_stack([a.ravel() for a in np.meshgrid(gu, gv, indexing="ij")])
        G = G[path.contains_points(G)]
        if len(G) == 0:
            continue
        m = ndimage.map_coordinates(plate.material, [(G[:, 0] - plate.u[0]) / res,
                                                     (G[:, 1] - plate.v[0]) / res],
                                    order=1, cval=1.0)
        if (m < 0).sum() * hf * hf < min_area:
            continue
        paths.append(path)
        smooth = taubin(resample(uv, 0.5 * h), taubin_iterations)
        kept.append(resample(smooth, 2.0 * h))
    return kept


def pocket_mask(plate: Plate, fld: dict | None, min_area: float,
                taubin_iterations: int) -> np.ndarray:
    """Cells of the plate grid (nu, nv) that the stage-5 pockets remove."""
    from matplotlib.path import Path as MplPath
    cut = np.zeros(plate.material.shape, bool)
    if fld is None:
        return cut
    U, V = np.meshgrid(plate.u, plate.v, indexing="ij")
    res = plate.u[1] - plate.u[0]
    for lp in pocket_loops(plate, fld, min_area, taubin_iterations):
        lo, hi = lp.min(axis=0), lp.max(axis=0)
        i0 = max(int((lo[0] - plate.u[0]) / res), 0)
        i1 = min(int((hi[0] - plate.u[0]) / res) + 2, len(plate.u))
        j0 = max(int((lo[1] - plate.v[0]) / res), 0)
        j1 = min(int((hi[1] - plate.v[0]) / res) + 2, len(plate.v))
        if i1 <= i0 or j1 <= j0:
            continue
        sub = np.column_stack([U[i0:i1, j0:j1].ravel(), V[i0:i1, j0:j1].ravel()])
        cut[i0:i1, j0:j1] |= MplPath(lp).contains_points(sub).reshape(i1 - i0, j1 - j0)
    return cut


def _spline_prism(plate: Plate, loop: np.ndarray, width: float, spline: bool):
    """Prism of a closed outline through the plate; B-spline wire, polygon as fallback."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakeWire)
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    pts = plate.to3d(loop, -width / 2)
    vec = [0.0, 0.0, 0.0]
    vec[plate.axis] = width * nf.MM
    face = None
    if spline and len(pts) >= 4:
        try:
            from OCP.GeomAPI import GeomAPI_Interpolate
            from OCP.TColgp import TColgp_HArray1OfPnt
            arr = TColgp_HArray1OfPnt(1, len(pts))
            for i, p in enumerate(pts):
                arr.SetValue(i + 1, nf._pnt(p))
            it = GeomAPI_Interpolate(arr, True, 1e-6)
            it.Perform()
            if it.IsDone():
                wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(it.Curve()).Edge()).Wire()
                f = BRepBuilderAPI_MakeFace(wire, True).Face()
                if BRepCheck_Analyzer(f).IsValid():
                    face = f
        except Exception:
            face = None
    if face is None:
        face = BRepBuilderAPI_MakeFace(nf._wire(pts), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*vec)).Shape()


def _to_build123d(shape):
    """The finished solid as a build123d part (through a BREP file), and its check there."""
    try:
        import os
        import tempfile
        import build123d as bd
        from OCP.BRepTools import BRepTools
        fd, path = tempfile.mkstemp(suffix=".brep")
        os.close(fd)
        try:
            nf._static(BRepTools, "Write")(shape, path)
            part = bd.import_brep(path)
        finally:
            os.unlink(path)
        return part, {"version": bd.__version__, "valid": bool(part.is_valid),
                      "solids": len(part.solids()),
                      "volume": float(part.volume) / nf.MM**3}
    except Exception:                                 # build123d is optional
        return None, None


def _bbox_hit(a: np.ndarray, b: np.ndarray) -> bool:
    return bool((a.min(axis=0) <= b.max(axis=0)).all() and (b.min(axis=0) <= a.max(axis=0)).all())


def reconstruct(cfg: PipelineConfig, frame: dict, fields: dict,
                out_dir: str | Path | None = None) -> dict:
    """Cut the optimised pockets from the baseline plates and fuse with the mounts.

    ``frame`` is the result of ``build_frame``; ``fields`` maps plate id to
    ``{"density", "active", "u0", "v0", "h"}`` (``simp.load_density`` or
    ``simp.run_topopt``).
    """
    ts, plan = cfg.topopt, frame["plan"]
    plate_shapes, pocket_count, per_plate, warnings = [], 0, [], []
    for plate in plan.plates:
        if not plate.pieces:
            continue
        loops = pocket_loops(plate, fields[plate.id], ts.min_pocket_area,
                             ts.taubin_iterations) if plate.id in fields else []
        cut_w = plate.thickness + 2e-3
        used = 0
        for pc in plate.pieces:
            shape = nf._prism(plate, pc.outer, pc.holes, plate.thickness)
            mine = [lp for lp in loops if _bbox_hit(lp, pc.outer)]
            if mine:
                tools = [_spline_prism(plate, lp, cut_w, ts.spline) for lp in mine]
                try:
                    shape = nf._bool("cut", shape, tools)
                    used += len(mine)
                except Exception:
                    warnings.append(f"{plate.id}: pocket cut failed, piece kept as built")
            plate_shapes.append(shape)
        pocket_count += used
        per_plate.append({"id": plate.id, "pockets": used})

    mounts = frame.get("mount_shapes", [])
    fused = False
    plates = nf._compound(plate_shapes)
    assembly = nf._compound(plate_shapes + mounts)
    if cfg.slicing.fuse:
        try:
            plates = nf._unify(nf._bool("fuse", plate_shapes[0], plate_shapes[1:])) \
                if len(plate_shapes) > 1 else plate_shapes[0]
            assembly = nf._unify(nf._bool("fuse", plates, mounts)) if mounts else plates
            fused = True
        except Exception:
            warnings.append("boolean fuse failed; exported as a compound of overlapping solids")

    # drop fragments that the pockets separated from the frame
    solids = nf._solids(assembly)
    vols = np.array([nf._props(s)["volume"] for s in solids])
    dropped = 0
    if fused and len(solids) > 1:
        keep = vols >= 1e-3 * vols.max()
        dropped = int((~keep).sum())
        if dropped:
            solids = [s for s, k in zip(solids, keep) if k]
            vols = vols[keep]
            assembly = solids[0] if len(solids) == 1 else nf._compound(solids)

    part, bd_check = _to_build123d(assembly)

    rho = cfg.material.density
    pr = nf._props(assembly)
    wt = nf._watertight(assembly)
    base = frame["report"]["geometry"]
    # clearance and containment of the plates, as in stage 3 (mounts touch their subsystem)
    P = nf._surface_points(plates, 0.02)
    tol = plan.resolution
    clear = []
    for ko in plan.keepouts:
        gap = float(ko.distance(P).min()) if len(P) else math.inf
        clear.append({"subsystem": ko.name, "required": ko.clearance, "gap": gap,
                      "ok": bool(gap >= ko.clearance - tol)})
    depth = -voxel.points_sdf(plan.meshes, P, 4 * plan.resolution) if len(P) else np.ones(1)
    skin = cfg.grid.skin_thickness
    mass = rho * pr["volume"]
    # the rib and spar webs alone, without mounts
    web_volume = nf._props(plates)["volume"]
    base_web = nf._props(frame["plates_shape"])["volume"] if "plates_shape" in frame else 0.0
    report = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "units": "SI (STEP file in millimetres)", "frame": "x aft, y starboard, z up",
        "kernel": "OpenCascade (OCP)", "build123d": bd_check,
        "ok": bool(wt["watertight"] and all(c["ok"] for c in clear)
                   and depth.min() >= skin - 0.25 * plan.resolution),
        "geometry": {**wt, "fused": fused, "solid_volumes": sorted(vols.tolist(), reverse=True),
                     "volume": pr["volume"], "mass": mass, "cg": pr["centroid"].tolist(),
                     "inertia_cg": (rho * pr["inertia"]).tolist(),
                     "material": cfg.material.name},
        "baseline_mass": base["mass"], "mass_reduction": 1.0 - mass / base["mass"],
        "web_mass": rho * web_volume, "baseline_web_mass": rho * base_web,
        "web_mass_reduction": 1.0 - web_volume / base_web if base_web > 0 else 0.0,
        "target_mass_reduction": cfg.manufacturing.target_mass_reduction,
        "pockets": pocket_count, "detached_fragments_removed": dropped,
        "outline": "periodic B-spline" if ts.spline else "smoothed polyline",
        "mounts": len(mounts),
        "clearances": clear,
        "containment": {"skin_thickness": skin, "min_depth_below_oml": float(depth.min())},
        "plates": per_plate, "warnings": warnings,
    }
    result = {"report": report, "shape": assembly, "part": part, "mesh": None}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        nf.write_step(assembly, out / "optimized_ribs_spars.step")
        V, F = nf._tessellate(assembly, 0.2)
        result["mesh"] = (V, F)
        voxel.write_stl(out / "optimized_ribs_spars.stl", V, F, cfg.name)
        report["files"] = {"step": "optimized_ribs_spars.step",
                           "stl": "optimized_ribs_spars.stl",
                           "report": "optimized_frame.json"}
        report["mesh"] = {"vertices": int(len(V)), "triangles": int(len(F))}
        try:
            _preview(V, F, report, out / "optimized_ribs_spars.png")
            report["files"]["preview"] = "optimized_ribs_spars.png"
        except ImportError:
            pass
        (out / "optimized_frame.json").write_text(json.dumps(report, indent=2) + "\n")
    return result


def _preview(V, F, report: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(13, 8))
    ax = fig.add_subplot(111, projection="3d")
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    shade = 0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.55, 0.7]))
    ax.add_collection3d(Poly3DCollection(
        tri, facecolors=np.clip(shade[:, None] * np.array([0.78, 0.62, 0.42]), 0, 1),
        edgecolor="none"))
    lo, hi = V.min(axis=0), V.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.7)
    ax.view_init(elev=32, azim=-125)
    ax.set_axis_off()
    g = report["geometry"]
    ax.set_title(f"{report['name']}: optimised ribs and spars, {g['mass']:.1f} kg "
                 f"(-{100 * report['mass_reduction']:.0f}%), {g['solids']} solid(s)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def prepare_optimized(cfg: PipelineConfig, base_dir, out_dir, verbose: bool = False) -> dict:
    """Stages 2 to 5 for ``cfg``, reusing what ``out_dir`` holds for this fingerprint.

    Returns the ``prepare`` context plus ``fields`` (densities) and ``optimized``
    (the reconstruction report).
    """
    from ..topopt.simp import load_density, prepare, run_topopt
    out = Path(out_dir)
    ctx = prepare(cfg, base_dir, out)
    fp = cfg.fingerprint()

    def current(name):
        f = out / name
        return f.is_file() and json.loads(f.read_text()).get("config_fingerprint") == fp

    if not current("topopt_summary.json"):
        s = run_topopt(cfg, ctx["frame"]["plan"], ctx["frame"]["report"]["mounts"], ctx["fea"],
                       out_dir=out)["summary"]
        if verbose:
            print(f"topology: {s['optimised_plates']} of {s['plates']} plates optimised, "
                  f"web mass -{100 * s['web_mass_reduction']:.1f}%")
    ctx["fields"] = load_density(out)
    if current("optimized_frame.json") and (out / "optimized_ribs_spars.step").is_file():
        ctx["optimized"] = json.loads((out / "optimized_frame.json").read_text())
        ctx["fresh"] = False
    else:
        ctx["optimized"] = reconstruct(cfg, ctx["frame"], ctx["fields"], out_dir=out)["report"]
        ctx["fresh"] = True
    return ctx


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Topology optimisation and reconstruction (stage 5)")
    ap.add_argument("config")
    ap.add_argument("--out", default="topopt_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    rep = prepare_optimized(cfg, Path(a.config).parent, a.out, verbose=True)["optimized"]
    g = rep["geometry"]
    print(f"{'ok' if rep['ok'] else 'CHECK FAILED'}: {rep['pockets']} pockets, "
          f"{g['solids']} solid(s), watertight {g['watertight']}, {g['mass']:.2f} kg "
          f"({-100 * rep['mass_reduction']:+.1f}% vs baseline); output in {a.out}")
    for w in rep["warnings"]:
        print("  warning:", w)
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
