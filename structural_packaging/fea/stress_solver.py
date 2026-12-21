"""Stage 4: multi-G and inertial stress simulation.

    mesh (gmsh)  ->  loads per load case and fuel state  ->  CalculiX  ->  results

Every load case is solved with tanks full and empty (``fea.fuel_states``).
Results per case: 3D displacement, von Mises stress, principal stresses and
their directions (the stress paths), reactions at ROOT_FIX and the yield
safety factor per physical group.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..cad.normal_frame import build_frame
from ..mesh.gmsh_model import CAP_SPAR, HUB, RAIL, SKIN, ShellMesh, build_mesh
from ..packaging.conformal_packer import PackingResult, pack
from ..schemas import PipelineConfig
from ..slicer.cartesian_slice import slice_structure
from . import calculix as cx
from .loads import LoadBuilder, fea_cases

FORMAT = "nurbs-cad.fea-results"
VERSION = 1
REPORT_GROUPS = {
    "OML_SKIN": ("OML_SKIN",),
    "RIB_SPAR_WEBS": ("RIB_WEBS", "SPAR_WEBS"),
    "FLANGES_CAPS": ("cap_rib", "cap_spar"),
    "JOINT_HUBS": ("hub",),
    "SYSTEM_MOUNTS": ("rail", "clevis"),
}


def von_mises(s: np.ndarray) -> np.ndarray:
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1])**2 + (s[:, 1] - s[:, 2])**2
                          + (s[:, 2] - s[:, 0])**2)
                   + 3 * (s[:, 3]**2 + s[:, 4]**2 + s[:, 5]**2))


def principal(s: np.ndarray):
    """Principal stresses (descending) and unit directions of the first and third."""
    t = np.empty((len(s), 3, 3))
    t[:, 0, 0], t[:, 1, 1], t[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    t[:, 0, 1] = t[:, 1, 0] = s[:, 3]
    t[:, 1, 2] = t[:, 2, 1] = s[:, 4]
    t[:, 0, 2] = t[:, 2, 0] = s[:, 5]
    w, v = np.linalg.eigh(t)
    return w[:, ::-1], v[:, :, 2], v[:, :, 0]


def fe_mass(cfg: PipelineConfig, mesh: ShellMesh, mounts: list[dict]) -> dict:
    rho = cfg.material.density
    area, _ = mesh.tri_area_normal()
    shell = rho * area * mesh.tri_thickness
    out = {"skin": float(shell[mesh.tri_kind == SKIN].sum()),
           "webs": float(shell[mesh.tri_kind != SKIN].sum())}
    sec = cx.beam_sections(cfg, mounts)
    length = np.linalg.norm(mesh.nodes[mesh.lines[:, 2]] - mesh.nodes[mesh.lines[:, 0]], axis=1)
    beam = np.array([rho * l * np.prod(sec[k]) if k in sec else 0.0
                     for l, k in zip(length, mesh.line_kind)])
    out["caps"] = float(beam[mesh.line_kind <= CAP_SPAR].sum())
    out["hubs"] = float(beam[mesh.line_kind == HUB].sum())
    out["mounts"] = float(beam[mesh.line_kind >= RAIL].sum())
    out["total"] = float(sum(out.values()))
    return out


def run_fea(cfg: PipelineConfig, packing: PackingResult, frame: dict | None = None,
            base_dir=None, out_dir: str | Path = "fea_out") -> dict:
    """Mesh, load, solve and post-process. ``frame`` is the result of ``build_frame``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if frame is None:
        frame = build_frame(cfg, packing, base_dir=base_dir, out_dir=out)
    frame_report = frame["report"]
    plan = frame.get("plan") or slice_structure(cfg, packing, base_dir)
    mounts = frame_report["mounts"]

    mesh = build_mesh(cfg, plan, mounts, base_dir=base_dir, out_dir=out)
    builder = LoadBuilder(cfg, packing.report, frame_report, mesh, plan.keepouts, plan.meshes)
    cases = fea_cases(cfg, packing.report)
    loads = [builder.build(c) for c in cases]

    job = out / "fea_model"
    ranges = cx.write_deck(job.with_suffix(".inp"), cfg, mesh, loads, mounts)
    cx.run_ccx(job, cfg.fea.threads)
    frd = cx.read_frd(job.with_suffix(".frd"))
    reactions = cx.read_reactions(job.with_suffix(".dat"))
    if len(frd["steps"]) != len(loads):
        raise RuntimeError(f"ccx returned {len(frd['steps'])} of {len(loads)} steps")

    # ---- expanded 3D mesh and group membership
    node_ids = frd["node_ids"]
    index = np.zeros(int(node_ids.max()) + 1, np.int64)
    index[node_ids] = np.arange(len(node_ids))
    xyz = frd["nodes"]
    elem_ids = frd["elem_ids"]
    conn = [index[np.array(n)] for n in frd["elem_nodes"]]
    group_nodes, elem_group = {}, {}
    for g, sets in REPORT_GROUPS.items():
        sel = np.zeros(len(elem_ids), bool)
        for sname in sets:
            if sname in ranges:
                lo, hi = ranges[sname]
                sel |= (elem_ids >= lo) & (elem_ids <= hi)
        elem_group[g] = sel
        group_nodes[g] = np.unique(np.concatenate([conn[i] for i in np.nonzero(sel)[0]])) \
            if sel.any() else np.zeros(0, np.int64)
    n_shell = len(mesh.tris)
    shell_rows = {int(e): i for i, e in enumerate(elem_ids)}
    shell_conn = np.array([conn[shell_rows[e]][:6] for e in range(1, n_shell + 1)])

    sy = cfg.material.yield_strength
    results, fields = [], {}
    for k, (ld, step) in enumerate(zip(loads, frd["steps"])):
        ids, u = step["DISP"]
        U = np.zeros((len(xyz), 3))
        U[index[ids]] = u
        ids, s = step["STRESS"]
        S = np.zeros((len(xyz), 6))
        S[index[ids]] = s
        vm = von_mises(S)
        pv, d1, d3 = principal(S)
        case = cases[k]["case"]
        required = cfg.safety_factor(case)
        groups = {}
        for g, nodes in group_nodes.items():
            if len(nodes) == 0:
                continue
            v = vm[nodes]
            peak, robust = float(v.max()), float(np.quantile(v, 0.999))
            groups[g] = {"von_mises_max": peak, "von_mises_p999": robust,
                         "max_principal": float(pv[nodes, 0].max()),
                         "min_principal": float(pv[nodes, 2].min()),
                         "safety_factor": sy / robust if robust > 0 else None,
                         "safety_factor_at_peak": sy / peak if peak > 0 else None}
        umag = np.linalg.norm(U, axis=1)
        imax = int(umag.argmax())
        worst = min(groups, key=lambda g: groups[g]["safety_factor"] or np.inf)
        sf = groups[worst]["safety_factor"]
        react = reactions[k] if k < len(reactions) else None
        grav = float(np.linalg.norm(ld["gravity"]))
        results.append({
            "name": ld["name"], "load_case": case.name, "level": case.level, "fill": ld["fill"],
            "load_factor": list(case.load_factor), "all_up_mass": ld["mass"],
            "aero": ld["aero"], "subsystem_loads": ld["subsystems"],
            "applied_resultant": ld["applied_resultant"],
            "structure_inertial_force": None,
            "root_reaction": None,
            "root_reaction_ccx": react.tolist() if react is not None else None,
            "max_displacement": float(umag[imax]), "max_displacement_at": xyz[imax].tolist(),
            "groups": groups, "critical_group": worst,
            "required_safety_factor": required, "safety_factor": sf,
            "ok": bool(sf is not None and sf >= required),
        })
        fields[ld["name"]] = {
            "U": U.astype(np.float32), "von_mises": vm.astype(np.float32),
            "s1": pv[:, 0].astype(np.float32), "s2": pv[:, 1].astype(np.float32),
            "s3": pv[:, 2].astype(np.float32),
            "s1_path": (d1 * pv[:, :1]).astype(np.float32),
            "s3_path": (d3 * pv[:, 2:]).astype(np.float32),
            "elem_von_mises": vm[shell_conn].max(axis=1).astype(np.float32),
        }

    masses = fe_mass(cfg, mesh, mounts)
    for r, ld in zip(results, loads):
        r["structure_inertial_force"] = [g * masses["total"] for g in ld["gravity"]]
        r["root_reaction"] = [-(a + b) for a, b in zip(r["applied_resultant"],
                                                       r["structure_inertial_force"])]
    governing = min(results, key=lambda r: (r["safety_factor"] or np.inf) / r["required_safety_factor"])
    summary = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(), "units": "SI",
        "frame": "x aft, y starboard, z up", "solver": "CalculiX (S6 shells, B32R beams)",
        "material": cfg.material.model_dump(mode="json"),
        "ok": bool(all(r["ok"] for r in results)),
        "governing_case": governing["name"],
        "mesh": {"nodes": int(len(mesh.nodes)), "shell_elements": int(len(mesh.tris)),
                 "beam_elements": int(len(mesh.lines)), "mesh_size": cfg.fea.mesh_size,
                 "physical_groups": mesh.groups, "structure_mass": masses},
        "attachments": {k: {"kind": builder.attach_kind[k], "nodes": int(len(v))}
                        for k, v in sorted(builder.attach.items())},
        "cases": results,
        "notes": [
            "safety_factor uses the 99.9th percentile of nodal von Mises stress per group; "
            "safety_factor_at_peak uses the single highest node, which sits at point-load "
            "and joint singularities",
            "aerodynamic load is an analytic lifting pressure scaled to n_z times the "
            "all-up weight; the root clamp reacts any remaining imbalance "
            "(root_reaction, from equilibrium; root_reaction_ccx is the solver's own sum, "
            "which leaves out loads applied directly on clamped nodes)",
            "angular velocity and acceleration act on subsystem and fixed masses only",
        ],
        "warnings": mesh.warnings + builder.warnings,
    }

    # ---- exports
    files = {"mesh": "structure.msh", "deck": "fea_model.inp", "frd": "fea_model.frd",
             "summary": "fea_summary.json", "fields": "fea_results.npz"}
    np.savez_compressed(
        out / "fea_results.npz", nodes=xyz.astype(np.float32), shell_cells=shell_conn,
        shell_kind=mesh.tri_kind, shell_thickness=mesh.tri_thickness,
        mid_nodes=mesh.nodes.astype(np.float32), mid_tris=mesh.tris,
        cases=np.array(list(fields)),
        **{f"{name}__{key}": arr for name, fl in fields.items() for key, arr in fl.items()})
    try:
        import meshio
        wedge = np.array([c[:6] for c, t in zip(conn, frd["elem_type"]) if t == 5])
        hexa = np.array([c[:8] for c, t in zip(conn, frd["elem_type"]) if t == 4])
        cells = [("wedge", wedge)] + ([("hexahedron", hexa)] if len(hexa) else [])
        for name, fl in fields.items():
            pd = {k: v for k, v in fl.items() if k != "elem_von_mises"}
            meshio.write_points_cells(out / f"fea_{name}.vtu", xyz, cells, point_data=pd,
                                      binary=True)
        files["vtu"] = [f"fea_{name}.vtu" for name in fields]
    except ImportError:
        summary["warnings"].append("meshio not installed: no .vtu files written")
    try:
        _preview(mesh, fields[governing["name"]], governing, cfg, out / "fea_von_mises.png")
        files["preview"] = "fea_von_mises.png"
    except ImportError:
        pass
    summary["files"] = files
    (out / "fea_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"summary": summary, "mesh": mesh, "fields": fields, "nodes": xyz,
            "shell_cells": shell_conn}


def _preview(mesh: ShellMesh, fl: dict, case: dict, cfg, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    vm = fl["elem_von_mises"] / 1e6
    top = float(np.quantile(vm, 0.999))
    norm = colors.Normalize(0, top)
    fig = plt.figure(figsize=(14, 8))
    for i, (sel, title) in enumerate(((mesh.tri_kind == SKIN, "skin"),
                                      (mesh.tri_kind != SKIN, "ribs and spars"))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        tri = mesh.nodes[mesh.tris[sel, :3]]
        ax.add_collection3d(Poly3DCollection(tri, facecolors=cm.turbo(norm(vm[sel])),
                                             edgecolor="none"))
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(tuple(hi - lo), zoom=1.5)
        ax.view_init(elev=35, azim=-125)
        ax.set_axis_off()
        ax.set_title(title)
    sm = cm.ScalarMappable(norm=norm, cmap="turbo")
    fig.colorbar(sm, ax=fig.axes, shrink=0.5, label="von Mises stress [MPa]")
    fig.suptitle(f"{cfg.name}: {case['name']}, safety factor {case['safety_factor']:.2f} "
                 f"(required {case['required_safety_factor']:.2f})")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Multi-G and inertial stress simulation (stage 4)")
    ap.add_argument("config")
    ap.add_argument("--packing", help="stage-2 output directory; the packer runs if omitted")
    ap.add_argument("--out", default="fea_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    base = Path(a.config).parent
    pdir = a.packing or a.out
    packing = None
    if (Path(pdir) / "packing_result.json").is_file():
        packing = PackingResult.load(pdir)
        if packing.report["config_fingerprint"] != cfg.fingerprint():
            packing = None
    if packing is None:
        packing = pack(cfg, base_dir=base, out_dir=pdir)
    frame = build_frame(cfg, packing, base_dir=base, out_dir=a.out)
    summary = run_fea(cfg, packing, frame, base_dir=base, out_dir=a.out)["summary"]
    print(f"{'ok' if summary['ok'] else 'BELOW REQUIRED SAFETY FACTOR'}: "
          f"{summary['mesh']['shell_elements']} shells, governing case "
          f"{summary['governing_case']}; output in {a.out}")
    for r in summary["cases"]:
        print(f"  {r['name']:<28} disp {1e3 * r['max_displacement']:7.2f} mm  "
              f"vM p99.9 {r['groups'][r['critical_group']]['von_mises_p999'] / 1e6:7.1f} MPa "
              f"in {r['critical_group']:<14} SF {r['safety_factor']:.2f} "
              f"(req {r['required_safety_factor']:.2f}) {'ok' if r['ok'] else 'FAIL'}")
    for w in summary["warnings"]:
        print("  warning:", w)
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
