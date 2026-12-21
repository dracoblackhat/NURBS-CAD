"""Post-processing of a finished case: coefficients, forces, residuals and the
sampled airframe surface (pressure and wall shear in Pa, gauge)."""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np


def _meta(case_dir):
    with open(os.path.join(case_dir, "case.json")) as f:
        return json.load(f)


def _latest(case_dir, func, pattern):
    hits = glob.glob(os.path.join(case_dir, "postProcessing", func, "*", pattern))
    if not hits:
        raise FileNotFoundError(f"no {pattern} under postProcessing/{func} in {case_dir}")

    def key(p):
        try:
            return float(os.path.basename(os.path.dirname(p)))
        except ValueError:
            return -1.0
    return sorted(hits, key=key)


def _table(path):
    """Read an OpenFOAM .dat file; brackets are stripped. Returns (header names, array)."""
    names, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                cand = line[1:].split()
                if cand and cand[0] == "Time":
                    names = cand
                continue
            vals = line.replace("(", " ").replace(")", " ").split()
            if vals:
                try:
                    rows.append([float(v) for v in vals])
                except ValueError:
                    pass
    width = min(len(r) for r in rows) if rows else 0
    return names, np.array([r[:width] for r in rows])


def read_coefficients(case_dir: str) -> dict:
    """Coefficient histories {iter, Cd, Cl, Cs, CmPitch, ...} joined over restarts."""
    files = _latest(case_dir, "forceCoeffs", "coefficient*.dat") if glob.glob(
        os.path.join(case_dir, "postProcessing", "forceCoeffs", "*", "coefficient*.dat")) else \
        _latest(case_dir, "forceCoeffs", "forceCoeffs*.dat")
    out = {}
    for path in files:
        names, data = _table(path)
        if not len(data):
            continue
        if not names:
            names = ["Time", "Cm", "Cd", "Cl", "Cl(f)", "Cl(r)"]
        for i, nme in enumerate(names[:data.shape[1]]):
            out.setdefault(nme, []).append(data[:, i])
    out = {k: np.concatenate(v) for k, v in out.items()}
    ren = {"Time": "iter", "Cm": "CmPitch"}
    return {ren.get(k, k): v for k, v in out.items()}


def read_forces(case_dir: str, name: str = "forces") -> dict:
    """Force and moment histories: total, pressure, viscous (N, N m) for the modelled part."""
    try:
        files = _latest(case_dir, name, "force.dat")
        mfiles = _latest(case_dir, name, "moment.dat")
        out = {"iter": [], "total": [], "pressure": [], "viscous": [], "moment": []}
        for pf, mf in zip(files, mfiles):
            _, d = _table(pf)
            _, m = _table(mf)
            out["iter"].append(d[:, 0])
            out["total"].append(d[:, 1:4])
            out["pressure"].append(d[:, 4:7])
            out["viscous"].append(d[:, 7:10])
            out["moment"].append(m[:, 1:4])
    except FileNotFoundError:
        files = _latest(case_dir, name, "forces*.dat")               # older single-file layout
        out = {"iter": [], "total": [], "pressure": [], "viscous": [], "moment": []}
        for pf in files:
            _, d = _table(pf)
            out["iter"].append(d[:, 0])
            out["pressure"].append(d[:, 1:4])
            out["viscous"].append(d[:, 4:7])
            out["total"].append(d[:, 1:4] + d[:, 4:7])
            off = 10 if d.shape[1] >= 19 else 7
            out["moment"].append(d[:, off:off + 3] + d[:, off + 3:off + 6])
    return {k: np.concatenate(v) for k, v in out.items()}


def read_residuals(case_dir: str) -> dict:
    """Initial residual per iteration parsed from the solver log."""
    meta = _meta(case_dir)
    log = os.path.join(case_dir, f"log.{meta['solver']}")
    res = {}
    if not os.path.exists(log):
        return res
    pat = re.compile(r"Solving for (\w+), Initial residual = ([\d.eE+-]+)")
    current = {}
    with open(log, errors="ignore") as f:
        for line in f:
            if line.startswith("Time = "):
                for k, v in current.items():
                    res.setdefault(k, []).append(v)
                current = {}
            else:
                m = pat.search(line)
                if m and m.group(1) not in current:
                    current[m.group(1)] = float(m.group(2))
    for k, v in current.items():
        res.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in res.items()}


def read_mesh_stats(case_dir: str) -> dict:
    out = {}
    log = os.path.join(case_dir, "log.checkMesh")
    if os.path.exists(log):
        text = open(log, errors="ignore").read()
        for key, pat in (("cells", r"cells:\s+(\d+)"), ("max_non_ortho", r"Mesh non-orthogonality Max: ([\d.]+)"),
                         ("max_skewness", r"Max skewness = ([\d.]+)")):
            m = re.search(pat, text)
            if m:
                out[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
        out["mesh_ok"] = "Mesh OK" in text
    return out


def read_surface(case_dir: str) -> dict:
    """Sampled airframe surface at the last written time.

    Returns points (n,3), polygons as triangles (m,3) with ``tri_cell`` mapping each
    triangle to its CFD face, and per-face ``p`` (gauge, Pa), ``tau`` (traction of
    the air on the skin, Pa, (m,3)), ``yPlus``; plus face centres, area vectors
    pointing into the body, and Cp.
    """
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    meta = _meta(case_dir)
    cond = meta["condition"]
    hits = glob.glob(os.path.join(case_dir, "postProcessing", "surfaces", "*", "airframe.vt*"))
    hits += glob.glob(os.path.join(case_dir, "postProcessing", "surfaces", "*", "*", "airframe.vt*"))
    if not hits:
        raise FileNotFoundError(f"no sampled surface in {case_dir}/postProcessing/surfaces")

    def key(p):
        for part in reversed(p.split(os.sep)):
            try:
                return float(part)
            except ValueError:
                continue
        return -1.0
    path = sorted(hits, key=key)[-1]
    if path.endswith(".vtp"):
        reader = vtk.vtkXMLPolyDataReader()
    else:
        reader = vtk.vtkPolyDataReader()
        reader.ReadAllScalarsOn()
        reader.ReadAllVectorsOn()
    reader.SetFileName(path)
    reader.Update()
    pd = reader.GetOutput()
    pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    conn = vtk_to_numpy(pd.GetPolys().GetConnectivityArray())
    offs = vtk_to_numpy(pd.GetPolys().GetOffsetsArray())
    ncell = len(offs) - 1
    cd = pd.GetCellData()
    data = {cd.GetArrayName(i): vtk_to_numpy(cd.GetArray(i)).astype(float) for i in range(cd.GetNumberOfArrays())}

    counts = np.diff(offs)
    # fan-triangulate polygons; accumulate centroid and area vector per face
    tris, tri_cell = [], []
    for nv in np.unique(counts):
        idx = np.nonzero(counts == nv)[0]
        poly = conn[offs[idx][:, None] + np.arange(nv)[None, :]]
        for k in range(1, nv - 1):
            tris.append(poly[:, [0, k, k + 1]])
            tri_cell.append(idx)
    tris = np.vstack(tris)
    tri_cell = np.concatenate(tri_cell)
    v = pts[tris]
    tn = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    ta = np.linalg.norm(tn, axis=1)
    sf = np.zeros((ncell, 3))
    np.add.at(sf, tri_cell, tn)
    area = np.zeros(ncell)
    np.add.at(area, tri_cell, ta)
    cen = np.zeros((ncell, 3))
    np.add.at(cen, tri_cell, v.mean(1) * ta[:, None])
    cen /= np.maximum(area, 1e-300)[:, None]

    rho = cond["rho"]
    if meta["compressible"]:
        p = data["p"] - cond["p"]
        tau = -data.get("wallShearStress", np.zeros((ncell, 3)))
    else:
        p = data["p"] * rho
        tau = -data.get("wallShearStress", np.zeros((ncell, 3))) * rho

    # OpenFOAM boundary faces point out of the fluid, i.e. into the body.  Make sure
    # of it with the enclosed-volume sign (closed surfaces) so the loads do not depend
    # on the writer's point ordering.
    vol = np.einsum("ij,ij->", cen, sf) / 3.0
    if vol > 0 and not meta["symmetry"]:
        sf = -sf
        tris = tris[:, [0, 2, 1]]
    elif meta["symmetry"]:
        # half model is open at y = 0; use the sign of the pressure-force agreement instead
        pass
    return {"points": pts, "triangles": tris, "tri_cell": tri_cell, "centres": cen, "area_vectors": sf,
            "areas": area, "p": p, "tau": tau, "cp": p / cond["q"], "q": cond["q"],
            "yPlus": data.get("yPlus"), "T": data.get("T"), "path": path}


def integrate_surface(surf: dict, cofr=(0.0, 0.0, 0.0)) -> dict:
    """Force and moment of the air on the sampled surface."""
    fp = surf["p"][:, None] * surf["area_vectors"]
    fv = surf["tau"] * surf["areas"][:, None]
    r = surf["centres"] - np.asarray(cofr)
    return {"pressure": fp.sum(0), "viscous": fv.sum(0), "total": (fp + fv).sum(0),
            "moment": np.cross(r, fp + fv).sum(0)}


def _completed(case_dir, meta) -> bool:
    log = os.path.join(case_dir, f"log.{meta['solver']}")
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        f.seek(0, 2)
        f.seek(max(f.tell() - 4000, 0))
        tail = f.read().decode("ascii", "ignore")
    return "End" in tail.split() and "FATAL" not in tail


def summarise(case_dir: str, window: float = 0.2) -> dict:
    """Converged coefficients (mean over the last ``window`` of the iterations) and diagnostics."""
    meta = _meta(case_dir)
    cond = meta["condition"]
    co = read_coefficients(case_dir)
    n = len(co["iter"])
    w = max(int(n * window), 1)
    out = {"iterations": int(n), "window": w}
    for k in ("Cd", "Cl", "Cs", "CmPitch", "CmRoll", "CmYaw"):
        if k in co:
            out[k] = float(co[k][-w:].mean())
            out[k + "_std"] = float(co[k][-w:].std())
    # drift of drag between the two halves of the window: the practical convergence test
    cd = co["Cd"][-w:]
    half = max(w // 2, 1)
    drift = abs(cd[-half:].mean() - cd[:half].mean()) / max(abs(cd.mean()), 1e-12)
    out["Cd_drift"] = float(drift)
    out["completed"] = _completed(case_dir, meta)
    out["converged"] = bool(out["completed"] and n >= 50 and drift < 0.01 and out["Cd_std"] < 0.02 * max(abs(out["Cd"]), 1e-12))
    mult = 2.0 if meta["symmetry"] else 1.0
    try:
        fo = read_forces(case_dir)
        tot = fo["total"][-w:].mean(0) * mult
        pr = fo["pressure"][-w:].mean(0) * mult
        vi = fo["viscous"][-w:].mean(0) * mult
        mo = fo["moment"][-w:].mean(0) * mult
        if meta["symmetry"]:                # side force and roll/yaw moments cancel on the full vehicle
            for a in (tot, pr, vi):
                a[1] = 0.0
            mo[0] = mo[2] = 0.0
        d = np.array(cond["u_inf"]) / np.linalg.norm(cond["u_inf"])
        out.update(force=tot.tolist(), force_pressure=pr.tolist(), force_viscous=vi.tolist(), moment=mo.tolist(),
                   drag=float(tot @ d), drag_pressure=float(pr @ d), drag_viscous=float(vi @ d))
        qs = cond["q"] * meta["reference"]["area"]
        ref = meta["reference"]
        # moment coefficients about the body axes at the reference point: pitch on c_ref, roll and yaw on b_ref
        out["CmPitch"] = float(mo[1]) / (qs * ref["length"])
        out["CmRoll"] = float(mo[0]) / (qs * ref.get("span", ref["length"]))
        out["CmYaw"] = float(mo[2]) / (qs * ref.get("span", ref["length"]))
        out["Cd_pressure"] = out["drag_pressure"] / qs
        out["Cd_viscous"] = out["drag_viscous"] / qs
        lift_dir = np.cross(np.cross(d, [0.0, 0.0, 1.0]), d)
        lift_dir /= max(np.linalg.norm(lift_dir), 1e-300)
        comps = {}
        for pn in meta.get("wall_patches", []) if len(meta.get("wall_patches", [])) > 1 else []:
            try:
                pf = read_forces(case_dir, f"forces_{pn}")
            except FileNotFoundError:
                continue
            t_, p_, v_ = (pf[k][-w:].mean(0) * mult for k in ("total", "pressure", "viscous"))
            comps[pn] = {"drag": float(t_ @ d), "drag_pressure": float(p_ @ d), "drag_viscous": float(v_ @ d),
                         "lift": float(t_ @ lift_dir), "Cd": float(t_ @ d) / qs, "Cl": float(t_ @ lift_dir) / qs}
        if comps:
            out["patches"] = comps
    except FileNotFoundError:
        pass
    out["reference"] = meta["reference"]
    out["q"] = cond["q"]
    out["solver"] = meta["solver"]
    out["mesh"] = read_mesh_stats(case_dir)
    res = read_residuals(case_dir)
    out["final_residuals"] = {k: float(v[-1]) for k, v in res.items() if len(v)}
    try:
        surf = read_surface(case_dir)
        if surf["yPlus"] is not None:
            yp = surf["yPlus"]
            out["yplus"] = {"mean": float(np.average(yp, weights=surf["areas"])), "max": float(yp.max()),
                            "p95": float(np.percentile(yp, 95))}
        out["cp_min"] = float(surf["cp"].min())
        out["cp_max"] = float(surf["cp"].max())
    except (FileNotFoundError, KeyError):
        pass
    return out
