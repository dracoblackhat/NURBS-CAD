"""CalculiX deck writer, runner and .frd reader for the shell model."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..mesh.gmsh_model import CAP_RIB, CAP_SPAR, CLEVIS, HUB, LINE_NAMES, RAIL, RIB, SKIN, SPAR
from ..mesh.gmsh_model import ShellMesh

SURF_SETS = {SKIN: "OML_SKIN", RIB: "RIB_WEBS", SPAR: "SPAR_WEBS"}


def ccx_path() -> str | None:
    env = os.environ.get("CCX")
    if env:
        return shutil.which(env)
    return shutil.which("ccx") or shutil.which("ccx_2.21") or shutil.which("ccx_static")


def _rows(ids, per=10):
    ids = [str(int(i)) for i in ids]
    return "\n".join(", ".join(ids[i:i + per]) for i in range(0, len(ids), per))


def beam_sections(cfg, mounts: list[dict]) -> dict[int, tuple[float, float]]:
    """Rectangular section (size along direction 1, size along direction 2) per line kind."""
    fs, st = cfg.fea, cfg.slicing
    lug = max([2 * m["lug_radius"] for m in mounts if m.get("lug_radius")], default=0.03)
    return {CAP_RIB: (fs.cap_width, fs.cap_thickness), CAP_SPAR: (fs.cap_width, fs.cap_thickness),
            HUB: (fs.hub_size, fs.hub_size), RAIL: (st.rail_height, st.rail_width),
            CLEVIS: (lug, lug)}


def write_deck(path: Path, cfg, mesh: ShellMesh, loads: list[dict], mounts: list[dict]) -> dict:
    """Write the .inp; returns element id ranges {set name: (first, last)}."""
    mat = cfg.material
    L = ["*HEADING", f"structural_packaging {cfg.name} {cfg.fingerprint()[:12]}",
         "*NODE, NSET=NALL"]
    L += [f"{i + 1}, {p[0]:.9e}, {p[1]:.9e}, {p[2]:.9e}" for i, p in enumerate(mesh.nodes)]
    ranges, eid = {}, 1
    for kind, name in SURF_SETS.items():
        sel = np.nonzero(mesh.tri_kind == kind)[0]
        if len(sel) == 0:
            continue
        L.append(f"*ELEMENT, TYPE=S6, ELSET={name}")
        for t in mesh.tris[sel] + 1:
            L.append(f"{eid}, " + ", ".join(map(str, t)))
            eid += 1
        ranges[name] = (eid - len(sel), eid - 1)
    sections = beam_sections(cfg, mounts)
    beam_sets = []
    for kind in sorted(sections):
        sel = np.nonzero(mesh.line_kind == kind)[0]
        if len(sel) == 0:
            continue
        dirs = np.round(mesh.line_dir[sel], 6)
        first = eid
        for d in np.unique(dirs, axis=0):
            sub = sel[(dirs == d).all(axis=1)]
            name = f"B_{LINE_NAMES[kind].upper()}_{len(beam_sets)}"
            L.append(f"*ELEMENT, TYPE=B32R, ELSET={name}")
            for t in mesh.lines[sub] + 1:
                L.append(f"{eid}, " + ", ".join(map(str, t)))
                eid += 1
            beam_sets.append((name, kind, d))
        ranges[LINE_NAMES[kind]] = (first, eid - 1)
    L += ["*MATERIAL, NAME=MAT", "*ELASTIC", f"{mat.youngs_modulus:.6e}, {mat.poisson_ratio}",
          "*DENSITY", f"{mat.density:.6e}"]
    for kind, name in SURF_SETS.items():
        if name in ranges:
            t = float(mesh.tri_thickness[mesh.tri_kind == kind][0])
            L += [f"*SHELL SECTION, ELSET={name}, MATERIAL=MAT", f"{t:.6e}"]
    for name, kind, d in beam_sets:
        a, b = sections[kind]
        L += [f"*BEAM SECTION, ELSET={name}, MATERIAL=MAT, SECTION=RECT", f"{a:.6e}, {b:.6e}",
              f"{d[0]:.6f}, {d[1]:.6f}, {d[2]:.6f}"]
    L += ["*NSET, NSET=ROOT_FIX", _rows(mesh.root_nodes + 1), "*BOUNDARY", "ROOT_FIX, 1, 6"]
    L += ["*ELSET, ELSET=EALL, GENERATE", f"1, {eid - 1}"]
    for ld in loads:
        g = np.asarray(ld["gravity"])
        gm = float(np.linalg.norm(g))
        L += ["*STEP", "*STATIC"]
        if gm > 0:
            L += ["*DLOAD, OP=NEW", f"EALL, GRAV, {gm:.9e}, {g[0] / gm:.9f}, {g[1] / gm:.9f}, "
                                    f"{g[2] / gm:.9f}"]
        L.append("*CLOAD, OP=NEW")
        F, M = ld["force"], ld["moment"]
        for i in np.nonzero(np.abs(F).sum(axis=1) > 0)[0]:
            for k in range(3):
                if F[i, k] != 0.0:
                    L.append(f"{i + 1}, {k + 1}, {F[i, k]:.9e}")
        for i in np.nonzero(np.abs(M).sum(axis=1) > 0)[0]:
            for k in range(3):
                if M[i, k] != 0.0:
                    L.append(f"{i + 1}, {k + 4}, {M[i, k]:.9e}")
        L += ["*NODE FILE, OUTPUT=3D", "U", "*EL FILE, OUTPUT=3D", "S",
              "*NODE PRINT, NSET=ROOT_FIX, TOTALS=ONLY", "RF", "*END STEP"]
    path.write_text("\n".join(L) + "\n")
    return ranges


def run_ccx(job: Path, threads: int = 4, timeout: float = 7200.0) -> str:
    exe = ccx_path()
    if exe is None:
        raise RuntimeError("CalculiX (ccx) not found on PATH; install calculix-ccx")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CCX_NPROC_EQUATION_SOLVER=str(threads),
               CCX_NPROC_STIFFNESS=str(threads), CCX_NPROC_RESULTS=str(threads))
    r = subprocess.run([exe, job.name], cwd=job.parent, env=env, capture_output=True, text=True,
                       timeout=timeout)
    (job.parent / f"{job.name}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (job.parent / f"{job.name}.frd").is_file() \
            or "*ERROR" in r.stdout:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"ccx failed:\n{tail}")
    return r.stdout


def _block(lines: list[bytes], ncol: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse '-1' records of fixed width: I10 id then ncol E12.5 values."""
    width = 13 + 12 * ncol
    buf = b"".join(l[:width].ljust(width) for l in lines)
    a = np.frombuffer(buf, dtype="S1").reshape(len(lines), width)
    ids = a[:, 3:13].copy().view("S10").ravel().astype(np.int64)
    vals = a[:, 13:].copy().view("S12").reshape(len(lines), ncol).astype(float)
    return ids, vals


def read_frd(path: Path) -> dict:
    """Nodes, elements and per-step DISP / STRESS of a ccx .frd (ASCII)."""
    raw = path.read_bytes().split(b"\n")
    i, n = 0, len(raw)
    out = {"steps": []}
    while i < n:
        line = raw[i]
        if line.startswith(b"    2C"):
            j = i + 1
            while not raw[j].startswith(b" -3"):
                j += 1
            ids, xyz = _block(raw[i + 1:j], 3)
            out["node_ids"], out["nodes"] = ids, xyz
            i = j
        elif line.startswith(b"    3C"):
            j = i + 1
            elems, types, cur = [], [], None
            while not raw[j].startswith(b" -3"):
                l = raw[j]
                if l.startswith(b" -1"):
                    cur = []
                    elems.append((int(l[3:13]), cur))
                    types.append(int(l[13:18]))
                else:
                    cur.extend(int(l[k:k + 10]) for k in range(3, len(l.rstrip()), 10))
                j += 1
            out["elem_ids"] = np.array([e[0] for e in elems])
            out["elem_type"] = np.array(types)
            out["elem_nodes"] = [e[1] for e in elems]
            i = j
        elif line.startswith(b" -4"):
            name = line[5:13].strip().decode()
            ncomp = int(line[13:18])
            j = i + 1
            while raw[j].startswith(b" -5"):
                j += 1
            k = j
            while not raw[k].startswith(b" -3"):
                k += 1
            if name in ("DISP", "STRESS"):
                ids, vals = _block(raw[j:k], 3 if name == "DISP" else 6)
                if name == "DISP":
                    out["steps"].append({})
                out["steps"][-1][name] = (ids, vals)
            i = k
        i += 1
    return out


def read_reactions(dat: Path) -> list[np.ndarray]:
    """Total reaction force of ROOT_FIX for every step, from the .dat file."""
    out = []
    lines = dat.read_text().splitlines() if dat.is_file() else []
    for k, l in enumerate(lines):
        if "total force" in l:
            for m in lines[k + 1:k + 4]:
                p = m.split()
                if len(p) == 3:
                    out.append(np.array([float(v) for v in p]))
                    break
    return out
