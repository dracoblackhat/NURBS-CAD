"""CalculiX (ccx) backend for the skin stress analysis.

The triangle mesh is promoted to quadratic S6 shells (straight-edged mid-side
nodes), written as an Abaqus-style input deck, solved with ``ccx`` and read
back from the ``.dat`` file.  ``find_ccx`` honours $AERO_CCX.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np


class CalculixError(RuntimeError):
    pass


def find_ccx() -> str | None:
    env = os.environ.get("AERO_CCX")
    if env and (os.path.exists(env) or shutil.which(env)):
        return env
    for name in ("ccx", "ccx_2.21", "ccx_2.22", "ccx_2.20", "ccx_2.19", "CalculiX"):
        if shutil.which(name):
            return name
    return None


def promote_to_quadratic(nodes: np.ndarray, tris: np.ndarray):
    """Add mid-side nodes.  Returns (all nodes, tri6 connectivity (ne, 6), 4 linear sub-triangles per element)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    mid = len(nodes) + inv.reshape(3, -1).T                      # (ne, 3): mids of edges 01, 12, 20
    allnodes = np.vstack([nodes, 0.5 * (nodes[uniq[:, 0]] + nodes[uniq[:, 1]])])
    tri6 = np.hstack([tris, mid])
    a, b, c = tris.T
    ab, bc, ca = mid.T
    sub = np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                    np.stack([ab, bc, ca], 1)], axis=1).reshape(-1, 3)
    return allnodes, tri6, sub


def write_deck(path, nodes, tri6, thickness, E, nu, rho, forces, fixed_nodes, ties=None):
    with open(path, "w") as f:
        f.write("*HEADING\naero_structural skin model (SI units)\n*NODE, NSET=NALL\n")
        for i, p in enumerate(nodes, 1):
            f.write(f"{i}, {p[0]:.9e}, {p[1]:.9e}, {p[2]:.9e}\n")
        f.write("*ELEMENT, TYPE=S6, ELSET=EALL\n")
        for i, c in enumerate(tri6 + 1, 1):
            f.write(f"{i}, {c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}\n")
        f.write(f"*MATERIAL, NAME=SKIN\n*ELASTIC\n{E:.9e}, {nu:.6f}\n*DENSITY\n{rho:.6e}\n")
        groups = np.unique(thickness)
        for g, t in enumerate(groups, 1):
            ids = np.nonzero(thickness == t)[0] + 1
            f.write(f"*ELSET, ELSET=T{g}\n")
            for k in range(0, len(ids), 12):
                f.write(", ".join(map(str, ids[k:k + 12])) + ",\n")
            f.write(f"*SHELL SECTION, ELSET=T{g}, MATERIAL=SKIN\n{t:.9e}\n")
        tied = set()
        if ties is not None and len(ties[0]):
            # member edge nodes follow the skin point under them (translations)
            tied = set(int(x) for x in ties[0])
            for s_, ms, ws in zip(ties[0], ties[1], ties[2]):
                terms = [(int(m_), float(w_)) for m_, w_ in zip(ms, ws) if abs(w_) > 1e-9]
                for d in (1, 2, 3):
                    f.write(f"*EQUATION\n{len(terms) + 1}\n")
                    line = [f"{int(s_) + 1},{d},1.0"] + [f"{m_ + 1},{d},{-w_:.9e}" for m_, w_ in terms]
                    for k in range(0, len(line), 4):
                        f.write(",".join(line[k:k + 4]) + ("," if k + 4 < len(line) else "") + "\n")
        f.write("*BOUNDARY\n")
        for n in np.asarray(fixed_nodes, int) + 1:
            if n - 1 in tied:
                f.write(f"{n}, 4, 6\n")
            else:
                f.write(f"{n}, 1, 6\n")
        f.write("*STEP\n*STATIC\n*CLOAD\n")
        for n in np.nonzero(np.any(forces != 0, axis=1))[0]:
            for d in range(3):
                if forces[n, d] != 0.0:
                    f.write(f"{n + 1}, {d + 1}, {forces[n, d]:.9e}\n")
        f.write("*NODE PRINT, NSET=NALL\nU\n*EL PRINT, ELSET=EALL\nS\n*END STEP\n")


def read_dat(path, n_nodes, n_elems):
    """Displacements (n_nodes, 3) and integration-point stresses {elem: (n_ip, 6)} from a ccx .dat file."""
    disp = np.zeros((n_nodes, 3))
    stress = [[] for _ in range(n_elems)]
    mode = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("displacements"):
                mode = "u"
                continue
            if s.startswith("stresses"):
                mode = "s"
                continue
            if s[0].isalpha():
                mode = None
                continue
            parts = s.split()
            try:
                if mode == "u" and len(parts) >= 4:
                    disp[int(parts[0]) - 1] = [float(x) for x in parts[1:4]]
                elif mode == "s" and len(parts) >= 8:
                    stress[int(parts[0]) - 1].append([float(x) for x in parts[2:8]])
            except ValueError:
                continue
    return disp, stress


def _von_mises(s):
    sx, sy, sz, sxy, sxz, syz = np.moveaxis(s, -1, 0)
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2))


def surface_von_mises(stress):
    """Worst-fibre and mid-surface von Mises per element from the integration points of the expanded
    shell (three in-plane points on each of three layers at -0.775, 0, +0.775 of the half thickness)."""
    ne = len(stress)
    vm = np.zeros(ne)
    vm_mid = np.zeros(ne)
    for i, s in enumerate(stress):
        s = np.asarray(s)
        if s.size == 0:
            continue
        if len(s) == 9:
            bot, mid, top = s[0:3], s[3:6], s[6:9]
            grad = (top - bot) / 2.0 / 0.7745966692
            outer = np.concatenate([mid + grad, mid - grad])
            vm[i] = _von_mises(outer).max()
            vm_mid[i] = _von_mises(mid).mean()
        else:
            v = _von_mises(s)
            vm[i], vm_mid[i] = v.max(), v.mean()
    return vm, vm_mid


def solve(nodes, tri6, thickness, E, nu, rho, forces, fixed_nodes, workdir: str | None = None,
          timeout: float = 3600.0, threads: int | None = None, ties=None):
    """Run ccx.  Returns (displacement (n, 3), von Mises worst fibre (ne,), von Mises mid-surface (ne,))."""
    exe = find_ccx()
    if exe is None:
        raise CalculixError("CalculiX (ccx) was not found; install calculix-ccx or set AERO_CCX")
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory()
        workdir = tmp.name
    os.makedirs(workdir, exist_ok=True)
    try:
        write_deck(os.path.join(workdir, "skin.inp"), nodes, tri6, thickness, E, nu, rho, forces, fixed_nodes, ties)
        env = dict(os.environ, OMP_NUM_THREADS=str(threads or os.cpu_count() or 1))
        with open(os.path.join(workdir, "ccx.log"), "w") as log:
            rc = subprocess.run([exe, "-i", "skin"], cwd=workdir, stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout, env=env).returncode
        dat = os.path.join(workdir, "skin.dat")
        with open(os.path.join(workdir, "ccx.log"), errors="ignore") as f:
            text = f.read()
        if rc != 0 or "*ERROR" in text or not os.path.exists(dat) or os.path.getsize(dat) == 0:
            raise CalculixError("ccx failed:\n" + "\n".join(text.strip().splitlines()[-15:]))
        disp, stress = read_dat(dat, len(nodes), len(tri6))
        if not np.all(np.isfinite(disp)) or not any(len(s) for s in stress):
            raise CalculixError("ccx produced no usable results")
        vm, vm_mid = surface_von_mises(stress)
        return disp, vm, vm_mid
    finally:
        if tmp is not None:
            tmp.cleanup()
