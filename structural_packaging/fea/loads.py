"""Stage 4b: nodal loads for every load case and fuel state.

Inertial loads: every placed subsystem (and every fixed mass) is a point mass
at its CG for the fuel state; its inertial force m * a is carried to its
attachment nodes as a statically equivalent set of nodal forces (same
resultant, same moment).  The structure itself is loaded by ccx as a body
force.  Aerodynamic loads: a lifting pressure field on the skin, scaled so the
lift balances n_z times the all-up weight.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import voxel
from ..mesh.gmsh_model import SKIN, ShellMesh
from ..schemas import G0, PipelineConfig
from ..schemas.oml import ParametricOml


def fea_cases(cfg: PipelineConfig, packing_report: dict) -> list[dict]:
    """Load case x fuel state combinations to solve."""
    fills = [s["fill"] for s in packing_report["states"] if s["constrained"]]
    full, empty = max(fills), min(fills)
    out = []
    for case in cfg.load_cases:
        mode = cfg.fea.fuel_states
        wanted = {"full_and_empty": [full, empty], "case": [case.fuel_fraction],
                  "all": [full, empty, case.fuel_fraction]}[mode]
        for f in dict.fromkeys(wanted):
            tag = "full" if f == full else "empty" if f == empty else f"fuel{round(f * 100):03d}"
            out.append({"name": f"{case.name}__{tag}", "case": case, "fill": f})
    return out


def isa_dynamic_pressure(mach: float, altitude: float) -> float:
    if altitude < 11000:
        T = 288.15 - 0.0065 * altitude
        p = 101325.0 * (T / 288.15) ** 5.25588
    else:
        T = 216.65
        p = 22632.06 * math.exp(-(altitude - 11000) / 6341.62)
    return 0.7 * p * mach * mach


def equivalent_forces(F, point, nodes_xyz):
    """Nodal forces (N,3) and a remaining moment with the resultant of F acting at ``point``."""
    F, point = np.asarray(F, float), np.asarray(point, float)
    n = len(nodes_xyz)
    centre = nodes_xyz.mean(axis=0)
    d = nodes_xyz - centre
    M = np.cross(point - centre, F)
    J = (d * d).sum() * np.eye(3) - d.T @ d
    w = np.linalg.pinv(J, rcond=1e-9) @ M
    f = F / n + np.cross(w, d)
    rest = M - np.cross(d, f).sum(axis=0)
    return f, rest


class LoadBuilder:
    def __init__(self, cfg: PipelineConfig, packing_report: dict, frame_report: dict,
                 mesh: ShellMesh, keepouts: list, oml_meshes: list):
        self.cfg, self.mesh = cfg, mesh
        self.packing, self.frame = packing_report, frame_report
        self.kos = {k.name: k for k in keepouts}
        self.warnings: list[str] = []
        nodes = mesh.nodes
        web_nodes = np.unique(mesh.tris[mesh.tri_kind != SKIN].ravel())
        self.web_nodes = web_nodes
        self.web_tree = cKDTree(nodes[web_nodes])
        self.attach = {}
        self.attach_kind = {}
        struct_nodes = np.unique(mesh.tris.ravel())
        for sub in packing_report["subsystems"]:
            name = sub["name"]
            if name in mesh.mount_nodes and len(mesh.mount_nodes[name]):
                self.attach[name] = mesh.mount_nodes[name]
                self.attach_kind[name] = mesh.mount_kind[name]
                continue
            ko = self.kos[name]
            d = ko.distance(nodes[struct_nodes])
            near = struct_nodes[d <= ko.clearance + 1.5 * cfg.fea.mesh_size]
            if len(near) >= 6:
                self.attach[name] = near
                self.attach_kind[name] = "bay_walls"
            else:
                cg = np.array(sub["mass_properties"][-1]["cg"])
                _, i = self.web_tree.query(cg, k=min(12, len(web_nodes)))
                self.attach[name] = web_nodes[np.atleast_1d(i)]
                self.attach_kind[name] = "nearest_webs"
                self.warnings.append(f"{name}: no mount in the mesh, load taken by the "
                                     "nearest web nodes")
        for pm in cfg.fixed_masses:
            _, i = self.web_tree.query(np.array(pm.position), k=min(12, len(web_nodes)))
            self.attach[pm.name] = web_nodes[np.atleast_1d(i)]
            self.attach_kind[pm.name] = "nearest_webs"
        self._skin_setup(oml_meshes)

    # ---- aerodynamic pressure ---------------------------------------------------
    def _skin_setup(self, oml_meshes):
        m, cfg = self.mesh, self.cfg
        sel = np.nonzero(m.tri_kind == SKIN)[0]
        area, normal = m.tri_area_normal()
        self.skin = sel
        self.s_area = area[sel]
        cen = m.nodes[m.tris[sel, :3]].mean(axis=1)
        n = normal[sel]
        probe = 0.004
        out = voxel.points_sdf(oml_meshes, cen + probe * n, 0.02) \
            > voxel.points_sdf(oml_meshes, cen - probe * n, 0.02)
        self.s_normal = np.where(out[:, None], n, -n)       # outward
        self.s_centre = cen
        oml = cfg.oml
        y = cen[:, 1]
        if isinstance(oml, ParametricOml) and oml.wings:
            w = max(oml.wings, key=lambda w: w.planform_area)
            eta = np.abs(y - w.apex[1]) / w.semi_span
            lifting = eta <= 1.0
            chord = w.root_chord * (1 + np.clip(eta, 0, 1) * (w.taper_ratio - 1))
            x_le = w.apex[0] + eta * w.semi_span * math.tan(math.radians(w.le_sweep_deg))
            y0 = w.apex[1] if w.symmetric else w.apex[1] + 0.5 * w.semi_span
            half = w.semi_span if w.symmetric else 0.5 * w.semi_span
            self.ref_area = w.planform_area
        else:
            width = 1.5 * cfg.fea.mesh_size
            b = np.floor((y - y.min()) / width).astype(int)
            x_lo = np.full(b.max() + 1, np.inf)
            x_hi = np.full(b.max() + 1, -np.inf)
            np.minimum.at(x_lo, b, cen[:, 0])
            np.maximum.at(x_hi, b, cen[:, 0])
            x_le, chord = x_lo[b], np.maximum(x_hi[b] - x_lo[b], 1e-6)
            lifting = np.ones(len(y), bool)
            y0, half = 0.5 * (y.min() + y.max()), 0.5 * (y.max() - y.min())
            self.ref_area = float((x_hi - x_lo)[np.isfinite(x_lo)].sum() * width)
        xi = (cen[:, 0] - x_le) / chord
        lifting &= (xi >= 0) & (xi <= 1)
        p = 1 / cfg.fea.chordwise_centre - 2
        self.chordwise = np.where(lifting, (p + 1) * np.clip(1 - xi, 0, 1) ** p, 0.0)
        self.s_chord = chord
        self.s_eta = np.clip(np.abs(y - y0) / max(half, 1e-9), 0, 1)
        self.mean_chord = float(chord[lifting].mean()) if lifting.any() else 1.0

    def aero(self, case, lift: float):
        """Nodal forces of the lifting pressure field with total z-force ``lift``."""
        m = self.mesh
        F = np.zeros((len(m.nodes), 3))
        info = {"applied": False}
        if case.aero is None or lift == 0.0:
            return F, info
        a = case.aero
        ell = (4 / math.pi) * np.sqrt(np.clip(1 - self.s_eta**2, 0, 1))
        planform = self.s_chord / self.mean_chord
        span = {"elliptic": ell, "uniform": planform, "schrenk": 0.5 * (ell + planform)}[
            a.spanwise_distribution]
        dp = span * self.chordwise / self.s_chord                 # unit lifting pressure
        upper = self.s_normal[:, 2] > 0
        # suction on the upper skin, pressure on the lower: both lift
        f = np.where(upper, 0.65, -0.35)[:, None] * (dp * self.s_area)[:, None] * self.s_normal
        total = f[:, 2].sum()
        if abs(total) < 1e-12:
            self.warnings.append(f"{case.name}: no lifting skin found, aero load skipped")
            return F, info
        f *= lift / total
        tris = m.tris[self.skin]
        for k in (3, 4, 5):                                       # tri6: mid-side nodes carry it
            np.add.at(F, tris[:, k], f / 3)
        q = a.dynamic_pressure or isa_dynamic_pressure(a.mach, a.altitude)
        peak = float(np.abs(dp * lift / total).max())
        info = {"applied": True, "lift": lift, "dynamic_pressure": q,
                "lift_coefficient": lift / (q * self.ref_area) if q > 0 else None,
                "peak_pressure_difference": peak,
                "resultant": f.sum(axis=0).tolist(),
                "distribution": a.spanwise_distribution}
        if a.pressure_field is not None:
            self.warnings.append(f"{case.name}: pressure_field mapping is not implemented, "
                                 "the analytic distribution was used")
        if info["lift_coefficient"] and abs(info["lift_coefficient"]) > 1.6:
            self.warnings.append(f"{case.name}: lift coefficient "
                                 f"{info['lift_coefficient']:.2f} is beyond a plausible CLmax")
        return F, info

    # ---- inertial loads ---------------------------------------------------------
    def _state(self, fill: float) -> dict:
        for s in self.frame["cg"]["states"]:
            if abs(s["fill"] - fill) < 1e-9:
                return s
        raise KeyError(f"no mass state for fill {fill}")

    def _acceleration(self, case, r):
        n = np.asarray(case.load_factor, float)
        w = np.asarray(case.angular_velocity, float)
        al = np.asarray(case.angular_acceleration, float)
        return -n * G0 - np.cross(al, r) - np.cross(w, np.cross(w, r))

    def inertial(self, case, fill: float):
        """Nodal forces and moments from every subsystem and fixed mass."""
        m = self.mesh
        F = np.zeros((len(m.nodes), 3))
        Mn = np.zeros((len(m.nodes), 3))
        cg_all = np.array(self._state(fill)["cg"])
        table = []
        items = []
        for sub in self.packing["subsystems"]:
            mp = sub["mass_properties"]
            entry = min(mp, key=lambda e: abs(e["fill"] - fill)) if len(mp) > 1 else mp[0]
            items.append((sub["name"], entry["mass"], np.array(entry["cg"])))
        for pm in self.cfg.fixed_masses:
            items.append((pm.name, pm.mass, np.array(pm.position)))
        for name, mass, cg in items:
            if mass <= 0:
                continue
            force = mass * self._acceleration(case, cg - cg_all)
            idx = self.attach[name]
            f, rest = equivalent_forces(force, cg, m.nodes[idx])
            np.add.at(F, idx, f)
            if np.linalg.norm(rest) > 1e-9 * (np.linalg.norm(force) + 1e-30):
                np.add.at(Mn, idx, np.repeat(rest[None] / len(idx), len(idx), axis=0))
            table.append({"name": name, "mass": mass, "cg": cg.tolist(),
                          "force": force.tolist(), "attachment": self.attach_kind[name],
                          "nodes": int(len(idx))})
        return F, Mn, table

    def build(self, fc: dict):
        case, fill = fc["case"], fc["fill"]
        state = self._state(fill)
        lift = case.load_factor[2] * G0 * state["mass"] if case.aero is not None else 0.0
        Fa, aero_info = self.aero(case, lift)
        Fi, Mi, table = self.inertial(case, fill)
        n = np.asarray(case.load_factor, float)
        return {"name": fc["name"], "force": Fa + Fi, "moment": Mi,
                "gravity": (-n * G0).tolist(), "aero": aero_info, "subsystems": table,
                "mass": state["mass"], "fill": fill,
                "applied_resultant": (Fa + Fi).sum(axis=0).tolist()}
