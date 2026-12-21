"""Stage 2: conformal packaging and CG solver.

1. The OML is voxelised to a signed-distance field and offset inward by the
   skin thickness; that level set is the inner mould line (IML).
2. Rigid items are placed as boxes/cylinders.  Conformal items are level sets
   clipped by the IML (less their wall clearance), by every rigid item and by
   earlier conformal items (less the service clearance), and grown from a seed
   until they hold their volume.  Ducts with inlet/outlet grow around their
   centreline instead and are placed first.
3. A seeded differential evolution (SciPy) moves the rigid items, the conformal
   seeds and the volume split between the cells of a conformal item until the
   CG of every fill state sits inside the tolerance box with no clearance or
   containment violation.
4. The winning layout is rebuilt on a finer grid and exported: body and
   keep-out solids (STL), voxel fields (NPZ), mass/CG/inertia per state (JSON).

Everything is deterministic for a given config: fixed seeds, fixed ordering
(priority, name), no wall-clock dependence.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize

from ..geometry import voxel
from ..geometry.oml_mesh import oml_meshes
from ..geometry.voxel import VoxelGrid
from ..schemas import PipelineConfig
from ..schemas.subsystems import CryoTank, Duct, FuelTank
from .primitives import RigidShape

FORMAT = "nurbs-cad.packing"
VERSION = 1
_P_NORM = 4.0          # exponent of the conformal growth window (rounded rectangle)


# ---- mass accumulation ---------------------------------------------------------
class _Acc:
    """Mass, first and second moments about the origin."""

    def __init__(self):
        self.m = 0.0
        self.f = np.zeros(3)
        self.s = np.zeros((3, 3))

    def add_points(self, w, P):
        w = np.broadcast_to(np.asarray(w, float), (len(P),))
        self.m += float(w.sum())
        self.f += w @ P
        self.s += (P * w[:, None]).T @ P

    def add_voxels(self, grid: VoxelGrid, w: np.ndarray, second: bool = True):
        x, y, z = grid.axis(0), grid.axis(1), grid.axis(2)
        wx, wy, wz = w.sum((1, 2)), w.sum((0, 2)), w.sum((0, 1))
        self.m += float(wx.sum())
        self.f += np.array([wx @ x, wy @ y, wz @ z])
        if second:
            sxy = x @ w.sum(2) @ y
            sxz = x @ w.sum(1) @ z
            syz = y @ w.sum(0) @ z
            self.s += np.array([[wx @ x**2, sxy, sxz], [sxy, wy @ y**2, syz],
                                [sxz, syz, wz @ z**2]])

    def add(self, other: "_Acc"):
        self.m += other.m
        self.f += other.f
        self.s += other.s

    @property
    def cg(self) -> np.ndarray:
        return self.f / self.m if self.m > 0 else np.zeros(3)

    def inertia_cg(self) -> np.ndarray:
        """Inertia tensor about the CG, body axes (products carry the minus sign)."""
        if self.m <= 0:
            return np.zeros((3, 3))
        c = self.cg
        s = self.s - self.m * np.outer(c, c)
        return np.trace(s) * np.eye(3) - s

    def to_dict(self) -> dict:
        return {"mass": self.m, "cg": self.cg.tolist(), "inertia_cg": self.inertia_cg().tolist()}


# ---- layout ---------------------------------------------------------------------
@dataclass
class _Body:
    item: object
    kind: str                         # "rigid" | "conformal"
    centre: np.ndarray | None = None  # rigid
    shape: RigidShape | None = None   # rigid, bare envelope
    psi: np.ndarray | None = None     # conformal level set
    occ: np.ndarray | None = None     # conformal occupancy
    volume: float = 0.0
    target: float = 0.0
    cells: list = field(default_factory=list)
    dist: np.ndarray | None = None    # distance-like field, filled on demand


def _is_tank(item) -> bool:
    return isinstance(item, (FuelTank, CryoTank))


def _extra_wall(item) -> float:
    return item.insulation_thickness if isinstance(item, CryoTank) else 0.0


def _is_path_duct(item) -> bool:
    return isinstance(item, Duct) and item.path is not None and item.fit == "conformal"


def _segment_distance(X, Y, Z, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L2 = float(ab @ ab)
    dx, dy, dz = X - a[0], Y - a[1], Z - a[2]
    t = np.clip((dx * ab[0] + dy * ab[1] + dz * ab[2]) / L2, 0, 1) if L2 > 0 else 0.0
    return np.sqrt((dx - t * ab[0])**2 + (dy - t * ab[1])**2 + (dz - t * ab[2])**2)


class PackingModel:
    """Everything needed to build and score a layout on one voxel grid."""

    def __init__(self, cfg: PipelineConfig, grid: VoxelGrid, phi_oml: np.ndarray):
        self.cfg, self.grid = cfg, grid
        self.X, self.Y, self.Z = grid.coords()
        self.dV = grid.cell_volume
        self.phi_oml = phi_oml
        self.phi_in = phi_oml + cfg.grid.skin_thickness
        self.width = voxel.interface_width(grid, phi_oml)
        self.occ_in = voxel.occupancy(self.phi_in, self.width)
        inside = np.nonzero(self.phi_in < 0)
        if len(inside[0]) == 0:
            raise ValueError("the OML leaves no interior after the skin offset; "
                             "check units and skin_thickness")
        self.lo = np.array([grid.axis(a)[inside[a].min()] for a in range(3)])
        self.hi = np.array([grid.axis(a)[inside[a].max()] for a in range(3)])
        self.L = 0.02 * float(np.linalg.norm(self.hi - self.lo))

        items = cfg.ordered_subsystems()
        self.rigid = [s for s in items if s.is_rigid]
        self.ducts = [s for s in items if _is_path_duct(s)]
        self.free = [s for s in items if not s.is_rigid and not _is_path_duct(s)]
        self.shapes = {s.name: RigidShape(s.envelope) for s in self.rigid}
        self.surf = {s.name: self.shapes[s.name].grown(_extra_wall(s)).surface_points()
                     for s in self.rigid}
        self.vol_pts = {s.name: self.shapes[s.name].volume_points() for s in self.rigid}

        tank_fills = sorted({f for s in items if _is_tank(s) for f in s.fill_fractions})
        self.fills = tank_fills or [1.0]
        self.report_fills = sorted(set(self.fills) | {c.fuel_fraction for c in cfg.load_cases})

        self.structure = self._structure_estimate()
        self.fixed = _Acc()
        for pm in cfg.fixed_masses:
            self.fixed.add_points(pm.mass, np.array([pm.position]))
        self.anchored = self._place_ducts()
        self._build_variables()

    # ---- constant parts -------------------------------------------------------
    def _structure_estimate(self) -> dict | None:
        cfg, g = self.cfg, self.grid
        if not cfg.packaging.include_structure_estimate:
            return None
        rho = cfg.material.density
        skin = (voxel.occupancy(self.phi_oml, self.width) - self.occ_in) * (rho * self.dV)
        frac = np.zeros(g.shape)
        sg = cfg.grid
        for a in range(3):
            t = sg.thickness("xyz"[a])
            ax = g.axis(a)
            st = np.array(sg.stations("xyz"[a], self.lo[a], self.hi[a]))
            if len(st) == 0:
                continue
            h = g.spacing[a]
            f1 = np.maximum(0.0, 1 - np.abs(ax[:, None] - st[None, :]) / h).sum(1) * t / h
            shape = [1, 1, 1]
            shape[a] = -1
            frac = frac + f1.reshape(shape)
        keep = 1.0 - cfg.manufacturing.target_mass_reduction
        webs = self.occ_in * np.minimum(frac, 1.0) * (rho * keep * self.dV)
        a_skin, a_web = _Acc(), _Acc()
        a_skin.add_voxels(g, skin)
        a_web.add_voxels(g, webs)
        total = _Acc()
        total.add(a_skin)
        total.add(a_web)
        return {"acc": total, "skin": a_skin, "webs": a_web}

    def _wall_psi(self, item) -> np.ndarray:
        return self.phi_in + item.min_wall_clearance + _extra_wall(item)

    def _grow(self, avail: np.ndarray, g: np.ndarray, target: float, w: float):
        """Level r so that the part of ``avail`` with g <= r holds ``target`` m^3."""
        idx = np.nonzero(avail > 0)
        a, gg = avail[idx], g[idx]
        if a.size == 0:
            return 0.0, 0.0
        def vol(r):
            return float((a * np.clip(0.5 - (gg - r) / w, 0, 1)).sum()) * self.dV
        lo, hi = float(gg.min()) - w, float(gg.max()) + w
        v_hi = vol(hi)
        if v_hi <= target:
            return hi, v_hi
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            if vol(mid) < target:
                lo = mid
            else:
                hi = mid
        return hi, vol(hi)

    def _dist(self, body: _Body) -> np.ndarray:
        if body.dist is None:
            body.dist = voxel.outside_distance(self.grid, body.psi)
        return body.dist

    def _place_ducts(self) -> list[_Body]:
        bodies: list[_Body] = []
        w = self.grid.h
        for item in self.ducts:
            psi_a = self._wall_psi(item)
            for b in bodies:
                clr = max(item.min_service_clearance, b.item.min_service_clearance)
                psi_a = np.maximum(psi_a, clr - self._dist(b))
            path = item.path
            g = None
            for p0, p1 in zip(path[:-1], path[1:]):
                d = _segment_distance(self.X, self.Y, self.Z, p0, p1)
                g = d if g is None else np.minimum(g, d)
            avail = voxel.occupancy(psi_a, self.width)
            r, vol = self._grow(avail, g, item.target_volume, w)
            psi = np.maximum(psi_a, g - r)
            occ = avail * np.clip(0.5 - (g - r) / w, 0, 1)
            length = sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))
            bodies.append(_Body(item, "conformal", psi=psi, occ=occ, volume=vol,
                                target=item.target_volume,
                                cells=[{"path": [list(p) for p in path], "radius": r,
                                        "length": length, "volume": vol}]))
        return bodies

    # ---- variables ------------------------------------------------------------
    def _build_variables(self):
        """Each variable is scaled to [0, 1]; ``self.vars`` holds (label, lo, hi, guess)."""
        cfg = self.cfg
        cg = np.asarray(cfg.cg.cg_target)
        v = []
        for s in self.rigid:
            if s.position is not None:
                continue
            half = self.shapes[s.name].half
            guess = np.array(getattr(s, "anchor", None) or cg, float)
            for a in range(3):
                lo, hi = self.lo[a] + half[a], self.hi[a] - half[a]
                if hi <= lo:
                    lo = hi = 0.5 * (self.lo[a] + self.hi[a])
                v.append((f"{s.name}.{'xyz'[a]}", lo, hi, float(np.clip(guess[a], lo, hi))))
        span_x = self.hi[0] - self.lo[0]
        for s in self.free:
            for k in range(s.cells):
                if k == 0 and s.position is not None:
                    continue
                gx = cg[0] + (k - 0.5 * (s.cells - 1)) * 0.25 * span_x
                v.append((f"{s.name}.cell{k}.x", self.lo[0], self.hi[0],
                          float(np.clip(gx, self.lo[0], self.hi[0]))))
                ylo = 0.0 if s.mirror_y else self.lo[1]
                v.append((f"{s.name}.cell{k}.y", ylo, self.hi[1],
                          float(np.clip(cg[1], ylo, self.hi[1]))))
            if s.cells > 1:
                for k in range(s.cells):
                    v.append((f"{s.name}.cell{k}.share", 0.1, 1.0, 0.55))
            if s.max_expansion > 1:
                v.append((f"{s.name}.volume_scale", 1.0, s.max_expansion, 1.0))
        self.vars = v

    @property
    def n_vars(self) -> int:
        return len(self.vars)

    def x0(self) -> np.ndarray:
        return np.array([(g - lo) / (hi - lo) if hi > lo else 0.5 for _, lo, hi, g in self.vars])

    def decode(self, x) -> dict:
        return {label: float(lo + (hi - lo) * min(max(float(xi), 0.0), 1.0))
                for (label, lo, hi, _), xi in zip(self.vars, x)}

    # ---- layout ---------------------------------------------------------------
    def build(self, p: dict) -> list[_Body]:
        bodies: list[_Body] = list(self.anchored)
        rigid: list[_Body] = []
        for s in self.rigid:
            c = np.array(s.position if s.position is not None
                         else [p[f"{s.name}.{a}"] for a in "xyz"], float)
            rigid.append(_Body(s, "rigid", centre=c, shape=self.shapes[s.name],
                               volume=s.envelope.volume, target=s.target_volume))
        bodies += rigid
        rigid_sdf = {}
        if self.free:
            for b in rigid:
                rigid_sdf[b.item.name] = b.shape.grown(_extra_wall(b.item)).sdf(
                    self.X, self.Y, self.Z, b.centre)
        hxy = math.sqrt(self.grid.spacing[0] * self.grid.spacing[1])
        placed: list[_Body] = list(self.anchored)
        for s in self.free:
            psi_a = self._wall_psi(s)
            for b in placed:
                clr = max(s.min_service_clearance, b.item.min_service_clearance)
                psi_a = np.maximum(psi_a, clr - self._dist(b))
            for b in rigid:
                clr = max(s.min_service_clearance, b.item.min_service_clearance)
                psi_a = np.maximum(psi_a, clr - rigid_sdf[b.item.name])
            avail = voxel.occupancy(psi_a, self.width)
            shares = np.array([p[f"{s.name}.cell{k}.share"] for k in range(s.cells)]) \
                if s.cells > 1 else np.ones(1)
            shares = shares / shares.sum()
            total = s.target_volume * p.get(f"{s.name}.volume_scale", 1.0)
            ax, ay = math.sqrt(s.aspect), 1 / math.sqrt(s.aspect)
            taken = np.zeros(self.grid.shape)
            psi = None
            cells = []
            for k in range(s.cells):
                if k == 0 and s.position is not None:
                    cx, cy = s.position[0], s.position[1]
                else:
                    cx, cy = p[f"{s.name}.cell{k}.x"], p[f"{s.name}.cell{k}.y"]
                gx = (np.abs(self.X - cx) / ax) ** _P_NORM
                g = (gx + (np.abs(self.Y - cy) / ay) ** _P_NORM) ** (1 / _P_NORM)
                if s.mirror_y:
                    g = np.minimum(g, (gx + (np.abs(self.Y + cy) / ay) ** _P_NORM)
                                   ** (1 / _P_NORM))
                g = np.broadcast_to(g, self.grid.shape)
                free_now = avail * (1 - taken)
                r, vol = self._grow(free_now, g, total * shares[k], hxy)
                occ_k = free_now * np.clip(0.5 - (g - r) / hxy, 0, 1)
                psi_k = np.maximum(psi_a, g - r)
                if psi is not None:
                    psi_k = np.maximum(psi_k, -psi)
                taken = taken + occ_k
                psi = psi_k if psi is None else np.minimum(psi, psi_k)
                cells.append({"seed": [cx, cy], "share": float(shares[k]), "level": r,
                              "volume": vol, "psi": psi_k})
            body = _Body(s, "conformal", psi=psi, occ=taken,
                         volume=float(taken.sum()) * self.dV, target=total, cells=cells)
            placed.append(body)
            bodies.append(body)
        return bodies

    # ---- mass properties ------------------------------------------------------
    def _content_weights(self, body: _Body, q: float):
        """Voxel weights of the fluid at fill q (settled along -z in level flight)."""
        if q >= 1 - 1e-12:
            return body.occ
        hz = self.grid.spacing[2]
        idx = np.nonzero(body.occ > 0)
        o = body.occ[idx]
        z = np.broadcast_to(self.Z, self.grid.shape)[idx]
        target = q * float(o.sum())
        lo, hi = float(z.min()) - hz, float(z.max()) + hz
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if float((o * np.clip(0.5 - (z - mid) / hz, 0, 1)).sum()) < target:
                lo = mid
            else:
                hi = mid
        w = np.zeros(self.grid.shape)
        w[idx] = o * np.clip(0.5 - (z - hi) / hz, 0, 1)
        return w

    def body_mass(self, body: _Body, fill: float, second: bool = False) -> _Acc:
        s, acc = body.item, _Acc()
        tank = _is_tank(s)
        solid = s.dry_mass + (0.0 if tank else s.density * body.volume)
        q = fill * (1 - s.ullage_fraction) if tank else 0.0
        fluid = s.density * body.volume * q if tank else 0.0
        if body.kind == "rigid":
            P = self.vol_pts[s.name] + body.centre
            n = len(P)
            if solid > 0:
                acc.add_points(solid / n, P)
            if fluid > 0:
                w = np.clip(q * n - np.arange(n), 0, 1)
                acc.add_points(fluid * w / w.sum(), P)
        else:
            tot = float(body.occ.sum())
            if tot <= 0:
                return acc
            if solid > 0:
                acc.add_voxels(self.grid, body.occ * (solid / tot), second)
            if fluid > 0:
                w = self._content_weights(body, q)
                acc.add_voxels(self.grid, w * (fluid / float(w.sum())), second)
        return acc

    def state(self, bodies: list[_Body], fill: float, second: bool = False) -> _Acc:
        acc = _Acc()
        for b in bodies:
            acc.add(self.body_mass(b, fill, second))
        acc.add(self.fixed)
        if self.structure is not None:
            acc.add(self.structure["acc"])
        return acc

    # ---- constraints and objective --------------------------------------------
    def violations(self, bodies: list[_Body]) -> dict:
        """Positive entries are violations in metres (volume shortfall as a fraction)."""
        out = {}
        rigid = [b for b in bodies if b.kind == "rigid"]
        pts = {b.item.name: self.surf[b.item.name] + b.centre for b in rigid}
        for b in rigid:
            s = b.item
            P = pts[s.name]
            out[f"contain:{s.name}"] = float(
                (self.grid.sample(self.phi_in, P) + s.min_wall_clearance).max())
            for d in self.anchored:
                clr = max(s.min_service_clearance, d.item.min_service_clearance)
                out[f"gap:{d.item.name}|{s.name}"] = clr - float(
                    self.grid.sample(self._dist(d), P).min())
            anchor = getattr(s, "anchor", None)
            if anchor is not None and s.max_anchor_distance is not None:
                out[f"anchor:{s.name}"] = math.dist(b.centre, anchor) - s.max_anchor_distance
        for i, a in enumerate(rigid):
            for b in rigid[i + 1:]:
                clr = max(a.item.min_service_clearance, b.item.min_service_clearance)
                sa = a.shape.grown(_extra_wall(a.item))
                sb = b.shape.grown(_extra_wall(b.item))
                gap = min(float(sb.sdf_points(pts[a.item.name], b.centre).min()),
                          float(sa.sdf_points(pts[b.item.name], a.centre).min()))
                out[f"gap:{a.item.name}|{b.item.name}"] = clr - gap
        for b in bodies:
            if b.kind == "conformal":
                out[f"volume:{b.item.name}"] = (b.target - b.volume) / b.target - 1e-3
        return out

    def score(self, bodies: list[_Body]) -> dict:
        cfg = self.cfg
        tol = np.asarray(cfg.cg.tolerance)
        target = np.asarray(cfg.cg.cg_target)
        viol = self.violations(bodies)
        pen = 0.0
        for key, v in viol.items():
            if v > 0:
                pen += (v * 10) ** 2 if key.startswith("volume:") else (v / self.L) ** 2
        hinge = centre = 0.0
        worst = 0.0
        for f in self.fills:
            e = np.abs(self.state(bodies, f, second=False).cg - target) / tol
            hinge += float((np.maximum(e - cfg.packaging.cg_margin, 0) ** 2).sum())
            centre += float((e ** 2).sum())
            worst = max(worst, float(e.max()))
        return {"objective": 1e3 * pen + hinge + 1e-3 * centre, "penalty": pen,
                "cg_worst": worst, "feasible": pen == 0.0 and hinge == 0.0,
                "violations": viol}

    def objective(self, x) -> float:
        return self.score(self.build(self.decode(x)))["objective"]


# ---- solver -------------------------------------------------------------------
def _solve(model: PackingModel, seed: int, budget: int) -> tuple[np.ndarray, dict]:
    n = model.n_vars
    if n == 0:
        return np.zeros(0), {"evaluations": 1, "method": "none"}
    best = {"x": None, "f": math.inf, "feasible": False, "n": 0}

    class _Done(Exception):
        pass

    def fun(x):
        if best["n"] >= budget:
            raise _Done
        sc = model.score(model.build(model.decode(x)))
        best["n"] += 1
        if sc["objective"] < best["f"]:
            best.update(x=np.array(x, float), f=sc["objective"], feasible=sc["feasible"])
        return sc["objective"]

    method = "differential_evolution"
    try:
        fun(model.x0())
        if not best["feasible"]:
            pop = max(4, min(10, 60 // n))
            optimize.differential_evolution(
                fun, [(0.0, 1.0)] * n, seed=seed, popsize=pop, init="sobol", x0=model.x0(),
                maxiter=max(1, budget // (pop * n)), tol=0.0, atol=0.0, polish=False,
                mutation=(0.4, 0.9), recombination=0.8, updating="immediate",
                callback=lambda xk, convergence=None: best["feasible"])
        if not best["feasible"] and best["n"] < budget:
            method += "+nelder_mead"
            optimize.minimize(fun, best["x"], method="Nelder-Mead", bounds=[(0, 1)] * n,
                              options={"maxfev": budget - best["n"], "xatol": 1e-4,
                                       "fatol": 1e-9})
    except _Done:
        pass
    return best["x"], {"evaluations": best["n"], "method": method}


# ---- result -------------------------------------------------------------------
@dataclass
class PackingResult:
    report: dict
    grid: VoxelGrid
    phi_inner: np.ndarray
    labels: np.ndarray            # 0 free, i+1 = body i (order of report["subsystems"])
    keepout: np.ndarray           # same, bodies grown by their wall clearance
    names: list[str]
    meshes: dict                  # name -> {"body": (V, F), "keepout": (V, F)}
    psi: dict = field(default_factory=dict)   # conformal name -> body level set (float32)
    files: dict = field(default_factory=dict)

    @classmethod
    def load(cls, directory: str | Path) -> "PackingResult":
        """Read a stage-2 export back (meshes are not reloaded)."""
        d = Path(directory)
        report = json.loads((d / "packing_result.json").read_text())
        f = np.load(d / "packing_fields.npz")
        grid = VoxelGrid(tuple(f["origin"].tolist()), tuple(f["spacing"].tolist()),
                         tuple(f["labels"].shape))
        psi = {k[5:]: f[k] for k in f.files if k.startswith("psi__")}
        return cls(report, grid, f["phi_inner"], f["labels"], f["keepout"],
                   [str(n) for n in f["names"]], {}, psi, {"dir": str(d)})

    @property
    def converged(self) -> bool:
        return self.report["converged"]


def _checks(model: PackingModel, bodies: list[_Body]) -> dict:
    g = model.grid
    res = 0.75 * max(g.spacing)       # voxel-limited checks (conformal against conformal)
    fine = 0.1 * min(g.spacing)       # checks against exact geometry
    viol = model.violations(bodies)
    pairs, contain, other = {}, [], []
    conf = [b for b in bodies if b.kind == "conformal"]
    rigid = [b for b in bodies if b.kind == "rigid"]
    for key, v in viol.items():
        kind, _, rest = key.partition(":")
        if kind == "gap":
            a, b = rest.split("|")
            req = max(model.cfg.subsystem(a).min_service_clearance,
                      model.cfg.subsystem(b).min_service_clearance)
            pairs[(a, b)] = {"a": a, "b": b, "required": req, "gap": req - v,
                             "ok": v <= (res if model.cfg.subsystem(b).fit == "conformal"
                                         else fine)}
        elif kind == "contain":
            s = model.cfg.subsystem(rest)
            req = s.min_wall_clearance + _extra_wall(s)
            contain.append({"name": rest, "required": req, "wall_gap": req - v,
                            "ok": v <= fine})
        elif kind == "anchor":
            other.append({"name": rest, "check": "anchor_distance", "excess": max(v, 0.0),
                          "ok": v <= 1e-9})
        else:
            b = next(b for b in conf if b.item.name == rest)
            other.append({"name": rest, "check": "volume", "target": b.target,
                          "achieved": b.volume, "ok": v <= 0.01})
    for i, a in enumerate(conf):
        body = a.psi < 0
        req_wall = a.item.min_wall_clearance + _extra_wall(a.item)
        if body.any():
            gap = float(-model.phi_in[body].max())
            contain.append({"name": a.item.name, "required": req_wall, "wall_gap": gap,
                            "ok": gap >= req_wall - fine})
        for b in conf[i + 1:] + rigid:
            req = max(a.item.min_service_clearance, b.item.min_service_clearance)
            key = (a.item.name, b.item.name)
            if not body.any() or key in pairs:
                continue
            if b.kind == "conformal":
                gap = float(model._dist(b)[body].min())
                ok = gap >= req - res
            else:
                gap = float(b.shape.grown(_extra_wall(b.item)).sdf(
                    model.X, model.Y, model.Z, b.centre)[body].min())
                ok = gap >= req - fine
            pairs[key] = {"a": key[0], "b": key[1], "required": req, "gap": gap, "ok": ok}
    for d in model.ducts:
        b = next(b for b in conf if b.item.name == d.name)
        if d.min_diameter is not None:
            dia = 2 * b.cells[0]["radius"]
            other.append({"name": d.name, "check": "min_diameter", "required": d.min_diameter,
                          "achieved": dia, "ok": dia >= d.min_diameter})
    clear = list(pairs.values())
    return {"resolution": res, "clearances": clear, "containment": contain, "other": other,
            "ok": all(c["ok"] for c in clear + contain + other)}


def _report(model: PackingModel, bodies: list[_Body], params: dict, info: dict) -> dict:
    cfg = model.cfg
    target, tol = np.asarray(cfg.cg.cg_target), np.asarray(cfg.cg.tolerance)
    states = []
    for f in model.report_fills:
        acc = model.state(bodies, f, second=True)
        err = acc.cg - target
        states.append({"fill": f, "constrained": f in model.fills, **acc.to_dict(),
                       "cg_error": err.tolist(),
                       "within_tolerance": bool((np.abs(err) <= tol).all())})
    subs = []
    for b in bodies:
        s = b.item
        d = {"name": s.name, "kind": s.kind, "fit": s.fit, "priority": s.priority,
             "target_volume": b.target, "volume": b.volume,
             "wall_clearance": s.min_wall_clearance + _extra_wall(s),
             "service_clearance": s.min_service_clearance}
        if b.kind == "rigid":
            d["position"] = b.centre.tolist()
            d["envelope"] = s.envelope.model_dump(mode="json")
        else:
            d["cells"] = [{k: v for k, v in c.items() if k != "psi"} for c in b.cells]
        d["mass_properties"] = [{"fill": f, **model.body_mass(b, f, True).to_dict()}
                                for f in (model.report_fills if _is_tank(s) else [1.0])]
        subs.append(d)
    checks = _checks(model, bodies)
    cg_ok = all(st["within_tolerance"] for st in states if st["constrained"])
    rep = {
        "format": FORMAT, "version": VERSION, "name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "units": "SI", "frame": "x aft, y starboard, z up",
        "converged": bool(cg_ok and checks["ok"]),
        "cg_target": target.tolist(), "cg_tolerance": tol.tolist(),
        "solver": info, "variables": params, "grid": model.grid.to_dict(),
        "states": states, "subsystems": subs,
        "fixed_masses": [m.model_dump(mode="json") for m in cfg.fixed_masses],
        "structure_estimate": None, "checks": checks,
    }
    if model.structure is not None:
        st = model.structure
        rep["structure_estimate"] = {
            "note": "skin plus rib/spar webs scaled by (1 - target_mass_reduction); "
                    "replaced by the real structure in later stages",
            **st["acc"].to_dict(), "skin_mass": st["skin"].m, "web_mass": st["webs"].m,
            "skin": st["skin"].to_dict(), "webs": st["webs"].to_dict()}
    return rep


def _body_mesh(model: PackingModel, b: _Body, grow: float):
    if b.kind == "rigid":
        V, F = b.shape.grown(grow).mesh()
        return V + b.centre, F
    # the keep-out grows by the wall clearance and stops at the inner mould line
    psi = b.psi if grow == 0 else np.maximum(b.psi - grow, model.phi_in)
    return voxel.isosurface(model.grid, psi)


def pack(cfg: PipelineConfig, base_dir: str | Path | None = None,
         out_dir: str | Path | None = None) -> PackingResult:
    """Run stage 2. Writes the export files when ``out_dir`` is given."""
    ps = cfg.packaging
    meshes = oml_meshes(cfg.oml, base_dir)
    lo, hi = voxel.mesh_bounds(meshes)
    items = cfg.subsystems
    band = (cfg.grid.skin_thickness + max(s.min_wall_clearance + _extra_wall(s) for s in items)
            + max(s.min_service_clearance for s in items))

    def model_at(n_voxels: int) -> PackingModel:
        grid = voxel.make_grid(lo, hi, n_voxels, ps.z_refinement)
        phi = voxel.union_sdf(grid, meshes, band + 4 * max(grid.spacing))
        return PackingModel(cfg, grid, phi)

    coarse = model_at(ps.solve_voxels)
    x, info = _solve(coarse, cfg.seed, ps.max_evaluations)
    info["solve_grid"] = coarse.grid.to_dict()
    info["solve_feasible"] = bool(coarse.score(coarse.build(coarse.decode(x)))["feasible"])

    fine = model_at(ps.export_voxels) if ps.export_voxels > ps.solve_voxels else coarse
    sc = fine.score(fine.build(fine.decode(x)))
    info["refined"] = False
    if fine is not coarse and info["solve_feasible"] and not sc["feasible"] and fine.n_vars:
        # the finer grid moved a CG or a gap over its limit: short local repair
        res = optimize.minimize(fine.objective, x, method="Nelder-Mead",
                                bounds=[(0, 1)] * fine.n_vars,
                                options={"maxfev": 60, "xatol": 1e-4, "fatol": 1e-9})
        if res.fun < sc["objective"]:
            x = res.x
        info["refined"] = True
        info["evaluations"] += int(res.nfev)
    params = fine.decode(x)
    bodies = fine.build(params)
    info["objective"] = fine.score(bodies)["objective"]
    report = _report(fine, bodies, params, info)

    names = [b.item.name for b in bodies]
    labels = np.zeros(fine.grid.shape, np.uint8)
    keepout = np.zeros(fine.grid.shape, np.uint8)
    out_meshes = {}
    for i, b in enumerate(bodies):
        wall = b.item.min_wall_clearance + _extra_wall(b.item)
        if b.kind == "rigid":
            sdf = b.shape.sdf(fine.X, fine.Y, fine.Z, b.centre)
            labels[sdf <= 0] = i + 1
            keepout[(sdf <= wall) & (keepout == 0)] = i + 1
        else:
            labels[b.occ > 0.5] = i + 1
            keepout[(b.psi <= wall) & (fine.phi_in <= 0) & (keepout == 0)] = i + 1
        out_meshes[b.item.name] = {"body": _body_mesh(fine, b, 0.0),
                                   "keepout": _body_mesh(fine, b, wall)}
    psi = {b.item.name: np.clip(b.psi, -0.3, 0.3).astype(np.float32)
           for b in bodies if b.kind == "conformal"}
    result = PackingResult(report, fine.grid, fine.phi_in.astype(np.float32), labels, keepout,
                           names, out_meshes, psi)
    if out_dir is not None:
        export(result, out_dir, fine)
    return result


def export(result: PackingResult, out_dir: str | Path, model: PackingModel | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    iml = voxel.isosurface(result.grid, result.phi_inner.astype(float))
    if iml is not None:
        voxel.write_stl(out / "inner_mould_line.stl", *iml, name="inner_mould_line")
        files["inner_mould_line"] = "inner_mould_line.stl"
    for sub in result.report["subsystems"]:
        name = sub["name"]
        sub["files"] = {}
        for key, suffix in (("body", ""), ("keepout", "_keepout")):
            m = result.meshes[name][key]
            if m is None:
                continue
            fn = f"{name}{suffix}.stl"
            voxel.write_stl(out / fn, *m, name=f"{name}{suffix}")
            sub["files"][key] = fn
    np.savez_compressed(
        out / "packing_fields.npz", origin=np.array(result.grid.origin),
        spacing=np.array(result.grid.spacing), phi_inner=result.phi_inner,
        labels=result.labels, keepout=result.keepout, names=np.array(result.names),
        **{f"psi__{k}": v for k, v in result.psi.items()})
    files["fields"] = "packing_fields.npz"
    try:
        _preview(result, out / "packing_preview.png")
        files["preview"] = "packing_preview.png"
    except ImportError:
        pass
    result.report["files"] = files
    (out / "packing_result.json").write_text(json.dumps(result.report, indent=2) + "\n")
    result.files = {"dir": str(out), **files, "report": "packing_result.json"}


def _preview(result: PackingResult, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    g, rep = result.grid, result.report
    x, y, z = g.axis(0), g.axis(1), g.axis(2)
    inside = result.phi_inner <= 0
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), height_ratios=[3, 1.3])
    views = ((axes[0], 2, x, y, "x aft [m]", "y starboard [m]", (0, 1)),
             (axes[1], 1, x, z, "x aft [m]", "z up [m]", (0, 2)))
    for ax, drop, u, v, lu, lv, comp in views:
        ax.contourf(u, v, inside.any(axis=drop).T.astype(float), levels=[0.5, 1.5],
                    colors=["#e8e8e8"])
        for i, name in enumerate(result.names):
            m = (result.labels == i + 1).any(axis=drop).T.astype(float)
            if m.any():
                ax.contourf(u, v, m, levels=[0.5, 1.5], colors=[cmap(i % 10)], alpha=0.6)
                ax.plot([], [], color=cmap(i % 10), lw=6, alpha=0.6, label=name)
        t, tol = rep["cg_target"], rep["cg_tolerance"]
        ax.add_patch(Rectangle((t[comp[0]] - tol[comp[0]], t[comp[1]] - tol[comp[1]]),
                               2 * tol[comp[0]], 2 * tol[comp[1]], fill=False, ec="k", lw=1))
        for st in rep["states"]:
            if st["constrained"]:
                ax.plot(st["cg"][comp[0]], st["cg"][comp[1]], "x", ms=8, mew=2,
                        color="k" if st["within_tolerance"] else "r")
        ax.set_aspect("equal")
        ax.set_xlabel(lu)
        ax.set_ylabel(lv)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    axes[0].set_title(f"{rep['name']}: packing (box = CG tolerance, x = CG per fill state)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Conformal packaging and CG solver (stage 2)")
    ap.add_argument("config")
    ap.add_argument("--out", default="packing_out")
    a = ap.parse_args(argv)
    cfg = PipelineConfig.from_file(a.config)
    res = pack(cfg, base_dir=Path(a.config).parent, out_dir=a.out)
    rep = res.report
    print(f"{'converged' if rep['converged'] else 'NOT converged'} after "
          f"{rep['solver']['evaluations']} evaluations; output in {a.out}")
    for st in rep["states"]:
        tag = "ok " if st["within_tolerance"] else "OUT"
        print(f"  fill {st['fill']:.2f}  mass {st['mass']:9.2f} kg  cg "
              f"[{st['cg'][0]:.4f}, {st['cg'][1]:.4f}, {st['cg'][2]:.4f}]  {tag}"
              f"{'' if st['constrained'] else '  (reported only)'}")
    return 0 if rep["converged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
