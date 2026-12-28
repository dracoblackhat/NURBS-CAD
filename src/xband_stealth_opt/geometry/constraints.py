"""Geometric measures and constraints on the exact NURBS skin (all differentiable).

* enclosed volume (divergence theorem on the NURBS quadrature)
* overall length, span and height (the true-to-scale locks)
* keep-in volumes: signed distance from the skin to internal components
* planform alignment of the sharp edges
* how far the skin has moved from the original (move budget, deviation map)
* symmetry

Everything takes the packed control points ``x`` (N, 3) in model coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import _config
from ..cad.edges import build_edges, edge_frames
from ..cad.evaluate import control_layout, eval_grid
from ..cad.nurbs import pack_control_points
from .frame import BodyFrame, detect_frame

__all__ = [
    "KeepInBox", "KeepInSphere", "KeepInCylinder", "KeepInCapsule", "SurfaceSampler", "GeometryModel",
    "keep_in_from_config", "soft_min", "soft_max",
]


def _safe_norm(v):
    return jnp.sqrt(jnp.sum(v * v, -1) + 1e-300)


def soft_min(d, rho):
    """Smooth minimum, never above the true minimum (conservative for d >= 0 constraints)."""
    return -jax.scipy.special.logsumexp(-rho * d) / rho


def soft_max(d, rho):
    return jax.scipy.special.logsumexp(rho * d) / rho


@jax.jit
def _winding(p, q, a):
    """Winding number of the points ``p`` (K, 3) about a closed surface sampled
    at ``q`` (M, 3) with area vectors ``a`` = n dS / (4 pi): about 1 inside, 0 outside."""

    def one(pk):
        d = q - pk
        return jnp.sum(jnp.sum(d * a, -1) / (jnp.sum(d * d, -1) ** 1.5 + 1e-300))

    return jax.lax.map(one, p, batch_size=64)


# --------------------------------------------------------------------------
# keep-in volumes (signed distance: negative inside the component)
# --------------------------------------------------------------------------


@dataclass
class KeepInSphere:
    center: Sequence[float]
    radius: float
    name: str = "sphere"
    clearance: float = 0.0

    def sdf(self, r):
        return _safe_norm(r - jnp.asarray(self.center, float)) - self.radius


@dataclass
class KeepInBox:
    """Box; ``rotation`` (3x3) columns are the box axes in model coordinates."""

    center: Sequence[float]
    half_size: Sequence[float]
    rotation: Optional[np.ndarray] = None
    name: str = "box"
    clearance: float = 0.0

    def sdf(self, r):
        R = jnp.eye(3) if self.rotation is None else jnp.asarray(self.rotation, float)
        q = jnp.abs((r - jnp.asarray(self.center, float)) @ R) - jnp.asarray(self.half_size, float)
        return _safe_norm(jnp.maximum(q, 0.0)) + jnp.minimum(jnp.max(q, axis=-1), 0.0)


@dataclass
class KeepInCylinder:
    p0: Sequence[float]
    p1: Sequence[float]
    radius: float
    name: str = "cylinder"
    clearance: float = 0.0

    def sdf(self, r):
        a, b = jnp.asarray(self.p0, float), jnp.asarray(self.p1, float)
        ax = b - a
        h = jnp.linalg.norm(ax)
        ax = ax / h
        t = (r - a) @ ax
        radial = _safe_norm(r - a - t[..., None] * ax) - self.radius
        axial = jnp.abs(t - 0.5 * h) - 0.5 * h
        q = jnp.stack([radial, axial], -1)
        return _safe_norm(jnp.maximum(q, 0.0)) + jnp.minimum(jnp.max(q, -1), 0.0)


@dataclass
class KeepInCapsule:
    p0: Sequence[float]
    p1: Sequence[float]
    radius: float
    name: str = "capsule"
    clearance: float = 0.0

    def sdf(self, r):
        a, b = jnp.asarray(self.p0, float), jnp.asarray(self.p1, float)
        ab = b - a
        t = jnp.clip(((r - a) @ ab) / jnp.sum(ab * ab), 0.0, 1.0)
        return _safe_norm(r - a - t[..., None] * ab) - self.radius


def keep_in_from_config(items) -> list:
    """:class:`..schemas.KeepInBox` entries to keep-in objects."""
    return [KeepInBox(k.center, k.half_size, name=k.name, clearance=k.clearance) for k in items]


# --------------------------------------------------------------------------
# coarse quadrature of the skin
# --------------------------------------------------------------------------


class SurfaceSampler:
    """Gauss points on every patch at a coarse spacing (model units), for
    geometric integrals. ``points(x)`` returns positions (M, 3), outward unit
    normals and area weights dS (0 on padding and trimmed-away nodes)."""

    def __init__(self, model, spacing: float, order: int = 3, tile: int = 12):
        from ..em.quadrature import build_tiles

        self.tiles = build_tiles(model, length_scale=1.0, spacing=float(spacing), order=order, tile=tile)
        g = self.tiles.batch(np.arange(self.tiles.n_tiles))
        self._g = tuple(jnp.asarray(a) for a in (g.iu, g.bu, g.iv, g.bv, g.sign))
        self._wq = jnp.asarray(g.wq)
        self._w = jnp.asarray(self.tiles.layout.weights)
        self.pid = np.repeat(np.asarray(g.pid), tile * tile)
        self.valid = np.asarray(g.wq).reshape(-1) > 0
        self.n = int(self.valid.sum())

    def points(self, x):
        iu, bu, iv, bv, sign = self._g
        s = jax.vmap(lambda a, b, c, d, e: eval_grid(x, self._w, a, b, c, d, e))(iu, bu, iv, bv, sign)
        return s.r.reshape(-1, 3), s.n.reshape(-1, 3), (s.J * self._wq).reshape(-1)


# --------------------------------------------------------------------------
# everything about one aircraft
# --------------------------------------------------------------------------


class GeometryModel:
    """Geometric measures of one aircraft and its limits.

    ``rules`` is a :class:`..schemas.StealthDesignRules`; ``keep_in`` a list of
    keep-in objects (model units). ``spacing`` is the sample spacing of the
    skin in model units (default: 1/150 of the body length).
    """

    def __init__(self, model, rules=None, frame: Optional[BodyFrame] = None, keep_in: Sequence = (),
                 spacing: Optional[float] = None, length_scale: float = 1.0, sharp_deg: float = 20.0):
        from ..schemas import StealthDesignRules

        self.model = model
        self.rules = rules or StealthDesignRules()
        self.length_scale = float(length_scale)
        self.x0, _ = pack_control_points(model)
        self.frame = frame or detect_frame(self.x0)
        self.body_length = float(np.ptp(self.frame.to_body(self.x0)[:, 0]))
        self.spacing = float(spacing) if spacing else self.body_length / 150.0
        self.sampler = SurfaceSampler(model, self.spacing)
        self.keep_in = list(keep_in)
        self.wall = np.zeros(len(self.keep_in))  # wall clearance per keep-in [model units], set below
        self._R = jnp.asarray(self.frame.R)
        self._origin = jnp.asarray(self.frame.origin)
        self._w = jnp.asarray(control_layout(model).weights)
        x0 = jnp.asarray(self.x0)
        r0, n0, dS0 = self.sampler.points(x0)
        self._r0, self._n0 = r0, n0
        self._valid = jnp.asarray(self.sampler.valid)
        self.exterior = self._exterior_mask(np.asarray(r0), np.asarray(n0), np.asarray(dS0))
        self._ext = jnp.asarray(self.exterior)
        self._rho = np.log(max(self.sampler.n, 2)) / (0.002 * self.body_length)  # soft-min offset 0.2 % of length
        self.volume0 = float(self.volume(x0))
        self.notes: List[str] = []
        if self.keep_in and self.rules.min_wall_clearance_m > 0:
            # skin-to-component wall of the stealth rules; where the original aircraft is already
            # closer than that, the original margin is held instead (true to scale wins)
            want = self.rules.min_wall_clearance_m / self.length_scale
            m0 = np.asarray(self.keep_in_margins(x0))
            self.wall = np.clip(np.minimum(want, m0 - 1e-6 * self.body_length), 0.0, None)
            for k, w_, m in zip(self.keep_in, self.wall, m0):
                if w_ < want:
                    self.notes.append(f"keep-in {k.name}: the original skin is {m * self.length_scale * 1e3:.1f} mm away, "
                                      f"less than the {self.rules.min_wall_clearance_m * 1e3:g} mm wall; holding the original margin")
        self.extents0 = np.asarray(self.extents(x0))
        # sharp edges for the alignment rule
        f_edge = _config.C0 / (6.0 * self.spacing * self.length_scale)
        self.edges = build_edges(model, f_edge, self.length_scale, sharp_deg=sharp_deg, include_free=True)
        self._edge_setup(x0)
        self._mirror = self._mirror_pairs()
        self.volume = jax.jit(self.volume)
        self.extents = jax.jit(self.extents)

    def _exterior_mask(self, r, n, dS) -> np.ndarray:
        """Samples on the outer mould line: valid and not buried inside another
        closed body (wing carry-through, fin roots). Fixed from the original aircraft."""
        from .frame import body_groups

        valid = np.asarray(self.sampler.valid)
        bodies = np.asarray(self.model.bodies) if getattr(self.model, "bodies", None) is not None \
            else body_groups(self.model.patches)
        if len(np.unique(bodies)) < 2:
            return valid
        sb = bodies[self.sampler.pid]
        inside = np.zeros(len(r), bool)
        for b in np.unique(bodies):
            src = valid & (sb == b)
            lo, hi = r[src].min(0), r[src].max(0)
            cand = np.where(valid & (sb != b) & np.all((r >= lo) & (r <= hi), axis=1))[0]
            q, a = r[src], (n[src] * dS[src][:, None]) / (4 * np.pi)
            qj, aj = jnp.asarray(q), jnp.asarray(a)
            for i in range(0, len(cand), 1024):
                c = cand[i : i + 1024]
                rc = np.zeros((1024, 3))
                rc[: len(c)] = r[c]
                inside[c] |= np.asarray(_winding(jnp.asarray(rc), qj, aj))[: len(c)] > 0.5
        return valid & ~inside

    # ---- integrals -----------------------------------------------------
    def volume(self, x):
        """Enclosed volume [model units^3], summed over the closed bodies."""
        r, n, dS = self.sampler.points(x)
        return jnp.sum(jnp.sum(r * n, -1) * dS) / 3.0

    def area(self, x):
        return jnp.sum(self.sampler.points(x)[2])

    def extents(self, x):
        """Overall (length, span, height) in body axes [model units]."""
        b = (self.sampler.points(x)[0] - self._origin) @ self._R.T
        big = jnp.where(self._valid[:, None], b, -jnp.inf)
        small = jnp.where(self._valid[:, None], b, jnp.inf)
        return jnp.max(big, 0) - jnp.min(small, 0)

    # ---- keep-ins --------------------------------------------------------
    def keep_in_margins(self, x, smooth: bool = True):
        """Per keep-in: least distance from the outer skin to the component minus its
        clearance [model units]; must stay >= 0. Skin buried inside another body
        (a wing passing through the fuselage) does not count. ``smooth`` uses a soft minimum
        (at most 0.2 % of the body length below the true one)."""
        if not self.keep_in:
            return jnp.zeros(0)
        r = self.sampler.points(x)[0]
        out = []
        for k in self.keep_in:
            d = jnp.where(self._ext, k.sdf(r), 1e3 * self.body_length)
            out.append((soft_min(d, self._rho) if smooth else jnp.min(d)) - k.clearance)
        return jnp.stack(out)

    # ---- movement ------------------------------------------------------
    def movement(self, x):
        """Distance every skin sample has moved from the original [model units]."""
        r = self.sampler.points(x)[0]
        return jnp.where(self._valid, _safe_norm(r - self._r0 + 1e-150), 0.0)

    def max_move(self, x, smooth: bool = True):
        d = self.movement(x)
        return soft_max(d, self._rho) - np.log(max(self.sampler.n, 2)) / self._rho if smooth else jnp.max(d)

    def deviation(self, x) -> dict:
        """Deviation map against the original skin: positions on the original,
        distance moved and its signed component along the original outward normal."""
        r = self.sampler.points(jnp.asarray(x))[0]
        v = np.asarray(self.sampler.valid)
        d = np.asarray(r - self._r0)[v]
        move = np.linalg.norm(d, axis=1)
        normal = np.sum(d * np.asarray(self._n0)[v], axis=1)
        return dict(points=np.asarray(self._r0)[v], move=move, normal=normal, patch=self.sampler.pid[v],
                    max=float(move.max()), rms=float(np.sqrt(np.mean(move**2))),
                    max_outward=float(normal.max()), max_inward=float(-normal.min()))

    def save_deviation_map(self, x, path, unit_scale: float = 1.0, unit: str = "model units") -> dict:
        """Top and side view of the skin coloured by the signed normal deviation."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dev = self.deviation(x)
        b = self.frame.to_body(dev["points"])
        c = dev["normal"] * unit_scale
        lim = max(np.abs(c).max(), 1e-12)
        fig, axes = plt.subplots(2, 1, figsize=(9, 8), constrained_layout=True)
        for ax, (i, j), lab, order in ((axes[0], (0, 1), ("x towards nose", "y span"), np.argsort(b[:, 2])),
                                       (axes[1], (0, 2), ("x towards nose", "z up"), np.argsort(np.abs(b[:, 1])))):
            sc = ax.scatter(b[order, i], b[order, j], c=c[order], s=3, cmap="RdBu_r", vmin=-lim, vmax=lim, lw=0)
            ax.set_aspect("equal")
            ax.set_xlabel(lab[0])
            ax.set_ylabel(lab[1])
        axes[0].set_title(f"Deviation from the original skin, along the normal (red = outward). "
                          f"Largest move {dev['max'] * unit_scale:.3g} {unit}")
        fig.colorbar(sc, ax=axes, label=f"normal deviation [{unit}]")
        fig.savefig(str(path), dpi=140)
        plt.close(fig)
        return dev

    # ---- planform alignment ----------------------------------------------
    def _edge_angles(self, x):
        fr = edge_frames(x, self._w, self.edges)
        t = fr["t"] @ self._R.T
        hx = jnp.sqrt(t[:, 0] ** 2 + 1e-12)
        hy = jnp.sqrt(t[:, 1] ** 2 + 1e-12)
        return jnp.rad2deg(jnp.arctan2(hx, hy)), jnp.sqrt(t[:, 0] ** 2 + t[:, 1] ** 2), fr["dl"]

    def _edge_setup(self, x0):
        self._has_planform_edges = False
        if self.edges.n_points == 0:
            self._edge_mask = jnp.zeros(0)
            return
        psi, hw, _ = self._edge_angles(x0)
        free = float(self.rules.alignment_free_sweep_deg)
        self._edge_mask = jnp.asarray((np.asarray(psi) < free) & (np.asarray(hw) > 0.5), float)
        self._has_planform_edges = bool(np.asarray(self._edge_mask).sum() > 0)

    def alignment_penalty(self, x):
        """Length-weighted mean square of how far the planform edges are from the
        nearest allowed sweep angle, beyond the tolerance, in units of (10 deg)^2.
        Edges that run nose to tail (tips, chines) or stand upright (fin edges) are
        exempt; which edges count is fixed from the original aircraft."""
        if not self._has_planform_edges:
            return jnp.asarray(0.0)
        psi, _, dl = self._edge_angles(x)
        fam = jnp.asarray(self.rules.planform_alignment_deg, float)
        dist = jnp.sqrt((psi[:, None] - fam[None, :]) ** 2 + 1e-6)
        near = -jax.scipy.special.logsumexp(-dist / 0.5, axis=1) * 0.5 if fam.shape[0] > 1 else dist[:, 0]
        excess = jnp.maximum(near - self.rules.alignment_tolerance_deg, 0.0)
        wt = dl * self._edge_mask
        return jnp.sum(wt * excess**2) / jnp.sum(wt) / 100.0

    def edge_report(self, x) -> List[dict]:
        """Per sharp edge: length-weighted mean sweep, length, and whether the alignment rule applies."""
        if self.edges.n_points == 0:
            return []
        psi, _, dl = (np.asarray(a) for a in self._edge_angles(jnp.asarray(x)))
        mask = np.asarray(self._edge_mask)
        out = []
        for e in range(self.edges.n_edges):
            m = self.edges.edge_id == e
            if not m.any():
                continue
            out.append(dict(edge=e, patches=tuple(self.edges.info[e].get("patches", ())),
                            sweep_deg=float(np.sum(psi[m] * dl[m]) / np.sum(dl[m])),
                            length=float(np.sum(dl[m])), aligned_rule=bool(mask[m].mean() > 0.5)))
        return out

    # ---- symmetry --------------------------------------------------------
    def _mirror_pairs(self):
        from scipy.spatial import cKDTree

        d, j = cKDTree(self.x0).query(self.frame.mirror(self.x0))
        self.baseline_asymmetry = float(d.max())  # how far the original is from mirror symmetry [model units]
        return j if d.max() < 1e-6 * self.body_length else None

    @property
    def symmetric_baseline(self) -> bool:
        return self._mirror is not None

    def symmetry_error(self, x) -> float:
        """Largest distance between a control point and the mirror image of its partner."""
        if self._mirror is None:
            return float("nan")
        x = np.asarray(x)
        return float(np.abs(self.frame.mirror(x[self._mirror]) - x).max())

    # ---- constraint vector ---------------------------------------------
    def constraint_names(self) -> List[str]:
        names = []
        if self.rules.hold_volume:
            names.append("volume")
        if self.rules.lock_overall_dimensions:
            names += [f"{d}_{s}" for d in ("length", "span", "height") for s in ("max", "min")]
        names += [f"keep_in:{k.name}" for k in self.keep_in]
        if self.rules.max_move_mm is not None:
            names.append("move_budget")
        return names

    def constraints(self, x):
        """Vector that must stay >= 0, scaled to order one (see :meth:`constraint_names`)."""
        out = []
        if self.rules.hold_volume:
            out.append(jnp.atleast_1d(self.volume(x) / self.volume0 - (1.0 - self.rules.volume_tolerance)))
        if self.rules.lock_overall_dimensions:
            rel = self.extents(x) / jnp.asarray(self.extents0) - 1.0
            tol = self.rules.dimension_tolerance
            out.append(jnp.stack([tol - rel, tol + rel], 1).reshape(-1))
        if self.keep_in:
            out.append((self.keep_in_margins(x) - jnp.asarray(self.wall)) / self.body_length)
        if self.rules.max_move_mm is not None:
            budget = self.rules.max_move_mm * 1e-3 / self.length_scale
            out.append(jnp.atleast_1d(1.0 - self.max_move(x) / budget))
        return jnp.concatenate(out) if out else jnp.zeros(0)

    def report(self, x) -> dict:
        """Plain numbers for logs: volume, dimensions, keep-in margins (true minimum), alignment, symmetry."""
        xj = jnp.asarray(x)
        ext = np.asarray(self.extents(xj))
        return dict(
            volume=float(self.volume(xj)), volume_ratio=float(self.volume(xj)) / self.volume0,
            length=float(ext[0]), span=float(ext[1]), height=float(ext[2]),
            dimension_change=[float(v) for v in ext / self.extents0 - 1.0],
            keep_in={k.name: float(v) for k, v in zip(self.keep_in, np.asarray(self.keep_in_margins(xj, smooth=False)))},
            alignment_penalty=float(self.alignment_penalty(xj)),
            max_move=float(self.max_move(xj, smooth=False)),
            symmetry_error=self.symmetry_error(x), baseline_asymmetry=self.baseline_asymmetry,
        )
