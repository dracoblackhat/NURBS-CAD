"""Design variables: named stealth shaping moves plus a free-form cage.

The optimiser never moves control points one by one. It moves a short vector
``theta`` of named variables, each a smooth map onto the packed control points:

==================  =====================================================================
``<wing>_le_sweep`` change of leading-edge sweep [deg]: chordwise-weighted shear, span kept
``<wing>_te_sweep`` change of trailing-edge sweep [deg]
``<tail>_cant``     change of outward fin cant [deg]: sideways shear, height and side view kept
``chine_k``         0..1 morph of fuselage station k from its section to a chined wedge
``chine_angle``     included angle of the chine wedge [deg]
``<wing>_blend``    root thickening that blends the wing into the body
``ffd_*``           what is left: a Bernstein cage over the whole aircraft [model units]
==================  =====================================================================

Everything is written in body axes (:mod:`..geometry.frame`) as a function of
(x, |y|, z) with the y displacement odd in y, so a symmetric aircraft stays
symmetric by construction: the variables describe one half only. Control
points that coincide in the baseline (shared patch edges, poles, collapsed
corners) are tied together after the move, so patch boundaries cannot open and
every ``theta`` exports as a watertight STEP solid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Callable, Dict, List, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import _config  # noqa: F401
from ..geometry.frame import BodyFrame, detect_frame, tag_bodies
from .evaluate import control_layout, eval_points, point_table
from .nurbs import CadModel, pack_control_points, unpack_control_points

__all__ = ["DesignSpace", "Region", "coincidence_groups", "build_regions"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def coincidence_groups(X: np.ndarray, tol: float = 1e-7):
    """Group id (N,) and group sizes for control points that coincide."""
    X = np.asarray(X, float)
    scale = max(np.ptp(X, axis=0).max(), 1e-300)
    keys = np.round(X / (tol * scale)).astype(np.int64)
    _, gid = np.unique(keys, axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    return gid, np.bincount(gid)


def _bernstein(n: int, t: np.ndarray) -> np.ndarray:
    """(len(t), n + 1) Bernstein polynomials of degree n."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    return np.stack([comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)], axis=1)


def _station_basis(t: np.ndarray, n: int) -> np.ndarray:
    """(len(t), n) smooth bumps along the body: the interior functions of a clamped
    cubic B-spline with n + 2 coefficients, so the sum is zero at both ends."""
    from scipy.interpolate import BSpline

    k = 3
    m = n + 2
    inner = np.linspace(0.0, 1.0, m - k + 1)
    knots = np.concatenate([[0.0] * k, inner, [1.0] * k])
    t = np.clip(t, 0.0, 1.0)
    return BSpline.design_matrix(t, knots, k).toarray()[:, 1:-1]


def _edge_line(s: np.ndarray, x: np.ndarray, front: bool, bins: int = 8):
    """Straight-line fit x(s) of the leading (front) or trailing edge of a point set."""
    edges = np.linspace(s.min(), s.max() + 1e-12, bins + 1)
    ss, xx = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b)
        if m.any():
            i = np.argmax(x[m]) if front else np.argmin(x[m])
            ss.append(s[m][i])
            xx.append(x[m][i])
    if len(ss) < 2:
        return 0.0, float(np.mean(xx))
    slope, icpt = np.polyfit(ss, xx, 1)
    return float(slope), float(icpt)


@dataclass
class Region:
    """A part of the aircraft a named variable acts on."""

    name: str
    kind: str  # "fuselage", "wing" (any surface lying flat), "tail" (a fin) or "store" (only the cage moves it)
    weight: np.ndarray  # (N,) 0..1 per control point
    patches: List[int] = field(default_factory=list)


def build_regions(model: CadModel, frame: BodyFrame, tags: Optional[Sequence[str]] = None) -> List[Region]:
    """One region per tagged body; mirror-image bodies (twin fins, left and right
    wing halves) share a region."""
    from ..geometry.frame import body_groups

    patches = model.patches
    tags = list(tags) if tags is not None else (list(model.tags) if model.tags else tag_bodies(model, frame))
    bodies = np.asarray(model.bodies) if model.bodies is not None else body_groups(patches)
    layout = control_layout(patches)
    N = layout.n_ctrl
    scale = max(np.ptp(np.concatenate([p.ctrlpts.reshape(-1, 3) for p in patches]), axis=0).max(), 1e-300)
    groups: Dict[tuple, list] = {}
    # a body may hold patches of several tags (single-skin models tagged by hand): split by tag
    for body in np.unique(bodies):
        for tag in dict.fromkeys(t for t, b in zip(tags, bodies) if b == body):
            ids = [i for i, (t, b) in enumerate(zip(tags, bodies)) if b == body and t == tag]
            B = np.concatenate([frame.to_body(patches[i].ctrlpts.reshape(-1, 3)) for i in ids])
            lo, hi = B.min(0), B.max(0)
            ya, yb = sorted((abs(lo[1]), abs(hi[1])))
            if lo[1] < 0 < hi[1]:
                ya = 0.0
            key = (tag,) + tuple(np.round(np.array([lo[0], hi[0], ya, yb, lo[2], hi[2]]) / (1e-4 * scale)).astype(int))
            groups.setdefault(key, []).extend(ids)
    regions, count = [], {}
    for key, ids in groups.items():
        tag = key[0]
        count[tag] = count.get(tag, 0) + 1
        name = tag if count[tag] == 1 else f"{tag}{count[tag]}"
        w = np.zeros(N)
        for i in ids:
            nu, nv = layout.shapes[i]
            w[layout.offsets[i] : layout.offsets[i] + nu * nv] = 1.0
        kind = tag if tag in ("fuselage", "tail", "store") else "wing"
        regions.append(Region(name, kind, w, sorted(ids)))
    return regions


# --------------------------------------------------------------------------
# the design space
# --------------------------------------------------------------------------


@dataclass
class _Component:
    names: List[str]
    lower: np.ndarray
    upper: np.ndarray
    fn: Callable  # theta slice -> (N, 3) body-frame displacement
    info: dict = field(default_factory=dict)


class DesignSpace:
    """Maps design variables to control points.

    Parameters
    ----------
    model: the baseline aircraft.
    rules: :class:`..schemas.StealthDesignRules` (bounds and locks); defaults if None.
    frame: body axes; detected when None.
    tags: per-patch body names overriding ``model.tags`` / auto-detection.
    ffd_shape: cage points along (length, span, height); span count should be odd. None = no cage.
    ffd_max_move: bound of every cage displacement [model units];
        default ``rules.max_move_mm`` or 3 % of the body length.
    chine_stations: number of fuselage station variables (0 = no chine morph).
    """

    def __init__(self, model: CadModel, rules=None, frame: Optional[BodyFrame] = None,
                 tags: Optional[Sequence[str]] = None, ffd_shape: Optional[Sequence[int]] = (5, 5, 3),
                 ffd_max_move: Optional[float] = None, chine_stations: int = 4, length_scale: float = 1.0,
                 sweep: bool = True, cant: bool = True, blend: bool = True, flatten: bool = True):
        from ..schemas import StealthDesignRules

        self.model = model
        self.rules = rules or StealthDesignRules()
        self.x0, self.layout_packed = pack_control_points(model)
        self.frame = frame or detect_frame(self.x0)
        self.xb0 = self.frame.to_body(self.x0)
        self.length_scale = float(length_scale)
        self.regions = build_regions(model, self.frame, tags)
        self._section_cache: Dict[str, dict] = {}
        self.body_length = float(np.ptp(self.xb0[:, 0]))
        gid, cnt = coincidence_groups(self.x0)
        self._gid, self._cnt, self._ngroups = jnp.asarray(gid), jnp.asarray(cnt, float), int(cnt.shape[0])

        comps: List[_Component] = []
        for r in self.regions:
            if r.kind in ("wing", "tail") and sweep:
                comps.append(self._sweep_component(r))
            if r.kind == "tail" and cant:
                c = self._cant_component(r)
                if c is not None:
                    comps.append(c)
            if r.kind == "wing" and blend:
                comps.append(self._blend_component(r))
            if r.kind == "fuselage" and chine_stations > 0:
                comps.append(self._chine_component(r, chine_stations))
            if r.kind == "fuselage" and flatten and self.rules.max_flatten > 0:
                comps.append(self._flatten_component(r))
        if ffd_shape is not None:
            if ffd_max_move is None:
                mm = self.rules.max_move_mm
                ffd_max_move = mm * 1e-3 / self.length_scale if mm is not None else 0.03 * self.body_length
            comps.append(self._ffd_component(tuple(int(n) for n in ffd_shape), float(ffd_max_move)))
        self.components = comps
        self.names = [n for c in comps for n in c.names]
        self.lower = np.concatenate([c.lower for c in comps]) if comps else np.zeros(0)
        self.upper = np.concatenate([c.upper for c in comps]) if comps else np.zeros(0)
        self.theta0 = np.clip(np.zeros(len(self.names)), self.lower, self.upper)
        self._slices = np.cumsum([0] + [len(c.names) for c in comps])
        self._R = jnp.asarray(self.frame.R)
        self._origin = jnp.asarray(self.frame.origin)
        self.apply_jit = jax.jit(self.apply)
        self.notes: List[str] = []
        if self.rules.max_move_mm is not None and self.n:
            self._apply_move_budget(self.rules.max_move_mm * 1e-3 / self.length_scale)

    def _apply_move_budget(self, budget: float) -> None:
        """Narrow every variable's range so that, on its own, it cannot move any control point
        farther than the move budget from the original aircraft (true to scale by construction;
        the combined move of all variables is still held by the move-budget constraint). Where a
        rule range (e.g. the fin cant limits) cannot be reached inside the budget, the budget
        wins: the variable may only move from the original towards the rule range."""
        n = self.n
        zero = jnp.zeros(n)
        self.notes = []
        for k in range(n):
            col = jax.jvp(self.apply_jit, (zero,), (zero.at[k].set(1.0),))[1]
            reach = float(jnp.sqrt(jnp.max(jnp.sum(col * col, -1))))  # largest move per unit of variable k
            half = budget / max(reach, 1e-300)
            lo, hi = max(self.lower[k], -half), min(self.upper[k], half)
            if lo > hi:  # the rule range lies outside what the budget allows
                lo, hi = (0.0, half) if self.lower[k] > half else (-half, 0.0)
                self.notes.append(f"{self.names[k]}: rule range [{self.lower[k]:.3g}, {self.upper[k]:.3g}] is outside "
                                  f"the move budget; limited to [{lo:.3g}, {hi:.3g}] from the original")
            self.lower[k], self.upper[k] = lo, hi
        self.theta0 = np.clip(np.zeros(n), self.lower, self.upper)

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def scale(self) -> np.ndarray:
        """Width of every variable's range (for normalising inside an optimiser)."""
        return self.upper - self.lower

    def index(self, name: str) -> int:
        return self.names.index(name)

    def theta(self, **values) -> np.ndarray:
        """``theta0`` with the named variables replaced; ``chine=0.5`` sets every chine station."""
        t = self.theta0.copy()
        for k, v in values.items():
            hits = [i for i, n in enumerate(self.names) if n == k or (k == "chine" and n[:6] == "chine_" and n[6:].isdigit())]
            if not hits:
                raise KeyError(f"no design variable {k!r}; have {self.names}")
            t[hits] = v
        return t

    def displacement_body(self, theta):
        theta = jnp.asarray(theta)
        d = jnp.zeros_like(jnp.asarray(self.xb0))
        for c, a, b in zip(self.components, self._slices[:-1], self._slices[1:]):
            d = d + c.fn(theta[a:b])
        # tie coincident control points
        s = jax.ops.segment_sum(d, self._gid, num_segments=self._ngroups) / self._cnt[:, None]
        return s[self._gid]

    def apply(self, theta):
        """Packed control points (N, 3) in model coordinates. Differentiable."""
        return jnp.asarray(self.x0) + self.displacement_body(theta) @ self._R

    def model_at(self, theta) -> CadModel:
        x = np.asarray(self.apply_jit(jnp.asarray(theta, float)))
        return unpack_control_points(self.model, x, self.layout_packed, sync_shared=False)

    def export_step(self, theta, path, **kw):
        from .exporter import export_step

        return export_step(self.model_at(theta), str(path), **kw)

    def describe(self, theta) -> dict:
        """Physical meaning of ``theta``: absolute sweeps, cant, chine values."""
        theta = np.asarray(theta, float)
        out = {}
        for c, a, b in zip(self.components, self._slices[:-1], self._slices[1:]):
            if "describe" in c.info:
                out.update(c.info["describe"](theta[a:b]))
        return out

    def random_theta(self, rng, fraction: float = 1.0) -> np.ndarray:
        """A random design inside the bounds (``fraction`` of the range around ``theta0``)."""
        lo = self.theta0 + fraction * (self.lower - self.theta0)
        hi = self.theta0 + fraction * (self.upper - self.theta0)
        return rng.uniform(lo, hi)

    # ------------------------------------------------------------------
    # components
    # ------------------------------------------------------------------
    def _span_coord(self, r: Region):
        m = r.weight > 0
        if r.kind == "tail":
            z = self.xb0[:, 2]
            fus = np.zeros(len(z), bool)
            for q in self.regions:
                if q.kind == "fuselage":
                    fus |= q.weight > 0
            zc = z[fus].mean() if fus.any() else 0.0
            if abs(z[m].max() - zc) < abs(z[m].min() - zc):  # a ventral fin: the root is its upper end
                return np.where(m, z[m].max() - z, 0.0)
            return np.where(m, z - z[m].min(), 0.0)
        y = np.abs(self.xb0[:, 1])
        return np.where(m, y - y[m].min(), 0.0)

    def _sweep_component(self, r: Region) -> _Component:
        m = r.weight > 0
        s = self._span_coord(r)
        x = self.xb0[:, 0]
        sl_le, ic_le = _edge_line(s[m], x[m], True)
        sl_te, ic_te = _edge_line(s[m], x[m], False)
        chord = np.maximum((ic_le + sl_le * s) - (ic_te + sl_te * s), 1e-9 * self.body_length)
        c = np.clip(((ic_le + sl_le * s) - x) / chord, 0.0, 1.0)
        lam_le, lam_te = np.arctan(-sl_le), np.arctan(-sl_te)  # positive = swept back
        dmax = float(self.rules.max_sweep_change_deg)
        lim = np.deg2rad(75.0)
        lo = np.rad2deg(np.maximum(-np.deg2rad(dmax), -lim - np.array([lam_le, lam_te])))
        hi = np.rad2deg(np.minimum(np.deg2rad(dmax), lim - np.array([lam_le, lam_te])))
        ws, cj = jnp.asarray(r.weight * s), jnp.asarray(c)

        def fn(t):
            d_le = jnp.tan(lam_le + jnp.deg2rad(t[0])) - np.tan(lam_le)
            d_te = jnp.tan(lam_te + jnp.deg2rad(t[1])) - np.tan(lam_te)
            dx = -ws * ((1 - cj) * d_le + cj * d_te)
            return jnp.stack([dx, jnp.zeros_like(dx), jnp.zeros_like(dx)], 1)

        def describe(t):
            return {f"{r.name}_le_sweep_deg": float(np.rad2deg(lam_le) + t[0]),
                    f"{r.name}_te_sweep_deg": float(np.rad2deg(lam_te) + t[1])}

        return _Component([f"{r.name}_le_sweep", f"{r.name}_te_sweep"], lo, hi, fn,
                          dict(describe=describe, le_sweep_deg=float(np.rad2deg(lam_le)),
                               te_sweep_deg=float(np.rad2deg(lam_te))))

    def _cant_component(self, r: Region) -> Optional[_Component]:
        m = r.weight > 0
        y = self.xb0[:, 1]
        if np.abs(y[m]).mean() < 0.01 * self.body_length:
            return None  # a single fin on the centreline cannot cant symmetrically
        zeta = self._span_coord(r)
        # baseline cant: slope of |y| against height at mid chord
        A = np.stack([zeta[m], np.ones(m.sum())], 1)
        slope = float(np.linalg.lstsq(A, np.abs(y[m]), rcond=None)[0][0])
        c0 = np.arctan(slope)
        lo_abs, hi_abs = (np.deg2rad(v) for v in self.rules.tail_cant_deg)
        lo, hi = np.rad2deg(lo_abs - c0), np.rad2deg(hi_abs - c0)
        wz = jnp.asarray(r.weight * zeta * np.sign(y))

        def fn(t):
            dy = wz * (jnp.tan(c0 + jnp.deg2rad(t[0])) - np.tan(c0))
            return jnp.stack([jnp.zeros_like(dy), dy, jnp.zeros_like(dy)], 1)

        def describe(t):
            return {f"{r.name}_cant_deg": float(np.rad2deg(c0) + t[0])}

        return _Component([f"{r.name}_cant"], np.array([lo]), np.array([hi]), fn,
                          dict(describe=describe, cant_deg=float(np.rad2deg(c0))))

    def _blend_component(self, r: Region) -> _Component:
        m = r.weight > 0
        s = self._span_coord(r)
        z = self.xb0[:, 2]
        half = max(s[m].max(), 1e-12)
        A = np.stack([s[m], np.ones(m.sum())], 1)
        sl, ic = np.linalg.lstsq(A, z[m], rcond=None)[0]
        zmid = ic + sl * s
        g = jnp.asarray(r.weight * (z - zmid) * np.exp(-((s / (0.25 * half)) ** 2)))

        def fn(t):
            dz = t[0] * g
            return jnp.stack([jnp.zeros_like(dz), jnp.zeros_like(dz), dz], 1)

        return _Component([f"{r.name}_blend"], np.array([-0.3]), np.array([1.0]), fn,
                          dict(describe=lambda t: {f"{r.name}_blend": float(t[0])}))

    def _sections(self, r: Region) -> dict:
        """Station table of a fuselage region measured on the original skin: bin centres ``ctr`` along
        the length, half width ``b``, chine height ``zc`` (height of the widest point) and the heights
        ``hu`` / ``hd`` of the crown above and the belly below it; ``x0`` / ``x1`` nose-to-tail range."""
        if r.name in self._section_cache:
            return self._section_cache[r.name]
        patches = self.model.patches
        layout = control_layout(patches)
        pid, uu, vv = [], [], []
        for i in r.patches:
            p = patches[i]
            u = np.linspace(p.knots_u[0], p.knots_u[-1], 49)[:-1] + 0.5 * (p.knots_u[-1] - p.knots_u[0]) / 48
            v = np.linspace(p.knots_v[0], p.knots_v[-1], 65)[:-1] + 0.5 * (p.knots_v[-1] - p.knots_v[0]) / 64
            U, V = np.meshgrid(u, v, indexing="ij")
            pid.append(np.full(U.size, i))
            uu.append(U.ravel())
            vv.append(V.ravel())
        tab = point_table(patches, layout, np.concatenate(pid), np.concatenate(uu), np.concatenate(vv))
        S = self.frame.to_body(np.asarray(eval_points(self.x0, layout.weights, tab).r))
        x0, x1 = S[:, 0].min(), S[:, 0].max()
        nb = 40
        edges = np.linspace(x0, x1, nb + 1)
        ctr = 0.5 * (edges[:-1] + edges[1:])
        b, zc, hu, hd = (np.full(nb, np.nan) for _ in range(4))
        for k in range(nb):
            mk = (S[:, 0] >= edges[k]) & (S[:, 0] <= edges[k + 1])
            if mk.sum() < 8:
                continue
            ya, z = np.abs(S[mk, 1]), S[mk, 2]
            b[k] = ya.max()
            zc[k] = z[ya > 0.9 * b[k]].mean()
            hu[k], hd[k] = z.max() - zc[k], zc[k] - z.min()
        ok = ~np.isnan(b)
        out = dict(ctr=ctr[ok], b=b[ok], zc=zc[ok], hu=hu[ok], hd=hd[ok], x0=float(x0), x1=float(x1))
        self._section_cache[r.name] = out
        return out

    def _flatten_component(self, r: Region) -> _Component:
        """One variable ``a``: the fuselage depth is squeezed by the factor (1 - a) towards its belly
        line and its width grows by 1 / (1 - a), so every section keeps its area (volume held) and the
        lowest and highest points of the aircraft stay where they are. Fin roots follow the crown and
        fade to no movement at the fin tips; wings and stores ride down rigidly with the fuselage
        side at their root station."""
        sec = self._sections(r)
        xi, y, z = self.xb0[:, 0], self.xb0[:, 1], self.xb0[:, 2]
        belly = np.interp(xi, sec["ctr"], sec["zc"] - sec["hd"])
        wz = r.weight * (z - belly)
        wy = r.weight * y
        for q in self.regions:
            m = q.weight > 0
            if q is r or q.kind == "fuselage" or not m.any():
                continue
            s = self._span_coord(q)
            if q.kind == "tail":
                tau = np.clip(s / max(s[m].max(), 1e-300), 0.0, 1.0)
                wz = wz + q.weight * (z - belly) * (1.0 - tau) ** 2
            else:
                root = m & (s <= 0.25 * s[m].max()) if s[m].max() > 0 else m
                wz = wz + q.weight * float(np.mean(z[root] - belly[root]))
        wzj, wyj = jnp.asarray(wz), jnp.asarray(wy)

        def fn(t):
            a = t[0]
            dz = -a * wzj
            dy = wyj * (1.0 / (1.0 - a) - 1.0)
            return jnp.stack([jnp.zeros_like(dz), dy, dz], 1)

        return _Component([f"{r.name}_flatten"], np.array([0.0]), np.array([float(self.rules.max_flatten)]), fn,
                          dict(describe=lambda t: {f"{r.name}_flatten": float(t[0])}))

    def _chine_component(self, r: Region, n_stations: int) -> _Component:
        sec = self._sections(r)
        ctr, b, zc, hu, hd, x0, x1 = (sec[k] for k in ("ctr", "b", "zc", "hu", "hd", "x0", "x1"))
        ok = np.ones(len(ctr), bool)
        tiny = 1e-6 * self.body_length
        xi = self.xb0[:, 0]
        bi = np.maximum(np.interp(xi, ctr[ok], b[ok]), tiny)
        zci = np.interp(xi, ctr[ok], zc[ok])
        above = self.xb0[:, 2] >= zci
        hi_ = np.maximum(np.where(above, np.interp(xi, ctr[ok], hu[ok]), np.interp(xi, ctr[ok], hd[ok])), tiny)
        eta = np.clip(np.abs(self.xb0[:, 1]) / bi, 0.0, 0.9999)
        t_len = np.clip((xi - x0) / max(x1 - x0, 1e-300), 0.0, 1.0)
        St = jnp.asarray(_station_basis(t_len, n_stations) * (r.weight * (self.xb0[:, 2] - zci))[:, None])
        ratio = jnp.asarray(bi / hi_)
        # The central part of the section (|y| < eta0 * half width) is left alone, so the crown,
        # the belly and the overall height stay exactly as built. Outboard of it, with
        # q = (eta - eta0) / (1 - eta0), the half-section is scaled by T(q) / E(q):
        # E is the ellipse the original section is compared with and
        # T = k * W + (1 - k) * D matches E to second order at q = 0 (curvature-continuous join),
        # is 0 at the chine and leaves it with slope -k, i.e. at half the wedge angle.
        eta0 = 0.3
        q = np.clip((eta - eta0) / (1 - eta0), 0.0, 0.9999)
        W = jnp.asarray(1 - 0.5 * q**2 - 2 * q**3 + 1.5 * q**4)
        D = jnp.asarray(1 - 0.5 * q**2 - 3 * q**3 + 2.5 * q**4)
        E = jnp.asarray(np.sqrt(1 - q**2))
        ratio = ratio * np.sqrt(1 - eta0)
        lo_w, hi_w = self.rules.chine_wedge_angle_deg

        def fn(t):
            s = St @ t[:n_stations]
            kappa = jnp.clip(ratio * jnp.tan(jnp.deg2rad(t[n_stations]) / 2), 0.05, 5.0)
            m = (kappa * W + (1 - kappa) * D) / E
            dz = s * (m - 1.0)
            return jnp.stack([jnp.zeros_like(dz), jnp.zeros_like(dz), dz], 1)

        names = [f"chine_{k}" for k in range(n_stations)] + ["chine_angle"]
        lo = np.concatenate([np.zeros(n_stations), [lo_w]])
        hi = np.concatenate([np.ones(n_stations), [hi_w]])

        def describe(t):
            return {"chine": [float(v) for v in t[:n_stations]], "chine_angle_deg": float(t[n_stations])}

        return _Component(names, lo, hi, fn, dict(describe=describe))

    def _ffd_component(self, shape, max_move: float) -> _Component:
        nx, ny, nz = shape
        lo, hi = self.xb0.min(0), self.xb0.max(0)
        half = max(abs(lo[1]), abs(hi[1]))
        lo[1], hi[1] = -half, half  # the cage is centred on the symmetry plane
        pad = 1e-3 * (hi - lo) + 1e-12
        t = (self.xb0 - (lo - pad)) / (hi - lo + 2 * pad)
        Bx, By, Bz = _bernstein(nx - 1, t[:, 0]), _bernstein(ny - 1, t[:, 1]), _bernstein(nz - 1, t[:, 2])
        B = np.einsum("ni,nj,nk->nijk", Bx, By, Bz).reshape(len(t), -1)  # (N, nx * ny * nz)
        lock = bool(self.rules.lock_overall_dimensions)
        sym = bool(self.rules.symmetric)
        names = []
        M = []  # each column: (cage point, component, value) triples
        for i in range(nx):
            for j in range(ny):
                if sym and j < ny - 1 - j:
                    continue  # the mirror image of a point on the +y half
                for k in range(nz):
                    for c in range(3):
                        if lock and ((c == 0 and i in (0, nx - 1)) or (c == 1 and j in (0, ny - 1))
                                     or (c == 2 and k in (0, nz - 1))):
                            continue
                        centre = sym and j == ny - 1 - j
                        if centre and c == 1:
                            continue
                        col = [((i * ny + j) * nz + k, c, 1.0)]
                        if sym and not centre:
                            col.append(((i * ny + (ny - 1 - j)) * nz + k, c, -1.0 if c == 1 else 1.0))
                        M.append(col)
                        names.append(f"ffd_{i}{j}{k}{'xyz'[c]}")
        n = len(names)
        G = np.zeros((nx * ny * nz, 3, n))
        for q, col in enumerate(M):
            for p, c, v in col:
                G[p, c, q] = v
        A = jnp.asarray(np.einsum("np,pcq->ncq", B, G))  # (N, 3, n)

        def fn(t):
            return A @ t

        return _Component(names, np.full(n, -max_move), np.full(n, max_move), fn, dict(shape=shape))
