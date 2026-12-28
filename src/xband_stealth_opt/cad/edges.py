"""Sharp feature edges of a NURBS model (leading edges, trailing edges, chines,
plate rims) for the edge-diffraction (PTD) term.

An edge is kept as points *on the two faces that meet there*, in their own
(u, v) parameters. The 3-D edge, its tangent, both face normals and the wedge
angle are therefore functions of the control points and stay differentiable
while the optimiser moves the shape.

Edges are found geometrically: every boundary curve of every face (its trim
loops, or the four sides of an untrimmed patch) is sampled, curves that
coincide in space are paired, and a pair is "sharp" when the two face normals
differ by more than ``sharp_deg``. A boundary curve with no partner is a free
rim (an open sheet), treated as a half-plane edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .. import _config  # noqa: F401
from .evaluate import PointTable, control_layout, eval_points, point_table
from .nurbs import pack_control_points
from .trim import domain, inside_trim, trim_polygons

__all__ = ["FeatureEdges", "build_edges", "edge_frames", "classify_edges"]


@dataclass
class FeatureEdges:
    """Quadrature points along every sharp edge (NumPy tables, constant)."""

    tab_a: PointTable  # the points on face A
    tab_b: PointTable  # the same points on face B (copy of A for free rims)
    duv: np.ndarray  # (K, 2) d(u, v)/d tau on face A
    wq: np.ndarray  # (K,) Gauss weight in tau
    side_a: np.ndarray  # (K,) +-1: side_a * (n_a x t) points into face A
    side_b: np.ndarray  # (K,) +-1: side_b * (n_b x t) points into face B
    free: np.ndarray  # (K,) bool, rim of an open sheet (one face only)
    edge_id: np.ndarray  # (K,) index into ``info``
    info: List[dict] = field(default_factory=list)  # per edge: patches, length [m], dihedral, family
    f_max: float = 0.0
    length_scale: float = 1.0
    gain: Optional[np.ndarray] = None  # (K,) amplitude factor of the edge wave (RAM taper, sealed seams); None = 1

    @property
    def n_points(self) -> int:
        return int(self.wq.shape[0])

    @property
    def n_edges(self) -> int:
        return len(self.info)


class _Curve:
    """A boundary curve of patch ``pid`` in its (u, v) space, tau in [0, 1]."""

    def __init__(self, pid, patch, kind, data):
        self.pid, self.patch, self.kind, self.data = pid, patch, kind, data

    def uv(self, tau):
        tau = np.atleast_1d(np.asarray(tau, float))
        if self.kind == "side":
            a, b = self.data
            uv = a[None, :] + tau[:, None] * (b - a)[None, :]
            d = np.broadcast_to(b - a, uv.shape).copy()
            return uv, d
        c, t0, t1 = self.data
        from OCP.gp import gp_Pnt2d, gp_Vec2d

        uv = np.zeros((len(tau), 2))
        d = np.zeros((len(tau), 2))
        p, vec = gp_Pnt2d(), gp_Vec2d()
        for i, s in enumerate(tau):
            c.D1(float(t0 + s * (t1 - t0)), p, vec)
            uv[i] = p.X(), p.Y()
            d[i] = vec.X() * (t1 - t0), vec.Y() * (t1 - t0)
        return uv, d


def _boundary_curves(patches) -> List[_Curve]:
    out = []
    for k, p in enumerate(patches):
        if getattr(p, "wires", None) and not getattr(p, "natural", True):
            for wire in p.wires:
                for tc in wire:
                    if tc.degenerated:
                        continue
                    c = tc.to_occ()
                    out.append(_Curve(k, p, "trim", (c, c.FirstParameter(), c.LastParameter())))
            continue
        u0, u1, v0, v1 = domain(p)
        sides = []
        if not p.periodic_v:
            sides += [((u0, v0), (u1, v0)), ((u0, v1), (u1, v1))]
        if not p.periodic_u:
            sides += [((u0, v0), (u0, v1)), ((u1, v0), (u1, v1))]
        for a, b in sides:
            out.append(_Curve(k, p, "side", (np.array(a, float), np.array(b, float))))
    return out


_EVAL_JIT = None


def _eval_jit():
    global _EVAL_JIT
    if _EVAL_JIT is None:
        import jax

        _EVAL_JIT = jax.jit(lambda x, w, tab, scale: eval_points(x, w, tab, scale))
    return _EVAL_JIT


def _eval(patches, layout, x, pid, uv, scale):
    tab = point_table(patches, layout, np.full(len(uv), pid), uv[:, 0], uv[:, 1])
    # evaluate on a padded copy (sizes rounded up to a power of two) so JAX compiles only a few shapes
    n = len(uv)
    m = 1 << max(int(np.ceil(np.log2(max(n, 1)))), 4)
    idx = np.minimum(np.arange(m), n - 1)
    pad = type(tab)(tab.iu[idx], tab.bu[:, idx], tab.iv[idx], tab.bv[:, idx], tab.sign[idx], tab.pid[idx])
    g = _eval_jit()(x, layout.weights, pad, float(scale))
    return tab, np.asarray(g.r)[:n], np.asarray(g.n)[:n], np.asarray(g.ru)[:n], np.asarray(g.rv)[:n]


def build_edges(
    model_or_patches,
    f_max: float,
    length_scale: float = 1.0,
    sharp_deg: float = 20.0,
    nodes_per_wavelength: float = 6.0,
    order: int = 4,
    include_free: bool = True,
) -> FeatureEdges:
    """Find the sharp convex edges and free rims and tabulate Gauss-Legendre
    points along them, spaced at most ``lambda / nodes_per_wavelength`` at ``f_max``."""
    patches = getattr(model_or_patches, "patches", model_or_patches)
    layout = control_layout(patches)
    x, _ = pack_control_points(patches)
    lam = _config.C0 / float(f_max)
    h = order * lam / float(nodes_per_wavelength)  # cell length [m]
    curves = _boundary_curves(patches)

    # probe every curve: 3-D length and five points for pairing
    probes, lengths = [], []
    for c in curves:
        uv, _ = c.uv(np.linspace(0.0, 1.0, 33))
        _, r, *_ = _eval(patches, layout, x, c.pid, uv, length_scale)
        lengths.append(float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum()))
        probes.append(r[[0, 8, 16, 24, 32]])
    lengths = np.asarray(lengths)
    diag = float(np.linalg.norm(np.ptp(np.asarray(x) * length_scale, axis=0))) or 1.0
    tol = 1e-5 * diag
    live = [i for i, L in enumerate(lengths) if L > 10 * tol]

    partner = {}
    if live:
        mids = np.array([probes[i][2] for i in live])
        tree = cKDTree(mids)
        for a, ia in enumerate(live):
            if ia in partner:
                continue
            for b in tree.query_ball_point(mids[a], 20 * tol):
                ib = live[b]
                if ib == ia or ib in partner:
                    continue
                pa, pb = probes[ia], probes[ib]
                same = max(np.linalg.norm(pa - pb, axis=1).max(), 0.0)
                flip = np.linalg.norm(pa - pb[::-1], axis=1).max()
                if min(same, flip) < 50 * tol:
                    partner[ia], partner[ib] = ib, ia
                    break

    xg, wg = np.polynomial.legendre.leggauss(order)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    cols = {k: [] for k in ("iu_a", "bu_a", "iv_a", "bv_a", "sg_a", "pid_a", "iu_b", "bu_b", "iv_b", "bv_b", "sg_b", "pid_b")}
    duv_all, wq_all, sa_all, sb_all, free_all, eid_all, info = [], [], [], [], [], [], []
    done = set()
    for ia in live:
        if ia in done:
            continue
        ib = partner.get(ia)
        done.add(ia)
        if ib is not None:
            done.add(ib)
        elif not include_free:
            continue
        ca = curves[ia]
        ncell = max(1, int(np.ceil(lengths[ia] / h)))
        cell = np.linspace(0.0, 1.0, ncell + 1)
        tau = (cell[:-1, None] + (cell[1:] - cell[:-1])[:, None] * xg[None, :]).ravel()
        wq = ((cell[1:] - cell[:-1])[:, None] * wg[None, :]).ravel()
        uv_a, d_a = ca.uv(tau)
        tab_a, r_a, n_a, ru_a, rv_a = _eval(patches, layout, x, ca.pid, uv_a, length_scale)
        t3 = ru_a * d_a[:, :1] + rv_a * d_a[:, 1:]
        t_hat = t3 / np.maximum(np.linalg.norm(t3, axis=1, keepdims=True), 1e-300)
        side_a = _inward_side(ca, uv_a, d_a, n_a, ru_a, rv_a, t_hat)

        if ib is None:
            tab_b, side_b, dihedral = tab_a, side_a, 180.0
        else:
            cb = curves[ib]
            dense = np.linspace(0.0, 1.0, max(400, 8 * len(tau)))
            uv_d, d_d = cb.uv(dense)
            _, r_d, *_ = _eval(patches, layout, x, cb.pid, uv_d, length_scale)
            _, j = cKDTree(r_d).query(r_a)
            uv_b, d_b = uv_d[j], d_d[j]
            tab_b, r_b, n_b, ru_b, rv_b = _eval(patches, layout, x, cb.pid, uv_b, length_scale)
            side_b = _inward_side(cb, uv_b, d_b, n_b, ru_b, rv_b, t_hat)
            cosd = np.clip(np.sum(n_a * n_b, axis=1), -1.0, 1.0)
            dihedral = float(np.degrees(np.arccos(np.median(cosd))))
            if dihedral < sharp_deg:
                continue
            b2 = side_b[:, None] * np.cross(n_b, t_hat)
            if np.median(np.sum(b2 * n_a, axis=1)) > 0:  # concave (interior corner): not a diffracting wedge
                continue
        e = len(info)
        b1 = side_a[:, None] * np.cross(n_a, t_hat)
        info.append(
            dict(
                patches=(ca.pid, curves[ib].pid if ib is not None else -1),
                length=float(lengths[ia]),
                dihedral_deg=dihedral,
                free=ib is None,
                midpoint=r_a[len(r_a) // 2].tolist(),
                tangent=t_hat[len(t_hat) // 2].tolist(),
                inward_a=np.median(b1, axis=0).tolist(),
                family="",
            )
        )
        for key, val in zip(("iu", "bu", "iv", "bv", "sg", "pid"), tab_a):
            cols[key + "_a"].append(val)
        for key, val in zip(("iu", "bu", "iv", "bv", "sg", "pid"), tab_b):
            cols[key + "_b"].append(val)
        duv_all.append(d_a)
        wq_all.append(wq)
        sa_all.append(side_a)
        sb_all.append(side_b)
        free_all.append(np.full(len(tau), ib is None))
        eid_all.append(np.full(len(tau), e))

    W = layout.width

    def cat(key, axis=0, empty=None):
        return np.concatenate(cols[key], axis=axis) if cols[key] else empty

    def table(s):
        return PointTable(
            cat("iu_" + s, 0, np.zeros((0, W), np.int64)),
            cat("bu_" + s, 1, np.zeros((3, 0, W))),
            cat("iv_" + s, 0, np.zeros((0, W), np.int64)),
            cat("bv_" + s, 1, np.zeros((3, 0, W))),
            cat("sg_" + s, 0, np.zeros((0,))),
            cat("pid_" + s, 0, np.zeros((0,), np.int64)),
        )

    def c1(lst, dtype=float, shape=(0,)):
        return np.concatenate(lst) if lst else np.zeros(shape, dtype)

    return FeatureEdges(
        table("a"), table("b"), c1(duv_all, float, (0, 2)), c1(wq_all), c1(sa_all), c1(sb_all),
        c1(free_all, bool), c1(eid_all, np.int64), info, float(f_max), float(length_scale),
    )


def _inward_side(curve: _Curve, uv, duv, n, ru, rv, t_hat):
    """+1 / -1 so that side * (n x t) points from the edge into the face."""
    p = curve.patch
    u0, u1, v0, v1 = domain(p)
    perp = np.stack([-duv[:, 1], duv[:, 0]], axis=1)
    perp = perp / np.maximum(np.linalg.norm(perp / np.array([u1 - u0, v1 - v0]), axis=1, keepdims=True), 1e-300)
    eps = 2e-3
    plus = uv + eps * perp
    minus = uv - eps * perp
    polys = trim_polygons(p) if (getattr(p, "wires", None) and not getattr(p, "natural", True)) else None
    in_plus = inside_trim(p, plus[:, 0], plus[:, 1], polys)
    in_minus = inside_trim(p, minus[:, 0], minus[:, 1], polys)
    sgn = np.where(in_plus & ~in_minus, 1.0, np.where(in_minus & ~in_plus, -1.0, 0.0))
    if np.all(sgn == 0):
        sgn[:] = 1.0
    major = 1.0 if sgn.sum() >= 0 else -1.0
    sgn = np.where(sgn == 0, major, sgn)
    d3 = sgn[:, None] * (ru * perp[:, :1] + rv * perp[:, 1:])
    side = np.sign(np.sum(np.cross(n, t_hat) * d3, axis=1))
    return np.where(side == 0, 1.0, side)


def edge_frames(x, w, edges: FeatureEdges):
    """Differentiable local wedge frames at every edge point.

    Returns a dict of ``r`` (K, 3) [m], unit tangent ``t``, in-face unit vectors
    ``b1`` / ``b2`` (perpendicular to t, pointing from the edge into face A / B),
    outward normals ``n1`` / ``n2``, the exterior wedge angle ``alpha`` (K,)
    [rad, pi < alpha <= 2 pi] and the line element ``dl`` (K,) [m].
    """
    import jax.numpy as jnp

    L = edges.length_scale
    a = eval_points(x, w, edges.tab_a, L)
    b = eval_points(x, w, edges.tab_b, L)
    duv = jnp.asarray(edges.duv)
    t3 = a.ru * duv[:, :1] + a.rv * duv[:, 1:]
    sp = jnp.sqrt(jnp.sum(t3 * t3, -1) + 1e-300)
    t = t3 / sp[:, None]
    b1 = jnp.asarray(edges.side_a)[:, None] * jnp.cross(a.n, t)
    free = jnp.asarray(edges.free)
    b2_face = jnp.asarray(edges.side_b)[:, None] * jnp.cross(b.n, t)
    # free rim: a half plane, the "second face" is the back of the same sheet
    b2 = jnp.where(free[:, None], b1, b2_face)
    n2 = jnp.where(free[:, None], -a.n, b.n)
    ang = jnp.arctan2(jnp.sum(b2 * a.n, -1), jnp.sum(b2 * b1, -1))
    alpha = jnp.where(free, 2 * jnp.pi, jnp.mod(ang, 2 * jnp.pi))
    dl = sp * jnp.asarray(edges.wq)
    if edges.gain is not None:
        dl = dl * jnp.asarray(edges.gain)
    return dict(r=a.r, t=t, b1=b1, b2=b2, n1=a.n, n2=n2, alpha=alpha, dl=dl, free=free)


def classify_edges(edges: FeatureEdges, nose: Sequence[float] = (-1.0, 0.0, 0.0), up: Sequence[float] = (0.0, 0.0, 1.0)):
    """Label every edge "leading", "trailing", "chine" or "tip" from the way its
    wedge opens relative to the flight direction. ``nose`` points from tail to nose."""
    nose = np.asarray(nose, float) / np.linalg.norm(nose)
    up = np.asarray(up, float) / np.linalg.norm(up)
    for e in edges.info:
        t = np.asarray(e["tangent"])
        out = -np.asarray(e["inward_a"])  # away from face A, i.e. out of the wedge (roughly)
        out = out - t * (out @ t)
        out = out / max(np.linalg.norm(out), 1e-12)
        along = abs(t @ nose)
        fwd = out @ nose
        if along > 0.94:  # edge runs nose to tail
            e["family"] = "chine" if abs(out @ up) < 0.7 else "tip"
        elif fwd > 0.3:
            e["family"] = "leading"
        elif fwd < -0.3:
            e["family"] = "trailing"
        else:
            e["family"] = "chine"
        e["sweep_deg"] = float(np.degrees(np.arcsin(np.clip(along, 0.0, 1.0))))
    return edges
