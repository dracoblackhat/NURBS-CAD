"""Differentiable evaluation of exact NURBS surfaces in JAX.

Positions r(u, v), tangents r_u, r_v (and optionally second derivatives),
unit normals and area Jacobians come straight from the B-spline basis and the
rational quotient rule. There is no faceting: gradients with respect to the
control points are exact.

Two table layouts share one core:

* :class:`GridTable`  tensor-product tiles of quadrature nodes (surface integrals)
* :class:`PointTable` arbitrary (u, v) lists (feature edges, checks, constraints)

Tables are NumPy and constant while knots, weights and trims do not change.
The control points enter as the packed ``(N, 3)`` array of
:func:`xband_stealth_opt.cad.nurbs.pack_control_points`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import jax.numpy as jnp  # noqa: E402
import numpy as np

from .. import _config  # noqa: F401  (float64)
from .basis import pad_window, windowed_basis  # noqa: E402

__all__ = [
    "ControlLayout",
    "GridTable",
    "PointTable",
    "SurfacePoints",
    "control_layout",
    "point_table",
    "eval_grid",
    "eval_points",
]


@dataclass
class ControlLayout:
    """Where every patch lives in the packed control-point array."""

    offsets: np.ndarray  # (n_patches,) start of each patch
    shapes: np.ndarray  # (n_patches, 2) (nu, nv)
    weights: np.ndarray  # (N,) NURBS weights in packed order
    reversed: np.ndarray  # (n_patches,) face orientation flags
    width: int  # max degree + 1 over all patches and both directions

    @property
    def n_ctrl(self) -> int:
        return int(self.weights.shape[0])


def control_layout(patches: Sequence) -> ControlLayout:
    patches = getattr(patches, "patches", patches)
    shapes = np.array([p.ctrlpts.shape[:2] for p in patches], dtype=np.int64)
    sizes = shapes[:, 0] * shapes[:, 1]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    weights = np.concatenate([np.asarray(p.weights, float).reshape(-1) for p in patches])
    rev = np.array([bool(p.reversed) for p in patches])
    width = 1 + max(max(int(p.degree_u), int(p.degree_v)) for p in patches)
    return ControlLayout(offsets, shapes, weights, rev, width)


def direction_tables(patch, layout: ControlLayout, k: int, u, v, nder: int = 2):
    """Windowed tables of patch ``k`` at 1-D parameter arrays ``u`` and ``v``.

    Returns ``iu`` (Qu, W), ``bu`` (3, Qu, W), ``iv`` (Qv, W), ``bv`` (3, Qv, W).
    ``iu`` already holds ``offset + i * nv`` so that ``iu + iv`` is the packed
    control-point index.
    """
    nv = int(layout.shapes[k, 1])
    iu, bu = windowed_basis(patch.knots_u, patch.mults_u, patch.degree_u, patch.periodic_u, u, nder)
    iv, bv = windowed_basis(patch.knots_v, patch.mults_v, patch.degree_v, patch.periodic_v, v, nder)
    iu, bu = pad_window(iu, bu, layout.width)
    iv, bv = pad_window(iv, bv, layout.width)
    full = np.zeros((3,) + bu.shape[1:])
    full[: bu.shape[0]] = bu
    bu = full
    full = np.zeros((3,) + bv.shape[1:])
    full[: bv.shape[0]] = bv
    bv = full
    return (int(layout.offsets[k]) + iu * nv), bu, iv, bv


class GridTable(NamedTuple):
    """A batch of ``T`` tensor-product tiles of ``Tu x Tv`` nodes."""

    iu: np.ndarray  # (T, Tu, W) int
    bu: np.ndarray  # (T, 3, Tu, W) value, d/du, d2/du2
    iv: np.ndarray  # (T, Tv, W)
    bv: np.ndarray  # (T, 3, Tv, W)
    wq: np.ndarray  # (T, Tu, Tv) Gauss weight * parameter cell size * trim mask (0 = padding)
    sign: np.ndarray  # (T,) +1 / -1 face orientation
    pid: np.ndarray  # (T,) patch index


class PointTable(NamedTuple):
    """``K`` scattered surface points."""

    iu: np.ndarray  # (K, W)
    bu: np.ndarray  # (3, K, W)
    iv: np.ndarray  # (K, W)
    bv: np.ndarray  # (3, K, W)
    sign: np.ndarray  # (K,)
    pid: np.ndarray  # (K,)


class SurfacePoints(NamedTuple):
    r: jnp.ndarray  # (..., 3) position [m]
    n: jnp.ndarray  # (..., 3) outward unit normal
    J: jnp.ndarray  # (...,) |r_u x r_v| [m^2 per unit parameter area]
    ru: jnp.ndarray  # (..., 3)
    rv: jnp.ndarray  # (..., 3)
    ruu: Optional[jnp.ndarray] = None
    ruv: Optional[jnp.ndarray] = None
    rvv: Optional[jnp.ndarray] = None


def point_table(patches, layout: ControlLayout, pid, u, v) -> PointTable:
    """Tables for scattered points: point ``k`` lies on patch ``pid[k]`` at ``(u[k], v[k])``."""
    patches = getattr(patches, "patches", patches)
    pid = np.asarray(pid, dtype=np.int64)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    K, W = len(pid), layout.width
    iu = np.zeros((K, W), np.int64)
    iv = np.zeros((K, W), np.int64)
    bu = np.zeros((3, K, W))
    bv = np.zeros((3, K, W))
    for k in np.unique(pid):
        m = pid == k
        a, b, c, d = direction_tables(patches[k], layout, int(k), u[m], v[m])
        iu[m], bu[:, m], iv[m], bv[:, m] = a, b, c, d
    sign = np.where(layout.reversed[pid], -1.0, 1.0)
    return PointTable(iu, bu, iv, bv, sign, pid)


def _finish(A, W, sign, scale, second):
    """Rational quotient rule. ``A[d]`` / ``W[d]`` are the homogeneous sums for
    the derivative orders d = (0,0), (1,0), (0,1), [(2,0), (1,1), (0,2)]."""
    w = W[0][..., None]
    S = A[0] / w
    Su = (A[1] - W[1][..., None] * S) / w
    Sv = (A[2] - W[2][..., None] * S) / w
    c = jnp.cross(Su, Sv)
    J = jnp.sqrt(jnp.sum(c * c, -1) + 1e-300)
    n = sign[..., None] * c / J[..., None]
    L = scale
    if not second:
        return SurfacePoints(S * L, n, J * L * L, Su * L, Sv * L)
    Suu = (A[3] - 2 * W[1][..., None] * Su - W[3][..., None] * S) / w
    Suv = (A[4] - W[1][..., None] * Sv - W[2][..., None] * Su - W[4][..., None] * S) / w
    Svv = (A[5] - 2 * W[2][..., None] * Sv - W[5][..., None] * S) / w
    return SurfacePoints(S * L, n, J * L * L, Su * L, Sv * L, Suu * L, Suv * L, Svv * L)


_ORDERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))


def eval_grid(x, w, iu, bu, iv, bv, sign, scale: float = 1.0, second: bool = False) -> SurfacePoints:
    """One tile: ``iu`` (Tu, W), ``bu`` (3, Tu, W), ``iv`` (Tv, W), ``bv`` (3, Tv, W),
    ``sign`` scalar. Fields have shape (Tu, Tv, ...). ``vmap`` over tiles."""
    idx = iu[:, :, None, None] + iv[None, None, :, :]  # (Tu, W, Tv, W)
    wt = w[idx]
    Pw = x[idx] * wt[..., None]
    orders = _ORDERS if second else _ORDERS[:3]
    A = [jnp.einsum("ar,bs,arbsc->abc", bu[i], bv[j], Pw) for i, j in orders]
    Wd = [jnp.einsum("ar,bs,arbs->ab", bu[i], bv[j], wt) for i, j in orders]
    return _finish(A, Wd, jnp.broadcast_to(sign, Wd[0].shape), scale, second)


def eval_points(x, w, tab: PointTable, scale: float = 1.0, second: bool = False) -> SurfacePoints:
    """Scattered points, fields of shape (K, ...)."""
    iu, bu, iv, bv = (jnp.asarray(a) for a in (tab.iu, tab.bu, tab.iv, tab.bv))
    idx = iu[:, :, None] + iv[:, None, :]  # (K, W, W)
    wt = jnp.asarray(w)[idx]
    Pw = jnp.asarray(x)[idx] * wt[..., None]
    orders = _ORDERS if second else _ORDERS[:3]
    A = [jnp.einsum("kr,ks,krsc->kc", bu[i], bv[j], Pw) for i, j in orders]
    Wd = [jnp.einsum("kr,ks,krs->k", bu[i], bv[j], wt) for i, j in orders]
    return _finish(A, Wd, jnp.asarray(tab.sign), scale, second)
