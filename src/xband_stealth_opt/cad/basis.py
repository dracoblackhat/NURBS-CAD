"""B-spline basis tables (NumPy, built once per geometry topology).

The solver never evaluates a spline with a Python loop at run time. Every
evaluation point gets the ``p + 1`` basis values that are non-zero there, plus
the indices of the control points they multiply ("windowed" form). A surface
point is then one small gather and a weighted sum, with the same array shapes
for every patch of a model, so one compiled function serves the whole aircraft.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["dense_basis", "windowed_basis", "pad_window"]


def _flat_knots(knots, mults, p: int, periodic: bool):
    """-> (flat knot vector tau, pole index of every basis function)."""
    knots = np.asarray(knots, dtype=float)
    mults = np.asarray(mults, dtype=int)
    if not periodic:
        tau = np.repeat(knots, mults)
        return tau, np.arange(len(tau) - p - 1)
    # Periodic: unwrap to an open knot vector whose n + p basis functions map
    # onto poles i mod n (OpenCascade pole numbering, checked against
    # Geom_BSplineSurface.Value in the tests).
    T = knots[-1] - knots[0]
    flat = np.repeat(knots[:-1], mults[:-1])  # one period, n values
    n = len(flat)
    j = np.arange(-p, n + p + 1)
    tau = flat[j % n] + T * np.floor_divide(j, n)
    cols = (np.arange(-p, n) + p - int(mults[0]) + 1) % n
    return tau, cols


def _span(tau, p: int, t):
    m = len(tau) - p - 1  # number of basis functions
    s = np.searchsorted(tau, t, side="right") - 1
    return np.clip(s, p, m - 1)


def _local_basis(tau, p: int, t, nder: int = 2):
    """Non-zero basis functions and derivatives at ``t``.

    Returns ``span`` (Q,) and ``B`` (nder + 1, Q, p + 1) with
    ``B[d, a, r]`` = d-th derivative of N_{span[a] - p + r, p} at t[a].
    Cox-de Boor recursion on the local window, derivatives by the standard
    degree-lowering identity applied ``d`` times.
    """
    tau = np.asarray(tau, dtype=float)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    s = _span(tau, p, t)
    Q = len(t)

    def ratio(num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den != 0.0, num / den, 0.0)

    # tables[q] holds the degree-q values, shape (Q, q + 1), window ending at span
    tables = [np.ones((Q, 1))]
    for q in range(1, p + 1):
        prev = tables[-1]
        cur = np.zeros((Q, q + 1))
        for r in range(q + 1):
            i = s - q + r  # global index of this degree-q function
            if r >= 1:  # N_{i, q-1} is prev[:, r - 1]
                cur[:, r] += ratio((t - tau[i]) * prev[:, r - 1], tau[i + q] - tau[i])
            if r <= q - 1:  # N_{i+1, q-1} is prev[:, r]
                cur[:, r] += ratio((tau[i + q + 1] - t) * prev[:, r], tau[i + q + 1] - tau[i + 1])
        tables.append(cur)

    def lower(vals, q):
        """Derivative operator: degree q-1 window (Q, q) -> degree q window (Q, q + 1)."""
        out = np.zeros((Q, q + 1))
        for r in range(q + 1):
            i = s - q + r
            if r >= 1:
                out[:, r] += ratio(q * vals[:, r - 1], tau[i + q] - tau[i])
            if r <= q - 1:
                out[:, r] -= ratio(q * vals[:, r], tau[i + q + 1] - tau[i + 1])
        return out

    B = np.zeros((nder + 1, Q, p + 1))
    B[0] = tables[p]
    for d in range(1, nder + 1):
        if d > p:
            break
        vals = tables[p - d]
        for q in range(p - d + 1, p + 1):
            vals = lower(vals, q)
        B[d] = vals
    return s, B


def windowed_basis(knots, mults, p: int, periodic: bool, t, nder: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Windowed basis of one parametric direction of an OpenCascade-style
    B-spline (unique knots + multiplicities).

    Returns ``idx`` (Q, p + 1) pole indices and ``B`` (nder + 1, Q, p + 1).
    """
    tau, cols = _flat_knots(knots, mults, p, periodic)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    # keep the last point strictly inside the half-open last span
    t = np.minimum(t, tau[-p - 1] - 1e-13 * max(1.0, abs(tau[-p - 1] - tau[p])))
    t = np.maximum(t, tau[p])
    s, B = _local_basis(tau, p, t, nder)
    idx = cols[s[:, None] - p + np.arange(p + 1)[None, :]]
    return idx.astype(np.int64), B


def dense_basis(knots, mults, p: int, periodic: bool, t, nder: int = 1):
    """Dense (nder + 1, Q, n_poles) basis matrices (tests and small fits)."""
    idx, B = windowed_basis(knots, mults, p, periodic, t, nder)
    n = int(idx.max()) + 1
    _, cols = _flat_knots(knots, mults, p, periodic)
    n = max(n, int(cols.max()) + 1)
    out = np.zeros((B.shape[0], len(idx), n))
    rows = np.repeat(np.arange(len(idx)), p + 1)
    for d in range(B.shape[0]):
        np.add.at(out[d], (rows, idx.ravel()), B[d].ravel())
    return out


def pad_window(idx: np.ndarray, B: np.ndarray, width: int):
    """Pad a window to ``width`` columns with zero-valued entries so patches of
    different degree share one array shape."""
    have = idx.shape[-1]
    if have == width:
        return idx, B
    pad = width - have
    idx = np.concatenate([idx, np.repeat(idx[..., :1], pad, axis=-1)], axis=-1)
    B = np.concatenate([B, np.zeros(B.shape[:-1] + (pad,))], axis=-1)
    return idx, B
