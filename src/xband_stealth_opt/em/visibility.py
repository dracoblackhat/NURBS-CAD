"""Self-occlusion (shadowing of one part of the body by another).

For every look direction the surface is rendered into a depth buffer: a
``res x res`` image, seen from the radar, that keeps the depth of the nearest
surface in each pixel. A quadrature node is visible when nothing in its pixel
is closer to the radar than the node itself (within a slope-scaled bias, the
usual shadow-map remedy for surfaces seen at a glancing angle).

The occluders are a coarse, wavelength-independent sampling of the same exact
NURBS surfaces (spacing half a pixel), so cost and memory do not grow with
frequency. The mask is piecewise constant in the shape: it is refreshed every
time the solver is called but carries no gradient (``stop_gradient``).
"""

from __future__ import annotations

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from .. import _config  # noqa: F401

__all__ = ["look_frame", "depth_buffer", "visible"]


def look_frame(d):
    """Orthonormal (a, b) perpendicular to the unit look vector ``d``."""
    ref = jnp.where(jnp.abs(d[2]) > 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 1.0]))
    a = jnp.cross(ref, d)
    a = a / jnp.linalg.norm(a)
    return a, jnp.cross(d, a)


def _pixel(r, a, b, center, pix, res):
    q = r - center
    ix = jnp.clip(jnp.floor(q @ a / pix + 0.5 * res), 0, res - 1).astype(jnp.int32)
    iy = jnp.clip(jnp.floor(q @ b / pix + 0.5 * res), 0, res - 1).astype(jnp.int32)
    return ix * res + iy


def depth_buffer(pts, valid, d, center, pix, res: int):
    """Front-most occluder in every pixel seen from direction ``d`` (towards
    the radar). Returns its depth (res * res,) and its index into ``pts``
    (-1 where the pixel is empty). ``pts`` (Q, 3), ``valid`` (Q,) bool."""
    a, b = look_frame(d)
    depth = jnp.where(valid, (pts - center) @ d, -jnp.inf)
    px = _pixel(pts, a, b, center, pix, res)
    zbuf = jnp.full((res * res,), -jnp.inf).at[px].max(depth)
    front = valid & (depth >= zbuf[px])
    ids = jnp.where(front, jnp.arange(pts.shape[0], dtype=jnp.int32), -1)
    ibuf = jnp.full((res * res,), -1, dtype=jnp.int32).at[px].max(ids)
    return zbuf, ibuf


def visible(r, n, d, pts, nrm, zbuf, ibuf, center, pix, res: int, soft: float = 0.5):
    """Visibility in [0, 1] of points ``r`` (P, 3) with normals ``n`` seen from
    direction ``d``; 1 = nothing in front. Constant with respect to the shape.

    The front-most occluder of the pixel is extended as its tangent plane to
    the exact lateral position of the tested point, so a point is never
    hidden by its own surface, even at glancing angles.
    """
    r = jax.lax.stop_gradient(r)
    n = jax.lax.stop_gradient(n)
    a, b = look_frame(d)
    px = _pixel(r, a, b, center, pix, res)
    i = ibuf[px]
    ps, ns = pts[jnp.maximum(i, 0)], nrm[jnp.maximum(i, 0)]
    nd_raw = ns @ d
    nd = jnp.where(jnp.abs(nd_raw) < 0.05, 0.05 * jnp.where(nd_raw < 0, -1.0, 1.0), nd_raw)
    # depth of the occluder's tangent plane at the lateral position of r
    plane = (ps - center) @ d - jnp.sum(ns * (r - ps - ((r - ps) @ d)[:, None] * d[None, :]), -1) / nd
    hidden = jnp.where(i >= 0, plane - (r - center) @ d, -jnp.inf)  # > 0: something is closer to the radar
    c = jnp.abs(n @ d)
    tan = jnp.sqrt(jnp.maximum(1.0 - c * c, 0.0)) / jnp.maximum(c, 1e-3)
    # The tangent-plane extension is wrong to second order, and that error
    # grows like 1 / cos^3 for an occluder seen edge-on, so glancing occluders
    # (silhouette slivers) are given a wide berth.
    graze = jnp.minimum(0.02 / jnp.maximum(jnp.abs(nd_raw), 1e-3) ** 3, 200.0)
    bias = pix * (1.0 + 0.25 * jnp.minimum(tan, 8.0) + graze)
    return jnp.clip(1.0 - (hidden - bias) / (soft * pix), 0.0, 1.0)
