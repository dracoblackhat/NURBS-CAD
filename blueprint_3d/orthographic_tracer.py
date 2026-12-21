"""Orthographic 3-view blueprint calibration and smooth 2D spline tracing.

Conventions
-----------
* Views map to Cartesian planes: TOP = XY, SIDE = XZ, FRONT = YZ. A view's
  2D coordinates are ``(a, b)`` along its two axes in that order
  (e.g. SIDE -> (x, z)).
* Pixels are ``(u, v)``: ``u`` = column (right), ``v`` = row (down), as in
  every image library. Calibration flips ``v`` so image-up is ``+b``.
* ``mirror_axis`` names the coordinate that is negated by the symmetry, i.e.
  the normal of the symmetry plane: ``mirror_axis="y"`` means symmetric about
  ``y = mirror_offset``. Users give control points on the positive side only.
* Mirrored curves are built as ONE uniform B-spline over a reflection-symmetric
  control polygon, so the curve is C2 (hence G2) where it crosses the
  centreline, and crosses it perpendicularly.
"""

from __future__ import annotations

import enum
import io
import os
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import brentq

Axis = Literal["x", "y", "z"]
Unit = Literal["m", "mm"]
Point2 = Tuple[float, float]

_UNIT_TO_M = {"m": 1.0, "mm": 1e-3}
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def unit_factor(src: Unit, dst: Unit) -> float:
    """Multiply a length in ``src`` by this to get ``dst``."""
    return _UNIT_TO_M[src] / _UNIT_TO_M[dst]


class ViewName(str, enum.Enum):
    TOP = "top"  # XY plane (looking down -Z)
    SIDE = "side"  # XZ plane (looking along Y)
    FRONT = "front"  # YZ plane (looking along X)


VIEW_AXES: Dict[ViewName, Tuple[Axis, Axis]] = {
    ViewName.TOP: ("x", "y"),
    ViewName.SIDE: ("x", "z"),
    ViewName.FRONT: ("y", "z"),
}


def view_axes(view: ViewName) -> Tuple[Axis, Axis]:
    return VIEW_AXES[ViewName(view)]


def depth_axis(view: ViewName) -> Axis:
    a, b = view_axes(view)
    return ({"x", "y", "z"} - {a, b}).pop()  # type: ignore[return-value]


def lift_to_3d(view: ViewName, pts2d, depth: float = 0.0) -> np.ndarray:
    """Embed view-plane points (N,2) into 3D (N,3) at ``depth`` on the normal axis."""
    pts2d = np.atleast_2d(np.asarray(pts2d, float))
    a, b = view_axes(view)
    out = np.full((len(pts2d), 3), float(depth))
    out[:, _AXIS_INDEX[a]] = pts2d[:, 0]
    out[:, _AXIS_INDEX[b]] = pts2d[:, 1]
    return out


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


class Calibration(BaseModel):
    """Two-point similarity calibration: pixels -> view-plane world coordinates.

    ``world = a * z + b`` in complex form with ``z = u - i v`` (or ``-u - i v``
    when ``flip_horizontal``). Two point pairs fix scale, in-plane rotation
    (scanned/skewed sheets) and origin exactly.
    """

    model_config = ConfigDict(frozen=True)

    p1_px: Point2
    p2_px: Point2
    p1_world: Point2
    p2_world: Point2
    unit: Unit = "mm"
    flip_horizontal: bool = False

    @model_validator(mode="after")
    def _check(self):
        if np.hypot(*np.subtract(self.p1_px, self.p2_px)) < 1e-9:
            raise ValueError("calibration pixel points coincide")
        if np.hypot(*np.subtract(self.p1_world, self.p2_world)) < 1e-12:
            raise ValueError("calibration world points coincide")
        return self

    # complex helpers
    def _z(self, px) -> np.ndarray:
        px = np.atleast_2d(np.asarray(px, float))
        s = -1.0 if self.flip_horizontal else 1.0
        return s * px[:, 0] - 1j * px[:, 1]

    def _coeffs(self) -> Tuple[complex, complex]:
        z1, z2 = self._z([self.p1_px, self.p2_px])
        w1 = complex(*self.p1_world)
        w2 = complex(*self.p2_world)
        a = (w2 - w1) / (z2 - z1)
        return a, w1 - a * z1

    @property
    def scale(self) -> float:
        """World units (``self.unit``) per pixel."""
        return float(abs(self._coeffs()[0]))

    @property
    def rotation_deg(self) -> float:
        return float(np.degrees(np.angle(self._coeffs()[0])))

    def px_to_world(self, px, unit: Optional[Unit] = None) -> np.ndarray:
        a, b = self._coeffs()
        w = a * self._z(px) + b
        f = unit_factor(self.unit, unit) if unit else 1.0
        return np.stack([w.real, w.imag], axis=1) * f

    def world_to_px(self, pts, unit: Optional[Unit] = None) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        if unit:
            pts = pts * unit_factor(unit, self.unit)
        a, b = self._coeffs()
        z = (pts[:, 0] + 1j * pts[:, 1] - b) / a
        s = -1.0 if self.flip_horizontal else 1.0
        return np.stack([s * z.real, -z.imag], axis=1)

    @classmethod
    def from_scale(
        cls,
        p1_px: Point2,
        p2_px: Point2,
        distance: float,
        origin_px: Point2,
        unit: Unit = "mm",
        flip_horizontal: bool = False,
    ) -> "Calibration":
        """Axis-aligned calibration from a known distance between two pixels
        (e.g. a scale bar or known length) plus the pixel of the world origin."""
        d_px = float(np.hypot(*np.subtract(p1_px, p2_px)))
        if d_px < 1e-9 or distance <= 0:
            raise ValueError("need two distinct pixels and a positive distance")
        k = distance / d_px
        s = -1.0 if flip_horizontal else 1.0
        o = np.asarray(origin_px, float)
        w = lambda p: (s * k * (p[0] - o[0]), -k * (p[1] - o[1]))  # noqa: E731
        return cls(
            p1_px=tuple(o), p2_px=tuple(o + [100.0, 100.0]),
            p1_world=(0.0, 0.0), p2_world=w(o + [100.0, 100.0]),
            unit=unit, flip_horizontal=flip_horizontal,
        )

    def with_origin(self, origin_px: Point2, origin_world: Point2 = (0.0, 0.0)) -> "Calibration":
        """Same scale/rotation, translated so ``origin_px`` maps to ``origin_world``."""
        shift = np.asarray(origin_world, float) - self.px_to_world(origin_px)[0]
        return self.model_copy(
            update=dict(
                p1_world=tuple(np.asarray(self.p1_world) + shift),
                p2_world=tuple(np.asarray(self.p2_world) + shift),
            )
        )


# --------------------------------------------------------------------------- #
# Reference images
# --------------------------------------------------------------------------- #


class ReferenceImage(BaseModel):
    """A blueprint raster. ``pixels`` is grayscale float in [0, 1] (not serialised)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Optional[str] = None
    format: Literal["png", "jpg", "svg", "array"]
    width_px: int
    height_px: int
    pixels: Optional[np.ndarray] = Field(default=None, exclude=True, repr=False)

    @classmethod
    def load(cls, path: str, svg_scale: float = 1.0) -> "ReferenceImage":
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        fmt = {"png": "png", "jpg": "jpg", "jpeg": "jpg", "svg": "svg"}.get(ext)
        if fmt is None:
            raise ValueError(f"unsupported blueprint format: {path!r} (PNG/JPG/SVG)")
        from PIL import Image

        if fmt == "svg":
            try:
                import cairosvg
            except ImportError as e:  # pragma: no cover
                raise ImportError("SVG blueprints need `pip install cairosvg`") from e
            png = cairosvg.svg2png(url=str(path), scale=svg_scale, background_color="white")
            img = Image.open(io.BytesIO(png))
        else:
            img = Image.open(path)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        gray = np.asarray(img.convert("L"), dtype=float) / 255.0
        return cls(path=str(path), format=fmt, width_px=gray.shape[1], height_px=gray.shape[0], pixels=gray)

    @classmethod
    def from_array(cls, arr) -> "ReferenceImage":
        arr = np.asarray(arr, float)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        if arr.max() > 1.0:
            arr = arr / 255.0
        return cls(format="array", width_px=arr.shape[1], height_px=arr.shape[0], pixels=arr)

    def gray(self) -> np.ndarray:
        if self.pixels is None:
            if self.path is None:
                raise ValueError("image has no pixels and no path")
            self.pixels = ReferenceImage.load(self.path).pixels
        return self.pixels


# --------------------------------------------------------------------------- #
# Spline curves
# --------------------------------------------------------------------------- #


class Spline2D(BaseModel):
    """Non-rational B-spline (NURBS with unit weights) in a view plane.

    Closed curves are periodic (C^{k-1} across the seam); ``knots`` is the full
    (possibly unclamped) knot vector and ``domain = (t[k], t[-k-1])``.
    """

    degree: int
    knots: List[float]
    ctrlpts: List[Point2]
    periodic: bool
    view: Optional[ViewName] = None

    def bspline(self) -> BSpline:
        return BSpline(
            np.asarray(self.knots), np.asarray(self.ctrlpts), self.degree,
            extrapolate="periodic" if self.periodic else False,
        )

    @property
    def domain(self) -> Tuple[float, float]:
        k = self.degree
        return float(self.knots[k]), float(self.knots[-k - 1])

    def __call__(self, t, nu: int = 0) -> np.ndarray:
        return self.bspline()(np.asarray(t, float), nu=nu)

    def sample(self, n: int = 200) -> np.ndarray:
        t0, t1 = self.domain
        return self(np.linspace(t0, t1, n, endpoint=not self.periodic))

    def curvature(self, t) -> np.ndarray:
        d1, d2 = self(t, 1), self(t, 2)
        cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
        return cross / np.linalg.norm(d1, axis=-1) ** 3

    def to_3d(self, depth: float = 0.0, view: Optional[ViewName] = None) -> dict:
        """Planar 3D curve data (degree, knots, ctrlpts (n,3)) for the 3D pipeline."""
        v = view or self.view
        if v is None:
            raise ValueError("view needed to lift a 2D curve into 3D")
        return dict(degree=self.degree, knots=list(self.knots), ctrlpts=lift_to_3d(v, self.ctrlpts, depth))

    def geomdl_param(self, t):
        """geomdl normalises the full knot vector to [0, 1]; map our ``t`` to it."""
        return (np.asarray(t, float) - self.knots[0]) / (self.knots[-1] - self.knots[0])

    def to_geomdl(self):
        """geomdl curve; evaluate at ``geomdl_param(t)`` (identity for open curves)."""
        from geomdl import BSpline as GB

        c = GB.Curve()
        c.degree = self.degree
        c.ctrlpts = [list(p) for p in self.ctrlpts]
        c.knotvector = list(self.knots)
        return c


def _uniform_closed(P: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    N = len(P)
    return np.arange(N + 2 * p + 1, dtype=float), np.vstack([P, P[:p]])


def _uniform_open(N: int, p: int) -> np.ndarray:
    inner = np.linspace(0.0, 1.0, N - p + 1)[1:-1]
    return np.concatenate([np.zeros(p + 1), inner, np.ones(p + 1)])


def _chord_params(P: np.ndarray, closed: bool) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    if np.any(d < 1e-12):
        raise ValueError("consecutive duplicate points")
    s = np.concatenate([[0.0], np.cumsum(d)])
    return s / s[-1]


class SplineContour(BaseModel):
    """User-editable traced contour in one view.

    With ``mirror_axis`` set, ``control_points`` are the positive half only;
    the full curve is the mirrored, G2-continuous whole. ``mode="control"``
    treats points as B-spline control points; ``"interpolate"`` passes the
    curve through them.
    """

    view: ViewName
    control_points: List[Point2]
    degree: int = Field(3, ge=1, le=7)
    closed: bool = True
    mode: Literal["control", "interpolate"] = "control"
    mirror_axis: Optional[Axis] = None
    mirror_offset: float = 0.0
    label: Optional[str] = None

    @model_validator(mode="after")
    def _check(self):
        P = np.asarray(self.control_points, float)
        if P.ndim != 2 or P.shape[1] != 2:
            raise ValueError("control_points must be (N, 2)")
        if self.mirror_axis is not None:
            axes = view_axes(self.view)
            if self.mirror_axis not in axes:
                raise ValueError(f"mirror_axis {self.mirror_axis!r} is not in the {self.view.value} plane {axes}")
            s = P[:, self._k] - self.mirror_offset
            if np.any(s < -self._tol):
                raise ValueError("mirrored contours take control points on the positive half-plane only")
        if len(self.full_points()) < self.degree + 1:
            raise ValueError(f"need at least {self.degree + 1} points (after mirroring) for degree {self.degree}")
        return self

    @property
    def _k(self) -> int:
        return view_axes(self.view).index(self.mirror_axis) if self.mirror_axis else -1

    @property
    def _tol(self) -> float:
        P = np.asarray(self.control_points, float)
        return 1e-9 * max(1.0, float(np.abs(P).max()) if P.size else 1.0)

    def reflect(self, pts) -> np.ndarray:
        R = np.array(pts, float, copy=True)
        R[..., self._k] = 2.0 * self.mirror_offset - R[..., self._k]
        return R

    def _on_line(self, p) -> bool:
        return abs(p[self._k] - self.mirror_offset) <= self._tol

    def full_points(self) -> np.ndarray:
        """Full point list (control polygon or through-points) after mirroring."""
        Q = np.asarray(self.control_points, float)
        if self.mirror_axis is None:
            return Q
        R = self.reflect(Q)[::-1]  # R(Qn) ... R(Q0)
        if self.closed:
            keep = np.ones(len(R), bool)
            keep[0] = not self._on_line(Q[-1])
            keep[-1] = not self._on_line(Q[0])
            return np.vstack([Q, R[keep]])
        # open: mirrored copy joins at Q0
        return np.vstack([R[:-1] if self._on_line(Q[0]) else R, Q])

    def curve(self) -> Spline2D:
        P, p = self.full_points(), self.degree
        if self.mode == "control":
            if self.closed:
                t, c = _uniform_closed(P, p)
            else:
                t, c = _uniform_open(len(P), p), P
        else:
            u = _chord_params(P, self.closed)
            if self.closed:
                b = make_interp_spline(u, np.vstack([P, P[:1]]), k=p, bc_type="periodic")
            else:
                b = make_interp_spline(u, P, k=p)
            t, c = b.t, b.c
            if self.closed:  # scipy pads periodic coefficients to len(t)-k-1 already
                c = c[: len(t) - p - 1]
        return Spline2D(
            degree=p, knots=[float(x) for x in t], ctrlpts=[tuple(map(float, q)) for q in c],
            periodic=self.closed, view=self.view,
        )

    # --- manual refinement ------------------------------------------------ #
    def with_control_point(self, i: int, xy: Point2) -> "SplineContour":
        pts = list(self.control_points)
        pts[i] = tuple(map(float, xy))
        return SplineContour.model_validate({**self.model_dump(), "control_points": pts})

    def insert_control_point(self, i: int, xy: Point2) -> "SplineContour":
        pts = list(self.control_points)
        pts.insert(i, tuple(map(float, xy)))
        return SplineContour.model_validate({**self.model_dump(), "control_points": pts})

    def delete_control_point(self, i: int) -> "SplineContour":
        pts = list(self.control_points)
        del pts[i]
        return SplineContour.model_validate({**self.model_dump(), "control_points": pts})


class MirrorCrossing(BaseModel):
    t: float
    point: Point2
    tangent_angle_error_deg: float  # deviation from perpendicular to the centreline
    curvature_jump: float  # |k(t+h) - k(t-h)| / max(|k|, 1/extent)
    curvature: float


def mirror_continuity(contour: SplineContour, h: float = 1e-6) -> List[MirrorCrossing]:
    """Measure G1/G2 quality where a mirrored curve crosses its centreline."""
    if contour.mirror_axis is None:
        return []
    s = contour.curve()
    k, off = contour._k, contour.mirror_offset
    t0, t1 = s.domain
    tt = np.linspace(t0, t1, 4001)
    f = s(tt)[:, k] - off
    ext = float(np.ptp(s.sample(400), axis=0).max())
    out = []
    for i in np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) <= 0)[0]:
        if f[i] == 0 and i > 0 and f[i - 1] == 0:
            continue
        ts = tt[i] if f[i] == 0 else brentq(lambda t: s(t)[k] - off, tt[i], tt[i + 1], xtol=1e-13)
        if any(abs(ts - c.t) < 1e-9 for c in out):
            continue
        d1 = s(ts, 1)
        normal = np.zeros(2)
        normal[k] = 1.0
        ang = np.degrees(np.arccos(min(1.0, abs(d1 @ normal) / np.linalg.norm(d1))))
        hh = h * (t1 - t0)
        ka, kb = s.curvature(ts - hh), s.curvature(ts + hh)
        out.append(MirrorCrossing(
            t=float(ts), point=tuple(map(float, s(ts))), tangent_angle_error_deg=float(ang),
            curvature_jump=float(abs(kb - ka) / max(abs(ka), abs(kb), 1.0 / ext)),
            curvature=float(s.curvature(ts)),
        ))
    return out


# --------------------------------------------------------------------------- #
# Least-squares spline fitting (for auto-trace)
# --------------------------------------------------------------------------- #


def _design(x, t, p, n_ctrl, periodic) -> np.ndarray:
    A = BSpline.design_matrix(x, t, p, extrapolate=periodic).toarray()
    if periodic:  # fold wrapped columns
        A[:, : A.shape[1] - n_ctrl] += A[:, n_ctrl:]
        A = A[:, :n_ctrl]
    return A


def _half_chain(pts: np.ndarray, k: int, off: float) -> np.ndarray:
    """Longest run of a closed polyline on the positive side of the line,
    with interpolated crossing points at both ends."""
    s = pts[:, k] - off
    n = len(pts)
    neg = np.nonzero(s < 0)[0]
    if len(neg) == 0 or np.all(s < 0):
        raise ValueError("contour does not cross the mirror centreline; check origin alignment")
    start = (neg[-1] + 1) % n
    P, S = np.roll(pts, -start, axis=0), np.roll(s, -start)
    runs, cur = [], None
    for i in range(n):
        if S[i] >= 0:
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    a, b = max(runs, key=lambda r: r[1] - r[0])

    def cross(i, j):
        w = S[i] / (S[i] - S[j])
        q = P[i] + w * (P[j] - P[i])
        q[k] = off
        return q

    chain = [cross(a - 1, a), *P[a : b + 1], cross(b, (b + 1) % n)]
    chain = np.asarray(chain)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(chain, axis=0), axis=1) > 1e-12])
    return chain[keep]


def _refine_params(u, data, t, c, p, periodic, lo, hi):
    """One Newton step of point projection (Hoschek parameter correction)."""
    b = BSpline(t, c, p, extrapolate="periodic" if periodic else False)
    r = b(u) - data
    d1, d2 = b(u, 1), b(u, 2)
    den = np.einsum("ij,ij->i", d1, d1) + np.einsum("ij,ij->i", r, d2)
    du = -np.einsum("ij,ij->i", r, d1) / np.where(np.abs(den) > 1e-15, den, np.inf)
    du = np.clip(du, -0.5, 0.5)
    u = u + du
    if periodic:
        return (u - lo) % (hi - lo) + lo
    return np.clip(u, lo, hi - 1e-12)


def fit_contour(
    points,
    view: ViewName,
    n_ctrl: int = 12,
    degree: int = 3,
    closed: bool = True,
    mirror_axis: Optional[Axis] = None,
    mirror_offset: float = 0.0,
    label: Optional[str] = None,
    iterations: int = 8,
) -> SplineContour:
    """Least-squares uniform B-spline fit of a dense 2D polyline.

    Chord-length parameters, refined by ``iterations`` rounds of point
    projection. With ``mirror_axis`` the fit is exactly symmetric: only the
    positive half of the data is used, and ``n_ctrl`` is the number of half
    control points (the first and last lie on the centreline).
    """
    pts = np.asarray(points, float)
    p = degree
    view = ViewName(view)
    if mirror_axis is None:
        N = n_ctrl
        if N < p + 1:
            raise ValueError(f"n_ctrl must be >= {p + 1}")
        if closed:
            if np.linalg.norm(pts[0] - pts[-1]) < 1e-12:
                pts = pts[:-1]
            u = _chord_params(pts, True)[:-1] * N + p
            t, lo, hi = np.arange(N + 2 * p + 1, dtype=float), float(p), float(N + p)
        else:
            u = _chord_params(pts, False)
            t, lo, hi = _uniform_open(N, p), 0.0, 1.0
            u = np.clip(u, lo, hi - 1e-12)
        for it in range(iterations + 1):
            Q = np.linalg.lstsq(_design(u, t, p, N, closed), pts, rcond=None)[0]
            if it < iterations:
                c = _uniform_closed(Q, p)[1] if closed else Q
                u = _refine_params(u, pts, t, c, p, closed, lo, hi)
        return SplineContour(view=view, control_points=[tuple(q) for q in Q], degree=p,
                             closed=closed, mode="control", label=label)

    if not closed:
        raise ValueError("mirrored fitting needs a closed contour")
    k = view_axes(view).index(mirror_axis)
    j = 1 - k
    half = _half_chain(pts, k, mirror_offset)
    n = n_ctrl - 1  # Q0..Qn, full polygon N = 2n
    if n < 2 or 2 * n < p + 1:
        raise ValueError("n_ctrl too small for a mirrored fit")
    N = 2 * n
    c0 = (p + 1) / 2.0  # parameter where the curve crosses at Q0
    full = np.vstack([half, _reflect(half[::-1][1:-1], k, mirror_offset)])
    sh = _chord_params(half, False)
    u = np.concatenate([c0 + sh * n, c0 + n + (1.0 - sh[::-1][1:-1]) * n])
    t, lo, hi = np.arange(N + 2 * p + 1, dtype=float), float(p), float(N + p)
    u = (u - lo) % N + lo
    # full polygon index i -> half index m(i); mirrored coordinate flips sign
    m = np.array([i if i <= n else N - i for i in range(N)])
    sgn = np.where(np.arange(N) <= n, 1.0, -1.0)
    S_plus = np.zeros((N, n + 1))
    S_plus[np.arange(N), m] = 1.0
    S_minus = S_plus * sgn[:, None]
    free = slice(1, n)  # Q0, Qn pinned on the centreline
    for it in range(iterations + 1):
        A = _design(u, t, p, N, True)
        Q = np.zeros((n + 1, 2))
        Q[:, j] = np.linalg.lstsq(A @ S_plus, full[:, j], rcond=None)[0]
        Q[free, k] = np.linalg.lstsq((A @ S_minus)[:, free], full[:, k] - mirror_offset, rcond=None)[0]
        Q[:, k] = np.maximum(Q[:, k], 0.0) + mirror_offset
        Q[[0, n], k] = mirror_offset
        if it < iterations:
            P = np.zeros((N, 2))
            P[:, j] = S_plus @ Q[:, j]
            P[:, k] = S_minus @ (Q[:, k] - mirror_offset) + mirror_offset
            u = _refine_params(u, full, t, _uniform_closed(P, p)[1], p, True, lo, hi)
    return SplineContour(view=view, control_points=[tuple(q) for q in Q], degree=p, closed=True,
                         mode="control", mirror_axis=mirror_axis, mirror_offset=mirror_offset, label=label)


def _reflect(pts, k, off):
    R = np.array(pts, float, copy=True)
    R[..., k] = 2 * off - R[..., k]
    return R


# --------------------------------------------------------------------------- #
# Automatic silhouette extraction
# --------------------------------------------------------------------------- #


def edge_map(image, method: Literal["canny", "opencv"] = "canny", sigma: float = 1.5) -> np.ndarray:
    """Boolean edge map of a blueprint (skimage Canny or OpenCV Canny)."""
    g = image.gray() if isinstance(image, ReferenceImage) else np.asarray(image, float)
    if method == "opencv":
        import cv2

        u8 = np.clip(g * 255, 0, 255).astype(np.uint8)
        u8 = cv2.GaussianBlur(u8, (0, 0), sigma)
        return cv2.Canny(u8, 50, 150) > 0
    from skimage.feature import canny

    return canny(g, sigma=sigma)


def extract_silhouette_px(
    image,
    level: Optional[float] = None,
    method: Literal["skimage", "opencv"] = "skimage",
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Largest closed high-contrast outline as pixel coords (N,2) ``(u, v)``."""
    g = image.gray() if isinstance(image, ReferenceImage) else np.asarray(image, float)
    from skimage.filters import gaussian, threshold_otsu

    gs = gaussian(g, sigma=blur_sigma) if blur_sigma > 0 else g
    if level is None:
        level = float(threshold_otsu(gs))
    border = np.concatenate([gs[0], gs[-1], gs[:, 0], gs[:, -1]])
    bg = float(np.median(border))
    if method == "opencv":
        import cv2

        mask = (gs < level) if bg >= level else (gs > level)
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            raise ValueError("no silhouette found")
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
        return c
    from skimage.measure import find_contours

    pad = np.pad(gs, 1, constant_values=bg)
    cs = [c - 1.0 for c in find_contours(pad, level) if np.allclose(c[0], c[-1])]
    if not cs:
        raise ValueError("no closed silhouette found")

    def area(c):
        x, y = c[:, 1], c[:, 0]
        return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2

    c = max(cs, key=area)[:-1]
    return np.stack([c[:, 1], c[:, 0]], axis=1)


def auto_trace(
    image,
    calibration: Calibration,
    view: ViewName,
    n_ctrl: int = 12,
    degree: int = 3,
    mirror_axis: Optional[Axis] = None,
    mirror_offset: float = 0.0,
    unit: Unit = "mm",
    level: Optional[float] = None,
    method: Literal["skimage", "opencv"] = "skimage",
    blur_sigma: float = 1.0,
    label: Optional[str] = None,
) -> SplineContour:
    """One-click trace: silhouette -> world coords -> editable spline contour."""
    px = extract_silhouette_px(image, level=level, method=method, blur_sigma=blur_sigma)
    world = calibration.px_to_world(px, unit=unit)
    return fit_contour(world, view, n_ctrl=n_ctrl, degree=degree, closed=True,
                       mirror_axis=mirror_axis, mirror_offset=mirror_offset, label=label)


# --------------------------------------------------------------------------- #
# Views and the 3-view set
# --------------------------------------------------------------------------- #


class BlueprintView(BaseModel):
    name: ViewName
    image: Optional[ReferenceImage] = None
    calibration: Optional[Calibration] = None
    contours: List[SplineContour] = Field(default_factory=list)

    @property
    def axes(self) -> Tuple[Axis, Axis]:
        return view_axes(self.name)

    @field_validator("contours")
    @classmethod
    def _same_view(cls, v, info):
        name = info.data.get("name")
        for c in v:
            if name is not None and c.view != name:
                raise ValueError(f"contour for {c.view.value} placed in {name.value} view")
        return v

    @classmethod
    def load(cls, name: ViewName, path: str, calibration: Optional[Calibration] = None, **kw) -> "BlueprintView":
        return cls(name=name, image=ReferenceImage.load(path, **kw), calibration=calibration)

    def px_to_world(self, px, unit: Unit = "mm") -> np.ndarray:
        if self.calibration is None:
            raise ValueError(f"{self.name.value} view is not calibrated")
        return self.calibration.px_to_world(px, unit=unit)


class BlueprintSet(BaseModel):
    """Three orthogonal reference views. All contour coordinates are in ``unit``."""

    unit: Unit = "mm"
    top: BlueprintView = Field(default_factory=lambda: BlueprintView(name=ViewName.TOP))
    side: BlueprintView = Field(default_factory=lambda: BlueprintView(name=ViewName.SIDE))
    front: BlueprintView = Field(default_factory=lambda: BlueprintView(name=ViewName.FRONT))

    @model_validator(mode="after")
    def _names(self):
        for attr in ("top", "side", "front"):
            if getattr(self, attr).name != ViewName(attr):
                raise ValueError(f"{attr} slot holds a {getattr(self, attr).name.value} view")
        return self

    def view(self, name: ViewName) -> BlueprintView:
        return getattr(self, ViewName(name).value)

    def load_image(self, name: ViewName, path: str, calibration: Optional[Calibration] = None, **kw) -> BlueprintView:
        v = self.view(name)
        v.image = ReferenceImage.load(path, **kw)
        if calibration is not None:
            v.calibration = calibration
        return v

    def calibrate(self, name: ViewName, calibration: Calibration) -> None:
        self.view(name).calibration = calibration

    def trace(self, name: ViewName, control_points, **kw) -> SplineContour:
        c = SplineContour(view=ViewName(name), control_points=control_points, **kw)
        self.view(name).contours.append(c)
        return c

    def auto_trace(self, name: ViewName, **kw) -> SplineContour:
        v = self.view(name)
        if v.image is None or v.calibration is None:
            raise ValueError(f"{v.name.value} view needs an image and a calibration")
        c = auto_trace(v.image, v.calibration, v.name, unit=self.unit, **kw)
        v.contours.append(c)
        return c

    def extents(self) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """Per view, per axis (min, max) of all its contours."""
        out = {}
        for name in ViewName:
            v = self.view(name)
            if not v.contours:
                continue
            pts = np.vstack([c.curve().sample(400) for c in v.contours])
            out[name.value] = {ax: (float(pts[:, i].min()), float(pts[:, i].max())) for i, ax in enumerate(v.axes)}
        return out

    def extent_mismatch(self) -> Dict[str, float]:
        """Largest disagreement in each shared axis's extent between views
        (x: top/side, y: top/front, z: side/front)."""
        ex = self.extents()
        res = {}
        for ax in ("x", "y", "z"):
            spans = [e[ax] for e in ex.values() if ax in e]
            if len(spans) >= 2:
                lo = [s[0] for s in spans]
                hi = [s[1] for s in spans]
                res[ax] = float(max(np.ptp(lo), np.ptp(hi)))
        return res
