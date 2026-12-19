"""Parametric smooth NURBS baseline objects.

Synthesises a closed, smooth single-patch NURBS body from a template name
and a few dimensions, as an alternative to importing a STEP/IGES file. The
result is a :class:`cad_io.CadModel`, so everything downstream (solvers,
optimiser, STEP export) treats it like an imported model::

    from cem_shape_opt import parametric_cad as pc
    m = pc.make_template("capsule", length=900, width=220, height=160)
    m = pc.make_template("lifting_body:length=1200,width=700,height_top=90,height_bottom=40")
    pc.export_template("teardrop", "baseline.step", length=800, diameter=180)
    print(pc.list_templates())

``sphere`` and ``ellipsoid`` are exact rational NURBS from OpenCascade. The
other templates share one construction (that of ``cad_io.make_default_shell``):
a bicubic patch that is periodic around the body axis (x) and clamped from
nose pole to tail pole, so the surface is C2 everywhere with G2 poles, has
no seams, and is a good start for the shape optimiser. Sections are
superellipses (``squareness`` 2 = ellipse, larger = flatter sides); the
templates differ in the radius profile along the axis. After construction
the control points are scaled per axis so the bounding box of the actual
surface matches the requested dimensions.

Dimensions are in model units (mm for the CLI and STEP export). The nose is
at x = 0, the tail at x = length, y spans the width, z the height.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .cad_io import CadModel, NurbsPatch, build_shape, export_step

__all__ = ["TEMPLATES", "Template", "make_template", "template_patches", "parse_template_spec", "list_templates",
           "export_template", "smooth_body"]


# --------------------------------------------------------------------------
# Generic body
# --------------------------------------------------------------------------


def _surface_bbox(patch: NurbsPatch, n: int = 6):
    from .shape_optimizer import _eval_np_grid, _uniform_params

    u, v = _uniform_params(patch, n)
    v = np.concatenate([[patch.knots_v[0]], v, [patch.knots_v[-1]]])
    S = _eval_np_grid(patch, u, v).reshape(-1, 3)
    return S.min(0), S.max(0)


def smooth_body(
    profile: Callable[[np.ndarray], np.ndarray],
    length: float,
    width: float,
    height: float,
    squareness: float = 2.0,
    height_top: Optional[float] = None,
    height_bottom: Optional[float] = None,
    n_around: int = 16,
    n_along: int = 13,
    degree: int = 3,
    fit_bbox: bool = True,
) -> List[NurbsPatch]:
    """Single-patch closed body with radius profile ``profile(t)`` in [0, 1]
    for the axial fraction t in [0, 1] (0 at both ends).

    ``height_top`` / ``height_bottom`` (measured from the axis plane z = 0)
    give an asymmetric section; by default both are ``height`` / 2.
    """
    if min(length, width, height) <= 0:
        raise ValueError("length, width and height must be positive")
    if squareness < 1.0:
        raise ValueError("squareness must be >= 1 (2 = elliptical sections)")
    if n_around < 8 or n_along < 7:
        raise ValueError("need n_around >= 8 and n_along >= 7")
    a = width / 2.0
    bt = height / 2.0 if height_top is None else float(height_top)
    bb = height / 2.0 if height_bottom is None else float(height_bottom)
    if bt <= 0 or bb <= 0:
        raise ValueError("height_top and height_bottom must be positive")
    e = 2.0 / squareness
    theta = 2 * np.pi * np.arange(n_around) / n_around
    t = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, n_along)))  # clustered at the ends
    x = length * t
    r = np.clip(np.asarray(profile(t), float), 0.0, None)
    r[0] = r[-1] = 0.0
    if r.max() <= 0:
        raise ValueError("profile is zero everywhere")
    r = r / r.max()
    # pole-adjacent rows share the pole's x: flat tangent plane at the pole
    x[1], x[-2] = x[0], x[-1]
    r[1], r[-2] = 0.5 * r[2], 0.5 * r[-3]
    # squareness and top/bottom asymmetry fade in away from the poles, where
    # the three end rows stay elliptic and symmetric (single-valued apex curvature)
    w = np.sin(np.pi * t) ** 2
    w[:3] = 0.0
    w[-3:] = 0.0
    bm = 0.5 * (bt + bb)
    cp = np.empty((n_around, n_along, 3))
    for j in range(n_along):
        ej = 1.0 + (e - 1.0) * w[j]
        cy = np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** ej
        cz = np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** ej
        up = bm + (bt - bm) * w[j]
        lo = bm + (bb - bm) * w[j]
        cp[:, j, 0] = x[j]
        cp[:, j, 1] = a * r[j] * cy
        cp[:, j, 2] = r[j] * np.where(cz >= 0, up, lo) * cz
    ku = np.arange(n_around + 1, dtype=float) / n_around
    mu = np.ones(n_around + 1, dtype=int)
    nk = n_along - degree + 1
    kv = np.linspace(0, 1, nk)
    mv = np.ones(nk, dtype=int)
    mv[0] = mv[-1] = degree + 1
    patch = NurbsPatch(degree_u=degree, degree_v=degree, ctrlpts=cp, weights=np.ones((n_around, n_along)),
                       knots_u=ku, knots_v=kv, mults_u=mu, mults_v=mv, periodic_u=True, periodic_v=False,
                       natural=True, face_index=0)
    if fit_bbox:
        # control points lie outside the surface: rescale so the surface
        # itself has the requested size (affine, keeps the smoothness)
        lo_, hi_ = _surface_bbox(patch)
        ext = hi_ - lo_
        cp[..., 1] *= width / ext[1]
        # one factor for z (also with unequal top / bottom depths: the total
        # depth is exact, the split is that of the control net) keeps the poles G2
        cp[..., 2] *= (bt + bb) / ext[2]
    return [patch]


# --------------------------------------------------------------------------
# Radius profiles
# --------------------------------------------------------------------------


def _ellipse(t):
    return np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, None))


def _capsule(nose, tail):
    def f(t):
        t = np.asarray(t, float)
        r = np.ones_like(t)
        m = t < nose
        r[m] = np.sqrt(np.clip(1 - ((nose - t[m]) / nose) ** 2, 0, None))
        m = t > 1 - tail
        r[m] = np.sqrt(np.clip(1 - ((t[m] - (1 - tail)) / tail) ** 2, 0, None))
        return r

    return f


def _teardrop(t):
    # NACA 4-digit thickness distribution, closed at the tail
    t = np.asarray(t, float)
    return 0.2969 * np.sqrt(t) - 0.1260 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1036 * t**4


def _planform(t):
    # elliptic ends with the widest station moved forward of mid-length
    return _ellipse(np.asarray(t, float) ** 0.8)


def _occ_ellipsoid(length, width, height):
    """Exact rational ellipsoid from OpenCascade (centre at x = length / 2)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_GTrsf, gp_Mat, gp_XYZ

    from .cad_io import extract_patches

    if min(length, width, height) <= 0:
        raise ValueError("dimensions must be positive")
    g = gp_GTrsf()
    g.SetVectorialPart(gp_Mat(length / 2.0, 0, 0, 0, width / 2.0, 0, 0, 0, height / 2.0))
    g.SetTranslationPart(gp_XYZ(length / 2.0, 0.0, 0.0))
    return extract_patches(BRepBuilderAPI_GTransform(BRepPrimAPI_MakeSphere(1.0).Shape(), g, True).Shape())


def _ogive(nose, tail):
    def f(t):
        t = np.asarray(t, float)
        r = np.ones_like(t)
        m = t < nose
        s = t[m] / nose
        r[m] = np.sin(0.5 * np.pi * s) ** 0.75  # tangent-ogive like, slender rounded tip
        m = t > 1 - tail
        r[m] = np.sqrt(np.clip(1 - ((t[m] - (1 - tail)) / tail) ** 2, 0, None))
        return r

    return f


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


def _shell(length: float = 600.0, width: float = 300.0, height: float = 150.0, squareness: float = 2.5,
           n_around: int = 16, n_along: int = 13):
    """Superelliptic smooth enclosure (the default shell, exact outer dimensions)."""
    return smooth_body(_ellipse, length, width, height, squareness, n_around=n_around, n_along=n_along)


def _ellipsoid(length: float = 600.0, width: float = 300.0, height: float = 200.0):
    """Tri-axial ellipsoid, exact (rational NURBS, poles on the z axis)."""
    return _occ_ellipsoid(length, width, height)


def _sphere(diameter: float = 300.0):
    """Sphere, exact (rational NURBS); the analytic RCS benchmark."""
    return _occ_ellipsoid(diameter, diameter, diameter)


def _capsule_t(length: float = 900.0, width: float = 200.0, height: Optional[float] = None,
               nose_fraction: float = 0.2, tail_fraction: float = 0.2, squareness: float = 2.0,
               n_around: int = 16, n_along: int = 17):
    """Fuselage-like body: constant mid-section with elliptic nose and tail caps."""
    _fractions(nose_fraction, tail_fraction)
    return smooth_body(_capsule(nose_fraction, tail_fraction), length, width, width if height is None else height,
                       squareness, n_around=n_around, n_along=n_along)


def _teardrop_t(length: float = 800.0, diameter: float = 180.0, height: Optional[float] = None,
                squareness: float = 2.0, n_around: int = 16, n_along: int = 15):
    """Streamlined body: blunt round nose, long tapering tail (NACA thickness law)."""
    return smooth_body(_teardrop, length, diameter, diameter if height is None else height, squareness,
                       n_around=n_around, n_along=n_along)


def _ogive_t(length: float = 900.0, diameter: float = 180.0, height: Optional[float] = None,
             nose_fraction: float = 0.4, tail_fraction: float = 0.1, squareness: float = 2.0,
             n_around: int = 16, n_along: int = 17):
    """Slender ogive nose, cylindrical body, rounded base."""
    _fractions(nose_fraction, tail_fraction)
    return smooth_body(_ogive(nose_fraction, tail_fraction), length, diameter,
                       diameter if height is None else height, squareness, n_around=n_around, n_along=n_along)


def _lifting_body(length: float = 1200.0, width: float = 700.0, height_top: float = 90.0,
                  height_bottom: float = 45.0, squareness: float = 2.6, n_around: int = 20, n_along: int = 15):
    """Wide, flat blended body with different upper and lower depths."""
    return smooth_body(_planform, length, width, height_top + height_bottom, squareness, height_top=height_top,
                       height_bottom=height_bottom, n_around=n_around, n_along=n_along)


def _fractions(nose, tail):
    if not (0 < nose < 1 and 0 < tail < 1 and nose + tail <= 1.0):
        raise ValueError("nose_fraction and tail_fraction must be in (0, 1) and sum to at most 1")


@dataclass(frozen=True)
class Template:
    name: str
    build: Callable[..., List[NurbsPatch]]

    @property
    def description(self) -> str:
        return (self.build.__doc__ or "").strip()

    @property
    def defaults(self) -> Dict[str, object]:
        return {k: p.default for k, p in inspect.signature(self.build).parameters.items()}


TEMPLATES: Dict[str, Template] = {n: Template(n, f) for n, f in (
    ("shell", _shell), ("ellipsoid", _ellipsoid), ("sphere", _sphere), ("capsule", _capsule_t),
    ("teardrop", _teardrop_t), ("ogive", _ogive_t), ("lifting_body", _lifting_body))}
_ALIASES = {"default": "shell", "superellipsoid": "shell", "fuselage": "capsule", "pill": "capsule",
            "drop": "teardrop", "streamlined": "teardrop", "missile": "ogive", "blended": "lifting_body",
            "blended_body": "lifting_body", "flying_wing": "lifting_body"}
_DIM_ALIASES = {"l": "length", "w": "width", "h": "height", "d": "diameter", "dia": "diameter", "n": "squareness",
                "nose": "nose_fraction", "tail": "tail_fraction", "top": "height_top", "bottom": "height_bottom"}


def _auto(v):
    if not isinstance(v, str):
        return v
    try:
        return int(v)
    except ValueError:
        return float(v)


def parse_template_spec(spec: str, **dims):
    """``"name"`` or ``"name:key=value,..."`` (+ keyword dimensions, which
    win) -> (canonical name, parameter dict). ``radius`` is accepted for
    ``diameter``; unknown parameters raise ``ValueError``."""
    name, _, rest = str(spec).partition(":")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in TEMPLATES:
        raise ValueError(f"unknown template {name!r}; have {sorted(TEMPLATES)}")
    raw = {}
    for item in rest.split(","):
        if item.strip():
            if "=" not in item:
                raise ValueError(f"template parameter {item!r} is not key=value")
            k, v = item.split("=", 1)
            raw[k] = v
    raw.update({k: v for k, v in dims.items() if v is not None})
    allowed = TEMPLATES[key].defaults
    out = {}
    for k, v in raw.items():
        k = k.strip().lower().replace("-", "_")
        k = _DIM_ALIASES.get(k, k)
        v = _auto(v.strip() if isinstance(v, str) else v)
        if k == "radius":
            k, v = "diameter", 2.0 * v
        if k == "diameter" and "diameter" not in allowed:  # round section on a width/height template
            out.setdefault("width", v)
            if "height" in allowed:
                out.setdefault("height", v)
            continue
        if k not in allowed:
            raise ValueError(f"template {key!r} has no parameter {k!r}; it takes {sorted(allowed)}")
        out[k] = v
    return key, out


def template_patches(spec: str, **dims) -> List[NurbsPatch]:
    name, kw = parse_template_spec(spec, **dims)
    return TEMPLATES[name].build(**kw)


def make_template(spec: str, **dims) -> CadModel:
    """Template name / spec string + dimensions -> :class:`cad_io.CadModel`
    (patches and the sewn OpenCascade solid)."""
    name, kw = parse_template_spec(spec, **dims)
    patches = TEMPLATES[name].build(**kw)
    used = dict(TEMPLATES[name].defaults, **kw)
    desc = ", ".join(f"{k}={v:g}" for k, v in used.items()
                     if v is not None and not k.startswith("n_") and isinstance(v, (int, float)))
    return CadModel(patches=patches, shape=build_shape(patches), source=f"template:{name}({desc})")


def export_template(spec: str, path: str, **dims):
    """Write the template as a STEP solid; returns the :class:`CadModel`."""
    m = make_template(spec, **dims)
    export_step(m, path)
    return m


def list_templates() -> str:
    lines = []
    for t in TEMPLATES.values():
        args = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}=<{'width' if k == 'height' else k}>"
                         for k, v in t.defaults.items() if not k.startswith("n_"))
        lines.append(f"  {t.name}: {t.description}\n      {args}")
    return "\n".join(lines)
