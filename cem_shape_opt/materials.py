"""Frequency-dependent materials, multilayer stacks and surface impedance.

Differentiable (JAX) transmission-line / transfer-matrix (TMM) model of a
planar stack of N layers seen from free space:

    free space | layer 1 | layer 2 | ... | layer N | backing

Each layer is a homogeneous slab (complex eps_r(w), mu_r(w), conductivity
sigma, thickness t) or a zero-thickness resistive sheet (ohm / square). The
backing is a perfect conductor (``"pec"``), free space (``"free_space"``,
i.e. a free-standing panel / skin), a magnetic wall (``"pmc"``, open
circuit) or a half space of any material.

Outputs (all complex, differentiable w.r.t. thicknesses and material
parameters):

* :func:`surface_impedance`  Z_s(w) at normal incidence [ohm]
* :func:`fresnel`            R_TE(theta, w), R_TM(theta, w)
* :func:`stack_response`     R, T (amplitude), input impedance, power R/T/A
* :func:`reflection_table`   R tabulated over cos(theta) for the PO-IBC solver

Conventions
-----------
* Time convention exp(+j w t) (same as :mod:`curved_cem`). Lossy media have
  **negative** imaginary parts: eps_r = eps' - j eps'', mu_r = mu' - j mu''.
  Conductivity enters as eps_r -> eps_r - j sigma / (w eps0).
* Reflection coefficients are ratios of the *tangential electric field*
  for both polarisations, R = (Z_in - Z_0) / (Z_in + Z_0) with
  Z_0 = eta0 / cos(theta) (TE) or eta0 cos(theta) (TM). A perfect conductor
  therefore gives R_TE = R_TM = -1. (The magnetic-field / "Fresnel r_p"
  convention differs by a sign for TM.)
* TE = electric field perpendicular to the plane of incidence (s / "perp"),
  TM = electric field in the plane of incidence (p / "parallel").
* Layers are listed from the outside (illuminated side) inwards.

Finite metal thickness and skin depth need no special casing: a metal layer
is just a slab with eps_r = 1 - j sigma / (w eps0). For t >> delta the TMM
gives Z_s -> (1 + j) / (sigma delta); for t << delta it gives the resistive
sheet R_s = 1 / (sigma t) in parallel with whatever is behind it, including
the partial transmission. The matrices are scaled by exp(-gamma t) so
thousands of skin depths do not overflow.

Material data shipped here are generic textbook values for getting started.
Replace them with measured eps/mu tables for real coatings.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import curved_cem as _cc  # noqa: F401  (enables x64)

import jax.numpy as jnp

C0 = 299_792_458.0
MU0 = 4e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0

__all__ = [
    "C0", "MU0", "EPS0", "ETA0",
    "Const", "Debye", "Lorentz", "Table",
    "Material", "Layer", "Stack", "StackResponse",
    "skin_depth", "sheet_resistance", "thick_conductor_impedance",
    "stack_response", "surface_impedance", "fresnel", "reflection_table",
    "MATERIALS", "PRESETS", "preset", "parse_material_spec", "list_presets",
    "MaterialConfig", "load_material_config", "material_from_dict", "stack_from_dict",
    "as_stack",
]


# --------------------------------------------------------------------------
# Dispersion models  (callables f[Hz] -> complex relative value)
# --------------------------------------------------------------------------


@dataclass
class Const:
    """Frequency-independent complex value."""

    value: Any = 1.0

    def __call__(self, f):
        return jnp.asarray(self.value, dtype=complex) * jnp.ones_like(jnp.asarray(f, dtype=float))


@dataclass
class Debye:
    """inf + sum_k delta_k / (1 + j w tau_k)  (tau in seconds)."""

    inf: Any = 1.0
    delta: Any = 0.0
    tau: Any = 1e-11

    def __call__(self, f):
        w = 2 * jnp.pi * jnp.asarray(f, dtype=float)[..., None]
        d = jnp.atleast_1d(jnp.asarray(self.delta, dtype=complex))
        tau = jnp.atleast_1d(jnp.asarray(self.tau, dtype=float))
        return jnp.asarray(self.inf, dtype=complex) + jnp.sum(d / (1 + 1j * w * tau), -1)


@dataclass
class Lorentz:
    """inf + sum_k delta_k f0_k^2 / (f0_k^2 - f^2 + j f gamma_k)
    (resonance f0 and damping gamma in Hz). Typical for ferrite / magnetic
    absorber permeability."""

    inf: Any = 1.0
    delta: Any = 0.0
    f0: Any = 1e9
    gamma: Any = 1e9

    def __call__(self, f):
        f = jnp.asarray(f, dtype=float)[..., None]
        d = jnp.atleast_1d(jnp.asarray(self.delta, dtype=complex))
        f0 = jnp.atleast_1d(jnp.asarray(self.f0, dtype=float))
        g = jnp.atleast_1d(jnp.asarray(self.gamma, dtype=float))
        return jnp.asarray(self.inf, dtype=complex) + jnp.sum(d * f0**2 / (f0**2 - f**2 + 1j * f * g), -1)


@dataclass
class Table:
    """Measured data: linear interpolation of real and imaginary parts over
    frequency, held constant outside the table."""

    freqs: Any = None
    values: Any = None

    def __call__(self, f):
        f = jnp.asarray(f, dtype=float)
        fr = jnp.asarray(self.freqs, dtype=float)
        v = jnp.asarray(self.values, dtype=complex)
        return jnp.interp(f, fr, v.real) + 1j * jnp.interp(f, fr, v.imag)


def _as_model(x):
    return x if callable(x) else Const(x)


# --------------------------------------------------------------------------
# Material / layer / stack
# --------------------------------------------------------------------------


@dataclass
class Material:
    """Homogeneous isotropic medium.

    ``eps_r`` / ``mu_r``: complex number or a dispersion model (``Const``,
    ``Debye``, ``Lorentz``, ``Table`` or any callable f -> value).
    ``sigma``: DC conductivity [S/m], added as -j sigma / (w eps0).
    """

    name: str = "material"
    eps_r: Any = 1.0
    mu_r: Any = 1.0
    sigma: Any = 0.0

    def eps(self, f):
        """Complex relative permittivity including conduction, at f [Hz]."""
        f = jnp.asarray(f, dtype=float)
        return _as_model(self.eps_r)(f) - 1j * jnp.asarray(self.sigma, dtype=float) / (2 * jnp.pi * f * EPS0)

    def mu(self, f):
        return _as_model(self.mu_r)(jnp.asarray(f, dtype=float))

    def index(self, f):
        """Complex refractive index n = sqrt(eps mu), Im(n) <= 0."""
        n = jnp.sqrt(self.eps(f) * self.mu(f))
        return jnp.where(n.imag > 0, -n, n)

    def impedance(self, f):
        """Intrinsic wave impedance eta0 sqrt(mu / eps) [ohm]."""
        return ETA0 * self.mu(f) / self.index(f)

    def skin_depth(self, f):
        """1 / attenuation constant [m] (general; equals
        sqrt(2 / (w mu sigma)) for good conductors)."""
        k0 = 2 * jnp.pi * jnp.asarray(f, dtype=float) / C0
        return 1.0 / jnp.maximum(-(k0 * self.index(f)).imag, 1e-300)


@dataclass
class Layer:
    """One element of a stack: a slab of ``material`` with ``thickness``
    [m], or (``material=None``) an infinitely thin sheet with complex sheet
    impedance ``sheet_resistance`` [ohm / square]."""

    material: Optional[Material] = None
    thickness: Any = 0.0
    sheet_resistance: Any = None
    name: str = ""

    def __post_init__(self):
        if self.material is None and self.sheet_resistance is None:
            raise ValueError("Layer needs a material or a sheet_resistance")


@dataclass
class Stack:
    """Layers from the outside in, then the backing: ``"pec"``,
    ``"free_space"`` or a :class:`Material` half space."""

    layers: List[Layer] = field(default_factory=list)
    backing: Any = "pec"
    name: str = "stack"

    def __post_init__(self):
        if isinstance(self.backing, str):
            b = self.backing.lower().replace("-", "_").replace(" ", "_")
            b = {"air": "free_space", "vacuum": "free_space", "none": "free_space", "open": "free_space",
                 "metal": "pec"}.get(b, b)
            if b not in ("pec", "free_space", "pmc"):
                raise ValueError(f"unknown backing {self.backing!r} (pec, free_space, pmc or a Material)")
            self.backing = b

    @property
    def is_pec(self) -> bool:
        return self.backing == "pec" and len(self.layers) == 0

    @property
    def total_thickness(self):
        return sum(l.thickness for l in self.layers if l.material is not None)

    def with_thicknesses(self, t) -> "Stack":
        """Copy with the slab thicknesses replaced (in order, sheets are
        skipped). ``t`` may be a traced JAX array."""
        out, i = [], 0
        for l in self.layers:
            if l.material is None:
                out.append(l)
            else:
                out.append(replace(l, thickness=t[i]))
                i += 1
        return replace(self, layers=out)

    def describe(self) -> str:
        parts = []
        for l in self.layers:
            if l.material is None:
                parts.append(f"sheet {complex(l.sheet_resistance):g} ohm/sq".replace("+0j", ""))
            else:
                parts.append(f"{l.material.name} {float(l.thickness) * 1e3:.4g} mm")
        b = self.backing if isinstance(self.backing, str) else f"{self.backing.name} half space"
        return f"{self.name}: " + " | ".join(parts + [f"[{b}]"])


# --------------------------------------------------------------------------
# Closed forms for conductors (used in tests and for quick estimates)
# --------------------------------------------------------------------------


def skin_depth(f, sigma, mu_r=1.0):
    """delta = sqrt(2 / (w mu sigma)) [m]."""
    w = 2 * jnp.pi * jnp.asarray(f, dtype=float)
    return jnp.sqrt(2.0 / (w * MU0 * mu_r * sigma))


def sheet_resistance(sigma, thickness):
    """DC sheet resistance 1 / (sigma t) [ohm / square]."""
    return 1.0 / (sigma * thickness)


def thick_conductor_impedance(f, sigma, mu_r=1.0):
    """Leontovich impedance (1 + j) / (sigma delta) of a thick good conductor."""
    return (1 + 1j) / (sigma * skin_depth(f, sigma, mu_r))


# --------------------------------------------------------------------------
# Transfer-matrix method
# --------------------------------------------------------------------------


@dataclass
class StackResponse:
    """All arrays have shape (F, T) = (frequencies, angles); index 0 of the
    polarisation-named fields is not used, TE and TM are separate fields."""

    r_te: Any  # tangential-E reflection coefficients
    r_tm: Any
    t_te: Any  # tangential-E transmission into the backing (0 for PEC)
    t_tm: Any
    z_te: Any  # input impedance of the stack [ohm]
    z_tm: Any
    T_te: Any  # transmitted power fraction
    T_tm: Any

    @property
    def R_te(self):
        return jnp.abs(self.r_te) ** 2

    @property
    def R_tm(self):
        return jnp.abs(self.r_tm) ** 2

    @property
    def A_te(self):
        """Absorbed power fraction."""
        return 1.0 - self.R_te - self.T_te

    @property
    def A_tm(self):
        return 1.0 - self.R_tm - self.T_tm


def _kz_over_k0(n2, sin2):
    """sqrt(n^2 - sin^2) on the branch that decays into the layer."""
    q = jnp.sqrt(n2 - sin2 + 0j)
    return jnp.where(q.imag > 0, -q, q)


def _mul(M, N):
    A, B, C, D = M
    a, b, c, d = N
    return (A * a + B * c, A * b + B * d, C * a + D * c, C * b + D * d)


def stack_response(stack: "Stack", freqs, cos_theta=1.0) -> StackResponse:
    """Plane-wave response of ``stack`` by the 2x2 transfer-matrix method.

    ``freqs`` (F,) in Hz; ``cos_theta`` (T,) cosine of the incidence angle
    from the surface normal. Returns (F, T) arrays.
    """
    stack = as_stack(stack)
    f = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))[:, None]  # (F, 1)
    c = jnp.clip(jnp.atleast_1d(jnp.asarray(cos_theta, dtype=float)), 1e-9, 1.0)[None, :]  # (1, T)
    sin2 = 1.0 - c * c
    k0 = 2 * jnp.pi * f / C0
    shape = jnp.broadcast_shapes(f.shape, c.shape)
    one = jnp.ones(shape, dtype=complex)
    zero = jnp.zeros(shape, dtype=complex)

    z0 = (ETA0 / c * one, ETA0 * c * one)  # (TE, TM) free-space wave impedances
    M = [(one, zero, zero, one), (one, zero, zero, one)]
    logs = zero  # log of the scale factored out of the matrices
    for layer in stack.layers:
        if layer.material is None:
            y = 1.0 / jnp.asarray(layer.sheet_resistance, dtype=complex)
            m = (one, zero, y * one, one)
            M = [_mul(M[0], m), _mul(M[1], m)]
            continue
        eps, mu = layer.material.eps(f), layer.material.mu(f)
        q = _kz_over_k0(eps * mu, sin2)  # kz / k0
        gt = 1j * k0 * q * jnp.asarray(layer.thickness, dtype=float)  # gamma t, Re >= 0
        e2 = jnp.exp(-2.0 * gt)
        zl = (ETA0 * mu / q, ETA0 * q / eps)
        for p in range(2):
            # [[cosh, Z sinh], [sinh / Z, cosh]] = exp(gt) / 2 * [[1 + e2, Z (1 - e2)], ...]
            m = (1 + e2, zl[p] * (1 - e2), (1 - e2) / zl[p], 1 + e2)
            M[p] = _mul(M[p], m)
        logs = logs + gt - math.log(2.0)

    out = []
    for p in range(2):
        A, B, C, D = M[p]
        if isinstance(stack.backing, str) and stack.backing == "pec":
            zin = B / D if stack.layers else zero
            t = zero
            T = jnp.zeros(shape)
            r = (zin - z0[p]) / (zin + z0[p])
        elif isinstance(stack.backing, str) and stack.backing == "pmc":
            # open circuit behind the stack (magnetic wall); with a single sheet in
            # front this is an ideal angle-independent impedance surface Z_s = R_s
            zin = A / C if stack.layers else 1e30 * one
            t = zero
            T = jnp.zeros(shape)
            r = (zin - z0[p]) / (zin + z0[p])
        else:
            if isinstance(stack.backing, str):
                zb = z0[p]
            else:
                eb, mb = stack.backing.eps(f), stack.backing.mu(f)
                qb = _kz_over_k0(eb * mb, sin2)
                zb = (ETA0 * mb / qb, ETA0 * qb / eb)[p] * one
            zin = (A * zb + B) / (C * zb + D)
            r = (zin - z0[p]) / (zin + z0[p])
            t = (1 + r) / (A + B / zb) * jnp.exp(-logs)
            T = jnp.abs(t) ** 2 * jnp.real(1.0 / zb) / jnp.real(1.0 / z0[p])
        out.append((r, t, zin, T))
    (rte, tte, zte, Tte), (rtm, ttm, ztm, Ttm) = out
    return StackResponse(rte, rtm, tte, ttm, zte, ztm, Tte, Ttm)


def surface_impedance(stack, freqs):
    """Normal-incidence surface impedance Z_s(w) [ohm], shape (F,).
    This is the value used by the MoM-IBC solver."""
    return stack_response(stack, freqs, 1.0).z_te[:, 0]


def fresnel(stack, freqs, theta_deg):
    """(R_TE, R_TM), each (F, T), at incidence angles ``theta_deg`` from the
    normal (tangential-E convention, PEC = -1 for both)."""
    c = jnp.cos(jnp.deg2rad(jnp.atleast_1d(jnp.asarray(theta_deg, dtype=float))))
    r = stack_response(stack, freqs, c)
    return r.r_te, r.r_tm


def reflection_table(stacks, freqs, n_angles: int = 257):
    """Tabulate R over a uniform cos(theta) grid on [0, 1].

    ``stacks``: one stack or a sequence (one per material id). Returns
    ``(r_te, r_tm)`` of shape (M, F, n_angles), complex. Linear
    interpolation in cos(theta) on 257 points is accurate to ~1e-4 for
    ordinary coatings."""
    if isinstance(stacks, (Stack, str)) or stacks is None:
        stacks = [stacks]
    c = jnp.linspace(0.0, 1.0, int(n_angles))
    te, tm = [], []
    for s in stacks:
        r = stack_response(s, freqs, c)
        te.append(r.r_te)
        tm.append(r.r_tm)
    return jnp.stack(te), jnp.stack(tm)


# --------------------------------------------------------------------------
# Material library and stack presets
# --------------------------------------------------------------------------

#: Generic textbook values. Metals: room-temperature DC conductivity.
MATERIALS: Dict[str, Material] = {
    "air": Material("air"),
    "copper": Material("copper", sigma=5.8e7),
    "aluminum": Material("aluminum", sigma=3.5e7),  # common alloys 2.5e7 .. 3.8e7
    "titanium": Material("titanium", sigma=2.38e6),  # CP Ti; Ti-6Al-4V ~ 5.8e5
    "ti6al4v": Material("ti6al4v", sigma=5.8e5),
    "steel": Material("steel", sigma=1.45e6),  # stainless, non-magnetic
    "cfrp": Material("cfrp", eps_r=5.0, sigma=1.0e4),  # carbon-fibre laminate, isotropic approximation
    "foam": Material("foam", eps_r=1.05 - 0.001j),
    "honeycomb": Material("honeycomb", eps_r=1.10 - 0.005j),
    "fr4": Material("fr4", eps_r=4.4 - 0.088j),
    "gfrp": Material("gfrp", eps_r=4.2 - 0.06j),
    "ptfe": Material("ptfe", eps_r=2.1 - 0.0004j),
    "lossy_foam": Material("lossy_foam", eps_r=Debye(inf=1.5, delta=3.0, tau=1.6e-11)),
    "lossy_dielectric": Material("lossy_dielectric", eps_r=12.0 - 4.0j),
    # magnetically loaded elastomer (generic; real products need measured tables)
    "magram": Material("magram", eps_r=14.0 - 0.7j,
                       mu_r=Lorentz(inf=1.0, delta=3.5, f0=6.0e9, gamma=2.4e10)),
    "ferrite": Material("ferrite", eps_r=12.0 - 0.3j,
                        mu_r=Lorentz(inf=1.0, delta=12.0, f0=1.5e9, gamma=1.0e10)),
}
MATERIALS["aluminium"] = MATERIALS["aluminum"]
MATERIALS["al"] = MATERIALS["aluminum"]
MATERIALS["cu"] = MATERIALS["copper"]
MATERIALS["ti"] = MATERIALS["titanium"]


def _mat(m) -> Material:
    if isinstance(m, Material):
        return m
    key = str(m).lower()
    if key not in MATERIALS:
        raise KeyError(f"unknown material {m!r}; known: {sorted(MATERIALS)}")
    return MATERIALS[key]


def _backing(b):
    if isinstance(b, Material):
        return b
    s = str(b).lower()
    if s in MATERIALS and s != "air":
        return MATERIALS[s]
    return s


def _p_pec():
    """Perfect electric conductor."""
    return Stack([], "pec", name="pec")


def _p_impedance(zs: complex = ETA0):
    """Ideal impedance surface with fixed Z_s [ohm] (complex allowed, e.g. zs=200+150j)."""
    return Stack([Layer(sheet_resistance=zs)], "pmc", name="impedance")


def _p_metal(sigma: float = 3.5e7, thickness_mm: float = 1.0, mu_r: float = 1.0, backing="free_space",
             name: str = "metal"):
    """Metal skin of finite thickness (sigma [S/m], mu_r). Backing
    free_space models a hollow skin; pec a thick structure behind it."""
    return Stack([Layer(Material(name, mu_r=mu_r, sigma=sigma), thickness_mm * 1e-3)], _backing(backing), name=name)


def _metal_preset(key):
    def f(thickness_mm: float = 1.0, backing="free_space"):
        return Stack([Layer(MATERIALS[key], thickness_mm * 1e-3)], _backing(backing), name=key)

    f.__doc__ = f"Finite-thickness {key} skin (sigma = {MATERIALS[key].sigma:g} S/m)."
    return f


def _p_resistive_sheet(rs: float = 377.0, backing="free_space"):
    """Thin resistive sheet, rs in ohm / square."""
    return Stack([Layer(sheet_resistance=rs)], _backing(backing), name="resistive_sheet")


def _p_salisbury(f0_ghz: float = 10.0, rs: float = ETA0, spacer="foam", spacer_eps: Optional[float] = None):
    """Salisbury screen: rs sheet a quarter wave (at f0) in front of PEC."""
    sp = Material("spacer", eps_r=spacer_eps) if spacer_eps is not None else _mat(spacer)
    n = float(np.real(np.asarray(sp.index(f0_ghz * 1e9))))
    t = C0 / (f0_ghz * 1e9) / (4.0 * n)
    return Stack([Layer(sheet_resistance=rs), Layer(sp, t)], "pec", name="salisbury")


def _p_jaumann(f0_ghz: float = 10.0, n_sheets: int = 3, rs_outer: float = 1800.0, rs_inner: float = 300.0,
               spacer="foam"):
    """Jaumann absorber: n resistive sheets, quarter-wave spacers, sheet
    resistance tapering geometrically from rs_outer to rs_inner, on PEC."""
    sp = _mat(spacer)
    n = float(np.real(np.asarray(sp.index(f0_ghz * 1e9))))
    t = C0 / (f0_ghz * 1e9) / (4.0 * n)
    n_sheets = int(n_sheets)
    rs = np.geomspace(rs_outer, rs_inner, n_sheets) if n_sheets > 1 else [rs_inner]
    layers = []
    for r in rs:
        layers += [Layer(sheet_resistance=float(r)), Layer(sp, t)]
    return Stack(layers, "pec", name="jaumann")


def _p_dallenbach(thickness_mm: float = 2.0, material="lossy_dielectric"):
    """Dallenbach layer: one homogeneous lossy layer on PEC."""
    return Stack([Layer(_mat(material), thickness_mm * 1e-3)], "pec", name="dallenbach")


def _p_magram(thickness_mm: float = 1.5, material="magram"):
    """Thin magnetic absorber sheet on PEC."""
    return Stack([Layer(_mat(material), thickness_mm * 1e-3)], "pec", name="magram")


def _p_ram_multilayer(match_mm: float = 3.0, lossy_mm: float = 4.0, mag_mm: float = 1.5):
    """Three-layer graded absorber on PEC: low-index matching foam, lossy
    dielectric foam, magnetic layer next to the metal."""
    return Stack([Layer(MATERIALS["foam"], match_mm * 1e-3),
                  Layer(MATERIALS["lossy_foam"], lossy_mm * 1e-3),
                  Layer(MATERIALS["magram"], mag_mm * 1e-3)], "pec", name="ram_multilayer")


def _p_coated_metal(coating="magram", coating_mm: float = 1.0, metal="aluminum", metal_mm: float = 1.0,
                    backing="free_space"):
    """Absorber coating on a finite-thickness metal skin."""
    return Stack([Layer(_mat(coating), coating_mm * 1e-3), Layer(_mat(metal), metal_mm * 1e-3)],
                 _backing(backing), name="coated_metal")


PRESETS = {
    "pec": _p_pec,
    "impedance": _p_impedance,
    "metal": _p_metal,
    "aluminum": _metal_preset("aluminum"),
    "copper": _metal_preset("copper"),
    "titanium": _metal_preset("titanium"),
    "steel": _metal_preset("steel"),
    "cfrp": _metal_preset("cfrp"),
    "resistive_sheet": _p_resistive_sheet,
    "salisbury": _p_salisbury,
    "jaumann": _p_jaumann,
    "dallenbach": _p_dallenbach,
    "magram": _p_magram,
    "ram_multilayer": _p_ram_multilayer,
    "coated_metal": _p_coated_metal,
}
_ALIASES = {"aluminium": "aluminum", "al": "aluminum", "cu": "copper", "ti": "titanium", "sheet": "resistive_sheet",
            "rcard": "resistive_sheet", "ram": "ram_multilayer"}


def preset(name: str, **params) -> Stack:
    """Build a preset stack, e.g. ``preset("salisbury", f0_ghz=10)``."""
    key = str(name).lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in PRESETS:
        raise KeyError(f"unknown material preset {name!r}; known: {sorted(PRESETS)}")
    try:
        return PRESETS[key](**params)
    except TypeError as e:
        raise TypeError(f"preset {key!r}: {e}") from None


def list_presets() -> str:
    import inspect

    lines = []
    for k, fn in PRESETS.items():
        sig = ", ".join(f"{p.name}={p.default!r}" for p in inspect.signature(fn).parameters.values())
        lines.append(f"  {k:<16} {(fn.__doc__ or '').strip().splitlines()[0]}")
        if sig:
            lines.append(f"  {'':<16}   params: {sig}")
    lines.append("materials: " + ", ".join(sorted(MATERIALS)))
    return "\n".join(lines)


def _auto(v: str):
    for cast in (int, float, complex):
        try:
            return cast(v.replace(" ", ""))
        except ValueError:
            pass
    return v


def parse_material_spec(spec: str) -> Stack:
    """``"name"`` or ``"name:key=value,key=value"``, e.g.
    ``"aluminum:thickness_mm=0.5"`` or ``"salisbury:f0_ghz=10,rs=377"``."""
    name, _, rest = str(spec).partition(":")
    params = {}
    for item in filter(None, (s.strip() for s in rest.split(","))):
        k, eq, v = item.partition("=")
        if not eq:
            raise ValueError(f"bad material parameter {item!r} in {spec!r} (expected key=value)")
        params[k.strip()] = _auto(v.strip())
    return preset(name.strip(), **params)


def as_stack(obj) -> Stack:
    """Coerce None / "pec" / preset spec string / Material / Stack to a Stack."""
    if obj is None:
        return _p_pec()
    if isinstance(obj, Stack):
        return obj
    if isinstance(obj, Material):
        return Stack([], obj, name=obj.name)
    if isinstance(obj, str):
        return parse_material_spec(obj)
    if isinstance(obj, dict):
        return stack_from_dict(obj)
    raise TypeError(f"cannot interpret {type(obj).__name__} as a material stack")


# --------------------------------------------------------------------------
# YAML / JSON configuration
# --------------------------------------------------------------------------


def _cplx(v):
    """number | [re, im] | "3-0.1j" | {re:, im:} -> complex."""
    if isinstance(v, dict):
        return complex(float(v.get("re", 0.0)), float(v.get("im", 0.0)))
    if isinstance(v, (list, tuple)):
        if len(v) != 2:
            raise ValueError(f"complex value must be [re, im], got {v!r}")
        return complex(float(v[0]), float(v[1]))
    if isinstance(v, str):
        return complex(v.replace(" ", "").replace("i", "j"))
    return complex(v)


def _check_passive(z, what):
    if np.any(np.imag(np.asarray(z)) > 1e-12):
        raise ValueError(f"{what}: positive imaginary part means gain in the exp(+jwt) convention used here; "
                         "write losses as eps' - j eps'' (negative imaginary part) or use loss_tangent")
    return z


def _hz(d, key, default=None):
    """Read a frequency given as key_hz / key_ghz / key_mhz (or bare key in Hz)."""
    for suffix, mult in (("_ghz", 1e9), ("_mhz", 1e6), ("_hz", 1.0), ("", 1.0)):
        if key + suffix in d:
            return np.asarray(d[key + suffix], float) * mult
    if default is None:
        raise KeyError(f"missing {key}_ghz / {key}_hz")
    return default


def _dispersion(d, what):
    """Constant or {model: debye|lorentz|table|const, ...}."""
    if not isinstance(d, dict) or "model" not in d:
        return _check_passive(_cplx(d), what)
    model = str(d["model"]).lower()
    if model == "const":
        return _check_passive(_cplx(d["value"]), what)
    if model == "debye":
        if "tau_ps" in d:
            tau = np.asarray(d["tau_ps"], float) * 1e-12
        elif "tau" in d:
            tau = np.asarray(d["tau"], float)
        else:
            tau = 1.0 / (2 * np.pi * _hz(d, "f_relax"))
        return Debye(inf=_cplx(d.get("inf", 1.0)), delta=np.asarray(d["delta"], float), tau=tau)
    if model == "lorentz":
        return Lorentz(inf=_cplx(d.get("inf", 1.0)), delta=np.asarray(d["delta"], float),
                       f0=_hz(d, "f0"), gamma=_hz(d, "gamma"))
    if model == "table":
        fr = _hz(d, "freq")
        if "values" in d:
            vals = np.array([_cplx(v) for v in d["values"]])
        else:
            vals = np.asarray(d["re"], float) + 1j * np.asarray(d["im"], float)
        if len(vals) != len(fr) or np.any(np.diff(fr) <= 0):
            raise ValueError(f"{what}: table needs increasing frequencies and one value per frequency")
        return Table(freqs=fr, values=_check_passive(vals, what))
    raise ValueError(f"{what}: unknown dispersion model {model!r} (const, debye, lorentz, table)")


def material_from_dict(d: dict, name: str = "material") -> Material:
    """Keys: ``eps_r``, ``mu_r`` (number, [re, im], "a-bj" or a dispersion
    dict), ``sigma`` [S/m], optional ``loss_tangent`` / ``mag_loss_tangent``
    applied to real constant eps_r / mu_r."""
    d = dict(d)
    eps = _dispersion(d.pop("eps_r", d.pop("eps", 1.0)), f"{name}.eps_r")
    mu = _dispersion(d.pop("mu_r", d.pop("mu", 1.0)), f"{name}.mu_r")
    if "loss_tangent" in d:
        eps = complex(np.real(eps)) * (1 - 1j * float(d.pop("loss_tangent")))
    if "mag_loss_tangent" in d:
        mu = complex(np.real(mu)) * (1 - 1j * float(d.pop("mag_loss_tangent")))
    sigma = float(d.pop("sigma", 0.0))
    d.pop("name", None)
    d.pop("comment", None)
    if d:
        raise ValueError(f"material {name!r}: unknown keys {sorted(d)}")
    return Material(name, eps, mu, sigma)


def _thickness(d, what):
    for key, mult in (("thickness_mm", 1e-3), ("thickness_um", 1e-6), ("thickness_m", 1.0), ("thickness", 1.0)):
        if key in d:
            t = float(d[key]) * mult
            if t < 0:
                raise ValueError(f"{what}: negative thickness")
            return t
    raise ValueError(f"{what}: missing thickness_mm (or thickness_um / thickness_m)")


def stack_from_dict(d: dict, materials: Optional[Dict[str, Material]] = None, name: str = "stack") -> Stack:
    """``{preset: name, ...params}`` or ``{layers: [...], backing: ...}``.
    A layer is ``{material: name | {inline material}, thickness_mm: t}`` or
    ``{sheet_resistance: ohm_per_square}``."""
    lib = dict(MATERIALS)
    lib.update(materials or {})

    def get_mat(m, what):
        if isinstance(m, dict):
            return material_from_dict(m, m.get("name", what))
        key = str(m)
        if key in lib:
            return lib[key]
        if key.lower() in lib:
            return lib[key.lower()]
        raise KeyError(f"{what}: unknown material {m!r}; known: {sorted(lib)}")

    d = dict(d)
    name = d.pop("name", name)
    if "preset" in d:
        p = d.pop("preset")
        s = parse_material_spec(p) if not d else preset(p, **d)
        return replace(s, name=name) if name != "stack" else s
    layers = []
    for i, l in enumerate(d.pop("layers", []) or []):
        what = f"{name}.layers[{i}]"
        if "sheet_resistance" in l or "rs" in l:
            layers.append(Layer(sheet_resistance=_cplx(l.get("sheet_resistance", l.get("rs"))),
                                name=str(l.get("name", ""))))
        else:
            if "material" not in l:
                raise ValueError(f"{what}: needs material or sheet_resistance")
            layers.append(Layer(get_mat(l["material"], what), _thickness(l, what), name=str(l.get("name", ""))))
    b = d.pop("backing", "pec")
    d.pop("comment", None)
    if d:
        raise ValueError(f"stack {name!r}: unknown keys {sorted(d)}")
    if isinstance(b, dict) or (isinstance(b, str) and b.lower() not in
                               ("pec", "metal", "pmc", "free_space", "free-space", "air", "vacuum", "none", "open")):
        b = get_mat(b, f"{name}.backing")
    return Stack(layers, b, name=name)


@dataclass
class MaterialConfig:
    """Parsed material file: named stacks, the default one, and optional
    per-patch overrides (patch index -> stack name)."""

    stacks: Dict[str, Stack]
    default: str
    patches: Dict[int, str] = field(default_factory=dict)
    materials: Dict[str, Material] = field(default_factory=dict)

    @property
    def stack(self) -> Stack:
        return self.stacks[self.default]

    def for_patches(self, n_patches: int) -> Union[Stack, List[Stack]]:
        """One stack, or a per-patch list when the file assigns patches."""
        if not self.patches:
            return self.stack
        for i in self.patches:
            if not 0 <= i < n_patches:
                raise IndexError(f"material file assigns patch {i}, model has {n_patches} patches")
        return [self.stacks[self.patches.get(i, self.default)] for i in range(n_patches)]


def load_material_config(path_or_dict) -> MaterialConfig:
    """Read a YAML (.yaml/.yml) or JSON material file. Schema::

        materials:                       # optional user materials
          my_ram:
            eps_r: [14.0, -0.7]          # or "14-0.7j", or {model: debye, ...}
            mu_r: {model: lorentz, inf: 1.0, delta: 3.5, f0_ghz: 6.0, gamma_ghz: 24.0}
            sigma: 0.0
        stacks:                          # or a single top-level "stack:"
          skin:
            layers:
              - {material: my_ram, thickness_mm: 1.2}
              - {material: aluminum, thickness_mm: 0.8}
            backing: free_space          # pec | free_space | <material>
          screen: {preset: salisbury, f0_ghz: 10}
        default: skin
        patches: {3: screen}             # optional per-patch overrides
    """
    if isinstance(path_or_dict, dict):
        cfg = path_or_dict
    else:
        path = os.fspath(path_or_dict)
        with open(path) as fh:
            text = fh.read()
        if path.lower().endswith(".json"):
            cfg = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as e:  # pragma: no cover
                raise ImportError("PyYAML is required for YAML material files (pip install pyyaml)") from e
            cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError("material file must contain a mapping")
    cfg = dict(cfg)
    mats = {str(k): material_from_dict(v, str(k)) for k, v in (cfg.pop("materials", None) or {}).items()}
    stacks: Dict[str, Stack] = {}
    if "stack" in cfg:
        s = cfg.pop("stack")
        st = stack_from_dict(s, mats, name=s.get("name", "stack") if isinstance(s, dict) else "stack") \
            if isinstance(s, dict) else parse_material_spec(s)
        stacks[st.name] = st
    for k, v in (cfg.pop("stacks", None) or {}).items():
        st = parse_material_spec(v) if isinstance(v, str) else stack_from_dict(v, mats, name=str(k))
        stacks[str(k)] = replace(st, name=str(k))
    if not stacks:
        raise ValueError("material file defines no stack (use 'stack:' or 'stacks:')")
    default = str(cfg.pop("default", next(iter(stacks))))
    if default not in stacks:
        raise KeyError(f"default stack {default!r} not defined; have {sorted(stacks)}")
    patches = {int(k): str(v) for k, v in (cfg.pop("patches", None) or {}).items()}
    for i, nme in patches.items():
        if nme not in stacks:
            raise KeyError(f"patch {i}: stack {nme!r} not defined; have {sorted(stacks)}")
    cfg.pop("comment", None)
    if cfg:
        raise ValueError(f"material file: unknown top-level keys {sorted(cfg)}")
    return MaterialConfig(stacks, default, patches, mats)
