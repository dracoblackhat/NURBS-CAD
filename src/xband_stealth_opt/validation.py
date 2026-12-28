"""Physics benchmarks against closed-form results. Used by ``xband-stealth-opt validate`` and by the tests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, List

import numpy as np

from . import _config
from .cad import primitives
from .cad.importer import load_cad
from .em import analytic
from .em.directions import Directions
from .em.engine import RcsEngine, build_problem

__all__ = ["Check", "CHECKS", "run_all"]

BAND = (8e9, 12e9)


@dataclass
class Check:
    name: str
    value: float
    limit: float
    unit: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        return bool(np.isfinite(self.value) and self.value <= self.limit)


def _db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, float), 1e-30))


def _sigma(model, freqs, directions, scale=1e-3, **kw):
    eng = RcsEngine(build_problem(model, freqs, directions, scale, **kw))
    return eng.sigma()


def check_float64() -> Check:
    import jax.numpy as jnp

    ok = jnp.zeros(()).dtype == jnp.float64 and jnp.exp(1j * jnp.ones(())).dtype == jnp.complex128
    return Check("float64 everywhere", 0.0 if ok else 1.0, 0.0, "", "JAX default dtype is float64 / complex128")


def check_sphere(radius_m: float = 0.25, n_freq: int = 9) -> Check:
    f = np.linspace(*BAND, n_freq)
    s = _sigma(primitives.sphere(radius_m * 1e3), f, Directions.monostatic_grid([10.0, 135.0], [5.0]))
    mie = analytic.sphere_mie_backscatter(radius_m, f)[:, None]
    err = max(np.abs(_db(s[..., 0, 0]) - _db(mie)).max(), np.abs(_db(s[..., 1, 1]) - _db(mie)).max())
    return Check("sphere: PO vs Mie series, 8-12 GHz", float(err), 0.5, "dB", f"radius {radius_m} m, ka {2*np.pi*f[0]/_config.C0*radius_m:.0f}-{2*np.pi*f[-1]/_config.C0*radius_m:.0f}")


def check_plate(a: float = 0.3, b: float = 0.2) -> Check:
    f = np.array([8e9, 10e9, 12e9])
    theta = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
    s = _sigma(primitives.plate(a * 1e3, b * 1e3), f, Directions.monostatic_grid([0.0], 90.0 - theta), ptd=False)
    err = 0.0
    for i, fr in enumerate(f):
        ref = analytic.plate_po_backscatter(a, b, fr, theta)
        ok = ref > ref.max() * 1e-4  # skip the pattern nulls
        err = max(err, np.abs(_db(s[i, :, 0, 0]) - _db(ref))[ok].max(), np.abs(_db(s[i, :, 1, 1]) - _db(ref))[ok].max())
    return Check("flat plate: PO vs closed form, 0-30 deg off normal", float(err), 0.5, "dB", f"{a} x {b} m")


def check_knife_edge(length: float = 0.2) -> Check:
    f = np.array([8e9, 10e9, 12e9])
    s = _sigma(primitives.plate(300.0, length * 1e3), f, Directions.monostatic_grid([0.0], [0.0]))
    err = np.abs(_db(s[:, 0, 0, 0]) - _db(length**2 / np.pi)).max()
    return Check("edge-on plate: PTD leading edge = L^2 / pi", float(err), 0.5, "dB", "E parallel to the edge; PO alone gives nothing")


def check_wedge(length: float = 0.4, depth: float = 0.5, interior_deg: float = 30.0, n_freq: int = 97) -> Check:
    """Range-gate the apex of a finite wedge out of an 8-12 GHz sweep and compare the
    complex diffraction coefficient of PO + PTD with the exact wedge solution."""
    f = np.linspace(*BAND, n_freq)
    psi = np.array([0.0, 20.0, 40.0, 140.0])
    model = primitives.wedge(depth * 1e3, length * 1e3, interior_deg)
    eng = RcsEngine(build_problem(model, f, Directions.monostatic_grid(psi, [0.0]), 1e-3, shadowing=False))
    I = eng.amplitudes()
    k = 2 * np.pi * f / _config.C0
    win = np.hanning(n_freq)
    win /= win.sum()
    alpha = np.deg2rad(360.0 - interior_deg)
    err = 0.0
    for j, p in enumerate(psi):
        phi0 = np.deg2rad(180.0 - interior_deg / 2 - p)
        fe, ge = analytic.wedge_coefficients_np(phi0, phi0, alpha)
        f_num = (win * k * I[:, j, 1, 1]).sum() / (1j * length)  # the apex sits on the phase origin
        g_num = (win * k * I[:, j, 0, 0]).sum() / (-1j * length)
        err = max(err, abs(f_num - fe), abs(g_num - ge))
    return Check("wedge: PO + PTD vs exact diffraction coefficients", float(err), 0.03, "", f"{interior_deg:.0f} deg wedge, both polarisations, complex value")


def check_dihedral(a: float = 0.2) -> Check:
    f = np.array([8e9, 10e9, 12e9])
    s = _sigma(primitives.dihedral(a * 1e3, a * 1e3), f, Directions.monostatic_grid([45.0], [0.0]), ptd=False, bounce=True)
    ref = np.array([analytic.dihedral_peak_rcs(a, a, fr) for fr in f])
    err = max(np.abs(_db(s[:, 0, 0, 0]) - _db(ref)).max(), np.abs(_db(s[:, 0, 1, 1]) - _db(ref)).max())
    return Check("dihedral: two-bounce peak = 8 pi a^2 b^2 / lambda^2", float(err), 0.5, "dB", f"{a} m plates at 90 deg")


def check_shadowing() -> Check:
    f = np.array([10e9])
    d = Directions.monostatic_grid([0.0], [90.0, 75.0])
    big = primitives.plate(300.0, 300.0)
    both = replace(big, patches=big.patches + primitives.plate(100.0, 100.0, z=-100.0).patches)
    s1 = _sigma(big, f, d, ptd=False)
    s2 = _sigma(both, f, d, ptd=False)
    s3 = _sigma(both, f, d, ptd=False, shadowing=False)
    err = np.abs(_db(s2[..., 0, 0]) - _db(s1[..., 0, 0])).max()
    leak = np.abs(_db(s3[..., 0, 0]) - _db(s1[..., 0, 0])).max()
    return Check("shadowing: plate hidden behind a larger plate", float(err), 0.01, "dB", f"without the mask the hidden plate changes the result by {leak:.1f} dB")


def _mean_db_loss(freqs):
    import jax.numpy as jnp

    k = 2 * np.pi * np.asarray(freqs) / _config.C0

    def loss(I):
        sig = (jnp.asarray(k) ** 2 / jnp.pi)[:, None, None, None] * jnp.abs(I) ** 2
        return 10.0 * jnp.log10(jnp.mean(sig[..., 0, 0] + sig[..., 1, 1]))

    return loss


def _gradient_error(problem, loss, h=1e-5, seed=1):
    import jax.numpy as jnp

    eng = RcsEngine(problem)
    _, g, _ = eng.value_and_grad(loss)
    dx = np.random.default_rng(seed).normal(size=g.shape)
    dx /= np.linalg.norm(dx)
    vp = float(loss(jnp.asarray(eng.amplitudes(problem.x0 + h * dx))))
    vm = float(loss(jnp.asarray(eng.amplitudes(problem.x0 - h * dx))))
    fd = (vp - vm) / (2 * h)
    return abs(float((g * dx).sum()) - fd) / max(abs(fd), 1e-12)


def check_gradient_surface() -> Check:
    f = np.array([8e9, 12e9])
    d = Directions.monostatic_grid([0.0, 30.0, 90.0], [0.0, 20.0])
    pr = build_problem(load_cad(None), f, d, 0.1, shadow_width=0.05, shadowing=False)
    return Check("gradient: smooth NURBS body, autodiff vs central differences", _gradient_error(pr, _mean_db_loss(f)), 1e-6, "rel", "random control-point direction")


def check_gradient_edges() -> Check:
    f = np.array([8e9, 12e9])
    # elevations off zero: a radar exactly in the plane of a flat face sits on the
    # grazing kink of the diffraction coefficients, where only one-sided derivatives exist
    d = Directions.monostatic_grid([0.0, 20.0, 140.0], [5.0, 12.0])
    pr = build_problem(primitives.wedge(150.0, 120.0), f, d, 1e-3, shadow_width=0.05, shadowing=False)
    return Check("gradient: body with sharp edges (PO + PTD)", _gradient_error(pr, _mean_db_loss(f), h=1e-4), 1e-5, "rel", "edge position and wedge angle are differentiated")


def check_gradient_bounce() -> Check:
    f = np.array([10e9])
    d = Directions.monostatic_grid([45.0, 30.0], [0.0])
    pr = build_problem(primitives.dihedral(100.0, 100.0), f, d, 1e-3, ptd=False, bounce=True)
    return Check("gradient: two-bounce term", _gradient_error(pr, _mean_db_loss(f), h=1e-4), 1e-5, "rel", "hit points and ray lengths are differentiated")


def check_streaming() -> Check:
    f = np.array([8e9, 12e9])
    d = Directions.monostatic_grid([0.0, 30.0, 90.0], [0.0, 20.0])
    pr = build_problem(load_cad(None), f, d, 0.1)
    loss = _mean_db_loss(f)
    one = RcsEngine(pr)
    many = RcsEngine(replace(pr, max_elements=2**13, angle_chunk=4, freq_chunk=1))
    a1, a2 = one.amplitudes(), many.amplitudes()
    g1, g2 = one.value_and_grad(loss)[1], many.value_and_grad(loss)[1]
    err = max(np.abs(a1 - a2).max() / np.abs(a1).max(), np.abs(g1 - g2).max() / np.abs(g1).max())
    return Check("streaming: tiled sum equals the all-at-once sum (value and gradient)", float(err), 1e-10, "rel", f"{many.stats['surface_calls']} batches of {many.stats['batch_nodes']} nodes vs 1")


CHECKS: List[Callable[[], Check]] = [
    check_float64, check_sphere, check_plate, check_knife_edge, check_wedge, check_dihedral, check_shadowing,
    check_gradient_surface, check_gradient_edges, check_gradient_bounce, check_streaming,
]


def run_all(progress: Callable[[Check], None] | None = None) -> List[Check]:
    out = []
    for fn in CHECKS:
        c = fn()
        out.append(c)
        if progress:
            progress(c)
    return out
