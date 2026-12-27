"""Closed-form references used by ``validate`` and the tests."""

from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .._config import C0

__all__ = [
    "sphere_mie_backscatter", "sphere_optics", "plate_po_backscatter", "edge_broadside_rcs",
    "wedge_coefficients_np", "dihedral_peak_rcs",
]


def sphere_optics(radius: float) -> float:
    """High-frequency limit pi a^2 [m^2]."""
    return float(np.pi * radius**2)


def sphere_mie_backscatter(radius: float, freqs) -> np.ndarray:
    """Exact (Mie series) monostatic RCS [m^2] of a perfectly conducting sphere."""
    out = []
    for f in np.atleast_1d(np.asarray(freqs, float)):
        x = 2 * np.pi * f / C0 * radius
        nmax = int(x + 4 * x ** (1 / 3) + 10)
        n = np.arange(1, nmax + 1)
        jn, jnp_ = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
        yn, ynp = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
        h, hp = jn - 1j * yn, jnp_ - 1j * ynp  # h_n^(2) for exp(+j w t)
        a = jn / h
        b = (jn + x * jnp_) / (h + x * hp)
        s = np.sum((-1.0) ** n * (2 * n + 1) * (b - a))
        out.append(np.pi * radius**2 * abs(s) ** 2 / x**2)
    return np.asarray(out)


def plate_po_backscatter(a: float, b: float, freq: float, theta_deg, phi_deg=0.0) -> np.ndarray:
    """Physical-optics monostatic RCS [m^2] of an a x b flat plate (a along x,
    b along y, normal z); theta from the normal, phi from x."""
    lam = C0 / freq
    k = 2 * np.pi / lam
    th = np.deg2rad(np.asarray(theta_deg, float))
    ph = np.deg2rad(np.asarray(phi_deg, float))
    X = k * a * np.sin(th) * np.cos(ph)
    Y = k * b * np.sin(th) * np.sin(ph)
    return 4 * np.pi * (a * b) ** 2 / lam**2 * (np.cos(th) * np.sinc(X / np.pi) * np.sinc(Y / np.pi)) ** 2


def wedge_coefficients_np(phi, phi0, alpha):
    """Exact wedge diffraction coefficients (f: E parallel to the edge, g: perpendicular)."""
    n = alpha / np.pi
    c = np.cos(np.pi / n)
    s = np.sin(np.pi / n) / n
    a = 1.0 / (c - np.cos((phi - phi0) / n))
    b = 1.0 / (c - np.cos((phi + phi0) / n))
    return s * (a - b), s * (a + b)


def edge_broadside_rcs(length: float, coefficient) -> float:
    """RCS [m^2] of a straight edge of ``length`` seen broadside: L^2 |f|^2 / pi."""
    return float(length**2 * abs(coefficient) ** 2 / np.pi)


def dihedral_peak_rcs(a: float, b: float, freq: float) -> float:
    """Peak (double-bounce) RCS [m^2] of a 90 degree dihedral with a x b plates
    (b along the fold), seen along the bisector: 8 pi a^2 b^2 / lambda^2."""
    lam = C0 / freq
    return float(8 * np.pi * a**2 * b**2 / lam**2)
