"""Closed-form references used to validate the solvers."""

from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .materials import C0, ETA0

__all__ = ["mie_ibc_coefficients", "mie_ibc_backscatter", "mie_ibc_bistatic", "mie_sheet_backscatter"]


def mie_ibc_coefficients(x: float, zeta: complex, n_max: int = None):
    """Mie coefficients (a_n, b_n), n = 1..n_max, of a sphere of size
    parameter x = k a with normalised surface impedance zeta = Z_s / eta0
    (exp(+j w t) convention for zeta; zeta = 0 is a perfect conductor)."""
    if n_max is None:
        n_max = int(np.ceil(x + 4.05 * x ** (1 / 3) + 10))
    n = np.arange(1, n_max + 1)
    z = np.conj(complex(zeta))  # formulas below are written for exp(-i w t)
    jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, dhn = jn + 1j * yn, djn + 1j * dyn
    psi, dpsi = x * jn, jn + x * djn
    xi, dxi = x * hn, hn + x * dhn
    a = (dpsi + 1j * z * psi) / (dxi + 1j * z * xi)
    b = (psi - 1j * z * dpsi) / (xi - 1j * z * dxi)
    return a, b


def mie_ibc_backscatter(radius: float, freqs, zs=0.0) -> np.ndarray:
    """Monostatic RCS [m^2] of an impedance sphere. ``zs`` [ohm]: scalar or
    one value per frequency."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    zs = np.broadcast_to(np.asarray(zs, complex), freqs.shape)
    out = np.empty(len(freqs))
    for i, (f, z) in enumerate(zip(freqs, zs)):
        k = 2 * np.pi * f / C0
        a, b = mie_ibc_coefficients(k * radius, z / ETA0)
        n = np.arange(1, len(a) + 1)
        out[i] = np.pi / k**2 * abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2
    return out


def mie_ibc_bistatic(radius: float, freq: float, theta_deg, zs=0.0):
    """Bistatic RCS [m^2] versus scattering angle theta (0 = forward,
    180 = backscatter). Returns (sigma_perp, sigma_par): receive and
    transmit polarisation both perpendicular / both parallel to the
    scattering plane."""
    k = 2 * np.pi * freq / C0
    a, b = mie_ibc_coefficients(k * radius, complex(zs) / ETA0)
    mu = np.cos(np.deg2rad(np.atleast_1d(np.asarray(theta_deg, float))))
    N = len(a)
    pi_n = np.zeros((N + 1,) + mu.shape)
    tau_n = np.zeros_like(pi_n)
    pi_n[1] = 1.0
    tau_n[1] = mu
    for n in range(2, N + 1):
        pi_n[n] = ((2 * n - 1) * mu * pi_n[n - 1] - n * pi_n[n - 2]) / (n - 1)
        tau_n[n] = n * mu * pi_n[n] - (n + 1) * pi_n[n - 1]
    n = np.arange(1, N + 1)
    c = ((2 * n + 1) / (n * (n + 1)))[:, None]
    S1 = np.sum(c * (a[:, None] * pi_n[1:] + b[:, None] * tau_n[1:]), 0)
    S2 = np.sum(c * (a[:, None] * tau_n[1:] + b[:, None] * pi_n[1:]), 0)
    return 4 * np.pi / k**2 * np.abs(S1) ** 2, 4 * np.pi / k**2 * np.abs(S2) ** 2


def mie_sheet_backscatter(radius: float, freqs, rs) -> np.ndarray:
    """Monostatic RCS [m^2] of a hollow, infinitely thin resistive spherical
    shell of sheet resistance ``rs`` [ohm / square] (exact: the wave also
    penetrates the shell; rs = 0 is a PEC sphere, rs -> inf is nothing).
    Sheet condition: E_tan continuous, n x (H_out - H_in) = E_tan / rs."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    rs = np.broadcast_to(np.asarray(rs, complex), freqs.shape)
    out = np.empty(len(freqs))
    for i, (f, r_) in enumerate(zip(freqs, rs)):
        k = 2 * np.pi * f / C0
        x = k * radius
        n = np.arange(1, int(np.ceil(x + 4.05 * x ** (1 / 3) + 10)) + 1)
        rho = np.conj(r_) / ETA0
        jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
        yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
        psi, dpsi = x * jn, jn + x * djn
        xi, dxi = x * (jn + 1j * yn), (jn + 1j * yn) + x * (djn + 1j * dyn)
        a = dpsi**2 / (dxi * dpsi + rho)
        b = psi**2 / (xi * psi + rho)
        out[i] = np.pi / k**2 * abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2
    return out
