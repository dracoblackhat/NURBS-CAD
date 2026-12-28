"""Handbook drag build-up: standard atmosphere, skin friction with form factors, transonic wave drag."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = ["atmosphere", "skin_friction", "wing_form_factor", "body_form_factor", "korn_wave_drag"]


def atmosphere(altitude_m: float) -> dict:
    """International Standard Atmosphere up to 20 km: T [K], p [Pa], rho [kg/m^3], a [m/s], mu [Pa s]."""
    h = float(np.clip(altitude_m, 0.0, 20000.0))
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** 5.25588
    else:
        T = 216.65
        p = 22632.06 * np.exp(-9.80665 * (h - 11000.0) / (287.05287 * T))
    rho = p / (287.05287 * T)
    mu = 1.458e-6 * T**1.5 / (T + 110.4)
    return dict(T=T, p=p, rho=rho, a=float(np.sqrt(1.4 * 287.05287 * T)), mu=mu)


def skin_friction(reynolds, mach):
    """Fully turbulent flat plate (Prandtl-Schlichting with a compressibility factor)."""
    return 0.455 / jnp.log10(jnp.maximum(reynolds, 1e3)) ** 2.58 / (1.0 + 0.144 * mach**2) ** 0.65


def wing_form_factor(tc, mach, sweep_mid_rad, x_tmax: float = 0.4):
    """Raymer's form factor of a lifting surface; ``sweep_mid_rad`` is the sweep of the maximum-thickness line."""
    return (1.0 + 0.6 / x_tmax * tc + 100.0 * tc**4) * (1.34 * max(mach, 0.2) ** 0.18 * jnp.cos(sweep_mid_rad) ** 0.28)


def body_form_factor(fineness):
    """Raymer's form factor of a smooth fuselage; ``fineness`` = length / equivalent diameter."""
    return 1.0 + 60.0 / fineness**3 + fineness / 400.0


def korn_wave_drag(mach, cl, tc, sweep_mid_rad, kappa: float = 0.87):
    """Compressibility drag from the Korn equation with simple sweep theory
    (Mason): CD_w = 20 (M - M_crit)^4 above the critical Mach number."""
    c = jnp.cos(sweep_mid_rad)
    mdd = kappa / c - tc / c**2 - cl / (10.0 * c**3)
    mcrit = mdd - (0.1 / 80.0) ** (1.0 / 3.0)
    return 20.0 * jnp.maximum(mach - mcrit, 0.0) ** 4
