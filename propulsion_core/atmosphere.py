"""International Standard Atmosphere in pure JAX (float64).

The textbook ISA has kinks in the temperature lapse at 11 km and 20 km. Here
each layer's closed-form temperature and pressure are blended across the
boundary with a logistic weight of width ``BLEND`` metres, so every output is
infinitely differentiable in altitude. The layer formulas agree in value and
in pressure slope at the boundaries, so the blend is exact at 0, 11 and 20 km
and within 0.3 K / 0.02 % of the tabulated ISA elsewhere.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

G0 = 9.80665
R_AIR = 287.053
T_SL, P_SL = 288.15, 101325.0
LAPSE = 0.0065
H_TROP, H_STRAT = 11000.0, 20000.0
T_TROP = T_SL - LAPSE * H_TROP                 # 216.65 K
LAPSE_UP = -0.001                              # 20 to 32 km: +1 K/km
BLEND = 100.0


@jax.jit
def isa(alt, dtisa=0.0):
    """(T0 [K], P0 [Pa], rho0 [kg/m^3]) at geopotential altitude ``alt`` [m],
    valid from -500 m to 32 km. ``dtisa`` shifts temperature at constant pressure."""
    alt = jnp.asarray(alt, dtype=jnp.float64)
    # layer formulas, each continued analytically outside its own layer
    t1 = T_SL - LAPSE * alt
    p1 = P_SL * (jnp.maximum(t1, 1.0) / T_SL) ** (G0 / (R_AIR * LAPSE))
    p11 = P_SL * (T_TROP / T_SL) ** (G0 / (R_AIR * LAPSE))
    p2 = p11 * jnp.exp(-G0 * (alt - H_TROP) / (R_AIR * T_TROP))
    p20 = p11 * jnp.exp(-G0 * (H_STRAT - H_TROP) / (R_AIR * T_TROP))
    t3 = T_TROP - LAPSE_UP * (alt - H_STRAT)
    p3 = p20 * (jnp.maximum(t3, 1.0) / T_TROP) ** (G0 / (R_AIR * LAPSE_UP))
    w1 = jax.nn.sigmoid((alt - H_TROP) / BLEND)
    w2 = jax.nn.sigmoid((alt - H_STRAT) / BLEND)
    t = (1 - w1) * t1 + w1 * ((1 - w2) * T_TROP + w2 * t3)
    # blend pressure in log space (it spans orders of magnitude)
    lp = (1 - w1) * jnp.log(p1) + w1 * ((1 - w2) * jnp.log(p2) + w2 * jnp.log(p3))
    p = jnp.exp(lp)
    t = t + dtisa
    return t, p, p / (R_AIR * t)


def speed_of_sound(t, gamma=1.4):
    return jnp.sqrt(gamma * R_AIR * t)
