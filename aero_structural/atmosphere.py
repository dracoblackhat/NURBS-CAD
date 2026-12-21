"""International Standard Atmosphere (to 47 km) and air transport properties."""
from __future__ import annotations

import math

R_AIR = 287.05287
GAMMA = 1.4
G0 = 9.80665
# (base altitude m, base temperature K, lapse rate K/m)
_LAYERS = [(0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, 0.001),
           (32000.0, 228.65, 0.0028), (47000.0, 270.65, 0.0)]
P0 = 101325.0


def isa(altitude_m: float, delta_t: float = 0.0):
    """Return (T, p, rho) at a geopotential altitude; ``delta_t`` is an ISA offset in K."""
    h = min(max(float(altitude_m), -1000.0), 47000.0)
    p = P0
    for (hb, tb, lapse), nxt in zip(_LAYERS, _LAYERS[1:] + [(1e9, 0, 0)]):
        top = min(h, nxt[0])
        if lapse == 0.0:
            p_top = p * math.exp(-G0 * (top - hb) / (R_AIR * tb))
        else:
            p_top = p * ((tb + lapse * (top - hb)) / tb) ** (-G0 / (R_AIR * lapse))
        if h <= nxt[0]:
            t = tb + lapse * (h - hb) + delta_t
            return t, p_top, p_top / (R_AIR * t)
        p = p_top
    raise AssertionError("unreachable")


def sutherland_mu(t: float) -> float:
    """Dynamic viscosity of air [Pa s]."""
    return 1.458e-6 * t ** 1.5 / (t + 110.4)


def speed_of_sound(t: float) -> float:
    return math.sqrt(GAMMA * R_AIR * t)
