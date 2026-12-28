"""Look directions and polarisation bases.

Angles: azimuth ``az`` in the x-y plane from +x towards +y, elevation ``el``
from the x-y plane towards +z, degrees. ``r_hat(az, el)`` points from the body
*towards* the radar. Polarisation basis at every direction: H = phi_hat,
V = d r_hat / d el. Amplitudes and cross sections carry a (receive, transmit)
2 x 2 block, index 0 = H, 1 = V, so ``[..., 1, 1]`` is VV and ``[..., 0, 1]``
is HV (receive H, transmit V). Time convention exp(+j w t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = ["Directions", "direction", "pol_basis", "POL_INDEX"]

POL_INDEX = {"HH": (0, 0), "HV": (0, 1), "VH": (1, 0), "VV": (1, 1)}


def direction(az_deg, el_deg) -> np.ndarray:
    az = np.deg2rad(np.asarray(az_deg, dtype=float))
    el = np.deg2rad(np.asarray(el_deg, dtype=float))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def pol_basis(az_deg, el_deg) -> np.ndarray:
    """(..., 2, 3) unit vectors [H, V]."""
    az = np.deg2rad(np.asarray(az_deg, dtype=float))
    el = np.deg2rad(np.asarray(el_deg, dtype=float))
    H = np.stack([-np.sin(az), np.cos(az), np.zeros_like(az)], -1)
    V = np.stack([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)], -1)
    return np.stack([H, V], -2)


@dataclass
class Directions:
    """``A`` transmit / receive geometries."""

    k_inc: np.ndarray  # (A, 3) propagation direction of the incident wave
    s_obs: np.ndarray  # (A, 3) direction towards the receiver
    e_inc: np.ndarray  # (A, 2, 3) transmit polarisation vectors [H, V]
    e_obs: np.ndarray  # (A, 2, 3) receive polarisation vectors [H, V]
    shape: Tuple[int, ...] = ()  # grid shape of the angle axes, for reshaping results
    monostatic: bool = True
    az: np.ndarray = None  # (A,) receiver azimuth [deg]
    el: np.ndarray = None  # (A,) receiver elevation [deg]

    @property
    def n(self) -> int:
        return int(self.k_inc.shape[0])

    @staticmethod
    def _grid(az, el, meshgrid):
        az = np.atleast_1d(np.asarray(az, float))
        el = np.atleast_1d(np.asarray(el, float))
        if meshgrid and az.ndim == 1 and el.ndim == 1:
            az, el = np.meshgrid(az, el, indexing="ij")
        else:
            az, el = np.broadcast_arrays(az, el)
        return az, el

    @classmethod
    def monostatic_grid(cls, az, el=0.0, meshgrid: bool = True) -> "Directions":
        az, el = cls._grid(az, el, meshgrid)
        shape = az.shape
        az, el = az.ravel(), el.ravel()
        r = direction(az, el)
        e = pol_basis(az, el)
        return cls(-r, r, e, e, shape, True, az, el)

    @classmethod
    def bistatic_grid(cls, inc_az: float, inc_el: float, az, el=0.0, meshgrid: bool = True) -> "Directions":
        az, el = cls._grid(az, el, meshgrid)
        shape = az.shape
        az, el = az.ravel(), el.ravel()
        A = az.size
        ki = np.broadcast_to(-direction(inc_az, inc_el), (A, 3)).copy()
        ei = np.broadcast_to(pol_basis(inc_az, inc_el), (A, 2, 3)).copy()
        return cls(ki, direction(az, el), ei, pol_basis(az, el), shape, False, az, el)

    def take(self, idx) -> "Directions":
        idx = np.asarray(idx)
        return Directions(self.k_inc[idx], self.s_obs[idx], self.e_inc[idx], self.e_obs[idx], (len(idx),),
                          self.monostatic, self.az[idx], self.el[idx])
