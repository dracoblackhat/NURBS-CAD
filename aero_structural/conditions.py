"""Flight condition: free stream state, wind axes and wall-spacing estimates.

Body frame used by the whole package (geometry is re-oriented to it on load):
x points aft (nose at min x), y to starboard, z up.  Positive angle of attack
puts a +z component in the free stream, positive sideslip means the wind comes
from starboard (free stream has a -y component).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from . import atmosphere as atm


@dataclass
class FlightCondition:
    mach: float | None = None
    velocity: float | None = None        # m/s, used when mach is None
    altitude: float = 0.0                # m
    alpha: float = 0.0                   # deg
    beta: float = 0.0                    # deg
    delta_t: float = 0.0                 # ISA offset, K
    turbulence_intensity: float = 0.003  # free stream, fraction
    viscosity_ratio: float = 2.0         # nut / nu in the free stream

    def __post_init__(self):
        if self.mach is None and self.velocity is None:
            raise ValueError("give mach or velocity")
        self.T, self.p, self.rho = atm.isa(self.altitude, self.delta_t)
        self.a = atm.speed_of_sound(self.T)
        if self.mach is None:
            self.mach = self.velocity / self.a
        else:
            self.velocity = self.mach * self.a
        self.mu = atm.sutherland_mu(self.T)
        self.nu = self.mu / self.rho
        self.q = 0.5 * self.rho * self.velocity ** 2

    # -- wind axes ---------------------------------------------------------
    @property
    def drag_dir(self) -> np.ndarray:
        a, b = math.radians(self.alpha), math.radians(self.beta)
        return np.array([math.cos(a) * math.cos(b), -math.sin(b), math.sin(a) * math.cos(b)])

    @property
    def lift_dir(self) -> np.ndarray:
        a = math.radians(self.alpha)
        return np.array([-math.sin(a), 0.0, math.cos(a)])

    @property
    def side_dir(self) -> np.ndarray:
        return np.cross(self.lift_dir, self.drag_dir)

    @property
    def u_inf(self) -> np.ndarray:
        return self.velocity * self.drag_dir

    # -- derived -----------------------------------------------------------
    def reynolds(self, length: float) -> float:
        return self.velocity * length / self.nu

    @property
    def k_inf(self) -> float:
        return 1.5 * (self.turbulence_intensity * self.velocity) ** 2

    @property
    def omega_inf(self) -> float:
        return self.k_inf / (self.nu * self.viscosity_ratio)

    def first_cell_height(self, length: float, y_plus: float = 50.0) -> float:
        """Wall-normal height of the first cell for a target y+ (flat-plate estimate)."""
        re = max(self.reynolds(length), 1e3)
        cf = 0.026 / re ** (1.0 / 7.0)
        u_tau = math.sqrt(cf * self.q / self.rho)
        return y_plus * self.nu / u_tau

    @property
    def regime(self) -> str:
        m = self.mach
        return "incompressible" if m < 0.3 else "subsonic" if m < 0.8 else "transonic" if m < 1.2 else "supersonic"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(T=self.T, p=self.p, rho=self.rho, a=self.a, mu=self.mu, nu=self.nu, q=self.q,
                 regime=self.regime, u_inf=self.u_inf.tolist())
        return d
