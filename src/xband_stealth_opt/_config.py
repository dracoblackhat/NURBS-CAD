"""Process-wide numerical settings. Imported first by every module that uses JAX.

Double precision is mandatory: at 12 GHz the wavelength is 25 mm and the
two-way phase 2 k . r reaches thousands of radians on a metre-sized body, so
single precision destroys the phase. There is deliberately no opt-out.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

C0 = 299_792_458.0  # speed of light [m/s]
ETA0 = 376.730313668  # free-space impedance [ohm]


def assert_x64() -> None:
    import jax.numpy as jnp

    if jnp.zeros(()).dtype != jnp.float64:  # pragma: no cover - defensive
        raise RuntimeError("xband_stealth_opt needs jax_enable_x64=True (float64 phases)")
