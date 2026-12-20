"""Alias of :mod:`propulsion_core.cycle_jax` (the module's original name)."""
import sys

from . import cycle_jax

sys.modules[__name__] = cycle_jax
