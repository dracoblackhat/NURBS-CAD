"""Alias of :mod:`propulsion_core.cad_ocp` (the module's original name)."""
import sys

from . import cad_ocp

sys.modules[__name__] = cad_ocp
