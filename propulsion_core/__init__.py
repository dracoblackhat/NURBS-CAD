"""propulsion_core: differentiable 2-stream / 3-stream jet engine design.

Layers (each usable on its own):
  cycle     JAX design-point thermodynamic cycle (exact gradients)
  optimize  SciPy L-BFGS-B / SLSQP on top of jax.value_and_grad
  sizing    flowpath, stage counts, blade rows
  cad       OpenCascade solids, tagged STEP, GLB, STL
  api       FastAPI router + single-page wizard
"""
import jax

jax.config.update("jax_enable_x64", True)

from .cycle import Architecture, DEFAULTS, PRESETS, analyze, cycle_fn  # noqa: E402
from .optimize import optimize  # noqa: E402
from .sizing import size_engine  # noqa: E402
from .design import design_point  # noqa: E402
from .schemas import EngineSpec, USE_CASES  # noqa: E402
from .optimizer import auto_balance, auto_balance_engine  # noqa: E402

__all__ = ["Architecture", "DEFAULTS", "PRESETS", "analyze", "cycle_fn",
           "optimize", "size_engine", "design_point", "EngineSpec", "USE_CASES",
           "auto_balance", "auto_balance_engine"]
