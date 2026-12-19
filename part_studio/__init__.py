"""Part Studio: the parametric modelling core of the platform (multi-body, history-based,
with a 2D constraint solver, direct editing, variables and configurations)."""
from .expressions import ExpressionError, Quantity, evaluate
from .sketch import Sketch, SketchError, SolveResult
from .state import FeatureError
from .studio import PartStudio, Result, StudioError
from .features import REGISTRY as FEATURES, ISO_METRIC
from . import surfacing, sheetmetal, frames  # noqa: F401  (register their features)

__all__ = ["PartStudio", "Result", "Sketch", "SolveResult", "Quantity", "evaluate", "FEATURES", "ISO_METRIC",
           "ExpressionError", "SketchError", "FeatureError", "StudioError"]
