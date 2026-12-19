"""Part Studio: the parametric modelling core of the platform (multi-body, history-based,
with a 2D constraint solver, direct editing, variables and configurations)."""
from .expressions import ExpressionError, Quantity, evaluate
from .sketch import Sketch, SketchError, SolveResult
from .state import FeatureError
from .studio import PartStudio, Result, StudioError
from .features import REGISTRY as FEATURES, ISO_METRIC
from . import surfacing, sheetmetal, frames  # noqa: F401  (register their features)
from . import script  # noqa: F401  (registers the custom feature)
from .script import ScriptError, compile_script

from .assembly import Assembly, AssemblyError
from . import standard_content

__all__ = ["Assembly", "AssemblyError", "standard_content", "PartStudio", "Result", "Sketch", "SolveResult", "Quantity", "evaluate", "FEATURES", "ISO_METRIC",
           "ExpressionError", "script", "ScriptError", "compile_script", "SketchError", "FeatureError", "StudioError"]
