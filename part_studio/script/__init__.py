"""PartScript: the built-in language for custom parametric features.

A script declares one or more features with typed parameters.  Added to a Part Studio they
show up in the toolbar next to the native features and are stored in the document.

    feature Plate {
        name: "Plate";
        param length width = 40 mm { min: 1 mm };
        param length thickness = 5 mm;
        body {
            var s = sketch("top");
            s.rectangle(0 mm, 0 mm, width, width);
            extrude({ profile: s, depth: thickness });
        }
    }
"""
from __future__ import annotations

import hashlib
import os

from ..features import feature
from ..state import FeatureError
from .interpreter import BLOCKED, BUILTINS, Module, Run, ScriptError, native_names, run_script
from .parser import PARAM_TYPES, TYPES, UNITS, parse

LIBRARY_DIR = os.path.join(os.path.dirname(__file__), "library")
EXTENSION = ".pscript"
_COMPILED: dict = {}


def compile_script(source: str) -> Module:
    """Parse and check a script.  Syntax errors raise ScriptError; other findings are in
    ``module.errors``.  Compiled modules are cached by source text."""
    if not isinstance(source, str):
        raise ScriptError("script source must be text")
    if len(source) > 400_000:
        raise ScriptError("script is too large")
    key = hashlib.sha1(source.encode()).hexdigest()
    mod = _COMPILED.get(key)
    if mod is None:
        if len(_COMPILED) > 200:
            _COMPILED.clear()
        try:
            mod = Module(source)
        except RecursionError:
            raise ScriptError("script is nested too deeply") from None
        _COMPILED[key] = mod
    return mod


def diagnose(source: str) -> list:
    """All compile-time findings as [{message, line, column}] (empty when the script is clean)."""
    try:
        return [e.as_dict() for e in compile_script(source).errors]
    except ScriptError as e:
        return [e.as_dict()]


def library() -> dict:
    """Bundled example scripts: name -> source."""
    out = {}
    if os.path.isdir(LIBRARY_DIR):
        for fn in sorted(os.listdir(LIBRARY_DIR)):
            if fn.endswith(EXTENSION):
                with open(os.path.join(LIBRARY_DIR, fn)) as fh:
                    out[fn[:-len(EXTENSION)]] = fh.read()
    return out


def user_library_dir() -> str:
    """Folder of the user's saved scripts ($NURBS_CAD_SCRIPTS, $NURBS_CAD_DATA/scripts or ~/.nurbs-cad/scripts)."""
    if os.environ.get("NURBS_CAD_SCRIPTS"):
        return os.path.abspath(os.environ["NURBS_CAD_SCRIPTS"])
    if os.environ.get("NURBS_CAD_DATA"):
        return os.path.join(os.path.abspath(os.environ["NURBS_CAD_DATA"]), "scripts")
    return os.path.join(os.path.expanduser("~"), ".nurbs-cad", "scripts")


def all_scripts(directory: str | None = None) -> dict:
    """Bundled and saved scripts: name -> (source, "bundled" | "saved").  Saved scripts win."""
    out = {n: (src, "bundled") for n, src in library().items()}
    directory = directory or user_library_dir()
    if os.path.isdir(directory):
        for fn in sorted(os.listdir(directory)):
            if fn.endswith(EXTENSION):
                try:
                    with open(os.path.join(directory, fn)) as fh:
                        out[fn[:-len(EXTENSION)]] = (fh.read(), "saved")
                except OSError:
                    pass
    return out


def features_of(source: str) -> list:
    """Toolbar entries of a script ([] when it does not compile)."""
    try:
        mod = compile_script(source)
        return mod.schema() if mod.ok else []
    except (ScriptError, RecursionError):
        return []


@feature("custom")
def feat_custom(ctx, p):
    """A feature written in PartScript.  ``__source__`` is filled in by the Part Studio."""
    src = p.get("__source__")
    name = p.get("feature")
    if src is None:
        raise FeatureError(f"custom feature '{name}' is not defined in this document (add its script first)")
    try:
        return run_script(compile_script(src), name, ctx, p.get("args") or {})
    except ScriptError as e:
        raise FeatureError(f"{name}: {e}") from e


__all__ = ["compile_script", "diagnose", "library", "all_scripts", "features_of", "user_library_dir", "run_script", "Module", "Run", "ScriptError", "BUILTINS",
           "BLOCKED", "TYPES", "PARAM_TYPES", "UNITS", "native_names", "parse", "LIBRARY_DIR", "EXTENSION"]
