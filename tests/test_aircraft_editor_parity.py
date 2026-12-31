"""The TypeScript proxy is checked (vitest) against reference values from the Python profile
library. This guard fails when that committed reference no longer matches profiles.py, so the
60 FPS proxy and the exact B-Rep cannot drift apart silently."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("OCP")
FRONTEND = Path(__file__).resolve().parents[1] / "aircraft_editor" / "frontend"


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and a and not isinstance(a[0], (dict, list, str)) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in a):
        assert np.allclose(a, b, atol=1e-8), path
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        assert abs(a - b) < 1e-8, path
    else:
        assert a == b, path


def test_frontend_reference_matches_python_profiles():
    spec = importlib.util.spec_from_file_location("make_reference", FRONTEND / "scripts" / "make_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    committed = json.loads((FRONTEND / "src" / "geometry" / "__fixtures__" / "reference.json").read_text())
    _close(json.loads(json.dumps(mod.build())), committed)
