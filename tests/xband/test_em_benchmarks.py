"""Physics benchmarks (the same checks ``xband-stealth-opt validate`` runs)."""

import numpy as np
import pytest

from xband_stealth_opt import validation as val


@pytest.mark.parametrize("check", val.CHECKS, ids=lambda f: f.__name__.replace("check_", ""))
def test_benchmark(check):
    c = check()
    assert c.passed, f"{c.name}: {c.value:.4g} {c.unit} exceeds {c.limit:g}"


def test_mie_series_limits():
    from xband_stealth_opt.em.analytic import sphere_mie_backscatter

    # optical limit and the Rayleigh limit 9 (ka)^4 pi a^2
    assert abs(sphere_mie_backscatter(1.0, [30e9])[0] / np.pi - 1.0) < 0.02
    ka = 0.05
    f = ka * 299792458.0 / (2 * np.pi)
    assert abs(sphere_mie_backscatter(1.0, [f])[0] / (9 * ka**4 * np.pi) - 1.0) < 0.02
