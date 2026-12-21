"""FEA against closed-form beam theory (mm, N, MPa, tonne)."""
import math

import numpy as np
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("scipy")

from part_studio import PartStudio, Sketch  # noqa: E402
from simulation import Study  # noqa: E402

L, B, H = 100.0, 10.0, 10.0
E, NU, RHO = 210000.0, 0.3, 7850e-12
I, A = B * H ** 3 / 12, B * H


@pytest.fixture(scope="module")
def beam():
    ps = PartStudio()
    s = Sketch()
    s.rectangle(0, 0, B, H)
    ps.add("extrude", id="beam", profile=ps.add_sketch("right", s), depth=L)
    res = ps.regenerate()
    assert res.ok
    return res


def test_cantilever_static(beam):
    r = Study(beam, material="steel").fix("face:beam.start").force("face:beam.end", [0, 0, -100]).solve_static(mesh_size=4)
    G = E / (2 * (1 + NU))
    theory = 100 * L ** 3 / (3 * E * I) + 100 * L / (5 / 6 * G * A)
    tip = -r.at([L, B / 2, H / 2])["displacement"][2]
    assert tip == pytest.approx(theory, rel=0.03)
    assert r.max_von_mises == pytest.approx(100 * L * (H / 2) / I, rel=0.08)
    assert np.allclose(r.reaction_force, [0, 0, 100], atol=1e-5)
    assert r.safety_factor > 1
    s = r.summary()
    assert s["elements"] > 100 and s["max_displacement_mm"] > 0


def test_uniaxial_tension_is_exact(beam):
    r = Study(beam, material="steel").fix("face:beam.start").pressure("face:beam.end", -50).solve_static(mesh_size=5)
    mid = r.at([L / 2, B / 2, H / 2])
    assert mid["von_mises"] == pytest.approx(50.0, rel=0.02)
    assert r.at([L, B / 2, H / 2])["displacement"][0] == pytest.approx(50 * L / E, rel=0.03)


def test_modal_frequencies(beam):
    m = Study(beam, material="steel").fix("face:beam.start").solve_modal(3, mesh_size=4)
    f1 = 1.875104 ** 2 / (2 * math.pi) * math.sqrt(E * I / (RHO * A * L ** 4))
    assert m.frequencies[0] == pytest.approx(f1, rel=0.02)
    assert m.frequencies[1] == pytest.approx(f1, rel=0.02)          # square section: two equal bending modes
    assert m.mass * 1000 == pytest.approx(7850 * L * B * H * 1e-9, rel=1e-6)
    free = Study(beam, material="steel").solve_modal(2, mesh_size=4)
    assert free.frequencies[0] > 1000                               # the six rigid-body modes are dropped


def test_unconstrained_static_is_rejected(beam):
    with pytest.raises(Exception) as e:
        Study(beam, material="steel").force("face:beam.end", [0, 0, -1]).solve_static(mesh_size=6)
    assert "fix" in str(e.value).lower() or "constrain" in str(e.value).lower()


def test_result_exports(beam, tmp_path):
    r = Study(beam, material="aluminium_6061").fix("face:beam.start").gravity([0, 0, -9810]).solve_static(mesh_size=6)
    p = r.plot("von_mises")
    assert len(p["vertices"]) and len(p["triangles"]) and len(p["values"]) == len(p["vertices"])
    path = r.export_vtk(tmp_path / "r.vtk")
    assert open(path).readline().startswith("# vtk")
