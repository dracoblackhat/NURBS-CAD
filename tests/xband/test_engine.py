"""Engine behaviour: workers, materials, memory, range profile, schemas, CLI."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from xband_stealth_opt.cad import load_cad, primitives
from xband_stealth_opt.em.directions import Directions
from xband_stealth_opt.em.engine import RcsEngine, build_problem
from xband_stealth_opt.em.po_ptd_solver import range_profile, solve_rcs
from xband_stealth_opt.schemas import FrequencySweepConfig, RunConfig, SolverConfig, ThreatSectorConfig
from xband_stealth_opt.validation import _mean_db_loss

SRC = str(Path(__file__).resolve().parents[2] / "src")
F2 = np.array([8e9, 12e9])
D6 = Directions.monostatic_grid([0.0, 30.0, 90.0], [0.0, 20.0])


def test_two_worker_processes_give_the_same_value_and_gradient():
    pr = build_problem(load_cad(None), F2, D6, 0.1)
    loss = _mean_db_loss(F2)
    one = RcsEngine(pr)
    two = RcsEngine(pr, workers=2)
    try:
        a1, a2 = one.amplitudes(), two.amplitudes()
        g1, g2 = one.value_and_grad(loss)[1], two.value_and_grad(loss)[1]
    finally:
        two.close()
    assert np.abs(a1 - a2).max() < 1e-12 * np.abs(a1).max()
    assert np.abs(g1 - g2).max() < 1e-10 * np.abs(g1).max()


def test_impedance_solver_reduces_to_perfect_conductor_and_absorber_lowers_rcs():
    model = load_cad(None)
    pec = RcsEngine(build_problem(model, F2, D6, 0.1)).sigma()
    as_stack = RcsEngine(build_problem(model, F2, D6, 0.1, materials="impedance:zs=1e-7")).sigma()
    assert np.abs(as_stack[..., 0, 0] / pec[..., 0, 0] - 1).max() < 1e-4
    ram = RcsEngine(build_problem(model, F2, D6, 0.1, materials="magram:thickness_mm=1.5")).sigma()
    assert ram[..., 1, 1].mean() < 0.5 * pec[..., 1, 1].mean()


def test_ram_zone_on_one_patch_only():
    model = primitives.box(300, 200, 100)
    d = Directions.monostatic_grid([0.0, 90.0], [0.0])  # +x face, +y face
    f = np.array([10e9])
    base = solve_rcs(model, f, d, 1e-3, ptd=False).pol("VV")[0, :, 0]
    from xband_stealth_opt.cad import control_layout, eval_points, pack_control_points, point_table

    x, _ = pack_control_points(model)
    lay = control_layout(model)
    mid = [eval_points(x, lay.weights, point_table(model, lay, [k], [0.5 * (p.knots_u[0] + p.knots_u[-1])],
                                                   [0.5 * (p.knots_v[0] + p.knots_v[-1])])).n[0] for k, p in enumerate(model.patches)]
    plus_x = int(np.argmax([float(n[0]) for n in mid]))
    cfg = SolverConfig(ptd=False, ram_zones={plus_x: "magram:thickness_mm=1.5"})
    zoned = solve_rcs(model, f, d, 1e-3, cfg).pol("VV")[0, :, 0]
    assert zoned[0] < 0.5 * base[0]  # the coated face
    assert abs(zoned[1] / base[1] - 1) < 1e-6  # the bare face is unchanged


def test_bistatic_specular_direction():
    # plate normal +z, transmitter 30 deg off normal in the x-z plane: the lobe is at the mirror angle
    el = np.arange(40.0, 81.0, 2.0)
    d = Directions.bistatic_grid(0.0, 60.0, [180.0], el)
    s = solve_rcs(primitives.plate(300.0, 300.0), [10e9], d, 1e-3, ptd=False).pol("VV")[0, 0]
    assert el[int(np.argmax(s))] == 60.0


def test_range_profile_resolves_two_plates():
    # two plates facing the radar, 0.30 m apart in range
    model = primitives.plate(100.0, 100.0)
    back = primitives.plate(100.0, 100.0, z=-300.0, center=(200.0, 0.0))
    model = replace(model, patches=model.patches + back.patches)
    x, prof = range_profile(model, 8e9, 12e9, az=0.0, el=90.0, length_scale=1e-3, ptd=False)
    p = prof[:, 1, 1]
    peaks = [x[i] for i in range(1, len(x) - 1) if p[i] > p[i - 1] and p[i] > p[i + 1] and p[i] > 0.2 * p.max()]
    assert len(peaks) == 2
    assert abs(peaks[1] - peaks[0] - 0.30) < 0.01 and abs(peaks[1]) < 0.01


_MEM_SCRIPT = """
import resource, sys
sys.path.insert(0, {src!r})
import numpy as np
from xband_stealth_opt.cad import load_cad
from xband_stealth_opt.em.directions import Directions
from xband_stealth_opt.em.engine import RcsEngine, build_problem
pr = build_problem(load_cad(None), [12e9], Directions.monostatic_grid([0.0, 45.0], [0.0]), {scale}, shadowing=False, max_elements=2**18)
eng = RcsEngine(pr)
eng.sigma()
print(pr.tiles.n_nodes, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
"""


@pytest.mark.slow
def test_memory_does_not_grow_with_body_size():
    out = []
    for scale in (0.5, 2.0):  # 16 times the surface area and node count
        r = subprocess.run([sys.executable, "-c", _MEM_SCRIPT.format(src=SRC, scale=scale)], capture_output=True, text=True, check=True)
        out.append([int(v) for v in r.stdout.split()[-2:]])
    (n0, m0), (n1, m1) = out
    assert n1 > 12 * n0
    assert m1 < 1.3 * m0 + 200, f"peak memory {m0} MB -> {m1} MB for {n0} -> {n1} nodes"


def test_schemas_defaults_and_round_trip(tmp_path):
    cfg = RunConfig()
    assert cfg.sweep.frequencies_hz == [8e9, 10e9, 12e9]
    az, el = cfg.sectors[0].grids()
    assert az[0] == -45 and az[-1] == 45 and el[0] == -15 and el[-1] == 15
    assert abs(ThreatSectorConfig(weighting="cosine").weights().mean() - 1.0) < 1e-12
    assert len(FrequencySweepConfig.linear(8e9, 12e9, 5).frequencies_hz) == 5
    cfg.save(tmp_path / "run.yaml")
    assert RunConfig.load(tmp_path / "run.yaml") == cfg
    with pytest.raises(Exception):
        RunConfig.model_validate({"sweep": {"frequencies_hz": [-1.0]}})
    with pytest.raises(Exception):
        RunConfig.model_validate({"no_such_field": 1})


def test_cli_analyze_writes_plots(tmp_path):
    from typer.testing import CliRunner

    from xband_stealth_opt.cad import export_step
    from xband_stealth_opt.cli import app

    step = tmp_path / "shell.step"
    export_step(load_cad(None, length=300.0, width=150.0, height=80.0), str(step))
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["analyze", str(step), "--out", str(out), "--az", "-30", "--az", "30", "--az", "5"])
    assert res.exit_code == 0, res.output
    for name in ("rcs.npz", "summary.json", "rcs_polar.png", "hrrp.png"):
        assert (out / name).exists()
    assert set(json.loads((out / "summary.json").read_text())["mean_dbsm"]) == {"HH", "VV"}
