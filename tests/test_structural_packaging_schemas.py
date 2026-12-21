import copy
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from structural_packaging.schemas import (MATERIAL_PRESETS, CgTarget, OmlFile, PipelineConfig,
                                          RibSparGrid, get_material)
from structural_packaging.schemas.__main__ import main

EXAMPLE = Path(__file__).parents[1] / "examples/structural_packaging/uav_config.json"


@pytest.fixture
def raw():
    return json.loads(EXAMPLE.read_text())


def bad(raw, match):
    with pytest.raises(ValidationError, match=match):
        PipelineConfig.model_validate(raw)


def test_example_loads(raw):
    cfg = PipelineConfig.from_file(EXAMPLE)
    assert cfg.material.name == "Ti-6Al-4V"
    assert [s.name for s in cfg.ordered_subsystems()] == [
        "intake_duct", "lh2_tank", "wing_tank", "elevon_left", "mission_computer"]
    assert {s.kind for s in cfg.subsystems} == {
        "fuel_tank", "cryo_tank", "duct", "avionics", "actuator"}
    assert cfg.oml.wings[0].tip_chord == pytest.approx(0.56)


def test_deterministic_fingerprint_and_round_trip(raw, tmp_path):
    a = PipelineConfig.model_validate(raw)
    shuffled = {k: raw[k] for k in reversed(list(raw))}
    b = PipelineConfig.model_validate(shuffled)
    assert a == b and a.fingerprint() == b.fingerprint()
    a.to_file(tmp_path / "c.json")
    assert PipelineConfig.from_file(tmp_path / "c.json").fingerprint() == a.fingerprint()
    raw["seed"] = 1
    assert PipelineConfig.model_validate(raw).fingerprint() != a.fingerprint()


def test_yaml(raw, tmp_path):
    yaml = pytest.importorskip("yaml")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert PipelineConfig.from_file(p) == PipelineConfig.model_validate(raw)


def test_immutable_and_strict(raw):
    cfg = PipelineConfig.model_validate(raw)
    with pytest.raises(ValidationError):
        cfg.seed = 3
    raw["typo"] = 1
    bad(raw, "typo")


def test_rigid_volume_from_envelope(raw):
    cfg = PipelineConfig.model_validate(raw)
    r, L = 0.15, 0.9
    v = math.pi * r * r * (L - 2 * r) + 4 / 3 * math.pi * r**3
    tank = cfg.subsystem("lh2_tank")
    assert tank.target_volume == pytest.approx(v)
    assert tank.mass() == pytest.approx(9.0 + 70.85 * v * 0.95)
    assert tank.mass(0.0) == 9.0
    assert cfg.subsystem("mission_computer").mass() == pytest.approx(1200 * 0.3 * 0.25 * 0.12)


def test_fit_rules(raw):
    r = copy.deepcopy(raw)
    del r["subsystems"][3]["envelope"]
    r["subsystems"][3]["target_volume"] = 0.009
    bad(r, "needs an 'envelope'")
    r = copy.deepcopy(raw)
    r["subsystems"][3]["target_volume"] = 0.02
    bad(r, "differs from its envelope volume")
    r = copy.deepcopy(raw)
    r["subsystems"][0]["envelope"] = {"shape": "box", "size": [1, 1, 0.12]}
    bad(r, "conformal subsystem")
    r = copy.deepcopy(raw)
    r["subsystems"][1]["max_expansion"] = 1.2
    bad(r, "max_expansion")
    r = copy.deepcopy(raw)
    r["subsystems"][0]["kind"] = "battery"
    bad(r, "kind")


def test_duplicates(raw):
    r = copy.deepcopy(raw)
    r["subsystems"][1]["name"] = "wing_tank"
    bad(r, "duplicate subsystem")
    r = copy.deepcopy(raw)
    r["load_cases"][1]["name"] = "pull_up_9g"
    bad(r, "duplicate load case")


def test_cg_box():
    cg = CgTarget(cg_target=[2.0, 0.0, 0.1], tolerance=0.05)
    assert cg.tolerance == (0.05, 0.05, 0.05)
    assert cg.box_min == pytest.approx((1.95, -0.05, 0.05))
    assert cg.contains((2.04, 0.0, 0.1)) and not cg.contains((2.06, 0.0, 0.1))
    with pytest.raises(ValidationError):
        CgTarget(cg_target=[0, 0, 0], tolerance=[0.1, 0, 0.1])
    with pytest.raises(ValidationError):
        CgTarget(cg_target=[0, 0], tolerance=0.1)


def test_materials(raw):
    assert set(MATERIAL_PRESETS) == {"Ti-6Al-4V", "AlSi10Mg", "Inconel 718", "Al 7075-T6"}
    assert get_material("ti6al4v") is MATERIAL_PRESETS["Ti-6Al-4V"]
    assert get_material("IN718").density == 8190.0
    with pytest.raises(ValueError, match="unknown material"):
        get_material("unobtainium")
    cfg = PipelineConfig.model_validate(raw)
    assert cfg.allowable_stress(cfg.load_cases[0]) == pytest.approx(880e6 / 1.5)
    assert cfg.allowable_stress(cfg.load_cases[2]) == pytest.approx(880e6)
    raw["material"] = {"name": "custom", "density": 1600, "youngs_modulus": 60e9,
                       "poisson_ratio": 0.3, "yield_strength": 500e6, "ultimate_strength": 600e6}
    assert PipelineConfig.model_validate(raw).material.name == "custom"
    raw["material"]["ultimate_strength"] = 400e6
    bad(raw, "ultimate_strength")


def test_material_process_compatibility(raw):
    r = copy.deepcopy(raw)
    r["material"] = "Al 7075-T6"
    bad(r, "not printable")
    r["manufacturing"]["process"] = "cnc_5axis"
    PipelineConfig.model_validate(r)
    r["material"] = "AlSi10Mg"
    bad(r, "additive-only")


def test_manufacturing(raw):
    cfg = PipelineConfig.model_validate(raw)
    assert cfg.manufacturing.overhang_angle_deg == 45.0
    r = copy.deepcopy(raw)
    r["manufacturing"]["build_direction"] = [0, 0, 2]
    assert PipelineConfig.model_validate(r).manufacturing.build_direction == (0, 0, 1)
    for key, val in (("target_mass_reduction", 1.0), ("min_yield_safety_factor", 0.9),
                     ("overhang_angle_deg", 0), ("min_strut_thickness", 0)):
        r = copy.deepcopy(raw)
        r["manufacturing"][key] = val
        bad(r, key)
    r = copy.deepcopy(raw)
    r["manufacturing"]["min_strut_thickness"] = 0.0025
    bad(r, "below manufacturing.min_strut_thickness")


def test_grid_stations():
    g = RibSparGrid(rib_spacing=0.3, spar_spacing=0.45, origin=(1.8, 0, 0), rib_plane="xz")
    assert RibSparGrid(rib_spacing=0.3, spar_spacing=0.45).spacing("x") == 0.3
    assert g.stations("y", -0.65, 0.6) == (-0.6, -0.3, 0.0, 0.3, 0.6)
    assert g.stations("x", 1.8, 3.2) == (1.8, 2.25, 2.7, 3.15)
    assert g.stations("z", -1, 1) == ()
    with pytest.raises(ValidationError, match="rib_spacing"):
        RibSparGrid(rib_spacing=0.003, spar_spacing=0.45)


def test_oml(raw):
    f = OmlFile(path="wing.STP")
    assert f.format == "step" and f.resolved("/data") == Path("/data/wing.STP")
    assert OmlFile(path="a.brep").format == "brep"
    with pytest.raises(ValidationError, match="cannot infer"):
        OmlFile(path="a.iges")
    with pytest.raises(ValidationError, match="contradicts"):
        OmlFile(path="a.step", format="brep")
    r = copy.deepcopy(raw)
    r["oml"] = {"kind": "file", "path": "oml.step", "unit": "m"}
    assert PipelineConfig.model_validate(r).oml.kind == "file"
    r["oml"] = {"kind": "parametric"}
    bad(r, "at least one wing")
    r = copy.deepcopy(raw)
    r["oml"]["wings"][0]["root_airfoil"] = "clarky"
    bad(r, "NACA 4-digit")


def test_load_cases(raw):
    cfg = PipelineConfig.model_validate(raw)
    assert cfg.inertial_acceleration(cfg.load_cases[0])[2] == pytest.approx(-9 * 9.80665)
    r = copy.deepcopy(raw)
    r["load_cases"] = [{"name": "nothing", "load_factor": [0, 0, 0]}]
    bad(r, "applies no load")
    r["load_cases"] = []
    bad(r, "load_cases")
    r = copy.deepcopy(raw)
    r["load_cases"][0]["load_factor"] = [0, 0, float("nan")]
    bad(r, "load_factor")


def test_cli(capsys, tmp_path):
    assert main([str(EXAMPLE)]) == 0
    assert "fingerprint" in capsys.readouterr().out
    assert main([]) == 0
    assert "PipelineConfig" in json.loads(capsys.readouterr().out)["title"]
    p = tmp_path / "bad.json"
    p.write_text("{}")
    assert main([str(p)]) == 1
