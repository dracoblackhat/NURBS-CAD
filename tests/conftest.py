import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """Stages 2 to 5 on a small fuselage, shared by the stage 5 and stage 6 tests."""
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    from structural_packaging.cad.normal_frame import build_frame
    from structural_packaging.fea import calculix as cx
    from structural_packaging.fea.stress_solver import run_fea
    from structural_packaging.packaging.conformal_packer import pack
    from structural_packaging.reconstruct.brep import reconstruct
    from structural_packaging.topopt.domain import FeaData, build_domains
    from test_normal_frame import frame_config
    from structural_packaging.topopt import simp
    if cx.ccx_path() is None:
        pytest.skip("CalculiX not installed")
    out = tmp_path_factory.mktemp("topopt")
    subsystems = frame_config().model_dump(mode="json")["subsystems"]
    for s in subsystems:
        if s["name"] == "tank":
            s["max_expansion"] = 1.3
    cfg = frame_config(
        subsystems=subsystems,
        load_cases=[{"name": "pull", "load_factor": [0, 0, 4],
                     "aero": {"mach": 0.5, "altitude": 2000}}],
        fea={"mesh_size": 0.07, "mesh_size_min": 0.01, "fuel_states": "case"},
        topopt={"iterations": 30, "workers": 2, "cell_size": 0.012, "beta_max": 4})
    packing = pack(cfg, out_dir=out)
    frame = build_frame(cfg, packing, out_dir=out)
    fea = FeaData.from_result(run_fea(cfg, packing, frame, out_dir=out))
    domains = build_domains(cfg, frame["plan"], frame["report"]["mounts"], fea)
    top = simp.run_topopt(cfg, frame["plan"], frame["report"]["mounts"], fea, out_dir=out,
                          domains=domains)
    rec = reconstruct(cfg, frame, simp.load_density(out), out_dir=out)
    return cfg, frame, domains, top, rec, out, packing
