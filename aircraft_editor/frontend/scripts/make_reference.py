"""Reference values from the Python profile library for the TypeScript parity tests.

    python aircraft_editor/frontend/scripts/make_reference.py

writes src/geometry/__fixtures__/reference.json. tests/test_aircraft_editor_parity.py fails
when the committed file no longer matches profiles.py, vitest fails when profiles.ts drifts.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from aircraft_editor import profiles as pf  # noqa: E402
from aircraft_editor.defaults import default_ir  # noqa: E402
from aircraft_editor.ir import AirfoilSpec  # noqa: E402
from aircraft_editor.ocp_compiler import _own_matrix, implicit_sockets  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "geometry" / "__fixtures__" / "reference.json"


def r(a, nd=9):
    import numpy as np

    return np.round(np.asarray(a, dtype=float), nd).tolist()


def build() -> dict:
    ir = default_ir()
    fus = ir.component("fuselage")
    d = json.loads(ir.model_dump_json())
    # a hybrid station with a sharp, displaced vertex, roll, scale and offset
    hyb = json.loads(json.dumps(d["components"][0]))
    st = hyb["stations"][3]
    st.update(profile_mode="hybrid", roll_deg=7.5, scale=[1.1, 0.9], offset=[0.05, 0.2])
    st["superellipse"]["chine_angle_deg"] = None
    st["vertices"] = [dict(index=k, y=0.01 * k, z=-0.005 * k, crease="sharp" if k == 5 else "smooth", locked=False)
                      for k in range(32)]
    from aircraft_editor.ir import FuselageComponent

    hyb_c = FuselageComponent.model_validate(hyb)
    loops = []
    for comp, sym in ((fus, True), (hyb_c, True), (hyb_c, False)):
        for s in comp.stations:
            pts, sharp = pf.station_loop(s, comp.n_vertices_per_ring, sym)
            loops.append(dict(station=json.loads(s.model_dump_json()), n=comp.n_vertices_per_ring, symmetry=sym,
                              y=r(pts[:, 0]), z=r(pts[:, 1]), sharp=[int(v) for v in sharp]))
    specs = [
        dict(type="naca4", code="0012"), dict(type="naca4", code="2412"), dict(type="naca4", code="4415", thickness=0.1),
        dict(type="naca5", code="23012"), dict(type="naca4", code="0006", le_radius_override=0.0),
        dict(type="naca4", code="0010", le_radius_override=0.004), dict(type="biconvex_wedge", thickness=0.04, x_max_thickness=0.4),
    ]
    up, lo, _ = pf.airfoil_surfaces(AirfoilSpec(type="naca4", code="2410"), 33)
    import numpy as np

    specs.append(dict(type="custom_dat", coordinates=r(np.vstack([up[::-1], lo[1:]]), 7)))
    foils = []
    for sp in specs:
        spec = AirfoilSpec(**sp)
        for te in (0.0, 0.004):
            u, l, sharp = pf.airfoil_surfaces(spec, 25, te)
            foils.append(dict(spec=json.loads(spec.model_dump_json()), te=te, upper=r(u.reshape(-1)), lower=r(l.reshape(-1)),
                              sharp=bool(sharp)))
    wings = []
    for c in ir.components:
        if c.kind == "lifting_surface":
            le, chord, twist, eta = pf.wing_layout(c)
            wings.append(dict(component=json.loads(c.model_dump_json()), le=r(le), chord=r(chord), twist=r(twist), eta=r(eta)))
    sockets = {c.id: {k: r(v) for k, v in implicit_sockets(c).items()} for c in ir.components}
    from aircraft_editor.ocp_compiler import compile_ir

    world = {k: r(v.reshape(-1)) for k, v in compile_ir(ir, check_keep_in=False).world.items()}
    return dict(ir=d, loops=loops, airfoils=foils, wings=wings, sockets=sockets, world=world,
                own={c.id: r(_own_matrix(c).reshape(-1)) for c in ir.components})


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
