# simulation: linear static and modal FEA

Second-order tetrahedra (tet10) meshed with gmsh, sparse solve with SciPy. Units: mm, N, MPa, tonne.

```python
from simulation import Study

study = Study(result, body="bracket", material="aluminium_6061")
study.fix("face:bracket.start").force("face:lug.end", [0, 0, -500]).pressure("face:bore", 2.0).gravity()
study.refine("face:fillet1.f1", size=1.0)
r = study.solve_static(mesh_size=4)
r.max_von_mises, r.max_displacement, r.safety_factor, r.reaction_force
r.plot("von_mises")            # coloured deformed surface mesh for the viewer
r.export_vtk("bracket.vtk")    # ParaView

m = study.solve_modal(6)       # m.frequencies in Hz; rigid-body modes are dropped for a free body
```

Loads and supports are applied to named CAD faces. Checked against beam theory in `tests/test_simulation.py`
(cantilever deflection within 1 %, first bending frequency within 0.5 %, uniaxial stress exact).

Not in: contact and multi-body assemblies, non-linear materials, large displacement, buckling, thermal, shell or
beam elements, adaptive refinement.
