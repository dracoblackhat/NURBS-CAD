# structural_packaging

Deterministic structural and systems-packaging pipeline. Stage 1 is the input
contract in `schemas/` (Pydantic v2).

SI units. Body frame: x aft, y starboard, z up (same as `aero_structural`).

| File | Models |
|---|---|
| `oml.py` | `OmlFile` (STEP/BREP path, unit, axes), `ParametricOml` (`SweptWing`, `Fuselage`) |
| `cg.py` | `CgTarget` (`cg_target`, `tolerance` half-width box) |
| `subsystems.py` | `FuelTank`, `CryoTank`, `Duct`, `Avionics`, `Actuator`; `fit` = `rigid` (fixed `envelope`) or `conformal` (expandable to `max_expansion`) |
| `structure.py` | `RibSparGrid` (spars at constant x, ribs at constant y, optional decks) |
| `materials.py` | `Material`, presets Ti-6Al-4V, AlSi10Mg, Inconel 718, Al 7075-T6 |
| `loads.py` | `LoadCase` (load factor in g, body rates, `AeroLoad`) |
| `manufacturing.py` | `ManufacturingConstraints` (min strut, overhang angle, CNC stock, mass reduction, yield SF) |
| `config.py` | `PipelineConfig`: cross-checks, `ordered_subsystems()`, `fingerprint()` |

```
python -m structural_packaging.schemas                    # JSON Schema
python -m structural_packaging.schemas examples/structural_packaging/uav_config.json
```

Determinism: models are frozen, unknown keys and NaN/inf are rejected,
placement order is (priority, name), and `fingerprint()` is the SHA-256 of the
canonical JSON.

Material presets are typical handbook values for sizing, not design allowables.
