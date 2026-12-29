"""Starter aircraft: a chined single-engine fighter layout that exercises every part of
the IR (point nose, chine creases, swept wing with flap and aileron, all-moving tail,
canted fins, mirrored intakes, nozzle, keep-in volumes, zone rules)."""

from __future__ import annotations

from .ir import AircraftDesignIR, load_ir


def _st(sid, x, w, h, chine=75.0, n_top=2.2, n_bottom=2.6, scale=(1.0, 1.0), offset=(0.0, 0.0)):
    return dict(station_id=sid, x=x, scale=scale, offset=offset, profile_mode="superellipse",
                superellipse=dict(width=w, height=h, n_top=n_top, n_bottom=n_bottom, chine_angle_deg=chine))


def default_ir() -> AircraftDesignIR:
    fuselage = dict(
        kind="fuselage", id="fuselage", name="Fuselage", body_role="fuselage", n_vertices_per_ring=32,
        stations=[
            _st("s0", 0.0, 0.3, 0.3, scale=(0.0, 0.0)),
            _st("s1", 1.2, 0.80, 0.62, offset=(0.0, 0.02)),
            _st("s2", 3.4, 1.55, 1.25, offset=(0.0, 0.12)),
            _st("s3", 6.2, 2.30, 1.50, offset=(0.0, 0.10)),
            _st("s4", 9.6, 2.20, 1.40, offset=(0.0, 0.05)),
            _st("s5", 12.6, 1.50, 1.05),
            _st("s6", 14.0, 1.10, 0.85),
        ],
    )
    wing = dict(
        kind="lifting_surface", id="wing", name="Main wing", body_role="wing",
        root_transform=dict(translation=(5.2, 0.0, -0.05)),
        stations=[
            dict(station_id="w0", span_offset=0.8, chord=4.6, airfoil=dict(type="naca4", code="0005")),
            dict(station_id="w1", span_offset=4.8, chord=1.3, sweep_le_deg=40.0, dihedral_deg=-1.0, twist_deg=-2.0,
                 airfoil=dict(type="naca4", code="0004")),
        ],
        control_surfaces=[
            dict(id="flap", name="Flap", eta_start=0.08, eta_end=0.5, hinge_chord_fraction=0.78),
            dict(id="aileron", name="Aileron", eta_start=0.55, eta_end=0.95, hinge_chord_fraction=0.76),
        ],
    )
    tail = dict(
        kind="lifting_surface", id="tail", name="Taileron", body_role="tail",
        root_transform=dict(translation=(11.4, 0.0, 0.0)),
        stations=[
            dict(station_id="t0", span_offset=0.65, chord=2.3, airfoil=dict(type="biconvex_wedge", thickness=0.04)),
            dict(station_id="t1", span_offset=2.7, chord=0.9, sweep_le_deg=40.0,
                 airfoil=dict(type="biconvex_wedge", thickness=0.035)),
        ],
        control_surfaces=[dict(id="taileron", name="All-moving taileron", is_all_moving=True, max_deflection_deg=30.0)],
    )
    fin = dict(
        kind="lifting_surface", id="fin", name="Canted fins", body_role="vertical_tail",
        root_transform=dict(translation=(10.2, 0.55, 0.3), rotation_deg=(62.0, 0.0, 0.0)),
        stations=[
            dict(station_id="f0", span_offset=0.0, chord=2.4, airfoil=dict(type="biconvex_wedge", thickness=0.045)),
            dict(station_id="f1", span_offset=2.1, chord=0.9, sweep_le_deg=42.0,
                 airfoil=dict(type="biconvex_wedge", thickness=0.04)),
        ],
        control_surfaces=[dict(id="rudder", name="Rudder", eta_start=0.1, eta_end=0.9, hinge_chord_fraction=0.72)],
    )
    intake = dict(
        kind="attachment", id="intake", name="Intake", part_type="intake", parent_id="fuselage",
        socket_name="station:s2:bottom", transform=dict(translation=(0.4, 0.95, 0.35)), mirror_pair=True,
        shape=dict(primitive="duct", length=2.6, width=0.75, height=0.62, exponent=3.5, wall=0.03, cavity_depth=0.7),
    )
    nozzle = dict(
        kind="attachment", id="nozzle", name="Nozzle", part_type="nozzle", parent_id="fuselage", socket_name="tail",
        transform=dict(translation=(-0.5, 0.0, 0.0)),
        shape=dict(primitive="duct", length=1.3, width=0.95, height=0.95, exponent=2.0, wall=0.04, cavity_depth=0.6,
                   taper=0.85),
    )
    return load_ir(dict(
        name="Starter fighter",
        components=[fuselage, wing, tail, fin, intake, nozzle],
        keep_ins=[
            dict(id="cockpit", name="Cockpit tub", category="cockpit", shape="box", size=(1.5, 0.56, 0.6),
                 transform=dict(translation=(4.2, 0.0, 0.2)), container_id="fuselage", min_clearance=0.02),
            dict(id="engine_core", name="Engine core", category="engine_core", shape="cylinder", radius=0.42, length=3.4,
                 transform=dict(translation=(10.3, 0.0, 0.03)), container_id="fuselage", min_clearance=0.03),
            dict(id="fuel", name="Fuselage fuel tank", category="fuel_tank", shape="box", size=(2.2, 1.1, 0.55),
                 transform=dict(translation=(6.6, 0.0, 0.2)), container_id="fuselage", min_clearance=0.02),
        ],
        zone_rules=[
            dict(rule_id="radome", label="Radome", selector_type="station_range", component_id="fuselage",
                 range=(0.0, 1.6), rcs_material="FSS_RADOME", color="#e0b84c"),
            dict(rule_id="wing_le_ram", label="Wing leading-edge RAM", selector_type="chord_range", component_id="wing",
                 range=(0.0, 0.08), rcs_material="RAM", color="#3f6fd8"),
            dict(rule_id="intake_cavity", label="Intake duct absorber", selector_type="component", component_id="intake",
                 rcs_material="ABSORBER_CAVITY", color="#7a4fb5"),
        ],
    ))
