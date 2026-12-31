"""AircraftDesignIR: the single parametric source of truth of the aircraft editor.

The save file holds recipes only (station loops, wing stations, attachment graph,
keep-in volumes, zone rules, blueprint references). It never holds a mesh and never
holds an OpenCascade face index: solver tags are stored as geometric / semantic
``SurfaceZoneRule`` objects and turned into face indices after every compile by
``face_resolver``.

Frame: metres, +X aft (nose at small x), +Y starboard, +Z up. Exports can flip X.
``frontend/src/ir/types.ts`` mirrors this file field for field.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

IR_VERSION = "1.0"

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]

BodyRoleFuselage = Literal["fuselage", "nacelle", "pod", "canopy"]
BodyRoleLifting = Literal["wing", "tail", "canard", "vertical_tail"]
RcsMaterial = Literal["PEC", "RAM", "DIELECTRIC", "FSS_RADOME", "ABSORBER_CAVITY"]
AeroPatchType = Literal["wall", "engine_face", "nozzle_exit", "symmetry"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Transform3D(_Base):
    """Rigid placement: rotate (R = Rz * Ry * Rx, degrees) then translate."""

    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)


class Socket(_Base):
    """Named attachment point in the local frame of its component."""

    name: str
    transform: Transform3D = Field(default_factory=Transform3D)


# ------------------------------------------------------------------ fuselage


class LoopVertex(_Base):
    """One vertex of a station loop. Index k sits at angle 2*pi*k/n measured from
    +Z (top) toward +Y (starboard): 0 = top, n/4 = starboard, n/2 = bottom.

    ``freeform`` stations: (y, z) is the position. ``hybrid`` stations: (y, z) is an
    offset added to the analytic superellipse point of the same index."""

    index: int
    y: float
    z: float
    crease: Literal["smooth", "sharp"] = "smooth"
    locked: bool = False


class SuperellipseParams(_Base):
    """|y/a|^n + |z/b|^n = 1 with a = width/2, b = height/2 and separate exponents
    above and below the waterline. ``chine_angle_deg`` (included angle between the
    upper and lower skin at maximum width) replaces the round side with a sharp chine."""

    width: float = Field(1.0, gt=0)
    height: float = Field(1.0, gt=0)
    n_top: float = Field(2.0, ge=1.0, le=12.0)
    n_bottom: float = Field(2.0, ge=1.0, le=12.0)
    chine_angle_deg: Optional[float] = Field(None, gt=0, lt=180)


class StationLoop(_Base):
    station_id: str
    x: float
    scale: Vec2 = (1.0, 1.0)
    offset: Vec2 = (0.0, 0.0)
    roll_deg: float = 0.0
    profile_mode: Literal["freeform", "superellipse", "hybrid"] = "superellipse"
    superellipse: Optional[SuperellipseParams] = None
    vertices: List[LoopVertex] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.profile_mode != "freeform" and self.superellipse is None:
            self.superellipse = SuperellipseParams()
        idx = [v.index for v in self.vertices]
        if idx != sorted(set(idx)):
            raise ValueError(f"station {self.station_id}: vertex indices must be unique and ascending")
        return self


class FuselageComponent(_Base):
    kind: Literal["fuselage"] = "fuselage"
    id: str
    name: str = "Fuselage"
    body_role: BodyRoleFuselage = "fuselage"
    symmetry_y: bool = True
    n_vertices_per_ring: Literal[16, 32, 64] = 32
    stations: List[StationLoop] = Field(default_factory=list)
    transform: Transform3D = Field(default_factory=Transform3D)
    loft_continuity: Literal["C0", "G1", "G2"] = "G2"  # along the body; C0 = ruled between stations
    sockets: List[Socket] = Field(default_factory=list)
    visible: bool = True

    @model_validator(mode="after")
    def _check(self):
        n = self.n_vertices_per_ring
        if len(self.stations) < 2:
            raise ValueError(f"{self.id}: a fuselage needs at least two stations")
        xs = [s.x for s in self.stations]
        if any(b - a <= 1e-9 for a, b in zip(xs, xs[1:])):
            raise ValueError(f"{self.id}: stations must be ordered by strictly increasing x")
        ids = [s.station_id for s in self.stations]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: duplicate station_id")
        for s in self.stations:
            if s.profile_mode in ("freeform", "hybrid") and s.vertices and len(s.vertices) != n:
                raise ValueError(f"{self.id}/{s.station_id}: expected {n} vertices, got {len(s.vertices)}")
            if s.profile_mode == "freeform" and not s.vertices:
                raise ValueError(f"{self.id}/{s.station_id}: a freeform station needs its vertices")
            if any(v.index < 0 or v.index >= n for v in s.vertices):
                raise ValueError(f"{self.id}/{s.station_id}: vertex index out of range")
        return self


# ----------------------------------------------------------- lifting surface


class AirfoilSpec(_Base):
    """Section recipe on a unit chord. ``le_radius_override`` is a fraction of the
    chord: 0 gives a sharp (C0) leading edge, a positive value replaces the NACA nose
    radius, ``None`` keeps the section's own nose."""

    type: Literal["naca4", "naca5", "biconvex_wedge", "custom_dat"] = "naca4"
    code: Optional[str] = "0012"  # naca4 "2412", naca5 "23012"
    thickness: Optional[float] = Field(None, gt=0, lt=0.5)  # biconvex_wedge t/c; overrides the NACA digits when set
    x_max_thickness: float = Field(0.5, gt=0.05, lt=0.95)  # biconvex_wedge only
    coordinates: Optional[List[Vec2]] = None  # custom_dat, Selig order (TE, upper, LE, lower, TE)
    le_radius_override: Optional[float] = Field(None, ge=0, lt=0.2)


class WingStation(_Base):
    """Spanwise station. ``sweep_le_deg`` and ``dihedral_deg`` describe the panel that
    runs from the previous station to this one (unused on the first station)."""

    station_id: str
    span_offset: float = Field(ge=0)
    chord: float = Field(gt=0)
    sweep_le_deg: float = Field(0.0, gt=-85, lt=85)
    dihedral_deg: float = Field(0.0, gt=-89, lt=89)
    twist_deg: float = 0.0  # nose up, about the quarter chord
    airfoil: AirfoilSpec = Field(default_factory=AirfoilSpec)


class ControlSurfaceDef(_Base):
    id: str
    name: str = "Control surface"
    eta_start: float = Field(0.0, ge=0, le=1)
    eta_end: float = Field(1.0, ge=0, le=1)
    hinge_chord_fraction: float = Field(0.7, gt=0.05, lt=0.95)
    is_all_moving: bool = False
    max_deflection_deg: float = 25.0


class LiftingSurfaceComponent(_Base):
    kind: Literal["lifting_surface"] = "lifting_surface"
    id: str
    name: str = "Wing"
    body_role: BodyRoleLifting = "wing"
    symmetry_y: bool = True
    root_transform: Transform3D = Field(default_factory=Transform3D)
    stations: List[WingStation] = Field(default_factory=list)
    control_surfaces: List[ControlSurfaceDef] = Field(default_factory=list)
    spanwise_blend: Literal["ruled", "smooth"] = "ruled"
    te_thickness: float = Field(0.0, ge=0, lt=0.05)  # blunt trailing edge, fraction of chord
    sockets: List[Socket] = Field(default_factory=list)
    visible: bool = True

    @model_validator(mode="after")
    def _check(self):
        if len(self.stations) < 2:
            raise ValueError(f"{self.id}: a lifting surface needs at least two stations")
        ys = [s.span_offset for s in self.stations]
        if any(b - a <= 1e-9 for a, b in zip(ys, ys[1:])):
            raise ValueError(f"{self.id}: stations must be ordered by strictly increasing span_offset")
        if len({s.station_id for s in self.stations}) != len(self.stations):
            raise ValueError(f"{self.id}: duplicate station_id")
        for c in self.control_surfaces:
            if not c.is_all_moving and c.eta_end - c.eta_start < 1e-3:
                raise ValueError(f"{self.id}/{c.id}: eta_end must be greater than eta_start")
        return self


# --------------------------------------------------------------- attachments


class AttachmentShape(_Base):
    """Parametric body of an attachment, built along local +X from the local origin.

    duct      superellipse tube, hollow from one end: ``intake`` opens forward and ends
              in an ``engine_face``; ``nozzle`` opens aft and ends in a ``nozzle_exit``
    blade     thin tapered fin (antenna) standing along local +Z
    gear      strut along local -Z with a wheel
    box / cylinder   plain primitives (cylinder axis = local X)
    """

    primitive: Literal["duct", "blade", "gear", "box", "cylinder"] = "box"
    length: float = Field(1.0, gt=0)
    width: float = Field(0.5, gt=0)
    height: float = Field(0.5, gt=0)
    exponent: float = Field(2.5, ge=1.0, le=12.0)  # duct superellipse exponent
    wall: float = Field(0.03, gt=0)  # duct wall thickness
    cavity_depth: float = Field(0.6, gt=0.02, lt=0.98)  # duct: fraction of the length that is hollow
    taper: float = Field(1.0, gt=0.05, le=3.0)  # far-end size over near-end size


class InterfaceDef(_Base):
    """Aerodynamic interface of an imported propulsion assembly, in its own frame (m)."""

    role: Literal["engine_face", "nozzle_exit"]
    center: Vec3
    normal: Vec3
    radius: float = Field(gt=0)


class PropulsionImport(_Base):
    """External propulsion STEP plus its sidecars (propulsion_core export)."""

    asset_id: str
    step_file: str = "engine.step"
    units: Literal["mm", "cm", "m", "in"] = "mm"
    mode: Literal["envelope", "full"] = "envelope"  # envelope: closed cylinder with the two interface faces
    bbox_min: Vec3 = (0.0, -0.5, -0.5)  # metres, engine frame
    bbox_max: Vec3 = (1.0, 0.5, 0.5)
    interfaces: List[InterfaceDef] = Field(default_factory=list)
    manifest: Optional[Dict[str, Any]] = None  # manifest.json as imported
    tags: Optional[Dict[str, Any]] = None  # tags.json as imported


class AttachmentPartComponent(_Base):
    kind: Literal["attachment"] = "attachment"
    id: str
    name: str = "Part"
    part_type: Literal["intake", "nozzle", "antenna", "landing_gear", "propulsion", "generic"] = "generic"
    parent_id: Optional[str] = None
    socket_name: Optional[str] = None
    transform: Transform3D = Field(default_factory=Transform3D)  # relative to the parent socket
    snap_to_parent_surface: bool = False
    mirror_pair: bool = False
    shape: AttachmentShape = Field(default_factory=AttachmentShape)
    propulsion: Optional[PropulsionImport] = None
    sockets: List[Socket] = Field(default_factory=list)
    visible: bool = True

    @model_validator(mode="after")
    def _check(self):
        if self.part_type == "propulsion" and self.propulsion is None:
            raise ValueError(f"{self.id}: a propulsion attachment needs its imported STEP")
        return self


# ------------------------------------------------------------------ keep-ins


class KeepInVolume(_Base):
    """Internal volume that must stay inside the outer mould line."""

    id: str
    name: str = "Keep-in"
    category: Literal["cockpit", "engine_core", "fuel_tank", "radar", "bay", "payload", "other"] = "other"
    shape: Literal["box", "cylinder", "imported"] = "box"
    size: Vec3 = (1.0, 0.5, 0.5)  # box: lengths along x, y, z (centred on the origin)
    radius: float = Field(0.25, gt=0)  # cylinder, axis = local X, centred
    length: float = Field(1.0, gt=0)
    asset_id: Optional[str] = None  # imported STEP (metres)
    transform: Transform3D = Field(default_factory=Transform3D)
    container_id: Optional[str] = None  # component that must contain it; None = the body holding its centre
    min_clearance: float = Field(0.0, ge=0)
    xray: bool = True
    visible: bool = True


# ---------------------------------------------------------------- zone rules


class SurfaceZoneRule(_Base):
    """Topology-invariant solver tag. Rules apply in list order; later rules win.

    component            every face of ``component_id``
    station_range        fuselage: local x in ``range``; lifting surface: eta in ``range``.
                         The compiler imprints the two boundaries on the skin.
    chord_range          lifting surface: chord fraction in ``range`` (optionally only
                         inside ``eta_range`` and on one ``surface_side``); imprinted too
    face_centroid_anchor each anchor point is projected on the final shape
                         (BRepExtrema_DistShapeShape) and tags the face it lands on
    planar_box           faces whose centroid lies in the box ``box_min`` .. ``box_max``
    """

    rule_id: str
    label: str = ""
    selector_type: Literal["component", "station_range", "chord_range", "face_centroid_anchor", "planar_box"]
    component_id: Optional[str] = None
    range: Optional[Vec2] = None
    eta_range: Optional[Vec2] = None
    surface_side: Literal["both", "upper", "lower"] = "both"
    anchor_points: List[Vec3] = Field(default_factory=list)
    anchor_max_distance: float = Field(0.05, gt=0)  # an anchor further than this from the skin is reported
    mirror: bool = False  # also apply at the mirrored (y -> -y) anchors / box
    box_min: Optional[Vec3] = None
    box_max: Optional[Vec3] = None
    rcs_material: Optional[RcsMaterial] = None  # None = leave what earlier rules set
    aero_patch_type: Optional[AeroPatchType] = None
    color: Optional[str] = None  # paint colour "#rrggbb"
    enabled: bool = True

    @model_validator(mode="after")
    def _check(self):
        t = self.selector_type
        if t in ("component", "station_range", "chord_range") and not self.component_id:
            raise ValueError(f"rule {self.rule_id}: {t} needs component_id")
        if t in ("station_range", "chord_range"):
            if self.range is None or self.range[1] <= self.range[0]:
                raise ValueError(f"rule {self.rule_id}: {t} needs range = (low, high)")
        if t == "face_centroid_anchor" and not self.anchor_points:
            raise ValueError(f"rule {self.rule_id}: face_centroid_anchor needs anchor_points")
        if t == "planar_box" and (self.box_min is None or self.box_max is None):
            raise ValueError(f"rule {self.rule_id}: planar_box needs box_min and box_max")
        return self


# ---------------------------------------------------------------- blueprints


class BlueprintReference(_Base):
    """Orthographic reference image. top: looks down -Z (image right = +X, up = +Y);
    side: looks along +Y (right = +X, up = +Z); front: looks along +X (right = +Y, up = +Z)."""

    id: str
    view: Literal["top", "side", "front"]
    image_url: str = ""
    image_size: Tuple[int, int] = (1024, 1024)  # pixels
    opacity: float = Field(0.5, ge=0, le=1)
    offset: Vec3 = (0.0, 0.0, 0.0)  # world position of the image centre
    meters_per_pixel: float = Field(0.01, gt=0)
    calibration_px: Optional[Tuple[Vec2, Vec2]] = None  # the two ruler points, image pixels
    calibration_length_m: Optional[float] = None
    rotation_deg: float = 0.0  # in-plane turn of the image, counter-clockwise as seen in its view
    flip_h: bool = False  # mirror the image left-right (before the turn)
    flip_v: bool = False  # mirror the image top-bottom (before the turn)
    measured_box: Optional[Tuple[int, int, int, int]] = None  # drawing extent x0, y0, x1, y1 (pixels)
    real_dimension: Optional[Literal["span", "length", "height", "width", "vertical"]] = None
    real_length_m: Optional[float] = Field(None, gt=0)  # the real size the scale was set from
    visible: bool = True


class TracePath(_Base):
    """Outline traced point by point over a blueprint, in the plane of its view, metres.
    top: (x, y); side: (x, z); front: (y, z). Reference geometry only: it is never compiled,
    the editor turns it into bodies and wings on request."""

    id: str
    name: str = "Outline"
    view: Literal["top", "side", "front"]
    points: List[Vec2] = Field(default_factory=list)
    closed: bool = False
    # the points are one half; the other half is their mirror image across the view's axis of
    # symmetry (top and side: the body axis, v = 0; front: the vertical axis, u = 0)
    mirror: bool = False
    role: Optional[Literal["body", "wing", "fin", "section"]] = None  # what the outline describes
    visible: bool = True


# ---------------------------------------------------------------------- root


Component = Annotated[
    Union[FuselageComponent, LiftingSurfaceComponent, AttachmentPartComponent],
    Field(discriminator="kind"),
]


class AircraftDesignIR(_Base):
    schema_version: str = IR_VERSION
    name: str = "Untitled aircraft"
    units: Literal["m"] = "m"
    components: List[Component] = Field(default_factory=list)
    keep_ins: List[KeepInVolume] = Field(default_factory=list)
    zone_rules: List[SurfaceZoneRule] = Field(default_factory=list)
    blueprints: List[BlueprintReference] = Field(default_factory=list)
    traces: List[TracePath] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        ids = [c.id for c in self.components] + [k.id for k in self.keep_ins]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate ids: {sorted(dup)}")
        by_id = {c.id: c for c in self.components}
        for c in self.components:
            if isinstance(c, AttachmentPartComponent) and c.parent_id is not None:
                if c.parent_id not in by_id:
                    raise ValueError(f"{c.id}: parent {c.parent_id} does not exist")
                seen, p = {c.id}, c.parent_id
                while p is not None:
                    if p in seen:
                        raise ValueError(f"{c.id}: attachment graph has a cycle")
                    seen.add(p)
                    p = getattr(by_id[p], "parent_id", None)
        if len({r.rule_id for r in self.zone_rules}) != len(self.zone_rules):
            raise ValueError("duplicate rule_id")
        return self

    def component(self, cid: str):
        for c in self.components:
            if c.id == cid:
                return c
        raise KeyError(cid)


def migrate(data: dict) -> dict:
    """Bring a saved file to the current schema version (raw indices were never stored,
    so old files stay valid; this hook is where future field renames go)."""
    data = dict(data)
    data.setdefault("schema_version", IR_VERSION)
    major = str(data["schema_version"]).split(".")[0]
    if major != IR_VERSION.split(".")[0]:
        raise ValueError(f"unsupported AircraftDesignIR version {data['schema_version']}")
    data["schema_version"] = IR_VERSION
    return data


def load_ir(data: dict) -> AircraftDesignIR:
    return AircraftDesignIR.model_validate(migrate(data))
