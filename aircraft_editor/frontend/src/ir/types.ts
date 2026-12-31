// AircraftDesignIR: TypeScript mirror of aircraft_editor/ir.py (schema 1.0).
// Field names and defaults must stay identical to the Pydantic models; the back end
// rejects unknown fields. Frame: metres, +X aft, +Y starboard, +Z up.

export const IR_VERSION = '1.0'

export type Vec2 = [number, number]
export type Vec3 = [number, number, number]

export type BodyRoleFuselage = 'fuselage' | 'nacelle' | 'pod' | 'canopy'
export type BodyRoleLifting = 'wing' | 'tail' | 'canard' | 'vertical_tail'
export type RcsMaterial = 'PEC' | 'RAM' | 'DIELECTRIC' | 'FSS_RADOME' | 'ABSORBER_CAVITY'
export type AeroPatchType = 'wall' | 'engine_face' | 'nozzle_exit' | 'symmetry'

export const RCS_MATERIALS: RcsMaterial[] = ['PEC', 'RAM', 'DIELECTRIC', 'FSS_RADOME', 'ABSORBER_CAVITY']
export const AERO_PATCH_TYPES: AeroPatchType[] = ['wall', 'engine_face', 'nozzle_exit', 'symmetry']

export interface Transform3D {
  translation: Vec3
  rotation_deg: Vec3
}

export interface Socket {
  name: string
  transform: Transform3D
}

export interface LoopVertex {
  index: number
  y: number
  z: number
  crease: 'smooth' | 'sharp'
  locked: boolean
}

export interface SuperellipseParams {
  width: number
  height: number
  n_top: number
  n_bottom: number
  chine_angle_deg: number | null
}

export interface StationLoop {
  station_id: string
  x: number
  scale: Vec2
  offset: Vec2
  roll_deg: number
  profile_mode: 'freeform' | 'superellipse' | 'hybrid'
  superellipse: SuperellipseParams | null
  vertices: LoopVertex[]
}

export interface FuselageComponent {
  kind: 'fuselage'
  id: string
  name: string
  body_role: BodyRoleFuselage
  symmetry_y: boolean
  n_vertices_per_ring: 16 | 32 | 64
  stations: StationLoop[]
  transform: Transform3D
  loft_continuity: 'C0' | 'G1' | 'G2'
  sockets: Socket[]
  visible: boolean
}

export interface AirfoilSpec {
  type: 'naca4' | 'naca5' | 'biconvex_wedge' | 'custom_dat'
  code: string | null
  thickness: number | null
  x_max_thickness: number
  coordinates: Vec2[] | null
  le_radius_override: number | null
}

export interface WingStation {
  station_id: string
  span_offset: number
  chord: number
  sweep_le_deg: number
  dihedral_deg: number
  twist_deg: number
  airfoil: AirfoilSpec
}

export interface ControlSurfaceDef {
  id: string
  name: string
  eta_start: number
  eta_end: number
  hinge_chord_fraction: number
  is_all_moving: boolean
  max_deflection_deg: number
}

export interface LiftingSurfaceComponent {
  kind: 'lifting_surface'
  id: string
  name: string
  body_role: BodyRoleLifting
  symmetry_y: boolean
  root_transform: Transform3D
  stations: WingStation[]
  control_surfaces: ControlSurfaceDef[]
  spanwise_blend: 'ruled' | 'smooth'
  te_thickness: number
  sockets: Socket[]
  visible: boolean
}

export interface AttachmentShape {
  primitive: 'duct' | 'blade' | 'gear' | 'box' | 'cylinder'
  length: number
  width: number
  height: number
  exponent: number
  wall: number
  cavity_depth: number
  taper: number
}

export interface InterfaceDef {
  role: 'engine_face' | 'nozzle_exit'
  center: Vec3
  normal: Vec3
  radius: number
}

export interface PropulsionImport {
  asset_id: string
  step_file: string
  units: 'mm' | 'cm' | 'm' | 'in'
  mode: 'envelope' | 'full'
  bbox_min: Vec3
  bbox_max: Vec3
  interfaces: InterfaceDef[]
  manifest: Record<string, unknown> | null
  tags: Record<string, unknown> | null
}

export type PartType = 'intake' | 'nozzle' | 'antenna' | 'landing_gear' | 'propulsion' | 'generic'

export interface AttachmentPartComponent {
  kind: 'attachment'
  id: string
  name: string
  part_type: PartType
  parent_id: string | null
  socket_name: string | null
  transform: Transform3D
  snap_to_parent_surface: boolean
  mirror_pair: boolean
  shape: AttachmentShape
  propulsion: PropulsionImport | null
  sockets: Socket[]
  visible: boolean
}

export type KeepInCategory = 'cockpit' | 'engine_core' | 'fuel_tank' | 'radar' | 'bay' | 'payload' | 'other'

export interface KeepInVolume {
  id: string
  name: string
  category: KeepInCategory
  shape: 'box' | 'cylinder' | 'imported'
  size: Vec3
  radius: number
  length: number
  asset_id: string | null
  transform: Transform3D
  container_id: string | null
  min_clearance: number
  xray: boolean
  visible: boolean
}

export type SelectorType = 'component' | 'station_range' | 'chord_range' | 'face_centroid_anchor' | 'planar_box'

export interface SurfaceZoneRule {
  rule_id: string
  label: string
  selector_type: SelectorType
  component_id: string | null
  range: Vec2 | null
  eta_range: Vec2 | null
  surface_side: 'both' | 'upper' | 'lower'
  anchor_points: Vec3[]
  anchor_max_distance: number
  mirror: boolean
  box_min: Vec3 | null
  box_max: Vec3 | null
  rcs_material: RcsMaterial | null
  aero_patch_type: AeroPatchType | null
  color: string | null
  enabled: boolean
}

export interface BlueprintReference {
  id: string
  view: 'top' | 'side' | 'front'
  image_url: string
  image_size: [number, number]
  opacity: number
  offset: Vec3
  meters_per_pixel: number
  calibration_px: [Vec2, Vec2] | null
  calibration_length_m: number | null
  /** in-plane turn of the image, counter-clockwise as seen in its view */
  rotation_deg: number
  /** mirror the image left-right / top-bottom, applied before the turn */
  flip_h: boolean
  flip_v: boolean
  /** drawing extent x0, y0, x1, y1 in image pixels, from the last measurement */
  measured_box: [number, number, number, number] | null
  real_dimension: RealDimension | null
  real_length_m: number | null
  visible: boolean
}

export type RealDimension = 'span' | 'length' | 'height' | 'width' | 'vertical'

export type Component = FuselageComponent | LiftingSurfaceComponent | AttachmentPartComponent

/** Outline traced over a blueprint, in the plane of its view (metres). top: x, y; side: x, z; front: y, z. */
export interface TracePath {
  id: string
  name: string
  view: 'top' | 'side' | 'front'
  points: Vec2[]
  closed: boolean
  /** the points are one half; the other half is their mirror image (top, side: across v = 0; front: across u = 0) */
  mirror: boolean
  role: 'body' | 'wing' | 'fin' | 'section' | null
  visible: boolean
}

export interface AircraftDesignIR {
  schema_version: string
  name: string
  units: 'm'
  components: Component[]
  keep_ins: KeepInVolume[]
  zone_rules: SurfaceZoneRule[]
  blueprints: BlueprintReference[]
  traces: TracePath[]
}

// ---- what the back end returns after a rebuild (never stored in the save file) ----

export interface ResolvedFace {
  face_index: number
  component_id: string
  body_id: string
  body_role: string
  body_name: string
  side: 'center' | 'starboard' | 'port'
  part: string
  rcs_material: RcsMaterial
  aero_patch_type: AeroPatchType
  rule_ids: string[]
  color: string | null
  control_surface_id: string | null
  interface: string | null
  lineage: string
  centroid: Vec3
  anchor: Vec3
  normal: Vec3
  area: number
  tri_start?: number
  tri_count?: number
}

export interface FaceTableRow {
  component_id: string
  body_role: string
  rcs_material: RcsMaterial
  aero_patch_type: AeroPatchType
  face_indices: number[]
}

export interface KeepInResult {
  id: string
  name: string
  status: 'ok' | 'protrudes' | 'clearance' | 'outside' | 'overlaps' | 'error'
  container_id: string | null
  protrusion_volume: number
  protrusion_fraction: number
  region_min: Vec3 | null
  region_max: Vec3 | null
  clearance: number | null
  closest_points: [Vec3, Vec3] | null
  overlaps_with: string[]
  message: string
}

export interface KeepInMesh {
  id: string
  kind: 'volume' | 'collision'
  positions: number[]
  indices: number[]
}

export interface CompileSummary {
  patch_count: number
  faces: ResolvedFace[]
  table: FaceTableRow[]
  rule_hits: Record<string, number[]>
  warnings: string[]
  errors: { component_id?: string; loc?: string; message: string }[]
  keep_ins: KeepInResult[]
  keep_in_meshes: KeepInMesh[]
  timings: Record<string, number>
}

// ------------------------------------------------------------------ factories

export const identity = (): Transform3D => ({ translation: [0, 0, 0], rotation_deg: [0, 0, 0] })

let counter = 0
export function uid(prefix: string, taken: Iterable<string>): string {
  const used = new Set(taken)
  for (;;) {
    counter += 1
    const id = `${prefix}${counter}`
    if (!used.has(id)) return id
  }
}

export const superellipse = (width: number, height: number, chine: number | null = null): SuperellipseParams => ({
  width,
  height,
  n_top: 2.2,
  n_bottom: 2.4,
  chine_angle_deg: chine,
})

export function station(id: string, x: number, w: number, h: number, scale: Vec2 = [1, 1]): StationLoop {
  return { station_id: id, x, scale, offset: [0, 0], roll_deg: 0, profile_mode: 'superellipse', superellipse: superellipse(w, h), vertices: [] }
}

export function newFuselage(id: string, role: BodyRoleFuselage, at: Vec3 = [0, 0, 0]): FuselageComponent {
  const dims: Record<BodyRoleFuselage, [number, number, number]> = {
    fuselage: [10, 1.6, 1.5],
    nacelle: [4, 1.0, 1.0],
    pod: [3, 0.5, 0.5],
    canopy: [3, 0.8, 0.7],
  }
  const [L, w, h] = dims[role]
  const names: Record<BodyRoleFuselage, string> = { fuselage: 'Fuselage', nacelle: 'Nacelle', pod: 'Pod', canopy: 'Canopy' }
  return {
    kind: 'fuselage',
    id,
    name: names[role],
    body_role: role,
    symmetry_y: true,
    n_vertices_per_ring: 32,
    stations: [
      station('s0', 0, w, h, [0, 0]),
      station('s1', 0.15 * L, 0.6 * w, 0.6 * h),
      station('s2', 0.45 * L, w, h),
      station('s3', 0.8 * L, 0.8 * w, 0.8 * h),
      station('s4', L, 0.4 * w, 0.4 * h),
    ],
    transform: { translation: at, rotation_deg: [0, 0, 0] },
    loft_continuity: 'G2',
    sockets: [],
    visible: true,
  }
}

export type BodyShape = 'cylinder' | 'diamond_tube' | 'chined_body' | 'box_tube'

/** Constant-section starter bodies. Scale or reshape any station afterwards. */
export function newShapedFuselage(id: string, shape: BodyShape, at: Vec3 = [0, 0, 0]): FuselageComponent {
  const spec: Record<BodyShape, { name: string; w: number; h: number; n: number; chine: number | null }> = {
    cylinder: { name: 'Cylinder body', w: 1.2, h: 1.2, n: 2, chine: null },
    diamond_tube: { name: 'Diamond tube', w: 1.8, h: 1.0, n: 1, chine: null },
    chined_body: { name: 'Chined body', w: 2.0, h: 0.9, n: 2, chine: 70 },
    box_tube: { name: 'Rounded-box body', w: 1.4, h: 1.2, n: 5, chine: null },
  }
  const { name, w, h, n, chine } = spec[shape]
  const c = newFuselage(id, 'fuselage', at)
  c.name = name
  const L = 8
  c.stations = [0, 1 / 3, 2 / 3, 1].map((t, i) => {
    const st = station(`s${i}`, t * L, w, h)
    st.superellipse = { width: w, height: h, n_top: n, n_bottom: n, chine_angle_deg: chine }
    if (shape === 'diamond_tube') {
      st.profile_mode = 'hybrid'
      st.vertices = Array.from({ length: c.n_vertices_per_ring }, (_, k) => ({ index: k, y: 0, z: 0, crease: k % (c.n_vertices_per_ring / 4) === 0 ? ('sharp' as const) : ('smooth' as const), locked: false }))
    }
    return st
  })
  return c
}

export const airfoil = (type: AirfoilSpec['type'] = 'naca4', code = '0008'): AirfoilSpec => ({
  type,
  code: type === 'naca4' || type === 'naca5' ? code : null,
  thickness: type === 'biconvex_wedge' ? 0.04 : null,
  x_max_thickness: 0.5,
  coordinates: null,
  le_radius_override: null,
})

export function newLifting(id: string, role: BodyRoleLifting, at: Vec3 = [0, 0, 0]): LiftingSurfaceComponent {
  const cfg: Record<BodyRoleLifting, { name: string; span: number; root: number; tip: number; sweep: number; rot: Vec3; sym: boolean }> = {
    wing: { name: 'Main wing', span: 4.5, root: 3.5, tip: 1.2, sweep: 35, rot: [0, 0, 0], sym: true },
    tail: { name: 'Taileron', span: 2.2, root: 1.8, tip: 0.8, sweep: 35, rot: [0, 0, 0], sym: true },
    canard: { name: 'Canard', span: 1.6, root: 1.4, tip: 0.6, sweep: 40, rot: [0, 0, 0], sym: true },
    vertical_tail: { name: 'Fin', span: 2.0, root: 2.2, tip: 0.9, sweep: 40, rot: [90, 0, 0], sym: false },
  }
  const c = cfg[role]
  const foil = role === 'wing' ? airfoil('naca4', '0006') : airfoil('biconvex_wedge')
  return {
    kind: 'lifting_surface',
    id,
    name: c.name,
    body_role: role,
    symmetry_y: c.sym,
    root_transform: { translation: at, rotation_deg: c.rot },
    stations: [
      { station_id: 'w0', span_offset: 0, chord: c.root, sweep_le_deg: 0, dihedral_deg: 0, twist_deg: 0, airfoil: foil },
      { station_id: 'w1', span_offset: c.span, chord: c.tip, sweep_le_deg: c.sweep, dihedral_deg: 0, twist_deg: 0, airfoil: { ...foil } },
    ],
    control_surfaces: [],
    spanwise_blend: 'ruled',
    te_thickness: 0,
    sockets: [],
    visible: true,
  }
}

export function newAttachment(id: string, type: PartType, parent: string | null, at: Vec3 = [0, 0, 0]): AttachmentPartComponent {
  const shapes: Record<PartType, Partial<AttachmentShape>> = {
    intake: { primitive: 'duct', length: 2.2, width: 0.7, height: 0.6, exponent: 3.5 },
    nozzle: { primitive: 'duct', length: 1.2, width: 0.9, height: 0.9, exponent: 2, taper: 0.85 },
    antenna: { primitive: 'blade', length: 0.35, width: 0.02, height: 0.3, taper: 0.5 },
    landing_gear: { primitive: 'gear', length: 0.6, width: 0.2, height: 1.2 },
    propulsion: { primitive: 'cylinder', length: 3, width: 0.9, height: 0.9 },
    generic: { primitive: 'box', length: 1, width: 0.5, height: 0.5 },
  }
  const names: Record<PartType, string> = { intake: 'Intake', nozzle: 'Nozzle', antenna: 'Antenna', landing_gear: 'Landing gear', propulsion: 'Propulsion', generic: 'Part' }
  return {
    kind: 'attachment',
    id,
    name: names[type],
    part_type: type,
    parent_id: parent,
    socket_name: null,
    transform: { translation: at, rotation_deg: [0, 0, 0] },
    snap_to_parent_surface: false,
    mirror_pair: type === 'intake' || type === 'landing_gear',
    shape: { primitive: 'box', length: 1, width: 0.5, height: 0.5, exponent: 2.5, wall: 0.03, cavity_depth: 0.6, taper: 1, ...shapes[type] },
    propulsion: null,
    sockets: [],
    visible: true,
  }
}

export function newKeepIn(id: string, at: Vec3 = [0, 0, 0]): KeepInVolume {
  return {
    id,
    name: 'Keep-in volume',
    category: 'other',
    shape: 'box',
    size: [1, 0.5, 0.5],
    radius: 0.25,
    length: 1,
    asset_id: null,
    transform: { translation: at, rotation_deg: [0, 0, 0] },
    container_id: null,
    min_clearance: 0.02,
    xray: true,
    visible: true,
  }
}

export function newRule(id: string, partial: Partial<SurfaceZoneRule> & { selector_type: SelectorType }): SurfaceZoneRule {
  return {
    rule_id: id,
    label: '',
    component_id: null,
    range: null,
    eta_range: null,
    surface_side: 'both',
    anchor_points: [],
    anchor_max_distance: 0.05,
    mirror: false,
    box_min: null,
    box_max: null,
    rcs_material: null,
    aero_patch_type: null,
    color: null,
    enabled: true,
    ...partial,
  }
}

export function newBlueprint(id: string, view: BlueprintReference['view'], url: string, size: [number, number]): BlueprintReference {
  return { id, view, image_url: url, image_size: size, opacity: 0.5, offset: view === 'front' ? [0, 0, 0] : [7, 0, 0], meters_per_pixel: 14 / Math.max(size[0], 1), calibration_px: null, calibration_length_m: null, rotation_deg: 0, flip_h: false, flip_v: false, measured_box: null, real_dimension: null, real_length_m: null, visible: true }
}
