// Analytic section recipes: the TypeScript twin of aircraft_editor/profiles.py.
// Pure arithmetic on plain arrays so it can run inside onPointerMove at 60+ FPS.

import type { AirfoilSpec, Component, FuselageComponent, LiftingSurfaceComponent, StationLoop, SuperellipseParams, Transform3D, Vec2, Vec3 } from '../ir/types'

export const DEGENERATE = 1e-6
const D2R = Math.PI / 180

// ------------------------------------------------------------- 4x4 matrices (row-major)

export type Mat4 = number[] // 16 values, row-major

export const IDENTITY: Mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

export function transformMatrix(t: Transform3D): Mat4 {
  const [rx, ry, rz] = t.rotation_deg.map((a) => a * D2R)
  const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry), cz = Math.cos(rz), sz = Math.sin(rz)
  // R = Rz * Ry * Rx
  return [
    cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, t.translation[0],
    sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, t.translation[1],
    -sy, cy * sx, cy * cx, t.translation[2],
    0, 0, 0, 1,
  ]
}

export function mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Array<number>(16)
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c]
  return o
}

export function translation(p: Vec3): Mat4 {
  return [1, 0, 0, p[0], 0, 1, 0, p[1], 0, 0, 1, p[2], 0, 0, 0, 1]
}

export function applyPoint(m: Mat4, p: Vec3): Vec3 {
  return [m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7], m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]]
}

/** Inverse of a rigid transform (rotation + translation). */
export function invertRigid(m: Mat4): Mat4 {
  const t: Vec3 = [m[3], m[7], m[11]]
  const r = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]]
  return [
    r[0], r[1], r[2], -(r[0] * t[0] + r[1] * t[1] + r[2] * t[2]),
    r[3], r[4], r[5], -(r[3] * t[0] + r[4] * t[1] + r[5] * t[2]),
    r[6], r[7], r[8], -(r[6] * t[0] + r[7] * t[1] + r[8] * t[2]),
    0, 0, 0, 1,
  ]
}

export function applyVector(m: Mat4, v: Vec3): Vec3 {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2], m[8] * v[0] + m[9] * v[1] + m[10] * v[2]]
}

// -------------------------------------------------------------------- fuselage loops

export interface Loop {
  y: Float64Array
  z: Float64Array
  sharp: Uint8Array
}

const sgn = (v: number) => (v > 0 ? 1 : v < 0 ? -1 : 0)

export function superellipseLoop(n: number, p: SuperellipseParams): Loop {
  const a = 0.5 * p.width, b = 0.5 * p.height
  const y = new Float64Array(n), z = new Float64Array(n), sharp = new Uint8Array(n)
  const chine = p.chine_angle_deg
  const q = chine == null ? 0 : Math.min(Math.max((a * Math.tan(0.5 * chine * D2R)) / b, 1.05), 10)
  for (let k = 0; k < n; k++) {
    const th = (2 * Math.PI * k) / n
    let s = Math.sin(th), c = Math.cos(th)
    if (Math.abs(s) < 1e-12) s = 0
    if (Math.abs(c) < 1e-12) c = 0
    if (chine == null) {
      const e = c >= 0 ? p.n_top : p.n_bottom
      y[k] = a * sgn(s) * Math.pow(Math.abs(s), 2 / e)
      z[k] = b * sgn(c) * Math.pow(Math.abs(c), 2 / e)
    } else {
      y[k] = a * s
      z[k] = c === 0 ? 0 : (c >= 0 ? 1 : -1) * b * (1 - Math.pow(Math.abs(s), q))
    }
  }
  if (chine != null) sharp[n / 4] = sharp[(3 * n) / 4] = 1
  return { y, z, sharp }
}

/** Loop of a station before scale / roll / offset (the frame vertices are stored in). */
export function baseLoop(st: StationLoop, n: number): Loop {
  if (st.profile_mode === 'freeform' || !st.superellipse) return { y: new Float64Array(n), z: new Float64Array(n), sharp: new Uint8Array(n) }
  return superellipseLoop(n, st.superellipse)
}

/** Final loop of a station in the component frame, same steps as profiles.station_loop. */
export function stationLoop(st: StationLoop, n: number, symmetryY: boolean): Loop {
  const { y, z, sharp } = baseLoop(st, n)
  if (st.profile_mode !== 'superellipse') {
    for (const v of st.vertices) {
      y[v.index] += v.y
      z[v.index] += v.z
    }
  }
  for (const v of st.vertices) if (v.crease === 'sharp') sharp[v.index] = 1
  if (symmetryY) {
    const h = n / 2
    y[0] = 0
    y[h] = 0
    for (let k = 1; k < h; k++) {
      y[n - k] = -y[k]
      z[n - k] = z[k]
      sharp[n - k] = sharp[k]
    }
  }
  const r = st.roll_deg * D2R, cr = Math.cos(r), sr = Math.sin(r)
  for (let k = 0; k < n; k++) {
    const ys = y[k] * st.scale[0], zs = z[k] * st.scale[1]
    y[k] = ys * cr - zs * sr + st.offset[0]
    z[k] = ys * sr + zs * cr + st.offset[1]
  }
  return { y, z, sharp }
}

/** Inverse of the scale / roll / offset step: component-frame point -> stored vertex frame. */
export function toVertexFrame(st: StationLoop, y: number, z: number): Vec2 {
  const r = st.roll_deg * D2R, cr = Math.cos(r), sr = Math.sin(r)
  const dy = y - st.offset[0], dz = z - st.offset[1]
  const ys = dy * cr + dz * sr, zs = -dy * sr + dz * cr
  return [Math.abs(st.scale[0]) > 1e-9 ? ys / st.scale[0] : 0, Math.abs(st.scale[1]) > 1e-9 ? zs / st.scale[1] : 0]
}

export function isDegenerate(l: Loop): boolean {
  let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
  for (let k = 0; k < l.y.length; k++) {
    y0 = Math.min(y0, l.y[k]); y1 = Math.max(y1, l.y[k]); z0 = Math.min(z0, l.z[k]); z1 = Math.max(z1, l.z[k])
  }
  return Math.max(y1 - y0, z1 - z0) < DEGENERATE
}

// --------------------------------------------------------------------------- airfoils

export function cosineSpacing(n: number): Float64Array {
  const x = new Float64Array(n)
  for (let i = 0; i < n; i++) x[i] = 0.5 * (1 - Math.cos((Math.PI * i) / (n - 1)))
  return x
}

const NACA_A = [0.2969, -0.126, -0.3516, 0.2843, -0.1036]
const SHARP_XM = 0.3

const parabolic = (x: number, xm: number) => (x <= xm ? 1 - ((x - xm) / xm) ** 2 : 1 - ((x - xm) / (1 - xm)) ** 2)

function nacaThickness(x: number, t: number, leRadius: number | null): number {
  const yt = 5 * t * (NACA_A[0] * Math.sqrt(x) + NACA_A[1] * x + NACA_A[2] * x * x + NACA_A[3] * x ** 3 + NACA_A[4] * x ** 4)
  if (leRadius == null) return yt
  const w = Math.min(Math.sqrt(leRadius / (1.1019 * t * t)), 1.5)
  return w * yt + (1 - w) * 0.5 * t * parabolic(x, SHARP_XM)
}

const NACA5: Record<number, [number, number]> = { 1: [0.058, 361.4], 2: [0.126, 51.64], 3: [0.2025, 15.957], 4: [0.29, 6.643], 5: [0.391, 3.23] }

export interface Section {
  upper: Float64Array // (x, z) pairs from the leading edge to the trailing edge
  lower: Float64Array
  sharpLE: boolean
}

/** Monotone cubic (Fritsch-Carlson) interpolation, the same scheme as SciPy's PCHIP. */
function pchip(xs: number[], ys: number[]): (x: number) => number {
  const n = xs.length
  const h: number[] = [], d: number[] = []
  for (let i = 0; i < n - 1; i++) {
    h.push(xs[i + 1] - xs[i])
    d.push((ys[i + 1] - ys[i]) / h[i])
  }
  const m = new Array<number>(n).fill(0)
  if (n === 2) m[0] = m[1] = d[0]
  else {
    for (let i = 1; i < n - 1; i++) {
      if (d[i - 1] * d[i] > 0) {
        const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1]
        m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
      }
    }
    const end = (h0: number, h1: number, d0: number, d1: number) => {
      let v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
      if (sgn(v) !== sgn(d0)) v = 0
      else if (sgn(d0) !== sgn(d1) && Math.abs(v) > 3 * Math.abs(d0)) v = 3 * d0
      return v
    }
    m[0] = end(h[0], h[1], d[0], d[1])
    m[n - 1] = end(h[n - 2], h[n - 3], d[n - 2], d[n - 3])
  }
  return (x: number) => {
    let i = 0
    while (i < n - 2 && x > xs[i + 1]) i++
    const t = Math.min(Math.max((x - xs[i]) / h[i], 0), 1)
    const t2 = t * t, t3 = t2 * t
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1]
  }
}

function customSurfaces(coords: Vec2[], x: Float64Array): [number[], number[]] {
  let le = 0
  for (let i = 1; i < coords.length; i++) if (coords[i][0] < coords[le][0]) le = i
  const ox = coords[le][0], oz = coords[le][1]
  const s = Math.max(coords[0][0] - ox, coords[coords.length - 1][0] - ox)
  const norm = coords.map(([cx, cz]) => [(cx - ox) / s, (cz - oz) / s] as Vec2)
  const out: number[][] = []
  for (const side of [norm.slice(0, le + 1).reverse(), norm.slice(le)]) {
    const pts = side.map(([cx, cz]) => [Math.max(cx, 0), cz] as Vec2)
    const order = pts.map((_, i) => i).sort((a, b) => pts[a][0] - pts[b][0] || a - b)
    const xs: number[] = [], zs: number[] = []
    for (const i of order) {
      if (xs.length && pts[i][0] - xs[xs.length - 1] <= 1e-9) continue
      xs.push(pts[i][0])
      zs.push(pts[i][1])
    }
    if (xs[xs.length - 1] < 1) {
      xs.push(1)
      zs.push(zs[zs.length - 1])
    }
    const f = pchip(xs.map(Math.sqrt), zs)
    out.push(Array.from(x, (v) => f(Math.sqrt(v))))
  }
  return [out[0], out[1]]
}

export function airfoilSection(spec: AirfoilSpec, n = 25, teThickness = 0): Section {
  const x = cosineSpacing(n)
  const upper = new Float64Array(2 * n), lower = new Float64Array(2 * n)
  let sharpLE = spec.le_radius_override === 0
  if (spec.type === 'naca4' || spec.type === 'naca5') {
    const code = (spec.code ?? '0012').trim()
    const ok = spec.type === 'naca4' ? /^\d{4}$/.test(code) : /^[1-6][1-5]0\d{2}$/.test(code)
    const digits = ok ? code : spec.type === 'naca4' ? '0012' : '23012'
    let t: number, m = 0, p = 0, cl = 0, pd = 1
    if (spec.type === 'naca4') {
      m = Number(digits[0]) / 100
      p = Number(digits[1]) / 10
      t = Number(digits.slice(2)) / 100
    } else {
      cl = Number(digits[0]) * 0.15
      pd = Number(digits[1])
      t = Number(digits.slice(3)) / 100
    }
    t = spec.thickness ?? t
    if (!(t > 0)) t = 0.01
    for (let i = 0; i < n; i++) {
      const xi = x[i]
      let yc = 0, dy = 0
      if (spec.type === 'naca4') {
        if (m !== 0 && p !== 0) {
          if (xi < p) {
            yc = (m / (p * p)) * (2 * p * xi - xi * xi)
            dy = ((2 * m) / (p * p)) * (p - xi)
          } else {
            yc = (m / (1 - p) ** 2) * (1 - 2 * p + 2 * p * xi - xi * xi)
            dy = ((2 * m) / (1 - p) ** 2) * (p - xi)
          }
        }
      } else {
        const [r, k1] = NACA5[pd]
        const f = cl / 0.3
        if (xi < r) {
          yc = f * (k1 / 6) * (xi ** 3 - 3 * r * xi * xi + r * r * (3 - r) * xi)
          dy = f * (k1 / 6) * (3 * xi * xi - 6 * r * xi + r * r * (3 - r))
        } else {
          yc = f * ((k1 * r ** 3) / 6) * (1 - xi)
          dy = (-f * k1 * r ** 3) / 6
        }
      }
      const yt = nacaThickness(xi, t, spec.le_radius_override) + 0.5 * teThickness * xi
      const th = Math.atan(dy)
      upper[2 * i] = xi - yt * Math.sin(th)
      upper[2 * i + 1] = yc + yt * Math.cos(th)
      lower[2 * i] = xi + yt * Math.sin(th)
      lower[2 * i + 1] = yc - yt * Math.cos(th)
    }
  } else if (spec.type === 'biconvex_wedge' || !spec.coordinates || spec.coordinates.length < 5) {
    const t = spec.thickness ?? 0.05
    for (let i = 0; i < n; i++) {
      const yt = 0.5 * t * parabolic(x[i], spec.x_max_thickness) + 0.5 * teThickness * x[i]
      upper[2 * i] = lower[2 * i] = x[i]
      upper[2 * i + 1] = yt
      lower[2 * i + 1] = -yt
    }
    sharpLE = true
  } else {
    const [zu, zl] = customSurfaces(spec.coordinates, x)
    const mid = 0.5 * (zu[n - 1] + zl[n - 1])
    const eu = zu[n - 1] - mid, el = zl[n - 1] - mid
    for (let i = 0; i < n; i++) {
      upper[2 * i] = lower[2 * i] = x[i]
      upper[2 * i + 1] = zu[i] - x[i] * eu + 0.5 * teThickness * x[i]
      lower[2 * i + 1] = zl[i] - x[i] * el - 0.5 * teThickness * x[i]
    }
  }
  upper[0] = upper[1] = lower[0] = lower[1] = 0
  return { upper, lower, sharpLE }
}

// ------------------------------------------------------------------------ wing layout

export interface WingLayout {
  le: Vec3[]
  chord: number[]
  twist: number[]
  eta: number[]
}

export function wingLayout(comp: LiftingSurfaceComponent): WingLayout {
  const st = comp.stations
  const le: Vec3[] = [[0, st[0].span_offset, 0]]
  for (let i = 1; i < st.length; i++) {
    const ds = st[i].span_offset - st[i - 1].span_offset
    const d = st[i].dihedral_deg * D2R
    const p = le[i - 1]
    le.push([p[0] + ds * Math.tan(st[i].sweep_le_deg * D2R), p[1] + ds * Math.cos(d), p[2] + ds * Math.sin(d)])
  }
  const s0 = st[0].span_offset, span = st[st.length - 1].span_offset - s0
  return { le, chord: st.map((s) => s.chord), twist: st.map((s) => s.twist_deg), eta: st.map((s) => (span > 0 ? (s.span_offset - s0) / span : 0)) }
}

/** Place a unit-chord section point at a station: twist about the quarter chord. */
export function sectionPoint(x: number, z: number, le: Vec3, chord: number, twistDeg: number): Vec3 {
  const t = twistDeg * D2R, dx = x - 0.25
  return [le[0] + chord * (0.25 + dx * Math.cos(t) + z * Math.sin(t)), le[1], le[2] + chord * (-dx * Math.sin(t) + z * Math.cos(t))]
}

export function lerpLayout(l: WingLayout, eta: number): { le: Vec3; chord: number } {
  const e = Math.min(Math.max(eta, 0), 1)
  let i = 0
  while (i < l.eta.length - 2 && e > l.eta[i + 1]) i++
  const span = l.eta[i + 1] - l.eta[i]
  const t = span > 0 ? (e - l.eta[i]) / span : 0
  const a = l.le[i], b = l.le[i + 1]
  return { le: [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])], chord: l.chord[i] + t * (l.chord[i + 1] - l.chord[i]) }
}

// ---------------------------------------------------------------- attachment graph

export function implicitSockets(comp: Component): Record<string, Vec3> {
  const out: Record<string, Vec3> = { origin: [0, 0, 0] }
  if (comp.kind === 'fuselage') {
    const n = comp.n_vertices_per_ring
    comp.stations.forEach((st, i) => {
      const l = stationLoop(st, n, comp.symmetry_y)
      let cy = 0, cz = 0
      for (let k = 0; k < n; k++) {
        cy += l.y[k] / n
        cz += l.z[k] / n
      }
      const named: Record<string, Vec2> = { center: [cy, cz], top: [l.y[0], l.z[0]], starboard: [l.y[n / 4], l.z[n / 4]], bottom: [l.y[n / 2], l.z[n / 2]], port: [l.y[(3 * n) / 4], l.z[(3 * n) / 4]] }
      for (const [k, v] of Object.entries(named)) out[`station:${st.station_id}:${k}`] = [st.x, v[0], v[1]]
      if (i === 0) out.nose = [st.x, cy, cz]
      if (i === comp.stations.length - 1) out.tail = [st.x, cy, cz]
    })
  } else if (comp.kind === 'lifting_surface') {
    const l = wingLayout(comp)
    for (const [tag, i] of [['root', 0], ['tip', l.le.length - 1]] as [string, number][]) {
      out[`${tag}_le`] = l.le[i]
      out[`${tag}_qc`] = [l.le[i][0] + 0.25 * l.chord[i], l.le[i][1], l.le[i][2]]
      out[`${tag}_te`] = [l.le[i][0] + l.chord[i], l.le[i][1], l.le[i][2]]
    }
  } else {
    out.aft = [comp.shape.length, 0, 0]
    for (const it of comp.propulsion?.interfaces ?? []) out[it.role] = it.center
  }
  return out
}

export function socketNames(comp: Component): string[] {
  return [...comp.sockets.map((s) => s.name), ...Object.keys(implicitSockets(comp))]
}

function socketMatrix(comp: Component, name: string | null): Mat4 {
  if (!name) return IDENTITY
  const s = comp.sockets.find((k) => k.name === name)
  if (s) return transformMatrix(s.transform)
  const p = implicitSockets(comp)[name]
  return p ? translation(p) : IDENTITY
}

export const ownTransform = (c: Component): Transform3D => (c.kind === 'lifting_surface' ? c.root_transform : c.transform)

/** World matrix of a component (attachments ride on their parent's socket). */
export function worldMatrix(components: Component[], comp: Component, depth = 0): Mat4 {
  const own = transformMatrix(ownTransform(comp))
  if (comp.kind !== 'attachment' || !comp.parent_id || depth > 32) return own
  const parent = components.find((c) => c.id === comp.parent_id)
  if (!parent) return own
  return mul(mul(worldMatrix(components, parent, depth + 1), socketMatrix(parent, comp.socket_name)), own)
}

export function parentFrame(components: Component[], comp: Component): Mat4 {
  if (comp.kind !== 'attachment' || !comp.parent_id) return IDENTITY
  const parent = components.find((c) => c.id === comp.parent_id)
  if (!parent) return IDENTITY
  return mul(worldMatrix(components, parent), socketMatrix(parent, comp.socket_name))
}

export function fuselageSplitIndices(comp: FuselageComponent): number[] {
  const n = comp.n_vertices_per_ring
  const idx = new Set<number>()
  for (const st of comp.stations) {
    const l = stationLoop(st, n, comp.symmetry_y)
    for (let k = 0; k < n; k++) if (l.sharp[k]) idx.add(k)
  }
  return [...idx].sort((a, b) => a - b)
}
