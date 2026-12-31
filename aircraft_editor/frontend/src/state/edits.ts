// Edit operations on the IR (immer drafts). Sculpt handles and CAD tables both call these,
// which is what keeps the two workflows bi-directional: there is one model and one set of
// operations on it.

import { baseLoop, invertRigid, applyPoint, applyVector, parentFrame, stationLoop, toVertexFrame, wingLayout, ownTransform } from '../geometry/profiles'
import type { AeroPatchType, AircraftDesignIR, Component, FuselageComponent, LiftingSurfaceComponent, LoopVertex, RcsMaterial, StationLoop, Vec3 } from '../ir/types'
import { newRule, uid } from '../ir/types'

const D2R = Math.PI / 180

export const fuselageOf = (ir: AircraftDesignIR, id: string): FuselageComponent | null => {
  const c = ir.components.find((k) => k.id === id)
  return c && c.kind === 'fuselage' ? c : null
}

export const liftingOf = (ir: AircraftDesignIR, id: string): LiftingSurfaceComponent | null => {
  const c = ir.components.find((k) => k.id === id)
  return c && c.kind === 'lifting_surface' ? c : null
}

/** Make sure a station stores one vertex per ring index (needed before a vertex is edited). */
export function ensureVertices(st: StationLoop, n: number) {
  if (st.vertices.length === n) return
  const old = new Map(st.vertices.map((v) => [v.index, v]))
  const out: LoopVertex[] = []
  if (st.profile_mode === 'freeform') {
    for (let k = 0; k < n; k++) out.push(old.get(k) ?? { index: k, y: 0, z: 0, crease: 'smooth', locked: false })
  } else {
    for (let k = 0; k < n; k++) {
      const o = old.get(k)
      out.push({ index: k, y: st.profile_mode === 'hybrid' ? o?.y ?? 0 : 0, z: st.profile_mode === 'hybrid' ? o?.z ?? 0 : 0, crease: o?.crease ?? 'smooth', locked: o?.locked ?? false })
    }
  }
  st.vertices = out
}

/**
 * Drag vertex `index` of a station to (y, z) in the component frame. Neighbours within
 * `softRadius` ring steps follow with a cosine falloff. A superellipse station becomes
 * `hybrid`: its analytic parameters stay editable and the sculpt is stored as offsets.
 */
/**
 * Move a set of ring vertices as one rigid group: every selected point gets the same shift as the
 * dragged one (`index`), and no other point moves. With symmetry on, a point picked on the port
 * side moves its starboard twin mirrored, and centre-line points stay on the centre line.
 */
export function moveVertexGroup(comp: FuselageComponent, stationId: string, index: number, y: number, z: number, group: number[]) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  const n = comp.n_vertices_per_ring
  const h = n / 2
  ensureVertices(st, n)
  if (st.profile_mode === 'superellipse') st.profile_mode = 'hybrid'
  const loop = stationLoop(st, n, comp.symmetry_y)
  const a = toVertexFrame(st, loop.y[index], loop.z[index])
  const b = toVertexFrame(st, y, z)
  const dy = b[0] - a[0], dz = b[1] - a[1]
  const done = new Set<number>()
  for (const i of group.includes(index) ? group : [index]) {
    const port = comp.symmetry_y && i > h
    const k = port ? n - i : i
    if (done.has(k)) continue // a point and its mirror twin are one stored vertex
    done.add(k)
    const v = st.vertices[k]
    if (!v || v.locked) continue
    if (!(comp.symmetry_y && (k === 0 || k === h))) v.y += port ? -dy : dy
    v.z += dz
  }
}

export function moveVertex(comp: FuselageComponent, stationId: string, index: number, y: number, z: number, softRadius: number) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  const n = comp.n_vertices_per_ring
  const h = n / 2
  ensureVertices(st, n)
  if (st.profile_mode === 'superellipse') st.profile_mode = 'hybrid'
  const loop = stationLoop(st, n, comp.symmetry_y)
  const a = toVertexFrame(st, loop.y[index], loop.z[index])
  const b = toVertexFrame(st, y, z)
  let dy = b[0] - a[0]
  const dz = b[1] - a[1]
  let k0 = index
  if (comp.symmetry_y && (index === 0 || index === h)) dy = 0 // centre-line points stay on the centre line
  if (comp.symmetry_y && index > h) {
    k0 = n - index // edit the starboard twin; the port side is derived
    dy = -dy
  }
  for (let d = -softRadius; d <= softRadius; d++) {
    let k = k0 + d
    if (comp.symmetry_y) {
      if (k < 0 || k > h) continue
    } else k = ((k % n) + n) % n
    const v = st.vertices[k]
    if (v.locked) continue
    const w = d === 0 ? 1 : 0.5 * (1 + Math.cos((Math.PI * Math.abs(d)) / (softRadius + 1)))
    if (!(comp.symmetry_y && (k === 0 || k === h))) v.y += w * dy
    v.z += w * dz
  }
}

/**
 * Insert a ring at body station `x` (component frame), shaped by blending its two neighbours, so
 * the skin barely changes until the new ring is sculpted. Returns the new station id.
 */
export function insertStationAt(comp: FuselageComponent, x: number): string | null {
  const sts = comp.stations
  if (sts.length < 2) return null
  const first = sts[0].x, last = sts[sts.length - 1].x
  const eps = Math.max(1e-3 * (last - first), 1e-4)
  if (!(x > first + eps && x < last - eps)) return null
  let i = 0
  while (i < sts.length - 2 && sts[i + 1].x <= x) i++
  const a = sts[i], b = sts[i + 1]
  if (x - a.x < eps || b.x - x < eps) return null
  const t = (x - a.x) / (b.x - a.x)
  const mix = (p: number, q: number) => p + (q - p) * t
  const n = comp.n_vertices_per_ring
  const id = uid('s', sts.map((s) => s.station_id))
  const plain = (st: StationLoop) => st.profile_mode === 'superellipse' && st.superellipse && st.superellipse.chine_angle_deg == null
  if (plain(a) && plain(b)) {
    const sa = a.superellipse!, sb = b.superellipse!
    sts.splice(i + 1, 0, {
      station_id: id,
      x,
      scale: [1, 1],
      offset: [mix(a.offset[0], b.offset[0]), mix(a.offset[1], b.offset[1])],
      roll_deg: mix(a.roll_deg, b.roll_deg),
      profile_mode: 'superellipse',
      superellipse: { width: Math.max(mix(sa.width * a.scale[0], sb.width * b.scale[0]), 0.02), height: Math.max(mix(sa.height * a.scale[1], sb.height * b.scale[1]), 0.02), n_top: mix(sa.n_top, sb.n_top), n_bottom: mix(sa.n_bottom, sb.n_bottom), chine_angle_deg: null },
      vertices: [],
    })
    return id
  }
  // anything else (chines, sculpted rings): an explicit loop that is the blend of the two neighbours
  const la = stationLoop(a, n, comp.symmetry_y), lb = stationLoop(b, n, comp.symmetry_y)
  const vertices: LoopVertex[] = []
  for (let k = 0; k < n; k++) vertices.push({ index: k, y: mix(la.y[k], lb.y[k]), z: mix(la.z[k], lb.z[k]), crease: la.sharp[k] || lb.sharp[k] ? 'sharp' : 'smooth', locked: false })
  sts.splice(i + 1, 0, { station_id: id, x, scale: [1, 1], offset: [0, 0], roll_deg: 0, profile_mode: 'freeform', superellipse: null, vertices })
  return id
}

/**
 * Move one edge of a ring (top, bottom or side) to an absolute position and keep the opposite
 * edge where it is. This is what tracing a side or top view needs: the upper and lower outlines
 * are set independently.
 */
export function setStationEdge(comp: FuselageComponent, stationId: string, edge: 'top' | 'bottom' | 'side', value: number) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  const se = st.superellipse
  const simple = se && st.profile_mode !== 'freeform' && Math.abs(st.scale[0] - 1) < 1e-9 && Math.abs(st.scale[1] - 1) < 1e-9 && Math.abs(st.roll_deg) < 1e-9
  if (edge === 'side') {
    setStationHalfSize(comp, stationId, 0, Math.abs(value - st.offset[0]))
    return
  }
  if (!simple) {
    setStationHalfSize(comp, stationId, 1, Math.abs(value - st.offset[1]))
    return
  }
  const half = se.height / 2
  const fixed = edge === 'top' ? st.offset[1] - half : st.offset[1] + half
  const h = Math.max(edge === 'top' ? value - fixed : fixed - value, 0.02)
  se.height = h
  st.offset[1] = edge === 'top' ? fixed + h / 2 : fixed - h / 2
}

/** True when every vertex of the ring sits on one point (a nose or tail tip). */
export function isPointRing(comp: FuselageComponent, st: StationLoop): boolean {
  const l = stationLoop(st, comp.n_vertices_per_ring, comp.symmetry_y)
  let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
  for (let k = 0; k < l.y.length; k++) {
    y0 = Math.min(y0, l.y[k]); y1 = Math.max(y1, l.y[k])
    z0 = Math.min(z0, l.z[k]); z1 = Math.max(z1, l.z[k])
  }
  return Math.max(y1 - y0, z1 - z0) < 1e-6
}

/** Which end of the body a station is, or null for a ring in the middle. */
export function ringEnd(comp: FuselageComponent, stationId: string): 'nose' | 'tail' | null {
  const i = comp.stations.findIndex((s) => s.station_id === stationId)
  return i === 0 ? 'nose' : i === comp.stations.length - 1 && i > 0 ? 'tail' : null
}

/** Join all vertices of the nose ring into one point. The ring's shape is kept, so it can be separated again. */
export function joinRing(comp: FuselageComponent, stationId: string) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st || ringEnd(comp, stationId) !== 'nose') return // the nose only; a tail stays open
  const other = comp.stations.filter((s) => s !== st).some((s) => !isPointRing(comp, s))
  if (other) st.scale = [0, 0]
}

export function separateRing(comp: FuselageComponent, stationId: string) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  st.scale = [1, 1]
}

/**
 * Add a cone point beyond the nose or tail ring: a new station with all vertices joined, on the
 * ring's centre. The loft from the ring to the point takes the ring's own section, so the cone
 * (or, with G1 / G2 loft continuity, a rounded radome) fits the body shape.
 */
export function addConePoint(comp: FuselageComponent, end: 'nose' | 'tail', length?: number): string | null {
  const ring = end === 'nose' ? comp.stations[0] : comp.stations[comp.stations.length - 1]
  if (!ring || isPointRing(comp, ring)) return null
  const l = stationLoop(ring, comp.n_vertices_per_ring, comp.symmetry_y)
  let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
  for (let k = 0; k < l.y.length; k++) {
    y0 = Math.min(y0, l.y[k]); y1 = Math.max(y1, l.y[k])
    z0 = Math.min(z0, l.z[k]); z1 = Math.max(z1, l.z[k])
  }
  const len = length ?? 1.5 * Math.max(y1 - y0, z1 - z0)
  const tip: StationLoop = JSON.parse(JSON.stringify(ring))
  tip.station_id = uid('s', comp.stations.map((s) => s.station_id))
  tip.x = ring.x + (end === 'nose' ? -len : len)
  tip.scale = [0, 0]
  tip.offset = [0.5 * (y0 + y1), 0.5 * (z0 + z1)]
  if (end === 'nose') comp.stations.unshift(tip)
  else comp.stations.push(tip)
  return tip.station_id
}

/** Overall length (first to last station) and the widest / tallest ring of a body. */
export function fuselageSize(comp: FuselageComponent): Vec3 {
  const n = comp.n_vertices_per_ring
  let w = 0, h = 0
  for (const st of comp.stations) {
    const l = stationLoop(st, n, comp.symmetry_y)
    let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
    for (let k = 0; k < n; k++) {
      y0 = Math.min(y0, l.y[k]); y1 = Math.max(y1, l.y[k])
      z0 = Math.min(z0, l.z[k]); z1 = Math.max(z1, l.z[k])
    }
    w = Math.max(w, y1 - y0)
    h = Math.max(h, z1 - z0)
  }
  return [comp.stations[comp.stations.length - 1].x - comp.stations[0].x, w, h]
}

/** Stretch the whole body along one axis to `value` metres: 0 length (about the nose), 1 width, 2 height. */
export function stretchFuselage(comp: FuselageComponent, axis: 0 | 1 | 2, value: number) {
  const cur = fuselageSize(comp)[axis]
  if (!(cur > 1e-9) || !(value > 1e-3)) return
  const f = value / cur
  const x0 = comp.stations[0].x
  for (const st of comp.stations) {
    if (axis === 0) {
      st.x = x0 + (st.x - x0) * f
      continue
    }
    const a = axis - 1
    if (st.superellipse) {
      if (a === 0) st.superellipse.width *= f
      else st.superellipse.height *= f
    }
    for (const v of st.vertices) {
      if (a === 0) v.y *= f
      else v.z *= f
    }
    st.offset[a] *= f
  }
}

export type SectionShape = 'circle' | 'rounded_box' | 'diamond' | 'chined_lens' | 'flat_bottom'

export const SECTION_SHAPES: { id: SectionShape; label: string; hint: string }[] = [
  { id: 'circle', label: 'Round', hint: 'Circle or ellipse (exponent 2)' },
  { id: 'rounded_box', label: 'Rounded box', hint: 'Flat sides with rounded corners (exponent 5)' },
  { id: 'diamond', label: 'Diamond', hint: 'Four flat facets with sharp edges at top, bottom and both sides' },
  { id: 'chined_lens', label: 'Chined lens', hint: 'Curved upper and lower skins meeting in a sharp chine at each side' },
  { id: 'flat_bottom', label: 'Flat bottom', hint: 'Round top, nearly flat underside' },
]

/** Reset one station (or all, with `stationId` null) to an analytic section shape, keeping its width and height. */
export function applySectionShape(comp: FuselageComponent, stationId: string | null, shape: SectionShape) {
  const n = comp.n_vertices_per_ring
  for (const st of comp.stations) {
    if (stationId && st.station_id !== stationId) continue
    let w = st.superellipse?.width ?? 1, h = st.superellipse?.height ?? 1
    if (!st.superellipse) {
      const l = stationLoop(st, n, comp.symmetry_y)
      w = Math.max(2 * Math.max(...Array.from(l.y, Math.abs)), 0.02)
      h = Math.max(2 * Math.max(...Array.from(l.z, Math.abs)), 0.02)
    }
    const top = { circle: 2, rounded_box: 5, diamond: 1, chined_lens: 2, flat_bottom: 2 }[shape]
    const bottom = { circle: 2, rounded_box: 5, diamond: 1, chined_lens: 2, flat_bottom: 6 }[shape]
    st.superellipse = { width: w, height: h, n_top: top, n_bottom: bottom, chine_angle_deg: shape === 'chined_lens' ? 70 : null }
    st.vertices = []
    st.profile_mode = 'superellipse'
    if (shape === 'diamond') {
      st.profile_mode = 'hybrid'
      ensureVertices(st, n)
      for (const v of st.vertices) if (v.index % (n / 4) === 0) v.crease = 'sharp'
    }
  }
}

export function setCrease(comp: FuselageComponent, stationId: string | null, index: number, sharp: boolean) {
  const n = comp.n_vertices_per_ring
  const k = comp.symmetry_y && index > n / 2 ? n - index : index
  for (const st of comp.stations) {
    if (stationId && st.station_id !== stationId) continue
    ensureVertices(st, n)
    st.vertices[k].crease = sharp ? 'sharp' : 'smooth'
    if (comp.symmetry_y && k !== 0 && k !== n / 2) st.vertices[n - k].crease = st.vertices[k].crease
  }
}

export function isSharp(comp: FuselageComponent, st: StationLoop, index: number): boolean {
  return stationLoop(st, comp.n_vertices_per_ring, comp.symmetry_y).sharp[index] === 1
}

export function moveStationX(comp: FuselageComponent, stationId: string, x: number) {
  const i = comp.stations.findIndex((s) => s.station_id === stationId)
  if (i < 0) return
  const lo = i > 0 ? comp.stations[i - 1].x + 0.02 : -Infinity
  const hi = i < comp.stations.length - 1 ? comp.stations[i + 1].x - 0.02 : Infinity
  comp.stations[i].x = Math.min(Math.max(x, lo), hi)
}

/** Set the half-width (axis 0) or half-height (axis 1) of a station, analytic or freeform. */
export function setStationHalfSize(comp: FuselageComponent, stationId: string, axis: 0 | 1, half: number) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  const v = Math.max(half, 0.01)
  if (st.profile_mode !== 'freeform' && st.superellipse) {
    const s = Math.abs(st.scale[axis]) > 1e-9 ? st.scale[axis] : 1
    if (Math.abs(st.scale[axis]) <= 1e-9) st.scale[axis] = 1
    if (axis === 0) st.superellipse.width = (2 * v) / s
    else st.superellipse.height = (2 * v) / s
  } else {
    const n = comp.n_vertices_per_ring
    const base = baseLoop(st, n)
    let cur = 0
    for (const p of st.vertices) cur = Math.max(cur, Math.abs((axis === 0 ? p.y + base.y[p.index] : p.z + base.z[p.index])))
    if (cur > 1e-9) st.scale[axis] = v / cur
  }
}

export function insertStation(comp: FuselageComponent, afterId: string) {
  const i = comp.stations.findIndex((s) => s.station_id === afterId)
  if (i < 0) return
  const a = comp.stations[i], b = comp.stations[Math.min(i + 1, comp.stations.length - 1)]
  const n = comp.n_vertices_per_ring
  const id = uid('s', comp.stations.map((s) => s.station_id))
  if (a === b) {
    comp.stations.push({ ...JSON.parse(JSON.stringify(a)), station_id: id, x: a.x + 1 })
    return
  }
  // new station halfway, shaped as the average loop of its neighbours (freeform keeps it exact)
  const la = stationLoop(a, n, comp.symmetry_y), lb = stationLoop(b, n, comp.symmetry_y)
  const analytic = a.profile_mode === 'superellipse' && b.profile_mode === 'superellipse' && a.superellipse && b.superellipse
  if (analytic) {
    const sa = a.superellipse!, sb = b.superellipse!
    const wa = sa.width * a.scale[0], wb = sb.width * b.scale[0], ha = sa.height * a.scale[1], hb = sb.height * b.scale[1]
    comp.stations.splice(i + 1, 0, {
      station_id: id,
      x: 0.5 * (a.x + b.x),
      scale: [1, 1],
      offset: [0.5 * (a.offset[0] + b.offset[0]), 0.5 * (a.offset[1] + b.offset[1])],
      roll_deg: 0.5 * (a.roll_deg + b.roll_deg),
      profile_mode: 'superellipse',
      superellipse: { width: Math.max(0.5 * (wa + wb), 0.02), height: Math.max(0.5 * (ha + hb), 0.02), n_top: 0.5 * (sa.n_top + sb.n_top), n_bottom: 0.5 * (sa.n_bottom + sb.n_bottom), chine_angle_deg: sa.chine_angle_deg != null && sb.chine_angle_deg != null ? 0.5 * (sa.chine_angle_deg + sb.chine_angle_deg) : sa.chine_angle_deg ?? sb.chine_angle_deg },
      vertices: [],
    })
    return
  }
  const vertices: LoopVertex[] = []
  for (let k = 0; k < n; k++) vertices.push({ index: k, y: 0.5 * (la.y[k] + lb.y[k]), z: 0.5 * (la.z[k] + lb.z[k]), crease: la.sharp[k] && lb.sharp[k] ? 'sharp' : 'smooth', locked: false })
  comp.stations.splice(i + 1, 0, { station_id: id, x: 0.5 * (a.x + b.x), scale: [1, 1], offset: [0, 0], roll_deg: 0, profile_mode: 'freeform', superellipse: null, vertices })
}

/** Bake a station to explicit freeform vertices (what you see becomes what is stored). */
export function bakeFreeform(comp: FuselageComponent, stationId: string) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  const n = comp.n_vertices_per_ring
  const l = stationLoop({ ...st, scale: [1, 1], offset: [0, 0], roll_deg: 0 } as StationLoop, n, comp.symmetry_y)
  const old = new Map(st.vertices.map((v) => [v.index, v]))
  st.vertices = Array.from({ length: n }, (_, k) => ({ index: k, y: l.y[k], z: l.z[k], crease: l.sharp[k] ? 'sharp' : 'smooth', locked: old.get(k)?.locked ?? false }))
  st.profile_mode = 'freeform'
  st.superellipse = null
}

/** Back to the pure analytic section: sculpt offsets are dropped, crease flags kept. */
export function resetToAnalytic(comp: FuselageComponent, stationId: string) {
  const st = comp.stations.find((s) => s.station_id === stationId)
  if (!st) return
  if (!st.superellipse) {
    const n = comp.n_vertices_per_ring
    const l = stationLoop({ ...st, scale: [1, 1], offset: [0, 0], roll_deg: 0 } as StationLoop, n, comp.symmetry_y)
    let w = 0, h = 0
    for (let k = 0; k < n; k++) {
      w = Math.max(w, Math.abs(l.y[k]))
      h = Math.max(h, Math.abs(l.z[k]))
    }
    st.superellipse = { width: Math.max(2 * w, 0.02), height: Math.max(2 * h, 0.02), n_top: 2, n_bottom: 2, chine_angle_deg: null }
  }
  st.profile_mode = 'superellipse'
  st.vertices = st.vertices.filter((v) => v.crease === 'sharp' || v.locked).map((v) => ({ ...v, y: 0, z: 0 }))
}

/** Resample every station to a new ring resolution (16 / 32 / 64) without changing its shape much. */
export function setRingResolution(comp: FuselageComponent, n: 16 | 32 | 64) {
  const old = comp.n_vertices_per_ring
  if (n === old) return
  for (const st of comp.stations) {
    if (!st.vertices.length) continue
    const src = new Map(st.vertices.map((v) => [v.index, v]))
    const out: LoopVertex[] = []
    for (let k = 0; k < n; k++) {
      const t = (k * old) / n
      const k0 = Math.floor(t) % old, k1 = (k0 + 1) % old, f = t - Math.floor(t)
      const a = src.get(k0), b = src.get(k1)
      const exact = f < 1e-9 ? a : undefined
      out.push({ index: k, y: (1 - f) * (a?.y ?? 0) + f * (b?.y ?? 0), z: (1 - f) * (a?.z ?? 0) + f * (b?.z ?? 0), crease: exact?.crease ?? 'smooth', locked: exact?.locked ?? false })
    }
    st.vertices = out
  }
  comp.n_vertices_per_ring = n
}

// ------------------------------------------------------------------------------ wings

/** Pull the leading-edge node of station i to (x, y) in the wing frame. */
export function movePlanformLE(comp: LiftingSurfaceComponent, i: number, x: number, y: number) {
  const l = wingLayout(comp)
  if (i === 0) {
    const dy = Math.max(y, 0) - comp.stations[0].span_offset
    for (const s of comp.stations) s.span_offset += dy
    return
  }
  const prev = l.le[i - 1]
  const st = comp.stations[i]
  const dih = st.dihedral_deg * D2R
  const ds = Math.max((y - prev[1]) / Math.max(Math.cos(dih), 0.05), 0.05)
  const old = st.span_offset - comp.stations[i - 1].span_offset
  for (let j = i; j < comp.stations.length; j++) comp.stations[j].span_offset += ds - old
  st.sweep_le_deg = Math.min(Math.max(Math.atan((x - prev[0]) / ds) / D2R, -80), 80)
}

export function movePlanformTE(comp: LiftingSurfaceComponent, i: number, x: number) {
  const l = wingLayout(comp)
  comp.stations[i].chord = Math.max(x - l.le[i][0], 0.05)
}

export function insertWingStation(comp: LiftingSurfaceComponent, after: number) {
  const a = comp.stations[after], b = comp.stations[after + 1]
  const id = uid('w', comp.stations.map((s) => s.station_id))
  if (!b) {
    comp.stations.push({ ...JSON.parse(JSON.stringify(a)), station_id: id, span_offset: a.span_offset + 1, chord: a.chord * 0.7, sweep_le_deg: a.sweep_le_deg, dihedral_deg: 0 })
    return
  }
  comp.stations.splice(after + 1, 0, { ...JSON.parse(JSON.stringify(b)), station_id: id, span_offset: 0.5 * (a.span_offset + b.span_offset), chord: 0.5 * (a.chord + b.chord), twist_deg: 0.5 * (a.twist_deg + b.twist_deg) })
}

// -------------------------------------------------------------------------- placement

/** Move a component so its origin sits at a world position (attachments: in the parent frame). */
export function translateTo(ir: AircraftDesignIR, comp: Component, world: Vec3) {
  const t = ownTransform(comp)
  if (comp.kind === 'attachment' && comp.parent_id) {
    t.translation = applyPoint(invertRigid(parentFrame(ir.components, comp)), world)
  } else t.translation = world
}

export function worldDeltaToParent(ir: AircraftDesignIR, comp: Component, d: Vec3): Vec3 {
  if (comp.kind !== 'attachment' || !comp.parent_id) return d
  return applyVector(invertRigid(parentFrame(ir.components, comp)), d)
}

// ------------------------------------------------------------------------------ paint

/** Add painted anchors: reuses the last paint rule with the same tags, else adds a rule. */
export function paintAnchors(ir: AircraftDesignIR, points: Vec3[], rcs: RcsMaterial | null, aero: AeroPatchType | null, color: string, mirror: boolean) {
  if (!points.length || (rcs == null && aero == null)) return
  const last = ir.zone_rules[ir.zone_rules.length - 1]
  const rounded = points.map((p) => p.map((v) => Math.round(v * 1e5) / 1e5) as Vec3)
  if (last && last.selector_type === 'face_centroid_anchor' && last.rcs_material === rcs && last.aero_patch_type === aero && last.color === color && last.mirror === mirror) {
    last.anchor_points.push(...rounded)
    return
  }
  const id = uid('paint', ir.zone_rules.map((r) => r.rule_id))
  ir.zone_rules.push(newRule(id, { selector_type: 'face_centroid_anchor', label: `Painted ${rcs ?? ''}${rcs && aero ? ' / ' : ''}${aero ?? ''}`, anchor_points: rounded, rcs_material: rcs, aero_patch_type: aero, color, mirror }))
}

export function removeEntity(ir: AircraftDesignIR, id: string) {
  const doomed = new Set<string>([id])
  let grew = true
  while (grew) {
    grew = false
    for (const c of ir.components) if (c.kind === 'attachment' && c.parent_id && doomed.has(c.parent_id) && !doomed.has(c.id)) {
      doomed.add(c.id)
      grew = true
    }
  }
  ir.components = ir.components.filter((c) => !doomed.has(c.id))
  ir.traces = (ir.traces ?? []).filter((t) => t.id !== id)
  ir.keep_ins = ir.keep_ins.filter((k) => !doomed.has(k.id))
  for (const k of ir.keep_ins) if (k.container_id && doomed.has(k.container_id)) k.container_id = null
  ir.zone_rules = ir.zone_rules.filter((r) => !doomed.has(r.rule_id) && !(r.component_id && doomed.has(r.component_id)))
  ir.blueprints = ir.blueprints.filter((b) => !doomed.has(b.id))
}
