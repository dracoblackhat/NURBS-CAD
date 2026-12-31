// Traced outlines: measuring, and turning an outline into a body or a lifting surface.
//
// An outline lives in the plane of its view: top (x, y), side (x, z), front (y, z), in metres.
// A body comes from slicing the outline across the body axis: the top outline gives each
// station's width and centre line, the side outline its height and vertical centre. A wing comes
// from slicing the top outline along the span: leading edge and chord at every kink.
import { airfoil, station } from '../ir/types'
import type { FuselageComponent, LiftingSurfaceComponent, TracePath, Vec2, Vec3 } from '../ir/types'

export const traceToWorld = (view: TracePath['view'], [u, v]: Vec2): Vec3 => (view === 'top' ? [u, v, 0] : view === 'side' ? [u, 0, v] : [0, u, v])
export const worldToTrace = (view: TracePath['view'], p: Vec3): Vec2 => (view === 'top' ? [p[0], p[1]] : view === 'side' ? [p[0], p[2]] : [p[1], p[2]])

/** Mirror image of an outline point across the view's axis of symmetry. */
export const mirrorPoint = (view: TracePath['view'], [u, v]: Vec2): Vec2 => (view === 'front' ? [-u, v] : [u, -v])

/**
 * The whole outline of a trace as a closed polygon. A mirrored trace stores one half; the other
 * half is added here, leaving out the mirror twins of points that sit on the axis itself.
 */
export function fullOutline(t: Pick<TracePath, 'view' | 'points' | 'mirror'>): Vec2[] {
  if (!t.mirror) return t.points
  const onAxis = (p: Vec2) => Math.abs(t.view === 'front' ? p[0] : p[1]) < 1e-9
  const back = t.points.filter((p) => !onAxis(p)).map((p) => mirrorPoint(t.view, p)).reverse()
  return [...t.points, ...back]
}

/**
 * Cross-section shape from a front outline: for each of the n ring vertices (index k at angle
 * 2 pi k / n from +Z toward +Y) the outline point on that ray from the outline's centre, as a
 * fraction of the outline's half width and half height. A station then scales it to its own size.
 */
export function sectionFromOutline(pts: Vec2[], n: number): Vec2[] | null {
  if (pts.length < 3) return null
  const b = bounds(pts)
  const cu = (b.u0 + b.u1) / 2, cv = (b.v0 + b.v1) / 2, hw = (b.u1 - b.u0) / 2, hh = (b.v1 - b.v0) / 2
  if (!(hw > 1e-6) || !(hh > 1e-6)) return null
  const out: Vec2[] = []
  for (let k = 0; k < n; k++) {
    const a = (2 * Math.PI * k) / n, du = Math.sin(a), dv = Math.cos(a)
    let far = 0
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], q = pts[(i + 1) % pts.length]
      const ex = q[0] - p[0], ey = q[1] - p[1], den = du * ey - dv * ex
      if (Math.abs(den) < 1e-12) continue
      const t = ((p[0] - cu) * ey - (p[1] - cv) * ex) / den, w = ((p[0] - cu) * dv - (p[1] - cv) * du) / den
      if (t > 0 && w >= -1e-9 && w <= 1 + 1e-9) far = Math.max(far, t)
    }
    out.push([(far * du) / hw, (far * dv) / hh])
  }
  return out
}

/**
 * Ring shape of a traced outline plus its hard corners. Where the outline turns by more than
 * 30 degrees the nearest ring vertex is moved onto that corner and marked sharp, so a traced
 * diamond keeps four hard chines; a ring spline run smoothly through such corners would round
 * them off (and can make the exact loft fail).
 */
export function tracedSection(pts: Vec2[], n: number): { shape: Vec2[]; sharp: boolean[] } | null {
  const shape = sectionFromOutline(pts, n)
  if (!shape) return null
  const b = bounds(pts)
  const cu = (b.u0 + b.u1) / 2, cv = (b.v0 + b.v1) / 2, hw = (b.u1 - b.u0) / 2, hh = (b.v1 - b.v0) / 2
  const sharp = shape.map(() => false)
  for (let i = 0; i < pts.length; i++) {
    const a = pts[(i + pts.length - 1) % pts.length], p = pts[i], c = pts[(i + 1) % pts.length]
    const ux = p[0] - a[0], uy = p[1] - a[1], vx = c[0] - p[0], vy = c[1] - p[1]
    const lu = Math.hypot(ux, uy), lv = Math.hypot(vx, vy)
    if (lu < 1e-9 || lv < 1e-9) continue
    const turn = Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / (lu * lv))))
    if (turn < Math.PI / 6) continue
    let ang = Math.atan2(p[0] - cu, p[1] - cv)
    if (ang < 0) ang += 2 * Math.PI
    const k = Math.round((ang / (2 * Math.PI)) * n) % n
    if (sharp[k]) continue
    shape[k] = [(p[0] - cu) / hw, (p[1] - cv) / hh]
    sharp[k] = true
  }
  return { shape, sharp }
}

/** Give every ring of a body the traced cross-section shape, scaled to that ring's width and height. */
export function applyTracedSection(comp: FuselageComponent, shape: Vec2[], sharp?: boolean[]) {
  for (const st of comp.stations) {
    const w = st.superellipse?.width ?? 1, h = st.superellipse?.height ?? 1
    st.profile_mode = 'freeform'
    st.vertices = shape.map(([y, z], k) => ({ index: k, y: (y * w) / 2, z: (z * h) / 2, crease: sharp?.[k] ? ('sharp' as const) : ('smooth' as const), locked: false }))
  }
}

export function segmentLengths(pts: Vec2[], closed: boolean): number[] {
  const out: number[] = []
  for (let i = 0; i + 1 < pts.length; i++) out.push(Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
  if (closed && pts.length > 2) out.push(Math.hypot(pts[0][0] - pts[pts.length - 1][0], pts[0][1] - pts[pts.length - 1][1]))
  return out
}

export const pathLength = (pts: Vec2[], closed: boolean): number => segmentLengths(pts, closed).reduce((a, b) => a + b, 0)

/** Enclosed area (shoelace), always positive. */
export function polygonArea(pts: Vec2[]): number {
  let a = 0
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length]
    a += p[0] * q[1] - q[0] * p[1]
  }
  return Math.abs(a) / 2
}

export function bounds(pts: Vec2[]): { u0: number; u1: number; v0: number; v1: number } {
  const us = pts.map((p) => p[0]), vs = pts.map((p) => p[1])
  return { u0: Math.min(...us), u1: Math.max(...us), v0: Math.min(...vs), v1: Math.max(...vs) }
}

/** Extent of the closed outline along axis `1 - axis` where coordinate `axis` equals `at`: [low, high], or null outside. */
export function sliceAt(pts: Vec2[], axis: 0 | 1, at: number): [number, number] | null {
  const o = (1 - axis) as 0 | 1
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length]
    const a = p[axis], b = q[axis]
    if (a === b) continue
    if ((a <= at && at < b) || (b <= at && at < a)) {
      const w = p[o] + ((at - a) / (b - a)) * (q[o] - p[o])
      lo = Math.min(lo, w)
      hi = Math.max(hi, w)
    }
  }
  return lo <= hi ? [lo, hi] : null
}

/** Sorted cut positions: the outline's own kinks inside [a, b], thinned, with long gaps filled in. */
function cutPositions(values: number[], a: number, b: number, maxGap: number, minGap: number): number[] {
  const inside = values.filter((v) => v > a + minGap && v < b - minGap).sort((x, y) => x - y)
  const out = [a]
  for (const v of inside) if (v - out[out.length - 1] >= minGap) out.push(v)
  out.push(b)
  const filled: number[] = []
  for (let i = 0; i + 1 < out.length; i++) {
    const n = Math.max(1, Math.ceil((out[i + 1] - out[i]) / maxGap))
    for (let k = 0; k < n; k++) filled.push(out[i] + ((out[i + 1] - out[i]) * k) / n)
  }
  filled.push(b)
  return filled
}

/**
 * A body from a top and/or side outline. One outline alone gives a round body (height = width).
 * The body is placed at the outline's forward end; stations are measured from there.
 */
export function fuselageFromTraces(id: string, topTrace: TracePath | null, sideTrace: TracePath | null): FuselageComponent | null {
  const top = topTrace && { ...topTrace, points: fullOutline(topTrace) }, side = sideTrace && { ...sideTrace, points: fullOutline(sideTrace) }
  const main = top ?? side
  if (!main || main.points.length < 3) return null
  const bt = top ? bounds(top.points) : null, bs = side ? bounds(side.points) : null
  // the body runs over the stretch both outlines cover (or the one there is)
  const x0 = Math.max(bt?.u0 ?? -Infinity, bs?.u0 ?? -Infinity), x1 = Math.min(bt?.u1 ?? Infinity, bs?.u1 ?? Infinity)
  const L = x1 - x0
  if (!(L > 1e-3)) return null
  const eps = 1e-9 * L
  const xs = cutPositions([...(top?.points ?? []), ...(side?.points ?? [])].map((p) => p[0]), x0, x1, L / 10, L / 60)
  const cut = (t: TracePath | null, x: number) => (t ? sliceAt(t.points, 0, Math.min(Math.max(x, x0 + eps), x1 - eps)) : null)
  const rows = xs.map((x) => {
    const y = cut(top, x), z = cut(side, x)
    const w = y ? y[1] - y[0] : z ? z[1] - z[0] : 0
    const h = z ? z[1] - z[0] : w
    return { x, w, h, cy: y ? (y[0] + y[1]) / 2 : 0, cz: z ? (z[0] + z[1]) / 2 : 0 }
  })
  const wMax = Math.max(...rows.map((r) => r.w)), hMax = Math.max(...rows.map((r) => r.h))
  if (!(wMax > 1e-4) || !(hMax > 1e-4)) return null
  const symmetric = rows.every((r) => Math.abs(r.cy) < 0.02 * wMax)
  const last = rows.length - 1
  const stations = rows.map((r, i) => {
    // an end where the outline closes to a tip becomes a point; everywhere else keep a real ring
    const tip = (i === 0 || i === last) && (r.w < 0.03 * wMax || r.h < 0.03 * hMax)
    const near = rows[i === 0 ? 1 : i === last ? last - 1 : i]
    const st = station(`s${i}`, r.x - x0, Math.max(tip ? near.w : r.w, 1e-3 * wMax), Math.max(tip ? near.h : r.h, 1e-3 * hMax), tip ? [0, 0] : [1, 1])
    st.offset = [symmetric ? 0 : r.cy, r.cz]
    return st
  })
  return {
    kind: 'fuselage',
    id,
    name: 'Traced body',
    body_role: 'fuselage',
    symmetry_y: symmetric,
    n_vertices_per_ring: 32,
    stations,
    loft_continuity: 'G2',
    transform: { translation: [x0, 0, 0], rotation_deg: [0, 0, 0] },
    sockets: [],
    visible: true,
  } as FuselageComponent
}

/**
 * A lifting surface from a planform outline. From a top outline: a wing, mirrored about y = 0,
 * using the outline's starboard side (y >= 0). From a side outline: an upright fin.
 */
export function liftingFromTrace(id: string, trace: TracePath): LiftingSurfaceComponent | null {
  const t = { ...trace, points: fullOutline(trace) }
  if (t.view === 'front' || t.points.length < 3) return null
  const b = bounds(t.points)
  const fin = t.view === 'side'
  const s0 = fin ? b.v0 : Math.max(b.v0, 0), s1 = b.v1
  const span = s1 - s0
  if (!(span > 1e-3)) return null
  const eps = 1e-9 * span
  const ss = cutPositions(t.points.map((p) => p[1]), s0, s1, span, span / 60)
  const rows = ss.map((s) => {
    const x = sliceAt(t.points, 1, Math.min(Math.max(s, s0 + eps), s1 - eps))
    return { s, le: x ? x[0] : 0, chord: x ? x[1] - x[0] : 0 }
  })
  const cMax = Math.max(...rows.map((r) => r.chord))
  if (!(cMax > 1e-4)) return null
  const foil = fin ? airfoil('biconvex_wedge') : airfoil('naca4', '0006')
  const stations = rows.map((r, i) => ({
    station_id: `w${i}`,
    span_offset: r.s - s0,
    chord: Math.max(r.chord, 0.02 * cMax), // a pointed tip keeps a sliver of chord so the solid closes
    sweep_le_deg: i === 0 ? 0 : (Math.atan2(r.le - rows[i - 1].le, r.s - rows[i - 1].s) * 180) / Math.PI,
    dihedral_deg: 0,
    twist_deg: 0,
    airfoil: { ...foil },
  }))
  return {
    kind: 'lifting_surface',
    id,
    name: fin ? 'Traced fin' : 'Traced wing',
    body_role: fin ? 'vertical_tail' : 'wing',
    symmetry_y: !fin,
    root_transform: { translation: fin ? [rows[0].le, 0, s0] : [rows[0].le, s0, 0], rotation_deg: fin ? [90, 0, 0] : [0, 0, 0] },
    stations,
    control_surfaces: [],
    spanwise_blend: 'ruled',
    te_thickness: 0,
    sockets: [],
    visible: true,
  }
}
