// Fast proxy evaluator: AircraftDesignIR -> triangle meshes, entirely in the browser.
//
// Runs on every pointer-move while a handle is dragged, so it allocates a few typed
// arrays per component and nothing else. The exact B-Rep (OCP, on the server) replaces
// the proxy once the drag ends; the two are built from the same recipe:
//   * fuselage: Catmull-Rom around each station loop and along the body. A vertex with
//     crease === 'sharp' ends the spline on both sides (one-sided tangents), and the mesh
//     is cut along every chine column so normals are split there and the edge stays crisp.
//   * lifting surface: airfoil sections at every station, ruled or Catmull-Rom along the
//     span, normals split at the trailing edge and at a sharp leading edge.

import type { AttachmentShape, FuselageComponent, LiftingSurfaceComponent, Vec3 } from '../ir/types'
import { airfoilSection, isDegenerate, lerpLayout, sectionPoint, stationLoop, wingLayout, type Loop } from './profiles'

export interface ProxyMesh {
  positions: Float32Array
  normals: Float32Array
  indices: Uint32Array
}

export interface TessOptions {
  /** target number of samples around a fuselage ring */
  ringSamples?: number
  /** samples per station interval along the body / per panel along a smooth span */
  longSub?: number
  /** points per airfoil surface */
  airfoilPoints?: number
}

class Builder {
  pos: number[] = []
  nrm: number[] = []
  idx: number[] = []
  get count() {
    return this.pos.length / 3
  }
  vertex(p: ArrayLike<number>, o: number, nx: number, ny: number, nz: number): number {
    this.pos.push(p[o], p[o + 1], p[o + 2])
    this.nrm.push(nx, ny, nz)
    return this.count - 1
  }
  tri(a: number, b: number, c: number) {
    this.idx.push(a, b, c)
  }
  done(): ProxyMesh {
    return { positions: new Float32Array(this.pos), normals: new Float32Array(this.nrm), indices: new Uint32Array(this.idx) }
  }
}

/**
 * Mesh a rows x cols grid of points. `closed`: the ring wraps (col R-1 joins col 0).
 * `breaks[c]`: normals are split along column c. Outward = d(row) x d(col).
 */
function gridMesh(b: Builder, P: Float64Array, M: number, R: number, closed: boolean, breaks: Uint8Array) {
  const at = (i: number, c: number) => (i * R + c) * 3
  const cuts: number[] = []
  for (let c = 0; c < R; c++) if (breaks[c]) cuts.push(c)
  const strips: number[][] = []
  if (closed) {
    if (cuts.length === 0) strips.push(Array.from({ length: R + 1 }, (_, k) => k % R))
    else
      cuts.forEach((c0, k) => {
        const c1 = cuts[(k + 1) % cuts.length]
        const cols = [c0]
        let c = c0
        do {
          c = (c + 1) % R
          cols.push(c)
        } while (c !== c1)
        strips.push(cols)
      })
  } else {
    const ends = [0, ...cuts.filter((c) => c > 0 && c < R - 1), R - 1]
    for (let k = 0; k < ends.length - 1; k++) strips.push(Array.from({ length: ends[k + 1] - ends[k] + 1 }, (_, j) => ends[k] + j))
  }
  for (const cols of strips) {
    const L = cols.length
    if (L === 2) {
      // a sharp trailing edge closes the ring with a zero-width strip: nothing to draw
      let width = 0
      for (let i = 0; i < M; i++) width = Math.max(width, Math.hypot(P[at(i, cols[1])] - P[at(i, cols[0])], P[at(i, cols[1]) + 1] - P[at(i, cols[0]) + 1], P[at(i, cols[1]) + 2] - P[at(i, cols[0]) + 2]))
      if (width < 1e-9) continue
    }
    const wrap = closed && cuts.length === 0
    const base = b.count
    for (let i = 0; i < M; i++) {
      const i0 = Math.max(i - 1, 0), i1 = Math.min(i + 1, M - 1)
      for (let a = 0; a < L; a++) {
        const c = cols[a]
        const cp = cols[a > 0 ? a - 1 : wrap ? L - 2 : a], cn = cols[a < L - 1 ? a + 1 : wrap ? 1 : a]
        const lx = P[at(i1, c)] - P[at(i0, c)], ly = P[at(i1, c) + 1] - P[at(i0, c) + 1], lz = P[at(i1, c) + 2] - P[at(i0, c) + 2]
        const rx = P[at(i, cn)] - P[at(i, cp)], ry = P[at(i, cn) + 1] - P[at(i, cp) + 1], rz = P[at(i, cn) + 2] - P[at(i, cp) + 2]
        let nx = ly * rz - lz * ry, ny = lz * rx - lx * rz, nz = lx * ry - ly * rx
        const len = Math.hypot(nx, ny, nz)
        if (len > 1e-14) {
          nx /= len; ny /= len; nz /= len
        } else nx = ny = nz = 0
        b.vertex(P, at(i, c), nx, ny, nz)
      }
    }
    // rows that collapse to a point (nose tip) borrow the normals of the neighbouring row
    for (const [row, from] of [[0, 1], [M - 1, M - 2]] as [number, number][]) {
      if (from < 0 || from >= M) continue
      for (let a = 0; a < L; a++) {
        const v = (base + row * L + a) * 3, s = (base + from * L + a) * 3
        if (b.nrm[v] === 0 && b.nrm[v + 1] === 0 && b.nrm[v + 2] === 0) {
          b.nrm[v] = b.nrm[s]; b.nrm[v + 1] = b.nrm[s + 1]; b.nrm[v + 2] = b.nrm[s + 2]
        }
      }
    }
    for (let i = 0; i < M - 1; i++)
      for (let a = 0; a < L - 1; a++) {
        const v00 = base + i * L + a, v01 = v00 + 1, v10 = v00 + L, v11 = v10 + 1
        b.tri(v00, v10, v11)
        b.tri(v00, v11, v01)
      }
  }
}

/** Flat fan over one ring of the grid (fuselage end caps). */
function fanCap(b: Builder, P: Float64Array, R: number, row: number, nx: number, flip: boolean) {
  const o = row * R * 3
  let cx = 0, cy = 0, cz = 0
  for (let c = 0; c < R; c++) {
    cx += P[o + c * 3] / R; cy += P[o + c * 3 + 1] / R; cz += P[o + c * 3 + 2] / R
  }
  const centre = b.vertex([cx, cy, cz], 0, nx, 0, 0)
  const first = b.count
  for (let c = 0; c < R; c++) b.vertex(P, o + c * 3, nx, 0, 0)
  for (let c = 0; c < R; c++) {
    const a = first + c, d = first + ((c + 1) % R)
    if (flip) b.tri(centre, d, a)
    else b.tri(centre, a, d)
  }
}

/** Cap of an airfoil ring: pairs point c with point R-1-c (upper against lower). */
function pairCap(b: Builder, P: Float64Array, R: number, row: number, ny: number, flip: boolean) {
  const o = row * R * 3
  const first = b.count
  for (let c = 0; c < R; c++) b.vertex(P, o + c * 3, 0, ny, 0)
  const half = Math.floor(R / 2)
  for (let c = 0; c < half - 1; c++) {
    const u0 = first + c, u1 = first + c + 1, l0 = first + R - 1 - c, l1 = first + R - 2 - c
    if (flip) {
      b.tri(u0, l1, u1); b.tri(u0, l0, l1)
    } else {
      b.tri(u0, u1, l1); b.tri(u0, l1, l0)
    }
  }
}

// ---------------------------------------------------------------------------- fuselage

/** Resample a station loop with Catmull-Rom; sharp vertices get one-sided tangents. */
function resampleRing(loop: Loop, sub: number, out: Float64Array, o: number, x: number) {
  const n = loop.y.length
  for (let k = 0; k < n; k++) {
    const k1 = (k + 1) % n, kp = (k - 1 + n) % n, k2 = (k + 2) % n
    const y0 = loop.y[k], z0 = loop.z[k], y1 = loop.y[k1], z1 = loop.z[k1]
    // outgoing tangent at k, incoming tangent at k+1
    const my0 = loop.sharp[k] ? y1 - y0 : 0.5 * (y1 - loop.y[kp]), mz0 = loop.sharp[k] ? z1 - z0 : 0.5 * (z1 - loop.z[kp])
    const my1 = loop.sharp[k1] ? y1 - y0 : 0.5 * (loop.y[k2] - y0), mz1 = loop.sharp[k1] ? z1 - z0 : 0.5 * (loop.z[k2] - z0)
    for (let s = 0; s < sub; s++) {
      const t = s / sub, t2 = t * t, t3 = t2 * t
      const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2
      const j = o + (k * sub + s) * 3
      out[j] = x
      out[j + 1] = h00 * y0 + h10 * my0 + h01 * y1 + h11 * my1
      out[j + 2] = h00 * z0 + h10 * mz0 + h01 * z1 + h11 * mz1
    }
  }
}

/** Hermite blend of whole rows along a non-uniform axis (finite-difference tangents). */
function loftRows(S: Float64Array, nS: number, R: number, sub: number, linear: boolean): { P: Float64Array; M: number } {
  const M = (nS - 1) * sub + 1
  const P = new Float64Array(M * R * 3)
  const stride = R * 3
  const span = (s: number) => {
    // parametric spacing: distance between the first points of the rows is not robust (tips), use row index + x
    let d = 0
    for (let c = 0; c < stride; c += 3) d = Math.max(d, Math.hypot(S[(s + 1) * stride + c] - S[s * stride + c], S[(s + 1) * stride + c + 1] - S[s * stride + c + 1], S[(s + 1) * stride + c + 2] - S[s * stride + c + 2]))
    return Math.max(d, 1e-9)
  }
  const h: number[] = []
  for (let s = 0; s < nS - 1; s++) h.push(span(s))
  for (let s = 0; s < nS - 1; s++) {
    const last = s === nS - 2
    for (let q = 0; q < (last ? sub + 1 : sub); q++) {
      const t = q / sub, t2 = t * t, t3 = t2 * t
      const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2
      const row = (s * sub + q) * stride
      for (let c = 0; c < stride; c++) {
        const p0 = S[s * stride + c], p1 = S[(s + 1) * stride + c]
        if (linear) {
          P[row + c] = p0 + t * (p1 - p0)
          continue
        }
        const d = (p1 - p0) / h[s]
        const dPrev = s > 0 ? (p0 - S[(s - 1) * stride + c]) / h[s - 1] : d
        const dNext = s < nS - 2 ? (S[(s + 2) * stride + c] - p1) / h[s + 1] : d
        const m0 = s > 0 ? (h[s] * dPrev + h[s - 1] * d) / (h[s - 1] + h[s]) : d
        const m1 = s < nS - 2 ? (h[s + 1] * d + h[s] * dNext) / (h[s] + h[s + 1]) : d
        P[row + c] = h00 * p0 + h10 * h[s] * m0 + h01 * p1 + h11 * h[s] * m1
      }
    }
  }
  return { P, M }
}

export function tessellateFuselage(comp: FuselageComponent, opt: TessOptions = {}): ProxyMesh {
  const n = comp.n_vertices_per_ring
  const sub = Math.max(1, Math.round((opt.ringSamples ?? 64) / n))
  const R = n * sub
  const nS = comp.stations.length
  const S = new Float64Array(nS * R * 3)
  const chine = new Uint8Array(R)
  const loops: Loop[] = []
  comp.stations.forEach((st, s) => {
    const loop = stationLoop(st, n, comp.symmetry_y)
    loops.push(loop)
    resampleRing(loop, sub, S, s * R * 3, st.x)
    for (let k = 0; k < n; k++) if (loop.sharp[k]) chine[k * sub] = 1
  })
  const linear = comp.loft_continuity === 'C0'
  const { P, M } = loftRows(S, nS, R, linear ? 1 : opt.longSub ?? 6, linear)
  const b = new Builder()
  gridMesh(b, P, M, R, true, chine)
  if (!isDegenerate(loops[0])) fanCap(b, P, R, 0, -1, false)
  if (!isDegenerate(loops[nS - 1])) fanCap(b, P, R, M - 1, 1, true)
  return b.done()
}

// ----------------------------------------------------------------------------- lifting

export function tessellateLifting(comp: LiftingSurfaceComponent, opt: TessOptions = {}): ProxyMesh {
  const N = opt.airfoilPoints ?? 25
  const layout = wingLayout(comp)
  const nS = comp.stations.length
  const R = 2 * N - 1 // TE (upper) -> LE -> TE (lower)
  const S = new Float64Array(nS * R * 3)
  let sharpLE = false
  comp.stations.forEach((st, s) => {
    const sec = airfoilSection(st.airfoil, N, comp.te_thickness)
    sharpLE = sharpLE || sec.sharpLE
    for (let c = 0; c < R; c++) {
      const upper = c < N
      const i = upper ? N - 1 - c : c - (N - 1)
      const src = upper ? sec.upper : sec.lower
      const p = sectionPoint(src[2 * i], src[2 * i + 1], layout.le[s], layout.chord[s], layout.twist[s])
      const o = (s * R + c) * 3
      S[o] = p[0]; S[o + 1] = p[1]; S[o + 2] = p[2]
    }
  })
  const ruled = comp.spanwise_blend === 'ruled'
  const { P, M } = loftRows(S, nS, R, ruled ? 1 : opt.longSub ?? 4, ruled)
  const breaks = new Uint8Array(R)
  breaks[0] = breaks[R - 1] = 1
  if (sharpLE) breaks[N - 1] = 1
  const b = new Builder()
  gridMesh(b, P, M, R, true, breaks)
  pairCap(b, P, R, 0, -1, false)
  pairCap(b, P, R, M - 1, 1, true)
  return b.done()
}

/** Hinge and side lines of every control surface, lifted just off the upper skin. */
export function controlSurfaceOutlines(comp: LiftingSurfaceComponent): Vec3[][] {
  const layout = wingLayout(comp)
  const out: Vec3[][] = []
  const lift = 0.004
  const at = (eta: number, frac: number): Vec3 => {
    const { le, chord } = lerpLayout(layout, eta)
    return [le[0] + frac * chord, le[1], le[2] + lift + 0.5 * 0.06 * chord * Math.max(0, 1 - Math.abs(2 * frac - 0.8))]
  }
  for (const cs of comp.control_surfaces) {
    if (cs.is_all_moving) continue
    const etas = [cs.eta_start, ...layout.eta.filter((e) => e > cs.eta_start && e < cs.eta_end), cs.eta_end]
    out.push([at(cs.eta_start, 1), ...etas.map((e) => at(e, cs.hinge_chord_fraction)), at(cs.eta_end, 1)])
  }
  return out
}

// ------------------------------------------------------------------------- attachments

/** Superellipse tube along +X: outer skin of a `duct` attachment. */
export function tessellateDuct(s: AttachmentShape, samples = 40): ProxyMesh {
  const R = samples
  const S = new Float64Array(2 * R * 3)
  for (let row = 0; row < 2; row++) {
    const k = row === 0 ? 1 : s.taper
    for (let c = 0; c < R; c++) {
      const th = (2 * Math.PI * c) / R
      const sn = Math.sin(th), cs = Math.cos(th)
      const o = (row * R + c) * 3
      S[o] = row * s.length
      S[o + 1] = 0.5 * s.width * k * Math.sign(sn) * Math.pow(Math.abs(sn), 2 / s.exponent)
      S[o + 2] = 0.5 * s.height * k * Math.sign(cs) * Math.pow(Math.abs(cs), 2 / s.exponent)
    }
  }
  const b = new Builder()
  gridMesh(b, S, 2, R, true, new Uint8Array(R))
  fanCap(b, S, R, 0, -1, false)
  fanCap(b, S, R, 1, 1, true)
  return b.done()
}
