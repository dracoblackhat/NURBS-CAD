import { describe, expect, it } from 'vitest'
import type { AircraftDesignIR, AirfoilSpec, Component, FuselageComponent, LiftingSurfaceComponent, StationLoop } from '../ir/types'
import ref from './__fixtures__/reference.json'
import { airfoilSection, implicitSockets, stationLoop, toVertexFrame, transformMatrix, wingLayout, worldMatrix, ownTransform } from './profiles'
import { tessellateDuct, tessellateFuselage, tessellateLifting, type ProxyMesh } from './proxyTessellator'

const ir = ref.ir as unknown as AircraftDesignIR
const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol = 1e-7) => {
  expect(a.length).toBe(b.length)
  let worst = 0
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]))
  expect(worst).toBeLessThan(tol)
}

describe('profiles.ts matches profiles.py', () => {
  it('station loops (superellipse, chine, hybrid, roll, symmetry)', () => {
    expect(ref.loops.length).toBeGreaterThan(15)
    for (const l of ref.loops) {
      const got = stationLoop(l.station as unknown as StationLoop, l.n, l.symmetry)
      close(got.y, l.y)
      close(got.z, l.z)
      expect(Array.from(got.sharp)).toEqual(l.sharp)
    }
  })
  it('airfoil sections (NACA 4/5, sharp and overridden noses, wedge, custom .dat)', () => {
    for (const f of ref.airfoils) {
      const got = airfoilSection(f.spec as unknown as AirfoilSpec, 25, f.te)
      close(got.upper, f.upper, f.spec.type === 'custom_dat' ? 1e-6 : 1e-8)
      close(got.lower, f.lower, f.spec.type === 'custom_dat' ? 1e-6 : 1e-8)
      expect(got.sharpLE).toBe(f.sharp)
    }
  })
  it('wing layout, sockets and world matrices', () => {
    for (const w of ref.wings) {
      const got = wingLayout(w.component as unknown as LiftingSurfaceComponent)
      close(got.le.flat(), (w.le as number[][]).flat())
      close(got.chord, w.chord)
      close(got.eta, w.eta)
    }
    for (const c of ir.components) {
      const want = (ref.sockets as Record<string, Record<string, number[]>>)[c.id]
      const got = implicitSockets(c as Component)
      expect(Object.keys(got).sort()).toEqual(Object.keys(want).sort())
      for (const k of Object.keys(want)) close(got[k], want[k])
      close(transformMatrix(ownTransform(c)), (ref.own as Record<string, number[]>)[c.id])
      // attachments without surface snapping sit exactly where the compiler puts them
      close(worldMatrix(ir.components, c), (ref.world as Record<string, number[]>)[c.id])
    }
  })
  it('toVertexFrame inverts scale, roll and offset', () => {
    const st = ref.loops[10].station as unknown as StationLoop
    const [y, z] = toVertexFrame({ ...st, roll_deg: 20, scale: [1.3, 0.7], offset: [0.1, -0.2] }, 0.9, 0.4)
    const r = (20 * Math.PI) / 180
    const ys = y * 1.3, zs = z * 0.7
    expect(ys * Math.cos(r) - zs * Math.sin(r) + 0.1).toBeCloseTo(0.9, 12)
    expect(ys * Math.sin(r) + zs * Math.cos(r) - 0.2).toBeCloseTo(0.4, 12)
  })
})

function check(mesh: ProxyMesh) {
  const nv = mesh.positions.length / 3
  expect(mesh.normals.length).toBe(mesh.positions.length)
  expect(mesh.indices.length % 3).toBe(0)
  for (const i of mesh.indices) expect(i).toBeLessThan(nv)
  for (const v of mesh.positions) expect(Number.isFinite(v)).toBe(true)
  let unit = 0
  for (let i = 0; i < nv; i++) if (Math.abs(Math.hypot(mesh.normals[3 * i], mesh.normals[3 * i + 1], mesh.normals[3 * i + 2]) - 1) < 1e-3) unit++
  expect(unit).toBe(nv)
}

/** Signed volume by the divergence theorem: positive when the triangles face outward. */
function volume(m: ProxyMesh): number {
  let v = 0
  const p = m.positions
  for (let t = 0; t < m.indices.length; t += 3) {
    const a = m.indices[t] * 3, b = m.indices[t + 1] * 3, c = m.indices[t + 2] * 3
    v += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) + p[a + 1] * (p[b + 2] * p[c] - p[b] * p[c + 2]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6
  }
  return v
}

/** Mean of (vertex normal . geometric normal) over the triangles: 1 = normals agree with the winding. */
function normalAgreement(m: ProxyMesh): number {
  let s = 0, n = 0
  const p = m.positions
  for (let t = 0; t < m.indices.length; t += 3) {
    const a = m.indices[t] * 3, b = m.indices[t + 1] * 3, c = m.indices[t + 2] * 3
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2]
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2]
    const gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx
    const len = Math.hypot(gx, gy, gz)
    if (len < 1e-12) continue
    s += (gx * m.normals[a] + gy * m.normals[a + 1] + gz * m.normals[a + 2]) / len
    n++
  }
  return s / n
}

describe('proxyTessellator', () => {
  const fus = ir.components.find((c) => c.id === 'fuselage') as FuselageComponent
  const wing = ir.components.find((c) => c.id === 'wing') as LiftingSurfaceComponent

  it('fuselage: closed, outward, volume close to the B-Rep (16.8 m3)', () => {
    const m = tessellateFuselage(fus)
    check(m)
    expect(volume(m)).toBeGreaterThan(16.0)
    expect(volume(m)).toBeLessThan(17.6)
    expect(normalAgreement(m)).toBeGreaterThan(0.97)
  })

  it('chine columns split the normals; a smooth body does not', () => {
    const m = tessellateFuselage(fus)
    // vertices sharing a position at the chine (max width, mid body) carry different normals
    const seen = new Map<string, number[]>()
    let split = 0
    for (let i = 0; i < m.positions.length / 3; i++) {
      const key = `${m.positions[3 * i].toFixed(5)},${m.positions[3 * i + 1].toFixed(5)},${m.positions[3 * i + 2].toFixed(5)}`
      const nrm = [m.normals[3 * i], m.normals[3 * i + 1], m.normals[3 * i + 2]]
      const prev = seen.get(key)
      if (prev && prev[0] * nrm[0] + prev[1] * nrm[1] + prev[2] * nrm[2] < 0.9 && Math.abs(m.positions[3 * i] - 7) < 2) split++
      seen.set(key, nrm)
    }
    expect(split).toBeGreaterThan(10)
    const smooth: FuselageComponent = { ...fus, stations: fus.stations.map((s) => ({ ...s, superellipse: { ...s.superellipse!, chine_angle_deg: null } })) }
    const ms = tessellateFuselage(smooth)
    check(ms)
    expect(ms.positions.length).toBeLessThan(m.positions.length) // no duplicated chine columns
  })

  it('lifting surface: closed, outward, volume close to the B-Rep', () => {
    const m = tessellateLifting(wing)
    check(m)
    // the B-Rep wing half is 1.185 + 0.059 + 0.022 m3 (main + flap + aileron)
    expect(volume(m)).toBeGreaterThan(1.2)
    expect(volume(m)).toBeLessThan(1.3)
    expect(normalAgreement(m)).toBeGreaterThan(0.97)
    check(tessellateLifting({ ...wing, spanwise_blend: 'smooth', te_thickness: 0.004 }))
  })

  it('duct proxy is closed and outward', () => {
    const intake = ir.components.find((c) => c.id === 'intake')!
    if (intake.kind !== 'attachment') throw new Error('fixture')
    const m = tessellateDuct(intake.shape)
    check(m)
    expect(volume(m)).toBeGreaterThan(0.8)
  })

  it('re-tessellates the whole starter aircraft well inside a 60 FPS frame', () => {
    const run = () => {
      for (const c of ir.components) {
        if (c.kind === 'fuselage') tessellateFuselage(c)
        else if (c.kind === 'lifting_surface') tessellateLifting(c)
        else if (c.shape.primitive === 'duct') tessellateDuct(c.shape)
      }
    }
    for (let i = 0; i < 20; i++) run() // warm up the JIT
    const t0 = performance.now()
    const reps = 50
    for (let i = 0; i < reps; i++) run()
    const ms = (performance.now() - t0) / reps
    console.log(`proxy tessellation of the starter aircraft: ${ms.toFixed(2)} ms`)
    expect(ms).toBeLessThan(8) // a frame at 60 FPS is 16.7 ms
    // one fuselage with 64-vertex rings (the heaviest setting) during a vertex drag
    const big: FuselageComponent = { ...fus, n_vertices_per_ring: 64 }
    const t1 = performance.now()
    for (let i = 0; i < reps; i++) tessellateFuselage(big)
    expect((performance.now() - t1) / reps).toBeLessThan(8)
  })
})

import { fuselageFromTraces, liftingFromTrace, pathLength, polygonArea, sliceAt } from './trace'
import type { TracePath } from '../ir/types'

describe('traced outlines', () => {
  const trace = (view: TracePath['view'], points: [number, number][]): TracePath => ({ id: 't', name: 't', view, points, closed: true, mirror: false, role: null, visible: true })
  // a 10 m body: pointed nose at x = 2, 2 m wide from x = 5 to 10, blunt 1 m tail at x = 12
  const top = trace('top', [[2, 0], [5, 1], [10, 1], [12, 0.5], [12, -0.5], [10, -1], [5, -1]])
  const side = trace('side', [[2, 0.2], [5, 0.9], [12, 0.6], [12, 0], [5, -0.3]])

  it('measures like a ruler', () => {
    const sq = [[0, 0], [3, 0], [3, 4], [0, 4]] as [number, number][]
    expect(pathLength(sq, false)).toBeCloseTo(10)
    expect(pathLength(sq, true)).toBeCloseTo(14)
    expect(polygonArea(sq)).toBeCloseTo(12)
    expect(sliceAt(top.points, 0, 7)).toEqual([-1, 1])
    expect(sliceAt(top.points, 0, 3.5)![1]).toBeCloseTo(0.5)
    expect(sliceAt(top.points, 0, 20)).toBeNull()
  })

  it('builds a body whose rings match the top and side outlines', () => {
    const f = fuselageFromTraces('b', top, side)!
    expect(f.transform.translation).toEqual([2, 0, 0])
    expect(f.symmetry_y).toBe(true)
    const st = f.stations
    expect(st[0].x).toBe(0)
    expect(st[st.length - 1].x).toBeCloseTo(10)
    expect(st[0].scale).toEqual([0, 0]) // pointed nose
    expect(st[st.length - 1].scale).toEqual([1, 1]) // blunt tail keeps its ring
    expect(st[st.length - 1].superellipse!.width).toBeCloseTo(1, 3)
    const at5 = st.find((s) => Math.abs(s.x - 3) < 1e-9)! // x = 5 in the drawing
    expect(at5.superellipse!.width).toBeCloseTo(2, 3)
    expect(at5.superellipse!.height).toBeCloseTo(1.2, 3)
    expect(at5.offset[1]).toBeCloseTo(0.3, 3) // centre between z = -0.3 and 0.9
    for (let i = 1; i < st.length; i++) expect(st[i].x).toBeGreaterThan(st[i - 1].x)
    // one outline alone gives a round body
    const round = fuselageFromTraces('b', top, null)!
    const r5 = round.stations.find((s) => Math.abs(s.x - 3) < 1e-9)!
    expect(r5.superellipse!.height).toBeCloseTo(r5.superellipse!.width)
  })

  it('builds a wing from the starboard half of a planform', () => {
    // root chord 4 m at y = 0 (x 3..7), kink at y = 2 (x 4.5..7), tip at y = 5 (x 6.5..7.5), mirrored
    const half: [number, number][] = [[3, 0], [4.5, 2], [6.5, 5], [7.5, 5], [7, 2], [7, 0]]
    const full = trace('top', [...half, ...half.slice(1, -1).reverse().map(([x, y]) => [x, -y] as [number, number])])
    const w = liftingFromTrace('w', full)!
    expect(w.symmetry_y).toBe(true)
    expect(w.root_transform.translation[0]).toBeCloseTo(3, 6)
    expect(w.stations.map((s) => +s.span_offset.toFixed(6))).toEqual([0, 2, 5])
    expect(w.stations.map((s) => +s.chord.toFixed(3))).toEqual([4, 2.5, 1])
    expect(w.stations[1].sweep_le_deg).toBeCloseTo((Math.atan2(1.5, 2) * 180) / Math.PI, 3)
    expect(w.stations[2].sweep_le_deg).toBeCloseTo((Math.atan2(2, 3) * 180) / Math.PI, 3)
    const fin = liftingFromTrace('f', trace('side', [[10, 0.5], [11, 2.5], [12, 2.5], [12, 0.5]]))!
    expect(fin.body_role).toBe('vertical_tail')
    expect(fin.root_transform.translation[0]).toBeCloseTo(10, 6)
    expect(fin.stations[fin.stations.length - 1].span_offset).toBeCloseTo(2)
  })
})

import { fullOutline, sectionFromOutline, tracedSection } from './trace'

describe('mirrored outlines', () => {
  it('adds the mirrored half without doubling the points on the axis', () => {
    const top = fullOutline({ view: 'top', mirror: true, points: [[0, 0], [3, 0.9], [9, 0.9], [14, 0]] })
    expect(top).toEqual([[0, 0], [3, 0.9], [9, 0.9], [14, 0], [9, -0.9], [3, -0.9]])
    const front = fullOutline({ view: 'front', mirror: true, points: [[0, 0.6], [0.9, 0], [0, -0.6]] })
    expect(front).toEqual([[0, 0.6], [0.9, 0], [0, -0.6], [-0.9, 0]])
    expect(fullOutline({ view: 'side', mirror: false, points: [[0, 0], [1, 1], [2, 0]] })).toHaveLength(3)
  })

  it('turns a front outline into a ring shape and a body with that section', () => {
    const diamond = fullOutline({ view: 'front', mirror: true, points: [[0, 0.6], [0.9, 0], [0, -0.6]] })
    const sec = sectionFromOutline(diamond, 32)!
    expect(sec).toHaveLength(32)
    expect(sec[0][0]).toBeCloseTo(0); expect(sec[0][1]).toBeCloseTo(1) // top
    expect(sec[8][0]).toBeCloseTo(1); expect(sec[8][1]).toBeCloseTo(0) // starboard
    expect(sec[16][1]).toBeCloseTo(-1) // bottom
    // half way between top and side a diamond sits on its straight facet: |y| + |z| = 1
    expect(Math.abs(sec[4][0]) + Math.abs(sec[4][1])).toBeCloseTo(1, 6)
    // a slightly lopsided diamond still gets its four corners as hard chines
    const lop = tracedSection(fullOutline({ view: 'front', mirror: true, points: [[0, 0.601], [0.9, 0], [0, -0.597]] }), 32)!
    expect(lop.sharp.map((f, k) => (f ? k : -1)).filter((k) => k >= 0)).toEqual([0, 8, 16, 24])
    expect(lop.shape[8][0]).toBeCloseTo(1)
    // a finely traced round outline stays smooth
    const round = Array.from({ length: 24 }, (_, i) => [Math.sin((i * Math.PI) / 12), Math.cos((i * Math.PI) / 12)] as [number, number])
    expect(tracedSection(round, 32)!.sharp.some(Boolean)).toBe(false)
    const body = fuselageFromTraces('b', { id: 't', name: 't', view: 'top', points: [[0, 0], [3, 0.9], [9, 0.9], [14, 0]], closed: true, mirror: true, role: 'body', visible: true }, null)!
    expect(body.symmetry_y).toBe(true)
    expect(Math.max(...body.stations.map((s) => s.superellipse!.width))).toBeCloseTo(1.8, 6)
    expect(body.stations[body.stations.length - 1].x).toBeCloseTo(14, 6)
  })
})
