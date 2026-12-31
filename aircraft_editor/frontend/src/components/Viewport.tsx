// 3D viewport: fast proxy meshes while editing, the exact B-Rep (GLB with resolved face
// tags) once the server has rebuilt, plus keep-in volumes, blueprints and edit handles.

import { GizmoHelper, GizmoViewport, Grid, OrbitControls, OrthographicCamera, TransformControls } from '@react-three/drei'
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { applyPoint, invertRigid, mul, transformMatrix, worldMatrix, ownTransform, type Mat4 } from '../geometry/profiles'
import { controlSurfaceOutlines, tessellateDuct, tessellateFuselage, tessellateLifting, type ProxyMesh } from '../geometry/proxyTessellator'
import type { AircraftDesignIR, AttachmentPartComponent, BlueprintReference, Component, KeepInVolume, ResolvedFace, Vec3 } from '../ir/types'
import { insertStationAt, paintAnchors, worldDeltaToParent } from '../state/edits'
import { allIds, findComponent, isFresh, postJson, useEditor, type ColorMode } from '../state/store'
import { newBlueprint, uid } from '../ir/types'
import { TraceLayer } from './TraceLayer'
import { FuselageHandles, WingHandles } from './Handles'

THREE.Object3D.DEFAULT_UP.set(0, 0, 1)

export const view: { camera: THREE.Camera | null; size: { width: number; height: number }; controls: { target: THREE.Vector3; update(): void } | null } = { camera: null, size: { width: 1, height: 1 }, controls: null }

const MIRROR_Y: Mat4 = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
export const toMatrix4 = (m: Mat4) => new THREE.Matrix4().set(...(m as [number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number]))

export const RCS_COLORS: Record<string, string> = { PEC: '#9aa7b8', RAM: '#3f6fd8', DIELECTRIC: '#35b58a', FSS_RADOME: '#e0b84c', ABSORBER_CAVITY: '#7a4fb5' }
export const AERO_COLORS: Record<string, string> = { wall: '#9aa7b8', engine_face: '#e2574c', nozzle_exit: '#f08a3c', symmetry: '#4cb7d9' }
const PALETTE = ['#8fa3bd', '#7fb3a6', '#b9a37f', '#a48fbd', '#bd8f9a', '#8fbd94', '#9fb0c9', '#c2b280']

export function componentColor(ir: AircraftDesignIR | null, id: string): string {
  const i = ir?.components.findIndex((c) => c.id === id) ?? -1
  return PALETTE[(i < 0 ? 0 : i) % PALETTE.length]
}

function faceColor(f: ResolvedFace, mode: ColorMode, ir: AircraftDesignIR | null): string {
  if (mode === 'rcs') return RCS_COLORS[f.rcs_material] ?? '#9aa7b8'
  if (mode === 'aero') return AERO_COLORS[f.aero_patch_type] ?? '#9aa7b8'
  if (mode === 'paint') return f.color ?? '#aab4c2'
  return f.color ?? componentColor(ir, f.component_id)
}

// ------------------------------------------------------------------------- proxy meshes

function useGeometry(mesh: ProxyMesh | null) {
  const geo = useMemo(() => {
    if (!mesh) return null
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3))
    g.setAttribute('normal', new THREE.BufferAttribute(mesh.normals, 3))
    g.setIndex(new THREE.BufferAttribute(mesh.indices, 1))
    return g
  }, [mesh])
  useEffect(() => () => geo?.dispose(), [geo])
  return geo
}

function proxyMesh(c: Component): ProxyMesh | null {
  if (c.kind === 'fuselage') return tessellateFuselage(c)
  if (c.kind === 'lifting_surface') return tessellateLifting(c)
  if (c.shape.primitive === 'duct') return tessellateDuct(c.shape)
  return null
}

function PrimitiveGeometry({ c }: { c: AttachmentPartComponent }) {
  const s = c.shape
  if (c.part_type === 'propulsion' && c.propulsion) {
    const lo = c.propulsion.bbox_min, hi = c.propulsion.bbox_max
    const r = 0.5 * Math.max(hi[1] - lo[1], hi[2] - lo[2])
    return (
      <mesh position={[0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[r, r, hi[0] - lo[0], 40]} />
        <meshStandardMaterial color="#b0875a" metalness={0.3} roughness={0.6} />
      </mesh>
    )
  }
  if (s.primitive === 'box')
    return (
      <mesh position={[s.length / 2, 0, 0]}>
        <boxGeometry args={[s.length, s.width, s.height]} />
        <meshStandardMaterial color="#a9b4c4" />
      </mesh>
    )
  if (s.primitive === 'cylinder')
    return (
      <mesh position={[s.length / 2, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[s.width / 2, s.width / 2, s.length, 32]} />
        <meshStandardMaterial color="#a9b4c4" />
      </mesh>
    )
  if (s.primitive === 'blade')
    return (
      <mesh position={[s.length / 2, 0, s.height / 2]}>
        <boxGeometry args={[s.length, s.width, s.height]} />
        <meshStandardMaterial color="#a9b4c4" />
      </mesh>
    )
  const r = s.length / 2, leg = Math.max(s.height - r, 0.05)
  return (
    <group>
      <mesh position={[0, 0, -leg / 2]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[Math.max(s.width / 6, 0.01), Math.max(s.width / 6, 0.01), leg, 16]} />
        <meshStandardMaterial color="#8e98a8" />
      </mesh>
      <mesh position={[0, 0, -leg]}>
        <cylinderGeometry args={[r, r, s.width, 28]} />
        <meshStandardMaterial color="#3a3f47" />
      </mesh>
    </group>
  )
}

function ProxyComponent({ c, ir, ghost }: { c: Component; ir: AircraftDesignIR; ghost: boolean }) {
  const mesh = useMemo(() => proxyMesh(c), [c])
  const geo = useGeometry(mesh)
  const select = useEditor((s) => s.select)
  const selected = useEditor((s) => s.selection.componentId === c.id)
  const world = useMemo(() => worldMatrix(ir.components, c), [ir.components, c])
  const mirrored = c.kind === 'lifting_surface' ? c.symmetry_y : c.kind === 'attachment' ? c.mirror_pair : false
  const outlines = useMemo(() => (c.kind === 'lifting_surface' ? controlSurfaceOutlines(c) : []), [c])
  const color = selected ? '#f2c14e' : componentColor(ir, c.id)
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    if (useEditor.getState().drag || useEditor.getState().tool === 'trace' || performance.now() < handleClock.until) return
    if (placeRing(e, c.id)) return
    e.stopPropagation()
    if (useEditor.getState().selection.componentId !== c.id) select({ componentId: c.id }, false)
  }
  const body = (
    <>
      {geo ? (
        <mesh geometry={geo} onClick={onClick} onPointerDown={(e) => startObjectDrag(e, { componentId: c.id })} onDoubleClick={(e) => openBodyMenu(e, c.id)}>
          <meshStandardMaterial color={color} metalness={0.15} roughness={0.55} transparent={ghost} opacity={ghost ? 0.25 : 1} depthWrite={!ghost} side={THREE.DoubleSide} />
        </mesh>
      ) : c.kind === 'attachment' ? (
        <group onClick={onClick} onPointerDown={(e) => startObjectDrag(e, { componentId: c.id })}>
          <PrimitiveGeometry c={c} />
        </group>
      ) : null}
      {outlines.map((pts, i) => (
        <Polyline key={i} points={pts} color="#1d2733" />
      ))}
    </>
  )
  return (
    <>
      <group matrixAutoUpdate={false} matrix={toMatrix4(world)}>
        {body}
      </group>
      {mirrored && (
        <group matrixAutoUpdate={false} matrix={toMatrix4(mul(MIRROR_Y, world))}>
          {body}
        </group>
      )}
    </>
  )
}

export function Polyline({ points, color, closed = false, width = 1 }: { points: Vec3[]; color: string; closed?: boolean; width?: number }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry()
    const arr = new Float32Array((points.length + (closed ? 1 : 0)) * 3)
    points.forEach((p, i) => arr.set(p, i * 3))
    if (closed && points.length) arr.set(points[0], points.length * 3)
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3))
    return g
  }, [points, closed])
  useEffect(() => () => geo.dispose(), [geo])
  const line = useMemo(() => new THREE.Line(), [])
  return (
    <primitive object={line} geometry={geo} renderOrder={5}>
      <lineBasicMaterial color={color} linewidth={width} depthTest={false} transparent />
    </primitive>
  )
}

// ---------------------------------------------------------------------------- B-Rep mesh

function parseGlb(buf: ArrayBuffer): THREE.BufferGeometry {
  const dv = new DataView(buf)
  const jsonLen = dv.getUint32(12, true)
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)))
  const bin = 20 + jsonLen + 8
  const acc = (i: number) => {
    const a = doc.accessors[i], v = doc.bufferViews[a.bufferView]
    return { a, start: bin + (v.byteOffset ?? 0) }
  }
  const prim = doc.meshes[0].primitives[0]
  const g = new THREE.BufferGeometry()
  const p = acc(prim.attributes.POSITION), n = acc(prim.attributes.NORMAL), f = acc(prim.attributes._FACE_INDEX), ix = acc(prim.indices)
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf.slice(p.start, p.start + p.a.count * 12)), 3))
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(buf.slice(n.start, n.start + n.a.count * 12)), 3))
  g.setAttribute('faceIndex', new THREE.BufferAttribute(new Float32Array(buf.slice(f.start, f.start + f.a.count * 4)), 1))
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf.slice(ix.start, ix.start + ix.a.count * 4)), 1))
  g.computeBoundingSphere()
  return g
}

function BrepMesh() {
  const glb = useEditor((s) => s.compiled.glb)
  const summary = useEditor((s) => s.compiled.summary)
  const colorMode = useEditor((s) => s.colorMode)
  const selectedFaces = useEditor((s) => s.selection.faces)
  const selectedComponent = useEditor((s) => s.selection.componentId)
  const ir = useEditor((s) => s.ir)
  const geo = useMemo(() => (glb ? parseGlb(glb) : null), [glb])
  const edges = useMemo(() => (geo ? new THREE.EdgesGeometry(geo, 28) : null), [geo])
  useEffect(() => () => { geo?.dispose(); edges?.dispose() }, [geo, edges])

  useEffect(() => {
    if (!geo || !summary) return
    const fid = geo.getAttribute('faceIndex') as THREE.BufferAttribute
    if (summary.faces.length === 0) return
    const colors = new Float32Array(fid.count * 3)
    const sel = new Set(selectedFaces)
    const table = summary.faces.map((f) => {
      const c = new THREE.Color(sel.has(f.face_index) ? '#ffd23f' : faceColor(f, colorMode, ir))
      if (!sel.has(f.face_index) && selectedComponent === f.component_id && colorMode === 'component') c.lerp(new THREE.Color('#f2c14e'), 0.45)
      return c
    })
    const fallback = new THREE.Color('#9aa7b8')
    for (let i = 0; i < fid.count; i++) {
      const c = table[fid.getX(i)] ?? fallback
      colors[3 * i] = c.r; colors[3 * i + 1] = c.g; colors[3 * i + 2] = c.b
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  }, [geo, summary, colorMode, selectedFaces, selectedComponent, ir])

  if (!geo) return null
  // the mesh carries the solver face index on every vertex, so a hit triangle names its face directly
  const pick = (e: ThreeEvent<MouseEvent>): ResolvedFace | null => {
    if (e.faceIndex == null || !geo.index) return null
    const fid = (geo.getAttribute('faceIndex') as THREE.BufferAttribute).getX(geo.index.getX(3 * e.faceIndex))
    return useEditor.getState().compiled.summary?.faces[fid] ?? null
  }
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    const st = useEditor.getState()
    // a sculpt handle under the cursor (often inside the body) owns this click
    if (st.drag || st.tool === 'trace' || st.calibrating || st.cropping || performance.now() < handleClock.until || e.intersections.some((i) => i.object.userData.handle)) return
    const f = pick(e)
    if (!f) return
    if (placeRing(e, f.component_id)) return
    e.stopPropagation()
    if (st.tool === 'paint') {
      if (st.paint.lasso || e.shiftKey) {
        const cur = st.selection.faces
        st.select({ faces: cur.includes(f.face_index) ? cur.filter((i) => i !== f.face_index) : [...cur, f.face_index], componentId: f.component_id })
      } else {
        const p: Vec3 = [e.point.x, e.point.y, e.point.z]
        const mirror = st.paint.mirror && f.side !== 'center'
        st.mutate(`Paint face ${f.face_index}`, (d) => paintAnchors(d, [p], st.paint.rcs, st.paint.aero, st.paint.color, mirror))
        st.select({ faces: [f.face_index], componentId: f.component_id })
      }
      return
    }
    // while sculpting, a stray click on the body being edited must not drop its selected ring
    if (st.tool !== 'object' && st.selection.componentId === f.component_id) return
    st.select({ componentId: f.component_id, faces: [f.face_index] })
  }
  return (
    <group>
      <mesh
        geometry={geo}
        onClick={onClick}
        onPointerDown={(e) => { const f = pick(e); if (f) startObjectDrag(e, { componentId: f.component_id }) }}
        onDoubleClick={(e) => { const f = pick(e); if (f) openBodyMenu(e, f.component_id) }}
        onPointerMove={(e) => {
          const f = pick(e)
          hover.set(f ? f.face_index : null)
        }}
        onPointerOut={() => hover.set(null)}
      >
        <meshStandardMaterial vertexColors metalness={0.2} roughness={0.5} side={THREE.DoubleSide} polygonOffset polygonOffsetFactor={1} polygonOffsetUnits={1} />
      </mesh>
      {edges && (
        <lineSegments geometry={edges}>
          <lineBasicMaterial color="#1b2430" transparent opacity={0.55} />
        </lineSegments>
      )}
    </group>
  )
}

/** Double-click on a fuselage skin: open the ring menu for the body. */
function openBodyMenu(e: ThreeEvent<MouseEvent>, componentId: string) {
  const st = useEditor.getState()
  const c = findComponent(st.ir, componentId)
  if (!c || c.kind !== 'fuselage' || st.drag || st.addingRing || st.tool === 'trace') return
  e.stopPropagation()
  st.select({ componentId })
  st.set('ringMenu', { componentId, stationId: null, x: e.nativeEvent.clientX, y: e.nativeEvent.clientY })
}

/** While "Add vertex" is armed: a click on the body places a new ring at that station. */
function placeRing(e: ThreeEvent<MouseEvent>, componentId: string): boolean {
  const st = useEditor.getState()
  if (!st.addingRing) return false
  e.stopPropagation()
  const c = findComponent(st.ir, st.addingRing)
  if (!c || c.kind !== 'fuselage' || componentId !== c.id || !st.ir) return true
  const local = applyPoint(invertRigid(worldMatrix(st.ir.components, c)), [e.point.x, e.point.y, e.point.z])
  let id: string | null = null
  st.mutate('Add ring of vertices', (ir) => {
    const d = ir.components.find((k) => k.id === c.id)
    if (d && d.kind === 'fuselage') id = insertStationAt(d, local[0])
  })
  if (!id) {
    useEditor.setState({ statusText: 'Click between the first and last ring, away from an existing ring' })
    return true
  }
  if (!e.shiftKey) st.set('addingRing', null)
  if (st.tool !== 'vertex' && st.tool !== 'station') st.set('tool', 'vertex')
  st.select({ componentId: c.id, stationId: id })
  return true
}

/** Set by the sculpt handles: face clicks are ignored until this time (ms). */
export const handleClock = { until: 0 }

/**
 * Object tool: press on a body, a keep-in volume or the selected blueprint and drag to move it.
 * The motion stays in the plane facing the camera, so in the flat Top / Side / Front views it is
 * exactly along two axes. Listens on the window, because the pressed mesh is rebuilt while it moves.
 */
export function startObjectDrag(e: ThreeEvent<PointerEvent>, target: { componentId?: string; keepInId?: string; blueprintId?: string }) {
  const st = useEditor.getState()
  if (st.tool !== 'object' || e.button !== 0 || st.drag || st.calibrating || st.cropping || st.addingRing || !st.ir) return
  if (e.intersections.some((i) => i.object.userData.handle)) return
  // a selected blueprint owns the press, also where a body lies in front of it: otherwise the
  // body would be moved instead and the drawing would lose its selection
  const held = st.ir.blueprints.find((k) => k.id === st.selection.blueprintId && k.visible) ?? null
  if (held) target = { blueprintId: held.id }
  const comp = target.componentId ? findComponent(st.ir, target.componentId) : null
  const keep = st.ir.keep_ins.find((k) => k.id === target.keepInId) ?? null
  const bp = st.ir.blueprints.find((k) => k.id === target.blueprintId) ?? null
  if (!comp && !keep && !bp) return
  e.stopPropagation()
  if (comp && st.selection.componentId !== comp.id) st.select({ componentId: comp.id })
  if (keep && st.selection.keepInId !== keep.id) st.select({ keepInId: keep.id })
  const camera = e.camera
  const canvas = e.nativeEvent.target as HTMLElement
  // flat views: the view plane (two exact axes). 3D view: slide level, along X and Y, with height
  // kept, unless the camera looks nearly level, where that plane would run away from the cursor
  const dir = camera.getWorldDirection(new THREE.Vector3())
  const level = !(camera as THREE.OrthographicCamera).isOrthographicCamera && Math.abs(e.ray.direction.z) > 0.3
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(level ? new THREE.Vector3(0, 0, 1) : dir, e.point)
  const p0 = e.point.clone()
  const t0: Vec3 = [...(bp ? bp.offset : keep ? keep.transform.translation : ownTransform(comp!).translation)] as Vec3
  const x0 = e.nativeEvent.clientX, y0 = e.nativeEvent.clientY
  const ray = new THREE.Raycaster()
  let moved = false
  st.beginDrag(bp ? 'Move blueprint' : keep ? `Move ${keep.name}` : `Move ${comp!.name}`)
  const move = (ev: PointerEvent) => {
    if (!moved && Math.hypot(ev.clientX - x0, ev.clientY - y0) < 4) return
    moved = true
    const r = canvas.getBoundingClientRect()
    ray.setFromCamera(new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, 1 - ((ev.clientY - r.top) / r.height) * 2), camera)
    const hit = ray.ray.intersectPlane(plane, new THREE.Vector3())
    if (!hit) return
    const d: Vec3 = [hit.x - p0.x, hit.y - p0.y, hit.z - p0.z]
    useEditor.getState().dragMutate((draft) => {
      if (bp) {
        const k = draft.blueprints.find((x) => x.id === bp.id)
        if (k) k.offset = [t0[0] + d[0], t0[1] + d[1], t0[2] + d[2]]
      } else if (keep) {
        const k = draft.keep_ins.find((x) => x.id === keep.id)
        if (k) k.transform.translation = [t0[0] + d[0], t0[1] + d[1], t0[2] + d[2]]
      } else {
        const c = draft.components.find((x) => x.id === comp!.id)
        if (!c) return
        const l = worldDeltaToParent(draft, c, d)
        ownTransform(c).translation = [t0[0] + l[0], t0[1] + l[1], t0[2] + l[2]]
      }
    })
  }
  const up = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    window.removeEventListener('pointercancel', up)
    if (moved) handleClock.until = performance.now() + 120
    useEditor.getState().endDrag()
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  window.addEventListener('pointercancel', up)
}

// hovered face lives outside the main store so moving the mouse re-renders only the read-out
type Listener = (v: number | null) => void
export const hover = {
  value: null as number | null,
  listeners: new Set<Listener>(),
  set(v: number | null) {
    if (v === this.value) return
    this.value = v
    this.listeners.forEach((l) => l(v))
  },
}

export function useHoveredFace(): number | null {
  const [v, setV] = useState<number | null>(hover.value)
  useEffect(() => {
    hover.listeners.add(setV)
    return () => void hover.listeners.delete(setV)
  }, [])
  return v
}

// ----------------------------------------------------------------------------- keep-ins

const KEEP_COLORS: Record<string, string> = { ok: '#3fbf7f', protrudes: '#ff4d4f', outside: '#ff4d4f', clearance: '#f0a13c', overlaps: '#f0a13c', error: '#b0b0b0' }

function KeepIn({ k }: { k: KeepInVolume }) {
  const status = useEditor((s) => s.compiled.summary?.keep_ins.find((r) => r.id === k.id)?.status)
  const selected = useEditor((s) => s.selection.keepInId === k.id)
  const select = useEditor((s) => s.select)
  const m = useMemo(() => toMatrix4(transformMatrix(k.transform)), [k.transform])
  const color = selected ? '#f2c14e' : KEEP_COLORS[status ?? 'ok'] ?? '#3fbf7f'
  const mat = <meshBasicMaterial color={color} transparent opacity={selected ? 0.45 : 0.28} depthTest={!k.xray} depthWrite={false} />
  const click = (e: ThreeEvent<MouseEvent>) => {
    if (useEditor.getState().tool !== 'object') return
    e.stopPropagation()
    select({ keepInId: k.id })
  }
  return (
    <group matrixAutoUpdate={false} matrix={m} renderOrder={k.xray ? 8 : 1}>
      {k.shape === 'cylinder' ? (
        <mesh rotation={[0, 0, -Math.PI / 2]} onClick={click} onPointerDown={(e) => startObjectDrag(e, { keepInId: k.id })} renderOrder={k.xray ? 8 : 1}>
          <cylinderGeometry args={[k.radius, k.radius, k.length, 32]} />
          {mat}
        </mesh>
      ) : (
        <mesh onClick={click} onPointerDown={(e) => startObjectDrag(e, { keepInId: k.id })} renderOrder={k.xray ? 8 : 1}>
          <boxGeometry args={k.shape === 'box' ? k.size : [0.3, 0.3, 0.3]} />
          {mat}
        </mesh>
      )}
    </group>
  )
}

function CollisionRegions() {
  const meshes = useEditor((s) => s.compiled.summary?.keep_in_meshes)
  const fresh = useEditor(isFresh)
  const geos = useMemo(
    () =>
      (meshes ?? [])
        .filter((m) => m.kind === 'collision')
        .map((m) => {
          const g = new THREE.BufferGeometry()
          g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(m.positions), 3))
          g.setIndex(m.indices)
          g.computeVertexNormals()
          return g
        }),
    [meshes],
  )
  useEffect(() => () => geos.forEach((g) => g.dispose()), [geos])
  if (!fresh) return null
  return (
    <>
      {geos.map((g, i) => (
        <mesh key={i} geometry={g} renderOrder={9}>
          <meshBasicMaterial color="#ff2d2d" transparent opacity={0.8} depthTest={false} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </>
  )
}

// --------------------------------------------------------------------------- blueprints

const BLUEPRINT_BASIS: Record<BlueprintReference['view'], THREE.Matrix4> = {
  top: new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)),
  side: new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -1, 0)),
  front: new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)),
}

/** Image plane to world: view basis, the in-plane turn, then the centre offset. */
export function blueprintMatrix(b: BlueprintReference): THREE.Matrix4 {
  return BLUEPRINT_BASIS[b.view]
    .clone()
    .multiply(new THREE.Matrix4().makeRotationZ(((b.rotation_deg ?? 0) * Math.PI) / 180))
    .multiply(new THREE.Matrix4().makeScale(b.flip_h ? -1 : 1, b.flip_v ? -1 : 1, 1))
    .setPosition(...b.offset)
}

/**
 * Orient, scale and place a blueprint from two points clicked on it, nose first, then tail.
 * The nose-to-tail line is turned onto +X (top and side views), its length becomes `real` metres,
 * and the nose lands on x = 0 (and on the centre line y = 0 in a top view). In a front view there
 * is no X axis in the picture, so only the scale is set.
 */
export function alignNoseTail(b: BlueprintReference, nose: Vec3, tail: Vec3, real: number) {
  const inv = blueprintMatrix(b).invert()
  // points in image-plane units (pixels from the image centre, y up), before flip and turn
  const [u0, u1] = [nose, tail].map((p) => new THREE.Vector3(...p).applyMatrix4(inv).divideScalar(b.meters_per_pixel))
  const len = u0.distanceTo(u1)
  if (!(len > 1e-6) || !(real > 0)) return
  b.meters_per_pixel = real / len
  if (b.view === 'front') return
  const fx = b.flip_h ? -1 : 1, fy = b.flip_v ? -1 : 1
  const d = new THREE.Vector2((u1.x - u0.x) * fx, (u1.y - u0.y) * fy)
  // world +X is the plane's own +x in the top and side bases
  b.rotation_deg = +(((-Math.atan2(d.y, d.x) * 180) / Math.PI + 360) % 360).toFixed(3)
  const w = u0.clone().multiplyScalar(b.meters_per_pixel).applyMatrix4(blueprintMatrix({ ...b, offset: [0, 0, 0] }))
  // the nose tip is the shared datum of all views: the model origin
  b.offset = b.view === 'top' ? [-w.x, -w.y, b.offset[2]] : [-w.x, b.offset[1], -w.z]
}

/**
 * Front view: level, scale and centre the drawing from its two wingtips. The tip-to-tip line is
 * turned onto the Y axis, its length becomes `real` metres and its middle lands on y = 0.
 * Height is left alone; the datum click sets it.
 */
export function alignWingtips(b: BlueprintReference, a: Vec3, c: Vec3, real: number) {
  const inv = blueprintMatrix(b).invert()
  let [u0, u1] = [a, c].map((p) => new THREE.Vector3(...p).applyMatrix4(inv).divideScalar(b.meters_per_pixel))
  const len = u0.distanceTo(u1)
  if (!(len > 1e-6) || !(real > 0)) return
  const fx = b.flip_h ? -1 : 1, fy = b.flip_v ? -1 : 1
  // order the tips left to right as drawn now, so the picture is levelled, not turned over
  const rot0 = ((b.rotation_deg ?? 0) * Math.PI) / 180
  const along = (u: THREE.Vector3) => u.x * fx * Math.cos(rot0) - u.y * fy * Math.sin(rot0)
  if (along(u0) > along(u1)) [u0, u1] = [u1, u0]
  const mid0 = new THREE.Vector3(...a).add(new THREE.Vector3(...c)).multiplyScalar(0.5)
  b.meters_per_pixel = real / len
  b.rotation_deg = +(((-Math.atan2((u1.y - u0.y) * fy, (u1.x - u0.x) * fx) * 180) / Math.PI + 360) % 360).toFixed(3)
  const w = u0.clone().add(u1).multiplyScalar(0.5 * b.meters_per_pixel).applyMatrix4(blueprintMatrix({ ...b, offset: [0, 0, 0] }))
  b.offset = b.view === 'front' ? [b.offset[0], -w.y, mid0.z - w.z] : [mid0.x - w.x, -w.y, b.offset[2]]
}

/** Move the drawing so the clicked point (the nose tip) sits on the model origin in this view. */
export function setDatum(b: BlueprintReference, p: Vec3) {
  const o: Vec3 = [...b.offset]
  if (b.view !== 'front') o[0] -= p[0]
  if (b.view !== 'side') o[1] -= p[1]
  if (b.view !== 'top') o[2] -= p[2]
  b.offset = o
}

/**
 * Scale a blueprint from a real dimension (the scale_views.py method): `px` pixels of the drawing
 * are `metres` long. Then put the drawing on the axes: its forward end at x = 0 in top and side
 * views, and centred on the centre line (y = 0) in top and front views.
 */
export function scaleBlueprintFromSize(b: BlueprintReference, px: number, metres: number, align: boolean) {
  b.meters_per_pixel = metres / px
  const box = b.measured_box
  if (!align || !box) return
  const [W, H] = b.image_size
  const m = blueprintMatrix({ ...b, offset: [0, 0, 0] })
  const corners = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]].map(([x, y]) => new THREE.Vector3((x - W / 2) * b.meters_per_pixel, (H / 2 - y) * b.meters_per_pixel, 0).applyMatrix4(m))
  const lo = corners.reduce((a, c) => a.clone().min(c)), hi = corners.reduce((a, c) => a.clone().max(c))
  const o: Vec3 = [...b.offset]
  if (b.view !== 'front') o[0] = -lo.x
  if (b.view !== 'side') o[1] = -(lo.y + hi.y) / 2
  b.offset = o
}

/** Cut the boxed part of a sheet into its own blueprint, already assigned to a view. */
async function cutOutView(src: BlueprintReference, view: BlueprintReference['view'], a: [number, number], c: [number, number]) {
  const st = useEditor.getState()
  st.set('cropping', null)
  try {
    const r = await postJson<{ image_url: string; image_size: [number, number] }>('/blueprint/crop', { image_url: src.image_url, box: [Math.min(a[0], c[0]), Math.min(a[1], c[1]), Math.max(a[0], c[0]), Math.max(a[1], c[1])] })
    let id = ''
    useEditor.getState().mutate(`Cut out ${view} view`, (d) => {
      const nb = newBlueprint(uid(`${view}_view`, allIds(d)), view, r.image_url, r.image_size)
      nb.meters_per_pixel = src.meters_per_pixel
      nb.opacity = src.opacity
      d.blueprints.push(nb)
      id = nb.id
    })
    useEditor.getState().select({ blueprintId: id })
  } catch (e) {
    useEditor.setState({ lastAction: `Cut out view failed: ${(e as Error).message}` })
  }
}

function Blueprint({ b }: { b: BlueprintReference }) {
  const [tex, setTex] = useState<THREE.Texture | null>(null)
  const calibrating = useEditor((s) => s.calibrating?.blueprintId === b.id)
  const flat = useEditor((s) => s.viewKind === b.view)
  useEffect(() => {
    if (!b.image_url) return
    let alive = true
    new THREE.TextureLoader().load(b.image_url, (t) => {
      t.colorSpace = THREE.SRGBColorSpace
      if (alive) setTex(t)
    })
    return () => {
      alive = false
    }
  }, [b.image_url])
  const matrix = useMemo(() => blueprintMatrix(b), [b.view, b.offset, b.rotation_deg])
  const w = b.image_size[0] * b.meters_per_pixel, h = b.image_size[1] * b.meters_per_pixel
  const cropping = useEditor((s) => (s.cropping?.blueprintId === b.id ? s.cropping : null))
  // with the Object tool, the selected drawing can be dragged directly
  const movable = useEditor((s) => s.tool === 'object' && s.selection.blueprintId === b.id)
  const [hoverPx, setHoverPx] = useState<[number, number] | null>(null)
  /** world point on the sheet to image pixels */
  const toPx = (pt: THREE.Vector3): [number, number] => {
    const l = pt.clone().applyMatrix4(blueprintMatrix(b).invert())
    return [Math.round(l.x / b.meters_per_pixel + b.image_size[0] / 2), Math.round(b.image_size[1] / 2 - l.y / b.meters_per_pixel)]
  }
  const pxToLocal = ([x, y]: [number, number]): Vec3 => [(x - b.image_size[0] / 2) * b.meters_per_pixel, (b.image_size[1] / 2 - y) * b.meters_per_pixel, 0]
  const click = (e: ThreeEvent<MouseEvent>) => {
    const st = useEditor.getState()
    if (st.cropping?.blueprintId === b.id) {
      e.stopPropagation()
      const p = toPx(e.point)
      if (!st.cropping.corner) st.set('cropping', { ...st.cropping, corner: p })
      else void cutOutView(b, st.cropping.view, st.cropping.corner, p)
      return
    }
    if (!st.calibrating || st.calibrating.blueprintId !== b.id) return
    e.stopPropagation()
    const pts = [...st.calibrating.points, [e.point.x, e.point.y, e.point.z] as Vec3]
    // the second point completes the ruler; the inspector then asks for the real distance
    if (st.calibrating.datum) {
      st.set('calibrating', null)
      st.mutate('Set blueprint datum', (d) => { const t = d.blueprints.find((k) => k.id === b.id); if (t) setDatum(t, pts[0]) })
      return
    }
    if (st.calibrating.points.length < 2) st.set('calibrating', { ...st.calibrating, points: pts })
    // nose-to-tail alignment needs no further step: the second click applies it
    if (pts.length === 2 && st.calibrating.noseTail) calibrateBlueprint(st.calibrating.noseTail, true)
    if (pts.length === 2 && st.calibrating.span) {
      const span = st.calibrating.span
      st.set('calibrating', null)
      st.mutate('Align blueprint to wingtips', (d) => { const t = d.blueprints.find((k) => k.id === b.id); if (t) { alignWingtips(t, pts[0], pts[1], span); t.real_dimension = 'span'; t.real_length_m = span } })
    }
  }
  const cropBox = cropping?.corner && hoverPx ? [cropping.corner, [hoverPx[0], cropping.corner[1]], hoverPx, [cropping.corner[0], hoverPx[1]]] as [number, number][] : null
  if (!b.visible) return null
  return (
    <mesh matrixAutoUpdate={false} matrix={matrix} onClick={click} onPointerDown={(e) => !calibrating && !cropping && startObjectDrag(e, { blueprintId: b.id })} onPointerMove={cropping ? (e) => setHoverPx(toPx(e.point)) : undefined} raycast={calibrating || cropping || movable ? THREE.Mesh.prototype.raycast : () => null} renderOrder={flat ? 3 : -1}>
      <planeGeometry args={[w, h]} />
      {/* in the matching flat view the drawing is laid over the model, so its outline can be traced */}
      <meshBasicMaterial key={flat ? 'over' : 'in'} map={tex} color={tex ? '#ffffff' : '#5b6b80'} transparent opacity={b.opacity} side={THREE.DoubleSide} depthWrite={false} depthTest={!flat} />
      {cropBox && <Polyline closed color="#22d3ee" points={cropBox.map(pxToLocal)} />}
      {/* red box: what was measured as the drawing's extent; it should hug the drawing */}
      {b.measured_box && (
        <Polyline
          closed
          color="#ff3b3b"
          points={[[b.measured_box[0], b.measured_box[1]], [b.measured_box[2] + 1, b.measured_box[1]], [b.measured_box[2] + 1, b.measured_box[3] + 1], [b.measured_box[0], b.measured_box[3] + 1]].map(([x, y]) => [(x - b.image_size[0] / 2) * b.meters_per_pixel, (b.image_size[1] / 2 - y) * b.meters_per_pixel, 0] as Vec3)}
        />
      )}
    </mesh>
  )
}

/** Finish the 2-point ruler: rescale the blueprint so the two picked points are `real` metres apart. */
export function calibrateBlueprint(real: number, noseTail = false) {
  const st = useEditor.getState()
  const cal = st.calibrating
  const b = st.ir?.blueprints.find((k) => k.id === cal?.blueprintId)
  if (!cal || !b || cal.points.length < 2) return
  const pts = cal.points
  const measured = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2])
  st.set('calibrating', null)
  if (!(real > 0) || !(measured > 1e-6)) return
  const inv = blueprintMatrix(b).invert()
  const px = pts.map((p) => {
    const l = new THREE.Vector3(...p).applyMatrix4(inv)
    return [l.x / b.meters_per_pixel + b.image_size[0] / 2, b.image_size[1] / 2 - l.y / b.meters_per_pixel] as [number, number]
  })
  st.mutate('Calibrate blueprint', (d) => {
    const t = d.blueprints.find((k) => k.id === b.id)
    if (!t) return
    if (noseTail) alignNoseTail(t, pts[0], pts[1], real)
    else t.meters_per_pixel = (t.meters_per_pixel * real) / measured
    t.calibration_px = [px[0], px[1]]
    t.calibration_length_m = real
  })
}

function CalibrationMarks() {
  const cal = useEditor((s) => s.calibrating)
  if (!cal) return null
  return (
    <>
      {cal.points.map((p, i) => (
        <mesh key={i} position={p} renderOrder={10}>
          <sphereGeometry args={[0.12, 12, 12]} />
          <meshBasicMaterial color="#ff3b7f" depthTest={false} />
        </mesh>
      ))}
    </>
  )
}

// ------------------------------------------------------------------- object-mode gizmo

function MoveGizmo() {
  const ir = useEditor((s) => s.ir)
  const tool = useEditor((s) => s.tool)
  const sel = useEditor((s) => s.selection)
  const ref = useRef<THREE.Group>(null!)
  const start = useRef<{ obj: THREE.Vector3; t: Vec3 } | null>(null)
  const comp = findComponent(ir, sel.componentId)
  const keep = ir?.keep_ins.find((k) => k.id === sel.keepInId) ?? null
  const bp = ir?.blueprints.find((k) => k.id === sel.blueprintId) ?? null
  const origin: Vec3 | null = useMemo(() => {
    if (!ir) return null
    if (bp) return bp.offset
    if (keep) return keep.transform.translation
    if (comp) return applyPoint(worldMatrix(ir.components, comp), [0, 0, 0])
    return null
  }, [ir, comp, keep, bp])
  if (tool !== 'object' || !origin || !ir) return null
  return (
    <TransformControls
      mode="translate"
      size={1.1}
      position={origin}
      onMouseDown={() => {
        const st = useEditor.getState()
        st.beginDrag(bp ? 'Move blueprint' : keep ? `Move ${keep.name}` : `Move ${comp?.name}`)
        const t = bp ? bp.offset : keep ? keep.transform.translation : ownTransform(comp!).translation
        start.current = { obj: new THREE.Vector3(...origin), t: [...t] as Vec3 }
      }}
      onMouseUp={() => {
        start.current = null
        useEditor.getState().endDrag()
      }}
      onObjectChange={() => {
        const s0 = start.current
        const obj = ref.current?.parent
        if (!s0 || !obj) return
        const d: Vec3 = [obj.position.x - s0.obj.x, obj.position.y - s0.obj.y, obj.position.z - s0.obj.z]
        useEditor.getState().dragMutate((draft) => {
          if (bp) {
            const k = draft.blueprints.find((x) => x.id === bp.id)
            if (k) k.offset = [s0.t[0] + d[0], s0.t[1] + d[1], s0.t[2] + d[2]]
            return
          }
          if (keep) {
            const k = draft.keep_ins.find((x) => x.id === keep.id)
            if (k) k.transform.translation = [s0.t[0] + d[0], s0.t[1] + d[1], s0.t[2] + d[2]]
            return
          }
          const c = draft.components.find((x) => x.id === comp!.id)
          if (!c) return
          const l = worldDeltaToParent(draft, c, d)
          ownTransform(c).translation = [s0.t[0] + l[0], s0.t[1] + l[1], s0.t[2] + l[2]]
        })
      }}
    >
      <group ref={ref} />
    </TransformControls>
  )
}

// --------------------------------------------------------------------------------- scene

function Bridge() {
  const { camera, size, controls } = useThree()
  useEffect(() => {
    view.camera = camera
    view.size = size
    view.controls = controls as unknown as typeof view.controls
  }, [camera, size, controls])
  return null
}

function Scene() {
  const ir = useEditor((s) => s.ir)
  const fresh = useEditor(isFresh)
  const viewMode = useEditor((s) => s.viewMode)
  const tool = useEditor((s) => s.tool)
  const hasGlb = useEditor((s) => s.compiled.glb !== null)
  const sel = useEditor((s) => s.selection)
  if (!ir) return null
  const hasBodies = useEditor((s) => (s.ir?.components.length ?? 0) > 0)
  const showBrep = hasBodies && (viewMode === 'brep' ? hasGlb : viewMode === 'auto' ? fresh : false)
  const selected = findComponent(ir, sel.componentId)
  const editing = tool === 'station' || tool === 'vertex' || tool === 'crease'
  return (
    <>
      {showBrep && <BrepMesh />}
      {!showBrep && ir.components.filter((c) => c.visible).map((c) => <ProxyComponent key={c.id} c={c} ir={ir} ghost={false} />)}
      {ir.keep_ins.filter((k) => k.visible).map((k) => <KeepIn key={k.id} k={k} />)}
      <CollisionRegions />
      {ir.blueprints.map((b) => <Blueprint key={b.id} b={b} />)}
      <CalibrationMarks />
      {editing && selected?.kind === 'fuselage' && selected.visible && <FuselageHandles comp={selected} />}
      {editing && selected?.kind === 'lifting_surface' && selected.visible && <WingHandles comp={selected} />}
      <TraceLayer />
      <MoveGizmo />
    </>
  )
}

export function setView(kind: 'iso' | 'top' | 'side' | 'front') {
  const st = useEditor.getState()
  useEditor.setState({ viewKind: kind, viewTick: st.viewTick + 1 })
}

const VIEW_DIR: Record<string, Vec3> = { iso: [-0.6, -0.65, 0.45], top: [0, 0, 1], side: [0, -1, 0], front: [-1, 0, 0] }

/** Applies the chosen view once the matching camera is live. Top, Side and Front are true orthographic. */
function ViewApplier() {
  const kind = useEditor((s) => s.viewKind)
  const tick = useEditor((s) => s.viewTick)
  const { camera, controls, size } = useThree()
  const span = useRef(14) // metres visible vertically, carried between cameras
  useEffect(() => {
    const ctl = controls as unknown as { target: THREE.Vector3; update(): void } | null
    if (!ctl || tick === 0) return
    const t = ctl.target
    const ortho = (camera as THREE.OrthographicCamera).isOrthographicCamera
    if (ortho !== (kind !== 'iso')) return // the other camera is still mounting
    const dir = new THREE.Vector3(...VIEW_DIR[kind]).normalize()
    camera.up.set(0, kind === 'top' ? 1 : 0, kind === 'top' ? 0 : 1)
    if (ortho) {
      const o = camera as THREE.OrthographicCamera
      o.position.copy(t).addScaledVector(dir, 400)
      o.zoom = size.height / span.current
      o.updateProjectionMatrix()
    } else {
      const d = span.current / (2 * Math.tan((20 * Math.PI) / 180))
      camera.position.copy(t).addScaledVector(dir, Math.max(d, 4))
    }
    camera.lookAt(t)
    ctl.update()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, tick, camera, controls])
  useFrame(() => {
    const ctl = controls as unknown as { target: THREE.Vector3 } | null
    if (!ctl) return
    const o = camera as THREE.OrthographicCamera
    span.current = o.isOrthographicCamera ? size.height / o.zoom : 2 * camera.position.distanceTo(ctl.target) * Math.tan((20 * Math.PI) / 180)
  })
  return null
}

export function Viewport() {
  const dragging = useEditor((s) => s.drag !== null)
  const lasso = useEditor((s) => s.tool === 'paint' && s.paint.lasso)
  const flat = useEditor((s) => s.viewKind !== 'iso')
  const adding = useEditor((s) => s.addingRing !== null)
  const L = THREE.MOUSE
  return (
    <Canvas onContextMenu={(e) => e.preventDefault()} style={{ cursor: adding ? 'crosshair' : undefined }} camera={{ position: [-6, -13, 7], fov: 40, near: 0.05, far: 2000, up: [0, 0, 1] }} gl={{ antialias: true, preserveDrawingBuffer: true }} dpr={[1, 2]} onPointerMissed={() => !useEditor.getState().drag && useEditor.getState().tool === 'object' && useEditor.getState().select({})}>
      <color attach="background" args={['#10161f']} />
      <hemisphereLight args={['#dfe8f5', '#28303c', 0.9]} />
      <directionalLight position={[-8, -10, 14]} intensity={1.6} />
      <directionalLight position={[10, 6, -4]} intensity={0.5} />
      <Grid args={[80, 80]} rotation={[Math.PI / 2, 0, 0]} position={[7, 0, -2]} cellSize={1} sectionSize={5} cellColor="#263242" sectionColor="#34465c" fadeDistance={70} infiniteGrid />
      <Scene />
      {flat && <OrthographicCamera makeDefault position={[7, 0, 400]} zoom={50} near={0.1} far={2000} />}
      {/* fixed views do not rotate: left and right drag pan, the wheel zooms */}
      <OrbitControls makeDefault enabled={!dragging} target={[7, 0, 0]} enableDamping={false} enableRotate={!flat} mouseButtons={lasso ? { LEFT: -1 as THREE.MOUSE, MIDDLE: flat ? L.PAN : L.ROTATE, RIGHT: L.PAN } : { LEFT: flat ? L.PAN : L.ROTATE, MIDDLE: L.DOLLY, RIGHT: L.PAN }} />
      <ViewApplier />
      <GizmoHelper alignment="top-right" margin={[64, 64]}>
        <GizmoViewport axisColors={['#e2574c', '#4caf6e', '#4c8fe2']} labelColor="#10161f" />
      </GizmoHelper>
      <Bridge />
    </Canvas>
  )
}
