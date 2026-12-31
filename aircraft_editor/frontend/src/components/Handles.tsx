// Direct-manipulation handles: fuselage station rings, loop vertices, chine creases and
// wing planform nodes. A drag calls the same edit operations the CAD tables use, on every
// pointer-move; the proxy tessellator redraws the component in the same frame.

import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useMemo, useRef, type ReactNode } from 'react'
import * as THREE from 'three'
import { stationLoop, transformMatrix, wingLayout, type Loop } from '../geometry/profiles'
import type { FuselageComponent, LiftingSurfaceComponent, Vec3 } from '../ir/types'
import { fuselageOf, liftingOf, moveStationX, movePlanformLE, movePlanformTE, moveVertex, moveVertexGroup, setCrease, setStationEdge, stretchFuselage } from '../state/edits'
import { useEditor } from '../state/store'
import { Polyline, toMatrix4, handleClock } from './Viewport'

interface DragSpec {
  label: string
  /** drag plane in the component frame */
  plane: (e: ThreeEvent<PointerEvent>, toLocal: THREE.Matrix4) => THREE.Plane
  move: (local: THREE.Vector3, e: ThreeEvent<PointerEvent>) => void
  click?: (e: ThreeEvent<PointerEvent>) => void
}

// the ring menu opens after the cursor rests on a point, and closes a moment after it leaves
let menuTimer: ReturnType<typeof setTimeout> | null = null
export function scheduleRingMenu(next: { componentId: string; stationId: string | null; x: number; y: number } | null, delay: number) {
  if (menuTimer) clearTimeout(menuTimer)
  menuTimer = setTimeout(() => {
    const s = useEditor.getState()
    if (next && s.drag) return
    if (next || s.ringMenu) s.set('ringMenu', next)
  }, delay)
}

function Handle({ position, color, world, drag, size = 1, shape = 'sphere', title, menu }: { position: Vec3; color: string; world: THREE.Matrix4; drag: DragSpec; size?: number; shape?: 'sphere' | 'box' | 'diamond'; title?: string; menu?: { componentId: string; stationId: string } }) {
  const openMenu = (e: ThreeEvent<MouseEvent>, delay: number) => menu && scheduleRingMenu({ ...menu, x: e.nativeEvent.clientX, y: e.nativeEvent.clientY }, delay)
  const ref = useRef<THREE.Mesh>(null!)
  const state = useRef<{ plane: THREE.Plane; inv: THREE.Matrix4; moved: boolean } | null>(null)
  const tmp = useMemo(() => new THREE.Vector3(), [])
  useFrame(({ camera }) => {
    if (!ref.current) return
    // constant size on screen: about 12 px, in a perspective and in an orthographic view
    const ortho = (camera as THREE.OrthographicCamera).isOrthographicCamera
    ref.current.getWorldPosition(tmp)
    const s = ortho ? (12 / (camera as THREE.OrthographicCamera).zoom) * size : Math.max(camera.position.distanceTo(tmp) * 0.011 * size, 0.004)
    ref.current.scale.setScalar(s)
  })
  const down = (e: ThreeEvent<PointerEvent>) => {
    if (e.button !== 0) return
    e.stopPropagation()
    ;(e.target as Element).setPointerCapture(e.pointerId)
    const inv = world.clone().invert()
    let plane = drag.plane(e, inv).applyMatrix4(world)
    // A drag plane seen nearly edge-on turns a few pixels into metres (the ray hit runs away along
    // the plane). Then drag on a camera-facing plane through the handle instead; the move callbacks
    // only read the in-plane coordinates, which amounts to projecting the motion onto the real plane.
    if (Math.abs(plane.normal.dot(e.ray.direction)) < 0.55) {
      const at = ref.current.getWorldPosition(new THREE.Vector3())
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(e.camera.getWorldDirection(new THREE.Vector3()), at)
    }
    state.current = { plane, inv, moved: false }
    scheduleRingMenu(null, 0)
    useEditor.getState().beginDrag(drag.label)
  }
  const move = (e: ThreeEvent<PointerEvent>) => {
    const s = state.current
    if (!s) return
    e.stopPropagation()
    const hit = e.ray.intersectPlane(s.plane, tmp)
    if (!hit) return
    s.moved = true
    drag.move(hit.clone().applyMatrix4(s.inv), e)
  }
  const up = (e: ThreeEvent<PointerEvent>) => {
    const s = state.current
    if (!s) return
    e.stopPropagation()
    ;(e.target as Element).releasePointerCapture(e.pointerId)
    state.current = null
    handleClock.until = performance.now() + 80
    useEditor.getState().endDrag()
    if (!s.moved) drag.click?.(e)
  }
  return (
    <mesh ref={ref} position={position} onPointerDown={down} onPointerMove={move} onPointerUp={up} onDoubleClick={(e) => { e.stopPropagation(); openMenu(e, 0) }} onPointerOver={(e) => !state.current && openMenu(e, 450)} onPointerOut={() => menu && scheduleRingMenu(null, 350)} renderOrder={20} userData={{ title, handle: true }} rotation={shape === 'diamond' ? [Math.PI / 4, 0, Math.PI / 4] : [0, 0, 0]}>
      {shape === 'sphere' ? <sphereGeometry args={[1, 14, 10]} /> : <boxGeometry args={[1.5, 1.5, 1.5]} />}
      <meshBasicMaterial color={color} depthTest={false} transparent />
    </mesh>
  )
}

const isPoint = (l: Loop) => {
  let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
  for (let k = 0; k < l.y.length; k++) {
    y0 = Math.min(y0, l.y[k]); y1 = Math.max(y1, l.y[k])
    z0 = Math.min(z0, l.z[k]); z1 = Math.max(z1, l.z[k])
  }
  return Math.max(y1 - y0, z1 - z0) < 1e-6
}

const X = new THREE.Vector3(1, 0, 0)

/** Plane through `p` that contains the local X axis and faces the camera as squarely as it can. */
function axisPlane(p: Vec3, e: ThreeEvent<PointerEvent>, toLocal: THREE.Matrix4): THREE.Plane {
  const dir = e.camera.getWorldDirection(new THREE.Vector3()).transformDirection(toLocal)
  const n = dir.sub(X.clone().multiplyScalar(dir.dot(X)))
  if (n.lengthSq() < 1e-8) n.set(0, 0, 1)
  return new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), new THREE.Vector3(...p))
}

const stationPlane = (x: number) => () => new THREE.Plane(new THREE.Vector3(1, 0, 0), -x)

export function FuselageHandles({ comp }: { comp: FuselageComponent }) {
  const tool = useEditor((s) => s.tool)
  const sel = useEditor((s) => s.selection)
  const world = useMemo(() => toMatrix4(transformMatrix(comp.transform)), [comp.transform])
  const n = comp.n_vertices_per_ring
  const loops = useMemo(() => comp.stations.map((st) => stationLoop(st, n, comp.symmetry_y)), [comp, n])
  const edit = (fn: (c: FuselageComponent) => void) =>
    useEditor.getState().dragMutate((d) => {
      const c = fuselageOf(d, comp.id)
      if (c) fn(c)
    })
  const centre = (l: Loop): [number, number] => {
    let y = 0, z = 0
    for (let k = 0; k < n; k++) {
      y += l.y[k] / n
      z += l.z[k] / n
    }
    return [y, z]
  }
  const chineLines = useMemo(() => {
    const idx = new Set<number>()
    loops.forEach((l) => l.sharp.forEach((s, k) => s && idx.add(k)))
    return [...idx].map((k) => comp.stations.map((st, i) => [st.x, loops[i].y[k], loops[i].z[k]] as Vec3))
  }, [loops, comp.stations])

  const out: ReactNode[] = []
  comp.stations.forEach((st, i) => {
    const l = loops[i]
    const isSel = sel.stationId === st.station_id
    const ring: Vec3[] = Array.from({ length: n }, (_, k) => [st.x, l.y[k], l.z[k]] as Vec3)
    out.push(<Polyline key={`r${st.station_id}`} points={ring} closed color={isSel ? '#ffd23f' : '#6fd3ff'} />)
    const [cy, cz] = centre(l)
    const c: Vec3 = [st.x, cy, cz]
    // centre box: click selects the station, drag slides it along the body axis
    out.push(
      <Handle
        key={`c${st.station_id}`}
        position={c}
        world={world}
        color={isSel ? '#ffd23f' : '#6fd3ff'}
        shape="box"
        size={isSel ? 1.15 : 0.9}
        menu={{ componentId: comp.id, stationId: st.station_id }}
        drag={{
          label: `Move station ${st.station_id}`,
          plane: (e, inv) => axisPlane(c, e, inv),
          move: (p) => {
            const s = useEditor.getState()
            if (s.selection.stationId !== st.station_id) s.select({ componentId: comp.id, stationId: st.station_id })
            if (tool === 'station') edit((d) => moveStationX(d, st.station_id, p.x))
          },
          click: () => useEditor.getState().select({ componentId: comp.id, stationId: st.station_id }),
        }}
      />,
    )
    if (tool === 'station' && !isPoint(l)) {
      // edge dots on every ring: top and bottom move independently (side-view tracing), the side
      // dot sets the half width (top-view tracing)
      const edgeHandle = (key: string, k: number, edge: 'top' | 'bottom' | 'side') => (
        <Handle
          key={key}
          position={[st.x, l.y[k], l.z[k]]}
          world={world}
          color="#ff8a3c"
          size={isSel ? 1 : 0.7}
          drag={{
            label: edge === 'side' ? 'Change station width' : `Move station ${edge} edge`,
            plane: stationPlane(st.x),
            move: (p) => {
              const s = useEditor.getState()
              if (s.selection.stationId !== st.station_id) s.select({ componentId: comp.id, stationId: st.station_id })
              edit((d) => setStationEdge(d, st.station_id, edge, edge === 'side' ? p.y : p.z))
            },
          }}
        />
      )
      out.push(edgeHandle(`w${st.station_id}`, n / 4, 'side'), edgeHandle(`t${st.station_id}`, 0, 'top'), edgeHandle(`b${st.station_id}`, n / 2, 'bottom'))
    }
    // every ring shows its points, so a point can be grabbed without selecting the station first
    if (tool === 'vertex' || tool === 'crease') {
      for (let k = 0; k < n; k++) {
        const stored = st.vertices.find((v) => v.index === (comp.symmetry_y && k > n / 2 ? n - k : k))
        const sharp = l.sharp[k] === 1
        const picked = isSel && sel.vertices.includes(k)
        const mirrorSide = comp.symmetry_y && k > n / 2
        const color = stored?.locked ? '#7c8794' : picked ? '#ffe14d' : sharp ? '#ff5d3c' : mirrorSide ? '#5b8fb0' : '#9be7ff'
        out.push(
          <Handle
            key={`v${st.station_id}_${k}`}
            position={[st.x, l.y[k], l.z[k]]}
            world={world}
            color={color}
            shape={sharp ? 'diamond' : 'sphere'}
            menu={{ componentId: comp.id, stationId: st.station_id }}
            size={(tool === 'crease' ? (sharp ? 0.75 : 0.5) : sharp ? 0.85 : 0.7) * (isSel || tool === 'crease' ? 1 : 0.72)}
            drag={{
              label: tool === 'crease' ? 'Toggle crease' : `Sculpt vertex ${k}`,
              plane: stationPlane(st.x),
              move: (p) => {
                if (tool !== 'vertex' || stored?.locked) return
                const s = useEditor.getState()
                // points picked with Shift+Control move together as one rigid group when one of them is
                // dragged; any other point moves alone (unless Soft selection is turned up)
                const group = s.selection.stationId === st.station_id && s.selection.vertices.includes(k) ? s.selection.vertices : null
                if (!group) s.select({ componentId: comp.id, stationId: st.station_id, vertices: [k] })
                if (group && group.length > 1) edit((d) => moveVertexGroup(d, st.station_id, k, p.y, p.z, group))
                else edit((d) => moveVertex(d, st.station_id, k, p.y, p.z, s.uiMode === 'sculpt' ? s.softRadius : 0))
              },
              click: (e) => {
                const s = useEditor.getState()
                if (tool === 'crease') {
                  s.mutate(sharp ? 'Smooth crease' : 'Sharpen crease', (d) => {
                    const c2 = fuselageOf(d, comp.id)
                    if (c2) setCrease(c2, s.chineWholeLine && !e.altKey ? null : st.station_id, k, !sharp)
                  })
                  return
                }
                // Shift+Control (or Shift, Control or Cmd alone) adds or removes a point of this ring
                const add = e.shiftKey || e.ctrlKey || e.metaKey
                const cur = s.selection.stationId === st.station_id ? s.selection.vertices : []
                s.select({ componentId: comp.id, stationId: st.station_id, vertices: add ? (cur.includes(k) ? cur.filter((v) => v !== k) : [...cur, k]) : [k] })
              },
            }}
          />,
        )
      }
    }
  })
  if (tool === 'station' && comp.stations.length > 1) {
    // whole-body stretch: a green handle just aft of the tail rescales every station from the nose
    const first = comp.stations[0], last = comp.stations[comp.stations.length - 1]
    const [cy, cz] = centre(loops[loops.length - 1])
    const gap = Math.max(0.06 * (last.x - first.x), 0.15)
    const at: Vec3 = [last.x + gap, cy, cz]
    out.push(<Polyline key="stretch-line" points={[[last.x, cy, cz], at]} color="#4ade80" />)
    out.push(
      <Handle
        key="stretch"
        position={at}
        world={world}
        color="#4ade80"
        shape="diamond"
        size={1.25}
        drag={{
          label: 'Stretch fuselage length',
          plane: (e, inv) => axisPlane(at, e, inv),
          move: (p) =>
            edit((d) => {
              // the handle sits a little aft of the tail; solve for the length that puts it under the cursor
              const reach = p.x - d.stations[0].x
              const len = reach / 1.06 >= 2.5 ? reach / 1.06 : reach - 0.15
              stretchFuselage(d, 0, Math.max(len, 0.05 * d.stations.length))
            }),
        }}
      />,
    )
  }
  return (
    <group matrixAutoUpdate={false} matrix={world}>
      {out}
      {chineLines.map((pts, i) => (
        <Polyline key={`chine${i}`} points={pts} color="#ff5d3c" />
      ))}
    </group>
  )
}

export function WingHandles({ comp }: { comp: LiftingSurfaceComponent }) {
  const world = useMemo(() => toMatrix4(transformMatrix(comp.root_transform)), [comp.root_transform])
  const sel = useEditor((s) => s.selection)
  const l = useMemo(() => wingLayout(comp), [comp])
  const edit = (fn: (c: LiftingSurfaceComponent) => void) =>
    useEditor.getState().dragMutate((d) => {
      const c = liftingOf(d, comp.id)
      if (c) fn(c)
    })
  const outline: Vec3[] = [...l.le, ...l.le.map((p, i) => [p[0] + l.chord[i], p[1], p[2]] as Vec3).reverse()]
  const zPlane = (z: number) => () => new THREE.Plane(new THREE.Vector3(0, 0, 1), -z)
  return (
    <group matrixAutoUpdate={false} matrix={world}>
      <Polyline points={outline} closed color="#6fd3ff" />
      {comp.stations.map((st, i) => {
        const le = l.le[i]
        const te: Vec3 = [le[0] + l.chord[i], le[1], le[2]]
        const isSel = sel.stationId === st.station_id
        const pick = () => useEditor.getState().select({ componentId: comp.id, stationId: st.station_id })
        return (
          <group key={st.station_id}>
            <Polyline points={[le, te]} color={isSel ? '#ffd23f' : '#6fd3ff'} />
            <Handle position={le} world={world} color={isSel ? '#ffd23f' : '#9be7ff'} drag={{ label: `Pull leading edge ${st.station_id}`, plane: zPlane(le[2]), move: (p) => edit((d) => movePlanformLE(d, i, p.x, p.y)), click: pick }} />
            <Handle position={te} world={world} color="#ff8a3c" shape="box" size={0.8} drag={{ label: `Pull trailing edge ${st.station_id}`, plane: zPlane(le[2]), move: (p) => edit((d) => movePlanformTE(d, i, p.x)), click: pick }} />
          </group>
        )
      })}
    </group>
  )
}
