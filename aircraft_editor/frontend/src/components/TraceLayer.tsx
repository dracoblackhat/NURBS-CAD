// Trace tool: click point by point around an outline on a blueprint, like the distance ruler of a
// map. Every segment shows its real length. Finished outlines are part of the design and can be
// turned into a body or a wing from the inspector.
import { useMemo, useState } from 'react'
import { Html } from '@react-three/drei'
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import * as THREE from 'three'
import { uid } from '../ir/types'
import type { TracePath, Vec2, Vec3 } from '../ir/types'
import { fullOutline, segmentLengths, traceToWorld, worldToTrace } from '../geometry/trace'
import { allIds, useEditor } from '../state/store'
import { handleClock } from './Viewport'

type View = TracePath['view']

const PLANE_ROT: Record<View, [number, number, number]> = { top: [0, 0, 0], side: [Math.PI / 2, 0, 0], front: [0, Math.PI / 2, 0] }
export const fmtLen = (m: number) => (m >= 1 ? `${m.toFixed(3)} m` : `${(m * 1000).toFixed(0)} mm`)

/** Close the outline being traced (or keep it as an open measuring line) and add it to the design. */
export function finishTrace(closed: boolean) {
  const st = useEditor.getState()
  const d = st.tracing
  st.set('tracing', null)
  if (!d || d.points.length < 2 || !st.ir) return
  const id = uid(`${d.view}_outline`, allIds(st.ir))
  const isClosed = closed && d.points.length >= 3
  st.mutate(isClosed ? 'Trace outline' : 'Trace line', (ir) => {
    ir.traces = [...(ir.traces ?? []), { id, name: `${d.view[0].toUpperCase()}${d.view.slice(1)} outline ${(ir.traces ?? []).filter((t) => t.view === d.view).length + 1}`, view: d.view, points: d.points, closed: isClosed, mirror: false, role: null, visible: true }]
  })
  useEditor.getState().select({ traceId: id })
}

function Line({ pts, color, closed, dashed = false }: { pts: Vec3[]; color: string; closed: boolean; dashed?: boolean }) {
  const obj = useMemo(() => {
    const all = closed && pts.length > 2 ? [...pts, pts[0]] : pts
    const g = new THREE.BufferGeometry().setFromPoints(all.map((p) => new THREE.Vector3(...p)))
    const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.12, gapSize: 0.08, depthTest: false, transparent: true }) : new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true })
    const l = new THREE.Line(g, m)
    if (dashed) l.computeLineDistances()
    l.renderOrder = 30
    l.raycast = () => null
    return l
  }, [pts, color, closed, dashed])
  return <primitive object={obj} />
}

function Label({ at, text, strong = false }: { at: Vec3; text: string; strong?: boolean }) {
  return (
    <Html position={at} center zIndexRange={[20, 0]} style={{ pointerEvents: 'none' }}>
      <div className={`whitespace-nowrap rounded px-1 py-px text-[10px] tabular-nums shadow ${strong ? 'bg-amber-300 text-slate-900' : 'bg-slate-900/85 text-sky-100 ring-1 ring-slate-600'}`}>{text}</div>
    </Html>
  )
}

function Dot({ at, color, big = false, onDown }: { at: Vec3; color: string; big?: boolean; onDown?: (e: ThreeEvent<PointerEvent>) => void }) {
  const [ref, setRef] = useState<THREE.Mesh | null>(null)
  useFrame(({ camera }) => {
    const z = (camera as THREE.OrthographicCamera).isOrthographicCamera ? (camera as THREE.OrthographicCamera).zoom : 60
    ref?.scale.setScalar((big ? 7 : 5) / z)
  })
  return (
    <mesh ref={setRef} position={at} renderOrder={31} onPointerDown={onDown} raycast={onDown ? THREE.Mesh.prototype.raycast : () => null} userData={{ handle: true }}>
      <sphereGeometry args={[1, 12, 12]} />
      <meshBasicMaterial color={color} depthTest={false} transparent />
    </mesh>
  )
}

/** Drag one point of a finished outline in its own plane. Alt-click removes the point. */
function dragPoint(e: ThreeEvent<PointerEvent>, t: TracePath, i: number) {
  if (e.button !== 0) return
  e.stopPropagation()
  const st = useEditor.getState()
  handleClock.until = performance.now() + 250
  if (e.altKey) {
    if (t.points.length > 2) st.mutate('Remove outline point', (ir) => { const k = ir.traces.find((x) => x.id === t.id); if (k) { k.points = k.points.filter((_, j) => j !== i); if (k.points.length < 3) k.closed = false } })
    return
  }
  const camera = e.camera, canvas = e.nativeEvent.target as HTMLElement
  const normal = new THREE.Vector3(...(t.view === 'top' ? [0, 0, 1] : t.view === 'side' ? [0, 1, 0] : [1, 0, 0]))
  if (Math.abs(normal.dot(e.ray.direction)) < 0.2) return // outline seen edge-on: nothing sensible to drag
  const plane = new THREE.Plane(normal, 0)
  const ray = new THREE.Raycaster()
  st.select({ traceId: t.id })
  st.beginDrag('Move outline point')
  const move = (ev: PointerEvent) => {
    const r = canvas.getBoundingClientRect()
    ray.setFromCamera(new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, 1 - ((ev.clientY - r.top) / r.height) * 2), camera)
    const hit = ray.ray.intersectPlane(plane, new THREE.Vector3())
    if (!hit) return
    const uv = worldToTrace(t.view, [hit.x, hit.y, hit.z])
    useEditor.getState().dragMutate((ir) => { const k = ir.traces.find((x) => x.id === t.id); if (k) k.points[i] = uv })
  }
  const up = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    window.removeEventListener('pointercancel', up)
    handleClock.until = performance.now() + 150
    useEditor.getState().endDrag()
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  window.addEventListener('pointercancel', up)
}

const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]

function Outline({ t, selected, editable }: { t: TracePath; selected: boolean; editable: boolean }) {
  // dots can be dragged where the outline is seen face-on (its own flat view, or the 3D view)
  const faceOn = useEditor((s) => s.viewKind === t.view || s.viewKind === 'iso')
  const full = useMemo(() => fullOutline(t), [t.points, t.view, t.mirror])
  const pts = useMemo(() => full.map((p) => traceToWorld(t.view, p)), [full, t.view])
  const lens = useMemo(() => segmentLengths(full, t.closed), [full, t.closed])
  if (!t.visible || pts.length < 2) return null
  return (
    <>
      <Line pts={pts} color={selected ? '#ffd23f' : '#22d3ee'} closed={t.closed} />
      {selected && faceOn && lens.map((l, i) => <Label key={i} at={mid(pts[i], pts[(i + 1) % pts.length])} text={fmtLen(l)} />)}
      {selected && editable && faceOn && pts.slice(0, t.points.length).map((p, i) => <Dot key={i} at={p} color="#ffd23f" onDown={(e) => dragPoint(e, t, i)} />)}
    </>
  )
}

export function TraceLayer() {
  const traces = useEditor((s) => s.ir?.traces ?? [])
  const tool = useEditor((s) => s.tool)
  const viewKind = useEditor((s) => s.viewKind)
  const tracing = useEditor((s) => s.tracing)
  const selId = useEditor((s) => s.selection.traceId)
  const camera = useThree((s) => s.camera)
  const [hover, setHover] = useState<Vec2 | null>(null)
  const active = tool === 'trace' && viewKind !== 'iso'
  const view = viewKind as View
  const draft = active && tracing?.view === view ? tracing.points : []
  const perPx = () => 1 / ((camera as THREE.OrthographicCamera).zoom || 60)
  /** Shift keeps the new segment exactly along one axis of the view. */
  const snap = (uv: Vec2, shift: boolean): Vec2 => {
    const last = draft[draft.length - 1]
    if (!shift || !last) return uv
    return Math.abs(uv[0] - last[0]) >= Math.abs(uv[1] - last[1]) ? [uv[0], last[1]] : [last[0], uv[1]]
  }
  const nearFirst = (uv: Vec2) => draft.length >= 3 && Math.hypot(uv[0] - draft[0][0], uv[1] - draft[0][1]) < 10 * perPx()
  const click = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 4 || performance.now() < handleClock.until) return // a pan or a point drag, not a click
    e.stopPropagation()
    const st = useEditor.getState()
    const raw = worldToTrace(view, [e.point.x, e.point.y, e.point.z])
    if (nearFirst(raw)) return finishTrace(true)
    const uv = snap(raw, e.shiftKey)
    const last = draft[draft.length - 1]
    if (last && Math.hypot(uv[0] - last[0], uv[1] - last[1]) < 2 * perPx()) return // second click of a double-click
    if (!draft.length && st.selection.traceId) st.select({})
    st.set('tracing', { view, points: [...draft, uv] })
  }
  const live = hover && draft.length ? snap(hover, false) : null
  const closing = live ? nearFirst(live) : false
  const dpts = draft.map((p) => traceToWorld(view, p))
  const lens = segmentLengths(draft, false)
  const total = lens.reduce((a, b) => a + b, 0)
  return (
    <>
      {traces.map((t) => (
        <Outline key={t.id} t={t} selected={t.id === selId} editable={tool === 'trace' || tool === 'object'} />
      ))}
      {active && (
        <mesh rotation={PLANE_ROT[view]} onClick={click} onDoubleClick={(e) => { e.stopPropagation(); finishTrace(true) }} onPointerMove={(e) => setHover(snap(worldToTrace(view, [e.point.x, e.point.y, e.point.z]), e.shiftKey))} onPointerOut={() => setHover(null)} renderOrder={-5}>
          <planeGeometry args={[4000, 4000]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} depthTest={false} side={THREE.DoubleSide} />
        </mesh>
      )}
      {dpts.length > 0 && (
        <>
          {dpts.length > 1 && <Line pts={dpts} color="#ffd23f" closed={false} />}
          {dpts.map((p, i) => <Dot key={i} at={p} color={i === 0 ? (closing ? '#4ade80' : '#ffffff') : '#ffd23f'} big={i === 0} />)}
          {lens.map((l, i) => <Label key={i} at={mid(dpts[i], dpts[i + 1])} text={fmtLen(l)} />)}
          {live && (
            <>
              <Line pts={[dpts[dpts.length - 1], traceToWorld(view, closing ? draft[0] : live)]} color="#ffd23f" closed={false} dashed />
              <Label at={traceToWorld(view, live)} strong text={closing ? `close · ${fmtLen(total + Math.hypot(draft[0][0] - draft[draft.length - 1][0], draft[0][1] - draft[draft.length - 1][1]))}` : `${fmtLen(Math.hypot(live[0] - draft[draft.length - 1][0], live[1] - draft[draft.length - 1][1]))} · total ${fmtLen(total + Math.hypot(live[0] - draft[draft.length - 1][0], live[1] - draft[draft.length - 1][1]))}`} />
            </>
          )}
        </>
      )}
    </>
  )
}
