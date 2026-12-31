import { useEffect, useRef, useState } from 'react'
import { BottomDock } from './components/BottomDock'
import { Inspector } from './components/Inspector'
import { LeftPanel } from './components/LeftPanel'
import { TopBar } from './components/TopBar'
import { finishTrace } from './components/TraceLayer'
import { TraceDialog } from './components/TraceDialog'
import { AERO_COLORS, RCS_COLORS, Viewport, useHoveredFace, view } from './components/Viewport'
import { addConePoint, fuselageOf, isPointRing, joinRing, removeEntity, ringEnd, separateRing } from './state/edits'
import { scheduleRingMenu } from './components/Handles'
import type { FuselageComponent } from './ir/types'
import { connect, fetchDefault, findComponent, pickTool, useEditor } from './state/store'
import type { Tool } from './state/store'
import * as THREE from 'three'

/** Lasso over the viewport: selects the front-facing faces whose anchor point projects inside. */
function Lasso({ host }: { host: React.RefObject<HTMLDivElement | null> }) {
  const active = useEditor((s) => s.tool === 'paint' && s.paint.lasso)
  const [path, setPath] = useState<[number, number][] | null>(null)
  useEffect(() => {
    const el = host.current
    if (!el || !active) return
    let pts: [number, number][] | null = null
    let before: number[] = []
    const at = (e: PointerEvent): [number, number] => {
      const r = el.getBoundingClientRect()
      return [e.clientX - r.left, e.clientY - r.top]
    }
    const down = (e: PointerEvent) => {
      if (e.button !== 0 || !(e.target instanceof HTMLCanvasElement)) return
      pts = [at(e)]
      before = e.shiftKey ? useEditor.getState().selection.faces : []
    }
    const move = (e: PointerEvent) => {
      if (!pts) return
      const p = at(e)
      const q = pts[pts.length - 1]
      if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 3) return
      pts.push(p)
      setPath([...pts])
    }
    const up = () => {
      const poly = pts
      pts = null
      setPath(null)
      const cam = view.camera
      const faces = useEditor.getState().compiled.summary?.faces
      if (!poly || poly.length < 4 || !cam || !faces) return
      const r = el.getBoundingClientRect()
      const inside = (x: number, y: number) => {
        let c = false
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
          const [xi, yi] = poly[i], [xj, yj] = poly[j]
          if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c
        }
        return c
      }
      const v = new THREE.Vector3()
      const hit = new Set(before)
      for (const f of faces) {
        const [ax, ay, az] = f.anchor
        const toCam = cam.position.clone().sub(v.set(ax, ay, az))
        if (toCam.dot(new THREE.Vector3(...f.normal)) <= 0) continue
        v.set(ax, ay, az).project(cam)
        if (v.z > 1) continue
        if (inside(((v.x + 1) / 2) * r.width, ((1 - v.y) / 2) * r.height)) hit.add(f.face_index)
      }
      // after the click event that follows this pointer-up, so a face toggle does not undo it
      setTimeout(() => useEditor.getState().select({ faces: [...hit].sort((a, b) => a - b) }), 30)
    }
    el.addEventListener('pointerdown', down, true)
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
    return () => {
      el.removeEventListener('pointerdown', down, true)
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
  }, [active, host])
  if (!path || path.length < 2) return null
  return (
    <svg className="pointer-events-none absolute inset-0 h-full w-full">
      <polygon points={path.map((p) => p.join(',')).join(' ')} fill="rgba(251,191,36,0.12)" stroke="#fbbf24" strokeWidth={1.5} strokeDasharray="5 4" />
    </svg>
  )
}

const TOOL_KEYS: Record<string, Tool> = { '1': 'object', '2': 'station', '3': 'vertex', '4': 'crease', '5': 'paint', '6': 'trace' }

function useShortcuts() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return
      const st = useEditor.getState()
      const mod = e.ctrlKey || e.metaKey
      const k = e.key.toLowerCase()
      if (mod && k === 'z') {
        e.preventDefault()
        if (e.shiftKey) st.redo()
        else st.undo()
      } else if (mod && k === 'y') {
        e.preventDefault()
        st.redo()
      } else if (mod) return
      else if (st.traceDialog) {
        // the Trace dialog has its own keys; Escape on its overview closes it
        if (k === 'escape' && !st.traceDialog.view) st.set('traceDialog', null)
      } else if (TOOL_KEYS[k]) {
        if (TOOL_KEYS[k] === 'trace') st.set('traceDialog', { view: null })
        else pickTool(TOOL_KEYS[k])
      } else if (k === 'tab') {
        e.preventDefault()
        st.set('uiMode', st.uiMode === 'sculpt' ? 'cad' : 'sculpt')
      } else if (k === 'r') st.rebuild()
      else if (k === 'enter' && st.tracing) finishTrace(true)
      else if ((k === 'backspace' || k === 'delete') && st.tracing) {
        // step back one point of the outline being traced
        st.set('tracing', st.tracing.points.length > 1 ? { ...st.tracing, points: st.tracing.points.slice(0, -1) } : null)
      }
      else if (k === 'escape') {
        if (st.tracing) return st.set('tracing', null)
        if (st.addingRing) st.set('addingRing', null)
        else if (st.ringMenu) st.set('ringMenu', null)
        else if (st.cropping) st.set('cropping', null)
        else if (st.calibrating) st.set('calibrating', null)
        else st.select({})
      } else if (k === 'delete' || k === 'backspace') {
        const s = st.selection
        const id = s.ruleId ?? s.keepInId ?? s.blueprintId ?? s.traceId ?? s.componentId
        if (!id) return
        st.mutate(`Delete ${id}`, (ir) => removeEntity(ir, id))
        st.select({})
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
}

/** Read-out for the face under the cursor. It floats over the viewport so the panels never shift. */
function HoverReadout() {
  const hovered = useHoveredFace()
  const f = useEditor((s) => (hovered == null ? null : (s.compiled.summary?.faces[hovered] ?? null)))
  const canonical = useEditor((s) => s.compiled.canonical)
  if (!f) return null
  return (
    <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2 rounded bg-slate-950/80 px-2 py-1 text-[11px] text-slate-200 ring-1 ring-slate-700" data-hover-face={f.face_index}>
      <span className="font-semibold tabular-nums text-amber-300">face {f.face_index}</span>
      <span className="text-slate-500">{canonical ? 'solver index' : 'verifying'}</span>
      <span>{f.component_id} · {f.part}{f.side !== 'center' ? ` · ${f.side}` : ''}</span>
      <span className="rounded px-1 text-slate-950" style={{ background: RCS_COLORS[f.rcs_material] }}>{f.rcs_material}</span>
      <span style={{ color: AERO_COLORS[f.aero_patch_type] }}>{f.aero_patch_type}</span>
      <span className="tabular-nums text-slate-400">{f.area.toFixed(3)} m²</span>
    </div>
  )
}

/** Pop-up on a fuselage ring point (hover or double-click): join the ring to a point, or add a cone point. */
function RingMenu({ host }: { host: React.RefObject<HTMLDivElement | null> }) {
  const m = useEditor((s) => s.ringMenu)
  const comp = useEditor((s) => (m ? fuselageOf(s.ir!, m.componentId) : null))
  if (!m || !comp || !host.current) return null
  // opened from a ring point it acts on that ring; opened from the skin it acts on the nose ring
  const st = comp.stations.find((s) => s.station_id === (m.stationId ?? comp.stations[0].station_id))
  if (!st) return null
  const r = host.current.getBoundingClientRect()
  const end = ringEnd(comp, st.station_id)
  const point = isPointRing(comp, st)
  const nosePoint = isPointRing(comp, comp.stations[0])
  const close = () => useEditor.getState().set('ringMenu', null)
  const run = (label: string, fn: (c: FuselageComponent) => string | null | void) => {
    const s = useEditor.getState()
    let pick: string | null | void = null
    s.mutate(label, (ir) => {
      const c = fuselageOf(ir, comp.id)
      if (c) pick = fn(c)
    })
    s.select({ componentId: comp.id, stationId: pick || st.station_id })
    close()
  }
  const item = 'block w-full rounded px-2 py-1 text-left text-[12px] text-slate-100 hover:bg-sky-500/20 disabled:opacity-35 disabled:hover:bg-transparent'
  return (
    <div
      data-ring-menu
      className="absolute z-20 w-64 rounded-lg border border-slate-600 bg-[#141c28] p-1 shadow-2xl"
      style={{ left: Math.max(Math.min(m.x - r.left + 14, r.width - 266), 4), top: Math.max(Math.min(m.y - r.top + 10, r.height - 215), 4) }}
      onPointerEnter={() => scheduleRingMenu(m, 0)}
      onPointerLeave={() => scheduleRingMenu(null, 300)}
    >
      <div className="px-2 pb-1 pt-0.5 text-[10px] uppercase tracking-wider text-slate-500">
        {m.stationId ? `Ring ${st.station_id} · ${end ?? 'mid-body'}${point ? ' · joined point' : ''}` : comp.name}
      </div>
      {point ? (
        <button className={item} onClick={() => run('Separate vertices', (c) => separateRing(c, st.station_id))}>Separate vertices (open the {m.stationId ? 'ring' : 'nose'} again)</button>
      ) : (
        <button className={item} disabled={end !== 'nose'} title={end === 'nose' ? 'Collapse the nose ring so the body starts in a point' : 'Only the nose ring can be joined to a point'} onClick={() => run('Join all vertices', (c) => joinRing(c, st.station_id))}>
          Join all vertices{m.stationId ? (end === 'nose' ? '' : ' (nose ring only)') : ' at the nose'}
        </button>
      )}
      <button className={item} disabled={nosePoint} title="New tip ahead of the first ring; the cone takes the ring's section shape" onClick={() => run('Add nose cone point', (c) => addConePoint(c, 'nose'))}>
        {nosePoint ? 'Nose already ends in a point' : 'Add cone point at the nose'}
      </button>
      <button
        className={item}
        title="The cursor becomes a plus; click anywhere on this body to place a new ring of vertices there"
        onClick={() => {
          const s = useEditor.getState()
          s.select({ componentId: comp.id })
          s.set('addingRing', comp.id)
          close()
        }}
      >
        Add vertex (place a new ring of points)
      </button>
      <div className="px-2 pb-0.5 pt-1 text-[10px] leading-snug text-slate-500">Loft continuity C0 gives a straight cone, G1 / G2 a rounded radome.</div>
    </div>
  )
}

function Hint() {
  const tool = useEditor((s) => s.tool)
  const calibrating = useEditor((s) => s.calibrating)
  const cropping = useEditor((s) => s.cropping)
  const last = useEditor((s) => s.lastAction)
  const kind = useEditor((s) => findComponent(s.ir, s.selection.componentId)?.kind ?? null)
  const adding = useEditor((s) => s.addingRing !== null)
  const flat = useEditor((s) => s.viewKind)
  const heldBlueprint = useEditor((s) => s.tool === 'object' && s.selection.blueprintId !== null)
  const text = adding
    ? 'Add vertex: click anywhere on the body to place a new ring of points there. Shift-click places several. Esc cancels.'
    : heldBlueprint && !calibrating && !cropping
    ? 'Blueprint selected: press on the drawing or the model and drag to move the drawing. Click a body (without dragging) to go back to moving bodies.'
    : cropping
    ? `Cut out the ${cropping.view} view: click ${cropping.corner ? 'the opposite corner' : 'one corner'} of a box drawn tight around that view on the sheet. Esc cancels.`
    : calibrating?.datum
    ? 'Set datum: click the nose tip on the drawing (in a front view, the centre of the nose). Esc cancels.'
    : calibrating?.span
    ? `Align wingtips: click the ${calibrating.points.length ? 'other' : 'first'} wingtip on the drawing. Esc cancels.`
    : calibrating?.noseTail
    ? `Align nose to tail: click the ${calibrating.points.length ? 'TAIL end' : 'NOSE tip'} of the fuselage on the drawing. Esc cancels.`
    : calibrating
    ? calibrating.points.length < 2
      ? `Ruler calibration: click point ${calibrating.points.length + 1} of 2 on the blueprint. Esc cancels.`
      : 'Ruler calibration: enter the real distance in the inspector on the right.'
    : {
        object: 'Object: press on a body and drag to move it, or drag the arrows for one axis. A blueprint selected in the left panel drags the same way. Right-drag pans. Delete removes.',
        station: kind === 'lifting_surface' ? 'Station Loop: drag the round nodes for sweep and span, the square nodes for chord.' : flat !== 'iso' ? `Tracing in the flat ${flat} view: drag the orange dots onto the drawing's outline (top and bottom move separately), blue boxes slide rings. Double-click the body to add rings.` : 'Station Loop: blue boxes slide rings along the body, orange dots set each ring\'s top, bottom and width, the green diamond stretches the whole body. Double-click the body for more options.',
        vertex: kind === 'fuselage' ? 'Vertex: drag a dot and only that point moves. Shift+Control-click dots of one ring to select several (yellow); drag any of them and they move together as one rigid group. Double-click for more options.' : 'Vertex sculpting works on fuselage bodies. Click a fuselage, canopy or pod.',
        crease: kind === 'fuselage' ? 'Crease: click a dot to switch it between a sharp chine (red diamond) and smooth.' : 'Creases belong to fuselage bodies. Click a fuselage, canopy or pod.',
        trace: flat === 'iso' ? 'Trace: pick Top, Side or Front, then click around the outline.' : `Trace (${flat} view): click around the outline; each segment shows its real length. Click the first point, double-click or press Enter to close. Shift keeps a segment straight along an axis, Backspace removes the last point, Esc cancels.`,
        paint: 'Face Zone Paint: pick a material or patch type below, then click or lasso faces of the exact B-Rep.',
      }[tool]
  return (
    <div className="pointer-events-none absolute bottom-2 left-3 right-3 flex items-end justify-between gap-4 text-[11px]">
      <span className="rounded bg-slate-950/70 px-2 py-1 text-slate-300">{text}</span>
      {last && <span className="rounded bg-slate-950/70 px-2 py-1 text-slate-500">{last}</span>}
    </div>
  )
}

export function App() {
  const ready = useEditor((s) => s.ir !== null)
  const [error, setError] = useState<string | null>(null)
  const host = useRef<HTMLDivElement>(null)
  useShortcuts()
  useEffect(() => {
    let dead = false
    fetchDefault()
      .then((ir) => {
        if (dead) return
        // start with an empty scene; the Example button loads the starter aircraft
        useEditor.getState().load({ ...ir, name: 'Untitled design', components: [], keep_ins: [], zone_rules: [], blueprints: [], traces: [] }, 'New design')
        useEditor.setState({ past: [], future: [] })
        connect()
      })
      .catch((e) => !dead && setError(String((e as Error).message)))
    return () => {
      dead = true
    }
  }, [])
  if (!ready)
    return (
      <div className="flex h-full items-center justify-center text-[13px] text-slate-400">
        {error ? `Cannot reach the geometry server (${error}). Start it with: python -m aircraft_editor` : 'Starting…'}
      </div>
    )
  return (
    <div className="relative flex h-full flex-col">
      <TraceDialog />
      <TopBar />
      <div className="flex min-h-0 flex-1">
        <LeftPanel />
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={host} className="relative min-h-0 flex-1">
            <Viewport />
            <Lasso host={host} />
            <HoverReadout />
            <RingMenu host={host} />
            <Hint />
          </div>
          <BottomDock />
        </div>
        <Inspector />
      </div>
    </div>
  )
}
