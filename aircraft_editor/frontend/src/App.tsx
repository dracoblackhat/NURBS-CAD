import { useEffect, useRef, useState } from 'react'
import { BottomDock } from './components/BottomDock'
import { Inspector } from './components/Inspector'
import { LeftPanel } from './components/LeftPanel'
import { TopBar } from './components/TopBar'
import { AERO_COLORS, RCS_COLORS, Viewport, useHoveredFace, view } from './components/Viewport'
import { removeEntity } from './state/edits'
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

const TOOL_KEYS: Record<string, Tool> = { '1': 'object', '2': 'station', '3': 'vertex', '4': 'crease', '5': 'paint' }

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
      else if (TOOL_KEYS[k]) {
        pickTool(TOOL_KEYS[k])
      } else if (k === 'tab') {
        e.preventDefault()
        st.set('uiMode', st.uiMode === 'sculpt' ? 'cad' : 'sculpt')
      } else if (k === 'r') st.rebuild()
      else if (k === 'escape') {
        if (st.calibrating) st.set('calibrating', null)
        else st.select({})
      } else if (k === 'delete' || k === 'backspace') {
        const s = st.selection
        const id = s.ruleId ?? s.keepInId ?? s.blueprintId ?? s.componentId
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

function Hint() {
  const tool = useEditor((s) => s.tool)
  const calibrating = useEditor((s) => s.calibrating)
  const last = useEditor((s) => s.lastAction)
  const kind = useEditor((s) => findComponent(s.ir, s.selection.componentId)?.kind ?? null)
  const text = calibrating
    ? calibrating.points.length < 2
      ? `Ruler calibration: click point ${calibrating.points.length + 1} of 2 on the blueprint. Esc cancels.`
      : 'Ruler calibration: enter the real distance in the inspector on the right.'
    : {
        object: 'Object: click a component, drag the gizmo to move it. Delete removes it.',
        station: kind === 'lifting_surface' ? 'Station Loop: drag the round nodes for sweep and span, the square nodes for chord.' : 'Station Loop: drag a blue box to slide that ring along the body. Click a box, then drag its orange dots for width and height. The green diamond at the tail stretches the whole body.',
        vertex: kind === 'fuselage' ? 'Vertex: drag any dot on a ring; it moves in that ring\'s plane and its neighbours follow (Soft selection, right panel). Grey dots are locked.' : 'Vertex sculpting works on fuselage bodies. Click a fuselage, canopy or pod.',
        crease: kind === 'fuselage' ? 'Crease: click a dot to switch it between a sharp chine (red diamond) and smooth.' : 'Creases belong to fuselage bodies. Click a fuselage, canopy or pod.',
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
        useEditor.getState().load(ir, 'Load example')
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
        {error ? `Cannot reach the geometry server (${error}). Start it with: python -m aircraft_editor` : 'Loading the example aircraft…'}
      </div>
    )
  return (
    <div className="flex h-full flex-col">
      <TopBar />
      <div className="flex min-h-0 flex-1">
        <LeftPanel />
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={host} className="relative min-h-0 flex-1">
            <Viewport />
            <Lasso host={host} />
            <HoverReadout />
            <Hint />
          </div>
          <BottomDock />
        </div>
        <Inspector />
      </div>
    </div>
  )
}
