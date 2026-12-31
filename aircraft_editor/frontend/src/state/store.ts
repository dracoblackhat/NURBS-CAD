// Editor state: the IR (single source of truth), undo/redo command history, selection,
// tool state, and the live link to the B-Rep compiler.
//
// Every edit, whether it comes from a dragged handle (Freeform Sculpt) or a typed
// number (Parametric CAD), goes through `mutate` / `dragMutate` and changes the same
// AircraftDesignIR object. Nothing else is stored: meshes and face indices are derived.

import { produce } from 'immer'
import { create } from 'zustand'
import type { AeroPatchType, AircraftDesignIR, CompileSummary, Component, KeepInMesh, KeepInResult, RcsMaterial } from '../ir/types'

export type Tool = 'object' | 'station' | 'vertex' | 'crease' | 'paint' | 'trace'
export type UiMode = 'sculpt' | 'cad'
export type ViewMode = 'auto' | 'proxy' | 'brep'
export type ColorMode = 'component' | 'rcs' | 'aero' | 'paint'

export interface Selection {
  componentId: string | null
  stationId: string | null
  vertices: number[]
  keepInId: string | null
  blueprintId: string | null
  ruleId: string | null
  traceId: string | null
  faces: number[]
}

const NO_SELECTION: Selection = { componentId: null, stationId: null, vertices: [], keepInId: null, blueprintId: null, ruleId: null, traceId: null, faces: [] }

interface HistoryEntry {
  label: string
  ir: AircraftDesignIR
}

export interface Compiled {
  seq: number // geometry version the summary belongs to
  glbSeq: number // geometry version the mesh belongs to
  elapsed: number // seconds the server took for the stage shown
  canonical: boolean // true once the STEP round trip confirmed the face indices
  summary: CompileSummary | null
  glb: ArrayBuffer | null
}

export interface PaintState {
  rcs: RcsMaterial | null
  aero: AeroPatchType | null
  color: string
  lasso: boolean
  mirror: boolean
}

export interface EditorState {
  ir: AircraftDesignIR | null
  geomVersion: number
  past: HistoryEntry[]
  future: HistoryEntry[]
  drag: { label: string; before: AircraftDesignIR } | null
  selection: Selection
  tool: Tool
  uiMode: UiMode
  viewMode: ViewMode
  colorMode: ColorMode
  softRadius: number // soft selection: ring vertices affected on each side of the dragged one
  chineWholeLine: boolean // crease tool: toggle the vertex on every station
  paint: PaintState
  /** two clicked points on a blueprint; with noseTail (real length, m) or span (real span, m) the second click aligns at once; datum takes one click */
  calibrating: { blueprintId: string; points: [number, number, number][]; noseTail?: number; span?: number; datum?: boolean } | null
  /** the Trace dialog: closed (null), its overview of the three views (view null), or one view open */
  traceDialog: { view: 'top' | 'side' | 'front' | null } | null
  /** outline being traced point by point (Trace tool); it joins the design when finished */
  tracing: { view: 'top' | 'side' | 'front'; points: [number, number][] } | null
  /** cutting one view out of a multi-view sheet: two clicks on opposite corners */
  cropping: { blueprintId: string; view: 'top' | 'side' | 'front'; corner: [number, number] | null } | null
  /** pop-up on a fuselage ring point: client coordinates of the point */
  ringMenu: { componentId: string; stationId: string | null; x: number; y: number } | null
  /** fuselage id while the cursor is a plus: the next click on that body places a new ring */
  addingRing: string | null
  /** camera: perspective for 'iso', true orthographic for the fixed views */
  viewKind: 'iso' | 'top' | 'side' | 'front'
  viewTick: number
  compiled: Compiled
  status: 'offline' | 'idle' | 'compiling' | 'error'
  statusText: string
  lastAction: string

  load(ir: AircraftDesignIR, label?: string): void
  mutate(label: string, recipe: (ir: AircraftDesignIR) => void): void
  beginDrag(label: string): void
  dragMutate(recipe: (ir: AircraftDesignIR) => void): void
  endDrag(): void
  undo(): void
  redo(): void
  select(sel: Partial<Selection>, keep?: boolean): void
  set<K extends keyof EditorState>(key: K, value: EditorState[K]): void
  setPaint(p: Partial<PaintState>): void
  rebuild(): void
}

const HISTORY_LIMIT = 200
const geometryChanged = (a: AircraftDesignIR | null, b: AircraftDesignIR | null) => !a || !b || a.components !== b.components || a.keep_ins !== b.keep_ins || a.zone_rules !== b.zone_rules

let socket: WebSocket | null = null
let pendingBinary: { seq: number } | null = null
let debounce: ReturnType<typeof setTimeout> | null = null
let reconnect: ReturnType<typeof setTimeout> | null = null

export const apiBase = (): string => `${window.location.origin}/api/aircraft`

function wsUrl(): string {
  return apiBase().replace(/^http/, 'ws') + '/ws'
}

function send() {
  const s = useEditor.getState()
  if (!s.ir) return
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    connect()
    return
  }
  useEditor.setState({ status: 'compiling', statusText: 'Rebuilding CAD' })
  socket.send(JSON.stringify({ type: 'compile', seq: s.geomVersion, ir: s.ir }))
}

/** Rebuild 200 ms after the last edit (mouse-up, typed value, undo). */
function schedule(immediate = false) {
  if (debounce) clearTimeout(debounce)
  debounce = setTimeout(send, immediate ? 0 : 200)
}

export function connect() {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return
  try {
    socket = new WebSocket(wsUrl())
  } catch {
    return
  }
  socket.binaryType = 'arraybuffer'
  socket.onopen = () => {
    useEditor.setState({ status: 'idle', statusText: 'Connected' })
    schedule(true)
  }
  socket.onclose = () => {
    socket = null
    useEditor.setState({ status: 'offline', statusText: 'CAD server offline: showing the proxy only' })
    if (reconnect) clearTimeout(reconnect)
    reconnect = setTimeout(connect, 2500)
  }
  socket.onmessage = (ev) => {
    const st = useEditor.getState()
    if (ev.data instanceof ArrayBuffer) {
      if (pendingBinary && pendingBinary.seq === st.compiled.seq) useEditor.setState({ compiled: { ...st.compiled, glb: ev.data, glbSeq: pendingBinary.seq } })
      pendingBinary = null
      return
    }
    const msg = JSON.parse(ev.data as string)
    if (msg.type === 'pong') return
    if (msg.seq !== st.geomVersion) return // overtaken by a newer edit
    if (msg.type === 'error') {
      useEditor.setState({ status: 'error', statusText: (msg.errors as { loc: string; message: string }[]).map((e) => (e.loc ? `${e.loc}: ` : '') + e.message).join('; ') })
      return
    }
    if (msg.type === 'mesh' || msg.type === 'resolved') {
      const summary = msg as CompileSummary & { canonical: boolean; has_glb: boolean; seq: number; elapsed?: number }
      const prev = st.compiled.summary
      const next: CompileSummary = summary
      // keep-in results arrive last; hold on to the previous ones meanwhile so the overlay does not flicker
      if (prev && !summary.keep_ins.length) {
        next.keep_ins = prev.keep_ins
        next.keep_in_meshes = prev.keep_in_meshes
      }
      if (summary.has_glb) pendingBinary = { seq: msg.seq }
      const failed = summary.errors.length > 0
      useEditor.setState({
        compiled: { ...st.compiled, elapsed: summary.elapsed ?? 0, seq: msg.seq, canonical: summary.canonical, summary: next, ...(summary.patch_count === 0 ? { glb: null, glbSeq: msg.seq } : {}) },
        status: msg.type === 'resolved' ? (failed ? 'error' : 'idle') : 'compiling',
        statusText: failed
          ? summary.errors.map((e) => `${e.component_id ?? ''}: ${e.message}`).join('; ')
          : msg.type === 'resolved'
            ? `${summary.patch_count} faces, STEP order verified in ${(summary.elapsed ?? 0).toFixed(2)} s`
            : 'Checking face order against the STEP file',
      })
      return
    }
    if (msg.type === 'keep_ins' && st.compiled.summary) {
      useEditor.setState({ compiled: { ...st.compiled, summary: { ...st.compiled.summary, keep_ins: msg.keep_ins as KeepInResult[], keep_in_meshes: msg.keep_in_meshes as KeepInMesh[] } } })
    }
  }
}

export const useEditor = create<EditorState>((set, get) => ({
  ir: null,
  geomVersion: 0,
  past: [],
  future: [],
  drag: null,
  selection: NO_SELECTION,
  tool: 'object',
  uiMode: 'sculpt',
  viewMode: 'auto',
  colorMode: 'component',
  softRadius: 0,
  chineWholeLine: true,
  paint: { rcs: 'RAM', aero: null, color: '#3f6fd8', lasso: false, mirror: true },
  calibrating: null,
  cropping: null,
  tracing: null,
  traceDialog: null,
  ringMenu: null,
  addingRing: null,
  viewKind: 'iso',
  viewTick: 0,
  compiled: { elapsed: 0, seq: -1, glbSeq: -1, canonical: false, summary: null, glb: null },
  status: 'offline',
  statusText: 'Connecting to the CAD server',
  lastAction: '',

  load(ir, label = 'Load design') {
    const s = get()
    set({
      ir,
      past: s.ir ? [...s.past, { label, ir: s.ir }].slice(-HISTORY_LIMIT) : [],
      future: [],
      geomVersion: s.geomVersion + 1,
      selection: NO_SELECTION,
      lastAction: label,
    })
    schedule(true)
  },

  mutate(label, recipe) {
    const s = get()
    if (!s.ir) return
    const next = produce(s.ir, recipe)
    if (next === s.ir) return
    const geom = geometryChanged(s.ir, next)
    set({ ir: next, past: [...s.past, { label, ir: s.ir }].slice(-HISTORY_LIMIT), future: [], geomVersion: s.geomVersion + (geom ? 1 : 0), lastAction: label })
    if (geom) schedule()
  },

  beginDrag(label) {
    const s = get()
    if (s.ir && !s.drag) set({ drag: { label, before: s.ir } })
  },

  dragMutate(recipe) {
    const s = get()
    if (!s.ir) return
    const next = produce(s.ir, recipe)
    if (next !== s.ir) set({ ir: next, geomVersion: s.geomVersion + (geometryChanged(s.ir, next) ? 1 : 0) })
  },

  endDrag() {
    const s = get()
    if (!s.drag || !s.ir) return
    const { label, before } = s.drag
    if (before === s.ir) {
      set({ drag: null })
      return
    }
    set({ drag: null, past: [...s.past, { label, ir: before }].slice(-HISTORY_LIMIT), future: [], lastAction: label })
    if (geometryChanged(before, s.ir)) schedule()
  },

  undo() {
    const s = get()
    const last = s.past[s.past.length - 1]
    if (!last || !s.ir) return
    set({ ir: last.ir, past: s.past.slice(0, -1), future: [{ label: last.label, ir: s.ir }, ...s.future], geomVersion: s.geomVersion + 1, lastAction: `Undo ${last.label}` })
    schedule()
  },

  redo() {
    const s = get()
    const next = s.future[0]
    if (!next || !s.ir) return
    set({ ir: next.ir, future: s.future.slice(1), past: [...s.past, { label: next.label, ir: s.ir }], geomVersion: s.geomVersion + 1, lastAction: `Redo ${next.label}` })
    schedule()
  },

  select(sel, keep = false) {
    set({ selection: keep ? { ...get().selection, ...sel } : { ...NO_SELECTION, ...sel } })
  },

  set(key, value) {
    set({ [key]: value } as Partial<EditorState>)
  },

  setPaint(p) {
    set({ paint: { ...get().paint, ...p } })
  },

  rebuild() {
    schedule(true)
  },
}))

// ------------------------------------------------------------------ selectors / helpers

export const isFresh = (s: EditorState) => s.compiled.glb !== null && s.compiled.glbSeq === s.geomVersion

/** Switch tool. A sculpt tool with nothing sculptable selected picks the first body, so handles show at once. */
export function pickTool(t: Tool) {
  const st = useEditor.getState()
  st.set('tool', t)
  if (t === 'paint' && st.colorMode === 'component') st.set('colorMode', 'rcs')
  // outlines are traced in a flat view, straight on
  if (t === 'trace' && st.viewKind === 'iso') useEditor.setState({ viewKind: 'top', viewTick: st.viewTick + 1 })
  if (t !== 'trace' && st.tracing) st.set('tracing', null)
  if (t !== 'station' && t !== 'vertex' && t !== 'crease') return
  const cur = st.ir?.components.find((c) => c.id === st.selection.componentId)
  const ok = cur && (cur.kind === 'fuselage' || (t === 'station' && cur.kind === 'lifting_surface'))
  if (ok) return
  const first = st.ir?.components.find((c) => c.kind === 'fuselage' && c.visible)
  if (first) st.select({ componentId: first.id })
}

export function findComponent(ir: AircraftDesignIR | null, id: string | null): Component | null {
  return ir?.components.find((c) => c.id === id) ?? null
}

export const allIds = (ir: AircraftDesignIR): string[] => [...ir.components.map((c) => c.id), ...ir.keep_ins.map((k) => k.id), ...ir.zone_rules.map((r) => r.rule_id), ...ir.blueprints.map((b) => b.id), ...(ir.traces ?? []).map((t) => t.id)]

// ------------------------------------------------------------------------------- REST

export async function fetchDefault(): Promise<AircraftDesignIR> {
  const r = await fetch(`${apiBase()}/default`)
  if (!r.ok) throw new Error(`server answered ${r.status}`)
  return r.json()
}

async function detail(r: Response): Promise<string> {
  try {
    const j = await r.json()
    const d = j.detail
    return Array.isArray(d) ? d.map((e: { loc?: string; message: string }) => (e.loc ? `${e.loc}: ` : '') + e.message).join('; ') : String(d ?? r.statusText)
  } catch {
    return r.statusText
  }
}

export async function exportZip(kind: 'bundle' | 'rcs' | 'openfoam' | 'structural', xAxis: 'aft' | 'forward', union: boolean): Promise<void> {
  const ir = useEditor.getState().ir
  if (!ir) return
  useEditor.setState({ statusText: `Exporting ${kind}` })
  const r = await fetch(`${apiBase()}/export`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ir, kind, x_axis: xAxis, union }) })
  if (!r.ok) throw new Error(await detail(r))
  download(await r.blob(), `aircraft_${kind}.zip`)
  useEditor.setState({ statusText: `Exported aircraft_${kind}.zip` })
}

export function download(blob: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 5000)
}

export async function upload<T>(path: string, files: Record<string, File | undefined>): Promise<T> {
  const fd = new FormData()
  for (const [k, f] of Object.entries(files)) if (f) fd.append(k, f)
  const r = await fetch(`${apiBase()}${path}`, { method: 'POST', body: fd })
  if (!r.ok) throw new Error(await detail(r))
  return r.json()
}

export async function postJson<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${apiBase()}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error(await detail(r))
  return r.json()
}

export async function validate(ir: unknown): Promise<{ ok: boolean; ir?: AircraftDesignIR; errors?: { loc: string; message: string }[] }> {
  const r = await fetch(`${apiBase()}/validate`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ir) })
  return r.json()
}
