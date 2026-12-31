// Trace dialog: the three views side by side, each on its own Cartesian plane.
//
// Opening a view shows its image already placed on the axes: the drawing is measured (ink extent),
// turned so the body runs along the horizontal axis, scaled from the real length or span, and put
// with the nose on the origin and the centre line on the axis. The outline is then clicked point
// by point on one side of the axis and mirrored to the other. The views are combined into one body.
import { useEffect, useMemo, useRef, useState } from 'react'
import { newBlueprint, uid } from '../ir/types'
import type { AircraftDesignIR, BlueprintReference, Component, TracePath, Vec2, Vec3 } from '../ir/types'
import { applyTracedSection, bounds, fullOutline, fuselageFromTraces, liftingFromTrace, mirrorPoint, tracedSection, segmentLengths, traceToWorld, worldToTrace } from '../geometry/trace'
import { SECTION_SHAPES, applySectionShape, type SectionShape } from '../state/edits'
import { allIds, pickTool, postJson, upload, useEditor } from '../state/store'
import { Btn, Chk, Num, Sel } from './fields'
import { alignNoseTail, alignWingtips, setDatum, setView } from './Viewport'

type View = TracePath['view']
type Role = NonNullable<TracePath['role']>
const VIEWS: View[] = ['top', 'side', 'front']
const AXES: Record<View, [string, string]> = { top: ['X (aft)', 'Y (starboard)'], side: ['X (aft)', 'Z (up)'], front: ['Y (starboard)', 'Z (up)'] }
const ROLES: Record<View, Role[]> = { top: ['body', 'wing'], side: ['body', 'fin'], front: ['section'] }
const ROLE_LABEL: Record<Role, string> = { body: 'Body outline', wing: 'Wing planform', fin: 'Fin outline', section: 'Body cross-section' }
const fmt = (m: number) => (Math.abs(m) >= 1 ? `${m.toFixed(3)} m` : `${(m * 1000).toFixed(0)} mm`)

const blueprintOf = (ir: AircraftDesignIR, v: View) => ir.blueprints.find((b) => b.view === v) ?? null
const traceOf = (ir: AircraftDesignIR, v: View, role: Role) => (ir.traces ?? []).find((t) => t.view === v && t.role === role) ?? null

// ---- image pixel <-> plane (metres), the same transform the 3D blueprint uses ----
function pxToPlane(b: BlueprintReference, [px, py]: Vec2): Vec2 {
  const a = ((b.rotation_deg ?? 0) * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a)
  const lx = (b.flip_h ? -1 : 1) * (px - b.image_size[0] / 2) * b.meters_per_pixel, ly = (b.flip_v ? -1 : 1) * (b.image_size[1] / 2 - py) * b.meters_per_pixel
  const [ou, ov] = worldToTrace(b.view, b.offset)
  return [c * lx - s * ly + ou, s * lx + c * ly + ov]
}
function planeToPx(b: BlueprintReference, [u, v]: Vec2): Vec2 {
  const a = ((b.rotation_deg ?? 0) * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a)
  const [ou, ov] = worldToTrace(b.view, b.offset)
  const du = u - ou, dv = v - ov
  const lx = c * du + s * dv, ly = -s * du + c * dv
  return [lx / b.meters_per_pixel / (b.flip_h ? -1 : 1) + b.image_size[0] / 2, b.image_size[1] / 2 - ly / b.meters_per_pixel / (b.flip_v ? -1 : 1)]
}
const setPlaneOffset = (b: BlueprintReference, ou: number, ov: number) => {
  b.offset = b.view === 'top' ? [ou, ov, b.offset[2]] : b.view === 'side' ? [ou, b.offset[1], ov] : [b.offset[0], ou, ov]
}

/**
 * Put the drawing on the axes from its measured extent. Top and side: forward end on the origin,
 * the middle of the drawing on the horizontal axis. Front: centred on both axes.
 */
function placeOnAxes(b: BlueprintReference) {
  const box = b.measured_box ?? [0, 0, b.image_size[0] - 1, b.image_size[1] - 1]
  setPlaneOffset(b, 0, 0)
  const pts = ([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]] as Vec2[]).map((p) => pxToPlane(b, p))
  const k = bounds(pts)
  setPlaneOffset(b, b.view === 'front' ? -(k.u0 + k.u1) / 2 : -k.u0, -(k.v0 + k.v1) / 2)
}

/** First placement of a view's image: turn, scale from the real size, then put it on the axes. */
function autoPlace(b: BlueprintReference, real: number | null) {
  const box = b.measured_box ?? [0, 0, b.image_size[0] - 1, b.image_size[1] - 1]
  const w = box[2] - box[0] + 1, h = box[3] - box[1] + 1
  // a top or side drawing that is taller than wide has its nose up: lay it along the X axis
  if (b.view !== 'front') b.rotation_deg = h > 1.15 * w ? 90 : 0
  const extent = b.view === 'front' ? w : Math.max(w, h)
  if (real && real > 0) {
    b.meters_per_pixel = real / extent
    b.real_dimension = b.view === 'front' ? 'span' : 'length'
    b.real_length_m = real
  }
  placeOnAxes(b)
}

// ------------------------------------------------------------------ one view on its plane

function ViewCanvas({ view, back }: { view: View; back: () => void }) {
  const ir = useEditor((s) => s.ir)!
  const mutate = useEditor((s) => s.mutate)
  const b = blueprintOf(ir, view)
  const [role, setRole] = useState<Role>(ROLES[view][0])
  const [mirror, setMirror] = useState(true)
  const [mode, setMode] = useState<'trace' | 'crop' | 'axis' | 'origin'>('trace')
  const [picks, setPicks] = useState<Vec2[]>([])
  const [hover, setHover] = useState<Vec2 | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [real, setReal] = useState<number | null>(b?.real_length_m ?? blueprintOf(ir, view === 'top' ? 'side' : 'top')?.real_length_m ?? null)
  const host = useRef<HTMLDivElement>(null)
  const file = useRef<HTMLInputElement>(null)
  const [size, setSize] = useState({ w: 900, h: 560 })
  const [cam, setCam] = useState({ cx: 6, cy: 0, s: 50 })
  const press = useRef<{ x: number; y: number; cx: number; cy: number; moved: boolean; point: number | null; box: Vec2 | null } | null>(null)
  const trace = traceOf(ir, view, role)
  const usesMirror = role === 'body' || role === 'section'
  const upB = (label: string, fn: (d: BlueprintReference) => void) => mutate(label, (d) => { const k = blueprintOf(d, view); if (k) fn(k) })

  useEffect(() => {
    const el = host.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    setSize({ w: el.clientWidth, h: el.clientHeight })
    return () => ro.disconnect()
  }, [])

  /** Extents the other views' body outlines give this view, drawn as guide lines so the views agree. */
  const guides = (): { u0?: number; u1?: number; v0?: number; v1?: number } => {
    const ext = (v: View, r: Role) => { const t = traceOf(ir, v, r); const f = t ? fullOutline(t) : []; return f.length >= 2 ? bounds(f) : null }
    const top = ext('top', 'body'), side = ext('side', 'body')
    if (view === 'top') return side ? { u0: side.u0, u1: side.u1 } : {}
    if (view === 'side') return top ? { u0: top.u0, u1: top.u1 } : {}
    return { ...(top ? { u0: top.v0, u1: top.v1 } : {}), ...(side ? { v0: side.v0, v1: side.v1 } : {}) }
  }

  /** Frame the whole image (or a default stretch of the axes). */
  const fit = (bp: BlueprintReference | null = b) => {
    const el = host.current
    const w = el?.clientWidth ?? size.w, h = el?.clientHeight ?? size.h
    if (!bp) {
      // no image: frame the stretch the other views already cover, or the real length
      const g = guides()
      const u0 = Math.min(g.u0 ?? 0, view === 'front' ? -2 : 0), u1 = Math.max(g.u1 ?? (view === 'front' ? 2 : real ?? 14), view === 'front' ? 2 : 1)
      const v0 = Math.min(g.v0 ?? -1.5, -1.5), v1 = Math.max(g.v1 ?? 1.5, 1.5)
      return setCam({ cx: (u0 + u1) / 2, cy: (v0 + v1) / 2, s: 0.86 * Math.min(w / (u1 - u0), h / (v1 - v0)) })
    }
    const k = bounds(([[0, 0], [bp.image_size[0], 0], [bp.image_size[0], bp.image_size[1]], [0, bp.image_size[1]]] as Vec2[]).map((p) => pxToPlane(bp, p)))
    setCam({ cx: (k.u0 + k.u1) / 2, cy: (k.v0 + k.v1) / 2, s: 0.92 * Math.min(w / Math.max(k.u1 - k.u0, 1e-6), h / Math.max(k.v1 - k.v0, 1e-6)) })
  }
  useEffect(() => { fit() }, [view, b?.image_url, size.w, size.h]) // eslint-disable-line react-hooks/exhaustive-deps

  const toScreen = ([u, v]: Vec2): Vec2 => [cam.s * (u - cam.cx) + size.w / 2, -cam.s * (v - cam.cy) + size.h / 2]
  const toPlane = (x: number, y: number): Vec2 => [(x - size.w / 2) / cam.s + cam.cx, -(y - size.h / 2) / cam.s + cam.cy]
  const local = (e: { clientX: number; clientY: number }): Vec2 => { const r = host.current!.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] }

  /** Measure the drawing in the image and place it on the axes. */
  const measureAndPlace = async (url: string, realSize: number | null) => {
    setBusy('Measuring the drawing…')
    try {
      const m = await postJson<{ box: [number, number, number, number] }>('/blueprint/measure', { image_url: url })
      upB('Place blueprint on axes', (d) => { d.measured_box = m.box; autoPlace(d, realSize) })
    } catch {
      upB('Place blueprint on axes', (d) => { d.measured_box = null; autoPlace(d, realSize) })
    } finally {
      setBusy(null)
      fit(blueprintOf(useEditor.getState().ir!, view))
    }
  }
  const setImage = async (url: string, imageSize: [number, number]) => {
    mutate(`Set ${view} view image`, (d) => {
      const k = blueprintOf(d, view)
      if (k) Object.assign(k, { image_url: url, image_size: imageSize, measured_box: null, rotation_deg: 0, flip_h: false, flip_v: false })
      else d.blueprints.push({ ...newBlueprint(uid(`${view}_view`, allIds(d)), view, url, imageSize), opacity: 0.6 })
    })
    await measureAndPlace(url, real)
  }
  const onFile = async (f: File | undefined) => {
    if (!f) return
    setBusy('Loading the image…')
    try {
      const r = await upload<{ image_url: string; image_size: [number, number] }>('/assets/blueprint', { image: f })
      await setImage(r.image_url, r.image_size)
    } catch (e) {
      setNote(`Could not load the image: ${(e as Error).message}`)
      setBusy(null)
    }
  }
  const crop = async (a: Vec2, c: Vec2) => {
    if (!b) return
    const px = [a, [c[0], a[1]] as Vec2, c, [a[0], c[1]] as Vec2].map((p) => planeToPx(b, toPlane(p[0], p[1])))
    const k = bounds(px)
    setBusy('Cutting out the view…')
    try {
      const r = await postJson<{ image_url: string; image_size: [number, number] }>('/blueprint/crop', { image_url: b.image_url, box: [Math.round(k.u0), Math.round(k.v0), Math.round(k.u1), Math.round(k.v1)] })
      await setImage(r.image_url, r.image_size)
    } catch (e) {
      setNote(`Could not cut out the view: ${(e as Error).message}`)
      setBusy(null)
    }
  }

  // ---- tracing ----
  const axisDist = (p: Vec2) => (view === 'front' ? p[0] : p[1])
  const snap = (p: Vec2, shift: boolean): Vec2 => {
    let q = p
    const last = trace?.points[trace.points.length - 1]
    if (shift && last) q = Math.abs(q[0] - last[0]) >= Math.abs(q[1] - last[1]) ? [q[0], last[1]] : [last[0], q[1]]
    // near the mirror axis a point lands exactly on it, so the two halves join cleanly
    if (usesMirror && mirror && Math.abs(axisDist(q)) * cam.s < 7) q = view === 'front' ? [0, q[1]] : [q[0], 0]
    // a cross-section's widest point sits on the horizontal axis
    else if (view === 'front' && Math.abs(q[1]) * cam.s < 7) q = [q[0], 0]
    return q
  }
  const addPoint = (p: Vec2) => {
    mutate('Trace point', (d) => {
      d.traces = d.traces ?? []
      let t = traceOf(d, view, role)
      if (!t) {
        t = { id: uid(`${view}_${role}`, allIds(d)), name: `${ROLE_LABEL[role]} (${view})`, view, points: [], closed: true, mirror: usesMirror && mirror, role, visible: true }
        d.traces.push(t)
      }
      t.mirror = usesMirror && mirror
      t.points.push(p)
    })
  }
  const upT = (label: string, fn: (t: TracePath) => void) => mutate(label, (d) => { const t = traceOf(d, view, role); if (t) fn(t) })
  useEffect(() => { if (trace && usesMirror && trace.mirror !== mirror) setMirror(trace.mirror) }, [trace?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT') return
      if (e.key === 'Backspace' || e.key === 'Delete') {
        e.stopPropagation()
        e.preventDefault()
        if (mode === 'trace') upT('Remove last trace point', (t) => void t.points.pop())
      } else if (e.key === 'Escape') {
        e.stopPropagation()
        if (mode !== 'trace') { setMode('trace'); setPicks([]) } else back()
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  })

  const down = (e: React.PointerEvent, point: number | null = null) => {
    if (e.button !== 0) return
    e.stopPropagation()
    host.current!.setPointerCapture(e.pointerId)
    const [x, y] = local(e)
    press.current = { x, y, cx: cam.cx, cy: cam.cy, moved: false, point, box: mode === 'crop' ? [x, y] : null }
    if (point !== null) useEditor.getState().beginDrag('Move trace point')
  }
  const [boxEnd, setBoxEnd] = useState<Vec2 | null>(null)
  const move = (e: React.PointerEvent) => {
    const [x, y] = local(e)
    setHover(toPlane(x, y))
    const p = press.current
    if (!p) return
    if (!p.moved && Math.hypot(x - p.x, y - p.y) < 4) return
    p.moved = true
    if (p.point !== null) {
      const q = snap(toPlane(x, y), e.shiftKey), i = p.point
      useEditor.getState().dragMutate((d) => { const t = traceOf(d, view, role); if (t) t.points[i] = q })
    } else if (p.box) setBoxEnd([x, y])
    else setCam((c) => ({ ...c, cx: p.cx - (x - p.x) / c.s, cy: p.cy + (y - p.y) / c.s }))
  }
  const up = (e: React.PointerEvent) => {
    const p = press.current
    press.current = null
    if (!p) return
    const [x, y] = local(e)
    if (p.point !== null) {
      useEditor.getState().endDrag()
      if (!p.moved && e.altKey) upT('Remove trace point', (t) => void t.points.splice(p.point!, 1))
      return
    }
    if (p.box) {
      setBoxEnd(null)
      setMode('trace')
      if (p.moved && Math.abs(x - p.x) > 12 && Math.abs(y - p.y) > 12) void crop(p.box, [x, y])
      return
    }
    if (p.moved) return // that was a pan
    const q = toPlane(x, y)
    if (mode === 'trace') return addPoint(snap(q, e.shiftKey))
    if (!b) return
    if (mode === 'origin') {
      upB('Set origin', (d) => setDatum(d, traceToWorld(view, q)))
      return setMode('trace')
    }
    // axis mode: nose then tail (top, side) or the two wingtips (front)
    const pts = [...picks, q]
    if (pts.length < 2) return setPicks(pts)
    setPicks([])
    setMode('trace')
    if (!(real && real > 0)) return setNote(view === 'front' ? 'Type the real span first.' : 'Type the real length first.')
    upB('Set axes from two points', (d) => {
      const [p0, p1] = pts.map((k) => traceToWorld(view, k)) as [Vec3, Vec3]
      if (view === 'front') alignWingtips(d, p0, p1, real)
      else {
        alignNoseTail(d, p0, p1, real)
        if (view === 'side') d.offset = [d.offset[0], d.offset[1], d.offset[2]]
      }
      d.real_dimension = view === 'front' ? 'span' : 'length'
      d.real_length_m = real
    })
  }
  const wheel = (e: React.WheelEvent) => {
    const [x, y] = local(e)
    const before = toPlane(x, y)
    const s = Math.min(Math.max(cam.s * Math.exp(-e.deltaY * 0.0015), 2), 20000)
    setCam({ s, cx: before[0] - (x - size.w / 2) / s, cy: before[1] + (y - size.h / 2) / s })
  }

  // ---- drawing ----
  const img = useMemo(() => {
    if (!b?.image_url) return null
    const o = toScreen(pxToPlane(b, [0, 0])), x = toScreen(pxToPlane(b, [1, 0])), y = toScreen(pxToPlane(b, [0, 1]))
    return `matrix(${x[0] - o[0]} ${x[1] - o[1]} ${y[0] - o[0]} ${y[1] - o[1]} ${o[0]} ${o[1]})`
  }, [b, cam, size]) // eslint-disable-line react-hooks/exhaustive-deps
  const origin = toScreen([0, 0])
  const step = [0.1, 0.5, 1, 5, 10].find((m) => m * cam.s >= 42) ?? 50
  const grid: { x?: number; y?: number; label: string }[] = []
  const lo = toPlane(0, size.h), hi = toPlane(size.w, 0)
  for (let u = Math.ceil(lo[0] / step) * step; u <= hi[0]; u += step) grid.push({ x: toScreen([u, 0])[0], label: `${+u.toFixed(2)}` })
  for (let v = Math.ceil(lo[1] / step) * step; v <= hi[1]; v += step) grid.push({ y: toScreen([0, v])[1], label: `${+v.toFixed(2)}` })
  const half = trace?.points ?? []
  const full = trace ? fullOutline({ view, points: half, mirror: usesMirror && trace.mirror }) : []
  const fullS = full.map(toScreen)
  const lens = segmentLengths(half, false)
  const ext = full.length ? bounds(full) : null
  const live = hover && mode === 'trace' ? snap(hover, false) : null
  const last = half[half.length - 1]
  const needReal = !(real && real > 0)

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-700 px-3 py-2">
        <Btn onClick={back}>← All views</Btn>
        <div className="text-[13px] font-semibold capitalize text-slate-100">{view} view</div>
        <div className="w-40"><Sel<Role> value={role} options={ROLES[view]} labels={ROLE_LABEL} onChange={setRole} /></div>
        {usesMirror && <Chk value={mirror} label={`mirror across the ${view === 'front' ? 'vertical' : 'horizontal'} axis`} onChange={(v) => { setMirror(v); upT('Toggle mirror', (t) => void (t.mirror = v)) }} />}
        <span className="text-[11px] text-slate-400">{view === 'front' ? 'Real span' : 'Real length'}</span>
        <div className="w-24"><Num value={real} min={0.001} step={0.1} digits={4} onChange={(v) => { setReal(v); if (b) void measureAndPlace(b.image_url, v) }} /></div>
        <span className="text-[11px] text-slate-500">m</span>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <Btn onClick={() => file.current?.click()}>{b ? 'Change image…' : 'Choose image…'}</Btn>
          {b && <Btn active={mode === 'crop'} onClick={() => setMode(mode === 'crop' ? 'trace' : 'crop')} title="For a sheet with several views: drag a box around this view only">Cut out this view</Btn>}
          {b && view !== 'front' && <Btn onClick={() => upB('Flip nose direction', (d) => { d.rotation_deg = ((d.rotation_deg ?? 0) + 180) % 360; placeOnAxes(d) })} title="Use when the tail ended up on the origin">Flip nose/tail</Btn>}
          {b && <Btn onClick={() => upB('Turn blueprint', (d) => { d.rotation_deg = ((d.rotation_deg ?? 0) + 90) % 360; placeOnAxes(d) })}>Turn 90°</Btn>}
          {b && <Btn active={mode === 'axis'} onClick={() => { setPicks([]); setMode(mode === 'axis' ? 'trace' : 'axis') }} title="Exact placement from two clicked points and the real size">{view === 'front' ? 'Click both wingtips' : 'Click nose, then tail'}</Btn>}
          {b && <Btn active={mode === 'origin'} onClick={() => setMode(mode === 'origin' ? 'trace' : 'origin')} title="Move the drawing so the clicked point sits on the origin">Set origin</Btn>}
          <Btn onClick={() => fit()}>Fit</Btn>
          <Btn tone="danger" disabled={!half.length} onClick={() => upT('Clear outline', (t) => void (t.points = []))}>Clear outline</Btn>
        </div>
        <input ref={file} type="file" accept="image/png,image/jpeg,image/webp,image/gif" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; void onFile(f) }} />
      </div>
      <div ref={host} data-trace-canvas={view} data-cam={`${cam.cx},${cam.cy},${cam.s}`} className="relative min-h-0 flex-1 touch-none overflow-hidden bg-[#0b1118]" style={{ cursor: mode === 'trace' ? 'crosshair' : mode === 'crop' ? 'cell' : 'copy' }} onPointerDown={(e) => down(e)} onPointerMove={move} onPointerUp={up} onPointerLeave={() => setHover(null)} onWheel={wheel} onContextMenu={(e) => e.preventDefault()}>
        <svg width={size.w} height={size.h} className="absolute inset-0 select-none">
          {b?.image_url && img && <image href={b.image_url} width={b.image_size[0]} height={b.image_size[1]} transform={img} opacity={0.9} preserveAspectRatio="none" style={{ pointerEvents: 'none' }} />}
          {grid.map((g, i) => (g.x !== undefined ? <line key={i} x1={g.x} x2={g.x} y1={0} y2={size.h} stroke="#38bdf8" strokeOpacity={0.13} /> : <line key={i} x1={0} x2={size.w} y1={g.y} y2={g.y} stroke="#38bdf8" strokeOpacity={0.13} />))}
          {grid.map((g, i) => (g.x !== undefined ? <text key={`t${i}`} x={g.x + 3} y={Math.min(Math.max(origin[1] + 12, 12), size.h - 4)} fontSize={10} fill="#7dd3fc">{g.label}</text> : <text key={`t${i}`} x={Math.min(Math.max(origin[0] + 4, 4), size.w - 30)} y={g.y! - 3} fontSize={10} fill="#7dd3fc">{g.label}</text>))}
          {/* the two axes divide the image: the outline is traced on one side and mirrored to the other */}
          <line x1={0} x2={size.w} y1={origin[1]} y2={origin[1]} stroke="#f43f5e" strokeWidth={1.5} />
          <line x1={origin[0]} x2={origin[0]} y1={0} y2={size.h} stroke="#22c55e" strokeWidth={1.5} />
          <text x={size.w - 8} y={origin[1] - 6} fontSize={11} fill="#fda4af" textAnchor="end">{AXES[view][0]} →</text>
          <text x={origin[0] + 6} y={14} fontSize={11} fill="#86efac">↑ {AXES[view][1]}</text>
          <circle cx={origin[0]} cy={origin[1]} r={4} fill="#fff" />
          <text x={origin[0] + 7} y={origin[1] + 24} fontSize={10} fill="#e2e8f0">{view === 'front' ? 'centre (0, 0)' : 'nose (0, 0)'}</text>
          {(() => { const g = guides(); return (
            <>
              {[g.u0, g.u1].map((u, i) => u !== undefined && <line key={`gu${i}`} x1={toScreen([u, 0])[0]} x2={toScreen([u, 0])[0]} y1={0} y2={size.h} stroke="#c084fc" strokeDasharray="2 6" />)}
              {[g.v0, g.v1].map((v, i) => v !== undefined && <line key={`gv${i}`} x1={0} x2={size.w} y1={toScreen([0, v])[1]} y2={toScreen([0, v])[1]} stroke="#c084fc" strokeDasharray="2 6" />)}
            </>
          ) })()}
          {b?.measured_box && (() => { const c = ([[b.measured_box[0], b.measured_box[1]], [b.measured_box[2], b.measured_box[1]], [b.measured_box[2], b.measured_box[3]], [b.measured_box[0], b.measured_box[3]]] as Vec2[]).map((p) => toScreen(pxToPlane(b, p))); return <polygon points={c.map((p) => p.join(',')).join(' ')} fill="none" stroke="#f87171" strokeOpacity={0.5} strokeDasharray="4 4" /> })()}
          {fullS.length > 1 && <polygon points={fullS.map((p) => p.join(',')).join(' ')} fill="#facc15" fillOpacity={0.12} stroke="#facc15" strokeOpacity={0.55} strokeDasharray="6 4" />}
          {half.length > 1 && <polyline points={half.map(toScreen).map((p) => p.join(',')).join(' ')} fill="none" stroke="#fde047" strokeWidth={2} />}
          {live && last && <line x1={toScreen(last)[0]} y1={toScreen(last)[1]} x2={toScreen(live)[0]} y2={toScreen(live)[1]} stroke="#fde047" strokeDasharray="3 3" />}
          {lens.map((l, i) => { const a = toScreen(half[i]), c = toScreen(half[i + 1]); return <text key={i} x={(a[0] + c[0]) / 2 + 5} y={(a[1] + c[1]) / 2 - 5} fontSize={10} fill="#fef9c3" stroke="#0b1118" strokeWidth={3} paintOrder="stroke">{fmt(l)}</text> })}
          {half.map((p, i) => { const s = toScreen(p); return <circle key={i} cx={s[0]} cy={s[1]} r={5} fill={i === 0 ? '#ffffff' : '#fde047'} stroke="#0b1118" style={{ cursor: 'grab' }} onPointerDown={(e) => down(e, i)} /> })}
          {usesMirror && trace?.mirror && half.map((p, i) => { const s = toScreen(mirrorPoint(view, p)); return <circle key={`m${i}`} cx={s[0]} cy={s[1]} r={3} fill="#facc15" fillOpacity={0.5} style={{ pointerEvents: 'none' }} /> })}
          {picks.map((p, i) => { const s = toScreen(p); return <circle key={`p${i}`} cx={s[0]} cy={s[1]} r={6} fill="#f472b6" /> })}
          {boxEnd && press.current?.box && <rect x={Math.min(press.current.box[0], boxEnd[0])} y={Math.min(press.current.box[1], boxEnd[1])} width={Math.abs(boxEnd[0] - press.current.box[0])} height={Math.abs(boxEnd[1] - press.current.box[1])} fill="#22d3ee" fillOpacity={0.12} stroke="#22d3ee" />}
        </svg>
        {!b && <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-[13px] text-slate-400">Choose the {view} view image, or trace on the empty grid.</div>}
        <div className="pointer-events-none absolute bottom-2 left-2 rounded bg-slate-900/85 px-2 py-1 text-[11px] tabular-nums text-slate-200 ring-1 ring-slate-700">
          {live ? `${AXES[view][0][0]} ${live[0].toFixed(3)}  ${AXES[view][1][0]} ${live[1].toFixed(3)} m` : 'move over the plane'}
          {live && last ? ` · segment ${fmt(Math.hypot(live[0] - last[0], live[1] - last[1]))}` : ''}
          {ext ? ` · outline ${fmt(ext.u1 - ext.u0)} × ${fmt(ext.v1 - ext.v0)}` : ''}
        </div>
        <div className="pointer-events-none absolute left-2 top-2 max-w-[60%] rounded bg-slate-900/85 px-2 py-1 text-[11px] leading-snug text-amber-100 ring-1 ring-slate-700">
          {busy ?? (mode === 'crop' ? 'Drag a box around this view on the sheet.' : mode === 'axis' ? (view === 'front' ? `Click wingtip ${picks.length + 1} of 2.` : picks.length ? 'Now click the tail end.' : 'Click the nose tip.') : mode === 'origin' ? `Click the point that should be the origin (${view === 'front' ? 'centre of the nose' : 'nose tip'}).` : usesMirror && mirror ? `Click along one side of the ${view === 'front' ? 'vertical' : 'horizontal'} axis, from one end to the other. The other side is mirrored. Points near the axis land on it.` : 'Click around the outline. It closes itself back to the first point.')}
          {needReal && b && !busy ? ` Type the ${view === 'front' ? 'real span' : 'real length'} above for true scale.` : ''}
          {note ? ` ${note}` : ''}
        </div>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------ overview and build

type Shape = SectionShape | 'traced'

/** Build (or rebuild) the parts the outlines describe. Returns what was built, for the message line. */
function buildFromTraces(shape: Shape): string {
  const st = useEditor.getState()
  const ir = st.ir!
  const top = traceOf(ir, 'top', 'body'), side = traceOf(ir, 'side', 'body'), front = traceOf(ir, 'front', 'section')
  const ok = (t: TracePath | null) => !!t && fullOutline(t).length >= 3
  const made: string[] = []
  let bodyId: string | null = null
  st.mutate('Build from traced outlines', (d) => {
    const put = (name: string, make: (id: string) => Component | null) => {
      const old = d.components.find((c) => c.name === name)
      const c = make(old?.id ?? uid(name === 'Traced body' ? 'body' : name === 'Traced wing' ? 'wing' : 'fin', allIds(d)))
      if (!c) return null
      c.name = name
      if (old) d.components[d.components.indexOf(old)] = c
      else d.components.push(c)
      made.push(name.toLowerCase())
      return c
    }
    if (ok(top) || ok(side)) {
      const body = put('Traced body', (id) => {
        const f = fuselageFromTraces(id, ok(top) ? top : null, ok(side) ? side : null)
        if (!f) return null
        const sec = shape === 'traced' && ok(front) ? tracedSection(fullOutline(front!), f.n_vertices_per_ring) : null
        if (sec) applyTracedSection(f, sec.shape, sec.sharp)
        else applySectionShape(f, null, shape === 'traced' ? 'circle' : shape)
        return f
      })
      bodyId = body?.id ?? null
    }
    const wing = traceOf(d, 'top', 'wing'), fin = traceOf(d, 'side', 'fin')
    if (ok(wing)) put('Traced wing', (id) => liftingFromTrace(id, wing!))
    if (ok(fin)) put('Traced fin', (id) => liftingFromTrace(id, fin!))
  })
  if (bodyId) useEditor.getState().select({ componentId: bodyId })
  return made.join(', ')
}

export function TraceDialog() {
  const open = useEditor((s) => s.traceDialog)
  const ir = useEditor((s) => s.ir)
  const setEditor = useEditor((s) => s.set)
  const [picked, setShape] = useState<Shape | null>(null)
  const [note, setNote] = useState<string | null>(null)
  if (!open || !ir) return null
  const close = () => setEditor('traceDialog', null)
  const has = (v: View, r: Role) => { const t = traceOf(ir, v, r); return !!t && fullOutline(t).length >= 3 }
  const canBuild = has('top', 'body') || has('side', 'body')
  // a traced front outline is used unless another shape is picked
  const shape: Shape = picked ?? (has('front', 'section') ? 'traced' : 'circle')
  const shapes: Shape[] = [...SECTION_SHAPES.map((s) => s.id), 'traced']
  const labels = { ...Object.fromEntries(SECTION_SHAPES.map((s) => [s.id, s.label])), traced: 'Traced front outline' } as Record<Shape, string>
  return (
    <div className="absolute inset-0 z-40 flex items-center justify-center bg-black/60 p-4" data-trace-dialog>
      <div className="flex h-full max-h-[900px] w-full max-w-[1500px] flex-col overflow-hidden rounded-lg border border-slate-700 bg-[#101822] shadow-2xl">
        {open.view ? (
          <ViewCanvas key={open.view} view={open.view} back={() => setEditor('traceDialog', { view: null })} />
        ) : (
          <>
            <div className="flex items-center gap-3 border-b border-slate-700 px-4 py-2">
              <div className="text-[14px] font-semibold text-slate-100">Trace the blueprint</div>
              <div className="text-[11px] text-slate-400">Open each view, trace its outline on the axes, then build the 3D body.</div>
              <div className="ml-auto"><Btn onClick={close}>Close</Btn></div>
            </div>
            <div className="grid min-h-0 flex-1 grid-cols-3 gap-3 p-4">
              {VIEWS.map((v) => {
                const b = blueprintOf(ir, v)
                const done = ROLES[v].filter((r) => has(v, r))
                return (
                  <button key={v} data-trace-view={v} onClick={() => setEditor('traceDialog', { view: v })} className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-slate-700 bg-slate-900/60 text-left hover:border-sky-400">
                    <div className="flex items-center gap-2 border-b border-slate-700 px-3 py-2">
                      <span className="text-[13px] font-semibold capitalize text-slate-100">{v} view</span>
                      <span className="text-[10px] text-slate-500">{AXES[v].join(' · ')}</span>
                      <span className={`ml-auto rounded px-1.5 py-px text-[10px] ${done.length ? 'bg-emerald-500/20 text-emerald-200' : 'bg-slate-700 text-slate-300'}`}>{done.length ? `traced: ${done.map((r) => ROLE_LABEL[r].toLowerCase()).join(', ')}` : 'not traced'}</span>
                    </div>
                    <div className="relative min-h-0 flex-1 bg-[#0b1118]">
                      {b?.image_url ? <img src={b.image_url} alt="" className="absolute inset-0 h-full w-full object-contain opacity-80" /> : <div className="absolute inset-0 flex items-center justify-center text-[12px] text-slate-500">No image yet</div>}
                    </div>
                    <div className="border-t border-slate-700 px-3 py-2 text-[11px] text-slate-300">
                      {v === 'top' ? 'Widths of the body, and the wing planform.' : v === 'side' ? 'Heights of the body, and the fin.' : 'Cross-section shape of the body.'}
                      {b?.real_length_m ? ` Scaled to ${b.real_length_m} m ${v === 'front' ? 'span' : 'length'}.` : b ? ' Not scaled yet.' : ''}
                    </div>
                  </button>
                )
              })}
            </div>
            <div className="flex flex-wrap items-center gap-3 border-t border-slate-700 px-4 py-3">
              <span className="text-[11px] text-slate-300">Section shape</span>
              <div className="w-48"><Sel<Shape> value={shape} options={shapes} labels={labels} onChange={setShape} /></div>
              <Btn active disabled={!canBuild} onClick={() => {
                const made = buildFromTraces(shape)
                if (!made) return setNote('Trace the body outline in the top or side view first.')
                close()
                pickTool('object')
                setView('iso')
              }}>Build 3D model</Btn>
              <span className="text-[11px] text-slate-400">
                {note ?? (canBuild ? `${has('top', 'body') && has('side', 'body') ? 'Top and side outlines set widths and heights.' : 'Only one body outline so far: the other dimension follows it. Trace the other view for the real shape.'}${shape === 'traced' && !has('front', 'section') ? ' No front outline yet, so the section will be round.' : ''}` : 'Nothing traced yet.')}
              </span>
              <div className="ml-auto"><Btn onClick={() => { close(); pickTool('trace') }} title="The earlier way: click outlines directly in the 3D viewport's flat views">Trace in the 3D viewport instead</Btn></div>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
