// Bottom action dock: select / sculpt tools, the Add Component menu and the paint controls.

import { useRef, useState } from 'react'
import { AERO_PATCH_TYPES, RCS_MATERIALS, newAttachment, newBlueprint, newFuselage, newKeepIn, newLifting, newRule, newShapedFuselage, uid } from '../ir/types'
import type { AeroPatchType, AircraftDesignIR, PropulsionImport, RcsMaterial, Vec3 } from '../ir/types'
import { paintAnchors } from '../state/edits'
import { allIds, findComponent, pickTool, upload, useEditor } from '../state/store'
import type { Tool } from '../state/store'
import { AERO_COLORS, RCS_COLORS } from './Viewport'

const TOOLS: { id: Tool; label: string; key: string; hint: string }[] = [
  { id: 'object', label: 'Object', key: '1', hint: 'Select and move whole components, keep-ins and blueprints' },
  { id: 'station', label: 'Station Loop', key: '2', hint: 'Slide and resize fuselage rings, pull wing planform nodes' },
  { id: 'vertex', label: '3D Vertex', key: '3', hint: 'Sculpt loop vertices in the station plane' },
  { id: 'crease', label: 'Edge / Chine Crease', key: '4', hint: 'Click a loop vertex to toggle sharp (C0) or smooth (G2)' },
  { id: 'paint', label: 'Face Zone Paint', key: '5', hint: 'Tag B-Rep faces with RCS materials and aero patch types' },
  { id: 'trace', label: 'Trace Outline', key: '6', hint: 'Open the three views, trace each outline on its axes with mirroring, then build the 3D body' },
]

const fail = (what: string, e: unknown) => useEditor.setState({ status: 'error', statusText: `${what}: ${(e as Error).message}` })

function AddMenu({ close }: { close: () => void }) {
  const image = useRef<HTMLInputElement>(null)
  const engine = useRef<HTMLInputElement>(null)
  const add = (label: string, fn: (ir: AircraftDesignIR, id: (p: string) => string) => Partial<ReturnType<typeof useEditor.getState>['selection']>) => {
    const st = useEditor.getState()
    let sel: Partial<typeof st.selection> = {}
    st.mutate(label, (ir) => {
      sel = fn(ir, (p) => uid(p, allIds(ir)))
    })
    st.select(sel)
    close()
  }
  const hostId = (ir: AircraftDesignIR): string | null => {
    const cur = findComponent(ir, useEditor.getState().selection.componentId)
    return (cur && cur.kind !== 'attachment' ? cur : ir.components.find((c) => c.kind === 'fuselage'))?.id ?? null
  }
  const items: [string, string, () => void][] = [
    ['Fuselage (tapered)', 'Pointed nose, round sections', () => add('Add fuselage', (ir, id) => { const c = newFuselage(id('fuselage'), 'fuselage', [0, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Cylinder body', 'Constant round section; scale stations to taper', () => add('Add cylinder body', (ir, id) => { const c = newShapedFuselage(id('cylinder'), 'cylinder', [0, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Diamond tube', 'Four flat facets with sharp edges', () => add('Add diamond tube', (ir, id) => { const c = newShapedFuselage(id('diamond_tube'), 'diamond_tube', [0, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Chined body', 'Lens section with sharp side chines', () => add('Add chined body', (ir, id) => { const c = newShapedFuselage(id('chined_body'), 'chined_body', [0, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Rounded-box body', 'Flat sides, rounded corners', () => add('Add rounded-box body', (ir, id) => { const c = newShapedFuselage(id('box_tube'), 'box_tube', [0, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Main Wing', 'Mirrored lifting surface', () => add('Add main wing', (ir, id) => { const c = newLifting(id('wing'), 'wing', [5, 0.6, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Taileron / Stabilizer', 'All-moving tail surface', () => add('Add stabilizer', (ir, id) => { const c = newLifting(id('tail'), 'tail', [10.5, 0.6, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Nacelle / Intake', 'Duct with a tagged engine face, snapped to a parent', () => add('Add intake', (ir, id) => { const c = newAttachment(id('intake'), 'intake', hostId(ir), [4, 0.9, -0.1]); ir.components.push(c); return { componentId: c.id } })],
    ['Nozzle', 'Duct opening aft with a tagged nozzle exit', () => add('Add nozzle', (ir, id) => { const c = newAttachment(id('nozzle'), 'nozzle', hostId(ir), [12, 0, 0]); ir.components.push(c); return { componentId: c.id } })],
    ['Canopy', 'Small body tagged as canopy', () => add('Add canopy', (ir, id) => { const c = newFuselage(id('canopy'), 'canopy', [2.6, 0, 0.55]); ir.components.push(c); return { componentId: c.id } })],
    ['Pod', 'External store or sensor pod', () => add('Add pod', (ir, id) => { const c = newFuselage(id('pod'), 'pod', [5, 2.5, -0.5]); ir.components.push(c); return { componentId: c.id } })],
    ['Antenna / Gear', 'Blade antenna on the selected body', () => add('Add antenna', (ir, id) => { const c = newAttachment(id('antenna'), 'antenna', hostId(ir), [6, 0, 0.7]); c.snap_to_parent_surface = true; ir.components.push(c); return { componentId: c.id } })],
    ['Keep-In Volume', 'Box or cylinder that must stay inside the skin', () => add('Add keep-in volume', (ir, id) => { const k = newKeepIn(id('keepin'), [5, 0, 0]); ir.keep_ins.push(k); return { keepInId: k.id } })],
    ['Zone rule: station range', 'Tag a band of a body between two stations', () => add('Add station-range rule', (ir, id) => { const r = newRule(id('zone'), { selector_type: 'station_range', label: 'Station band', component_id: hostId(ir), range: [0, 1], rcs_material: 'RAM', color: '#3f6fd8' }); ir.zone_rules.push(r); return { ruleId: r.rule_id } })],
    ['Zone rule: chord range', 'Tag a chordwise strip of a wing', () => add('Add chord-range rule', (ir, id) => { const w = ir.components.find((c) => c.kind === 'lifting_surface'); const r = newRule(id('zone'), { selector_type: 'chord_range', label: 'Chord strip', component_id: w?.id ?? null, range: [0, 0.1], rcs_material: 'RAM', color: '#3f6fd8' }); ir.zone_rules.push(r); return { ruleId: r.rule_id } })],
    ['Blueprint Reference…', 'Top, side or front image with ruler calibration', () => image.current?.click()],
    ['Import Propulsion STEP + Sidecar…', 'Pick the .step with its manifest.json and tags.json', () => engine.current?.click()],
  ]
  return (
    <div className="absolute bottom-full left-0 z-30 mb-2 max-h-[70vh] w-80 overflow-y-auto rounded-lg border border-slate-700 bg-[#141c28] p-1 shadow-2xl">
      {items.map(([label, hint, run]) => (
        <button key={label} onClick={run} className="flex w-full flex-col rounded px-2 py-1 text-left hover:bg-sky-500/15">
          <span className="text-[12px] text-slate-100">{label}</span>
          <span className="text-[10px] text-slate-500">{hint}</span>
        </button>
      ))}
      <input
        ref={image}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/gif"
        className="hidden"
        onChange={async (e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (!f) return
          try {
            const r = await upload<{ image_url: string; image_size: [number, number] }>('/assets/blueprint', { image: f })
            const name = f.name.toLowerCase()
            const view = name.includes('side') ? 'side' : name.includes('front') ? 'front' : 'top'
            add('Add blueprint', (ir, id) => { const b = newBlueprint(id('blueprint'), view, r.image_url, r.image_size); ir.blueprints.push(b); return { blueprintId: b.id } })
          } catch (err) {
            fail('Blueprint upload', err)
            close()
          }
        }}
      />
      <input
        ref={engine}
        type="file"
        multiple
        accept=".step,.stp,.json"
        className="hidden"
        onChange={async (e) => {
          const files = [...(e.target.files ?? [])]
          e.target.value = ''
          const step = files.find((f) => /\.(step|stp)$/i.test(f.name))
          if (!step) return fail('Propulsion import', new Error('select the .step file (plus manifest.json and tags.json)'))
          const json = files.filter((f) => /\.json$/i.test(f.name))
          const tags = json.find((f) => /tag/i.test(f.name))
          const manifest = json.find((f) => /manifest/i.test(f.name)) ?? json.find((f) => f !== tags)
          useEditor.setState({ statusText: `Reading ${step.name}` })
          try {
            const imp = await upload<PropulsionImport>('/import/propulsion', { step, manifest, tags })
            add('Import propulsion', (ir, id) => {
              const c = newAttachment(id('engine'), 'propulsion', hostId(ir), [0, 0, 0])
              c.name = step.name.replace(/\.(step|stp)$/i, '')
              c.propulsion = imp
              c.mirror_pair = false
              ir.components.push(c)
              return { componentId: c.id }
            })
          } catch (err) {
            fail('Propulsion import', err)
            close()
          }
        }}
      />
    </div>
  )
}

function PaintControls() {
  const paint = useEditor((s) => s.paint)
  const setPaint = useEditor((s) => s.setPaint)
  const faces = useEditor((s) => s.selection.faces)
  const apply = () => {
    const st = useEditor.getState()
    const all = st.compiled.summary?.faces ?? []
    const picked = faces.map((i) => all[i]).filter(Boolean)
    if (!picked.length) return
    const sided: Vec3[] = picked.filter((f) => f.side !== 'center').map((f) => f.anchor)
    const centre: Vec3[] = picked.filter((f) => f.side === 'center').map((f) => f.anchor)
    st.mutate(`Paint ${picked.length} faces`, (d) => {
      // a mirrored anchor of a centre-line face would land on a different face of the same body
      if (st.paint.mirror) {
        paintAnchors(d, sided, st.paint.rcs, st.paint.aero, st.paint.color, true)
        paintAnchors(d, centre, st.paint.rcs, st.paint.aero, st.paint.color, false)
      } else paintAnchors(d, [...sided, ...centre], st.paint.rcs, st.paint.aero, st.paint.color, false)
    })
    st.select({ componentId: st.selection.componentId }) // drop the highlight so the new tags show
  }
  const chip = 'rounded px-1.5 py-0.5 text-[10px] font-semibold ring-1 transition'
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-800 px-3 py-1.5">
      <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">RCS</span>
      <div className="flex gap-1">
        {([null, ...RCS_MATERIALS] as (RcsMaterial | null)[]).map((m) => (
          <button key={m ?? 'none'} onClick={() => setPaint({ rcs: m, ...(m ? { color: RCS_COLORS[m] } : {}) })} className={`${chip} ${paint.rcs === m ? 'ring-white' : 'opacity-60 ring-transparent hover:opacity-100'}`} style={{ background: m ? RCS_COLORS[m] : '#1e293b', color: m ? '#0b1017' : '#94a3b8' }}>
            {m ?? 'keep'}
          </button>
        ))}
      </div>
      <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Aero patch</span>
      <div className="flex gap-1">
        {([null, ...AERO_PATCH_TYPES] as (AeroPatchType | null)[]).map((m) => (
          <button key={m ?? 'none'} onClick={() => setPaint({ aero: m })} className={`${chip} ${paint.aero === m ? 'ring-white' : 'opacity-60 ring-transparent hover:opacity-100'}`} style={{ background: m ? AERO_COLORS[m] : '#1e293b', color: m ? '#0b1017' : '#94a3b8' }}>
            {m ?? 'keep'}
          </button>
        ))}
      </div>
      <input type="color" value={paint.color} title="Paint colour (Paint colour mode)" className="h-5 w-7 cursor-pointer rounded bg-transparent" onChange={(e) => setPaint({ color: e.target.value })} />
      <label className="flex cursor-pointer items-center gap-1 text-[11px] text-slate-300" title="Also tag the matching face on the other side (y → −y)">
        <input type="checkbox" className="accent-sky-400" checked={paint.mirror} onChange={(e) => setPaint({ mirror: e.target.checked })} /> Mirror
      </label>
      <div className="flex overflow-hidden rounded ring-1 ring-slate-700">
        {([['Click', false], ['Lasso', true]] as const).map(([label, on]) => (
          <button key={label} onClick={() => setPaint({ lasso: on })} className={`px-2 py-0.5 text-[11px] ${paint.lasso === on ? 'bg-sky-500 text-slate-950' : 'bg-slate-800 text-slate-300 hover:bg-slate-700'}`}>
            {label}
          </button>
        ))}
      </div>
      <button disabled={!faces.length || (paint.rcs == null && paint.aero == null)} onClick={apply} className="rounded bg-amber-400 px-2 py-0.5 text-[11px] font-semibold text-slate-950 disabled:opacity-30">
        Apply to {faces.length} selected face{faces.length === 1 ? '' : 's'}
      </button>
      <span className="text-[10px] text-slate-500">
        {paint.lasso ? 'Drag a lasso around faces (Shift adds), middle mouse orbits. ' : 'Click a face to tag it; Shift-click collects faces. '}
        Each stroke is saved as a 3D anchor point on the skin, not as a face number.
      </span>
    </div>
  )
}

export function BottomDock() {
  const tool = useEditor((s) => s.tool)
  const setEditor = useEditor((s) => s.set)
  const chineWholeLine = useEditor((s) => s.chineWholeLine)
  const [adding, setAdding] = useState(false)
  return (
    <div className="border-t border-slate-800 bg-[#0f1620]">
      <div className="flex items-center gap-3 whitespace-nowrap px-3 py-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Select / Sculpt</span>
        <div className="flex gap-1">
          {TOOLS.map((t) => (
            <button key={t.id} title={`${t.hint} (${t.key})`} onClick={() => (t.id === 'trace' ? useEditor.getState().set('traceDialog', { view: null }) : pickTool(t.id))} className={`rounded-md px-2.5 py-1 text-[12px] transition ${tool === t.id ? 'bg-sky-500 font-semibold text-slate-950' : 'bg-slate-800 text-slate-200 hover:bg-slate-700'}`}>
              {t.label}
              <span className={`ml-1.5 text-[9px] ${tool === t.id ? 'text-slate-800' : 'text-slate-500'}`}>{t.key}</span>
            </button>
          ))}
        </div>
        {tool === 'crease' && (
          <label className="flex cursor-pointer items-center gap-1 text-[11px] text-slate-300" title="Toggle the same loop vertex on every station, which makes a continuous chine line">
            <input type="checkbox" className="accent-sky-400" checked={chineWholeLine} onChange={(e) => setEditor('chineWholeLine', e.target.checked)} /> Whole chine line
          </label>
        )}
        <div className="relative ml-auto">
          <button onClick={() => setAdding((v) => !v)} className={`rounded-md px-3 py-1 text-[12px] font-semibold ${adding ? 'bg-emerald-400 text-slate-950' : 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50 hover:bg-emerald-500/30'}`}>
            + Add Component
          </button>
          {adding && <AddMenu close={() => setAdding(false)} />}
        </div>
      </div>
      {tool === 'paint' && <PaintControls />}
    </div>
  )
}
