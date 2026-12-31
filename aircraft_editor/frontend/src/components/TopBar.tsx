// Top bar: the Freeform Sculpt ↔ Parametric CAD pill, history, rebuild, views, file and export.

import { useRef, useState } from 'react'
import { download, exportZip, fetchDefault, isFresh, useEditor, validate } from '../state/store'
import type { ColorMode, ViewMode } from '../state/store'
import { Sel } from './fields'
import { setView } from './Viewport'

const btn = 'rounded px-2 py-1 text-[11px] bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-30 disabled:hover:bg-slate-800'

function ExportMenu({ close }: { close: () => void }) {
  const [xAxis, setXAxis] = useState<'aft' | 'forward'>('aft')
  const [union, setUnion] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const run = async (kind: 'bundle' | 'rcs' | 'openfoam' | 'structural') => {
    setBusy(kind)
    try {
      await exportZip(kind, xAxis, union)
      close()
    } catch (e) {
      useEditor.setState({ status: 'error', statusText: `Export failed: ${(e as Error).message}` })
    } finally {
      setBusy(null)
    }
  }
  const kinds: ['bundle' | 'rcs' | 'openfoam' | 'structural', string, string][] = [
    ['rcs', 'RCS solver (xband)', 'aircraft.step in metres + rcs_config.json: patch_count, body_names, face_tags'],
    ['openfoam', 'OpenFOAM / aero', 'wall_*.stl, engine_face.stl, nozzle_exit.stl + manifest.json with STEP face indices'],
    ['structural', 'Structural OML', 'Clean watertight oml.step and oml.brep + unit and axis sidecar for gmsh'],
    ['bundle', 'Everything', 'All three plus the design JSON and propulsion sidecars'],
  ]
  return (
    <div className="absolute right-0 top-full z-30 mt-1 w-[340px] rounded-lg border border-slate-700 bg-[#141c28] p-2 shadow-2xl">
      <div className="mb-2 flex items-center gap-2 text-[11px] text-slate-300">
        <span className="text-slate-500">+X points</span>
        <div className="w-24">
          <Sel value={xAxis} options={['aft', 'forward'] as const} onChange={setXAxis} />
        </div>
        <label className="flex cursor-pointer items-center gap-1" title="Fuse all bodies into one solid before tagging. Slow (about a minute); face tags survive through the boolean history.">
          <input type="checkbox" className="accent-sky-400" checked={union} onChange={(e) => setUnion(e.target.checked)} /> Boolean-union bodies
        </label>
      </div>
      {kinds.map(([kind, label, hint]) => (
        <button key={kind} disabled={busy !== null} onClick={() => run(kind)} className="flex w-full flex-col rounded px-2 py-1 text-left hover:bg-sky-500/15 disabled:opacity-40">
          <span className="text-[12px] text-slate-100">{busy === kind ? 'Exporting…' : label}</span>
          <span className="text-[10px] text-slate-500">{hint}</span>
        </button>
      ))}
      <div className="mt-1 px-2 text-[10px] leading-snug text-slate-500">Every export writes the STEP first, reads it back and tags the faces in that order, so the indices match what the solver reads.</div>
    </div>
  )
}

export function TopBar() {
  const ir = useEditor((s) => s.ir)
  const uiMode = useEditor((s) => s.uiMode)
  const viewMode = useEditor((s) => s.viewMode)
  const colorMode = useEditor((s) => s.colorMode)
  const setEditor = useEditor((s) => s.set)
  const past = useEditor((s) => s.past)
  const future = useEditor((s) => s.future)
  const status = useEditor((s) => s.status)
  const statusText = useEditor((s) => s.statusText)
  const fresh = useEditor(isFresh)
  const canonical = useEditor((s) => s.compiled.canonical)
  const [exporting, setExporting] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const st = useEditor.getState
  const empty = useEditor((s) => (s.ir?.components.length ?? 0) === 0)
  const dot = empty && status !== 'offline' ? 'bg-slate-500' : status === 'error' ? 'bg-rose-500' : status === 'offline' ? 'bg-slate-500' : status === 'compiling' || !fresh ? 'bg-amber-400 animate-pulse' : canonical ? 'bg-emerald-400' : 'bg-sky-400 animate-pulse'
  const text = empty && status !== 'offline' ? 'Empty design. Use + Add Component to start.' : status === 'error' || status === 'offline' ? statusText : !fresh ? 'Proxy preview · exact B-Rep rebuilding' : canonical ? statusText || 'B-Rep current · face indices verified' : 'B-Rep current · verifying STEP order'
  return (
    <div className="flex h-11 items-center gap-2 whitespace-nowrap border-b border-slate-800 bg-[#0f1620] px-3">
      <div className="mr-1 text-[13px] font-semibold tracking-tight text-slate-100">Aircraft Design Editor</div>
      <div className="flex rounded-full bg-slate-800 p-0.5 ring-1 ring-slate-700" title="Both modes edit the same parametric model (Tab)">
        {(
          [
            ['sculpt', 'Freeform Sculpt'],
            ['cad', 'Parametric CAD'],
          ] as const
        ).map(([id, label]) => (
          <button key={id} data-mode={id} onClick={() => setEditor('uiMode', id)} className={`rounded-full px-3 py-1 text-[12px] font-semibold transition ${uiMode === id ? (id === 'sculpt' ? 'bg-sky-500 text-slate-950' : 'bg-amber-400 text-slate-950') : 'text-slate-400 hover:text-slate-200'}`}>
            {label}
          </button>
        ))}
      </div>
      <div className="mx-1 h-5 w-px bg-slate-800" />
      <button className={btn} disabled={!past.length} title={past.length ? `Undo ${past[past.length - 1].label} (Ctrl+Z)` : 'Nothing to undo'} onClick={() => st().undo()}>
        ↶
      </button>
      <button className={btn} disabled={!future.length} title={future.length ? `Redo ${future[future.length - 1].label} (Ctrl+Shift+Z)` : 'Nothing to redo'} onClick={() => st().redo()}>
        ↷
      </button>
      <button className={`${btn} !bg-sky-500/20 !text-sky-200 ring-1 ring-sky-500/50`} title="Recompile the exact OCP B-Rep now, including keep-in checks (R)" onClick={() => st().rebuild()}>
        ⟳ Rebuild CAD
      </button>
      <div className="mx-1 h-5 w-px bg-slate-800" />
      <span className="hidden text-[10px] uppercase tracking-wider text-slate-500 2xl:inline">Show</span>
      <div className="w-[92px]">
        <Sel<ViewMode> value={viewMode} options={['auto', 'proxy', 'brep']} labels={{ auto: 'Auto', proxy: 'Proxy mesh', brep: 'Exact B-Rep' }} onChange={(v) => setEditor('viewMode', v)} />
      </div>
      <span className="hidden text-[10px] uppercase tracking-wider text-slate-500 2xl:inline">Colour</span>
      <div className="w-[96px]">
        <Sel<ColorMode> value={colorMode} options={['component', 'rcs', 'aero', 'paint']} labels={{ component: 'Component', rcs: 'RCS material', aero: 'Aero patch', paint: 'Paint colour' }} onChange={(v) => setEditor('colorMode', v)} />
      </div>
      <div className="flex gap-0.5">
        {(['iso', 'top', 'side', 'front'] as const).map((v) => (
          <button key={v} className={btn} title={`${v} view`} onClick={() => setView(v)}>
            {v[0].toUpperCase() + v.slice(1)}
          </button>
        ))}
      </div>
      <div className="ml-auto flex min-w-0 items-center gap-2">
        <div className="flex min-w-0 max-w-[330px] items-center gap-1.5 truncate text-[11px] text-slate-400" data-status={empty ? 'empty' : status === 'error' ? 'error' : !fresh ? 'stale' : canonical ? 'verified' : 'unverified'}>
          <span className={`h-2 w-2 shrink-0 rounded-full ${dot}`} />
          <span className="truncate" title={text}>{text}</span>
        </div>
        <button className={btn} title="Start an empty design" onClick={async () => { const d = await fetchDefault(); st().load({ ...d, name: 'Untitled design', components: [], keep_ins: [], zone_rules: [], blueprints: [], traces: [] }, 'New design') }}>
          New
        </button>
        <button className={btn} title="Load the built-in example aircraft with its keep-in volumes" onClick={async () => st().load(await fetchDefault(), 'Load example')}>
          Example
        </button>
        <button className={btn} title="Load an AircraftDesignIR .json" onClick={() => file.current?.click()}>
          Open
        </button>
        <button className={btn} title="Save the AircraftDesignIR as .json" disabled={!ir} onClick={() => ir && download(new Blob([JSON.stringify(ir, null, 2)], { type: 'application/json' }), `${ir.name.replace(/[^\w.-]+/g, '_') || 'aircraft'}.json`)}>
          Save
        </button>
        <div className="relative">
          <button className={`${btn} !bg-amber-400 !font-semibold !text-slate-950`} onClick={() => setExporting((v) => !v)}>
            Export ▾
          </button>
          {exporting && <ExportMenu close={() => setExporting(false)} />}
        </div>
      </div>
      <input
        ref={file}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={async (e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (!f) return
          try {
            const r = await validate(JSON.parse(await f.text()))
            if (!r.ok || !r.ir) throw new Error((r.errors ?? []).slice(0, 3).map((x) => `${x.loc}: ${x.message}`).join('; ') || 'not a valid design')
            st().load(r.ir, `Open ${f.name}`)
          } catch (err) {
            useEditor.setState({ status: 'error', statusText: `Could not open ${f.name}: ${(err as Error).message}` })
          }
        }}
      />
    </div>
  )
}
