// Left panel: component hierarchy with symmetry mirrors, keep-in volumes (X-ray toggle,
// live interference status), blueprint layers, zone rules and the resolved face table.

import type { AircraftDesignIR, Component } from '../ir/types'
import { removeEntity } from '../state/edits'
import { isFresh, useEditor } from '../state/store'
import { Btn, Section } from './fields'
import { AERO_COLORS, RCS_COLORS, componentColor } from './Viewport'

const ROLE_ICON: Record<string, string> = { fuselage: '▰', nacelle: '◉', pod: '⬭', canopy: '◓', wing: '◢', tail: '◣', canard: '◤', vertical_tail: '◥', intake: '⊂', nozzle: '⊃', antenna: '⟂', landing_gear: '◎', propulsion: '✦', generic: '▢' }

function roleOf(c: Component): string {
  return c.kind === 'attachment' ? c.part_type : c.body_role
}

function Eye({ on, toggle }: { on: boolean; toggle: () => void }) {
  return (
    <button
      className={`w-4 text-[11px] ${on ? 'text-slate-300' : 'text-slate-600'} hover:text-white`}
      title={on ? 'Hide' : 'Show'}
      onClick={(e) => {
        e.stopPropagation()
        toggle()
      }}
    >
      {on ? '●' : '○'}
    </button>
  )
}

function TreeRow({ c, ir, depth }: { c: Component; ir: AircraftDesignIR; depth: number }) {
  const selected = useEditor((s) => s.selection.componentId === c.id)
  const select = useEditor((s) => s.select)
  const mutate = useEditor((s) => s.mutate)
  const error = useEditor((s) => s.compiled.summary?.errors.find((e) => e.component_id === c.id))
  const kids = ir.components.filter((k) => k.kind === 'attachment' && k.parent_id === c.id)
  const mirrored = c.kind === 'lifting_surface' ? c.symmetry_y : c.kind === 'attachment' ? c.mirror_pair : false
  return (
    <>
      <div
        className={`group flex cursor-pointer items-center gap-1.5 rounded px-1 py-[3px] text-[12px] ${selected ? 'bg-sky-500/20 text-sky-100 ring-1 ring-sky-500/50' : 'text-slate-300 hover:bg-slate-800'}`}
        style={{ paddingLeft: 4 + depth * 14 }}
        onClick={() => select({ componentId: c.id })}
      >
        <Eye on={c.visible} toggle={() => mutate(c.visible ? `Hide ${c.name}` : `Show ${c.name}`, (d) => void (d.components.find((k) => k.id === c.id)!.visible = !c.visible))} />
        <span className="w-4 text-center" style={{ color: componentColor(ir, c.id) }}>
          {ROLE_ICON[roleOf(c)] ?? '▢'}
        </span>
        <span className="flex-1 truncate">{c.name}</span>
        {error && (
          <span className="text-rose-400" title={error.message}>
            ⚠
          </span>
        )}
        <span className="text-[9px] uppercase tracking-wide text-slate-500">{roleOf(c).replace('_', ' ')}</span>
        <button
          className="hidden text-slate-500 hover:text-rose-400 group-hover:block"
          title="Delete"
          onClick={(e) => {
            e.stopPropagation()
            mutate(`Delete ${c.name}`, (d) => removeEntity(d, c.id))
          }}
        >
          ✕
        </button>
      </div>
      {mirrored && (
        <div className="flex items-center gap-1.5 py-[1px] text-[10px] text-slate-500" style={{ paddingLeft: 26 + depth * 14 }}>
          <span>⇋</span> mirror (port side, y → −y)
        </div>
      )}
      {c.kind === 'fuselage' && c.symmetry_y && (
        <div className="flex items-center gap-1.5 py-[1px] text-[10px] text-slate-500" style={{ paddingLeft: 26 + depth * 14 }}>
          <span>⇋</span> symmetric loops
        </div>
      )}
      {kids.map((k) => (
        <TreeRow key={k.id} c={k} ir={ir} depth={depth + 1} />
      ))}
    </>
  )
}

const STATUS_DOT: Record<string, string> = { ok: 'bg-emerald-400', protrudes: 'bg-rose-500', outside: 'bg-rose-500', clearance: 'bg-amber-400', overlaps: 'bg-amber-400', error: 'bg-slate-500' }

/** 5 6 7 9 → "5–7, 9": the full index list in a form that fits the panel. */
function ranges(v: number[]): string {
  const out: string[] = []
  for (let i = 0; i < v.length; ) {
    let j = i
    while (j + 1 < v.length && v[j + 1] === v[j] + 1) j++
    out.push(j === i ? `${v[i]}` : j === i + 1 ? `${v[i]}, ${v[j]}` : `${v[i]}–${v[j]}`)
    i = j + 1
  }
  return out.join(', ')
}

export function LeftPanel() {
  const ir = useEditor((s) => s.ir)
  const sel = useEditor((s) => s.selection)
  const select = useEditor((s) => s.select)
  const mutate = useEditor((s) => s.mutate)
  const summary = useEditor((s) => s.compiled.summary)
  const canonical = useEditor((s) => s.compiled.canonical)
  const fresh = useEditor(isFresh)
  const setEditor = useEditor((s) => s.set)
  if (!ir) return null
  const roots = ir.components.filter((c) => c.kind !== 'attachment' || !c.parent_id || !ir.components.some((p) => p.id === c.parent_id))
  return (
    <div className="scroll-thin flex h-full w-[292px] flex-col overflow-y-auto border-r border-slate-800 bg-[#0f1620]">
      <Section title="Hierarchy">
        {roots.map((c) => (
          <TreeRow key={c.id} c={c} ir={ir} depth={0} />
        ))}
        {roots.length === 0 && <div className="text-[11px] text-slate-500">Empty design. Use Add in the dock below.</div>}
      </Section>

      <Section title="Keep-in volumes">
        {ir.keep_ins.map((k) => {
          const res = summary?.keep_ins.find((r) => r.id === k.id)
          return (
            <div key={k.id} className={`rounded px-1 py-[3px] ${sel.keepInId === k.id ? 'bg-sky-500/20 ring-1 ring-sky-500/50' : 'hover:bg-slate-800'}`}>
              <div className="flex cursor-pointer items-center gap-1.5 text-[12px] text-slate-300" onClick={() => select({ keepInId: k.id })}>
                <Eye on={k.visible} toggle={() => mutate('Toggle keep-in', (d) => void (d.keep_ins.find((x) => x.id === k.id)!.visible = !k.visible))} />
                <span className={`h-2 w-2 rounded-full ${STATUS_DOT[res?.status ?? 'error'] ?? 'bg-slate-500'}`} title={res?.status ?? 'not checked yet'} />
                <span className="flex-1 truncate">{k.name}</span>
                <button
                  className={`rounded px-1 text-[9px] font-semibold ring-1 ${k.xray ? 'bg-sky-500/30 text-sky-200 ring-sky-500/60' : 'text-slate-500 ring-slate-700'}`}
                  title="X-ray: draw the volume through the skin"
                  onClick={(e) => {
                    e.stopPropagation()
                    mutate('Toggle X-ray', (d) => void (d.keep_ins.find((x) => x.id === k.id)!.xray = !k.xray))
                  }}
                >
                  X-RAY
                </button>
              </div>
              {res && res.status !== 'ok' && <div className="pl-7 text-[10px] text-amber-300">{res.status === 'protrudes' ? `${(res.protrusion_volume * 1000).toFixed(1)} L outside the skin. ` : ''}{res.message}</div>}
              {res && res.status === 'ok' && res.clearance != null && <div className="pl-7 text-[10px] text-slate-500">clearance {(res.clearance * 1000).toFixed(0)} mm</div>}
            </div>
          )
        })}
        {ir.keep_ins.length === 0 && <div className="text-[11px] text-slate-500">No keep-in volumes.</div>}
      </Section>

      <Section title="Blueprint layers">
        {ir.blueprints.map((b) => (
          <div key={b.id} className={`rounded px-1 py-[3px] ${sel.blueprintId === b.id ? 'bg-sky-500/20 ring-1 ring-sky-500/50' : 'hover:bg-slate-800'}`}>
            <div className="flex cursor-pointer items-center gap-1.5 text-[12px] text-slate-300" onClick={() => select({ blueprintId: b.id })}>
              <Eye on={b.visible} toggle={() => mutate('Toggle blueprint', (d) => void (d.blueprints.find((x) => x.id === b.id)!.visible = !b.visible))} />
              <span className="flex-1 capitalize">{b.view} view</span>
              <input type="range" min={0} max={1} step={0.05} value={b.opacity} className="w-20 accent-sky-400" title="Opacity" onClick={(e) => e.stopPropagation()} onChange={(e) => mutate('Blueprint opacity', (d) => void (d.blueprints.find((x) => x.id === b.id)!.opacity = Number(e.target.value)))} />
            </div>
          </div>
        ))}
        {ir.blueprints.length === 0 && <div className="text-[11px] text-slate-500">No blueprints. Add → Blueprint reference.</div>}
      </Section>

      <Section title="Traced outlines">
        {(ir.traces ?? []).map((t) => (
          <div key={t.id} className={`flex cursor-pointer items-center gap-1.5 rounded px-1 py-[3px] text-[12px] text-slate-300 ${sel.traceId === t.id ? 'bg-sky-500/20 ring-1 ring-sky-500/50' : 'hover:bg-slate-800'}`} onClick={() => select({ traceId: t.id })}>
            <Eye on={t.visible} toggle={() => mutate('Toggle outline', (d) => void (d.traces.find((x) => x.id === t.id)!.visible = !t.visible))} />
            <span className="flex-1 truncate">{t.name}</span>
            <span className="text-[9px] uppercase text-slate-500">{t.view}{t.closed ? '' : ' · open'}</span>
          </div>
        ))}
        {(ir.traces ?? []).length === 0 && <div className="text-[11px] text-slate-500">No outlines. Pick Trace Outline below and click around a blueprint.</div>}
      </Section>

      <Section title="Zone rules (solver tags)">
        {ir.zone_rules.map((r) => {
          const hits = summary?.rule_hits[r.rule_id]
          return (
            <div key={r.rule_id} className={`group flex cursor-pointer items-center gap-1.5 rounded px-1 py-[3px] text-[11px] ${sel.ruleId === r.rule_id ? 'bg-sky-500/20 ring-1 ring-sky-500/50' : 'hover:bg-slate-800'}`} onClick={() => select({ ruleId: r.rule_id, faces: hits ?? [] })}>
              <input type="checkbox" className="accent-sky-400" checked={r.enabled} title="Enabled" onClick={(e) => e.stopPropagation()} onChange={() => mutate('Toggle rule', (d) => void (d.zone_rules.find((x) => x.rule_id === r.rule_id)!.enabled = !r.enabled))} />
              <span className="h-2.5 w-2.5 rounded-sm ring-1 ring-slate-600" style={{ background: r.color ?? (r.rcs_material ? RCS_COLORS[r.rcs_material] : '#64748b') }} />
              <span className="flex-1 truncate text-slate-300">{r.label || r.rule_id}</span>
              <span className="text-[9px] text-slate-500">{r.selector_type.replace(/_/g, ' ')}</span>
              <span className={`w-6 text-right tabular-nums ${hits && hits.length === 0 ? 'text-rose-400' : 'text-slate-400'}`} title="Faces this rule resolves to">
                {hits ? hits.length : '…'}
              </span>
              <button
                className="hidden text-slate-500 hover:text-rose-400 group-hover:block"
                title="Delete rule"
                onClick={(e) => {
                  e.stopPropagation()
                  mutate('Delete rule', (d) => removeEntity(d, r.rule_id))
                }}
              >
                ✕
              </button>
            </div>
          )
        })}
        {ir.zone_rules.length === 0 && <div className="text-[11px] text-slate-500">No rules. Every face is PEC / wall.</div>}
      </Section>

      <Section
        title="Resolved faces"
        right={
          <span className={`text-[9px] ${!fresh ? 'text-amber-400' : canonical ? 'text-emerald-400' : 'text-sky-300'}`} title="Indices are positions in TopExp_Explorer(shape, TopAbs_FACE) of the STEP file read back by OCP">
            {!summary ? 'no build yet' : !fresh ? 'stale, rebuilding' : canonical ? `${summary.patch_count} faces · STEP order verified` : 'verifying against STEP…'}
          </span>
        }
      >
        {summary && (
          <>
            <div className="mb-1 flex gap-1">
              {(['component', 'rcs', 'aero', 'paint'] as const).map((m) => (
                <ColorModeBtn key={m} mode={m} />
              ))}
            </div>
            <table className="w-full table-fixed text-[10px]">
              <thead>
                <tr className="text-left text-slate-500">
                  <th className="w-[52px] font-medium">Body</th>
                  <th className="w-[104px] font-medium">RCS</th>
                  <th className="w-[62px] font-medium">Aero</th>
                  <th className="text-right font-medium">Face indices</th>
                </tr>
              </thead>
              <tbody>
                {summary.table.map((row, i) => {
                  const active = row.face_indices.length > 0 && row.face_indices.every((f) => sel.faces.includes(f)) && sel.faces.length === row.face_indices.length
                  return (
                    <tr key={i} className={`cursor-pointer align-top ${active ? 'bg-amber-400/20' : 'hover:bg-slate-800'}`} onClick={() => select({ faces: row.face_indices, componentId: row.component_id || null })} title={`faces ${row.face_indices.join(', ')}`}>
                      <td className="py-0.5 pr-1 text-slate-300">{row.component_id || '?'}</td>
                      <td className="pr-1">
                        <span className="rounded px-1 text-slate-950" style={{ background: RCS_COLORS[row.rcs_material] }}>
                          {row.rcs_material}
                        </span>
                      </td>
                      <td className="pr-1" style={{ color: AERO_COLORS[row.aero_patch_type] }}>
                        {row.aero_patch_type}
                      </td>
                      <td className="break-words text-right tabular-nums leading-tight text-slate-400">{ranges(row.face_indices)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            {summary.warnings.length > 0 && (
              <div className="mt-1 space-y-0.5 text-[10px] text-amber-300">
                {summary.warnings.slice(0, 6).map((w, i) => (
                  <div key={i}>⚠ {w}</div>
                ))}
              </div>
            )}
            <div className="mt-1 flex gap-1">
              <Btn onClick={() => select({ faces: [] }, true)}>Clear highlight</Btn>
              <Btn onClick={() => setEditor('viewMode', 'brep')}>Show B-Rep</Btn>
            </div>
          </>
        )}
      </Section>
    </div>
  )
}

function ColorModeBtn({ mode }: { mode: 'component' | 'rcs' | 'aero' | 'paint' }) {
  const cur = useEditor((s) => s.colorMode)
  const set = useEditor((s) => s.set)
  const label = { component: 'Body', rcs: 'RCS', aero: 'Aero', paint: 'Paint' }[mode]
  return (
    <Btn active={cur === mode} onClick={() => set('colorMode', mode)} title={`Colour the B-Rep by ${label}`}>
      {label}
    </Btn>
  )
}
