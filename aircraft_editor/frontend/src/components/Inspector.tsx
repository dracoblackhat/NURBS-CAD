// Right panel. Freeform Sculpt shows a short set of shape controls for what is selected;
// Parametric CAD shows the exact tables (stations, loop vertices, wing stations, control
// surfaces, transforms). Both write to the same AircraftDesignIR.

import { useRef, useState } from 'react'
import { socketNames } from '../geometry/profiles'
import { AERO_PATCH_TYPES, RCS_MATERIALS, airfoil } from '../ir/types'
import type { AeroPatchType, AirfoilSpec, AttachmentPartComponent, BlueprintReference, FuselageComponent, KeepInVolume, LiftingSurfaceComponent, RcsMaterial, StationLoop, SurfaceZoneRule, Transform3D, Vec2, RealDimension, Component, TracePath } from '../ir/types'
import { uid } from '../ir/types'
import { SECTION_SHAPES, applySectionShape, fuselageSize, stretchFuselage, bakeFreeform, ensureVertices, fuselageOf, insertStation, insertWingStation, liftingOf, resetToAnalytic, setRingResolution } from '../state/edits'
import { allIds, findComponent, pickTool, postJson, upload, useEditor } from '../state/store'
import { bounds, fullOutline, fuselageFromTraces, liftingFromTrace, pathLength, polygonArea } from '../geometry/trace'
import { finishTrace, fmtLen } from './TraceLayer'
import { Btn, Chk, Num, Row, Section, Sel, Txt, Vec3Field } from './fields'
import { AERO_COLORS, RCS_COLORS, calibrateBlueprint, scaleBlueprintFromSize } from './Viewport'

const NONE = '(none)'

function TransformRows({ t, onChange }: { t: Transform3D; onChange: (fn: (t: Transform3D) => void, label: string) => void }) {
  return (
    <>
      <Row label="Position x y z" title="metres; +X aft, +Y starboard, +Z up">
        <Vec3Field value={t.translation} onChange={(v) => onChange((d) => void (d.translation = v), 'Set position')} />
      </Row>
      <Row label="Rotation x y z" title="degrees, R = Rz·Ry·Rx">
        <Vec3Field value={t.rotation_deg} step={1} onChange={(v) => onChange((d) => void (d.rotation_deg = v), 'Set rotation')} />
      </Row>
    </>
  )
}

// ------------------------------------------------------------------------------ fuselage

function FuselagePanel({ c }: { c: FuselageComponent }) {
  const mutate = useEditor((s) => s.mutate)
  const uiMode = useEditor((s) => s.uiMode)
  const sel = useEditor((s) => s.selection)
  const select = useEditor((s) => s.select)
  const softRadius = useEditor((s) => s.softRadius)
  const setEditor = useEditor((s) => s.set)
  const up = (label: string, fn: (d: FuselageComponent) => void) =>
    mutate(label, (ir) => {
      const d = fuselageOf(ir, c.id)
      if (d) fn(d)
    })
  const st = c.stations.find((s) => s.station_id === sel.stationId) ?? null
  const [shapeAll, setShapeAll] = useState(true)
  const size = fuselageSize(c)
  const upSt = (label: string, id: string, fn: (s: StationLoop) => void) => up(label, (d) => fn(d.stations.find((s) => s.station_id === id)!))
  const n = c.n_vertices_per_ring
  return (
    <>
      <Section title="Body">
        <Row label="Name">
          <Txt value={c.name} onChange={(v) => up('Rename', (d) => void (d.name = v))} />
        </Row>
        <Row label="Body role">
          <Sel value={c.body_role} options={['fuselage', 'nacelle', 'pod', 'canopy'] as const} onChange={(v) => up('Set body role', (d) => void (d.body_role = v))} />
        </Row>
        <Row label="Ring vertices">
          <Sel value={n} options={[16, 32, 64] as const} onChange={(v) => up('Set ring resolution', (d) => setRingResolution(d, v))} />
          <Chk value={c.symmetry_y} label="Symmetric" onChange={(v) => up('Toggle symmetry', (d) => void (d.symmetry_y = v))} />
        </Row>
        <Row label="Loft continuity" title="Along the body: C0 = straight between stations, G1 / G2 = smooth B-spline loft">
          <Sel value={c.loft_continuity} options={['C0', 'G1', 'G2'] as const} onChange={(v) => up('Set loft continuity', (d) => void (d.loft_continuity = v))} />
        </Row>
        <Row label="Length" title="Stretches the whole body along its axis from the nose; every ring keeps its relative position">
          <Num value={size[0]} min={0.05} step={0.1} onChange={(v) => up('Stretch length', (d) => stretchFuselage(d, 0, v))} />
          <span className="text-[10px] text-slate-500">m</span>
        </Row>
        <Row label="Max width" title="Scales every ring sideways so the widest one has this width">
          <Num value={size[1]} min={0.01} step={0.05} onChange={(v) => up('Stretch width', (d) => stretchFuselage(d, 1, v))} />
          <span className="text-[10px] text-slate-500">m</span>
        </Row>
        <Row label="Max height" title="Scales every ring vertically so the tallest one has this height">
          <Num value={size[2]} min={0.01} step={0.05} onChange={(v) => up('Stretch height', (d) => stretchFuselage(d, 2, v))} />
          <span className="text-[10px] text-slate-500">m</span>
        </Row>
        {uiMode === 'cad' && <TransformRows t={c.transform} onChange={(fn, label) => up(label, (d) => fn(d.transform))} />}
      </Section>

      <Section title="Section shape">
        <div className="flex flex-wrap gap-1">
          {SECTION_SHAPES.map((sh) => (
            <Btn key={sh.id} title={sh.hint} onClick={() => up(`Shape: ${sh.label}`, (d) => applySectionShape(d, shapeAll ? null : (st?.station_id ?? null), sh.id))}>
              {sh.label}
            </Btn>
          ))}
        </div>
        <div className="mt-1 flex items-center gap-2 text-[10px] text-slate-500">
          <Chk value={shapeAll || !st} label="all stations" onChange={setShapeAll} />
          <span>{shapeAll || !st ? 'Applies to every ring of this body.' : `Applies to ring ${st.station_id} only.`} Width and height are kept.</span>
        </div>
      </Section>

      {uiMode === 'sculpt' ? (
        <Section title="Sculpt">
          <Row label="Soft selection" title="0: only the dragged point moves. Higher: that many neighbours on each side follow with a falloff. Points picked with Shift+Control always move rigidly together instead">
            <input type="range" min={0} max={Math.floor(n / 4)} step={1} value={softRadius} className="w-full accent-sky-400" onChange={(e) => setEditor('softRadius', Number(e.target.value))} />
            <span className="w-6 text-right text-[11px] tabular-nums text-slate-300">{softRadius}</span>
          </Row>
          {st ? (
            <>
              <div className="mb-1 mt-1 text-[11px] text-slate-400">
                Station <b className="text-slate-200">{st.station_id}</b> at x = {st.x.toFixed(3)} m · {st.profile_mode}
              </div>
              {st.superellipse && (
                <>
                  {(
                    [
                      ['Width', 'width', 0.02, 8, 0.01],
                      ['Height', 'height', 0.02, 8, 0.01],
                      ['Squareness top', 'n_top', 1, 8, 0.05],
                      ['Squareness bottom', 'n_bottom', 1, 8, 0.05],
                    ] as const
                  ).map(([label, key, lo, hi, step]) => (
                    <Row key={key} label={label}>
                      <input type="range" min={lo} max={hi} step={step} value={st.superellipse![key]} className="w-full accent-sky-400" onChange={(e) => upSt(`Set ${label.toLowerCase()}`, st.station_id, (s) => void (s.superellipse![key] = Number(e.target.value)))} />
                      <span className="w-9 text-right text-[11px] tabular-nums text-slate-300">{st.superellipse![key].toFixed(2)}</span>
                    </Row>
                  ))}
                  <Row label="Chine" title="Sharp crease at maximum width; the angle is the included angle between upper and lower skin">
                    <Chk value={st.superellipse.chine_angle_deg != null} label="sharp" onChange={(v) => upSt('Toggle chine', st.station_id, (s) => void (s.superellipse!.chine_angle_deg = v ? 75 : null))} />
                    {st.superellipse.chine_angle_deg != null && <Num value={st.superellipse.chine_angle_deg} step={1} min={5} max={170} onChange={(v) => upSt('Set chine angle', st.station_id, (s) => void (s.superellipse!.chine_angle_deg = v))} />}
                  </Row>
                </>
              )}
              <div className="mt-1 flex flex-wrap gap-1">
                <Btn onClick={() => up('Insert station', (d) => insertStation(d, st.station_id))}>+ Station after</Btn>
                <Btn disabled={st.profile_mode === 'freeform'} onClick={() => up('Bake to freeform', (d) => bakeFreeform(d, st.station_id))} title="Store the loop as explicit vertices">
                  Bake freeform
                </Btn>
                <Btn disabled={st.profile_mode === 'superellipse'} onClick={() => up('Reset to analytic', (d) => resetToAnalytic(d, st.station_id))} title="Drop sculpt offsets, keep creases">
                  Reset analytic
                </Btn>
              </div>
            </>
          ) : (
            <div className="mt-1 text-[11px] leading-relaxed text-slate-500">Pick the Station tool and click a ring's centre box. Drag the box to slide the station, the orange dots to change width and height. The Vertex tool sculpts loop points, the Crease tool toggles chine lines.</div>
          )}
        </Section>
      ) : (
        <>
          <Section title={`Stations (${c.stations.length})`} right={<Btn onClick={() => up('Add station', (d) => insertStation(d, st?.station_id ?? d.stations[d.stations.length - 1].station_id))}>+ Station</Btn>}>
            <div className="scroll-thin max-h-64 overflow-auto">
              <table className="cad w-[700px] border-separate border-spacing-0 text-[11px]">
                <thead>
                  <tr>
                    {['id', 'x', 'mode', 'width', 'height', 'n top', 'n bot', 'chine°', 'off y', 'off z', 'roll°', 'sc y', 'sc z', ''].map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {c.stations.map((s) => {
                    const se = s.superellipse
                    const u = (label: string, fn: (x: StationLoop) => void) => upSt(label, s.station_id, fn)
                    return (
                      <tr key={s.station_id} className={sel.stationId === s.station_id ? 'bg-amber-400/15' : ''} onFocus={() => sel.stationId !== s.station_id && select({ componentId: c.id, stationId: s.station_id })}>
                        <td className="cursor-pointer px-1 text-slate-300" onClick={() => select({ componentId: c.id, stationId: s.station_id })}>
                          {s.station_id}
                        </td>
                        <td className="w-14"><Num value={s.x} onChange={(v) => u('Set station x', (x) => void (x.x = v))} /></td>
                        <td className="w-[74px]">
                          <Sel
                            value={s.profile_mode}
                            options={['superellipse', 'hybrid', 'freeform'] as const}
                            onChange={(v) =>
                              up('Set profile mode', (d) => {
                                if (v === 'freeform') bakeFreeform(d, s.station_id)
                                else if (v === 'superellipse') resetToAnalytic(d, s.station_id)
                                else {
                                  resetToAnalytic(d, s.station_id)
                                  const x = d.stations.find((k) => k.station_id === s.station_id)!
                                  x.profile_mode = 'hybrid'
                                  ensureVertices(x, d.n_vertices_per_ring)
                                }
                              })
                            }
                          />
                        </td>
                        <td className="w-12"><Num value={se?.width ?? null} disabled={!se} min={0.001} onChange={(v) => u('Set width', (x) => void (x.superellipse!.width = v))} /></td>
                        <td className="w-12"><Num value={se?.height ?? null} disabled={!se} min={0.001} onChange={(v) => u('Set height', (x) => void (x.superellipse!.height = v))} /></td>
                        <td className="w-10"><Num value={se?.n_top ?? null} disabled={!se} min={1} max={12} step={0.1} onChange={(v) => u('Set n top', (x) => void (x.superellipse!.n_top = v))} /></td>
                        <td className="w-10"><Num value={se?.n_bottom ?? null} disabled={!se} min={1} max={12} step={0.1} onChange={(v) => u('Set n bottom', (x) => void (x.superellipse!.n_bottom = v))} /></td>
                        <td className="w-11"><Num value={se?.chine_angle_deg ?? 0} disabled={!se} min={0} max={170} step={1} title="0 = round side" onChange={(v) => u('Set chine angle', (x) => void (x.superellipse!.chine_angle_deg = v > 0 ? v : null))} /></td>
                        <td className="w-11"><Num value={s.offset[0]} onChange={(v) => u('Set offset', (x) => void (x.offset[0] = v))} /></td>
                        <td className="w-11"><Num value={s.offset[1]} onChange={(v) => u('Set offset', (x) => void (x.offset[1] = v))} /></td>
                        <td className="w-10"><Num value={s.roll_deg} step={1} onChange={(v) => u('Set roll', (x) => void (x.roll_deg = v))} /></td>
                        <td className="w-10"><Num value={s.scale[0]} min={0} onChange={(v) => u('Set scale', (x) => void (x.scale[0] = v))} /></td>
                        <td className="w-10"><Num value={s.scale[1]} min={0} onChange={(v) => u('Set scale', (x) => void (x.scale[1] = v))} /></td>
                        <td>
                          <button className="px-1 text-slate-500 hover:text-rose-400 disabled:opacity-30" disabled={c.stations.length <= 2} title="Delete station" onClick={() => up('Delete station', (d) => void (d.stations = d.stations.filter((k) => k.station_id !== s.station_id)))}>
                            ✕
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <div className="mt-1 text-[10px] text-slate-500">A station with scale 0 collapses to a point (nose or tail tip).</div>
          </Section>
          {st && (
            <Section title={`Loop vertices · ${st.station_id} (${st.profile_mode === 'hybrid' ? 'offsets from the superellipse' : st.profile_mode === 'freeform' ? 'positions' : 'analytic'})`}>
              {st.vertices.length === 0 ? (
                <div className="flex items-center gap-2 text-[11px] text-slate-500">
                  Analytic loop, no stored vertices.
                  <Btn onClick={() => upSt('Make hybrid', st.station_id, (s) => { s.profile_mode = 'hybrid'; ensureVertices(s, n) })}>Edit vertices</Btn>
                </div>
              ) : (
                <div className="scroll-thin max-h-56 overflow-auto">
                  <table className="cad w-full border-separate border-spacing-0 text-[11px]">
                    <thead>
                      <tr>
                        {['#', st.profile_mode === 'hybrid' ? 'Δy' : 'y', st.profile_mode === 'hybrid' ? 'Δz' : 'z', 'crease', 'lock'].map((h) => (
                          <th key={h}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {st.vertices
                        .filter((v) => !c.symmetry_y || v.index <= n / 2)
                        .map((v) => {
                          const u = (label: string, fn: (x: StationLoop['vertices'][number]) => void) => upSt(label, st.station_id, (s) => fn(s.vertices.find((k) => k.index === v.index)!))
                          return (
                            <tr key={v.index} className={sel.vertices.includes(v.index) ? 'bg-amber-400/15' : ''}>
                              <td className="cursor-pointer px-1 text-right text-slate-400" onClick={() => select({ vertices: [v.index] }, true)}>{v.index}</td>
                              <td><Num value={v.y} digits={4} step={0.005} disabled={v.locked || st.profile_mode === 'superellipse'} onChange={(x) => u('Set vertex y', (d) => void (d.y = x))} /></td>
                              <td><Num value={v.z} digits={4} step={0.005} disabled={v.locked || st.profile_mode === 'superellipse'} onChange={(x) => u('Set vertex z', (d) => void (d.z = x))} /></td>
                              <td className="w-[70px]"><Sel value={v.crease} options={['smooth', 'sharp'] as const} labels={{ smooth: 'G2 smooth', sharp: 'C0 sharp' }} onChange={(x) => u('Set crease', (d) => void (d.crease = x))} /></td>
                              <td className="text-center"><input type="checkbox" className="accent-sky-400" checked={v.locked} onChange={(e) => u('Lock vertex', (d) => void (d.locked = e.target.checked))} /></td>
                            </tr>
                          )
                        })}
                    </tbody>
                  </table>
                </div>
              )}
              {c.symmetry_y && st.vertices.length > 0 && <div className="mt-1 text-[10px] text-slate-500">Symmetric body: indices 0 to {n / 2} are stored, the port side is mirrored.</div>}
            </Section>
          )}
        </>
      )}
    </>
  )
}

// ------------------------------------------------------------------------------- lifting

function AirfoilCells({ a, onChange }: { a: AirfoilSpec; onChange: (label: string, fn: (a: AirfoilSpec) => void) => void }) {
  const file = useRef<HTMLInputElement>(null)
  return (
    <>
      <td className="w-[78px]">
        <Sel
          value={a.type}
          options={['naca4', 'naca5', 'biconvex_wedge', 'custom_dat'] as const}
          labels={{ naca4: 'NACA 4', naca5: 'NACA 5', biconvex_wedge: 'biconvex', custom_dat: '.dat file' }}
          onChange={(v) => {
            if (v === 'custom_dat' && !a.coordinates) {
              file.current?.click()
              return
            }
            onChange('Set airfoil', (d) => Object.assign(d, { ...airfoil(v, v === 'naca5' ? '23012' : '0008'), coordinates: d.coordinates, le_radius_override: d.le_radius_override }))
          }}
        />
        <input
          ref={file}
          type="file"
          accept=".dat,.txt"
          className="hidden"
          onChange={async (e) => {
            const f = e.target.files?.[0]
            e.target.value = ''
            if (!f) return
            try {
              const r = await upload<{ coordinates: Vec2[] }>('/airfoil/parse', { dat: f })
              onChange('Load airfoil .dat', (d) => Object.assign(d, { type: 'custom_dat', code: null, thickness: null, coordinates: r.coordinates }))
            } catch (err) {
              useEditor.setState({ status: 'error', statusText: `Airfoil file: ${(err as Error).message}` })
            }
          }}
        />
      </td>
      <td className="w-14">
        {a.type === 'naca4' || a.type === 'naca5' ? (
          <Txt value={a.code ?? ''} onChange={(v) => onChange('Set NACA code', (d) => void (d.code = v.trim()))} />
        ) : a.type === 'custom_dat' ? (
          <button className="text-[10px] text-sky-300 underline" onClick={() => file.current?.click()}>
            {a.coordinates ? `${a.coordinates.length} pts` : 'load'}
          </button>
        ) : (
          <span className="px-1 text-slate-600">–</span>
        )}
      </td>
      <td className="w-12"><Num value={a.thickness} digits={4} step={0.005} min={0.005} max={0.4} disabled={a.type === 'custom_dat'} title="t/c; empty = from the NACA digits" onChange={(v) => onChange('Set thickness', (d) => void (d.thickness = v))} /></td>
      <td className="w-12"><Num value={a.le_radius_override} digits={4} step={0.001} min={0} max={0.1} title="Leading-edge radius / chord. 0 = sharp. Empty = the section's own nose" onChange={(v) => onChange('Set LE radius', (d) => void (d.le_radius_override = v))} /></td>
      <td>
        <button className="px-0.5 text-[10px] text-slate-500 hover:text-sky-300" title="Clear the LE radius and thickness overrides" onClick={() => onChange('Clear overrides', (d) => { d.le_radius_override = null; if (d.type !== 'biconvex_wedge') d.thickness = null })}>
          ↺
        </button>
      </td>
    </>
  )
}

function LiftingPanel({ c }: { c: LiftingSurfaceComponent }) {
  const mutate = useEditor((s) => s.mutate)
  const uiMode = useEditor((s) => s.uiMode)
  const sel = useEditor((s) => s.selection)
  const select = useEditor((s) => s.select)
  const up = (label: string, fn: (d: LiftingSurfaceComponent) => void) =>
    mutate(label, (ir) => {
      const d = liftingOf(ir, c.id)
      if (d) fn(d)
    })
  return (
    <>
      <Section title="Lifting surface">
        <Row label="Name">
          <Txt value={c.name} onChange={(v) => up('Rename', (d) => void (d.name = v))} />
        </Row>
        <Row label="Body role">
          <Sel value={c.body_role} options={['wing', 'tail', 'canard', 'vertical_tail'] as const} onChange={(v) => up('Set body role', (d) => void (d.body_role = v))} />
        </Row>
        <Row label="Span blend" title="ruled: flat panels between stations. smooth: B-spline through all stations">
          <Sel value={c.spanwise_blend} options={['ruled', 'smooth'] as const} onChange={(v) => up('Set span blend', (d) => void (d.spanwise_blend = v))} />
          <Chk value={c.symmetry_y} label="Mirror" onChange={(v) => up('Toggle mirror', (d) => void (d.symmetry_y = v))} />
        </Row>
        <Row label="TE thickness" title="Blunt trailing edge as a fraction of the chord (0 = sharp)">
          <Num value={c.te_thickness} step={0.001} min={0} max={0.04} digits={4} onChange={(v) => up('Set TE thickness', (d) => void (d.te_thickness = v))} />
        </Row>
        <TransformRows t={c.root_transform} onChange={(fn, label) => up(label, (d) => fn(d.root_transform))} />
      </Section>
      <Section title={`Stations (${c.stations.length})`} right={<Btn onClick={() => up('Add wing station', (d) => insertWingStation(d, Math.max(0, d.stations.findIndex((s) => s.station_id === sel.stationId))))}>+ Station</Btn>}>
        {uiMode === 'sculpt' && <div className="mb-1 text-[11px] leading-relaxed text-slate-500">Station tool: drag the round nodes to pull the leading edge (sweep and span), the square nodes to change the chord.</div>}
        <div className="scroll-thin max-h-64 overflow-auto">
          <table className="cad w-[700px] border-separate border-spacing-0 text-[11px]">
            <thead>
              <tr>
                {['id', 'span', 'chord', 'sweep°', 'dihed°', 'twist°', 'airfoil', 'code', 't/c', 'LE r/c', '', ''].map((h, i) => (
                  <th key={i}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {c.stations.map((s, i) => {
                const u = (label: string, fn: (x: LiftingSurfaceComponent['stations'][number]) => void) => up(label, (d) => fn(d.stations[i]))
                return (
                  <tr key={s.station_id} className={sel.stationId === s.station_id ? 'bg-amber-400/15' : ''}>
                    <td className="cursor-pointer px-1 text-slate-300" onClick={() => select({ componentId: c.id, stationId: s.station_id })}>{s.station_id}</td>
                    <td className="w-14"><Num value={s.span_offset} min={0} onChange={(v) => u('Set span offset', (x) => void (x.span_offset = v))} /></td>
                    <td className="w-14"><Num value={s.chord} min={0.01} onChange={(v) => u('Set chord', (x) => void (x.chord = v))} /></td>
                    <td className="w-12"><Num value={s.sweep_le_deg} step={0.5} min={-84} max={84} disabled={i === 0} onChange={(v) => u('Set sweep', (x) => void (x.sweep_le_deg = v))} /></td>
                    <td className="w-12"><Num value={s.dihedral_deg} step={0.5} min={-88} max={88} disabled={i === 0} onChange={(v) => u('Set dihedral', (x) => void (x.dihedral_deg = v))} /></td>
                    <td className="w-12"><Num value={s.twist_deg} step={0.25} onChange={(v) => u('Set twist', (x) => void (x.twist_deg = v))} /></td>
                    <AirfoilCells a={s.airfoil} onChange={(label, fn) => u(label, (x) => fn(x.airfoil))} />
                    <td>
                      <button className="px-1 text-slate-500 hover:text-rose-400 disabled:opacity-30" disabled={c.stations.length <= 2} title="Delete station" onClick={() => up('Delete wing station', (d) => void d.stations.splice(i, 1))}>
                        ✕
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-1 text-[10px] text-slate-500">Sweep and dihedral describe the panel inboard of each station.</div>
      </Section>
      <Section
        title={`Control surfaces (${c.control_surfaces.length})`}
        right={
          <Btn onClick={() => up('Add control surface', (d) => void d.control_surfaces.push({ id: uid('cs', d.control_surfaces.map((k) => k.id)), name: 'Control surface', eta_start: 0.6, eta_end: 0.95, hinge_chord_fraction: 0.75, is_all_moving: false, max_deflection_deg: 25 }))}>+ Surface</Btn>
        }
      >
        {c.control_surfaces.length > 0 && (
          <table className="cad w-full border-separate border-spacing-0 text-[11px]">
            <thead>
              <tr>
                {['name', 'η start', 'η end', 'hinge x/c', 'δ max°', 'all-moving', ''].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {c.control_surfaces.map((cs, i) => {
                const u = (label: string, fn: (x: LiftingSurfaceComponent['control_surfaces'][number]) => void) => up(label, (d) => fn(d.control_surfaces[i]))
                return (
                  <tr key={cs.id}>
                    <td className="w-20"><Txt value={cs.name} onChange={(v) => u('Rename control surface', (x) => void (x.name = v))} /></td>
                    <td><Num value={cs.eta_start} min={0} max={1} disabled={cs.is_all_moving} onChange={(v) => u('Set eta start', (x) => void (x.eta_start = v))} /></td>
                    <td><Num value={cs.eta_end} min={0} max={1} disabled={cs.is_all_moving} onChange={(v) => u('Set eta end', (x) => void (x.eta_end = v))} /></td>
                    <td><Num value={cs.hinge_chord_fraction} min={0.06} max={0.94} disabled={cs.is_all_moving} onChange={(v) => u('Set hinge line', (x) => void (x.hinge_chord_fraction = v))} /></td>
                    <td><Num value={cs.max_deflection_deg} step={1} onChange={(v) => u('Set max deflection', (x) => void (x.max_deflection_deg = v))} /></td>
                    <td className="text-center"><input type="checkbox" className="accent-sky-400" checked={cs.is_all_moving} onChange={(e) => u('Toggle all-moving', (x) => void (x.is_all_moving = e.target.checked))} /></td>
                    <td>
                      <button className="px-1 text-slate-500 hover:text-rose-400" onClick={() => up('Delete control surface', (d) => void d.control_surfaces.splice(i, 1))}>✕</button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
        <div className="mt-1 text-[10px] text-slate-500">Each surface is cut out of the wing as its own solid aft of the hinge line.</div>
      </Section>
    </>
  )
}

// ---------------------------------------------------------------------------- attachment

function AttachmentPanel({ c }: { c: AttachmentPartComponent }) {
  const mutate = useEditor((s) => s.mutate)
  const ir = useEditor((s) => s.ir)!
  const up = (label: string, fn: (d: AttachmentPartComponent) => void) =>
    mutate(label, (d) => {
      const x = d.components.find((k) => k.id === c.id)
      if (x && x.kind === 'attachment') fn(x)
    })
  const parent = findComponent(ir, c.parent_id)
  const descendants = new Set<string>([c.id])
  for (let grew = true; grew; ) {
    grew = false
    for (const k of ir.components) if (k.kind === 'attachment' && k.parent_id && descendants.has(k.parent_id) && !descendants.has(k.id)) { descendants.add(k.id); grew = true }
  }
  const parents = [NONE, ...ir.components.filter((k) => !descendants.has(k.id)).map((k) => k.id)]
  const s = c.shape
  const dims: [string, 'length' | 'width' | 'height' | 'exponent' | 'wall' | 'cavity_depth' | 'taper', number, number, number][] = [
    ['Length', 'length', 0.01, 50, 0.01],
    ['Width', 'width', 0.005, 20, 0.01],
    ['Height', 'height', 0.005, 20, 0.01],
    ...(s.primitive === 'duct' ? ([['Squareness', 'exponent', 1, 12, 0.1], ['Wall', 'wall', 0.002, 1, 0.005], ['Cavity depth', 'cavity_depth', 0.05, 0.95, 0.05]] as typeof dims) : []),
    ...(s.primitive === 'duct' || s.primitive === 'blade' ? ([['Taper', 'taper', 0.1, 3, 0.05]] as typeof dims) : []),
  ]
  return (
    <>
      <Section title="Attachment">
        <Row label="Name">
          <Txt value={c.name} onChange={(v) => up('Rename', (d) => void (d.name = v))} />
        </Row>
        <Row label="Part type">
          <Sel value={c.part_type} options={(c.propulsion ? ['propulsion'] : ['intake', 'nozzle', 'antenna', 'landing_gear', 'generic']) as AttachmentPartComponent['part_type'][]} onChange={(v) => up('Set part type', (d) => void (d.part_type = v))} />
        </Row>
        <Row label="Parent">
          <Sel value={c.parent_id ?? NONE} options={parents} onChange={(v) => up('Set parent', (d) => { d.parent_id = v === NONE ? null : v; d.socket_name = null })} />
        </Row>
        <Row label="Socket" title="Named point on the parent this part rides on">
          <Sel value={c.socket_name ?? NONE} options={[NONE, ...(parent ? socketNames(parent) : [])]} onChange={(v) => up('Set socket', (d) => void (d.socket_name = v === NONE ? null : v))} />
        </Row>
        <TransformRows t={c.transform} onChange={(fn, label) => up(label, (d) => fn(d.transform))} />
        <Row label="Options">
          <Chk value={c.snap_to_parent_surface} label="Snap to parent skin" title="The B-Rep compiler moves the part origin onto the closest point of the parent surface" onChange={(v) => up('Toggle snap', (d) => void (d.snap_to_parent_surface = v))} />
          <Chk value={c.mirror_pair} label="Mirror pair" onChange={(v) => up('Toggle mirror pair', (d) => void (d.mirror_pair = v))} />
        </Row>
      </Section>
      {c.propulsion ? (
        <Section title="Imported propulsion">
          <Row label="STEP">
            <span className="truncate text-[11px] text-slate-300">{c.propulsion.step_file}</span>
          </Row>
          <Row label="In the B-Rep" title="envelope: closed cylinder whose end caps are the engine face and nozzle exit. full: every imported solid plus the two interface discs">
            <Sel value={c.propulsion.mode} options={['envelope', 'full'] as const} onChange={(v) => up('Set propulsion mode', (d) => void (d.propulsion!.mode = v))} />
          </Row>
          <Row label="Envelope">
            <span className="text-[11px] tabular-nums text-slate-300">
              {(c.propulsion.bbox_max[0] - c.propulsion.bbox_min[0]).toFixed(2)} m long, ⌀ {Math.max(c.propulsion.bbox_max[1] - c.propulsion.bbox_min[1], c.propulsion.bbox_max[2] - c.propulsion.bbox_min[2]).toFixed(2)} m
            </span>
          </Row>
          {c.propulsion.interfaces.map((it, i) => (
            <Row key={i} label={it.role}>
              <span className="text-[11px] tabular-nums" style={{ color: AERO_COLORS[it.role] }}>
                x = {it.center[0].toFixed(3)} m, r = {it.radius.toFixed(3)} m
              </span>
            </Row>
          ))}
          <div className="text-[10px] text-slate-500">
            Sidecars: {c.propulsion.manifest ? `manifest (${((c.propulsion.manifest.parts as unknown[]) ?? []).length} parts)` : 'no manifest'}, {c.propulsion.tags ? 'tags' : 'no tags'}. They travel with the export bundle.
          </div>
        </Section>
      ) : (
        <Section title="Shape">
          <Row label="Primitive">
            <Sel value={s.primitive} options={['duct', 'blade', 'gear', 'box', 'cylinder'] as const} onChange={(v) => up('Set primitive', (d) => void (d.shape.primitive = v))} />
          </Row>
          {dims.map(([label, key, lo, hi, step]) => (
            <Row key={key} label={label}>
              <Num value={s[key]} min={lo} max={hi} step={step} onChange={(v) => up(`Set ${label.toLowerCase()}`, (d) => void (d.shape[key] = v))} />
            </Row>
          ))}
          {s.primitive === 'duct' && <div className="text-[10px] text-slate-500">{c.part_type === 'nozzle' ? 'Opens aft; the cavity floor is tagged nozzle_exit.' : 'Opens forward; the cavity floor is tagged engine_face.'}</div>}
        </Section>
      )}
    </>
  )
}

// ------------------------------------------------------------------------------ keep-in

function KeepInPanel({ k }: { k: KeepInVolume }) {
  const mutate = useEditor((s) => s.mutate)
  const ir = useEditor((s) => s.ir)!
  const res = useEditor((s) => s.compiled.summary?.keep_ins.find((r) => r.id === k.id))
  const up = (label: string, fn: (d: KeepInVolume) => void) => mutate(label, (d) => fn(d.keep_ins.find((x) => x.id === k.id)!))
  return (
    <Section title="Keep-in volume">
      <Row label="Name">
        <Txt value={k.name} onChange={(v) => up('Rename', (d) => void (d.name = v))} />
      </Row>
      <Row label="Category">
        <Sel value={k.category} options={['cockpit', 'engine_core', 'fuel_tank', 'radar', 'bay', 'payload', 'other'] as const} onChange={(v) => up('Set category', (d) => void (d.category = v))} />
      </Row>
      <Row label="Shape">
        <Sel value={k.shape} options={(k.shape === 'imported' ? ['imported'] : ['box', 'cylinder']) as KeepInVolume['shape'][]} onChange={(v) => up('Set shape', (d) => void (d.shape = v))} />
      </Row>
      {k.shape === 'box' && (
        <Row label="Size x y z">
          <Vec3Field value={k.size} onChange={(v) => up('Set size', (d) => void (d.size = v.map((x) => Math.max(x, 0.001)) as [number, number, number]))} />
        </Row>
      )}
      {k.shape === 'cylinder' && (
        <Row label="Radius, length">
          <Num value={k.radius} min={0.001} onChange={(v) => up('Set radius', (d) => void (d.radius = v))} />
          <Num value={k.length} min={0.001} onChange={(v) => up('Set length', (d) => void (d.length = v))} />
        </Row>
      )}
      <TransformRows t={k.transform} onChange={(fn, label) => up(label, (d) => fn(d.transform))} />
      <Row label="Must fit inside">
        <Sel value={k.container_id ?? NONE} options={[NONE, ...ir.components.filter((c) => c.kind !== 'attachment' || c.shape.primitive !== 'duct').map((c) => c.id)]} labels={{ [NONE]: 'whichever body holds its centre' }} onChange={(v) => up('Set container', (d) => void (d.container_id = v === NONE ? null : v))} />
      </Row>
      <Row label="Min clearance" title="metres between the volume and the skin">
        <Num value={k.min_clearance} min={0} step={0.005} onChange={(v) => up('Set clearance', (d) => void (d.min_clearance = v))} />
        <Chk value={k.xray} label="X-ray" onChange={(v) => up('Toggle X-ray', (d) => void (d.xray = v))} />
      </Row>
      {res && (
        <div className={`mt-2 rounded p-2 text-[11px] ring-1 ${res.status === 'ok' ? 'bg-emerald-500/10 text-emerald-200 ring-emerald-500/40' : 'bg-rose-500/10 text-rose-200 ring-rose-500/40'}`}>
          <div className="font-semibold uppercase tracking-wide">{res.status}</div>
          {res.message && <div>{res.message}</div>}
          {res.status === 'protrudes' && res.region_min && res.region_max && (
            <div className="mt-1 tabular-nums">
              {(res.protrusion_volume * 1000).toFixed(2)} L outside ({(100 * res.protrusion_fraction).toFixed(1)}%).<br />
              Region x {res.region_min[0].toFixed(3)} … {res.region_max[0].toFixed(3)}, y {res.region_min[1].toFixed(3)} … {res.region_max[1].toFixed(3)}, z {res.region_min[2].toFixed(3)} … {res.region_max[2].toFixed(3)} m
            </div>
          )}
          {res.clearance != null && res.status !== 'protrudes' && <div className="tabular-nums">Closest approach to the skin: {(res.clearance * 1000).toFixed(1)} mm{res.container_id ? ` (inside ${res.container_id})` : ''}</div>}
        </div>
      )}
    </Section>
  )
}

// --------------------------------------------------------------------------------- rule

function RulePanel({ r }: { r: SurfaceZoneRule }) {
  const mutate = useEditor((s) => s.mutate)
  const ir = useEditor((s) => s.ir)!
  const hits = useEditor((s) => s.compiled.summary?.rule_hits[r.rule_id])
  const up = (label: string, fn: (d: SurfaceZoneRule) => void) => mutate(label, (d) => fn(d.zone_rules.find((x) => x.rule_id === r.rule_id)!))
  const comp = findComponent(ir, r.component_id)
  const lifting = comp?.kind === 'lifting_surface'
  const pair = (label: string, key: 'range' | 'eta_range', title: string, step = 0.01) => (
    <Row label={label} title={title}>
      <Num value={r[key]?.[0] ?? null} step={step} onChange={(v) => up(`Set ${label}`, (d) => void (d[key] = [v, d[key]?.[1] ?? v + 1]))} />
      <Num value={r[key]?.[1] ?? null} step={step} onChange={(v) => up(`Set ${label}`, (d) => void (d[key] = [d[key]?.[0] ?? 0, v]))} />
      {key === 'eta_range' && <button className="text-[10px] text-slate-500 hover:text-sky-300" title="Whole span" onClick={() => up('Clear eta range', (d) => void (d.eta_range = null))}>↺</button>}
    </Row>
  )
  return (
    <Section title="Zone rule">
      <Row label="Label">
        <Txt value={r.label} placeholder={r.rule_id} onChange={(v) => up('Rename rule', (d) => void (d.label = v))} />
      </Row>
      <Row label="Selector">
        <span className="text-[11px] text-slate-300">{r.selector_type.replace(/_/g, ' ')}</span>
      </Row>
      {(r.selector_type === 'component' || r.selector_type === 'station_range' || r.selector_type === 'chord_range') && (
        <Row label="Component">
          <Sel value={r.component_id ?? ''} options={ir.components.filter((c) => r.selector_type !== 'chord_range' || c.kind === 'lifting_surface').map((c) => c.id)} onChange={(v) => up('Set rule component', (d) => void (d.component_id = v))} />
        </Row>
      )}
      {r.selector_type === 'station_range' && pair(lifting ? 'η from, to' : 'x from, to', 'range', lifting ? 'Span fraction 0 … 1' : 'Station x in the body frame, metres', lifting ? 0.01 : 0.05)}
      {r.selector_type === 'chord_range' && (
        <>
          {pair('x/c from, to', 'range', 'Chord fraction 0 … 1')}
          {pair('η from, to', 'eta_range', 'Optional span fraction limits')}
          <Row label="Surface">
            <Sel value={r.surface_side} options={['both', 'upper', 'lower'] as const} onChange={(v) => up('Set surface side', (d) => void (d.surface_side = v))} />
          </Row>
        </>
      )}
      {r.selector_type === 'face_centroid_anchor' && (
        <>
          <Row label="Anchors">
            <span className="text-[11px] text-slate-300">{r.anchor_points.length} painted point{r.anchor_points.length === 1 ? '' : 's'}</span>
          </Row>
          <Row label="Max distance" title="An anchor further than this from the skin is reported instead of applied">
            <Num value={r.anchor_max_distance} min={0.001} step={0.01} onChange={(v) => up('Set anchor distance', (d) => void (d.anchor_max_distance = v))} />
          </Row>
        </>
      )}
      {r.selector_type === 'planar_box' && (
        <>
          <Row label="Box min">
            <Vec3Field value={r.box_min ?? [0, 0, 0]} onChange={(v) => up('Set box', (d) => void (d.box_min = v))} />
          </Row>
          <Row label="Box max">
            <Vec3Field value={r.box_max ?? [1, 1, 1]} onChange={(v) => up('Set box', (d) => void (d.box_max = v))} />
          </Row>
        </>
      )}
      {(r.selector_type === 'face_centroid_anchor' || r.selector_type === 'planar_box') && (
        <Row label="Mirror">
          <Chk value={r.mirror} label="also at y → −y" onChange={(v) => up('Toggle rule mirror', (d) => void (d.mirror = v))} />
        </Row>
      )}
      <Row label="RCS material">
        <Sel value={r.rcs_material ?? NONE} options={[NONE, ...RCS_MATERIALS]} labels={{ [NONE]: '(leave as is)' }} onChange={(v) => up('Set RCS material', (d) => void (d.rcs_material = v === NONE ? null : (v as RcsMaterial)))} />
      </Row>
      <Row label="Aero patch">
        <Sel value={r.aero_patch_type ?? NONE} options={[NONE, ...AERO_PATCH_TYPES]} labels={{ [NONE]: '(leave as is)' }} onChange={(v) => up('Set aero patch type', (d) => void (d.aero_patch_type = v === NONE ? null : (v as AeroPatchType)))} />
      </Row>
      <Row label="Colour">
        <input type="color" value={r.color ?? '#888888'} className="h-5 w-8 cursor-pointer rounded bg-transparent" onChange={(e) => up('Set rule colour', (d) => void (d.color = e.target.value))} />
        <Chk value={r.enabled} label="Enabled" onChange={(v) => up('Toggle rule', (d) => void (d.enabled = v))} />
      </Row>
      <div className="mt-1 text-[10px] text-slate-500">
        {hits ? `Resolves to ${hits.length} face${hits.length === 1 ? '' : 's'}${hits.length ? `: ${hits.slice(0, 14).join(', ')}${hits.length > 14 ? ' …' : ''}` : ''}. ` : ''}
        Rules apply top to bottom; later rules win. The save file stores this rule, never the indices.
      </div>
    </Section>
  )
}

function BlueprintPanel({ b }: { b: BlueprintReference }) {
  const mutate = useEditor((s) => s.mutate)
  const calibrating = useEditor((s) => s.calibrating)
  const cropping = useEditor((s) => s.cropping)
  const setEditor = useEditor((s) => s.set)
  const up = (label: string, fn: (d: BlueprintReference) => void) => mutate(label, (d) => fn(d.blueprints.find((x) => x.id === b.id)!))
  const [real, setReal] = useState<number | null>(null)
  const aligning = calibrating?.blueprintId === b.id && !!calibrating.noseTail
  const spanning = calibrating?.blueprintId === b.id && !!calibrating.span
  const datuming = calibrating?.blueprintId === b.id && !!calibrating.datum
  const [spanLen, setSpanLen] = useState<number | null>(b.real_dimension === 'span' ? b.real_length_m : null)
  const [noseLen, setNoseLen] = useState<number | null>(b.real_dimension === 'length' ? b.real_length_m : null)
  const mine = calibrating?.blueprintId === b.id && !calibrating.noseTail && !calibrating.span && !calibrating.datum
  // scale from a real dimension (scale_views.py)
  const [dim, setDim] = useState<RealDimension>(b.real_dimension ?? (b.view === 'front' ? 'span' : 'length'))
  const [metres, setMetres] = useState<number | null>(b.real_length_m)
  const [pxOverride, setPxOverride] = useState<number | null>(null)
  const [align, setAlign] = useState(true)
  const [tune, setTune] = useState({ threshold: 128, margin: 3 })
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  const axis = dim === 'span' || dim === 'width' ? 'x' : dim === 'length' ? (b.view === 'top' ? 'y' : 'x') : 'y'
  const boxPx = b.measured_box ? (axis === 'x' ? b.measured_box[2] - b.measured_box[0] + 1 : b.measured_box[3] - b.measured_box[1] + 1) : null
  const scaleFromSize = async (remeasure: boolean) => {
    if (!(metres && metres > 0)) return setNote('Type the real size in metres first.')
    setBusy(true)
    setNote(null)
    try {
      let box = b.measured_box
      if (remeasure || !box) box = (await postJson<{ box: [number, number, number, number] }>('/blueprint/measure', { image_url: b.image_url, threshold: tune.threshold, margin: tune.margin })).box
      const auto = axis === 'x' ? box[2] - box[0] + 1 : box[3] - box[1] + 1
      const px = pxOverride && pxOverride > 0 ? pxOverride : auto
      up('Scale blueprint from real size', (d) => {
        d.measured_box = box
        d.real_dimension = dim
        d.real_length_m = metres
        // a top view whose length runs up the image is nose-up: turn it so the nose points to -X
        if (d.view === 'top' && dim === 'length' && d.rotation_deg === 0) d.rotation_deg = 90
        scaleBlueprintFromSize(d, px, metres, align)
      })
      setNote(`${px.toFixed(0)} px = ${metres} m, so ${(px / metres).toFixed(1)} px/m (${((1000 * metres) / px).toFixed(2)} mm per pixel).`)
    } catch (e) {
      setNote(`Could not measure: ${(e as Error).message}`)
    } finally {
      setBusy(false)
    }
  }
  const pts = mine ? calibrating!.points : []
  const measured = pts.length === 2 ? Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]) : 0
  return (
    <Section title="Blueprint reference">
      <Row label="View">
        <Sel value={b.view} options={['top', 'side', 'front'] as const} onChange={(v) => up('Set blueprint view', (d) => void (d.view = v))} />
      </Row>
      <Row label="Opacity">
        <input type="range" min={0} max={1} step={0.05} value={b.opacity} className="w-full accent-sky-400" onChange={(e) => up('Blueprint opacity', (d) => void (d.opacity = Number(e.target.value)))} />
      </Row>
      <Row label="Centre x y z" title="World position of the image centre">
        <Vec3Field value={b.offset} step={0.05} onChange={(v) => up('Move blueprint', (d) => void (d.offset = v))} />
      </Row>
      <Row label="Turn" title="In-plane rotation in degrees, counter-clockwise as seen in this view. Any angle, for crooked scans too">
        <Num value={b.rotation_deg ?? 0} step={0.5} digits={2} onChange={(v) => up('Turn blueprint', (d) => void (d.rotation_deg = ((v % 360) + 360) % 360))} />
        <span className="text-[10px] text-slate-500">°</span>
        <Btn onClick={() => up('Rotate blueprint', (d) => void (d.rotation_deg = ((d.rotation_deg ?? 0) + 90) % 360))} title="Quarter turn">+90°</Btn>
      </Row>
      <Row label="Flip" title="Mirror the image, for a drawing that shows the other side or is upside down">
        <Chk value={!!b.flip_h} label="left-right" onChange={(v) => up('Flip blueprint', (d) => void (d.flip_h = v))} />
        <Chk value={!!b.flip_v} label="top-bottom" onChange={(v) => up('Flip blueprint', (d) => void (d.flip_v = v))} />
      </Row>
      <Row label="Metres / pixel">
        <Num value={b.meters_per_pixel} digits={6} step={0.0005} min={1e-6} onChange={(v) => up('Set blueprint scale', (d) => void (d.meters_per_pixel = v))} />
      </Row>
      <Row label="Image">
        <span className="text-[11px] tabular-nums text-slate-300">
          {b.image_size[0]} × {b.image_size[1]} px = {(b.image_size[0] * b.meters_per_pixel).toFixed(2)} × {(b.image_size[1] * b.meters_per_pixel).toFixed(2)} m
        </span>
      </Row>
      <div className="mt-1 flex items-center gap-2">
        <Btn active={mine} title="Click two points a known distance apart. Clicking the nose tip, then the tail end, can also orient and place the drawing" onClick={() => setEditor('calibrating', mine ? null : { blueprintId: b.id, points: [] })}>
          {mine ? (calibrating!.points.length < 2 ? `Click point ${calibrating!.points.length + 1} of 2 on the image` : 'Cancel ruler') : '2-point ruler / nose-tail align'}
        </Btn>
        <Btn tone="danger" onClick={() => mutate('Delete blueprint', (d) => void (d.blueprints = d.blueprints.filter((x) => x.id !== b.id)))}>Delete</Btn>
      </div>
      {mine && calibrating!.points.length === 2 && (
        <div className="mt-2 rounded bg-amber-400/10 p-2 ring-1 ring-amber-400/40">
          <div className="mb-1 text-[11px] text-amber-100">
            The two points are {measured.toFixed(3)} m apart at the current scale. Real distance in metres:
          </div>
          <div className="flex items-center gap-2">
            <div className="w-28">
              <Num value={real ?? Number(measured.toFixed(3))} min={0.001} step={0.1} onChange={setReal} />
            </div>
            <Btn active onClick={() => { calibrateBlueprint(real ?? measured); setReal(null) }}>Apply scale</Btn>
          </div>
          {b.view !== 'front' && (
            <div className="mt-2">
              <Btn onClick={() => { calibrateBlueprint(real ?? measured, true); setReal(null) }} title="Use when point 1 is the nose tip and point 2 the tail end">Points are nose, then tail: scale, turn and place</Btn>
              <div className="mt-1 text-[10px] leading-snug text-slate-400">Turns the drawing so nose to tail runs along +X, sets the scale from that length, and puts the nose on x = 0{b.view === 'top' ? ' on the centre line' : ''}. This also corrects a scan that is slightly crooked.</div>
            </div>
          )}
        </div>
      )}
      <div className="mt-3 rounded bg-sky-500/10 p-2 ring-1 ring-sky-500/40">
        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-sky-200">Align drawing to the model</div>
        {b.view !== 'front' ? (
          <>
            <Row label="Real length" title="The aircraft's real nose-to-tail length in metres">
              <Num value={noseLen} min={0.001} step={0.1} digits={4} onChange={setNoseLen} />
              <span className="text-[10px] text-slate-500">m</span>
            </Row>
            <Btn active={aligning} disabled={!(noseLen && noseLen > 0)} onClick={() => setEditor('calibrating', aligning ? null : { blueprintId: b.id, points: [], noseTail: noseLen! })}>
              {aligning ? (calibrating!.points.length ? 'Now click the TAIL end' : 'Now click the NOSE tip') : 'Click nose, then tail'}
            </Btn>
            <div className="mt-1 text-[10px] leading-snug text-slate-400">Turns the drawing so the nose points forward (−X), scales it to that length and puts the nose tip on the model origin.</div>
          </>
        ) : (
          <>
            <Row label="Real span" title="The aircraft's real wingtip-to-wingtip span in metres">
              <Num value={spanLen} min={0.001} step={0.1} digits={4} onChange={setSpanLen} />
              <span className="text-[10px] text-slate-500">m</span>
            </Row>
            <Btn active={spanning} disabled={!(spanLen && spanLen > 0)} onClick={() => setEditor('calibrating', spanning ? null : { blueprintId: b.id, points: [], span: spanLen! })}>
              {spanning ? (calibrating!.points.length ? 'Now click the other wingtip' : 'Now click one wingtip') : 'Click both wingtips'}
            </Btn>
            <div className="mt-1 text-[10px] leading-snug text-slate-400">Levels the drawing, scales it to that span and centres it on the centre line. Then set the height with the datum button below.</div>
          </>
        )}
        <div className="mt-2">
          <Btn active={datuming} onClick={() => setEditor('calibrating', datuming ? null : { blueprintId: b.id, points: [], datum: true })}>
            {datuming ? 'Now click the nose tip' : 'Set datum: click the nose tip'}
          </Btn>
          <div className="mt-1 text-[10px] leading-snug text-slate-400">Moves the drawing so the clicked point sits on the model origin (x 0, y 0, z 0), where a new body's nose starts. Click the same point of the aircraft in every view{b.view === 'front' ? ' (here, the centre of the nose)' : ''} and the three drawings and the body share one reference.</div>
        </div>
        <div className="mt-1 text-[11px] text-sky-100">Turned {(b.rotation_deg ?? 0).toFixed(1)}°, {(1 / b.meters_per_pixel).toFixed(1)} px per metre, centre at {b.offset.map((v) => v.toFixed(2)).join(', ')} m.</div>
      </div>
      <div className="mt-3 rounded bg-slate-800/40 p-2 ring-1 ring-slate-700">
        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Sheet with several views</div>
        <div className="flex items-center gap-2">
          {(['top', 'side', 'front'] as const).map((v) => (
            <Btn key={v} active={cropping?.blueprintId === b.id && cropping.view === v} onClick={() => setEditor('cropping', cropping?.blueprintId === b.id && cropping.view === v ? null : { blueprintId: b.id, view: v, corner: null })}>
              Cut out {v}
            </Btn>
          ))}
        </div>
        <div className="mt-1 text-[10px] leading-snug text-slate-500">Press a button, then click two opposite corners of a box drawn tight around that view (nose, tail and wingtips just inside). Each cut-out becomes its own blueprint layer in the right view. Hide or delete the sheet when all views are cut.</div>
      </div>
      <div className="mt-3 rounded bg-slate-800/40 p-2 ring-1 ring-slate-700">
        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Scale from real size</div>
        <Row label="This drawing shows" title="span: wingtip to wingtip, horizontal. length: horizontal in a side view, vertical in a top view. height: vertical. width / vertical: the raw horizontal / vertical extent">
          <Sel value={dim} options={['span', 'length', 'height', 'width', 'vertical'] as const} onChange={setDim} />
        </Row>
        <Row label="Real size" title="The object's real dimension in metres, e.g. 15.03 for an F-16's length">
          <Num value={metres} min={0.001} step={0.1} digits={4} onChange={setMetres} />
          <span className="text-[10px] text-slate-500">m</span>
        </Row>
        <Row label="Pixel extent" title="Leave empty to use the measured extent. Type a value when the red box picks up labels, arrows or ticks">
          <Num value={pxOverride} min={1} step={1} digits={1} onChange={setPxOverride} />
          <span className="whitespace-nowrap text-[10px] text-slate-500">{boxPx != null ? `measured ${boxPx}` : 'auto'}</span>
          {pxOverride != null && <button className="text-[10px] text-slate-500 hover:text-sky-300" title="Back to the measured extent" onClick={() => setPxOverride(null)}>↺</button>}
        </Row>
        <Row label="Ink threshold" title="Grey level (1 to 255) below which a pixel counts as part of the drawing">
          <Num value={tune.threshold} min={1} max={255} step={8} digits={0} onChange={(v) => setTune({ ...tune, threshold: v })} />
        </Row>
        <Row label="Edge margin" title="Trims the ends of the extent where fewer than this many ink pixels sit in a row or column. Removes thin tick marks; it also trims a needle-sharp tip by a few pixels, so use 1 for those">
          <Num value={tune.margin} min={1} max={50} step={1} digits={0} onChange={(v) => setTune({ ...tune, margin: v })} />
        </Row>
        <Row label="Place on axes" title="Top and side views: forward end of the drawing at x = 0. Top and front views: centred on y = 0">
          <Chk value={align} label="nose at x = 0, centred on the centre line" onChange={setAlign} />
        </Row>
        <div className="mt-1 flex items-center gap-2">
          <Btn active disabled={busy} onClick={() => scaleFromSize(true)}>{busy ? 'Measuring…' : 'Measure and scale'}</Btn>
          <Btn onClick={() => up('Rotate blueprint', (d) => { d.rotation_deg = ((d.rotation_deg ?? 0) + 90) % 360; if (d.measured_box && align) scaleBlueprintFromSize(d, 1, d.meters_per_pixel, true) })} title="Turn the image a quarter turn, e.g. a nose-up top view">Rotate 90° ({b.rotation_deg ?? 0}°)</Btn>
        </div>
        {note && <div className="mt-1 text-[11px] text-amber-100">{note}</div>}
        <div className="mt-1 text-[10px] leading-snug text-slate-500">The red box on the image shows what was measured; it should hug the drawing. If the nose ends up pointing aft, press Rotate 90° twice. Do this for each view with the same aircraft's real sizes and all views share one true scale.</div>
      </div>
      {b.calibration_length_m != null && <div className="mt-1 text-[10px] text-slate-500">Calibrated: the ruler points are {b.calibration_length_m} m apart.</div>}
    </Section>
  )
}

function FaceCard() {
  const sel = useEditor((s) => s.selection.faces)
  const summary = useEditor((s) => s.compiled.summary)
  const canonical = useEditor((s) => s.compiled.canonical)
  const index = sel.length === 1 ? sel[0] : null
  const f = index != null ? summary?.faces[index] : null
  if (!f) return null
  return (
    <Section title="Selected face">
      <div className="grid grid-cols-[92px_1fr] gap-x-2 gap-y-0.5 text-[11px]">
        <span className="text-slate-400">Solver face index</span>
        <span className="font-semibold tabular-nums text-amber-300">
          {f.face_index} <span className="font-normal text-slate-500">{canonical ? '(STEP order verified)' : '(verifying…)'}</span>
        </span>
        <span className="text-slate-400">Component</span>
        <span className="text-slate-200">{f.component_id} · {f.side}</span>
        <span className="text-slate-400">Body role</span>
        <span className="text-slate-200">{f.body_role} <span className="text-slate-500">(xband: {f.body_name})</span></span>
        <span className="text-slate-400">Part</span>
        <span className="text-slate-200">{f.part}{f.control_surface_id ? ` · ${f.control_surface_id}` : ''}</span>
        <span className="text-slate-400">RCS material</span>
        <span><span className="rounded px-1 text-slate-950" style={{ background: RCS_COLORS[f.rcs_material] }}>{f.rcs_material}</span></span>
        <span className="text-slate-400">Aero patch</span>
        <span style={{ color: AERO_COLORS[f.aero_patch_type] }}>{f.aero_patch_type}</span>
        <span className="text-slate-400">Tagged by</span>
        <span className="text-slate-200">{f.rule_ids.length ? f.rule_ids.join(', ') : 'default'}</span>
        <span className="text-slate-400">Area</span>
        <span className="tabular-nums text-slate-200">{f.area.toFixed(4)} m²</span>
      </div>
    </Section>
  )
}

const TRACE_AXES: Record<TracePath['view'], [string, string]> = { top: ['x', 'y'], side: ['x', 'z'], front: ['y', 'z'] }

/** Outline being traced: running numbers and how to finish. */
function TracingPanel() {
  const tracing = useEditor((s) => s.tracing)
  const setEditor = useEditor((s) => s.set)
  const flat = useEditor((s) => s.viewKind)
  const n = tracing?.points.length ?? 0
  return (
    <Section title="Trace outline">
      <div className="text-[11px] leading-snug text-slate-300">
        {flat === 'iso' ? 'Pick the Top, Side or Front view, then click around the outline on the blueprint.' : n === 0 ? `Click the first point of the outline in the ${flat} view.` : `${n} point${n === 1 ? '' : 's'}, ${fmtLen(pathLength(tracing!.points, false))} so far.`}
      </div>
      {n >= 2 && (
        <div className="mt-2 flex flex-wrap gap-2">
          <Btn active disabled={n < 3} onClick={() => finishTrace(true)}>Close outline</Btn>
          <Btn onClick={() => finishTrace(false)} title="Keep it as an open line, for measuring only">Keep as open line</Btn>
          <Btn tone="danger" onClick={() => setEditor('tracing', null)}>Discard</Btn>
        </div>
      )}
      <div className="mt-2 text-[10px] leading-snug text-slate-500">Click the first point again, double-click or press Enter to close. Hold Shift for a segment exactly along an axis. Backspace steps back one point. Scale and align the blueprint first, so the distances are real.</div>
    </Section>
  )
}

function TracePanel({ t }: { t: TracePath }) {
  const mutate = useEditor((s) => s.mutate)
  const select = useEditor((s) => s.select)
  const ir = useEditor((s) => s.ir)!
  const up = (label: string, fn: (d: TracePath) => void) => mutate(label, (d) => fn(d.traces.find((x) => x.id === t.id)!))
  const [au, av] = TRACE_AXES[t.view]
  const full = fullOutline(t)
  const b = bounds(full)
  // the outline of the other view that covers the same stretch of the body, if one was traced
  const partner = t.view === 'front' ? null : ir.traces.find((o) => o.closed && o.view === (t.view === 'top' ? 'side' : 'top') && Math.min(bounds(fullOutline(o)).u1, b.u1) - Math.max(bounds(fullOutline(o)).u0, b.u0) > 0.5 * (b.u1 - b.u0)) ?? null
  const [note, setNote] = useState<string | null>(null)
  const add = (label: string, make: (id: string) => Component | null) => {
    let made: string | null = null
    mutate(label, (d) => {
      const c = make(uid(label.includes('wing') ? 'wing' : label.includes('fin') ? 'fin' : 'body', allIds(d)))
      if (!c) return
      d.components.push(c)
      made = c.id
    })
    if (made) {
      select({ componentId: made })
      pickTool('station')
    } else setNote('This outline is too small or too thin to build from.')
  }
  return (
    <Section title="Traced outline">
      <Row label="Name">
        <Txt value={t.name} onChange={(v) => up('Rename outline', (d) => void (d.name = v))} />
      </Row>
      <Row label="View">
        <span className="text-[11px] capitalize text-slate-300">{t.view} · {t.closed ? 'closed outline' : 'open line'} · {t.points.length} points{t.mirror ? ' · mirrored' : ''}</span>
      </Row>
      <Row label={t.closed ? 'Perimeter' : 'Length'}>
        <span className="text-[11px] tabular-nums text-slate-100">{fmtLen(pathLength(full, t.closed))}</span>
      </Row>
      {t.closed && (
        <Row label="Area">
          <span className="text-[11px] tabular-nums text-slate-100">{polygonArea(full).toFixed(3)} m²</span>
        </Row>
      )}
      <Row label="Extent" title="Overall size of the outline along the two axes of its view">
        <span className="text-[11px] tabular-nums text-slate-100">{au} {fmtLen(b.u1 - b.u0)} · {av} {fmtLen(b.v1 - b.v0)}</span>
      </Row>
      {t.closed && t.view !== 'front' && (
        <div className="mt-2 rounded bg-sky-500/10 p-2 ring-1 ring-sky-500/40">
          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-sky-200">Build from this outline</div>
          <div className="flex flex-wrap gap-2">
            <Btn active onClick={() => add('Body from outline', (id) => fuselageFromTraces(id, t.view === 'top' ? t : partner, t.view === 'side' ? t : partner))}>Make body</Btn>
            <Btn onClick={() => add(t.view === 'top' ? 'Make wing from outline' : 'Make fin from outline', (id) => liftingFromTrace(id, t))}>{t.view === 'top' ? 'Make wing' : 'Make fin'}</Btn>
          </div>
          <div className="mt-1 text-[10px] leading-snug text-slate-400">
            {t.view === 'top' ? 'Body: this outline sets each ring\'s width and centre line. ' : 'Body: this outline sets each ring\'s height and vertical position. '}
            {partner ? `"${partner.name}" from the ${partner.view} view sets the ${t.view === 'top' ? 'heights' : 'widths'}.` : `No ${t.view === 'top' ? 'side' : 'top'} outline covers it yet, so the body is round; trace that view too for the real ${t.view === 'top' ? 'heights' : 'widths'}.`}
            {t.view === 'top' ? ' Wing: the starboard half (y above 0) becomes a mirrored wing with a station at every kink.' : ' Fin: an upright surface with a station at every kink.'}
          </div>
          {note && <div className="mt-1 text-[11px] text-amber-200">{note}</div>}
        </div>
      )}
      {t.view === 'front' && <div className="mt-2 text-[10px] leading-snug text-slate-500">Front outlines are for measuring and checking widths and heights. Bodies are built from the top and side outlines.</div>}
      <div className="mt-2 flex gap-2">
        {!t.closed && t.points.length >= 3 && <Btn onClick={() => up('Close outline', (d) => void (d.closed = true))}>Close</Btn>}
        <Btn tone="danger" onClick={() => { mutate('Delete outline', (d) => void (d.traces = d.traces.filter((x) => x.id !== t.id))); select({}) }}>Delete</Btn>
      </div>
      <div className="mt-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500">Points ({au}, {av}) in metres</div>
      <div className="mt-1 max-h-56 overflow-y-auto">
        {t.points.map((p, i) => (
          <div key={i} className="mb-0.5 flex items-center gap-1">
            <span className="w-5 text-right text-[10px] text-slate-500">{i + 1}</span>
            <Num value={p[0]} step={0.01} digits={4} onChange={(v) => up('Edit outline point', (d) => void (d.points[i] = [v, d.points[i][1]]))} />
            <Num value={p[1]} step={0.01} digits={4} onChange={(v) => up('Edit outline point', (d) => void (d.points[i] = [d.points[i][0], v]))} />
          </div>
        ))}
      </div>
      <div className="mt-1 text-[10px] leading-snug text-slate-500">Drag the yellow dots to adjust. Alt-click a dot removes it.</div>
    </Section>
  )
}

export function Inspector() {
  const ir = useEditor((s) => s.ir)
  const sel = useEditor((s) => s.selection)
  const mutate = useEditor((s) => s.mutate)
  const uiMode = useEditor((s) => s.uiMode)
  const summary = useEditor((s) => s.compiled.summary)
  const elapsed = useEditor((s) => s.compiled.elapsed)
  if (!ir) return null
  const comp = findComponent(ir, sel.componentId)
  const keep = ir.keep_ins.find((k) => k.id === sel.keepInId)
  const rule = ir.zone_rules.find((r) => r.rule_id === sel.ruleId)
  const bp = ir.blueprints.find((b) => b.id === sel.blueprintId)
  const trace = (ir.traces ?? []).find((t) => t.id === sel.traceId)
  const tool = useEditor((s) => s.tool)
  return (
    <div className={`scroll-thin flex h-full ${uiMode === 'cad' ? 'w-[468px]' : 'w-[348px]'} shrink-0 flex-col overflow-y-auto border-l border-slate-800 bg-[#0f1620]`}>
      <div className="border-b border-slate-800 px-3 py-2">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">{uiMode === 'sculpt' ? 'Freeform sculpt' : 'Parametric CAD'} · inspector</div>
        <div className="truncate text-[13px] font-semibold text-slate-100">{comp?.name ?? keep?.name ?? (rule ? rule.label || rule.rule_id : bp ? `${bp.view} blueprint` : trace ? trace.name : ir.name)}</div>
      </div>
      <FaceCard />
      {comp?.kind === 'fuselage' && <FuselagePanel c={comp} />}
      {comp?.kind === 'lifting_surface' && <LiftingPanel c={comp} />}
      {comp?.kind === 'attachment' && <AttachmentPanel c={comp} />}
      {keep && <KeepInPanel k={keep} />}
      {rule && <RulePanel r={rule} />}
      {bp && <BlueprintPanel b={bp} />}
      {tool === 'trace' && !trace && <TracingPanel />}
      {trace && <TracePanel key={trace.id} t={trace} />}
      {!comp && !keep && !rule && !bp && !trace && tool !== 'trace' && (
        <Section title="Design">
          <Row label="Name">
            <Txt value={ir.name} onChange={(v) => mutate('Rename design', (d) => void (d.name = v))} />
          </Row>
          <Row label="Schema">
            <span className="text-[11px] text-slate-300">AircraftDesignIR {ir.schema_version} · metres · +X aft, +Y starboard, +Z up</span>
          </Row>
          <Row label="Contents">
            <span className="text-[11px] text-slate-300">
              {ir.components.length} components, {ir.keep_ins.length} keep-ins, {ir.zone_rules.length} zone rules
            </span>
          </Row>
          {summary && (
            <Row label="Last rebuild">
              <span className="text-[11px] tabular-nums text-slate-300">
                {summary.patch_count} faces, {elapsed.toFixed(2)} s
              </span>
            </Row>
          )}
          <div className="mt-2 text-[11px] leading-relaxed text-slate-500">Click a component in the viewport or the hierarchy. The pill at the top switches between sculpt handles and exact tables; both edit the same model, so nothing is converted or lost when you switch.</div>
        </Section>
      )}
    </div>
  )
}
