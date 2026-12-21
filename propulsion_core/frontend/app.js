// Engine design wizard, four steps:
// 1 mission and preset, 2 cycle / VABI / stages with the live meridional
// section, 3 blisks, adaptive stages and nozzle, 4 3D model and export.
// Every change posts the EngineSpec to /api/propulsion/solve.
import { Viewer } from './viewer.js';
import { drawMeridional } from './meridional.js';

const API = '/api/propulsion';
const $ = q => document.querySelector(q);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k === 'class') n.className = v;
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  n.append(...kids.flat().filter(k => k != null && k !== ''));
  return n;
};
const fmt = (v, d = 2) => v == null ? '–' : Number(v).toLocaleString('en', { maximumFractionDigits: d, minimumFractionDigits: d });
async function call(path, body) {
  const r = await fetch(API + path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : (j.detail || []).map(d => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ') || r.statusText);
  return j;
}

const STEPS = ['Mission and preset', 'Cycle, VABI and stages', 'Blisks and nozzle', '3D model and export'];
const ARCH = { LBP: 'Low bypass', HBP: 'High bypass', '3STREAM_ADAPTIVE': '3-stream adaptive' };
const NOZZLE = { convergent: 'Convergent', convergent_divergent: 'Convergent-divergent', three_stream_ejector: 'Three-stream ejector' };
const state = { step: 0, meta: null, preset: 'adaptive_supersonic', spec: null, sol: null, error: null,
  highlight: 'all', streams3d: 'none', balance: null, balancing: false, objective: 'tsfc', titCap: '',
  cad: null, building: false, cadSpec: null, blades: 'all', airfoil: 'auto', fillets: true, row: null };
window.__state = state;
const viewer = new Viewer($('#gl'));

// ---------------------------------------------------------------- solving
let timer = null, seq = 0;
function changed() {                       // a spec field changed
  state.balance = null;
  clearTimeout(timer);
  timer = setTimeout(solve, 40);
}
async function solve() {
  const id = ++seq;
  const t = performance.now();
  try {
    const sol = await call('/solve', state.spec);
    if (id !== seq) return;
    state.sol = sol; state.error = null;
    $('#status').textContent = `solver ${sol.solve_ms.toFixed(0)} ms · round trip ${(performance.now() - t).toFixed(0)} ms`;
  } catch (e) {
    if (id !== seq) return;
    state.error = e.message;
    $('#status').textContent = 'not solved';
  }
  paint();
}

function set(key, value) { state.spec[key] = value; changed(); }

function loadPreset(key) {
  state.preset = key;
  state.spec = structuredClone(state.meta.presets[key].spec);
  state.cad = null;
  changed(); render();
}

function setArchitecture(a) {
  if (state.spec.architecture === a) return;
  // start from a preset of that architecture, keep the mission
  const [key, p] = Object.entries(state.meta.presets).find(([, v]) => v.spec.architecture === a);
  const keep = ['target_thrust_n', 'altitude_m', 'mach'].map(k => [k, state.spec[k]]);
  state.spec = { ...structuredClone(p.spec), ...Object.fromEntries(keep) };
  state.preset = null;
  changed(); render();
}

// stage counts the solver is using (given or sized automatically)
function counts() {
  const l = state.sol?.layout || {};
  const three = state.spec.architecture === '3STREAM_ADAPTIVE';
  return three ? { adaptive: l.fan_front, fan: l.fan_rear, hpc: l.hpc, hpt: l.hpt, lpt: l.lpt }
    : { fan: l.fan_front, hpc: l.hpc, hpt: l.hpt, lpt: l.lpt };
}
function pruneBlisks() {
  const c = counts();
  state.spec.blisk_stages = state.spec.blisk_stages.filter(b => {
    const [comp, k] = [b.slice(0, b.lastIndexOf('_')), +b.slice(b.lastIndexOf('_') + 1)];
    const given = state.spec[comp === 'adaptive' ? 'adaptive_fan_stages' : comp + '_stages'];
    return k <= (given ?? c[comp] ?? 99);
  });
}

// ---------------------------------------------------------------- widgets
function slider(key, label, unit, min, max, step, scale = 1, digits) {
  const v = state.spec[key] / scale;
  const num = el('input', { type: 'number', min, max, step, value: +v.toFixed(6) });
  const rng = el('input', { type: 'range', min, max, step, value: v });
  const on = src => () => {
    const x = parseFloat(src.value);
    if (!isFinite(x)) return;
    (src === num ? rng : num).value = x;
    set(key, x * scale);
  };
  num.addEventListener('input', on(num));
  rng.addEventListener('input', on(rng));
  return el('div', { class: 'field' }, el('label', {}, label, el('span', {}, unit)), el('div', { class: 'row' }, rng, num));
}
const select = (opts, cur, fn) => el('select', { onchange: e => fn(e.target.value) }, opts.map(([v, t]) => el('option', { value: v, selected: v === cur ? '' : false }, t)));
const seg = (opts, cur, fn) => el('div', { class: 'seg' }, opts.map(([v, t]) => el('button', { class: v === cur ? 'on' : '', onclick: () => fn(v) }, t)));

function stageRow(comp, label) {
  const key = comp === 'adaptive' ? 'adaptive_fan_stages' : comp + '_stages';
  const n = counts()[comp] || 0, given = state.spec[key];
  const inp = el('input', { type: 'number', min: 1, max: comp === 'hpc' ? 20 : 12, placeholder: n || 'auto', value: given ?? '', title: 'Empty = sized automatically',
    onchange: e => { state.spec[key] = e.target.value === '' ? null : Math.round(+e.target.value); pruneBlisks(); changed(); } });
  const chips = el('div', { class: 'chips' }, Array.from({ length: n }, (_, i) => {
    const name = `${comp}_${i + 1}`, on = state.spec.blisk_stages.includes(name);
    return el('button', { class: on ? 'on' : '', title: on ? 'Blisk (one piece)' : 'Separate blades', onclick: () => {
      state.spec.blisk_stages = on ? state.spec.blisk_stages.filter(b => b !== name) : [...state.spec.blisk_stages, name];
      changed(); render();
    } }, i + 1);
  }));
  return el('div', { class: 'hw' }, el('span', {}, label), inp, chips);
}

// ------------------------------------------------------------------ steps
function stepMission() {
  const s = state.spec;
  return [
    el('h2', {}, 'Mission and engine type'),
    el('p', { class: 'hint' }, 'Pick a use case, or choose the architecture and set the design point yourself.'),
    el('div', { class: 'cards' }, Object.entries(state.meta.presets).map(([k, p]) =>
      el('div', { class: 'card' + (state.preset === k ? ' on' : ''), onclick: () => loadPreset(k) },
        el('b', {}, p.label), el('small', {}, `${ARCH[p.spec.architecture]} · ${p.note}`)))),
    el('h3', {}, 'Architecture'),
    seg(Object.entries(ARCH), s.architecture, setArchitecture),
    el('h3', {}, 'Design point'),
    slider('target_thrust_n', 'Net thrust', 'kN', 2, 400, 0.5, 1000),
    slider('altitude_m', 'Altitude', 'm', 0, 20000, 100),
    slider('mach', 'Flight Mach number', '', 0, 2.5, 0.01),
    s.architecture !== 'HBP' ? el('label', { class: 'check' }, el('input', { type: 'checkbox', checked: s.afterburner ? '' : false,
      onchange: e => { s.afterburner = e.target.checked; if (s.afterburner && s.nozzle_type === 'convergent') s.nozzle_type = 'convergent_divergent'; changed(); render(); } }), 'Afterburner') : '',
    s.afterburner ? slider('afterburner_temp_k', 'Afterburner exit temperature', 'K', 1500, 2300, 10) : '',
  ];
}

function stepCycle() {
  const s = state.spec, three = s.architecture === '3STREAM_ADAPTIVE';
  return [
    el('h2', {}, 'Cycle, VABI and stages'),
    el('p', { class: 'hint' }, 'The section and the guardrail lights update as you move a slider.'),
    slider('opr', 'Overall pressure ratio', '', 8, 60, 0.5),
    slider('fpr', 'Fan pressure ratio', '', 1.2, 6, 0.02),
    slider('tit_k', 'Turbine inlet temperature', 'K', 1200, 2100, 10),
    slider('bpr1', 'Bypass ratio BPR1 (second stream)', '', 0.05, s.architecture === 'HBP' ? 15 : 3, 0.05),
    three ? [el('h3', {}, 'Third stream and VABI'),
      slider('bpr3', 'Third-stream bypass ratio BPR3', '', 0, 1.5, 0.01),
      slider('fpr3', 'Adaptive fan pressure ratio FPR3', '', 1.1, 3, 0.02),
      slider('vabi_open', 'VABI open fraction', '', 0.2, 1, 0.01),
      el('div', { class: 'field' }, el('label', {}, 'Operating mode'),
        seg([['high_efficiency_cruise', 'Efficient cruise'], ['high_thrust_dash', 'High-thrust dash']], s.operating_mode, v => { set('operating_mode', v); render(); }))] : '',
    el('h3', {}, 'Stages'),
    slider('hub_tip_ratio', 'Fan inlet hub/tip ratio', '', 0.25, 0.6, 0.01),
    el('p', { class: 'hint' }, 'Stage counts: leave empty to size automatically.'),
    three ? stageRowPlain('adaptive', 'Adaptive fan') : '', stageRowPlain('fan', 'Fan'), stageRowPlain('hpc', 'HPC'),
    stageRowPlain('hpt', 'HPT'), stageRowPlain('lpt', 'LPT'),
    el('h3', {}, 'Auto-balance'),
    el('p', { class: 'hint' }, 'Moves FPR, FPR3, VABI, hub/tip ratio and the stage work splits until every compressor stage has ψ ≤ 0.42 and the mixer balances, then minimises the objective at this thrust.'),
    el('div', { class: 'row2' },
      select([['tsfc', 'Minimise TSFC'], ['frontal_area', 'Minimise frontal area']], state.objective, v => { state.objective = v; }),
      el('input', { type: 'number', min: 1200, max: 2100, step: 10, placeholder: 'TIT cap [K], optional', style: 'flex:1', value: state.titCap, oninput: e => { state.titCap = e.target.value; } })),
    el('button', { class: 'primary big', id: 'run-balance', disabled: state.balancing ? '' : false, onclick: runBalance }, state.balancing ? 'Balancing…' : 'Auto-balance'),
    el('div', { id: 'bal-out' }, state.balance ? balanceReport(state.balance) : ''),
  ];
}
function stageRowPlain(comp, label) {
  const row = stageRow(comp, label);
  row.lastChild.replaceChildren(el('span', { style: 'color:var(--dim)', 'data-inuse': comp }, `${counts()[comp] ?? '–'} in use`));
  return row;
}

function stepHardware() {
  const s = state.spec, three = s.architecture === '3STREAM_ADAPTIVE';
  const nozzles = Object.entries(NOZZLE).filter(([k]) => (k !== 'three_stream_ejector' || three) && !(s.afterburner && k === 'convergent'));
  return [
    el('h2', {}, 'Blisks, adaptive stages and nozzle'),
    el('p', { class: 'hint' }, 'Click a stage number to make it a one-piece blisk (white outline in the section). Blisks are fused solids with root fillets in the CAD model.'),
    three ? [el('h3', {}, 'Adaptive (third-stream) fan'), stageRow('adaptive', 'Adaptive fan'),
      el('p', { class: 'hint' }, 'Adaptive fan rotors carry a tip-shroud ring. The third stream leaves behind these stages.')] : '',
    el('h3', {}, 'Compressors and turbines'),
    stageRow('fan', 'Fan'), stageRow('hpc', 'HPC'), stageRow('hpt', 'HPT'), stageRow('lpt', 'LPT'),
    el('h3', {}, 'Nozzle hardware'),
    el('div', { class: 'cards' }, nozzles.map(([k, t]) => el('div', { class: 'card' + (s.nozzle_type === k ? ' on' : ''), onclick: () => { set('nozzle_type', k); render(); } },
      el('b', {}, t), el('small', {}, { convergent: 'Fixed throat at the exit; for subsonic cruise.', convergent_divergent: 'Throat and fully expanding exit; for supersonic flight and afterburning.',
        three_stream_ejector: 'Third stream is carried to the main exit and shrouds the core jet.' }[k])))),
    state.sol ? el('table', {}, el('tr', {}, el('th', {}, 'Nozzle'), el('th', {}, 'Throat'), el('th', {}, 'Exit')),
      el('tr', {}, el('td', {}, 'Area [m²]'), el('td', {}, fmt(state.sol.summary.nozzle_throat_area, 3)), el('td', {}, fmt(state.sol.summary.nozzle_exit_area, 3)))) : '',
  ];
}

function stepModel() {
  const stale = state.cad && state.cadSpec !== JSON.stringify(state.spec);
  return [
    el('h2', {}, '3D model and export'),
    el('p', { class: 'hint' }, 'The viewport shows a live preview. Generate the CAD model to get exact B-Rep solids from OpenCascade, the STEP files and the mass properties.'),
    el('div', { class: 'field' }, el('label', {}, 'Blade rows'), select([['all', 'All rows'], ['faces', 'Front fan and last turbine stage only'], ['none', 'None (casings, blisks and centrebody)']], state.blades, v => { state.blades = v; })),
    el('div', { class: 'field' }, el('label', {}, 'Aerofoil sections'), select([['auto', 'Auto: matched to Mach number and loading'], ['naca65', 'NACA 65-series everywhere'], ['cda', 'Controlled diffusion everywhere'], ['dca', 'Double circular arc everywhere'], ['mca', 'Multiple circular arc everywhere'], ['naca4', 'NACA four-digit everywhere']], state.airfoil, v => { state.airfoil = v; })),
    el('div', { class: 'field' }, el('label', {}, 'Blisk root fillets'), select([['on', 'On'], ['off', 'Off (faster build)']], state.fillets ? 'on' : 'off', v => { state.fillets = v === 'on'; })),
    el('button', { class: 'primary big', id: 'run-cad', disabled: state.building ? '' : false, onclick: runCad }, state.building ? 'Building, 1 to 4 minutes…' : 'Generate CAD model'),
    el('a', { class: 'dl' + (state.cad && !stale ? '' : ' off'), id: 'download-step', href: state.cad?.step_url || '#', download: 'engine.step' }, 'Download STEP (NURBS_CAD / CAM)'),
    stale ? el('div', { class: 'warn' }, 'The design changed after this model was built. Generate it again before downloading.') : '',
    el('div', { id: 'cad-out' }, state.cad ? cadReport(state.cad) : ''),
  ];
}

// --------------------------------------------------------------- reports
function balanceReport(r) {
  if (r.error) return el('div', { class: 'err' }, r.error);
  const row = (name, a, b, d) => el('tr', {}, el('td', {}, name), el('td', {}, fmt(a, d)), el('td', {}, fmt(b, d)));
  const psi = o => Math.max(...Object.values(o.psi_max));
  return el('div', {},
    el('div', { class: r.feasible ? 'ok' : 'warn' }, r.feasible
      ? `Balanced in ${r.iterations} iterations (${fmt(r.seconds, 1)} s). ${r.violations_before.length} violation${r.violations_before.length === 1 ? '' : 's'} removed.`
      : `Could not remove every violation: ${r.violations_after.join(' ')}`),
    el('table', { class: 'delta' }, el('tr', {}, el('th', {}, ''), el('th', {}, 'Before'), el('th', {}, 'After')),
      row('Highest ψ', psi(r.before), psi(r.after), 3), row('TSFC [mg/N·s]', r.before.tsfc_mg, r.after.tsfc_mg),
      row('Frontal area [m²]', r.before.frontal_area, r.after.frontal_area, 3), row('TIT [K]', r.before.tt4, r.after.tt4, 0),
      Object.entries(r.changes).filter(([k]) => k !== 'tt4').map(([k, c]) => row({ fpr: 'FPR', fpr3: 'FPR3', vabi: 'VABI open', htr_fan: 'Hub/tip ratio', opr: 'OPR' }[k] || k, c.before, c.after, 3))),
    r.stage_changes.length ? el('p', { class: 'hint' }, 'Stages added: ' + r.stage_changes.join(', ').replaceAll('_', ' ')) : '',
    el('button', { class: 'primary', id: 'apply-balance', onclick: () => { state.spec = r.spec; state.balance = null; state.preset = null; clearTimeout(timer); solve().then(render); } }, 'Apply balanced design'));
}
async function runBalance() {
  state.balancing = true; render();
  try {
    state.balance = await call('/auto-balance', { spec: state.spec, objective: state.objective, tit_max_k: state.titCap ? +state.titCap : null });
  } catch (e) { state.balance = { error: e.message }; }
  state.balancing = false; render();
}

function cadReport(r) {
  if (r.error) return el('div', { class: 'err' }, r.error);
  const bad = r.parts.filter(p => !p.watertight), m = r.mass_properties;
  const names = { 'engine_cem.step': 'Labelled multi-body STEP for CEM (radar-facing rows)', 'engine_intake.step': 'Labelled STEP, intake cavity', 'engine_nozzle.step': 'Labelled STEP, nozzle cavity',
    'engine.glb': 'GLB mesh', 'engine.stl': 'STL (meshed on request)', 'engine_stl_parts.zip': 'One STL per part (meshed on request)', 'engine.manifest.json': 'Part manifest', 'report.json': 'Design report' };
  const top = [...m.parts].sort((a, b) => b.mass_kg - a.mass_kg).slice(0, 8);
  return el('div', {},
    el('div', { class: bad.length ? 'err' : 'ok' }, bad.length ? `Not watertight: ${bad.map(p => p.name).join(', ')}` : `${r.parts.length} parts, ${r.solids} solids. Every solid is closed and valid.`),
    el('h3', {}, 'Mass properties'),
    el('table', {}, el('tr', {}, el('td', {}, 'Casings, blades and blisks'), el('td', {}, `${fmt(m.mass_shell_kg, 0)} kg`)),
      el('tr', {}, el('td', {}, 'All solids as modelled'), el('td', {}, `${fmt(m.mass_kg, 0)} kg`)),
      el('tr', {}, el('td', {}, 'Material volume'), el('td', {}, `${fmt(m.volume_m3, 3)} m³`)),
      el('tr', {}, el('td', {}, 'Centre of gravity x'), el('td', {}, `${fmt(m.cg_x_m, 2)} m`)),
      el('tr', {}, el('td', {}, 'Envelope L × D'), el('td', {}, `${fmt(m.envelope_m.length, 2)} × ${fmt(m.envelope_m.diameter, 2)} m`))),
    el('p', { class: 'hint' }, 'Mass of the solids as modelled. Casings are solid between their flow walls and the hub, centrebody and tail cone have no bores, so these are upper bounds, not a weight estimate.'),
    el('table', {}, el('tr', {}, el('th', {}, 'Heaviest parts'), el('th', {}, 'kg'), el('th', {}, 'Material')),
      top.map(p => el('tr', {}, el('td', {}, p.name), el('td', {}, fmt(p.mass_kg, 1)), el('td', {}, p.material)))),
    el('h3', {}, 'Other files'),
    el('div', { class: 'links' }, Object.entries(names).map(([n, t]) => el('a', { href: r.files[n], download: n }, t))));
}
async function runCad() {
  state.building = true; render();
  const spec = structuredClone(state.spec);
  try {
    const r = await call('/generate-cad', { spec, blades: state.blades, airfoil: state.airfoil, fillets: state.fillets });
    state.cad = r; state.cadSpec = JSON.stringify(spec);
    await viewer.setBrep(r.glb_url);
    viewer.setWire($('#wire').checked);
    $('#view-mode').textContent = 'B-Rep model';
  } catch (e) { state.cad = { error: e.message, parts: [] }; state.cadSpec = null; }
  state.building = false; render();
}

// ---------------------------------------------------------------- painting
function paint() {            // everything that follows the solution
  const sol = state.sol;
  $('#warnings').replaceChildren(
    state.error ? el('div', { class: 'err' }, state.error) : '',
    ...(sol && !state.error ? sol.warnings.map(w => el('div', { class: 'warn' }, w)) : []));
  if (!sol) return;
  $('#badges').replaceChildren(...sol.badges.map(b => el('div', { class: 'badge ' + b.level, title: b.label }, el('i'), el('b', {}, b.label), el('span', {}, b.text))));
  drawMeridional($('#meridional'), sol.flowpath, state.highlight);
  $('#legend').replaceChildren(...Object.entries(sol.flowpath.streams).map(([k, s]) => el('span', {
    onmouseenter: () => { state.highlight = k; drawMeridional($('#meridional'), state.sol.flowpath, k); },
    onmouseleave: () => { state.highlight = 'all'; drawMeridional($('#meridional'), state.sol.flowpath, 'all'); } }, el('i', { style: `background:${s.color}` }), s.label)));
  const p = sol.performance, three = state.spec.architecture === '3STREAM_ADAPTIVE';
  const kpi = (label, v, unit) => el('div', { class: 'kpi' }, el('span', {}, label), el('b', {}, v), el('i', {}, unit));
  $('#kpis').replaceChildren(
    kpi('Net thrust', fmt(p.thrust / 1000, 1), 'kN'), kpi('TSFC', fmt(p.tsfc_mg), 'mg/N·s'), kpi('Specific thrust', fmt(p.specific_thrust, 0), 'N·s/kg'),
    kpi('Air flow', fmt(p.mdot, 1), 'kg/s'), kpi('Flow core / bypass' + (three ? ' / third' : ''), [p.mdot_core, p.mdot_byp2, three ? p.mdot_byp3 : null].filter(v => v != null).map(v => fmt(v, 1)).join(' / '), 'kg/s'),
    kpi('Speed LP / HP', `${fmt(sol.rpm.lp, 0)} / ${fmt(sol.rpm.hp, 0)}`, 'rpm'), kpi('Fan diameter', fmt(p.fan_diameter, 3), 'm'), kpi('Length', fmt(sol.summary.length, 2), 'm'));
  $('#stations').replaceChildren(el('tr', {}, el('th', {}, 'Station'), el('th', {}, 'Tt [K]'), el('th', {}, 'Pt [kPa]')),
    ...sol.stations.map(s => el('tr', {}, el('td', {}, s.name), el('td', {}, fmt(s.tt, 0)), el('td', {}, fmt(s.pt / 1000, 1)))));
  const names = { fan_front: three ? 'Adaptive fan' : 'Fan', fan_rear: 'Fan', hpc: 'HPC', hpt: 'HPT', lpt: 'LPT' };
  $('#machinery').replaceChildren(el('tr', {}, el('th', {}, ''), el('th', {}, 'Stages'), el('th', {}, 'ψ max'), el('th', {}, 'Tip [m/s]')),
    ...Object.entries(sol.turbomachinery).map(([k, t]) => {
      const psi = Math.max(...t.psi), comp = k.startsWith('fan') || k === 'hpc';
      return el('tr', {}, el('td', {}, names[k]), el('td', {}, t.psi.length),
        el('td', { style: comp && psi > 0.45 ? 'color:var(--bad)' : comp && psi > 0.42 ? 'color:var(--warn)' : '' }, fmt(psi)), el('td', {}, fmt(Math.max(...[].concat(t.u_tip)), 0)));
    }));
  const mm = v => v ? `${fmt(v[0] * 1000, 0)}–${fmt(v[1] * 1000, 0)}` : '–';
  $('#radii').replaceChildren(el('tr', {}, el('th', {}, 'Face'), el('th', {}, 'Core'), el('th', {}, 'Bypass'), three ? el('th', {}, 'Third') : ''),
    ...sol.radii.map(f => el('tr', {}, el('td', {}, `${names[f.component]} ${f.stage}`), el('td', {}, mm(f.core)), el('td', {}, mm(f.byp2)), three ? el('td', {}, mm(f.byp3)) : '')));
  const modes = sol.modes;
  $('#modes').previousElementSibling.style.display = $('#modes').style.display = modes ? '' : 'none';
  if (modes) $('#modes').replaceChildren(el('tr', {}, el('th', {}, ''), el('th', {}, 'Cruise'), el('th', {}, 'Dash')),
    ...[['Thrust [kN]', 'thrust', 1e-3, 1], ['TSFC [mg/N·s]', 'tsfc_mg', 1, 2], ['Third-stream BPR', 'bpr3', 1, 2]].map(([t, k, sc, d]) =>
      el('tr', {}, el('td', {}, t), el('td', {}, fmt(modes.high_efficiency_cruise[k] * sc, d)), el('td', {}, fmt(modes.high_thrust_dash[k] * sc, d)))));
  paintSections();
  // 3D
  if (!state.cad || state.cadSpec !== JSON.stringify(state.spec)) {
    viewer.setPreview(sol.geometry);
    viewer.setWire($('#wire').checked);
    $('#view-mode').textContent = 'Live preview';
  }
  const sel = $('#streams'), cur = state.streams3d;
  sel.replaceChildren(el('option', { value: 'none' }, 'off'), el('option', { value: 'all' }, 'all'),
    ...Object.entries(sol.flowpath.streams).map(([k, s]) => el('option', { value: k }, s.label)));
  sel.value = [...sel.options].some(o => o.value === cur) ? cur : 'none';
  viewer.setStreams(sol.flowpath.streams, sel.value);
  // stage chips depend on the solved layout
  if (state.step === 2 || state.step === 1) refreshCounts();
}
const FAM = { naca65: ['NACA 65', '#8fd3a8'], cda: ['CDA', '#4da3ff'], dca: ['DCA', '#ffb454'], mca: ['MCA', '#ff7b72'], turbine: ['Turbine', '#e0a030'], naca4: ['NACA 4', '#c5ccd6'] };
let secSeq = 0;
async function paintSections() {
  const af = state.sol.airfoils, pick = $('#row-pick');
  const names = af.rows.map(r => r.row);
  if (!names.includes(state.row)) state.row = names[0];
  pick.replaceChildren(...af.rows.map(r => el('option', { value: r.row, selected: r.row === state.row ? '' : false }, r.row.replaceAll('_', ' '))));
  const secs = af.sections[state.row], turb = secs[0].zweifel != null;
  const lab = ['Hub', '25%', 'Mean', '75%', 'Tip'];
  $('#sec-table').replaceChildren(el('tr', {}, el('th', {}, 'Span'), el('th', {}, 'Section'), el('th', {}, 'Mach'), el('th', {}, 't/c'), el('th', {}, 'Camber'), el('th', {}, turb ? 'Zweifel' : 'DF')),
    ...secs.map((q, i) => el('tr', {}, el('td', {}, lab[i] || i), el('td', {}, el('span', { class: 'fam', style: `background:${FAM[q.family][1]}` }, FAM[q.family][0])),
      el('td', {}, fmt(q.mach)), el('td', {}, fmt(q.tc, 3)), el('td', {}, fmt(q.camber, 1) + '°'),
      el('td', { style: !turb && q.diffusion_factor > 0.6 ? 'color:var(--bad)' : '' }, fmt(turb ? q.zweifel : q.diffusion_factor)))));
  $('#sec-warn').replaceChildren(...af.warnings.map(w => el('div', { class: 'warn' }, w)));
  // hub, mean and tip profiles at their stagger
  const id = ++secSeq;
  const shapes = await Promise.all([0, 2, 4].map(i => call('/airfoils/section', { family: secs[i].family, camber: secs[i].camber, tc: secs[i].tc, stagger: secs[i].stagger, params: secs[i].params, n: 31 })));
  if (id !== secSeq) return;
  const svg = $('#sec-plot'), W = svg.clientWidth || 300, H = svg.clientHeight || 120, NS = 'http://www.w3.org/2000/svg';
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  shapes.forEach((sh, k) => {
    const xy = sh.coordinates, xs = xy.map(p => p[0]), ys = xy.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const cw = W / 3, sc = Math.min((cw - 16) / (x1 - x0), (H - 26) / (y1 - y0));
    const ox = k * cw + cw / 2 - sc * (x0 + x1) / 2, oy = (H - 12) / 2 + sc * (y0 + y1) / 2;
    const pg = document.createElementNS(NS, 'polygon');
    pg.setAttribute('points', xy.map(([x, y]) => `${(ox + sc * x).toFixed(1)},${(oy - sc * y).toFixed(1)}`).join(' '));
    pg.setAttribute('fill', FAM[sh.family][1]); pg.setAttribute('opacity', 0.85);
    const tx = document.createElementNS(NS, 'text');
    tx.setAttribute('x', k * cw + cw / 2); tx.setAttribute('y', H - 4); tx.setAttribute('text-anchor', 'middle');
    tx.textContent = `${['hub', 'mean', 'tip'][k]} · ${FAM[sh.family][0]}`;
    svg.append(pg, tx);
  });
}
let lastCounts = '';
function refreshCounts() {
  const c = JSON.stringify(counts());
  if (c === lastCounts) return;
  lastCounts = c; pruneBlisks();
  if (state.step === 2) render();                 // blisk chips follow the stage counts
  else for (const n of document.querySelectorAll('[data-inuse]')) n.textContent = `${counts()[n.dataset.inuse] ?? '–'} in use`;
}

function render() {
  $('#steps').replaceChildren(...STEPS.map((s, i) => el('button', { class: i === state.step ? 'on' : '', onclick: () => { state.step = i; render(); } }, el('b', {}, i + 1), s)));
  const body = $('#step-body'), top = body.parentElement.scrollTop;
  body.replaceChildren(...[stepMission, stepCycle, stepHardware, stepModel][state.step]().flat(3).filter(Boolean));
  body.parentElement.scrollTop = top;
  $('#back').disabled = state.step === 0;
  $('#next').style.visibility = state.step === STEPS.length - 1 ? 'hidden' : 'visible';
  const three = state.step === 3;
  if ($('#stage').classList.contains('three') !== three) {
    $('#stage').classList.toggle('three', three);
    viewer.resize();
    if (three) viewer.fit(); else if (state.sol) drawMeridional($('#meridional'), state.sol.flowpath, state.highlight);
  }
}

$('#back').onclick = () => { state.step = Math.max(0, state.step - 1); render(); };
$('#next').onclick = () => { state.step = Math.min(STEPS.length - 1, state.step + 1); render(); };
$('#cut').onchange = e => viewer.setCut(e.target.checked);
$('#wire').onchange = e => viewer.setWire(e.target.checked);
$('#blades').onchange = e => viewer.setBlades(e.target.checked);
$('#streams').onchange = e => { state.streams3d = e.target.value; viewer.setStreams(state.sol?.flowpath.streams, e.target.value); };
$('#fit').onclick = () => viewer.fit();
$('#row-pick').onchange = e => { state.row = e.target.value; paintSections(); };
new ResizeObserver(() => { if (state.sol && state.step !== 3) drawMeridional($('#meridional'), state.sol.flowpath, state.highlight); }).observe($('#plot-wrap'));

state.meta = await call('/presets');
state.spec = structuredClone(state.meta.presets[state.preset].spec);
render();
await solve();
lastCounts = JSON.stringify(counts());
render();
