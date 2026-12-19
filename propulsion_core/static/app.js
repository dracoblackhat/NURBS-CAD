import { Viewer } from './viewer.js';

const API = '/api/propulsion';
const $ = s => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) e.append(k instanceof Node ? k : document.createTextNode(k ?? ''));
  return e;
};
const fmt = (v, d = 2) => v == null || !isFinite(v) ? '–' : Number(v).toLocaleString('en', { maximumFractionDigits: d, minimumFractionDigits: d });

async function post(path, body) {
  const r = await fetch(API + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : j.detail?.map(d => d.msg).join('; ') || r.statusText);
  return j;
}

const STEPS = ['Architecture', 'Flight and size', 'Cycle', 'Optimise', 'Geometry and export'];
const state = {
  step: 0, preset: 'adaptive_supersonic', arch: null, params: {}, options: {}, meta: null, data: null,
  opt: { objective: 'tsfc', method: 'SLSQP', vars: {}, minFs: null, maxTt3: 950, maxD: '' },
  optResult: null, cad: null, blades: 'all', airfoil: 'naca', fillets: true, sweepVar: 'opr',
};
const viewer = new Viewer($('#gl'));
let timer = null, seq = 0;

function design() { return { arch: state.arch, params: state.params, options: state.options }; }
const emptyOptions = () => ({ fan_stages: null, adaptive_fan_stages: null, hpc_stages: null, hpt_stages: null, lpt_stages: null, blisks: [], work_split: null });

function loadPreset(key) {
  const p = state.meta.use_cases[key] || state.meta.presets[key];
  state.preset = key;
  state.arch = { sizing: 'mdot', ...p.arch };
  state.params = { ...p.params };
  state.options = { ...emptyOptions(), ...(p.options || {}) };
  state.options.blisks = [...state.options.blisks];
  state.dashFraction = p.dash_fraction ?? 0.15;
  state.optResult = null; state.balResult = null; state.cad = null; state.opt.minFs = null;
  viewer.fitted = false;
}

function schedule() {
  clearTimeout(timer);
  timer = setTimeout(refresh, 90);
}

async function refresh() {
  const my = ++seq;
  $('#status').textContent = 'solving';
  const t0 = performance.now();
  try {
    const d = await post('/geometry', design());
    if (my !== seq) return;
    state.data = d;
    viewer.setPreview(d);
    $('#view-mode').textContent = 'Live preview';
    renderResults(d.cycle, d);
  } catch (e) {
    if (my !== seq) return;
    try {
      const c = await post('/analyze', design());
      renderResults(c, null, e.message);
    } catch (e2) { $('#warnings').replaceChildren(el('div', { class: 'err' }, e2.message)); }
  }
  $('#status').textContent = `${(performance.now() - t0).toFixed(0)} ms`;
  if (my === seq) post('/sensitivity', { ...design(), output: 'tsfc' }).then(renderSens).catch(() => {});
}

// ---------- results
function kpi(label, value, unit) { return el('div', { class: 'kpi' }, el('span', {}, label), el('b', {}, value), el('i', {}, unit)); }

function renderResults(c, g, err) {
  $('#kpis').replaceChildren(
    kpi('Net thrust', fmt(c.thrust / 1000, 1), 'kN'),
    kpi('TSFC', fmt(c.tsfc_mg, 2), 'mg/N·s'),
    kpi('Specific thrust', fmt(c.specific_thrust, 0), 'N·s/kg'),
    kpi('Bypass ratio', fmt(c.bpr, 2) + (state.arch.streams === 3 ? ' + ' + fmt(c.bpr3, 2) : ''), ''),
    kpi('Air flow', fmt(c.mdot, 1), 'kg/s'),
    kpi('Fan diameter', fmt(c.fan_diameter, 3), 'm'),
    kpi('Thermal eff.', fmt(c.eta_thermal * 100, 1), '%'),
    ...(g ? [kpi('Length', fmt(g.summary.length, 2), 'm')] : []),
  );
  const w = g ? g.warnings : (c.warnings || []);
  $('#warnings').replaceChildren(
    ...(err ? [el('div', { class: 'err' }, err)] : []),
    ...(w.length ? w.map(t => el('div', { class: 'warn' }, t)) : err ? [] : [el('div', { class: 'ok' }, 'Cycle closes with no warnings.')]));
  const st = [['0', 'tt0', 'pt0'], ['2', 'tt2', 'pt2'], ...(state.arch.streams === 3 ? [['12', 'tt12', 'pt12']] : []),
    ['13', 'tt13', 'pt13'], ['3', 'tt3', 'pt3'], ['4', 'tt4', 'pt4'], ['45', 'tt45', 'pt45'], ['5', 'tt5', 'pt5'],
    ...(c.tt6a != null ? [['6A', 'tt6a', 'pt6a'], ['7', 'tt7', 'pt7']] : []), ['9', 'tt9', 'pt9']];
  $('#stations').replaceChildren(
    el('tr', {}, el('th', {}, 'Station'), el('th', {}, 'Tt [K]'), el('th', {}, 'Pt [kPa]')),
    ...st.map(([n, t, p]) => el('tr', {}, el('td', {}, n), el('td', {}, fmt(c[t], 0)), el('td', {}, fmt(c[p] / 1000, 1)))));
  const m = $('#machinery');
  if (!g) { m.replaceChildren(); return; }
  renderAngles();
  const s = g.summary;
  m.replaceChildren(
    el('tr', {}, el('th', {}, ''), el('th', {}, 'Stages'), el('th', {}, 'ψ mean'), el('th', {}, 'rpm')),
    ...[['Fan', 'fan', s.n_fan, s.rpm_lp], ['HPC', 'hpc', s.n_hpc, s.rpm_hp], ['HPT', 'hpt', s.n_hpt, s.rpm_hp], ['LPT', 'lpt', s.n_lpt, s.rpm_lp]]
      .map(([n, k, cnt, rpm]) => {
        const ps = g.stages.filter(x => x.component === k).map(x => x.psi);
        return el('tr', {}, el('td', {}, n), el('td', {}, cnt), el('td', {}, fmt(ps.reduce((a, b) => a + b, 0) / ps.length, 2)), el('td', {}, fmt(rpm, 0)));
      }),
    el('tr', {}, el('td', {}, 'Blades'), el('td', { colspan: 3 }, `${s.blades} in ${s.blade_rows} rows`)),
    el('tr', {}, el('td', {}, 'Blisks'), el('td', { colspan: 3 }, s.blisk_stages.length ? s.blisk_stages.join(', ') : 'none')),
    el('tr', {}, el('td', {}, 'Tip speed fan / HPC'), el('td', { colspan: 3 }, `${fmt(s.tip_speeds.fan, 0)} / ${fmt(s.tip_speeds.hpc, 0)} m/s`)),
    el('tr', {}, el('td', {}, 'Max diameter'), el('td', { colspan: 3 }, fmt(s.max_diameter, 3) + ' m')),
    el('tr', {}, el('td', {}, 'Throat / exit area'), el('td', { colspan: 3 }, `${fmt(s.nozzle_throat_area, 3)} / ${fmt(s.nozzle_exit_area, 3)} m²`)));
}

function renderAngles() {
  const g = state.data, pick = $('#row-pick');
  if (!g) return;
  const names = g.rows.map(r => r.name);
  const cur = names.includes(state.row) ? state.row : names[0];
  state.row = cur;
  pick.replaceChildren(...names.map(n => el('option', { value: n, selected: n === cur ? '' : false }, n.replace(/_/g, ' '))));
  const r = g.rows.find(q => q.name === cur), sp = r.span, rotor = r.kind === 'rotor';
  $('#angles').replaceChildren(
    el('tr', {}, el('th', {}, 'Span'), el('th', {}, 'r [mm]'), el('th', {}, rotor ? 'β1 [°]' : 'α in [°]'), el('th', {}, rotor ? 'β2 [°]' : 'α out [°]'), el('th', {}, 'Camber')),
    ...sp.r.map((rr, i) => el('tr', {}, el('td', {}, ['Hub', '25%', 'Mean', '75%', 'Tip'][i]), el('td', {}, fmt(rr * 1000, 1)),
      el('td', {}, fmt(sp.inlet[i], 1)), el('td', {}, fmt(sp.outlet[i], 1)), el('td', {}, fmt(sp.camber[i], 1)))));
}

function renderSens(r) {
  const items = Object.entries(r.sensitivities).filter(([, v]) => v.elasticity != null);
  const max = Math.max(...items.map(([, v]) => Math.abs(v.elasticity)), 1e-9);
  $('#sens').replaceChildren(...items.map(([k, v]) => {
    const w = Math.abs(v.elasticity) / max * 50;
    const bar = el('i');
    bar.style.cssText = `width:${w}%;left:${v.elasticity < 0 ? 50 - w : 50}%;background:${v.elasticity < 0 ? 'var(--good)' : 'var(--warn)'}`;
    return el('div', { class: 'bar' }, el('span', {}, state.meta.params[k]?.label.replace(' polytropic', '') || k), el('div', {}, bar), el('em', {}, fmt(v.elasticity, 3)));
  }));
}

// ---------- wizard
function field(name) {
  const m = state.meta.params[name];
  const val = state.params[name] ?? state.meta.defaults[name];
  const num = el('input', { type: 'number', min: m.min, max: m.max, step: m.step, value: val });
  const rng = el('input', { type: 'range', min: m.min, max: m.max, step: m.step, value: val });
  const set = (v, other) => {
    v = Math.min(m.max, Math.max(m.min, parseFloat(v)));
    if (!isFinite(v)) return;
    state.params[name] = v; other.value = v; state.cad = null; schedule();
  };
  rng.addEventListener('input', () => set(rng.value, num));
  num.addEventListener('change', () => { set(num.value, rng); num.value = state.params[name]; });
  return el('div', { class: 'field' }, el('label', {}, m.label, el('span', {}, m.unit)), el('div', { class: 'row' }, rng, num));
}
const fields = group => Object.entries(state.meta.params).filter(([, m]) => m.group === group).map(([k]) => field(k));
const check = (label, on, fn) => el('label', { class: 'opt' }, el('input', { type: 'checkbox', checked: on ? '' : false, onchange: e => fn(e.target.checked) }), label);
const select = (opts, cur, fn) => el('select', { onchange: e => fn(e.target.value) }, opts.map(([v, t]) => el('option', { value: v, selected: v === cur ? '' : false }, t)));

function cycleVars() {
  const a = state.arch;
  return ['opr', 'fpr', 'tt4', ...(!a.mixed || a.bpr_input ? ['bpr'] : []), ...(a.streams === 3 ? ['fpr3', 'bpr3'] : []),
    ...(a.bpr_input && a.streams === 3 ? ['vabi'] : []), ...(a.afterburner ? ['tt7'] : [])];
}

const VIEWS = [
  () => [el('h2', {}, 'Choose the engine architecture'),
    el('p', { class: 'hint' }, 'Each starting point loads a consistent set of cycle values that you can change in the next steps.'),
    el('div', { class: 'cards' }, Object.entries(state.meta.use_cases).map(([k, p]) =>
      el('div', { class: 'card' + (k === state.preset ? ' on' : ''), onclick: () => { loadPreset(k); render(); schedule(); } },
        el('b', {}, p.label), el('small', {}, `${p.spec.architecture.replace('3STREAM_ADAPTIVE', '3-stream adaptive')} · ${p.note}`)))),
    el('details', {}, el('summary', {}, 'Generic starting points (bypass ratio solved from the mixer balance)'),
      el('div', { class: 'cards' }, Object.entries(state.meta.presets).map(([k, p]) =>
        el('div', { class: 'card' + (k === state.preset ? ' on' : ''), onclick: () => { loadPreset(k); render(); schedule(); } },
          el('b', {}, p.label), el('small', {}, `${p.arch.streams} streams · ${p.arch.mixed ? 'mixed exhaust' : 'separate exhausts'}`))))),
    el('h3', {}, 'Options'),
    state.arch.mixed ? check('Afterburner', state.arch.afterburner, v => { state.arch.afterburner = v; if (v) state.params.tt7 ??= 2100; render(); schedule(); }) : '',
    el('div', { class: 'field' }, el('label', {}, 'Nozzle'), select([['cd', 'Convergent-divergent, fully expanded'], ['conv', 'Convergent'], ...(state.arch.streams === 3 ? [['ejector', 'Three-stream ejector']] : [])], state.arch.nozzle, v => { state.arch.nozzle = v; state.cad = null; schedule(); }))],
  () => [el('h2', {}, 'Design point and size'),
    el('p', { class: 'hint' }, 'The cycle is solved at this flight condition. Size the engine by air flow or by the thrust it must deliver there.'),
    ...fields('flight'),
    el('div', { class: 'field' }, el('label', {}, 'Size by'), select([['mdot', 'Inlet air mass flow'], ['thrust', 'Required net thrust']], state.arch.sizing, v => { state.arch.sizing = v; render(); schedule(); })),
    field(state.arch.sizing === 'thrust' ? 'thrust_req' : 'mdot')],
  () => [el('h2', {}, 'Cycle parameters'),
    el('p', { class: 'hint' }, state.arch.bpr_input ? 'Bypass ratio is an input here. The mixer has to balance: the warnings tell you when the core and bypass pressures do not match.'
      : state.arch.mixed ? 'With a mixed exhaust the inner bypass ratio follows from the pressure balance at the mixer, so it is a result.' : 'Move a slider and the cycle, flowpath and 3D preview update.'),
    state.arch.streams === 3 ? el('div', { class: 'field' }, el('label', {}, 'Operating mode'),
      select([['cruise', 'High-efficiency cruise (third stream open)'], ['dash', 'High-thrust dash (third stream throttled)']],
        (state.params.third_stream_open ?? 1) < 1 ? 'dash' : 'cruise',
        v => { state.params.third_stream_open = v === 'dash' ? state.dashFraction : 1; state.cad = null; schedule(); })) : '',
    ...cycleVars().map(field),
    el('h3', {}, 'Sweep'),
    select(cycleVars().map(k => [k, 'TSFC and specific thrust against ' + state.meta.params[k].label.toLowerCase()]), state.sweepVar, v => { state.sweepVar = v; drawSweep(); }),
    el('canvas', { class: 'plot', id: 'sweep' }),
    el('details', {}, el('summary', {}, 'Mixer'), ...(state.arch.mixed ? fields('cycle_mix') : [el('p', { class: 'hint' }, 'No mixer in this architecture.')])),
    el('details', {}, el('summary', {}, 'Component efficiencies and losses'), ...fields('adv'))],
  () => {
    const o = state.opt;
    for (const k of cycleVars()) o.vars[k] ??= k !== 'tt7' && k !== 'vabi';
    // default: do not let the search trade away more than 10% of specific thrust
    if (o.minFs === null) o.minFs = state.data ? Math.round(state.data.cycle.specific_thrust * 0.9) : '';
    const num = (key, ph) => el('input', { type: 'number', value: o[key], placeholder: ph, onchange: e => { o[key] = e.target.value; } });
    return [el('h2', {}, 'Optimise the cycle'),
      el('p', { class: 'hint' }, 'Gradients come from automatic differentiation of the cycle, so the search converges in a few iterations.'),
      el('div', { class: 'field' }, el('label', {}, 'Objective'), select(Object.entries(state.meta.objectives).map(([k, s]) => [k, `${s === 'min' ? 'Minimise' : 'Maximise'} ${k.replace(/_/g, ' ')}`]), o.objective, v => { o.objective = v; })),
      el('div', { class: 'field' }, el('label', {}, 'Method'), select([['SLSQP', 'SLSQP (constraints handled directly)'], ['L-BFGS-B', 'L-BFGS-B (constraints as penalties)']], o.method, v => { o.method = v; })),
      el('h3', {}, 'Free variables'),
      ...cycleVars().map(k => check(`${state.meta.params[k].label} (${state.meta.bounds[k].join(' to ')})`, o.vars[k], v => { o.vars[k] = v; })),
      el('h3', {}, 'Limits'),
      el('label', { class: 'opt' }, 'Specific thrust at least [N·s/kg]', num('minFs', 'none')),
      el('label', { class: 'opt' }, 'Compressor exit Tt3 at most [K]', num('maxTt3', 'none')),
      el('label', { class: 'opt' }, 'Fan diameter at most [m]', num('maxD', 'none')),
      el('button', { class: 'primary', id: 'run-opt', onclick: runOpt }, 'Run optimisation'),
      el('div', { id: 'opt-out' }, state.optResult ? optTable(state.optResult) : ''),
      el('h3', {}, 'Auto-balance'),
      el('p', { class: 'hint' }, 'Adjusts fan pressure ratio, FPR3, VABI, hub/tip ratio and stage work splits (adding stages if needed) until every compressor stage has ψ ≤ 0.42 and the mixer balances, then minimises the chosen quantity at the same thrust. Uses the method selected above.'),
      el('div', { class: 'row2' },
        el('button', { class: 'primary bal', onclick: () => runBalance('tsfc') }, 'Balance for TSFC'),
        el('button', { class: 'bal', onclick: () => runBalance('frontal_area') }, 'Balance for frontal area')),
      el('div', { id: 'bal-out' }, state.balResult ? balTable(state.balResult) : '')];
  },
  () => [el('h2', {}, 'Build and export the CAD model'),
    el('p', { class: 'hint' }, 'The server builds closed B-Rep solids with OpenCascade, checks each one, and writes a STEP assembly with named parts.'),
    el('h3', {}, 'Stages and blisks'),
    el('p', { class: 'hint' }, 'Leave a count empty to size it automatically. Click a stage to make it a one-piece blisk.'),
    ...hardware(),
    field('htr_fan'),
    el('div', { class: 'field' }, el('label', {}, 'Blade rows'), select([['all', 'All rows'], ['faces', 'Front fan and last turbine stage only'], ['none', 'None (cases and centrebody)']], state.blades, v => { state.blades = v; state.cad = null; })),
    state.options.blisks.length ? el('p', { class: 'hint' }, `Blisks (${state.options.blisks.join(', ')}) are fused into single solids with root fillets; a full build takes 3 to 4 minutes.`) : '',
    el('div', { class: 'field' }, el('label', {}, 'Aerofoil sections'), select([['naca', 'NACA thickness on arc camber'], ['dca', 'Double circular arc']], state.airfoil, v => { state.airfoil = v; state.cad = null; })),
    el('div', { class: 'field' }, el('label', {}, 'Blisk root fillets'), select([['on', 'On (adds about a minute per engine)'], ['off', 'Off']], state.fillets ? 'on' : 'off', v => { state.fillets = v === 'on'; state.cad = null; })),
    el('button', { class: 'primary', id: 'run-cad', onclick: runCad }, 'Build B-Rep model'),
    el('div', { id: 'cad-out' }, state.cad ? cadReport(state.cad) : '')],
];

function hardware() {
  const s = state.data?.summary, o = state.options, three = state.arch.streams === 3;
  const rows = [...(three ? [['adaptive', 'adaptive_fan_stages', 'Adaptive fan', s?.n_fan_front]] : []),
    ['fan', 'fan_stages', 'Fan', three ? s?.n_fan_rear : s?.n_fan], ['hpc', 'hpc_stages', 'HPC', s?.n_hpc],
    ['hpt', 'hpt_stages', 'HPT', s?.n_hpt], ['lpt', 'lpt_stages', 'LPT', s?.n_lpt]];
  return rows.map(([comp, key, label, n]) => el('div', { class: 'hw' },
    el('span', {}, label),
    el('input', { type: 'number', min: 1, max: 20, placeholder: n ?? 'auto', value: o[key] ?? '',
      onchange: e => {
        o[key] = e.target.value === '' ? null : parseInt(e.target.value);
        o.work_split = null;        // a split belongs to the stage count it was balanced for
        const lim = o[key] ?? 99;
        o.blisks = o.blisks.filter(b => !b.startsWith(comp + '_') || +b.split('_')[1] <= lim);
        state.cad = null; refresh().then(render);
      } }),
    el('div', { class: 'chips' }, Array.from({ length: n || 0 }, (_, i) => {
      const name = `${comp}_${i + 1}`, on = o.blisks.includes(name);
      return el('button', { class: on ? 'on' : '', title: on ? 'Blisk' : 'Separate blades', onclick: () => {
        o.blisks = on ? o.blisks.filter(b => b !== name) : [...o.blisks, name];
        state.cad = null; refresh().then(render);
      } }, i + 1);
    }))));
}

function render() {
  $('#steps').replaceChildren(...STEPS.map((s, i) => el('button', { class: i === state.step ? 'on' : '', onclick: () => { state.step = i; render(); } }, el('b', {}, i + 1), s)));
  $('#step-body').replaceChildren(...VIEWS[state.step]().flat().filter(Boolean));
  $('#back').disabled = state.step === 0;
  $('#next').style.visibility = state.step === STEPS.length - 1 ? 'hidden' : 'visible';
  if (state.step === 2) drawSweep();
}

async function drawSweep() {
  const cv = $('#sweep');
  if (!cv) return;
  const k = state.sweepVar = cycleVars().includes(state.sweepVar) ? state.sweepVar : 'opr';
  const [lo, hi] = state.meta.bounds[k];
  let r;
  try { r = await post('/sweep', { ...design(), variable: k, lower: lo, upper: hi, n: 61, outputs: ['tsfc_mg', 'specific_thrust'] }); } catch { return; }
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const c = cv.getContext('2d'); c.scale(dpr, dpr); c.clearRect(0, 0, W, H);
  const pad = 8, X = x => pad + (x - lo) / (hi - lo) * (W - 2 * pad);
  const line = (ys, color) => {
    const ok = ys.filter(v => v != null && v > 0), a = Math.min(...ok), b = Math.max(...ok);
    c.strokeStyle = color; c.lineWidth = 1.6; c.beginPath();
    let pen = false;
    ys.forEach((v, i) => {
      if (v == null || v <= 0) { pen = false; return; }
      const y = H - 18 - (v - a) / (b - a || 1) * (H - 36);
      pen ? c.lineTo(X(r.x[i]), y) : c.moveTo(X(r.x[i]), y); pen = true;
    });
    c.stroke();
    return `${fmt(a, 1)} to ${fmt(b, 1)}`;
  };
  const t1 = line(r.outputs.tsfc_mg, '#4da3ff'), t2 = line(r.outputs.specific_thrust, '#ffb454');
  const cur = state.params[k] ?? state.meta.defaults[k];
  c.strokeStyle = '#8a96a6'; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(cur), 0); c.lineTo(X(cur), H); c.stroke(); c.setLineDash([]);
  c.font = '11px system-ui'; c.fillStyle = '#4da3ff'; c.fillText(`TSFC ${t1} mg/N·s`, pad, 12);
  c.fillStyle = '#ffb454'; c.fillText(`Specific thrust ${t2}`, pad, H - 5);
}

function optTable(r) {
  const rows = [['TSFC [mg/N·s]', 'tsfc_mg', 2], ['Specific thrust', 'specific_thrust', 0], ['Thrust [kN]', 'thrust', 1, 1e-3], ['Bypass ratio', 'bpr', 2], ['Tt3 [K]', 'tt3', 0], ['Fan diameter [m]', 'fan_diameter', 3]];
  return el('div', {},
    el('div', { class: r.success ? 'ok' : 'warn' }, `${r.method}: ${r.success ? 'converged' : r.message} in ${r.iterations} iterations, ${r.evaluations} evaluations, ${fmt(r.seconds, 2)} s.` + (r.at_bound.length ? ` At a bound: ${r.at_bound.join(', ')}.` : '')),
    el('table', {}, el('tr', {}, el('th', {}, ''), el('th', {}, 'Before'), el('th', {}, 'After')),
      ...Object.entries(r.variables).map(([k, v]) => el('tr', {}, el('td', {}, state.meta.params[k].label), el('td', {}, fmt(r.start_params[k], 2)), el('td', {}, fmt(v, 2)))),
      ...rows.map(([n, k, d, s = 1]) => el('tr', {}, el('td', {}, n), el('td', {}, fmt(r.start[k] * s, d)), el('td', {}, fmt(r.result[k] * s, d))))),
    el('p', {}, el('button', { class: 'primary', onclick: () => { Object.assign(state.params, r.variables); state.cad = null; schedule(); state.step = 2; render(); } }, 'Apply optimised values')));
}

function balTable(r) {
  const b = r.before, a = r.after, mx = o => Math.max(...Object.values(o.psi_max));
  const lbl = k => state.meta.params[k]?.label || k;
  return el('div', {},
    el('div', { class: r.feasible ? 'ok' : 'warn' }, `${r.method}: ${r.feasible ? 'balanced' : 'could not remove every violation'} in ${r.iterations} iterations, ${r.evaluations} evaluations, ${fmt(r.seconds, 1)} s.`
      + (r.stage_changes.length ? ` Stages added: ${r.stage_changes.join(', ').replace(/_/g, ' ')}.` : '')),
    ...(r.violations_before.length ? [el('div', { class: 'warn' }, 'Before: ' + r.violations_before.join('; '))] : []),
    ...(r.violations_after.length ? [el('div', { class: 'err' }, 'Still violated: ' + r.violations_after.join('; '))] : []),
    el('table', {}, el('tr', {}, el('th', {}, ''), el('th', {}, 'Before'), el('th', {}, 'After')),
      ...Object.entries(r.changes).map(([k, v]) => el('tr', {}, el('td', {}, lbl(k)), el('td', {}, fmt(v.before, 3)), el('td', {}, fmt(v.after, 3)))),
      el('tr', {}, el('td', {}, 'TSFC [mg/N·s]'), el('td', {}, fmt(b.tsfc_mg, 2)), el('td', {}, fmt(a.tsfc_mg, 2))),
      el('tr', {}, el('td', {}, 'Frontal area [m²]'), el('td', {}, fmt(b.frontal_area, 3)), el('td', {}, fmt(a.frontal_area, 3))),
      el('tr', {}, el('td', {}, 'Highest ψ'), el('td', {}, fmt(mx(b), 3)), el('td', {}, fmt(mx(a), 3))),
      ...(a.m6 != null ? [el('tr', {}, el('td', {}, 'Mixer core Mach'), el('td', {}, fmt(b.m6, 2)), el('td', {}, fmt(a.m6, 2)))] : [])),
    el('p', {}, el('button', { class: 'primary', onclick: () => {
      Object.assign(state.params, r.variables);
      state.options = { ...state.options, ...Object.fromEntries(Object.entries(r.options).filter(([k]) => k.endsWith('_stages') || k === 'work_split')) };
      state.cad = null; state.balResult = null; refresh().then(render);
    } }, 'Apply balanced design')));
}

async function runBalance(objective) {
  const btns = document.querySelectorAll('.bal');
  btns.forEach(b => { b.disabled = true; });
  $('#bal-out').replaceChildren(el('p', { class: 'hint' }, 'Balancing. This takes 10 to 30 s.'));
  try {
    const r = await post('/balance', { ...design(), objective, method: state.opt.method });
    state.balResult = r;
    $('#bal-out').replaceChildren(balTable(r));
  } catch (e) { $('#bal-out').replaceChildren(el('div', { class: 'err' }, e.message)); }
  btns.forEach(b => { b.disabled = false; });
}

async function runOpt() {
  const o = state.opt, btn = $('#run-opt');
  btn.disabled = true; btn.textContent = 'Optimising';
  const cons = [];
  if (o.minFs !== '' && o.minFs !== null) cons.push({ key: 'specific_thrust', lower: +o.minFs });
  if (o.maxTt3 !== '') cons.push({ key: 'tt3', upper: +o.maxTt3 });
  if (o.maxD !== '') cons.push({ key: 'fan_diameter', upper: +o.maxD });
  try {
    const vars = cycleVars().filter(k => o.vars[k]);
    if (!vars.length) throw new Error('Select at least one free variable.');
    const r = await post('/optimize', { ...design(), variables: vars, objective: o.objective, method: o.method, constraints: cons });
    r.start_params = { ...state.meta.defaults, ...state.params };
    state.optResult = r;
    $('#opt-out').replaceChildren(optTable(r));
  } catch (e) { $('#opt-out').replaceChildren(el('div', { class: 'err' }, e.message)); }
  btn.disabled = false; btn.textContent = 'Run optimisation';
}

function cadReport(r) {
  const bad = r.parts.filter(p => !p.watertight);
  const names = { 'engine.step': 'STEP assembly with named parts', 'engine_cem.step': 'Labelled multi-body STEP for CEM (radar-facing rows)', 'engine_intake.step': 'Labelled STEP, intake cavity only', 'engine_nozzle.step': 'Labelled STEP, nozzle cavity only', 'engine_stl_parts.zip': 'One STL per part (meshed on request)', 'engine.manifest.json': 'Part manifest: materials, spools, counts', 'engine.glb': 'GLB for web viewing', 'engine.stl': 'STL (meshed on request, may take a minute)', 'report.json': 'Design report: cycle, sizing, checks' };
  return el('div', {},
    el('div', { class: bad.length ? 'err' : 'ok' }, bad.length ? `Not watertight: ${bad.map(p => p.name).join(', ')}` : `${r.parts.length} parts, ${r.solids} solids. Every solid is closed and valid.`),
    el('div', { class: 'links' }, Object.entries(r.files).map(([n, u]) => el('a', { href: u, download: n }, names[n] || n))));
}

async function runCad() {
  const btn = $('#run-cad');
  btn.disabled = true; btn.textContent = 'Building';
  try {
    const r = await post('/cad', { ...design(), blades: state.blades, airfoil: state.airfoil, fillets: state.fillets });
    state.cad = r;
    $('#cad-out').replaceChildren(cadReport(r));
    await viewer.setBrep(r.files['engine.glb']);
    $('#view-mode').textContent = 'B-Rep model';
  } catch (e) { $('#cad-out').replaceChildren(el('div', { class: 'err' }, e.message)); }
  btn.disabled = false; btn.textContent = 'Build B-Rep model';
}

$('#back').onclick = () => { state.step = Math.max(0, state.step - 1); render(); };
$('#next').onclick = () => { state.step = Math.min(STEPS.length - 1, state.step + 1); render(); };
$('#cut').onchange = e => viewer.setCut(e.target.checked);
$('#blades').onchange = e => viewer.setBlades(e.target.checked);
$('#fit').onclick = () => viewer.fit();
$('#row-pick').onchange = e => { state.row = e.target.value; renderAngles(); };

state.meta = await (await fetch(API + '/meta')).json();
loadPreset(state.preset);
render();
refresh();
window.__state = state;
