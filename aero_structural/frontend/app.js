import * as THREE from 'three';
import { OrbitControls } from 'three';

const API = '/api/aero';
const $ = (id) => document.getElementById(id);
const state = { geom: null, cfdJob: null, stressJob: null, surfaces: {}, active: null, env: null, residuals: [] };

// ---------------------------------------------------------------- helpers
async function api(path, opts = {}) {
  if (opts.json) { opts.method = opts.method || 'POST'; opts.headers = { 'Content-Type': 'application/json' }; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}
const dec = (b64, T) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(2) : v.toFixed(d);
const num = (id) => { const v = $(id).value.trim(); return v === '' ? null : Number(v); };
function setStatus(text, frac = null, cls = '') { $('status-text').textContent = text; $('status-text').className = cls; if (frac !== null) $('bar').firstElementChild.style.width = `${Math.round(100 * frac)}%`; }
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function table(rows, head) {
  const t = el('table');
  if (head) { const tr = el('tr'); head.forEach((h, i) => tr.append(el('th', h, i ? 'num' : ''))); t.append(tr); }
  rows.forEach((r) => { const tr = el('tr'); r.forEach((c, i) => tr.append(el('td', String(c), i ? 'num' : ''))); t.append(tr); });
  return t;
}

// ---------------------------------------------------------------- colour ramps (mirror export.py)
const RAMP = [[48, 18, 59], [70, 107, 227], [40, 187, 236], [50, 242, 152], [164, 252, 60], [238, 207, 58], [251, 128, 34], [210, 49, 5], [122, 4, 3]];
const DIV = [[33, 60, 170], [110, 160, 230], [245, 245, 245], [235, 140, 110], [170, 25, 35]];
const PATCH = [[110, 150, 200], [230, 160, 80], [120, 200, 140], [215, 110, 130], [160, 140, 220], [200, 200, 110], [110, 200, 210]];
const FIELDS = {
  cp: ['Pressure coefficient', '', true], mach: ['Isentropic surface Mach', '', false], wall_shear: ['Wall shear stress', 'Pa', false],
  cf: ['Skin-friction coefficient', '', false], cf_x: ['Streamwise skin friction (negative = reversed flow)', '', true],
  y_plus: ['Wall y+', '', false], von_mises: ['von Mises stress', 'MPa', false], safety_factor: ['Safety factor (yield / von Mises, capped at 10)', '', false], membrane: ['Membrane von Mises', 'MPa', false],
  displacement: ['Displacement', 'mm', false],
};
function ramp(t, table) { const x = Math.min(Math.max(t, 0), 1) * (table.length - 1), i = Math.min(Math.floor(x), table.length - 2), f = x - i; return [0, 1, 2].map((k) => (table[i][k] * (1 - f) + table[i + 1][k] * f) / 255); }
function range(values, diverging) {
  const s = Float32Array.from(values).filter(Number.isFinite).sort();
  if (!s.length) return [0, 1];
  let lo = s[Math.floor(0.005 * (s.length - 1))], hi = s[Math.ceil(0.995 * (s.length - 1))];
  if (diverging) { const m = Math.max(Math.abs(lo), Math.abs(hi), 1e-12); return [-m, m]; }
  if (hi <= lo) hi = lo + 1e-12;
  return [lo, hi];
}

// ---------------------------------------------------------------- viewport
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.domElement.classList.add('gl');
renderer.setPixelRatio(window.devicePixelRatio);
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1318);
const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 1000);
camera.up.set(0, 0, 1);
camera.position.set(-3, -4, 2);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(-2, -3, 5); scene.add(sun);
let mesh = null;
function resize() { const w = view.clientWidth, h = view.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(view);
(function loop() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();

function frame(points) {
  const box = new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(points, 3));
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
  controls.target.copy(c);
  camera.position.set(c.x - 1.6 * r, c.y - 2.0 * r, c.z + 1.1 * r);
  camera.near = r / 200; camera.far = r * 200; camera.updateProjectionMatrix();
}

// surface = {points, triangles, fields: {name: per-triangle Float32Array}, displacement?, patch?, patchNames?}
function show(surface, field, reframe = false) {
  state.active = { surface, field };
  const { points, triangles } = surface;
  const nt = triangles.length / 3;
  const pos = new Float32Array(nt * 9), col = new Float32Array(nt * 9);
  const scale = surface.displacement ? Number($('deform').value) * (surface.deformUnit || 0) : 0;
  let values = null, lo = 0, hi = 1, table = RAMP;
  if (field !== 'patches') {
    values = surface.fields[field];
    [lo, hi] = range(values, FIELDS[field][2]);
    table = FIELDS[field][2] ? DIV : RAMP;
  }
  for (let t = 0; t < nt; t++) {
    const c = values ? ramp((values[t] - lo) / (hi - lo), table) : (surface.patch ? PATCH[surface.patch[t] % PATCH.length].map((v) => v / 255) : [0.6, 0.68, 0.78]);
    for (let k = 0; k < 3; k++) {
      const v = triangles[3 * t + k];
      for (let d = 0; d < 3; d++) {
        pos[9 * t + 3 * k + d] = points[3 * v + d] + (scale ? scale * surface.displacement[3 * v + d] : 0);
        col[9 * t + 3 * k + d] = c[d];
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.computeVertexNormals();
  if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
  mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.75, metalness: 0.05, flatShading: !values }));
  scene.add(mesh);
  if (reframe) frame(points);
  legend(field, lo, hi, table, surface);
  $('deform-wrap').hidden = !surface.displacement;
}
function legend(field, lo, hi, table, surface) {
  const box = $('legend');
  box.hidden = false;
  const ticks = $('legend-ticks'); ticks.replaceChildren();
  const cv = $('legend-bar'), ctx = cv.getContext('2d');
  if (field === 'patches') {
    cv.hidden = true;
    $('legend-title').textContent = 'Patches';
    (surface.patchNames || ['airframe']).forEach((n, i) => { const d = el('div', n); d.style.borderLeft = `10px solid rgb(${PATCH[i % PATCH.length].join(',')})`; d.style.paddingLeft = '6px'; d.style.marginBottom = '3px'; ticks.append(d); });
    return;
  }
  cv.hidden = false;
  $('legend-title').textContent = FIELDS[field][0] + (FIELDS[field][1] ? `, ${FIELDS[field][1]}` : '');
  for (let y = 0; y < cv.height; y++) { const c = ramp(1 - y / (cv.height - 1), table); ctx.fillStyle = `rgb(${c.map((v) => Math.round(255 * v)).join(',')})`; ctx.fillRect(0, y, cv.width, 1); }
  for (let i = 0; i <= 4; i++) ticks.append(el('span', fmt(hi - (i / 4) * (hi - lo), Math.abs(hi - lo) < 0.5 ? 4 : 2)));
}
function setFields() {
  const sel = $('field'), keep = sel.value;
  sel.replaceChildren();
  const add = (v, text) => { const o = el('option', text); o.value = v; sel.append(o); };
  if (state.surfaces.geom) add('geom:patches', 'Geometry patches');
  for (const key of ['cfd', 'stress', 'internal']) if (state.surfaces[key]) Object.keys(state.surfaces[key].fields).forEach((f) => add(`${key}:${f}`, (key === 'internal' ? 'Ribs and spars: ' : '') + FIELDS[f][0]));
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}
function pick(value, reframe = false) { $('field').value = value; const [k, f] = value.split(':'); show(state.surfaces[k], f, reframe); }
$('field').addEventListener('change', () => pick($('field').value));
$('deform').addEventListener('input', () => { $('deform-val').textContent = $('deform').value; if (state.active) show(state.active.surface, state.active.field); });

// ---------------------------------------------------------------- geometry
function geomInfo(g) {
  const box = $('geom-info'); box.replaceChildren();
  box.append(table([
    ['Length x span x height', `${fmt(g.length)} x ${fmt(g.span)} x ${fmt(g.height)} m`],
    ['Wetted / frontal area', `${fmt(g.wetted_area)} / ${fmt(g.frontal_area, 4)} m²`],
    ['Watertight', g.closed ? 'yes' : 'no'], ['CAD faces', g.has_cad ? g.cad_faces : 'mesh only (no stress)'],
    ['Patches', g.patches.map((p) => p.name + (p.type !== 'wall' ? ` (${p.type})` : '')).join(', ')],
  ]));
  if (!g.closed) box.append(el('p', 'The surface is not watertight; snappyHexMesh may leak into the body.', 'warn'));
  const links = el('p', '', 'links'); const a = el('a', 'Download tagged STL patches'); a.href = `${API}/geometry/${g.id}/patches.zip`; links.append(a); box.append(links);
}
async function loadGeometry(promise) {
  try {
    setStatus('Reading geometry…', 0);
    const g = await promise;
    state.geom = g; state.cfdJob = null; state.stressJob = null; state.surfaces = {};
    const m = await api(`/geometry/${g.id}/mesh`);
    state.surfaces.geom = { points: dec(m.points, Float32Array), triangles: dec(m.triangles, Uint32Array), fields: {}, patch: dec(m.patch, Uint32Array), patchNames: m.patch_names };
    geomInfo(g); setFields(); pick('geom:patches', true);
    { const wb = $('wingbox'); wb.replaceChildren(); const none = el('option', 'None (skin only)'); none.value = ''; wb.append(none); g.patches.filter((p) => p.type === 'wall').forEach((p) => wb.append(el('option', p.name))); }
    $('stress').disabled = true; $('aero').replaceChildren(); $('struct').replaceChildren(); $('setup-info').replaceChildren();
    setStatus(`Loaded ${g.name}: ${g.triangles.toLocaleString()} triangles.`, 0);
  } catch (e) { setStatus(`Geometry failed: ${e.message}`, 0, 'bad'); }
}
$('upload').addEventListener('click', () => {
  const f = $('file').files[0];
  if (!f) { setStatus('Choose a STEP, IGES, BREP or STL file, or a zip of tagged STL patches.', null, 'bad'); return; }
  const fd = new FormData(); fd.append('file', f);
  if (f.name.toLowerCase().endsWith('.zip')) { loadGeometry(api('/geometry/patches', { method: 'POST', body: fd })); return; }
  fd.append('unit', $('unit').value); fd.append('forward', $('forward').value); fd.append('up', $('up').value);
  loadGeometry(api('/geometry', { method: 'POST', body: fd }));
});
$('sample-uav').addEventListener('click', () => loadGeometry(api('/geometry/sample/uav', { method: 'POST' })));
$('sample-body').addEventListener('click', () => loadGeometry(api('/geometry/sample/body', { method: 'POST' })));

// ---------------------------------------------------------------- set-up and run
function request() {
  return {
    geometry_id: state.geom.id, engine: $('solver').value,
    spec: {
      name: $('envelope').value || 'custom',
      flight: { mach: num('mach'), altitude: num('altitude') || 0, alpha: num('alpha') || 0, beta: num('beta') || 0 },
      reference: { S_ref: num('sref'), c_ref: num('cref'), b_ref: num('bref') },
      mesh: { preset: $('preset').value, domain: { symmetry: $('symmetry').checked }, boundary_layer: { y_plus_target: num('yplus') || 60 } },
      solver: { iterations: num('iterations'), n_procs: num('procs') || 1 },
    },
  };
}
$('envelope').addEventListener('change', () => {
  const p = state.presets && state.presets[$('envelope').value];
  if (!p) return;
  ['mach', 'altitude', 'alpha', 'beta'].forEach((k) => { $(k).value = p.flight[k]; });
  if (p.flight.beta !== 0) $('symmetry').checked = false;
});
$('preview').addEventListener('click', async () => {
  if (!state.geom) return setStatus('Load a geometry first.', null, 'bad');
  try {
    const s = await api('/setup', { json: request() });
    const box = $('setup-info'); box.replaceChildren();
    box.append(table([
      ['Regime', s.regime.replaceAll('_', ' ')], ['Solver', s.solver], ['Reynolds number', fmt(s.reynolds)], ['Dynamic pressure', `${fmt(s.condition.q, 0)} Pa`],
      ['Cells (estimate)', s.estimated_cells.toLocaleString()], ['Prism layers', s.layers.layers],
      ['Expected wall y+', fmt(s.layers.expected_y_plus, 0)], [s.solver === 'sonicFoam' ? 'Time steps (estimate)' : 'Iterations', s.iterations],
      ['Handbook Cd0', fmt(s.estimate.Cd0, 4)],
    ]));
    if (s.layers.expected_y_plus > 300) box.append(el('p', 'Expected y+ is above the wall-function range; choose a finer preset for friction drag.', 'warn'));
  } catch (e) { setStatus(`Preview failed: ${e.message}`, null, 'bad'); }
});

function plot() {
  const cv = $('plot'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height, pad = 34;
  ctx.clearRect(0, 0, W, H);
  const recs = state.residuals;
  ctx.fillStyle = '#8b98ab'; ctx.font = '11px system-ui';
  if (!recs.length) { ctx.fillText('Residuals appear here while the solver runs.', pad, H / 2); if ($('live')) $('live').textContent = ''; return; }
  const names = Object.keys(recs[recs.length - 1].residuals);
  if (!names.length) {   // analytical fallback: one record with coefficients, no residuals
    const r0 = recs[recs.length - 1];
    ctx.fillText('Analytical fallback solver: no iterations.', pad, H / 2);
    if ($('live')) $('live').textContent = r0.Cd === undefined ? '' : `CL ${r0.Cl.toFixed(4)}   CD ${r0.Cd.toFixed(4)}   Cm ${r0.Cm.toFixed(4)}`;
    return;
  }
  let lo = Infinity, hi = -Infinity;
  recs.forEach((r) => names.forEach((n) => { const v = r.residuals[n]; if (v > 0) { lo = Math.min(lo, Math.log10(v)); hi = Math.max(hi, Math.log10(v)); } }));
  lo = Math.floor(lo); hi = Math.ceil(hi); if (hi <= lo) hi = lo + 1;
  const x0 = recs[0].iter, x1 = Math.max(recs[recs.length - 1].iter, x0 + 1);
  const X = (i) => pad + (W - pad - 70) * (i - x0) / (x1 - x0), Y = (v) => 8 + (H - 30) * (hi - v) / (hi - lo);
  ctx.strokeStyle = '#263040'; ctx.lineWidth = 1;
  for (let e = lo; e <= hi; e++) { ctx.beginPath(); ctx.moveTo(pad, Y(e)); ctx.lineTo(W - 70, Y(e)); ctx.stroke(); ctx.fillText(`1e${e}`, 2, Y(e) + 4); }
  ctx.fillText(String(x0), pad, H - 6); ctx.fillText(String(x1), W - 100, H - 6);
  const colours = ['#4c9aff', '#f2b84b', '#57c785', '#ef6b6b', '#b48cff', '#5fd0d6', '#d0d06a'];
  names.forEach((n, k) => {
    ctx.strokeStyle = colours[k % colours.length]; ctx.beginPath();
    let started = false;
    recs.forEach((r) => { const v = r.residuals[n]; if (!(v > 0)) return; const x = X(r.iter), y = Y(Math.log10(v)); if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; } });
    ctx.stroke(); ctx.fillStyle = colours[k % colours.length]; ctx.fillText(n, W - 62, 16 + 14 * k);
  });
  const last = recs[recs.length - 1], live = $('live');
  if (live) live.textContent = last.Cd === undefined ? `iteration ${last.iter}`
    : `iteration ${last.iter}   CL ${last.Cl.toFixed(4)}   CD ${last.Cd.toFixed(4)}   Cm ${last.Cm.toFixed(4)}`;
}

function watch(jobId, onProgress) {
  return new Promise((resolve, reject) => {
    const es = new EventSource(`${API}/jobs/${jobId}/stream`);
    es.addEventListener('residual', (e) => { state.residuals.push(JSON.parse(e.data)); plot(); });
    es.addEventListener('progress', (e) => onProgress(JSON.parse(e.data)));
    es.addEventListener('end', async () => { es.close(); try { resolve(await api(`/jobs/${jobId}`)); } catch (err) { reject(err); } });
    es.onerror = () => { es.close(); poll(jobId, onProgress).then(resolve, reject); };
  });
}
async function poll(jobId, onProgress) {
  for (;;) {
    const j = await api(`/jobs/${jobId}`);
    onProgress(j);
    if (['done', 'error', 'cancelled'].includes(j.state)) return j;
    await new Promise((r) => setTimeout(r, 1000));
  }
}
async function surfaceOf(jobId, display = false, mesh = null) {
  const s = await api(`/jobs/${jobId}/surface${mesh ? `?mesh=${mesh}` : display ? '?mesh=display' : ''}`);
  const out = { points: dec(s.points, Float32Array), triangles: dec(s.triangles, Uint32Array), fields: {} };
  Object.entries(s.fields).forEach(([k, v]) => { out.fields[k] = dec(v, Float32Array); });
  if (s.displacement) out.displacement = dec(s.displacement, Float32Array);
  return out;
}
function exportLinks(jobId, fields, extra = []) {
  const p = el('p', '', 'links');
  [...fields.map((f) => [`${f}.glb`, `${API}/jobs/${jobId}/export/${f}.glb`]), ['fields.json', `${API}/jobs/${jobId}/export/fields.json`], ...(fields.some((f) => f.startsWith('display_')) ? [['display_fields.json', `${API}/jobs/${jobId}/export/display_fields.json`]] : []), ...extra]
    .forEach(([text, href]) => { const a = el('a', text); a.href = href; p.append(a); });
  return p;
}

function aeroPanel(res, jobId) {
  const a = res.aero, r = res.report, box = $('aero'); box.replaceChildren();
  box.append(table([
    ['Solver', a.solver + (a.fallback ? ' (fallback)' : '')],
    ['Lift, N / CL', `${fmt(r.lift, 1)} / ${fmt(r.CL, 5)}`], ['Drag, N / CD', `${fmt(r.drag, 2)} / ${fmt(r.CD, 5)}`],
    ['  pressure, N / CD,p', `${fmt(r.drag_pressure, 2)} / ${fmt(r.CD_pressure, 5)}`],
    ['  friction, N / CD,v', `${fmt(r.drag_viscous, 2)} / ${fmt(r.CD_viscous, 5)}`],
    ['L/D', r.L_over_D === null ? '–' : fmt(r.L_over_D, 2)],
    ['Cm pitch / roll / yaw', `${fmt(a.CmPitch, 4)} / ${fmt(a.CmRoll, 4)} / ${fmt(a.CmYaw, 4)}`],
    ['Max local Mach', r.mach_max === null ? '–' : fmt(r.mach_max, 3)],
    ['Converged', a.converged ? 'yes' : 'no'], ['Cells', (a.mesh.cells || 0).toLocaleString()],
    ['Wall y+ (mean)', a.yplus ? fmt(a.yplus.mean, 0) : '–'], ['Handbook Cd0', fmt(a.estimate.Cd0, 5)],
  ]));
  if (r.components.length) box.append(table(r.components.map((c) => [c.name, fmt(c.CD, 5), fmt(c.CD_pressure, 5), fmt(c.CD_viscous, 5), fmt(c.drag, 2), `${fmt(100 * c.drag_share, 1)} %`]), ['Component', 'CD', 'CD,p', 'CD,v', 'Drag, N', 'Share']));
  (r.notes || []).forEach((w) => box.append(el('p', w, 'warn')));
  (a.warnings || []).forEach((w) => box.append(el('p', w, 'warn')));
  box.append(exportLinks(jobId, res.fields, a.fallback ? [] : [['OpenFOAM case', `${API}/jobs/${jobId}/case.zip`]]));
}

$('run').addEventListener('click', async () => {
  if (!state.geom) return setStatus('Load a geometry first.', null, 'bad');
  try {
    $('run').disabled = true; $('cancel').hidden = false; state.residuals = []; plot();
    const { job_id: id } = await api('/run', { json: { ...request(), fsi: null } });
    state.cfdJob = id;
    const j = await watch(id, (p) => setStatus(`${p.stage || p.state}: ${p.message || ''}`, p.progress));
    if (j.state !== 'done') throw new Error(j.error || j.state);
    aeroPanel(j.result, id);
    state.surfaces.cfd = await surfaceOf(id, true); delete state.surfaces.stress; delete state.surfaces.internal;
    setFields(); pick('cfd:cp');
    $('stress').disabled = !state.geom.has_cad;
    setStatus(`Aerodynamics finished: Cd ${fmt(j.result.aero.Cd, 4)}, drag ${fmt(j.result.aero.drag, 1)} N.`, 1, 'ok');
  } catch (e) { setStatus(`Run failed: ${e.message.split('\n')[0]}`, null, 'bad'); }
  finally { $('run').disabled = false; $('cancel').hidden = true; }
});
$('cancel').addEventListener('click', () => { if (state.cfdJob) api(`/jobs/${state.cfdJob}/cancel`, { method: 'POST' }); });

$('stress').addEventListener('click', async () => {
  try {
    $('stress').disabled = true;
    const req = { cfd_job_id: state.cfdJob, material: $('material').value, thickness_mm: num('thickness'), load_factor: num('loadfactor') || 1.5, total_mass: num('mass'), backend: $('backend').value, mapping: $('mapping').value };
    if ($('material').value === 'custom') { req.material = 'AL7075-T6'; req.custom_material = { E: num('matE') * 1e9, nu: num('matNu'), yield_strength: num('matY') * 1e6, rho: num('matRho') }; }
    if ($('support').value === 'root') req.root_plane = { axis: 'y', value: 0 };
    if ($('wingbox').value) req.wing_box = { patch: $('wingbox').value, ribs: num('ribs') || 0, spars: $('spars').value.split(',').map(Number).filter((v) => v > 0 && v < 1), rib_thickness_mm: num('ribt'), spar_thickness_mm: num('spart') };
    const { job_id: id } = await api('/stress', { json: req });
    const j = await poll(id, (p) => setStatus(`${p.stage || p.state}: ${p.message || ''}`, p.state === 'done' ? 1 : 0.5));
    if (j.state !== 'done') throw new Error(j.error || j.state);
    const s = j.result.stress, box = $('struct'); box.replaceChildren();
    const sf = s.safety_factor;
    box.append(table([
      ['FE solver', `${s.backend}, ${s.elements.toLocaleString()} shell elements`],
      ['Peak von Mises (99.9 % area, worst group)', `${fmt(s.peak_von_mises / 1e6, 1)} MPa (${s.governing_group})`], ['Single-element peak', `${fmt(s.max_von_mises / 1e6, 1)} MPa`],
      ['Yield safety factor', fmt(sf, 2)], ['Max deflection', `${fmt(1e3 * s.max_displacement, 2)} mm`],
      ['Structural mass', `${fmt(s.structural_mass, 2)} kg`],
      ['Force conservation', `${fmt(100 * s.conservation.applied_error, 3)} % applied, ${fmt(100 * s.conservation.raw_error, 2)} % before correction`],
      ...Object.entries(s.tip_deflection).map(([k, t]) => [`Tip deflection ${k} (dx, dy, dz)`, `${fmt(1e3 * t.dx, 1)}, ${fmt(1e3 * t.dy, 1)}, ${fmt(1e3 * t.dz, 1)} mm`]),
      ...(s.inertia_relief ? [['Load factor (z)', `${fmt(s.load_factor_g[2], 2)} g`]] : []),
    ]));
    box.append(table(Object.entries(s.groups).map(([n, g]) => [n, `${fmt(g.von_mises_p999 / 1e6, 1)}`, fmt(g.safety_factor, 2), fmt(g.mass, 2)]), ['Group', 'von Mises, MPa', 'SF', 'Mass, kg']));
    box.append(el('p', sf >= 1 ? 'Structure stays below yield at this load.' : 'Structure exceeds yield at this load.', sf >= 1 ? 'ok' : 'bad'));
    (s.warnings || []).forEach((w) => box.append(el('p', w, 'warn')));
    box.append(exportLinks(id, j.result.fields));
    const surf = await surfaceOf(id);
    const size = Math.hypot(state.geom.length, state.geom.span, state.geom.height);
    surf.deformUnit = s.max_displacement > 0 ? (0.1 * size / s.max_displacement) / 100 : 0;   // slider 100 = 10 % of size
    delete state.surfaces.internal;
    if (req.wing_box) { try { const inner = await surfaceOf(id, false, 'internal'); inner.deformUnit = surf.deformUnit; state.surfaces.internal = inner; } catch (e) { /* no members */ } }
    state.surfaces.stress = surf; setFields(); pick('stress:von_mises');
    setStatus(`Stress finished: yield safety factor ${fmt(sf, 2)}.`, 1, sf >= 1 ? 'ok' : 'bad');
  } catch (e) { setStatus(`Stress failed: ${e.message.split('\n')[0]}`, null, 'bad'); }
  finally { $('stress').disabled = false; }
});

// ---------------------------------------------------------------- start
(async () => {
  try {
    const s = await api('/status'); state.env = s;
    const of = s.openfoam.mode === 'none' ? 'OpenFOAM not found: panel fallback is used' : `OpenFOAM: ${s.openfoam.mode}`;
    $('env').textContent = `${of}. CalculiX: ${s.calculix || 'not found (built-in FE)'}.`;
    Object.keys(s.materials).forEach((m) => $('material').append(el('option', m)));
    { const o = el('option', 'Custom (E, ν, σy, ρ)'); o.value = 'custom'; $('material').append(o); }
    $('material').addEventListener('change', () => { $('custom-mat').hidden = $('material').value !== 'custom'; });
    state.presets = await api('/presets');
    Object.keys(state.presets).forEach((k) => { const o = el('option', k.replaceAll('_', ' ')); o.value = k; o.title = state.presets[k].description; $('envelope').append(o); });
    $('procs').value = Math.max(1, Math.min(s.cpus || 1, 8));
  } catch (e) { $('env').textContent = `Server not reachable: ${e.message}`; }
  plot(); resize();
})();
