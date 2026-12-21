// NURBS-CAD browser app: wiring for models / 3D, RCS sweeps, optimiser runs, jobs.
import { api, upload, download, pollJob, toast, status, saveText, $, nums, checked, PALETTE } from './api.js';
import { linePlot, polarPlot, attachHover } from './plot.js';
import { Viewer } from './viewer.js';
import { BlueprintUI } from './blueprint.js';

const state = {
  models: [], sel: null, shown: new Map(), // id -> color
  rcs: [], // {id, result, checked}
  keepIns: [],
  optJob: null, optProgress: [],
};
const COLORS = ['#8fb3d9', '#3ccf8e', '#ff8a3d', '#e05ad6', '#f5d33a', '#7ad3ff'];

// ---------------- tabs ----------------
document.querySelectorAll('#tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll('#tabs button').forEach((x) => x.classList.toggle('active', x.dataset.tab === name));
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.id === `tab-${name}`));
  if (name === 'rcs') drawRCS();
  if (name === 'opt') drawOpt();
  if (name === 'jobs') refreshJobs();
  if (name === 'bp') bp.draw();
  if (name === 'model') viewer.resize();
}

// ---------------- 3D viewer & models ----------------
const viewer = new Viewer($('viewer'));
const bp = new BlueprintUI({
  onCurves: (curves, go) => { viewer.showBlueprintCurves(curves); viewer.bpGroup.visible = $('v-bp').checked; if (go) { showTab('model'); viewer.fit(); } },
});

async function refreshModels() {
  state.models = await api('/api/models');
  const ul = $('model-list'); ul.innerHTML = '';
  for (const m of state.models) {
    const li = document.createElement('li'); if (m.id === state.sel) li.className = 'sel';
    const color = state.shown.get(m.id);
    li.innerHTML = `<input type="checkbox" ${color ? 'checked' : ''} title="show in 3D"><span class="swatch" style="background:${color || 'transparent'}"></span>
      <span class="name" title="${m.name}\n${m.n_patches} patch(es), ${m.n_ctrl} control points">${m.name}</span>
      <span class="tag ${m.kind}">${m.kind}</span><button data-a="dl" title="download">⤓</button><button data-a="del" title="delete">✕</button>`;
    li.querySelector('input').onchange = (e) => toggleModel(m.id, e.target.checked);
    li.querySelector('.name').onclick = () => selectModel(m.id);
    li.querySelector('[data-a=dl]').onclick = () => download(`/api/models/${m.id}/file`, m.name);
    li.querySelector('[data-a=del]').onclick = async () => {
      if (!confirm(`Delete ${m.name} from the server workspace?`)) return;
      await api(`/api/models/${m.id}`, { method: 'DELETE' }); toggleModel(m.id, false); refreshModels();
    };
    ul.appendChild(li);
  }
  for (const sel of document.querySelectorAll('.model-select')) {
    const v = sel.value;
    sel.innerHTML = state.models.filter((m) => m.kind !== 'keep_in').map((m) => `<option value="${m.id}">${m.name}</option>`).join('');
    sel.value = state.models.some((m) => m.id === v) ? v : (state.sel || (state.models.at(-1) || {}).id || '');
  }
  renderKeepIns();
}

async function toggleModel(id, on) {
  if (!on) { viewer.removeModel(id); state.shown.delete(id); refreshModels(); return; }
  const used = new Set(state.shown.values());
  const color = COLORS.find((c) => !used.has(c)) || COLORS[state.shown.size % COLORS.length];
  status('Tessellating…');
  try {
    const mesh = await api(`/api/models/${id}/mesh`);
    const m = state.models.find((x) => x.id === id);
    viewer.setModel(id, mesh, color, { opacity: m && m.kind === 'keep_in' ? 0.35 : 1 });
    state.shown.set(id, color);
    if (state.shown.size === 1) viewer.fit();
  } catch (e) { toast(e.message, true); }
  status(''); refreshModels();
}

async function selectModel(id) {
  state.sel = id;
  if (!state.shown.has(id)) await toggleModel(id, true);
  for (const sel of document.querySelectorAll('.model-select')) if ([...sel.options].some((o) => o.value === id)) sel.value = id;
  if ($('v-net').checked) viewer.showControlNet(await api(`/api/models/${id}/control_net`));
  showFitReport(state.models.find((m) => m.id === id));
  refreshModels(); updateKeep3d();
}

function fitReportText(m) {
  const f = m.summary && m.summary.fit; if (!f) return '';
  const pct = (x) => (100 * x / (f.diagonal || 1)).toFixed(3) + '%';
  const mm = (x) => Number(x).toPrecision(3) + ' mm';
  return [
    `${m.name}  (from ${m.summary.source})`,
    `Mesh: ${f.n_triangles.toLocaleString()} triangles, ${f.n_components} body(ies), size ${mm(f.diagonal)}`,
    `NURBS: ${f.n_fitted} patch(es), control net ${f.patches.map((p) => `${p.n_around}x${p.n_along}`).join(', ')}`,
    `Surface deviation: rms ${mm(f.surface_rms)} (${pct(f.surface_rms)}), 95% ${mm(f.surface_p95)}, max ${mm(f.surface_max)}`,
    `Mesh not followed: rms ${mm(f.mesh_rms)} (${pct(f.mesh_rms)}), max ${mm(f.mesh_max)}`,
    `Coverage: ${(100 * f.coverage).toFixed(1)}% of mesh area within ${mm(f.coverage_tol)} of the skin`,
    `Target ${pct(f.tol)}: ${f.converged ? 'met' : 'NOT met'}; watertight: ${f.watertight ? 'yes' : 'no'}`,
    ...f.warnings.map((w) => `Warning: ${w}`),
  ].join('\n');
}

function showFitReport(m) {
  const el = $('fit-report'); const t = m ? fitReportText(m) : '';
  el.textContent = t; el.hidden = !t;
}

$('cad-file').addEventListener('change', async (e) => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  const isMesh = /\.(glb|gltf)$/i.test(f.name);
  status(isMesh ? `Fitting NURBS to ${f.name}…` : `Importing ${f.name}…`);
  try {
    let url = '/api/models';
    if (isMesh) {
      const q = new URLSearchParams({ mode: $('mi-mode').value, axis: $('mi-axis').value, tol_pct: $('mi-tol').value, scale: $('mi-scale').value, up: $('mi-up').value });
      url = `/api/models/convert?${q}`;
    }
    const m = await upload(url, f); await refreshModels(); await selectModel(m.id);
    if (isMesh) {
      const fit = m.summary.fit;
      toast(`Converted ${f.name}: ${m.n_patches} NURBS patch(es), rms deviation ${(100 * fit.surface_rms_rel).toFixed(3)}%${fit.warnings.length ? ' (see fit report)' : ''}`, fit.warnings.length > 0);
    } else toast(`Imported ${m.name}: ${m.n_patches} NURBS patch(es)`);
  } catch (err) { toast(err.message, true); }
  status('');
});
$('ds-make').addEventListener('click', async () => {
  try {
    const m = await api('/api/models/default', { method: 'POST', json: { length: +$('ds-l').value, width: +$('ds-w').value, height: +$('ds-h').value, squareness: +$('ds-sq').value } });
    await refreshModels(); await selectModel(m.id);
  } catch (err) { toast(err.message, true); }
});
$('v-wire').onchange = (e) => viewer.setWire(e.target.checked);
$('v-net').onchange = async (e) => viewer.showControlNet(e.target.checked && state.sel ? await api(`/api/models/${state.sel}/control_net`) : null);
$('v-keep').onchange = (e) => { viewer.keepGroup.visible = e.target.checked; };
$('v-bp').onchange = (e) => { viewer.bpGroup.visible = e.target.checked; };
$('v-fit').onclick = () => viewer.fit();
document.querySelectorAll('[data-view]').forEach((b) => { if (b.closest('#tab-model')) b.onclick = () => viewer.view(b.dataset.view); });

// ---------------- RCS ----------------
$('rcs-run').addEventListener('click', async () => {
  const body = {
    model_id: $('rcs-model').value, freq_ghz: nums($('rcs-f').value), az_min: +$('rcs-a0').value, az_max: +$('rcs-a1').value,
    az_step: +$('rcs-da').value, el: nums($('rcs-el').value), pols: checked('rcs-pols'),
    quad_order: +$('rcs-q').value, cell_size: +$('rcs-cell').value, length_scale: +$('rcs-ls').value,
  };
  if (!body.model_id) return toast('Import or create a model first', true);
  try {
    const { job_id } = await api('/api/rcs', { method: 'POST', json: body });
    runRCSJob(job_id);
  } catch (err) { toast(err.message, true); }
});

async function runRCSJob(job_id) {
  $('rcs-run').disabled = true;
  try {
    const j = await pollJob(job_id, (j) => status(`RCS ${j.status} ${j.elapsed.toFixed(0)} s ${j.log.at(-1) || ''}`));
    if (j.status !== 'done') throw new Error(j.error || j.status);
    state.rcs.forEach((r) => { r.checked = r.checked && state.rcs.length < 6; });
    state.rcs.push({ id: job_id, result: j.result, checked: true, label: `${j.result.model_name} ${j.result.freq_ghz.join('/')} GHz` });
    renderRCSList(); drawRCS(); status(`RCS done in ${j.elapsed.toFixed(1)} s (${j.result.n_nodes.toLocaleString()} nodes)`);
  } catch (err) { toast(`RCS failed: ${err.message}`, true); status(''); }
  $('rcs-run').disabled = false;
}

function renderRCSList() {
  const ul = $('rcs-results'); ul.innerHTML = '';
  state.rcs.forEach((r, i) => {
    const li = document.createElement('li');
    li.innerHTML = `<input type="checkbox" ${r.checked ? 'checked' : ''}><span class="name" title="${r.label}">${r.label}</span><button>✕</button>`;
    li.querySelector('input').onchange = (e) => { r.checked = e.target.checked; drawRCS(); };
    li.querySelector('button').onclick = () => { state.rcs.splice(i, 1); renderRCSList(); drawRCS(); };
    ul.appendChild(li);
  });
  const pols = [...new Set(state.rcs.flatMap((r) => Object.keys(r.result.dbsm)))];
  const els = [...new Set(state.rcs.flatMap((r) => r.result.el))];
  const ps = $('rcs-plot-pol'), es = $('rcs-plot-el'); const pv = ps.value, ev = es.value;
  ps.innerHTML = pols.map((p) => `<option>${p}</option>`).join(''); if (pols.includes(pv)) ps.value = pv;
  es.innerHTML = els.map((e) => `<option>${e}</option>`).join(''); if (els.map(String).includes(ev)) es.value = ev;
}
['rcs-plot-pol', 'rcs-plot-el', 'rcs-plot-type'].forEach((id) => { $(id).onchange = drawRCS; });

function rcsSeries() {
  const pol = $('rcs-plot-pol').value, el = +$('rcs-plot-el').value;
  const series = []; let ci = 0;
  const sel = state.rcs.filter((r) => r.checked);
  sel.forEach((r, ri) => {
    const R = r.result; const ei = R.el.indexOf(el); if (ei < 0 || !R.dbsm[pol]) return;
    R.freq_ghz.forEach((f, fi) => {
      series.push({ name: `${sel.length > 1 ? R.model_name.slice(0, 22) + ' ' : ''}${f} GHz`, color: PALETTE[ci++ % PALETTE.length], dash: ri > 0 && sel.length > 1 && ri % 2 === 1, x: R.az, y: R.dbsm[pol][fi].map((row) => row[ei]) });
    });
  });
  return { series, pol, el };
}
function drawRCS() {
  const { series, pol, el } = rcsSeries();
  const cv = $('rcs-plot');
  if ($('rcs-plot-type').value === 'polar') polarPlot(cv, series, { title: `Monostatic ${pol}, el ${el}°` });
  else linePlot(cv, series, { xlabel: 'azimuth (deg)', ylabel: 'RCS (dBsm)', title: `Monostatic PO ${pol}, el ${el}°`, yfloor: 80 });
}
attachHover($('rcs-plot'), drawRCS);
$('rcs-csv').onclick = () => {
  const rows = ['model,freq_ghz,az_deg,el_deg,pol,dbsm'];
  for (const r of state.rcs.filter((x) => x.checked)) {
    const R = r.result;
    for (const [pol, arr] of Object.entries(R.dbsm)) R.freq_ghz.forEach((f, fi) => R.az.forEach((a, ai) => R.el.forEach((e, ei) => rows.push(`${R.model_name},${f},${a},${e},${pol},${arr[fi][ai][ei]}`))));
  }
  saveText(rows.join('\n'), 'rcs.csv', 'text/csv');
};
window.addEventListener('resize', () => { drawRCS(); drawOpt(); });

// ---------------- Optimiser ----------------
document.querySelectorAll('[data-keep]').forEach((b) => b.addEventListener('click', () => {
  const m = state.models.find((x) => x.id === $('opt-model').value);
  const bb = m ? m.bbox : [0, -100, -50, 400, 100, 50];
  const c = [(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2].map((v) => +v.toFixed(1));
  const h = [(bb[3] - bb[0]) / 6, (bb[4] - bb[1]) / 6, (bb[5] - bb[2]) / 6].map((v) => +v.toFixed(1));
  const t = b.dataset.keep;
  const k = t === 'box' ? { type: t, center: c, half_size: h }
    : t === 'sphere' ? { type: t, center: c, radius: Math.min(...h) }
      : t === 'cylinder' ? { type: t, a: [c[0] - h[0], c[1], c[2]], b: [c[0] + h[0], c[1], c[2]], radius: Math.min(h[1], h[2]) }
        : { type: 'model', model_id: '', spacing: null };
  state.keepIns.push(k); renderKeepIns();
}));

function renderKeepIns() {
  const box = $('keep-list'); box.innerHTML = '';
  const vec = (k, key, i, lab) => `<label>${lab}<input type="number" data-k="${key}" data-i="${i}" value="${k[key][i]}"></label>`;
  state.keepIns.forEach((k, idx) => {
    const d = document.createElement('div'); d.className = 'keep';
    let html = `<div class="hdr"><b>${k.type}</b><button data-del>✕</button></div>`;
    if (k.type === 'box') html += `<div class="grid3">${[0, 1, 2].map((i) => vec(k, 'center', i, 'c' + 'xyz'[i])).join('')}${[0, 1, 2].map((i) => vec(k, 'half_size', i, 'half ' + 'xyz'[i])).join('')}</div>`;
    if (k.type === 'sphere') html += `<div class="grid3">${[0, 1, 2].map((i) => vec(k, 'center', i, 'c' + 'xyz'[i])).join('')}<label>radius<input type="number" data-k="radius" value="${k.radius}"></label></div>`;
    if (k.type === 'cylinder') html += `<div class="grid3">${[0, 1, 2].map((i) => vec(k, 'a', i, 'A' + 'xyz'[i])).join('')}${[0, 1, 2].map((i) => vec(k, 'b', i, 'B' + 'xyz'[i])).join('')}<label>radius<input type="number" data-k="radius" value="${k.radius}"></label></div>`;
    if (k.type === 'model') {
      const opts = state.models.map((m) => `<option value="${m.id}" ${m.id === k.model_id ? 'selected' : ''}>${m.name}</option>`).join('');
      html += `<label>Component<select data-k="model_id"><option value="">— choose —</option>${opts}</select></label>
        <label class="btn">Upload component STEP<input type="file" accept=".step,.stp,.iges,.igs" hidden></label>`;
    }
    d.innerHTML = html;
    d.querySelector('[data-del]').onclick = () => { state.keepIns.splice(idx, 1); renderKeepIns(); };
    d.querySelectorAll('input[data-k]').forEach((inp) => inp.addEventListener('input', () => {
      const key = inp.dataset.k; if (inp.dataset.i !== undefined) k[key][+inp.dataset.i] = +inp.value; else k[key] = +inp.value; updateKeep3d();
    }));
    const s = d.querySelector('select[data-k]'); if (s) s.onchange = () => { k.model_id = s.value; if (s.value && !state.shown.has(s.value)) toggleModel(s.value, true); };
    const f = d.querySelector('input[type=file]');
    if (f) f.onchange = async () => { try { const m = await upload('/api/models?kind=keep_in', f.files[0]); k.model_id = m.id; await refreshModels(); toggleModel(m.id, true); } catch (err) { toast(err.message, true); } };
    box.appendChild(d);
  });
  updateKeep3d();
}

function updateKeep3d() {
  const list = [...state.keepIns];
  const m = state.models.find((x) => x.id === $('opt-model').value);
  if (!list.length && $('opt-auto').checked && m) list.push({ type: 'auto', bbox: m.bbox, frac: 0.5 });
  viewer.showKeepIns(list);
}
$('opt-auto').onchange = updateKeep3d; $('opt-model').addEventListener('change', updateKeep3d);

$('opt-run').addEventListener('click', async () => {
  const opt = (id) => ($(id).value === '' ? null : +$(id).value);
  const body = {
    model_id: $('opt-model').value, freq_ghz: nums($('opt-f').value), az_min: +$('opt-a0').value, az_max: +$('opt-a1').value,
    az_step: +$('opt-da').value, el: nums($('opt-el').value), pols: checked('opt-pols'), aggregate: $('opt-agg').value,
    param: $('opt-param').value, max_iter: +$('opt-it').value, max_disp: opt('opt-disp'), clearance: opt('opt-clear'),
    quad_order: +$('opt-q').value, keep_ins: state.keepIns.filter((k) => k.type !== 'model' || k.model_id), keep_in_auto: $('opt-auto').checked ? 0.5 : 0,
  };
  if (!body.model_id) return toast('Import or create a model first', true);
  try {
    const { job_id } = await api('/api/optimize', { method: 'POST', json: body });
    state.optJob = job_id; state.optProgress = []; $('opt-table').textContent = 'Queued…'; $('opt-actions').innerHTML = '';
    $('opt-run').disabled = true;
    const j = await pollJob(job_id, (j) => {
      state.optProgress = j.progress; drawOpt();
      const last = j.progress.at(-1);
      status(`Optimise ${j.status} ${j.elapsed.toFixed(0)} s${last ? `, it ${last.it}, rcs ${last.rcs_db.toFixed(2)} dB` : ''}`);
      $('opt-table').textContent = j.log.join('\n');
    }, 1000);
    $('opt-run').disabled = false;
    if (j.status !== 'done') { toast(`Optimiser ${j.status}: ${j.error || ''}`, j.status === 'error'); status(''); return; }
    $('opt-table').textContent = j.result.table;
    status(`Optimised in ${j.elapsed.toFixed(0)} s: ${j.result.summary.broadband_reduction_db.toFixed(2)} dB broadband`);
    await refreshModels();
    showOptActions(j.result, body);
  } catch (err) { $('opt-run').disabled = false; toast(err.message, true); }
});
$('opt-cancel').onclick = async () => { if (state.optJob) { await api(`/api/jobs/${state.optJob}/cancel`, { method: 'POST' }); toast('Cancel requested (stops after the current iteration)'); } };

function showOptActions(res, body) {
  const nm = res.model; const div = $('opt-actions');
  div.innerHTML = `<b>${nm.name}</b>\n\n`;
  const btn = (label, fn) => { const b = document.createElement('button'); b.textContent = label; b.onclick = fn; div.appendChild(b); div.appendChild(document.createTextNode(' ')); };
  btn('Compare in 3D', async () => {
    for (const id of [...state.shown.keys()]) if (id !== nm.id && id !== body.model_id) toggleModel(id, false);
    await toggleModel(body.model_id, true); viewer.setOpacity(body.model_id, 0.35); await toggleModel(nm.id, true); showTab('model'); viewer.fit();
  });
  btn('Download STEP', () => download(`/api/models/${nm.id}/file`, nm.name));
  btn('RCS before/after (full 360°)', async () => {
    showTab('rcs');
    for (const id of [body.model_id, nm.id]) {
      const { job_id } = await api('/api/rcs', { method: 'POST', json: { model_id: id, freq_ghz: body.freq_ghz, az_min: -180, az_max: 180, az_step: 1, el: body.el, pols: body.pols, quad_order: body.quad_order } });
      runRCSJob(job_id);
    }
  });
  const bands = res.summary.bands;
  div.appendChild(document.createTextNode('\n\n' + bands.map((b) => `${b.freq_ghz} GHz: mean ${b.mean_delta >= 0 ? '+' : ''}${b.mean_delta.toFixed(2)} dB, peak ${b.peak_delta >= 0 ? '+' : ''}${b.peak_delta.toFixed(2)} dB`).join('\n')));
}

function drawOpt() {
  const p = state.optProgress;
  linePlot($('opt-plot'), p.length ? [
    { name: 'sector RCS change (dB)', color: '#3aa0ff', x: p.map((r) => r.it), y: p.map((r) => r.rcs_db) },
    { name: 'total loss', color: '#ff8a3d', dash: true, x: p.map((r) => r.it), y: p.map((r) => r.loss) },
  ] : [], { xlabel: 'iteration', ylabel: 'dB', title: 'Optimiser progress (smooth-shadow objective, relative to start)' });
}
attachHover($('opt-plot'), drawOpt);

// ---------------- Jobs ----------------
async function refreshJobs() {
  const jobs = await api('/api/jobs');
  const tb = document.querySelector('#jobs-table tbody'); tb.innerHTML = '';
  for (const j of jobs.reverse()) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${j.id}</td><td>${j.kind}</td><td class="st-${j.status}">${j.status}</td><td>${new Date(j.created * 1000).toLocaleTimeString()}</td><td></td>`;
    if (['queued', 'running'].includes(j.status)) { const b = document.createElement('button'); b.textContent = 'Cancel'; b.onclick = async () => { await api(`/api/jobs/${j.id}/cancel`, { method: 'POST' }); refreshJobs(); }; tr.lastChild.appendChild(b); }
    tb.appendChild(tr);
  }
  $('health').textContent = JSON.stringify(await api('/api/health'), null, 2);
}

// ---------------- boot ----------------
(async () => {
  try {
    const h = await api('/api/health');
    status(`JAX backend: ${h.jax_backend}`);
    await refreshModels();
    if (state.models.length) await selectModel(state.models.filter((m) => m.kind !== 'keep_in').at(-1)?.id || state.models.at(-1).id);
  } catch (err) { toast(`Server not reachable: ${err.message}`, true); }
})();
