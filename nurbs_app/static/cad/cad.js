// Part Studio page: feature tree, parameter forms and a 3D view on top of /api/cad.
import * as THREE from '/static/vendor/three-bundle.min.js';

const API = '/api/cad';
const $ = (id) => document.getElementById(id);
const LAST_DOC = 'nurbs-cad-last-document';

let toolbar = { features: [], exports: [] };
let doc = null;          // server state of the open document
let selected = null;     // feature id shown in the form
let formMode = null;     // {kind: 'edit', id} | {kind: 'add', type} | {kind: 'sketch'}
let needFit = true;

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
}

async function api(path, { method = 'GET', json, form } = {}) {
  const opt = { method, headers: {} };
  if (json !== undefined) { opt.body = JSON.stringify(json); opt.headers['Content-Type'] = 'application/json'; }
  if (form) opt.body = form;
  const r = await fetch(API + path, opt);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return r.json();
}

function say(text, bad = false) {
  $('msg').textContent = text;
  $('status').classList.toggle('bad', bad);
}

async function run(label, fn) {
  say(`${label}…`);
  try {
    const out = await fn();
    say('Ready');
    return out;
  } catch (e) {
    say(`${label} failed: ${e.message}`, true);
    throw e;
  }
}

// ---------------------------------------------------------------- 3D view
class View {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.setClearColor(0x0f1419);
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1e7);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(160, -200, 140);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.scene.add(new THREE.HemisphereLight(0xdde8ff, 0x202830, 1.5));
    this.key = new THREE.DirectionalLight(0xffffff, 1.6);
    this.scene.add(this.key);
    this.axes = new THREE.AxesHelper(20);
    this.scene.add(this.axes);
    this.bodies = new THREE.Group();
    this.edges = new THREE.Group();
    this.sketches = new THREE.Group();
    this.scene.add(this.bodies, this.edges, this.sketches);
    this.mats = [
      new THREE.MeshStandardMaterial({ color: 0x8fa3b8, metalness: 0.15, roughness: 0.6, side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
      new THREE.MeshStandardMaterial({ color: 0x3aa0ff, metalness: 0.1, roughness: 0.5, side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
    ];
    this.refMat = new THREE.MeshStandardMaterial({ color: 0x8fa3b8, transparent: true, opacity: 0.25, side: THREE.DoubleSide });
    this.picked = null;
    this.onPick = () => {};
    this.dirty = true;
    this.controls.addEventListener('change', () => { this.dirty = true; });
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    let down = null;
    const cv = this.renderer.domElement;
    cv.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
    cv.addEventListener('pointerup', (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) this.pick(e);
      down = null;
    });
    const loop = () => {
      this.controls.update();
      if (this.dirty) {
        this.key.position.copy(this.camera.position);
        this.renderer.render(this.scene, this.camera);
        this.dirty = false;
      }
      requestAnimationFrame(loop);
    };
    loop();
  }

  resize() {
    const w = this.host.clientWidth || 1, h = this.host.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  clear(group) {
    for (const o of [...group.children]) {
      group.remove(o);
      if (o.geometry) o.geometry.dispose();
    }
  }

  set(mesh) {
    this.clear(this.bodies); this.clear(this.edges); this.clear(this.sketches);
    this.picked = null;
    for (const b of mesh.bodies) {
      if (b.triangles.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(b.vertices.flat(), 3));
        g.setIndex(b.triangles.flat());
        for (const f of b.faces) g.addGroup(3 * f.start, 3 * f.count, 0);
        g.computeVertexNormals();
        const m = new THREE.Mesh(g, b.reference ? this.refMat : this.mats);
        m.userData = { body: b.id, faces: b.faces };
        this.bodies.add(m);
      }
      const pts = [];
      for (const e of b.edges) for (let i = 0; i + 1 < e.points.length; i++) pts.push(...e.points[i], ...e.points[i + 1]);
      if (pts.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        // a body with no faces is a curve: draw it bright
        this.edges.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: b.triangles.length ? 0x10161c : 0xf5b74a })));
      }
    }
    for (const s of mesh.sketches || []) {
      const solid = [], dashed = [];
      for (const l of s.lines) {
        const to = l.construction ? dashed : solid;
        for (let i = 0; i + 1 < l.points.length; i++) to.push(...l.points[i], ...l.points[i + 1]);
      }
      for (const [arr, color] of [[solid, 0xf5b74a], [dashed, 0x8796a5]]) {
        if (!arr.length) continue;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
        const o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, depthTest: false }));
        o.renderOrder = 2;
        this.sketches.add(o);
      }
      if (s.points.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(s.points.flat(), 3));
        const o = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xf5b74a, size: 6, sizeAttenuation: false, depthTest: false }));
        o.renderOrder = 2;
        this.sketches.add(o);
      }
    }
    this.dirty = true;
  }

  fit() {
    const box = new THREE.Box3();
    for (const g of [this.bodies, this.sketches, this.edges]) box.expandByObject(g);
    if (box.isEmpty()) box.set(new THREE.Vector3(-50, -50, -50), new THREE.Vector3(50, 50, 50));
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 1e-3);
    const dir = this.camera.position.clone().sub(this.controls.target);
    if (dir.lengthSq() < 1e-12) dir.set(1, -1.2, 0.8);
    dir.normalize();
    const dist = r / Math.sin((this.camera.fov * Math.PI) / 360) * 1.15;
    this.controls.target.copy(c);
    this.camera.position.copy(c).addScaledVector(dir, dist);
    this.camera.near = dist / 1000;
    this.camera.far = dist * 1000;
    this.camera.updateProjectionMatrix();
    this.axes.scale.setScalar(r / 60);
    this.dirty = true;
  }

  pick(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(p, this.camera);
    const hit = ray.intersectObjects(this.bodies.children, false)[0];
    if (this.picked) { this.picked.group.materialIndex = 0; this.picked = null; }
    if (hit && Array.isArray(hit.object.material)) {
      const tri = hit.faceIndex;
      const faces = hit.object.userData.faces;
      const i = faces.findIndex((f) => tri >= f.start && tri < f.start + f.count);
      if (i >= 0) {
        const group = hit.object.geometry.groups[i];
        group.materialIndex = 1;
        this.picked = { group };
        this.onPick({ body: hit.object.userData.body, face: faces[i] });
      }
    } else {
      this.onPick(null);
    }
    this.dirty = true;
  }
}

const view = new View($('view'));
view.onPick = (hit) => {
  const box = $('pick');
  box.replaceChildren();
  if (!hit) return;
  const name = hit.face.name || '(unnamed face)';
  box.append(`Face ${name} · ${hit.face.surface} · body ${hit.body}`);
  if (hit.face.name) {
    const b = el('button', { textContent: 'Copy name', type: 'button' });
    b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(hit.face.name); b.textContent = 'Copied'; } catch { b.textContent = hit.face.name; }
    });
    box.append(b);
  }
};

// ---------------------------------------------------------------- document
async function refreshMesh() {
  if (!doc) return;
  const mesh = await api(`/documents/${doc.id}/mesh`);
  view.set(mesh);
  if (needFit) { view.fit(); needFit = false; }
}

function fmt(n) {
  const a = Math.abs(n);
  return a >= 1e6 || (a > 0 && a < 1e-2) ? n.toExponential(3) : n.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

function render() {
  const tree = $('tree');
  tree.replaceChildren();
  $('tree-empty').hidden = doc.features.length > 0;
  doc.features.forEach((f, i) => {
    const li = el('li', { className: f.status, title: f.id });
    if (f.id === selected) li.classList.add('sel');
    if (doc.rollback !== null && doc.rollback === i) li.classList.add('rollbar');
    const acts = el('span', { className: 'acts' });
    const act = (label, title, fn) => {
      const b = el('button', { textContent: label, title, type: 'button' });
      b.addEventListener('click', (e) => { e.stopPropagation(); fn(); });
      acts.append(b);
    };
    act('↑', 'Move up', () => change('Move', () => api(`/documents/${doc.id}/features/${f.id}`, { method: 'PATCH', json: { index: Math.max(0, i - 1) } })));
    act('↓', 'Move down', () => change('Move', () => api(`/documents/${doc.id}/features/${f.id}`, { method: 'PATCH', json: { index: i + 1 } })));
    act(f.suppressed ? 'on' : 'off', f.suppressed ? 'Unsuppress' : 'Suppress',
      () => change('Suppress', () => api(`/documents/${doc.id}/features/${f.id}`, { method: 'PATCH', json: { suppressed: !f.suppressed } })));
    act('⇥', 'Roll the model back to just after this feature',
      () => change('Roll back', () => api(`/documents/${doc.id}`, { method: 'PATCH', json: { rollback: i + 1 } })));
    act('×', 'Delete', () => {
      if (selected === f.id) closeForm();
      change('Delete', () => api(`/documents/${doc.id}/features/${f.id}`, { method: 'DELETE' }));
    });
    li.append(el('span', { className: 'kind', textContent: f.type.replace(/_/g, ' ') }), el('span', { className: 'name', textContent: f.name }), acts);
    li.addEventListener('click', () => editFeature(f.id));
    tree.append(li);
    if (f.status === 'error') tree.append(el('li', { className: 'err', textContent: f.message || 'error' }));
  });
  if (doc.rollback !== null && doc.rollback < doc.features.length) {
    const li = el('li', { className: 'dim' }, el('span', { className: 'name', textContent: 'Rolled back. Click to roll to the end.' }));
    li.addEventListener('click', () => change('Roll forward', () => api(`/documents/${doc.id}`, { method: 'PATCH', json: { clear_rollback: true } })));
    tree.append(li);
  }
  const bodies = $('bodies');
  bodies.replaceChildren();
  for (const b of doc.bodies) {
    const what = b.reference ? 'reference' : b.solid ? `${fmt(b.volume)} mm³` : b.faces ? `surface, ${fmt(b.area)} mm²` : 'curve';
    bodies.append(el('li', { title: `${b.faces} faces${b.valid ? '' : ', geometry check failed'}` },
      el('span', { textContent: b.name || b.id }), el('span', { textContent: what })));
  }
  if (!doc.bodies.length) bodies.append(el('li', { className: 'dim', textContent: 'No bodies yet' }));
  const vars = $('vars');
  vars.replaceChildren();
  for (const [k, v] of Object.entries(doc.variables || {})) vars.append(el('li', {}, el('span', { textContent: `#${k}` }), el('span', { textContent: String(v) })));
  if (!Object.keys(doc.variables || {}).length) vars.append(el('li', { className: 'dim', textContent: 'None' }));
  $('undo').disabled = !doc.can_undo;
  const errors = doc.features.filter((f) => f.status === 'error').length;
  if (errors) say(`${errors} feature${errors > 1 ? 's' : ''} failed. The model shows the features that worked.`, true);
}

async function change(label, fn) {
  try {
    doc = await run(label, fn);
  } catch { return false; }
  render();
  await refreshMesh().catch((e) => say(`Display failed: ${e.message}`, true));
  return true;
}

async function listDocuments(selectId) {
  const docs = await api('/documents');
  const sel = $('doc');
  sel.replaceChildren();
  for (const d of docs) sel.append(el('option', { value: d.id, textContent: d.name }));
  if (selectId) sel.value = selectId;
  return docs;
}

async function openDocument(id) {
  closeForm();
  needFit = true;
  if (await change('Open', () => api(`/documents/${id}`))) {
    localStorage.setItem(LAST_DOC, id);
    $('doc').value = id;
  }
}

async function newDocument(name, template) {
  const d = await run('Create', () => api('/documents', { method: 'POST', json: { name, template } }));
  await listDocuments(d.id);
  await openDocument(d.id);
}

// ---------------------------------------------------------------- forms
function show(value) {
  return typeof value === 'string' ? value : JSON.stringify(value);
}

function parse(text) {
  const t = text.trim();
  if (t === '') return '';
  try { return JSON.parse(t); } catch { return t; }
}

function addRow(name, value, options) {
  const rows = $('form-rows');
  const text = show(value);
  let input;
  if (options) {
    input = el('select');
    for (const o of options) input.append(el('option', { value: o, textContent: o }));
    input.value = text;
  } else if (text.length > 60 || (typeof value === 'object' && value !== null)) {
    input = el('textarea', { value: typeof value === 'string' ? value : JSON.stringify(value, null, 1), spellcheck: false });
  } else {
    input = el('input', { value: text, spellcheck: false });
  }
  input.dataset.param = name;
  const drop = el('button', { type: 'button', className: 'drop', textContent: '×', title: 'Remove this parameter' });
  const wrap = el('div', {}, el('label', { textContent: name }), el('div', { className: 'prow' }, input, options ? null : drop));
  drop.addEventListener('click', () => wrap.remove());
  rows.append(wrap);
  return input;
}

function readRows() {
  const out = {};
  for (const i of $('form-rows').querySelectorAll('[data-param]')) {
    out[i.dataset.param] = i.tagName === 'SELECT' ? i.value : parse(i.value);
  }
  return out;
}

function openForm(mode, title, desc, hint) {
  formMode = mode;
  $('form-title').textContent = title;
  $('form-desc').textContent = desc || '';
  $('form-hint').textContent = hint ? `Parameters: ${hint}` : '';
  $('form-add').hidden = mode.kind === 'sketch';
  $('form-add').open = false;
  $('form-rows').replaceChildren();
  $('form-error').hidden = true;
  $('form-ok').textContent = mode.kind === 'edit' ? 'Apply' : 'Add';
  $('right').hidden = false;
  view.resize();
}

function closeForm() {
  formMode = null;
  selected = null;
  $('right').hidden = true;
  if (doc) render();
  view.resize();
}

function lastOf(type) {
  const f = doc ? [...doc.features].reverse().find((x) => x.type === type) : null;
  return f ? f.id : null;
}

function fill(template) {
  // replace placeholders with something that exists, so the common case needs no typing
  const sub = (v) => {
    if (v === '<sketch id>') return lastOf('sketch') || v;
    if (v === '<body id>') return (doc.bodies[0] || {}).id || v;
    if (Array.isArray(v)) return v.map(sub);
    return v;
  };
  return Object.fromEntries(Object.entries(template).map(([k, v]) => [k, sub(v)]));
}

function addFeature(type) {
  if (!doc) return;
  selected = null;
  render();
  if (type === 'sketch') {
    openForm({ kind: 'sketch' }, 'New sketch', 'A starting profile on a plane. Dimensions in mm. Edit the sketch afterwards for constraints.');
    addRow('plane', 'top').setAttribute('list', 'planes');
    const shape = addRow('shape', 'rectangle', ['rectangle', 'circle', 'polygon', 'polyline']);
    const dims = () => {
      for (const w of [...$('form-rows').children].slice(2)) w.remove();
      if (shape.value === 'rectangle') { addRow('x', 0); addRow('y', 0); addRow('width', 60); addRow('height', 30); }
      else if (shape.value === 'circle') { addRow('x', 0); addRow('y', 0); addRow('radius', 15); }
      else addRow('points', [[0, 0], [60, 0], [30, 40]]);
      for (const d of $('form-rows').querySelectorAll('.drop')) d.remove();
    };
    shape.addEventListener('change', dims);
    dims();
    return;
  }
  const t = toolbar.features.find((f) => f.type === type);
  if (!t) return;
  openForm({ kind: 'add', type }, `New ${t.label || type}`, t.description, t.hint);
  for (const [k, v] of Object.entries(fill(t.template || {}))) addRow(k, v);
  if (!Object.keys(t.template || {}).length) $('form-add').open = true;
}

function editFeature(id) {
  const f = doc.features.find((x) => x.id === id);
  if (!f) return;
  selected = id;
  render();
  const t = toolbar.features.find((x) => x.type === f.type) || {};
  openForm({ kind: 'edit', id }, `${f.name}`, `${f.type.replace(/_/g, ' ')} · id ${f.id}${t.description ? ` · ${t.description}` : ''}`, t.hint);
  addRow('name', f.name).closest('div').querySelector('.drop').remove();
  for (const [k, v] of Object.entries(f.params)) addRow(k, v);
  if (f.status === 'error') { $('form-error').textContent = f.message; $('form-error').hidden = false; }
}

$('form').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!formMode || !doc) return;
  const p = readRows();
  const mode = formMode;
  let call;
  if (mode.kind === 'sketch') {
    const num = (v) => (typeof v === 'number' ? v : Number(v) || 0);
    const body = { plane: String(p.plane || 'top'), shape: p.shape };
    for (const k of ['x', 'y', 'width', 'height', 'radius']) if (k in p) body[k] = num(p[k]);
    if ('points' in p) body.points = p.points;
    call = () => api(`/documents/${doc.id}/sketches`, { method: 'POST', json: body });
  } else if (mode.kind === 'add') {
    call = () => api(`/documents/${doc.id}/features`, { method: 'POST', json: { type: mode.type, params: p } });
  } else {
    const { name, ...params } = p;
    call = () => api(`/documents/${doc.id}/features/${mode.id}`, { method: 'PATCH', json: { name: String(name || ''), params } });
  }
  const before = new Set(doc.features.map((f) => f.id));
  try {
    doc = await run(mode.kind === 'edit' ? 'Update' : 'Add', call);
  } catch (err) {
    $('form-error').textContent = err.message;
    $('form-error').hidden = false;
    return;
  }
  const added = doc.features.find((f) => !before.has(f.id));
  if (added) editFeature(added.id); else if (mode.kind === 'edit') editFeature(mode.id); else render();
  await refreshMesh().catch((err) => say(`Display failed: ${err.message}`, true));
});

$('form-cancel').addEventListener('click', closeForm);
$('add-go').addEventListener('click', () => {
  const n = $('add-name').value.trim();
  if (!n || $('form-rows').querySelector(`[data-param="${CSS.escape(n)}"]`)) return;
  addRow(n, parse($('add-value').value));
  $('add-name').value = ''; $('add-value').value = '';
});

// ---------------------------------------------------------------- toolbar
for (const b of document.querySelectorAll('[data-quick]')) b.addEventListener('click', () => addFeature(b.dataset.quick));
$('more').addEventListener('change', (e) => { const t = e.target.value; e.target.value = ''; if (t) addFeature(t); });
$('doc').addEventListener('change', (e) => openDocument(e.target.value));
$('doc-new').addEventListener('click', async () => {
  const name = prompt('Name of the new document', 'Part Studio');
  if (name) await newDocument(name, 'empty').catch(() => {});
});
$('doc-rename').addEventListener('click', async () => {
  if (!doc) return;
  const name = prompt('Document name', doc.name);
  if (name && await change('Rename', () => api(`/documents/${doc.id}`, { method: 'PATCH', json: { name } }))) await listDocuments(doc.id);
});
$('doc-delete').addEventListener('click', async () => {
  if (!doc || !confirm(`Delete "${doc.name}"? This cannot be undone.`)) return;
  await run('Delete', () => api(`/documents/${doc.id}`, { method: 'DELETE' })).catch(() => {});
  localStorage.removeItem(LAST_DOC);
  await boot();
});
$('undo').addEventListener('click', () => { closeForm(); change('Undo', () => api(`/documents/${doc.id}/undo`, { method: 'POST' })); });
$('fit').addEventListener('click', () => view.fit());
$('edges').addEventListener('change', (e) => { view.edges.visible = e.target.checked; view.dirty = true; });
$('sketches').addEventListener('change', (e) => { view.sketches.visible = e.target.checked; view.dirty = true; });
$('import').addEventListener('click', () => $('import-file').click());
$('import-file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file || !doc) return;
  const form = new FormData();
  form.append('file', file);
  const empty = !doc.bodies.length;
  if (empty) needFit = true;
  await change(`Import ${file.name}`, () => api(`/documents/${doc.id}/import`, { method: 'POST', form }));
});
$('export').addEventListener('change', (e) => {
  const fmt = e.target.value;
  e.target.value = '';
  if (!fmt || !doc) return;
  const a = el('a', { href: `${API}/documents/${doc.id}/export?format=${fmt}`, download: '' });
  document.body.append(a); a.click(); a.remove();
});
$('send-cem').addEventListener('click', async () => {
  if (!doc) return;
  try {
    const r = await run('Send to RCS', () => api(`/documents/${doc.id}/send/cem`, { method: 'POST' }));
    say(`Sent "${r.model.name}" to the RCS tool (${r.model.n_patches} surfaces).`);
    if (window.parent !== window) window.parent.postMessage({ type: 'nurbs-cad:open', tool: 'cem', reload: true }, location.origin);
    else location.href = r.open;
  } catch { /* shown in the status bar */ }
});

// ---------------------------------------------------------------- start
async function boot() {
  toolbar = await api('/toolbar');
  const more = $('more');
  more.replaceChildren(el('option', { value: '', textContent: 'More features…' }));
  const groups = new Map();
  for (const f of toolbar.features) {
    if (f.type === 'import') continue;
    const cat = f.kind === 'custom' ? 'Custom (PartScript)' : (f.category || 'Other');
    if (!groups.has(cat)) groups.set(cat, el('optgroup', { label: cat }));
    groups.get(cat).append(el('option', { value: f.type, textContent: f.label || f.type, title: f.description || '' }));
  }
  for (const g of groups.values()) more.append(g);
  const ex = $('export');
  ex.replaceChildren(el('option', { value: '', textContent: 'Export…' }));
  for (const f of toolbar.exports) ex.append(el('option', { value: f, textContent: f.toUpperCase() }));
  if (!$('planes')) {
    const dl = el('datalist', { id: 'planes' });
    for (const p of toolbar.planes) dl.append(el('option', { value: p }));
    document.body.append(dl);
  }
  $('import-file').accept = toolbar.imports.join(',');
  const docs = await listDocuments();
  if (!docs.length) return newDocument('Bracket (example)', 'bracket');
  const last = localStorage.getItem(LAST_DOC);
  return openDocument(docs.some((d) => d.id === last) ? last : docs[0].id);
}

boot().catch((e) => say(`Could not start: ${e.message}`, true));
