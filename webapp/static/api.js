// Fetch wrapper (bearer token if the server asks), job polling, small UI helpers.

const TOKEN_KEY = 'nurbs-cad-token';
let tokenWaiters = null;

function authHeaders() {
  const t = localStorage.getItem(TOKEN_KEY);
  return t ? { Authorization: `Bearer ${t}` } : {};
}

function askToken() {
  if (tokenWaiters) return tokenWaiters;
  const dlg = document.getElementById('auth');
  dlg.hidden = false;
  tokenWaiters = new Promise((resolve) => {
    document.getElementById('auth-ok').onclick = () => {
      localStorage.setItem(TOKEN_KEY, document.getElementById('auth-token').value.trim());
      dlg.hidden = true;
      tokenWaiters = null;
      resolve();
    };
  });
  return tokenWaiters;
}

export async function api(path, { method = 'GET', json, form, raw = false } = {}) {
  for (let attempt = 0; attempt < 3; attempt++) {
    const opt = { method, headers: { ...authHeaders() } };
    if (json !== undefined) { opt.body = JSON.stringify(json); opt.headers['Content-Type'] = 'application/json'; }
    if (form) opt.body = form;
    const r = await fetch(path, opt);
    if (r.status === 401) { await askToken(); continue; }
    if (!r.ok) {
      let msg = `${r.status} ${r.statusText}`;
      try { const d = await r.json(); msg = typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail); } catch (_) { /* */ }
      throw new Error(msg);
    }
    return raw ? r : r.json();
  }
  throw new Error('unauthorised');
}

export async function upload(path, file) {
  const fd = new FormData();
  fd.append('file', file);
  return api(path, { method: 'POST', form: fd });
}

export async function download(path, filename) {
  const r = await api(path, { raw: true });
  const blob = await r.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

export function saveText(text, filename, type = 'application/json') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// Poll a job until it finishes. onUpdate(job) gets each poll (progress is incremental).
export async function pollJob(id, onUpdate, interval = 700) {
  let since = 0;
  const progress = [];
  for (;;) {
    const j = await api(`/api/jobs/${id}?since=${since}`);
    progress.push(...j.progress);
    since = j.n_progress;
    j.progress = progress;
    onUpdate && onUpdate(j);
    if (['done', 'error', 'cancelled'].includes(j.status)) return j;
    await new Promise((r) => setTimeout(r, interval));
  }
}

let toastTimer;
export function toast(msg, err = false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast' + (err ? ' err' : '');
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, err ? 9000 : 4000);
}

export function status(msg) { document.getElementById('status').textContent = msg; }

export const $ = (id) => document.getElementById(id);
export const nums = (s) => String(s).split(/[\s,;]+/).filter(Boolean).map(Number).filter((x) => Number.isFinite(x));
export const checked = (containerId) => [...document.querySelectorAll(`#${containerId} input:checked`)].map((i) => i.value);

export const PALETTE = ['#3aa0ff', '#ff8a3d', '#3ccf8e', '#e05ad6', '#f5d33a', '#7ad3ff', '#ff6b6b', '#a98bff', '#9be15d', '#ffb3c7'];
