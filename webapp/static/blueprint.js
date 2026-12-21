// 3-view blueprint tracer UI (wraps blueprint_3d via /api/blueprint/*).
import { api, upload, toast, saveText, $ } from './api.js';

const AXES = { top: ['x', 'y'], side: ['x', 'z'], front: ['y', 'z'] };
const HIT = 8; // px

function newView() { return { image: null, img: null, cal: null, contours: [], sel: -1, selPt: -1, T: null }; }

export class BlueprintUI {
  constructor({ onCurves }) {
    this.onCurves = onCurves;
    this.views = { top: newView(), side: newView(), front: newView() };
    this.cur = 'top';
    this.mode = 'edit'; // edit | pick | manual
    this.pick = [];
    this.manual = [];
    this.drag = null;
    this.cv = $('bp-canvas');
    this.ctx = this.cv.getContext('2d');
    new ResizeObserver(() => this.draw()).observe(this.cv);
    this.bind();
    this.syncControls();
  }

  get v() { return this.views[this.cur]; }

  // ---------- coordinate transforms ----------
  // calibration: w = a*z + b, z = s*u - i*v (complex), s = -1 if flip
  pxToWorld([u, v]) {
    const c = this.v.cal; const s = c.flip_horizontal ? -1 : 1; const [ar, ai] = c.a, [br, bi] = c.b;
    const zr = s * u, zi = -v;
    return [ar * zr - ai * zi + br, ar * zi + ai * zr + bi];
  }
  worldToPx([x, y]) {
    const c = this.v.cal; const s = c.flip_horizontal ? -1 : 1; const [ar, ai] = c.a, [br, bi] = c.b;
    const wr = x - br, wi = y - bi, d = ar * ar + ai * ai;
    const zr = (wr * ar + wi * ai) / d, zi = (wi * ar - wr * ai) / d;
    return [s * zr, -zi];
  }
  pxToScreen([u, v]) { const T = this.v.T; return [u * T.s + T.ox, v * T.s + T.oy]; }
  screenToPx([x, y]) { const T = this.v.T; return [(x - T.ox) / T.s, (y - T.oy) / T.s]; }
  w2s(p) { return this.pxToScreen(this.worldToPx(p)); }
  s2w(p) { return this.pxToWorld(this.screenToPx(p)); }

  fitImage() {
    const v = this.v; const W = this.cv.clientWidth, H = this.cv.clientHeight;
    const iw = v.image ? v.image.width : 1000, ih = v.image ? v.image.height : 1000;
    const s = Math.min(W / iw, H / ih) * 0.95;
    v.T = { s, ox: (W - iw * s) / 2, oy: (H - ih * s) / 2 };
  }

  // ---------- UI wiring ----------
  bind() {
    document.querySelectorAll('#bp-views button').forEach((b) => b.addEventListener('click', () => {
      document.querySelectorAll('#bp-views button').forEach((x) => x.classList.toggle('active', x === b));
      this.cur = b.dataset.view; this.mode = 'edit'; this.pick = []; this.manual = [];
      this.syncControls(); this.draw();
    }));
    $('bp-file').addEventListener('change', async (e) => {
      const f = e.target.files[0]; e.target.value = ''; if (!f) return;
      try {
        const im = await upload('/api/images', f);
        await this.setImage(this.cur, im);
        toast(`Loaded ${im.name} (${im.width}×${im.height} px). Now calibrate.`);
      } catch (err) { toast(err.message, true); }
    });
    $('bp-pick').addEventListener('click', () => {
      if (!this.v.image) return toast('Load an image first', true);
      this.mode = 'pick'; this.pick = []; this.draw();
      toast('Click the first end of the known length');
    });
    $('bp-auto').addEventListener('click', () => this.autoTrace());
    $('bp-manual').addEventListener('click', () => {
      if (!this.v.cal) return toast('Calibrate this view first', true);
      this.mode = 'manual'; this.manual = []; $('bp-finish').disabled = false;
      toast(this.mirror() ? `Click points on the positive ${this.mirror().axis} side, starting and ending on the centreline` : 'Click points around the outline');
      this.draw();
    });
    $('bp-finish').addEventListener('click', () => this.finishManual());
    $('bp-extents').addEventListener('click', () => this.extents());
    $('bp-to3d').addEventListener('click', () => this.push3d(true));
    $('bp-save').addEventListener('click', () => this.save());
    $('bp-load').addEventListener('change', async (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) this.load(JSON.parse(await f.text())); });

    const c = this.cv;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('wheel', (e) => {
      e.preventDefault(); if (!this.v.T) return;
      const r = c.getBoundingClientRect(); const mx = e.clientX - r.left, my = e.clientY - r.top;
      const k = Math.exp(-e.deltaY * 0.0015); const T = this.v.T;
      T.ox = mx - (mx - T.ox) * k; T.oy = my - (my - T.oy) * k; T.s *= k; this.draw();
    }, { passive: false });
    c.addEventListener('mousedown', (e) => this.down(e));
    window.addEventListener('mousemove', (e) => this.move(e));
    window.addEventListener('mouseup', (e) => this.up(e));
    window.addEventListener('keydown', (e) => {
      if (document.querySelector('#tab-bp.active') === null || e.target.tagName === 'INPUT') return;
      if ((e.key === 'Delete' || e.key === 'Backspace') && this.v.sel >= 0 && this.v.selPt >= 0) { e.preventDefault(); this.deletePoint(); }
      if (e.key === 'Escape') { this.mode = 'edit'; this.pick = []; this.manual = []; $('bp-finish').disabled = true; this.draw(); }
    });
  }

  syncControls() {
    const sel = $('bp-mirror'); const [a, b] = AXES[this.cur];
    sel.innerHTML = `<option value="">none</option><option value="${a}">${a}</option><option value="${b}">${b}</option>`;
    sel.value = this.cur === 'top' ? 'y' : this.cur === 'front' ? 'y' : '';
    $('bp-finish').disabled = this.mode !== 'manual';
    this.showCal(); this.renderList();
  }

  mirror() { const a = $('bp-mirror').value; return a ? { axis: a, k: AXES[this.cur].indexOf(a), off: +$('bp-moff').value || 0 } : null; }

  showCal() {
    const c = this.v.cal;
    $('bp-cal').textContent = c ? `Scale ${c.scale.toPrecision(5)} mm/px, rotation ${c.rotation_deg.toFixed(2)}°` : (this.v.image ? 'Not calibrated' : 'No image');
  }

  async setImage(view, im) {
    const v = this.views[view]; v.image = im;
    const r = await api(`/api/images/${im.id}.png`, { raw: true });
    const url = URL.createObjectURL(await r.blob());
    await new Promise((res, rej) => { const img = new Image(); img.onload = () => { v.img = img; res(); }; img.onerror = rej; img.src = url; });
    const prev = this.cur; this.cur = view; this.fitImage(); this.cur = prev;
    if (view === this.cur) { this.showCal(); this.draw(); }
  }

  // ---------- mouse ----------
  evPos(e) { const r = this.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

  hitPoint(sp) {
    const v = this.v; if (!v.cal) return null;
    const order = v.sel >= 0 ? [v.sel, ...v.contours.keys()] : [...v.contours.keys()];
    for (const ci of order) {
      const pts = v.contours[ci].contour.control_points;
      for (let i = 0; i < pts.length; i++) { const q = this.w2s(pts[i]); if (Math.hypot(q[0] - sp[0], q[1] - sp[1]) < HIT) return { ci, i }; }
    }
    return null;
  }

  down(e) {
    if (!this.v.T) return;
    const sp = this.evPos(e);
    if (e.button === 1 || e.button === 2) { this.drag = { pan: true, x: e.clientX, y: e.clientY }; return; }
    if (this.mode === 'pick') {
      this.pick.push(this.screenToPx(sp));
      if (this.pick.length === 1) toast('Click the other end of the known length');
      if (this.pick.length === 2) toast('Click the world origin (e.g. nose tip / centreline)');
      if (this.pick.length === 3) this.calibrate();
      this.draw(); return;
    }
    if (!this.v.cal) return;
    if (this.mode === 'manual') { this.manual.push(this.clamp(this.s2w(sp))); this.draw(); return; }
    const h = this.hitPoint(sp);
    if (h) { this.v.sel = h.ci; this.v.selPt = h.i; this.drag = { ci: h.ci, i: h.i, moved: false }; this.renderList(); this.draw(); return; }
    if (e.shiftKey && this.v.sel >= 0) { this.insertPoint(this.s2w(sp)); return; }
    this.drag = { pan: true, x: e.clientX, y: e.clientY };
  }

  move(e) {
    if (!this.drag) return;
    if (this.drag.pan) {
      const T = this.v.T; T.ox += e.clientX - this.drag.x; T.oy += e.clientY - this.drag.y;
      this.drag.x = e.clientX; this.drag.y = e.clientY; this.draw(); return;
    }
    const c = this.v.contours[this.drag.ci];
    c.contour.control_points[this.drag.i] = this.clamp(this.s2w(this.evPos(e)), c.contour);
    this.drag.moved = true; c.stale = true; this.draw();
    this.refreshSoon(this.drag.ci);
  }

  up() {
    if (this.drag && !this.drag.pan && this.drag.moved) this.refresh(this.drag.ci);
    this.drag = null;
  }

  clamp(p, contour) {
    const m = contour ? (contour.mirror_axis ? { k: AXES[contour.view].indexOf(contour.mirror_axis), off: contour.mirror_offset } : null) : this.mirror();
    if (!m) return p;
    const q = [...p]; if (q[m.k] < m.off) q[m.k] = m.off; return q;
  }

  // ---------- server calls ----------
  async calibrate() {
    const [p1, p2, o] = this.pick; this.mode = 'edit'; this.pick = [];
    try {
      this.v.cal = await api('/api/blueprint/calibration', { method: 'POST', json: { mode: 'scale', p1_px: p1, p2_px: p2, distance: +$('bp-dist').value, origin_px: o, flip_horizontal: $('bp-flip').checked } });
      this.showCal(); toast('Calibrated'); this.redrawAll();
    } catch (err) { toast(err.message, true); }
    this.draw();
  }

  async autoTrace() {
    const v = this.v; if (!v.image || !v.cal) return toast('Load and calibrate this view first', true);
    const m = this.mirror();
    try {
      $('bp-auto').disabled = true;
      const r = await api('/api/blueprint/auto_trace', { method: 'POST', json: { image_id: v.image.id, calibration: v.cal.calibration, view: this.cur, n_ctrl: +$('bp-n').value, mirror_axis: m ? m.axis : null, mirror_offset: m ? m.off : 0 } });
      v.contours.push({ contour: r.contour, payload: r }); v.sel = v.contours.length - 1; v.selPt = -1;
      this.renderList(); this.draw(); this.push3d();
    } catch (err) { toast(err.message, true); } finally { $('bp-auto').disabled = false; }
  }

  async finishManual() {
    const m = this.mirror(); this.mode = 'edit'; $('bp-finish').disabled = true;
    const pts = this.manual; this.manual = [];
    if (pts.length < 2) { this.draw(); return; }
    const contour = { view: this.cur, control_points: pts, degree: 3, closed: true, mode: $('bp-mode').value, mirror_axis: m ? m.axis : null, mirror_offset: m ? m.off : 0 };
    try {
      const r = await api('/api/blueprint/curve', { method: 'POST', json: { contour } });
      this.v.contours.push({ contour: r.contour, payload: r }); this.v.sel = this.v.contours.length - 1;
      this.renderList(); this.push3d();
    } catch (err) { toast(err.message, true); }
    this.draw();
  }

  refreshSoon(ci) {
    clearTimeout(this._t); this._t = setTimeout(() => this.refresh(ci), 60);
  }

  async refresh(ci, view = this.cur) {
    const c = this.views[view].contours[ci]; if (!c) return;
    const seq = (c.seq = (c.seq || 0) + 1);
    try {
      const r = await api('/api/blueprint/curve', { method: 'POST', json: { contour: c.contour } });
      if (seq !== c.seq) return;
      c.payload = r; c.stale = false; c.error = null;
    } catch (err) { c.error = err.message; }
    if (view === this.cur) { this.draw(); this.renderList(); }
    this.push3d();
  }

  redrawAll() { this.draw(); this.renderList(); }

  insertPoint(w) {
    const c = this.v.contours[this.v.sel]; const P = c.contour.control_points;
    let best = 0, bd = Infinity;
    const n = c.contour.mirror_axis ? P.length - 1 : P.length;
    for (let i = 0; i < n; i++) {
      const a = P[i], b = P[(i + 1) % P.length]; const dx = b[0] - a[0], dy = b[1] - a[1];
      const t = Math.max(0, Math.min(1, ((w[0] - a[0]) * dx + (w[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
      const d = Math.hypot(a[0] + t * dx - w[0], a[1] + t * dy - w[1]);
      if (d < bd) { bd = d; best = i + 1; }
    }
    P.splice(best, 0, this.clamp(w, c.contour)); this.v.selPt = best; this.refresh(this.v.sel);
  }

  deletePoint() {
    const c = this.v.contours[this.v.sel]; c.contour.control_points.splice(this.v.selPt, 1); this.v.selPt = -1; this.refresh(this.v.sel);
  }

  async extents() {
    const all = Object.values(this.views).flatMap((v) => v.contours.map((c) => c.contour));
    if (!all.length) return toast('No contours yet', true);
    try {
      const r = await api('/api/blueprint/extents', { method: 'POST', json: { contours: all } });
      const lines = ['Extents (mm):'];
      for (const [view, ax] of Object.entries(r.extents)) lines.push(`  ${view}: ` + Object.entries(ax).map(([a, [lo, hi]]) => `${a} ${lo.toFixed(1)}..${hi.toFixed(1)}`).join(', '));
      lines.push('Mismatch between views (mm):');
      for (const [a, d] of Object.entries(r.mismatch)) lines.push(`  ${a}: ${d.toFixed(2)}`);
      $('bp-out').textContent = lines.join('\n');
    } catch (err) { toast(err.message, true); }
  }

  push3d(switchTab = false) {
    const curves = Object.values(this.views).flatMap((v) => v.contours.filter((c) => c.payload && !c.hidden).map((c) => ({ view: c.contour.view, samples3d: c.payload.samples3d })));
    this.onCurves(curves, switchTab);
  }

  save() {
    const out = { format: 'nurbs-cad-blueprint', version: 1, unit: 'mm', views: {} };
    for (const [k, v] of Object.entries(this.views)) {
      out.views[k] = { image: v.image, calibration: v.cal ? v.cal.calibration : null, contours: v.contours.map((c) => c.contour) };
    }
    saveText(JSON.stringify(out, null, 1), 'blueprint_project.json');
  }

  async load(d) {
    if (d.format !== 'nurbs-cad-blueprint') return toast('Not a blueprint project file', true);
    for (const [k, vd] of Object.entries(d.views || {})) {
      if (!this.views[k]) continue;
      const v = (this.views[k] = newView());
      try {
        if (vd.image) await this.setImage(k, vd.image);
      } catch (_) { toast(`Image for ${k} view is not on this server; reload it`, true); v.image = null; }
      if (vd.calibration) {
        const c = vd.calibration;
        v.cal = await api('/api/blueprint/calibration', { method: 'POST', json: { mode: 'two_point', p1_px: c.p1_px, p2_px: c.p2_px, p1_world: c.p1_world, p2_world: c.p2_world, flip_horizontal: c.flip_horizontal } });
      }
      for (const ct of vd.contours || []) {
        try { const r = await api('/api/blueprint/curve', { method: 'POST', json: { contour: ct } }); v.contours.push({ contour: r.contour, payload: r }); } catch (err) { toast(err.message, true); }
      }
    }
    if (!this.v.T) this.fitImage();
    this.syncControls(); this.draw(); this.push3d();
    toast('Project loaded');
  }

  renderList() {
    const ul = $('bp-contours'); ul.innerHTML = '';
    this.v.contours.forEach((c, i) => {
      const li = document.createElement('li'); if (i === this.v.sel) li.className = 'sel';
      const n = c.contour.control_points.length;
      li.innerHTML = `<span class="name">#${i + 1} ${c.contour.label || ''} ${n} pts${c.contour.mirror_axis ? ` · mirror ${c.contour.mirror_axis}` : ''}${c.error ? ' ⚠' : ''}</span><button data-a="hide">${c.hidden ? 'show' : 'hide'}</button><button data-a="del">✕</button>`;
      li.querySelector('.name').onclick = () => { this.v.sel = i; this.v.selPt = -1; this.redrawAll(); };
      li.querySelector('[data-a=hide]').onclick = () => { c.hidden = !c.hidden; this.redrawAll(); this.push3d(); };
      li.querySelector('[data-a=del]').onclick = () => { this.v.contours.splice(i, 1); this.v.sel = -1; this.redrawAll(); this.push3d(); };
      if (c.error) li.title = c.error;
      ul.appendChild(li);
    });
    const c = this.v.contours[this.v.sel];
    const g = c && c.payload && c.payload.mirror;
    $('bp-g2').textContent = g && g.length ? 'Centreline: ' + g.map((m) => `tangent err ${m.tangent_angle_error_deg.toExponential(1)}°, curvature jump ${m.curvature_jump.toExponential(1)}`).join('; ') : '';
  }

  // ---------- drawing ----------
  draw() {
    const c = this.cv, dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.fillStyle = '#0b0f13'; g.fillRect(0, 0, W, H);
    const v = this.v;
    if (!v.T) this.fitImage();
    if (!v.img) { g.fillStyle = '#8796a5'; g.font = '14px system-ui'; g.fillText(`${this.cur.toUpperCase()} view: load a blueprint image`, 20, 30); return; }
    const T = v.T;
    g.globalAlpha = 0.85; g.imageSmoothingEnabled = T.s < 2;
    g.drawImage(v.img, T.ox, T.oy, v.image.width * T.s, v.image.height * T.s); g.globalAlpha = 1;

    // calibration picks
    g.fillStyle = '#f5b74a';
    this.pick.forEach((p, i) => { const s = this.pxToScreen(p); g.beginPath(); g.arc(s[0], s[1], 5, 0, 7); g.fill(); g.fillText(['A', 'B', 'O'][i], s[0] + 7, s[1] - 7); });
    if (!v.cal) return;

    // world axes through origin + mirror line
    const o = this.w2s([0, 0]);
    g.strokeStyle = 'rgba(245,183,74,.5)'; g.setLineDash([4, 4]);
    g.beginPath(); g.moveTo(0, o[1]); g.lineTo(W, o[1]); g.moveTo(o[0], 0); g.lineTo(o[0], H); g.stroke(); g.setLineDash([]);
    const [a0, a1] = AXES[this.cur]; g.fillStyle = '#f5b74a'; g.font = '11px system-ui';
    const ex = this.w2s([100, 0]), ey = this.w2s([0, 100]);
    g.fillText(`+${a0}`, ex[0] + 4, ex[1] - 4); g.fillText(`+${a1}`, ey[0] + 4, ey[1] - 4);

    v.contours.forEach((ct, i) => {
      if (ct.hidden) return;
      const sel = i === v.sel;
      if (ct.payload) {
        g.strokeStyle = ct.stale ? '#7a8a99' : (sel ? '#3aa0ff' : '#3ccf8e'); g.lineWidth = sel ? 2.2 : 1.6;
        g.beginPath(); ct.payload.samples.forEach((p, k) => { const s = this.w2s(p); k ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); }); g.stroke();
        if (sel && ct.contour.mode === 'control') { // full control polygon (incl. mirrored half)
          g.strokeStyle = 'rgba(245,183,74,.35)'; g.lineWidth = 1; g.beginPath();
          ct.payload.full_points.forEach((p, k) => { const s = this.w2s(p); k ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); }); g.closePath(); g.stroke();
        }
      }
      if (sel) {
        ct.contour.control_points.forEach((p, k) => {
          const s = this.w2s(p); g.fillStyle = k === v.selPt ? '#ff6b6b' : '#f5b74a';
          g.beginPath(); g.arc(s[0], s[1], 4.5, 0, 7); g.fill();
        });
      }
    });
    if (this.mode === 'manual' && this.manual.length) {
      g.strokeStyle = '#e05ad6'; g.fillStyle = '#e05ad6'; g.beginPath();
      this.manual.forEach((p, k) => { const s = this.w2s(p); k ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); }); g.stroke();
      this.manual.forEach((p) => { const s = this.w2s(p); g.beginPath(); g.arc(s[0], s[1], 4, 0, 7); g.fill(); });
    }
  }
}
