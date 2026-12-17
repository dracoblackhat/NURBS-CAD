// Minimal dependency-free canvas plots: Cartesian line chart and polar dB plot.
// series: [{name, color, x: [], y: [], dash?: bool}]

function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceTicks(lo, hi, n = 6) {
  if (!(hi > lo)) { hi = lo + 1; }
  const raw = (hi - lo) / n;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toFixed(10));
  return { ticks: out, step };
}

function extent(series, key) {
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const v of s[key]) if (v !== null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  return [lo, hi];
}

const AXIS = '#8796a5', GRID = '#26303a', FG = '#d7dee6';

function legend(ctx, series, x, y) {
  ctx.font = '12px system-ui';
  let yy = y;
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.setLineDash(s.dash ? [6, 4] : []);
    ctx.beginPath(); ctx.moveTo(x, yy); ctx.lineTo(x + 18, yy); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = FG; ctx.fillText(s.name, x + 24, yy + 4);
    yy += 16;
  }
}

export function linePlot(canvas, series, { xlabel = '', ylabel = '', title = '', yfloor = null } = {}) {
  const { ctx, w, h } = setup(canvas);
  const m = { l: 56, r: 16, t: 28, b: 40 };
  ctx.font = '12px system-ui';
  if (!series.length) {
    ctx.fillStyle = AXIS; ctx.fillText('No data yet', w / 2 - 30, h / 2); return;
  }
  let [x0, x1] = extent(series, 'x'); let [y0, y1] = extent(series, 'y');
  if (yfloor !== null) y0 = Math.max(y0, y1 - yfloor);
  if (x1 === x0) { x0 -= 1; x1 += 1; }
  const pad = (y1 - y0) * 0.05 || 1; y0 -= pad; y1 += pad;
  const X = (v) => m.l + (v - x0) / (x1 - x0) * (w - m.l - m.r);
  const Y = (v) => h - m.b - (v - y0) / (y1 - y0) * (h - m.t - m.b);
  // grid + ticks
  ctx.strokeStyle = GRID; ctx.fillStyle = AXIS; ctx.lineWidth = 1;
  for (const t of niceTicks(x0, x1, 8).ticks) {
    ctx.beginPath(); ctx.moveTo(X(t), m.t); ctx.lineTo(X(t), h - m.b); ctx.stroke();
    ctx.fillText(String(t), X(t) - 10, h - m.b + 16);
  }
  for (const t of niceTicks(y0, y1, 6).ticks) {
    ctx.beginPath(); ctx.moveTo(m.l, Y(t)); ctx.lineTo(w - m.r, Y(t)); ctx.stroke();
    ctx.fillText(String(t), 6, Y(t) + 4);
  }
  ctx.strokeStyle = AXIS; ctx.strokeRect(m.l, m.t, w - m.l - m.r, h - m.t - m.b);
  ctx.fillText(xlabel, w / 2 - 20, h - 8);
  ctx.save(); ctx.translate(14, h / 2 + 20); ctx.rotate(-Math.PI / 2); ctx.fillText(ylabel, 0, 0); ctx.restore();
  ctx.fillStyle = FG; ctx.font = '13px system-ui'; ctx.fillText(title, m.l, 18);
  // data
  ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); ctx.clip();
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.setLineDash(s.dash ? [6, 4] : []);
    ctx.beginPath(); let pen = false;
    for (let i = 0; i < s.x.length; i++) {
      const yv = s.y[i];
      if (yv === null || !Number.isFinite(yv)) { pen = false; continue; }
      const px = X(s.x[i]), py = Y(Math.max(yv, y0));
      if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
    }
    ctx.stroke();
    if (s.markers) { ctx.fillStyle = s.color; for (let i = 0; i < s.x.length; i++) if (Number.isFinite(s.y[i])) { ctx.beginPath(); ctx.arc(X(s.x[i]), Y(s.y[i]), 3, 0, 7); ctx.fill(); } }
  }
  ctx.restore(); ctx.setLineDash([]);
  legend(ctx, series, w - m.r - 190, m.t + 14);
  canvas._plot = { X, Y, x0, x1, y0, y1, m, series };
}

// angle in degrees (0 = +x / nose, CCW), radius in dB
export function polarPlot(canvas, series, { title = '', range = 50 } = {}) {
  const { ctx, w, h } = setup(canvas);
  ctx.font = '12px system-ui';
  if (!series.length) { ctx.fillStyle = AXIS; ctx.fillText('No data yet', w / 2 - 30, h / 2); return; }
  const [, ymax0] = extent(series, 'y');
  const ymax = Math.ceil(ymax0 / 5) * 5, ymin = ymax - range;
  const cx = w / 2, cy = h / 2 + 8, R = Math.min(w, h) / 2 - 36;
  const r = (v) => Math.max(0, (Math.max(v, ymin) - ymin) / (ymax - ymin)) * R;
  ctx.strokeStyle = GRID; ctx.fillStyle = AXIS;
  for (let k = 0; k <= 5; k++) {
    const rr = R * k / 5; ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillText(`${(ymin + (ymax - ymin) * k / 5).toFixed(0)}`, cx + 3, cy - rr - 2);
  }
  for (let a = 0; a < 360; a += 30) {
    const t = a * Math.PI / 180;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + R * Math.cos(t), cy - R * Math.sin(t)); ctx.stroke();
    ctx.fillText(`${a}°`, cx + (R + 14) * Math.cos(t) - 10, cy - (R + 14) * Math.sin(t) + 4);
  }
  ctx.fillStyle = FG; ctx.font = '13px system-ui'; ctx.fillText(title + ' (dBsm)', 12, 18);
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.5; ctx.setLineDash(s.dash ? [6, 4] : []);
    ctx.beginPath(); let pen = false;
    for (let i = 0; i < s.x.length; i++) {
      if (!Number.isFinite(s.y[i])) { pen = false; continue; }
      const t = s.x[i] * Math.PI / 180, rr = r(s.y[i]);
      const px = cx + rr * Math.cos(t), py = cy - rr * Math.sin(t);
      if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  legend(ctx, series, w - 200, 40);
  canvas._plot = null;
}

// hover readout for line plots
export function attachHover(canvas, redraw) {
  canvas.addEventListener('mousemove', (ev) => {
    const p = canvas._plot; if (!p) return;
    redraw();
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const xv = p.x0 + (mx - p.m.l) / (rect.width - p.m.l - p.m.r) * (p.x1 - p.x0);
    if (xv < p.x0 || xv > p.x1) return;
    const ctx = canvas.getContext('2d');
    ctx.strokeStyle = '#5b6b7a'; ctx.beginPath(); ctx.moveTo(mx, p.m.t); ctx.lineTo(mx, rect.height - p.m.b); ctx.stroke();
    const lines = [`x = ${xv.toFixed(2)}`];
    for (const s of p.series) {
      let bi = 0, bd = Infinity;
      for (let i = 0; i < s.x.length; i++) { const d = Math.abs(s.x[i] - xv); if (d < bd) { bd = d; bi = i; } }
      if (Number.isFinite(s.y[bi])) lines.push(`${s.name}: ${s.y[bi].toFixed(2)}`);
    }
    ctx.font = '12px system-ui';
    const bw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 12;
    const bx = Math.min(mx + 10, rect.width - bw - 4);
    ctx.fillStyle = 'rgba(22,28,35,.92)'; ctx.fillRect(bx, p.m.t + 4, bw, lines.length * 15 + 8);
    ctx.fillStyle = '#d7dee6'; lines.forEach((l, i) => ctx.fillText(l, bx + 6, p.m.t + 18 + i * 15));
  });
  canvas.addEventListener('mouseleave', redraw);
}
