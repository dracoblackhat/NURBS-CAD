// Live 2D meridional section: stream channels, walls, blade rows, stations.
const NS = 'http://www.w3.org/2000/svg';
const ROW = { fan: '#3d6fa5', hpc: '#5a9bd4', hpt: '#d9622b', lpt: '#e0a030' };

function node(tag, attrs, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}

// flow: response.flowpath of /api/propulsion/solve; highlight: stream key or 'all'
export function drawMeridional(svg, flow, highlight = 'all') {
  const W = svg.clientWidth || 800, H = svg.clientHeight || 400;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const e = flow.extent, pad = 34;
  const k = Math.min((W - 2 * pad) / (e.x_max - e.x_min), (H - 2 * pad) / (2 * e.r_max));
  const x0 = (W - k * (e.x_max - e.x_min)) / 2, yc = H / 2;
  const P = (pts, sign) => pts.map(([x, r]) => `${(x0 + k * (x - e.x_min)).toFixed(1)},${(yc - sign * k * r).toFixed(1)}`).join(' ');
  node('line', { x1: x0 - 14, x2: W - x0 + 14, y1: yc, y2: yc, stroke: '#3a4658', 'stroke-dasharray': '9 4 2 4' }, svg);
  for (const sign of [1, -1]) {
    const g = node('g', { opacity: sign > 0 ? 1 : 0.45 }, svg);
    for (const [key, s] of Object.entries(flow.streams))
      for (const pg of s.polygons)
        node('polygon', { points: P(pg, sign), fill: s.color, 'data-stream': key,
          opacity: highlight === 'all' ? 0.42 : highlight === key ? 0.8 : 0.1 }, g);
    for (const w of flow.walls)
      node('polygon', { points: P(w.loop, sign), fill: w.name === 'combustor_liner' ? '#b5532a' : '#c5ccd6',
        stroke: '#0f1318', 'stroke-width': 0.5 }, g).appendChild(Object.assign(document.createElementNS(NS, 'title'), { textContent: w.name }));
    for (const b of flow.blades) {
      const q = node('polygon', { points: P(b.quad, sign), fill: ROW[b.component], opacity: b.kind === 'rotor' ? 0.95 : 0.55,
        stroke: b.blisk ? '#ffffff' : 'none', 'stroke-width': b.blisk ? 1.2 : 0 }, g);
      q.appendChild(Object.assign(document.createElementNS(NS, 'title'), { textContent: b.name + (b.blisk ? ' (blisk)' : '') + (b.shroud ? ' (tip shroud)' : '') }));
    }
  }
  for (const st of flow.stations) {
    const x = x0 + k * (st.x - e.x_min);
    node('line', { x1: x, x2: x, y1: yc - k * st.r_tip - 4, y2: yc - k * st.r_tip - 13, stroke: '#8a96a6' }, svg);
    node('text', { x, y: yc - k * st.r_tip - 16, 'text-anchor': 'middle' }, svg).textContent = st.name;
  }
  // scale bar
  const len = [0.1, 0.2, 0.5, 1, 2].find(v => v * k > 70) || 2;
  node('line', { x1: W - pad - len * k, x2: W - pad, y1: H - 16, y2: H - 16, stroke: '#8a96a6', 'stroke-width': 2 }, svg);
  node('text', { x: W - pad - len * k / 2, y: H - 22, 'text-anchor': 'middle' }, svg).textContent = `${len} m`;
}
