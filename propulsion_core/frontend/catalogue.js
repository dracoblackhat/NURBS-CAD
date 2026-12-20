// Benchmark catalogue browser and section generator playground.
const API = '/api/propulsion/airfoils';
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
const get = async (p, body) => {
  const r = await fetch(API + p, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  return r.json();
};
const NS = 'http://www.w3.org/2000/svg';
const COLORS = ['#4da3ff', '#5fd38d', '#ffb454', '#ff7b72', '#b07cd8'];
const fmt = v => typeof v === 'number' ? (Math.abs(v) >= 1e4 ? v.toExponential(2) : +v.toPrecision(6)) : v;

function plot(svg, shapes, labels) {
  const W = svg.clientWidth || 700, H = svg.clientHeight || 300;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const all = shapes.flat();
  const x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0]));
  const y0 = Math.min(...all.map(p => p[1])), y1 = Math.max(...all.map(p => p[1]));
  const sc = Math.min((W - 40) / (x1 - x0), (H - 40) / (y1 - y0));
  const ox = W / 2 - sc * (x0 + x1) / 2, oy = H / 2 + sc * (y0 + y1) / 2;
  shapes.forEach((xy, k) => {
    const pg = document.createElementNS(NS, 'polygon');
    pg.setAttribute('points', xy.map(([x, y]) => `${(ox + sc * x).toFixed(1)},${(oy - sc * y).toFixed(1)}`).join(' '));
    pg.setAttribute('fill', COLORS[k % COLORS.length] + '33'); pg.setAttribute('stroke', COLORS[k % COLORS.length]); pg.setAttribute('stroke-width', 1.4);
    svg.append(pg);
    if (labels?.[k]) {
      const t = document.createElementNS(NS, 'text');
      t.setAttribute('x', 12); t.setAttribute('y', 18 + 14 * k); t.setAttribute('fill', COLORS[k % COLORS.length]); t.textContent = labels[k];
      svg.append(t);
    }
  });
}

const datum = d => el('tr', {}, el('td', {}, d[0].replaceAll('_', ' ')), el('td', {}, `${fmt(d[1].value)} ${d[1].unit}`),
  el('td', { class: d[1].checked ? 'chk' : 'unchk', title: d[1].source }, d[1].checked ? 'checked' : 'not re-checked'));

const COLS = [['span', 'span', v => (100 * v).toFixed(0) + '%'], ['r_over_rtip', 'r / r tip', v => v.toFixed(3)], ['chord', 'chord mm', v => (1e3 * v).toFixed(2)],
  ['stagger', 'stagger', v => v.toFixed(2)], ['kappa_in', 'κ1', v => v.toFixed(2)], ['kappa_tc', 'κ transition', v => v.toFixed(2)], ['kappa_out', 'κ2', v => v.toFixed(2)],
  ['tc', 't/c', v => v.toFixed(4)], ['le_radius', 'LE radius mm', v => (1e3 * v).toFixed(3)], ['te_radius', 'TE radius mm', v => (1e3 * v).toFixed(3)], ['solidity', 'solidity', v => v.toFixed(3)]];

function rowBlock(kind, t) {
  const st = t.stations, n = st.span.length, mark = (c0, i, c = c0 === 'r_over_rtip' ? 'r_in' : c0 === 'tc' ? 'chord' : c0) => (t.filled[c] || []).includes(i) ? 'unchk' : (t.derived[c] || []).includes(i) ? 'drv' : '';
  const svg = document.createElementNS(NS, 'svg'); svg.id = 'tab-' + kind; svg.setAttribute('class', 'tabplot');
  const rows = [];
  for (let i = n - 1; i >= 0; i--) rows.push(el('tr', {}, COLS.map(([c, , f]) => el('td', { class: mark(c, i) }, st[c][i] == null ? '' : f(st[c][i])))));
  return el('div', {},
    el('h3', {}, `${kind[0].toUpperCase() + kind.slice(1)} blade table (${t.blades} blades)`),
    el('p', { class: 'hint' }, `${t.source}${t.table ? ', Table ' + t.table : ''}. ${t.quality_note}`),
    el('p', { class: t.check.ok ? 'chk' : 'unchk' }, t.check.ok ? `Cross-checks pass on ${t.check.checked_cells} cells (camber against the blade angles, solidity against chord, radius and blade count).` : 'Cross-check: ' + t.check.issues.join('; ')),
    n >= 3 ? el('table', { class: 'stations' }, el('tr', {}, COLS.map(c => el('th', {}, c[1]))), rows) : el('p', { class: 'hint' }, 'Only one station could be read.'),
    n >= 3 ? el('p', { class: 'hint' }, 'Tip at the top. Orange cells were filled along the span, blue cells derived from other columns; the rest are as read from the report.') : '',
    t.sections ? svg : '',
    t.sections ? el('p', { class: 'hint' }, "Sections drawn with this package's MCA generator through the table's angles, chord and thickness.") : '',
    [...t.notes, ...t.corrections].length ? el('ul', { class: 'refs' }, [...t.notes, ...t.corrections].map(x => el('li', {}, x))) : '');
}

function extras(e) {
  const out = [];
  if (e.cascade) out.push(el('h3', {}, 'Cascade'), el('p', {}, `Pitch / chord ${e.cascade.pitch_to_chord}. Exit isentropic Mach ${e.cascade.envelope.exit_mach_isentropic.join(' to ')}, exit Reynolds ${e.cascade.envelope.exit_reynolds.map(v => v.toExponential(1)).join(' to ')} (${e.cascade.envelope.checked ? 'checked' : 'not re-checked'}).`),
    el('p', { class: 'hint' }, e.cascade.coordinates.points ? 'Measured coordinates attached: ' + e.cascade.coordinates.source : e.cascade.coordinates.note));
  if (e.flowpath) out.push(el('h3', {}, 'Flowpath preset'), el('p', {}, `${e.flowpath.stages} stages. Engine fields: ${JSON.stringify(e.flowpath.engine)}.`), el('p', { class: 'hint' }, e.flowpath.note));
  if (e.surrogate) out.push(el('h3', {}, 'CFD data set for benchmarking'), el('p', {}, `${e.surrogate.name} (${e.surrogate.licence}): inputs ${e.surrogate.input_scalars.map(q => q.name).join(', ')}; outputs ${e.surrogate.output_scalars.map(q => q.name).join(', ')}; fields ${e.surrogate.fields.map(q => q.name).join(', ')}.`), el('p', { class: 'hint' }, e.surrogate.note + ' ' + e.surrogate.url));
  return out;
}

async function show(id) {
  const e = await get('/catalogue/' + id);
  const svg = document.createElementNS(NS, 'svg'); svg.id = 'cat-plot';
  const rec = e.reconstruction;
  $('#detail').replaceChildren(
    el('h2', {}, e.name), el('p', { class: 'hint' }, e.application),
    el('div', { class: 'cols' },
      el('div', {}, el('h3', {}, 'Design data'), el('table', {}, el('tr', {}, el('th', {}, ''), el('th', {}, 'Value'), el('th', {}, 'Source check')), Object.entries(e.design).map(datum)),
        el('p', { class: 'hint' }, '"Not re-checked" values are quoted from the open literature and were not compared with the report when the catalogue was written. Hover a flag for the source.')),
      el('div', {}, el('h3', {}, 'Validation benchmarks'),
        e.benchmarks.length ? e.benchmarks.map(b => el('div', {}, el('b', {}, b.name), el('table', {}, Object.entries(b.results).map(datum)), el('p', { class: 'hint' }, b.note))) : el('p', { class: 'hint' }, 'None stored; see the references.'))),
    el('h3', {}, rec ? 'Parametric reconstruction (not the published coordinates)' : 'Geometry'),
    rec ? svg : el('p', { class: 'hint' }, 'Design data only. No reconstruction recipe for this entry.'),
    rec ? el('p', { class: 'hint' }, 'Assumptions: ' + rec.assumptions.join('; ') + '.') : '',
    rec ? el('table', {}, el('tr', {}, el('th', {}, 'Section'), el('th', {}, 'Family'), el('th', {}, 'Mach'), el('th', {}, 'Camber'), el('th', {}, 'Stagger'), el('th', {}, 't/c')),
      rec.sections.map((s, i) => el('tr', {}, el('td', {}, rec.sections.length > 1 ? `${Math.round(100 * i / (rec.sections.length - 1))}% span` : 'cascade'), el('td', {}, s.family), el('td', {}, fmt(+s.mach.toFixed(2))), el('td', {}, fmt(+s.camber.toFixed(1))), el('td', {}, fmt(+s.stagger.toFixed(1))), el('td', {}, fmt(+s.tc.toFixed(3)))))) : '',
    ...Object.entries(e.rows || {}).map(([k, t]) => rowBlock(k, t)),
    extras(e),
    e.notes ? el('p', {}, e.notes) : '',
    el('h3', {}, 'References'), el('ul', { class: 'refs' }, e.references.map(r => el('li', {}, r))));
  for (const [k, t] of Object.entries(e.rows || {})) if (t.sections) plot($('#tab-' + k), t.sections.map(q => q.coordinates), t.sections.map(q => `${Math.round(100 * q.span)}% span`));
  if (rec) plot(svg, rec.sections.map(s => s.coordinates), rec.sections.map((s, i) => rec.sections.length > 1 ? `${Math.round(100 * i / (rec.sections.length - 1))}% ${s.family}` : s.family));
}

const fams = await get('/families');
function playground() {
  const st = { family: 'mca', camber: 15, tc: 0.045, stagger: 50 };
  const svg = document.createElementNS(NS, 'svg'); svg.id = 'cat-plot';
  const info = el('p', { class: 'hint' });
  const draw = async () => {
    const s = await get('/section', { ...st, n: 61 });
    plot(svg, [s.coordinates], [fams.families.find(f => f.id === st.family).label]);
    const p = s.properties;
    info.textContent = `Maximum thickness ${(100 * p.tc_max).toFixed(1)} % at ${(100 * p.x_tmax).toFixed(0)} % chord, leading-edge angle ${p.le_angle.toFixed(1)}°, trailing-edge angle ${p.te_angle.toFixed(1)}°, area ${p.area.toFixed(4)} c².`;
  };
  const num = (k, label, min, max, step) => el('div', { class: 'field' }, el('label', {}, label), el('input', { type: 'range', min, max, step, value: st[k], oninput: e => { st[k] = +e.target.value; draw(); } }));
  $('#detail').replaceChildren(el('h2', {}, 'Section generator'), el('p', { class: 'hint' }, 'The five parametric families used by the engine auto-designer.'),
    el('div', { class: 'cols' }, el('div', {},
      el('div', { class: 'field' }, el('label', {}, 'Family'), el('select', { onchange: e => { st.family = e.target.value; draw(); } }, fams.families.map(f => el('option', { value: f.id, selected: f.id === st.family ? '' : false }, f.label)))),
      num('camber', 'Camber [deg]', -110, 110, 1), num('tc', 'Thickness / chord', 0.02, 0.25, 0.005), num('stagger', 'Stagger [deg]', -70, 70, 1)),
      el('div', {}, el('h3', {}, 'Auto-selection rules'), el('table', {},
        el('tr', {}, el('td', {}, `Inlet Mach below ${fams.rules.naca65_max}`), el('td', {}, 'NACA 65-series')),
        el('tr', {}, el('td', {}, `${fams.rules.naca65_max} to ${fams.rules.cda_max}, or diffusion factor above ${fams.rules.df_cda}`), el('td', {}, 'Controlled diffusion')),
        el('tr', {}, el('td', {}, `${fams.rules.cda_max} to ${fams.rules.dca_max}`), el('td', {}, 'Double circular arc')),
        el('tr', {}, el('td', {}, `Above ${fams.rules.dca_max}`), el('td', {}, 'Multiple circular arc')),
        el('tr', {}, el('td', {}, 'Turbine rows'), el('td', {}, 'Turbine cascade'))))),
    svg, info);
  draw();
}

const cat = await get('/catalogue');
$('#list').replaceChildren(el('h3', {}, 'Tools'), el('div', { class: 'cards' }, el('div', { class: 'card', onclick: playground }, el('b', {}, 'Section generator'), el('small', {}, 'NACA 65, CDA, DCA, MCA, turbine cascade'))),
  el('h3', {}, 'Benchmark rigs and cascades'),
  el('div', { class: 'cards' }, cat.entries.map(e => el('div', { class: 'card', 'data-id': e.id, onclick: () => show(e.id) }, el('b', {}, e.name), el('small', {}, e.application)))));
show(cat.entries[0].id);
