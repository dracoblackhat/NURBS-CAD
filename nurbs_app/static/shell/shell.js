// Shell: one navigation bar, each tool in its own frame so it keeps its state while you switch.
const nav = document.getElementById('nav');
const frames = document.getElementById('frames');
const notice = document.getElementById('notice');
const popout = document.getElementById('popout');
let tools = [];

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(k);
  return e;
}

function show(id) {
  const tool = tools.find((t) => t.id === id) || tools[0];
  if (!tool) return;
  for (const a of nav.querySelectorAll('a')) a.classList.toggle('active', a.dataset.id === tool.id);
  for (const f of frames.children) f.classList.remove('active');
  document.title = `${tool.title} · NURBS-CAD`;
  popout.href = tool.path;
  popout.hidden = !tool.available;
  if (!tool.available) {
    notice.replaceChildren(
      el('strong', { textContent: `${tool.title} could not be loaded on this machine.` }),
      el('code', { textContent: tool.error || 'unknown error' }),
      el('span', { textContent: 'Install the missing package in the same environment and restart the server.' }));
    notice.hidden = false;
    return;
  }
  notice.hidden = true;
  let f = frames.querySelector(`iframe[data-id="${tool.id}"]`);
  if (!f) {
    f = el('iframe', { src: tool.path, title: tool.title });
    f.dataset.id = tool.id;
    frames.append(f);
  }
  f.classList.add('active');
}

function route() {
  show((location.hash.match(/^#\/([a-z]+)/) || [])[1] || 'cad');
}

function askToken() {
  const input = el('input', { type: 'password', placeholder: 'access token', autofocus: true });
  const go = () => { location.href = `/login?token=${encodeURIComponent(input.value.trim())}`; };
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
  const btn = el('button', { textContent: 'Sign in' });
  btn.addEventListener('click', go);
  notice.replaceChildren(el('strong', { textContent: 'This server needs its access token.' }), input, btn);
  notice.hidden = false;
}

async function start() {
  const r = await fetch('/api/platform/tools');
  if (r.status === 401) return askToken();
  const info = await r.json();
  tools = info.tools;
  let group = null;
  for (const t of tools) {
    if (t.group !== group) { group = t.group; nav.append(el('span', { className: 'group', textContent: group })); }
    const a = el('a', { href: `#/${t.id}`, textContent: t.title, title: t.available ? t.description : `Not available: ${t.error}` });
    a.dataset.id = t.id;
    if (!t.available) a.classList.add('off');
    nav.append(a);
  }
  const ext = document.getElementById('externals');
  for (const [key, label] of [['calculix', 'CalculiX'], ['openfoam', 'OpenFOAM'], ['gmsh', 'Gmsh']]) {
    const v = info.externals[key];
    const s = el('span', { title: v ? `${label}: ${v === true ? 'installed' : v}` : `${label} not found; tools that need it fall back or report it` },
      el('i'), label);
    if (v) s.classList.add('on');
    ext.append(s);
  }
  // a tool can ask the shell to switch, e.g. after "send to RCS"
  window.addEventListener('message', (e) => {
    if (e.origin === location.origin && e.data && e.data.type === 'nurbs-cad:open') {
      const f = frames.querySelector(`iframe[data-id="${e.data.tool}"]`);
      if (f && e.data.reload) f.remove();
      location.hash = `#/${e.data.tool}`;
      route();
    }
  });
  window.addEventListener('hashchange', route);
  route();
}

start().catch((e) => {
  notice.replaceChildren(el('strong', { textContent: 'The server did not answer.' }), el('code', { textContent: String(e) }));
  notice.hidden = false;
});
