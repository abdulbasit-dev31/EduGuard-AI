// app.js: the application shell. Builds the left rail, routes between the eight
// views (#/predict, #/compare, ...), keeps every view mounted once (state survives
// switching), polls /health, and owns the global keyboard shortcuts.
//
// View module contract (app/static/js/views/<id>.js):
//   export default {
//     async mount(root, ctx) {...},   // build the DOM once into root (a div.page)
//     show(params) {...},             // optional; called each time the view becomes visible
//     hide() {...},                   // optional
//   }
//   ctx = {id, params, navigate(id, params), isActive()}
// URL parameters (e.g. #/predict?sample=borderline) arrive in ctx.params and show(params).

import { h, mount, append, icon, brandMark, toast, typingTarget, fmt, alertBox, panel } from './dom.js';
import { api } from './api.js';
import { store } from './store.js';

export const VIEWS = [
  { id: 'predict', num: '01', label: 'Predict', section: 'Live model', hint: 'One student, live inference' },
  { id: 'compare', num: '02', label: 'Compare models', section: 'Live model', hint: 'Same input, five models' },
  { id: 'batch', num: '03', label: 'Batch CSV', section: 'Live model', hint: 'Upload a file of students' },
  { id: 'benchmarks', num: '04', label: 'Benchmarks', section: 'Evidence', hint: 'Test-set metrics and curves' },
  { id: 'ablation', num: '05', label: 'Ablation study', section: 'Evidence', hint: 'What each component adds' },
  { id: 'architecture', num: '06', label: 'Architecture & audit', section: 'Evidence', hint: 'Tensor flow and code map' },
  { id: 'stress', num: '07', label: 'Stress test', section: 'Defense', hint: 'Bad files, outliers, toggles' },
  { id: 'system', num: '08', label: 'System & API', section: 'Defense', hint: 'Serving architecture, health' },
];

const instances = new Map();
let current = null;
window.__viewErrors = [];
window.__errors = [];

export function navigate(id, params) {
  const query = params && Object.keys(params).length ? `?${new URLSearchParams(params)}` : '';
  const target = `#/${id}${query}`;
  if (location.hash === target) route();
  else location.hash = target;
}

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const [id, query] = raw.split('?');
  return { id: VIEWS.some((v) => v.id === id) ? id : 'predict', params: new URLSearchParams(query || '') };
}

function viewError(root, view, err) {
  console.error(err);
  const message = err?.message || String(err);
  root.dataset.viewError = message;
  window.__viewErrors.push({ view: view.id, message });
  mount(root,
    h('header.page-head', h('div', h('div.eyebrow', h('b', view.num), ` \u00b7 ${view.section}`), h('h1.title', view.label))),
    alertBox({
      kind: 'error',
      title: 'This screen could not be drawn',
      message: err?.code === 'network' ? err.message : `${message}. The rest of the app still works.`,
      meta: err?.status ? `HTTP ${err.status} \u00b7 ${err.code}` : 'client error',
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => location.reload() }, icon('refresh', 16), 'Reload page')],
    }));
}

async function ensure(view, params) {
  let inst = instances.get(view.id);
  if (inst) return inst;
  const root = h('div.page.view-enter', { 'data-view': view.id });
  document.getElementById('views').append(root);
  inst = { root, module: null };
  inst.ready = (async () => {
    try {
      const mod = await import(`./views/${view.id}.js`);
      inst.module = mod.default;
      await inst.module.mount(root, {
        id: view.id,
        params,
        navigate,
        isActive: () => current === view.id,
      });
      root.dataset.ready = 'true';
    } catch (err) {
      inst.module = null;
      viewError(root, view, err);
    }
  })();
  instances.set(view.id, inst);
  return inst;
}

async function route() {
  const { id, params } = parseHash();
  const view = VIEWS.find((v) => v.id === id);
  if (params.get('presenter') === '1') setPresenter(true);
  const previous = current;
  current = id;
  for (const [key, inst] of instances) inst.root.hidden = key !== id;
  if (previous && previous !== id) {
    try { instances.get(previous)?.module?.hide?.(); } catch (err) { console.error(err); }
  }
  document.querySelectorAll('.nav a').forEach((a) => {
    const active = a.dataset.view === id;
    a.classList.toggle('active', active);
    if (active) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  document.title = `${view.label} \u00b7 EduGuard AI`;
  const inst = await ensure(view, params);
  inst.root.hidden = current !== id;
  await inst.ready;
  if (current !== id) return;
  try { inst.module?.show?.(params); } catch (err) { console.error(err); }
  if (previous !== id) window.scrollTo({ top: 0 });
}

// ---------------------------------------------------------------- presenter mode
function setPresenter(on) {
  document.body.classList.toggle('presenter', on);
  try { localStorage.setItem('eduguard.presenter', on ? '1' : '0'); } catch { /* ignore */ }
  const b = document.getElementById('presenter-toggle');
  if (b) b.setAttribute('aria-pressed', String(on));
}

// ---------------------------------------------------------------- simple / detailed
// Simple hides everything marked .tech (timings, parameter counts, code references,
// raw JSON). Views that build different content per level listen for 'detailchange'.
function setDetail(on) {
  document.body.classList.toggle('detail', on);
  try { localStorage.setItem('eduguard.detail', on ? '1' : '0'); } catch { /* ignore */ }
  document.querySelectorAll('.level button').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.level === 'detail') === on)));
  window.dispatchEvent(new CustomEvent('detailchange', { detail: on }));
}

// ---------------------------------------------------------------- rail
function buildRail() {
  const rail = document.getElementById('rail');
  const sections = [...new Set(VIEWS.map((v) => v.section))];
  mount(rail,
    h('a.brand', { href: '#/predict', 'aria-label': 'EduGuard AI home' },
      brandMark(30),
      h('div', h('div.brand-name', 'EduGuard', h('span', 'AI')), h('div.brand-sub', 'Student outcome early warning'))),
    h('nav.nav', { 'aria-label': 'Screens' }, sections.map((section) => [
      h('div.nav-label', section),
      VIEWS.filter((v) => v.section === section).map((v, i) => h('a', { href: `#/${v.id}`, 'data-view': v.id, title: v.hint },
        h('span.idx', v.num), h('span', v.label), h('span.key.tech', String(VIEWS.indexOf(v) + 1)))),
    ])),
    h('div.nav-label', { style: { padding: '16px 22px 6px' } }, 'Detail'),
    h('div.level', { role: 'group', 'aria-label': 'Level of detail' },
      h('button', { type: 'button', 'data-level': 'simple', 'aria-pressed': 'true', title: 'Only the essentials (D)', onclick: () => setDetail(false) }, 'Simple'),
      h('button', { type: 'button', 'data-level': 'detail', 'aria-pressed': 'false', title: 'Timings, parameters, code references and raw API data (D)', onclick: () => setDetail(true) }, 'Detailed')),
    h('div.rail-foot',
      h('div.status-line', h('span.pulse.wait', { id: 'status-dot' }), h('span', { id: 'status-text' }, 'Connecting\u2026')),
      h('div.rail-meta.tech', { id: 'status-meta' }),
      h('div.rail-tools',
        h('button', { type: 'button', id: 'presenter-toggle', 'aria-pressed': 'false', title: 'Larger type for the projector (P)', onclick: () => setPresenter(!document.body.classList.contains('presenter')) }, 'Presenter'),
        h('button', { type: 'button', title: 'Keyboard shortcuts (?)', onclick: () => shortcutSheet() }, 'Shortcuts')),
      h('div.rail-team', 'AIC380 Deep Learning \u00b7 Lab Terminal', h('br'), 'release v3.0-terminal')));
}

let online = null;

async function pollHealth() {
  const dot = document.getElementById('status-dot');
  const text = document.getElementById('status-text');
  const meta = document.getElementById('status-meta');
  try {
    const hl = await api.get('/health', { quiet: true, timeout: 8000 });
    const ok = hl.status === 'ok';
    dot.className = `pulse${ok ? '' : ' bad'}`;
    text.textContent = ok ? `${hl.models_loaded} models live` : 'Models not loaded';
    mount(meta,
      h('div', 'Loaded ', h('b', hl.load_count === 1 ? 'once' : `${hl.load_count}\u00d7`), ` at ${fmt.time(hl.loaded_at)}`),
      h('div', 'Start-up ', h('b', `${(hl.startup_ms / 1000).toFixed(1)} s`), ' \u00b7 up ', h('b', uptime(hl.uptime_s))));
    if (online === false) toast('Connection to the server restored.', 'ok');
    online = true;
    document.getElementById('offline-banner')?.remove();
  } catch {
    dot.className = 'pulse bad';
    text.textContent = 'Server offline';
    if (online !== false) {
      const main = document.getElementById('main');
      if (!document.getElementById('offline-banner')) {
        main.prepend(h('div.banner', { id: 'offline-banner', role: 'alert' }, icon('alert', 18),
          h('span', h('b', 'The server is not responding. '), 'Charts already on screen still work; live predictions resume when "python app/run.py" is running again.')));
      }
    }
    online = false;
  }
}

function uptime(sec) {
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}

// ---------------------------------------------------------------- shortcuts
function shortcutSheet() {
  if (document.querySelector('.shortcut-sheet')) return;
  const rows = [
    ['1 \u2013 8', 'Open screen 01 \u2013 08'],
    ['Ctrl + Enter', 'Predict now (Predict); re-run (Compare)'],
    ['L', 'Live re-prediction on / off (Predict)'],
    ['E', 'SHAP for every selected model on / off (Compare)'],
    ['A \u2013 E', 'Switch ablation variant (Ablation study)'],
    ['T', 'Trace a real student on / off (Architecture & audit)'],
    ['\u2190 \u2192', 'Step through blocks (Architecture & audit)'],
    ['R', 'Run every prepared case (Stress test)'],
    ['D', 'Simple / detailed view'],
    ['P', 'Presenter mode (larger type)'],
    ['?', 'This list'],
    ['Esc', 'Close; unpin a model (Compare)'],
  ];
  const sheet = h('div.shortcut-sheet', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Keyboard shortcuts' },
    panel({
      title: 'Keyboard shortcuts',
      actions: [h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: () => sheet.remove() }, 'Close')],
      body: h('table.table.compact', h('tbody', rows.map(([k, d]) => h('tr', h('td', h('kbd', k)), h('td', d))))),
    }));
  sheet.addEventListener('click', (e) => { if (e.target === sheet) sheet.remove(); });
  document.body.append(sheet);
}

function onKey(evt) {
  if (evt.key === 'Escape') document.querySelector('.shortcut-sheet')?.remove();
  if (typingTarget(evt) || evt.altKey || evt.ctrlKey || evt.metaKey) return;
  if (/^[1-8]$/.test(evt.key)) {
    evt.preventDefault();
    navigate(VIEWS[Number(evt.key) - 1].id);
  } else if (evt.key === 'd' || evt.key === 'D') {
    setDetail(!document.body.classList.contains('detail'));
  } else if (evt.key === 'p' || evt.key === 'P') {
    setPresenter(!document.body.classList.contains('presenter'));
  } else if (evt.key === '?') {
    shortcutSheet();
  }
}

// ---------------------------------------------------------------- start
window.addEventListener('error', (e) => window.__errors.push(String(e.message)));
window.addEventListener('unhandledrejection', (e) => {
  const reason = e.reason;
  window.__errors.push(String(reason?.message || reason));
  if (reason?.name === 'ApiError') toast(reason.message, 'error', 5000);
});

buildRail();
try { setPresenter(localStorage.getItem('eduguard.presenter') === '1'); } catch { /* ignore */ }
try { setDetail(localStorage.getItem('eduguard.detail') === '1'); } catch { setDetail(false); }
store.restore();
window.addEventListener('hashchange', route);
document.addEventListener('keydown', onKey);
route();
pollHealth();
setInterval(pollHealth, 12000);
