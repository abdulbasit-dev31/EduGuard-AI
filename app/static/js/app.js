// app.js: the application shell. Builds the side menu, routes between the start page and the
// eight screens (#/home, #/predict, #/compare, ...), keeps every screen mounted once (state
// survives switching), polls /health, and owns the global keyboard shortcuts.
//
// Every screen but the start page exists in two versions, chosen with the switch in the menu
// (or key D):
//   Easy    app/static/js/easy/<id>.js    plain words and big results; the default
//   Expert  app/static/js/views/<id>.js   every metric, table, code reference and raw request
//
// Both follow one contract:
//   export default {
//     async mount(root, ctx) {...},   // build the DOM once into root (a div.page)
//     show(params) {...},             // optional; called each time the screen becomes visible
//     hide() {...},                   // optional
//   }
//   ctx = {id, params, navigate(id, params), isActive()}
// URL parameters (e.g. #/predict?sample=borderline) arrive in ctx.params and show(params).

import { h, mount, icon, brandMark, toast, typingTarget, fmt, alertBox, panel } from './dom.js';
import { startHelp, hide as hideHint } from './help.js';
import { api } from './api.js';
import { store } from './store.js';

// label is the plain name in the menu; expert is the technical name of the same screen.
// The order is the order of the keys 1 to 8; more: listed under "Learn more".
export const VIEWS = [
  { id: 'predict', icon: 'user', label: 'Check a student', expert: 'Predict', tip: 'Click one student and see what may happen.' },
  { id: 'compare', icon: 'scale', label: 'Ask 5 AIs', expert: 'Compare models', tip: 'Five different AIs look at the same student. Do they agree?' },
  { id: 'batch', icon: 'users', label: 'Check a class', expert: 'Batch CSV', tip: 'Give it a list of students and see who needs help first.' },
  { id: 'benchmarks', icon: 'target', more: true, label: 'How good is it?', expert: 'Benchmarks', tip: 'How often it is right, and where it makes mistakes.' },
  { id: 'ablation', icon: 'layers', more: true, label: 'Parts of the AI', expert: 'Ablation study', tip: 'Take one part of the AI away and see what changes.' },
  { id: 'architecture', icon: 'sliders', more: true, label: 'How it works', expert: 'Architecture & audit', tip: 'From a student’s details to the answer, in five steps.' },
  { id: 'stress', icon: 'shield', more: true, label: 'Try to break it', expert: 'Stress test', tip: 'Send broken files and strange numbers. It should explain the problem, not crash.' },
  { id: 'system', icon: 'server', more: true, label: 'Behind the scenes', expert: 'System & API', tip: 'What happens when you press a button, and how fast it is.' },
];
// The start page is the same for everybody.
const HOME = { id: 'home', icon: 'home', label: 'Home', expert: 'Home', tip: 'The start page.', single: true };
const ALL = [HOME, ...VIEWS];

const isExpert = () => document.body.classList.contains('detail');
const nameOf = (view) => (isExpert() ? view.expert : view.label);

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
  return { id: ALL.some((v) => v.id === id) ? id : HOME.id, params: new URLSearchParams(query || '') };
}

function viewError(root, view, err) {
  console.error(err);
  const message = err?.message || String(err);
  root.dataset.viewError = message;
  window.__viewErrors.push({ view: view.id, message });
  mount(root,
    h('header.page-head', h('div', h('h1.title', nameOf(view)))),
    alertBox({
      kind: 'error',
      title: 'This screen could not be drawn',
      message: err?.code === 'network' ? err.message : `${message}. The rest of the app still works.`,
      meta: err?.status ? `HTTP ${err.status} \u00b7 ${err.code}` : 'client error',
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => location.reload() }, icon('refresh', 16), 'Reload page')],
    }));
}

async function ensure(view, key, params) {
  let inst = instances.get(key);
  if (inst) return inst;
  const expert = isExpert() && !view.single;
  const root = h('div.page.view-enter', { class: expert ? null : 'easy', 'data-view': expert ? view.id : null, 'data-screen': key });
  document.getElementById('views').append(root);
  inst = { root, module: null };
  inst.ready = (async () => {
    try {
      const mod = await import(`./${expert ? 'views' : 'easy'}/${view.id}.js`);
      inst.module = mod.default;
      await inst.module.mount(root, {
        id: view.id,
        params,
        navigate,
        isActive: () => current === key,
      });
      root.dataset.ready = 'true';
    } catch (err) {
      inst.module = null;
      viewError(root, view, err);
    }
  })();
  instances.set(key, inst);
  return inst;
}

async function route() {
  const { id, params } = parseHash();
  const view = ALL.find((v) => v.id === id);
  const key = `${isExpert() && !view.single ? 'expert' : 'easy'}:${id}`;
  if (params.get('presenter') === '1') setPresenter(true);
  hideHint();
  closeMenu();
  const previous = current;
  current = key;
  for (const [k, inst] of instances) inst.root.hidden = k !== key;
  if (previous && previous !== key) {
    try { instances.get(previous)?.module?.hide?.(); } catch (err) { console.error(err); }
  }
  document.querySelectorAll('.nav a').forEach((a) => {
    const active = a.dataset.view === id;
    a.classList.toggle('active', active);
    if (active) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  if (view.more) openMore(true);
  document.title = view === HOME ? 'EduGuard AI' : `${nameOf(view)} · EduGuard AI`;
  const inst = await ensure(view, key, params);
  inst.root.hidden = current !== key;
  await inst.ready;
  if (current !== key) return;
  try { inst.module?.show?.(params); } catch (err) { console.error(err); }
  if (previous !== key) window.scrollTo({ top: 0 });
}

// ---------------------------------------------------------------- presenter mode
function setPresenter(on) {
  document.body.classList.toggle('presenter', on);
  try { localStorage.setItem('eduguard.presenter', on ? '1' : '0'); } catch { /* ignore */ }
  const b = document.getElementById('presenter-toggle');
  if (b) b.setAttribute('aria-pressed', String(on));
}

// ---------------------------------------------------------------- easy / expert
// Expert screens are only ever shown with body.detail set, so their .tech parts are visible;
// 'detailchange' lets one that is already mounted redraw at that level.
function setExpert(on, { reroute = true } = {}) {
  document.body.classList.toggle('detail', on);
  try { localStorage.setItem('eduguard.detail', on ? '1' : '0'); } catch { /* ignore */ }
  document.querySelectorAll('.level button').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.level === 'expert') === on)));
  document.querySelectorAll('.nav a').forEach((a) => {
    a.querySelector('.nav-name').textContent = nameOf(ALL.find((v) => v.id === a.dataset.view));
  });
  if (on) {
    openMore(true);
    window.dispatchEvent(new CustomEvent('detailchange', { detail: on }));
  }
  if (reroute) route();
}

// ---------------------------------------------------------------- side menu
function closeMenu() {
  document.body.classList.remove('menu-open');
  document.querySelector('.menu-button')?.setAttribute('aria-expanded', 'false');
}

// The five "Learn more" screens stay folded away until somebody wants them.
function openMore(open) {
  document.getElementById('nav-more').hidden = !open;
  document.querySelector('.nav-fold').setAttribute('aria-expanded', String(open));
}

function buildRail() {
  const rail = document.getElementById('rail');
  const item = (v) => h('a', { href: `#/${v.id}`, 'data-view': v.id, 'data-tip': v.tip },
    icon(v.icon, 19), h('span.nav-name', v.label), v !== HOME && h('span.key.tech', String(VIEWS.indexOf(v) + 1)));
  const menuButton = h('button.menu-button', {
    type: 'button', 'aria-expanded': 'false', 'aria-controls': 'rail-menu',
    onclick: () => menuButton.setAttribute('aria-expanded', String(document.body.classList.toggle('menu-open'))),
  }, icon('menu', 20), 'Menu');
  mount(rail,
    h('div.rail-top',
      h('a.brand', { href: '#/home', 'data-tip': 'EduGuard AI|Finds students who may drop out, early enough to help them.' },
        brandMark(34, { light: false }),
        h('div', h('div.brand-name', 'EduGuard', h('span', 'AI')), h('div.brand-sub', 'Helping students finish'))),
      menuButton),
    h('div.rail-menu', { id: 'rail-menu' },
      h('nav.nav', { 'aria-label': 'Screens' },
        ALL.filter((v) => !v.more).map(item),
        h('button.nav-fold', { type: 'button', 'aria-expanded': 'false', 'aria-controls': 'nav-more', onclick: () => openMore(document.getElementById('nav-more').hidden) }, 'Learn more', icon('fold', 16)),
        h('div', { id: 'nav-more', hidden: true }, VIEWS.filter((v) => v.more).map(item))),
      h('div.rail-foot',
        h('div.level', { role: 'group', 'aria-label': 'Easy or expert view' },
          h('button', { type: 'button', 'data-level': 'easy', 'aria-pressed': 'true', 'data-tip': 'Easy view|Simple words and big results.', onclick: () => setExpert(false) }, 'Easy'),
          h('button', { type: 'button', 'data-level': 'expert', 'aria-pressed': 'false', 'data-tip': 'Expert view|Every number, table and code detail, for teachers and examiners.', onclick: () => setExpert(true) }, 'Expert')),
        h('div.rail-tools',
          h('button', { type: 'button', id: 'presenter-toggle', 'aria-pressed': 'false', 'data-tip': 'Big text|Makes everything larger, for a projector.', onclick: () => setPresenter(!document.body.classList.contains('presenter')) }, icon('text', 17), 'Big text'),
          h('button', { type: 'button', 'data-tip': 'Help|How to use this app, and the keyboard shortcuts.', onclick: () => helpSheet() }, icon('help', 17), 'Help')),
        h('div.status-line', { tabindex: '0', 'data-tip': 'Connection|Green means the models are ready to answer.' },
          h('span.pulse.wait', { id: 'status-dot' }), h('span', { id: 'status-text' }, 'Connecting…')),
        h('div.rail-meta.tech', { id: 'status-meta' }))));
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
    text.textContent = ok ? 'Ready' : 'Models not loaded';
    mount(meta,
      h('div', 'Loaded ', h('b', hl.load_count === 1 ? 'once' : `${hl.load_count}\u00d7`), ` at ${fmt.time(hl.loaded_at)}`),
      h('div', 'Start-up ', h('b', `${(hl.startup_ms / 1000).toFixed(1)} s`), ' \u00b7 up ', h('b', uptime(hl.uptime_s))));
    if (online === false) toast('Connection to the server restored.', 'ok');
    online = true;
    document.getElementById('offline-banner')?.remove();
  } catch {
    dot.className = 'pulse bad';
    text.textContent = 'No connection';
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

// ---------------------------------------------------------------- help and shortcuts
function helpSheet() {
  if (document.querySelector('.sheet')) return;
  const keys = [
    ['0', 'Start page'],
    ['1 – 8', 'Open a screen from the menu'],
    ['D', 'Switch between easy and expert'],
    ['P', 'Big text'],
    ['?', 'This help'],
    ['Esc', 'Close'],
  ];
  const expertKeys = [
    ['Ctrl + Enter', 'Predict now (Predict); run again (Compare)'],
    ['L', 'Live re-prediction on / off (Predict)'],
    ['E', 'SHAP for every selected model on / off (Compare)'],
    ['A – E', 'Switch ablation variant (Ablation study)'],
    ['T, ← →', 'Trace a real student; step through blocks (Architecture)'],
    ['R', 'Run every prepared case (Stress test)'],
  ];
  const opener = document.activeElement;
  let sheet = null;
  const close = () => { sheet.remove(); opener?.focus?.(); };
  const closeButton = h('button.btn.btn-sm', { type: 'button', onclick: close }, 'Close');
  sheet = h('div.sheet', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Help' },
    panel({
      title: 'How to use this app',
      actions: [closeButton],
      body: [
        h('ol.help-steps',
          h('li', h('b', 'Click a student'), ' or give it a class file.'),
          h('li', h('b', 'Read the answer.'), ' Red: may drop out. Yellow: needs more time. Green: will likely graduate.'),
          h('li', h('b', 'Point at anything'), ' to see what it means. On a phone, tap the ? signs.')),
        h('p.help-note', 'The answer is a guess from past students. A person should always make the final decision.'),
        h('p.help-note', 'The students in the photos and drawings have nothing to do with the data. Photos: COMSATS Abbottabad by Majidiqbalwiki (CC BY-SA 3.0); the others are in the public domain.'),
        h('table.table.compact', h('tbody', (isExpert() ? [...keys, ...expertKeys] : keys).map(([k, d]) => h('tr', h('td', h('kbd', k)), h('td', d)))))],
    }));
  sheet.addEventListener('click', (e) => { if (e.target === sheet) close(); });
  sheet.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  document.body.append(sheet);
  closeButton.focus();
}

function onKey(evt) {
  if (evt.key === 'Escape') closeMenu();
  if (typingTarget(evt) || evt.altKey || evt.ctrlKey || evt.metaKey) return;
  if (/^[0-8]$/.test(evt.key)) {
    evt.preventDefault();
    navigate(ALL[Number(evt.key)].id);
  } else if (evt.key === 'd' || evt.key === 'D') {
    setExpert(!isExpert());
  } else if (evt.key === 'p' || evt.key === 'P') {
    setPresenter(!document.body.classList.contains('presenter'));
  } else if (evt.key === '?') {
    helpSheet();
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
startHelp();
try { setPresenter(localStorage.getItem('eduguard.presenter') === '1'); } catch { /* ignore */ }
let expertSaved = false;
try { expertSaved = localStorage.getItem('eduguard.detail') === '1'; } catch { /* ignore */ }
setExpert(expertSaved, { reroute: false });
store.restore();
window.addEventListener('hashchange', route);
document.addEventListener('keydown', onKey);
route();
pollHealth();
setInterval(pollHealth, 12000);
