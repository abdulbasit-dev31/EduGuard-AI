// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/system.js.
//
// 08 System & API. How EduGuard AI is served: one uvicorn process runs FastAPI
// (app/main.py), whose lifespan() builds a single ModelRegistry (src/inference.py). The
// registry reads and SHA-256-checks saved_models/ once; every route then answers from
// memory. No training or dataset-loading module is ever imported by the server.
//
// Simple level: four live facts, the serving diagram, the endpoint list (click one to call
// it live), a speed test and the live request log. Detailed level (.tech) adds raw field
// names, file hashes, the never-imported module list, start-up and runtime figures, request
// and response fields, the speed-test breakdown and curl / PowerShell commands.
//
// Live data: GET /health (polled every 5 s ONLY while this screen is visible; the timer
// stops in hide()), GET /models, GET /samples, and api.onCall for every request this tab
// makes. Loaded after the first paint: /openapi.json (request fields), /schema (row cap),
// /stress (batch error codes), /benchmarks (library versions of the offline run).
//
// URL params: ?probe=1 runs the speed test once on load; ?route=compare opens an endpoint
// (any path such as health or predict/batch, or a key like "POST /compare").

import {
  h, s, mount, fmt, icon, tip, bindTip, alertBox, errorAlert, toast, segmented, switchCtl, selectCtl,
  panel, pageHead, caption, emptyState, skeleton, sortableTable, jsonView, copyText, clamp, debounce,
  typingTarget, isDetail, MODEL_KEYS, MODEL_SHORT, HEX, modelColor, classColor, pageTabs, reveal,
} from '../dom.js';
import { linear, chartSvg, axisBottom, niceTicks } from '../charts.js';
import { api } from '../api.js';
import { store } from '../store.js';

// ------------------------------------------------------------------ constants
const POLL_MS = 5000;
const PROBE_SIZES = [20, 50];
const DASH = '—';
const TIMES = '×';
const DOT = '·';
const MINUS = '−';
const LOG_CAP = 300;
const REF_CAP = 40;
const SERVER_CAP = 240;
const TABLE_ROWS = 60;
const REDUCED = typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const LEDE = 'One server loads the saved models once at start-up; every screen then asks it for answers.';

// The routes app/main.py declares. nodes: the diagram boxes a request reaches besides the
// browser and FastAPI. plain: the one line a normal user reads; served: the Detailed answer.
const ROUTES = [
  {
    key: 'POST /predict', method: 'POST', path: '/predict', nodes: ['registry'],
    plain: 'Predict one student with one model.',
    served: 'Validate and encode the record once (SharedArtifacts), then one predictor under MODEL_LOCK; SHAP only when explain is true.',
    schema: 'PredictRequest',
    response: ['model', 'model_name', 'prediction', 'confidence', 'probabilities', 'uncertainty', 'latency_ms', 'latency_breakdown_ms', 'input_fingerprint', 'explanation', 'warnings', 'server_ms'],
  },
  {
    key: 'POST /compare', method: 'POST', path: '/compare', nodes: ['registry'],
    plain: 'Send one student to several models at once.',
    served: 'Validate and encode once, then the same tensor goes to every requested model under MODEL_LOCK.',
    schema: 'CompareRequest',
    response: ['input: fingerprint, warnings, validation_ms, preprocessing_ms', 'results[]', 'agreement', 'server_ms'],
  },
  {
    key: 'POST /predict/batch', method: 'POST', path: '/predict/batch', nodes: ['registry'],
    plain: 'Predict a whole CSV file of students.',
    served: 'parse_csv_bytes, validate every row, encode, then predict_table for the chosen models under MODEL_LOCK.',
    schema: 'Body_predict_batch_predict_batch_post', multipart: true,
    response: ['rows[]', 'summary', 'column_warnings', 'timing_ms', 'file', 'models', 'server_ms'],
  },
  {
    key: 'GET /models', method: 'GET', path: '/models', nodes: ['registry'],
    plain: 'The stored models and their checked weight files.',
    served: 'registry.describe(), plus test metrics parsed from the benchmarks.json bytes held in app.state.',
    response: ['proposed', 'low_confidence_threshold', 'loaded_once_at', 'models[]: key, params, weights, sha256, verified, test_metrics', 'shared_artifacts'],
  },
  {
    key: 'GET /benchmarks', method: 'GET', path: '/benchmarks', nodes: [],
    plain: 'Saved test results behind the Evidence screens.',
    served: 'experiments/dashboard/benchmarks.json, built offline, read once at start-up into app.state and returned unchanged.',
    response: null,
  },
  {
    key: 'GET /health', method: 'GET', path: '/health', nodes: ['registry', 'forbidden'],
    plain: 'Is the server up, and were the models loaded once?',
    served: 'Counters and timings from app.state plus registry metadata; checks sys.modules for the training modules on every call. Never written to the request log.',
    response: ['status', 'models_loaded', 'load_count', 'loaded_at', 'uptime_s', 'startup_ms', 'registry_load_ms', 'checksums_verified', 'engine', 'torch_threads', 'forbidden_modules_imported', 'requests', 'recent', 'versions'],
  },
  {
    key: 'GET /schema', method: 'GET', path: '/schema', nodes: ['registry'],
    plain: 'The input fields the form asks for.',
    served: 'registry.field_schema(), built from feature_schema.json and input_profile.json already in memory.',
    response: ['raw_features', 'classes', 'groups[].fields[]', 'macro_contexts', 'low_confidence_threshold', 'max_rows'],
  },
  {
    key: 'GET /dataset', method: 'GET', path: '/dataset', nodes: ['files'],
    plain: 'Facts about the dataset, its 36 features and the explanations.',
    served: 'experiments/dashboard/dataset.json, read once at start-up and returned byte for byte. src/dataset_analysis.py wrote it offline; the server never opens data/.',
    response: ['dataset', 'fields[]: name, group, parts[], link, shap, permutation_f1', 'explanations: groups[], adds_up, deletion, stability, agreement'],
  },
  {
    key: 'GET /samples', method: 'GET', path: '/samples', nodes: ['files'],
    plain: 'Example students for the demo.',
    served: 'demo_students.json, kept in app.state since start-up; samples/unseen_student.json is read again on each call.',
    response: ['default', 'description', 'students[]: id, title, actual, source_row, story, record'],
  },
  {
    key: 'GET /stress', method: 'GET', path: '/stress', nodes: ['files'],
    plain: 'The broken test files used by the Stress test screen.',
    served: 'samples/stress_tests/manifest.json, read on each call; each file is served at /stress/<name>.',
    response: ['description', 'built_by', 'cases[]: file, kind, expect_status, expect_code'],
  },
  {
    key: 'GET /template.csv', method: 'GET', path: '/template.csv', nodes: ['registry', 'files'],
    plain: 'A CSV template with one example student.',
    served: "Header from the shared preprocessor's raw feature list; the example row from samples/unseen_student.json.",
    response: ['text/csv'],
  },
  {
    key: 'GET /audit', method: 'GET', path: '/audit', nodes: ['registry', 'forbidden'],
    plain: 'Code map, file fingerprints and the no-training-code check.',
    served: 'code_map() parses src/*.py as text with ast, so nothing is imported, plus the verified file list from the registry.',
    response: ['code_map[]: file, symbol, line', 'files[]: path, sha256, verified', 'forbidden_modules_imported', 'load_count'],
  },
  {
    key: 'GET /', method: 'GET', path: '/', nodes: ['files'],
    plain: 'This web app.',
    served: 'FileResponse of app/static/index.html; js/ and css/ come from the StaticFiles mount at /static.',
    response: ['text/html'],
  },
];
const ROUTE_INDEX = new Map(ROUTES.map((r) => [r.key, r]));

// Mirrors FORBIDDEN_MODULES in src/inference.py. /health returns only the subset that is
// imported (normally none), so the names are listed from here.
const FORBIDDEN = [
  'src.data_pipeline', 'src.train_proposed', 'src.ablation_study', 'src.losses',
  'src.tune_proposed', 'src.seed_robustness', 'src.evaluate_lab4', 'src.export_dashboard',
  'src.self_distillation', 'src.crossval_final', 'src.dataset_analysis',
  'src.build_input_profile', 'src.baselines.train_baselines', 'src.baselines.checkpoints', 'src.baselines.evaluate_baselines',
];

// Diagram geometry (viewBox units). Text is never below 13 units, so it stays above 10.5 px
// when the 1000-unit drawing is scaled into the narrowest panel (about 930 px at 1280 px).
const D = { W: 1000, H: 252, MID: 90 };
const BOX = {
  browser: { x: 1, y: 40, w: 160, h: 100 },
  api: { x: 250, y: 40, w: 180, h: 100 },
  registry: { x: 510, y: 40, w: 196, h: 100 },
  saved: { x: 817, y: 40, w: 182, h: 100 },
  files: { x: 214, y: 186, w: 252, h: 62 },
  forbidden: { x: 510, y: 186, w: 489, h: 62 },
};
const EDGES = {
  'browser-api': { pts: [[161, 90], [250, 90]], both: true },
  'api-registry': { pts: [[430, 90], [510, 90]] },
  'saved-registry': { pts: [[817, 90], [706, 90]], cls: 'once' },
  'files-api': { pts: [[340, 186], [340, 140]] },
  'registry-forbidden': { pts: [[608, 140], [608, 186]], cls: 'never' },
};
const NODE_EDGES = {
  browser: ['browser-api'], api: ['browser-api', 'api-registry', 'files-api'],
  registry: ['api-registry', 'saved-registry'], saved: ['saved-registry'], files: ['files-api'], forbidden: [],
};
const NODE_INFO = {
  browser: ['Browser', 'The screens you click. They ask the server for every answer; no model runs in the page.'],
  api: ['FastAPI, app/main.py', 'Checks each request, calls the model registry and answers in JSON.'],
  registry: ['Model registry, src/inference.py', 'Built once when the server starts. Every prediction uses it from memory.'],
  saved: ['saved_models/', 'Read once at start-up and checked against saved SHA-256 fingerprints. No request reads it again.'],
  files: ['app/static/ and samples/', 'The web page and small example files, read when a request asks for them.'],
  forbidden: ['Training and dataset code', 'Never imported by the server. Every /health call checks this.'],
};

// ------------------------------------------------------------------ state
const S = {
  ctx: null, root: null, built: false, active: false,
  health: null, healthAt: 0, healthWall: null, healthErr: null, healthRt: null, restarts: [],
  models: null, modelsErr: null, modelsLoading: false,
  samples: null, samplesErr: null,
  openapi: null, openapiErr: null, schema: null, stress: null, stressErr: null,
  env: null, envErr: null, benchKeys: null,
  pollTimer: 0, tickTimer: 0, polling: false,
  seq: 0, clientLog: [], serverLog: new Map(), healthRts: [], lastByRoute: new Map(),
  hover: null, pin: null, open: null, anims: 0, auditKey: '',
  source: 'default',
  logFilter: 'all', showHealth: false, selectedLog: null, selectedRow: null, logSeen: null,
  probe: { running: false, stop: false, n: PROBE_SIZES[0], calls: [], error: null, label: '', origin: null, started: null, finished: null, keys: [], stoppedByHide: false },
  probeParamDone: false,
  snippet: { model: 'sg_fusionnet', explain: false },
  tries: new Map(),
  noticeKey: '',
};
const el = { facts: null, nodes: {}, edges: {}, epRows: new Map(), sourceCtls: [] };

// ------------------------------------------------------------------ small helpers
const isObj = (v) => v != null && typeof v === 'object' && !Array.isArray(v);
const sum = (arr) => arr.reduce((a, b) => a + b, 0);
const cleanPath = (p) => String(p || '').split('?')[0] || '/';
const pct = (x, d = 0) => (Number.isFinite(x) ? `${(x * 100).toFixed(d)}%` : DASH);
const secs = (ms, d = 2) => (Number.isFinite(ms) ? `${(ms / 1000).toFixed(d)} s` : DASH);
const P = (pts) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x},${y}`).join('');
const ms1 = (v) => (Number.isFinite(v) ? Number(v).toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) : DASH);

function quantile(sorted, q) {
  if (!sorted.length) return null;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function stats(values) {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  return {
    n: v.length, min: v[0], max: v[v.length - 1], mean: sum(v) / v.length,
    median: quantile(v, 0.5), p25: quantile(v, 0.25), p75: quantile(v, 0.75), p95: quantile(v, 0.95), values: v,
  };
}

function hms(sec) {
  if (!Number.isFinite(sec)) return DASH;
  const t = Math.max(0, Math.floor(sec));
  const hh = Math.floor(t / 3600);
  const mm = Math.floor((t % 3600) / 60);
  const ss = t % 60;
  return `${hh}:${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

function clockText(ms, withSeconds) {
  return new Date(ms).toLocaleTimeString('en-GB', withSeconds
    ? { hour: '2-digit', minute: '2-digit', second: '2-digit' }
    : { hour: '2-digit', minute: '2-digit' });
}

function statusClass(status) {
  if (!status) return 'bad';
  if (status < 400) return 'ok';
  if (status < 500) return 'warn';
  return 'bad';
}

function statusColor(status) {
  const k = statusClass(status);
  return k === 'ok' ? HEX.ok : k === 'warn' ? HEX.warn : HEX.error;
}

function setText(node, text) {
  if (node && node.textContent !== text) node.textContent = text;
}

function routeFor(method, path) {
  const p = cleanPath(path);
  const exact = ROUTE_INDEX.get(`${method} ${p}`);
  if (exact) return exact;
  if (method === 'GET' && p.startsWith('/stress/')) return ROUTE_INDEX.get('GET /stress');
  return null;
}

function findRoute(value) {
  const v = String(value || '').trim();
  if (!v) return null;
  const byKey = ROUTES.find((r) => r.key.toLowerCase() === v.toLowerCase());
  if (byKey) return byKey;
  const path = `/${v.replace(/^\/+/, '')}`.toLowerCase();
  return ROUTES.find((r) => r.path.toLowerCase() === path) || null;
}

function routesForNode(key) {
  if (key === 'browser' || key === 'api') return ROUTES;
  return ROUTES.filter((r) => r.nodes.includes(key));
}

function modelInfo(key) {
  return S.models?.models?.find((m) => m.key === key) || null;
}

function modelName(key) {
  return modelInfo(key)?.name || MODEL_SHORT[key] || key;
}

function modelKeys() {
  const keys = S.models?.models?.map((m) => m.key);
  return keys?.length ? keys : MODEL_KEYS.slice();
}

function proposedKey() {
  return S.models?.proposed || 'sg_fusionnet';
}

function hasStoreRecord() {
  return isObj(store.record) && Object.keys(store.record).length > 0;
}

function fileCounts() {
  const models = S.models?.models || [];
  const shared = isObj(S.models?.shared_artifacts) ? Object.values(S.models.shared_artifacts) : [];
  const all = [...models.map((m) => m.verified === true), ...shared.map((f) => f.verified === true)];
  return { total: all.length, ok: all.filter(Boolean).length, models: models.length, shared: shared.length };
}

// The record the speed test, the endpoint tries and the snippet send: the one shared by
// Predict / Compare / Stress test, else the server's default record from GET /samples.
function pickRecord(source) {
  if (source === 'store' && hasStoreRecord()) {
    const src = store.source;
    const title = src?.title ? `${src.title}${src.edited ? ', edited' : ''}` : 'unnamed';
    return { record: store.record, label: `the current student (${title})`, origin: 'store' };
  }
  if (isObj(S.samples?.default)) return { record: S.samples.default, label: 'the default student', origin: 'default' };
  const first = S.samples?.students?.[0];
  if (first?.record) return { record: first.record, label: first.title, origin: 'sample' };
  if (hasStoreRecord()) return { record: store.record, label: 'the current student', origin: 'store' };
  return { record: null, label: 'no student yet', origin: null };
}

function tipBlock(title, lines) {
  return h('div', h('b', title), lines.filter(Boolean).map((line) => h('div', { style: { marginTop: '2px' } }, line)));
}

function methodTag(method) {
  return h('span.sys-method', { class: method === 'POST' ? 'post' : 'get' }, method);
}

function statusTag(status, code) {
  return h(`span.sys-status.${statusClass(status)}`, { title: code || null }, status ? String(status) : (code || 'failed'));
}

function hatch(id, stroke, bg, opacity = 0.55) {
  return s('pattern', { id, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
    s('rect', { width: 6, height: 6, fill: bg }),
    s('line', { x1: 0, y1: 0, x2: 0, y2: 6, stroke, 'stroke-width': 1.6, 'stroke-opacity': opacity }));
}

// A check, cross or dash drawn as a path (no glyph fonts), with .setState(true|false|null).
function tickMark(x, y, state) {
  const p = s('path', { class: 'd-tick' });
  p.setState = (ok) => {
    const d = ok === true ? `M${x - 4.5},${y}l3,3.5l6,-7.5` : ok === false ? `M${x - 4},${y - 4}l8,8M${x + 4},${y - 4}l-8,8` : `M${x - 2},${y}h4`;
    p.setAttribute('d', d);
    p.setAttribute('class', `d-tick ${ok === true ? 'ok' : ok === false ? 'bad' : 'idle'}`);
  };
  p.setState(state);
  return p;
}

const flashTimers = new WeakMap();
function flash(node, cls, ms = 700) {
  if (!node) return;
  node.classList.add(cls);
  const timers = flashTimers.get(node) || {};
  clearTimeout(timers[cls]);
  timers[cls] = setTimeout(() => node.classList.remove(cls), ms);
  flashTimers.set(node, timers);
}

function polyLen(pts) {
  let total = 0;
  for (let i = 1; i < pts.length; i += 1) total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  return total;
}

function polyAt(pts, t) {
  let d = t * polyLen(pts);
  for (let i = 1; i < pts.length; i += 1) {
    const [x0, y0] = pts[i - 1];
    const [x1, y1] = pts[i];
    const seg = Math.hypot(x1 - x0, y1 - y0);
    if (d <= seg || i === pts.length - 1) {
      const f = seg ? clamp(d / seg, 0, 1) : 1;
      return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
    }
    d -= seg;
  }
  return pts[pts.length - 1];
}

// ------------------------------------------------------------------ facts (both levels)
const FACTS = ['models', 'startup', 'verified', 'training'];
const FACT_LABEL = {
  models: 'models, loaded once', startup: 'start-up, once', verified: 'weight files verified', training: 'training modules imported',
};

function buildFacts() {
  el.facts = {};
  el.factsWrap = h('div.sys-facts', FACTS.map((k) => {
    const value = h('div.sys-fact-value', DASH);
    const mark = h('span.sys-fact-mark');
    const label = h('div.sys-fact-label', FACT_LABEL[k]);
    const note = h('div.sys-fact-note');
    const raw = h('div.sys-fact-raw.tech');
    const box = h('div.sys-fact', { dataset: { k } }, h('div.sys-fact-top', value, mark), label, note, raw);
    el.facts[k] = { box, value, mark, label, note, raw };
    return box;
  }));
  return el.factsWrap;
}

function setFact(k, { value = DASH, label = FACT_LABEL[k], note = '', raw = '', state = '' }) {
  const f = el.facts?.[k];
  if (!f) return;
  setText(f.value, value);
  setText(f.label, label);
  setText(f.note, note);
  setText(f.raw, raw);
  if (f.box.dataset.state !== state) {
    f.box.dataset.state = state;
    mount(f.mark, state === 'ok' ? icon('check', 18) : state ? icon('alert', 18) : null);
  }
}

function renderFacts() {
  if (!el.facts) return;
  const hl = S.health;
  el.factsWrap.classList.toggle('is-stale', !!S.healthErr && !!hl);
  if (!hl) {
    const note = S.healthErr ? 'the server is not answering' : 'asking the server';
    FACTS.forEach((k) => setFact(k, { note }));
    return;
  }
  const models = S.models?.models || [];
  const proposed = models.find((m) => m.role === 'proposed');
  const once = hl.load_count === 1;
  setFact('models', {
    value: fmt.int(hl.models_loaded),
    label: once ? 'models, loaded once' : `models, loaded ${fmt.int(hl.load_count)} times`,
    note: proposed ? `${proposed.name} and ${fmt.plural(models.length - 1, 'baseline')}` : '',
    raw: `models_loaded ${hl.models_loaded} ${DOT} load_count ${hl.load_count} ${DOT} loaded_at ${fmt.time(hl.loaded_at)}`,
    state: hl.models_loaded > 0 && once ? 'ok' : 'bad',
  });
  const reg = hl.registry_load_ms;
  setFact('startup', {
    value: secs(hl.startup_ms, 1),
    note: Number.isFinite(reg) ? 'then every answer comes from memory' : 'the models were not loaded',
    raw: Number.isFinite(reg)
      ? `startup_ms ${ms1(hl.startup_ms)} = registry ${ms1(reg)} + warm-up ${ms1(hl.startup_ms - reg)}`
      : `load_error: ${hl.load_error || 'unknown'}`,
    state: Number.isFinite(reg) ? '' : 'bad',
  });
  const fc = fileCounts();
  const allOk = fc.total > 0 && fc.ok === fc.total && hl.checksums_verified === true;
  setFact('verified', {
    value: fc.total ? `${fc.ok}/${fc.total}` : DASH,
    note: hl.checksums_verified === false ? 'the fingerprint check is switched off'
      : fc.total ? 'each matches its saved SHA-256 fingerprint' : 'waiting for the file list',
    raw: `checksums_verified ${hl.checksums_verified} ${DOT} ${fc.models} checkpoints + ${fc.shared} shared files ${DOT} weights_manifest.json`,
    state: allOk ? 'ok' : fc.total ? 'warn' : '',
  });
  const imported = Array.isArray(hl.forbidden_modules_imported) ? hl.forbidden_modules_imported : null;
  setFact('training', {
    value: imported ? String(imported.length) : DASH,
    note: !imported ? 'not reported' : imported.length ? imported.join(', ') : 'the app imports only src/inference.py',
    raw: `forbidden_modules_imported [${(imported || []).join(', ')}] ${DOT} checked on every /health`,
    state: !imported ? '' : imported.length ? 'bad' : 'ok',
  });
}

// "PyTorch, 1 thread" locally; "NumPy" on the Vercel deployment, where PyTorch does not fit.
function engineLabel(hl) {
  if (hl.engine === 'numpy') return 'NumPy';
  if (hl.engine === 'torch') return hl.torch_threads == null ? 'PyTorch' : `PyTorch, ${hl.torch_threads} thread${hl.torch_threads === 1 ? '' : 's'}`;
  return DASH;
}

// Detailed only: the secondary numbers the old KPI strip carried.
function renderMini() {
  if (!el.mini) return;
  const hl = S.health;
  if (!hl) {
    mount(el.mini);
    el.uptime = null;
    return;
  }
  const item = (label, value) => h('span.sys-mini-item', h('span.sys-mini-label', label), value);
  el.uptime = h('span.sys-mini-value', hms(liveUptime()));
  mount(el.mini,
    item('status', h('span.sys-mini-value', `"${hl.status}"`)),
    item('registry build', h('span.sys-mini-value', secs(hl.registry_load_ms))),
    item('uptime', el.uptime),
    item('engine', h('span.sys-mini-value', engineLabel(hl))),
    item('requests logged', h('span.sys-mini-value', fmt.int(sum(Object.values(hl.requests || {}))))),
    item('GET /health round trip', h('span.sys-mini-value', fmt.ms(S.healthRt))));
}

// ------------------------------------------------------------------ serving diagram
function buildDiagram() {
  const svg = s('svg', {
    viewBox: `0 0 ${D.W} ${D.H}`, class: 'sys-diagram', role: 'group', preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'How the app is served: the browser calls FastAPI, which uses the model registry loaded once from saved_models',
  });
  const T = (x, y, text, cls, attrs = {}) => s('text', { x, y, class: cls, ...attrs }, text);
  const mid = { 'text-anchor': 'middle' };
  const marker = (id, color) => s('marker', {
    id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, orient: 'auto-start-reverse', markerUnits: 'userSpaceOnUse',
  }, s('path', { d: 'M0,1.5 L9,5 L0,8.5 z', fill: color }));
  svg.append(
    s('defs',
      marker('sys-arr', HEX.ink4), marker('sys-arr-once', HEX.ink2), marker('sys-arr-hl', HEX.accent),
      s('pattern', { id: 'sys-hatch-bad', width: 8, height: 8, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
        s('line', { x1: 0, y1: 0, x2: 0, y2: 8, stroke: HEX.error, 'stroke-width': 1.2, 'stroke-opacity': 0.08 }))),
    T(BOX.browser.x, 18, 'IN THE BROWSER', 'd-caps'),
    T(238, 18, 'ONE SERVER PROCESS', 'd-caps'),
    T(BOX.saved.x, 18, 'ON DISK', 'd-caps'),
    s('rect', { x: 236, y: 28, width: 480, height: 126, rx: 8, class: 'd-proc' }));

  el.edges = {};
  const edges = s('g.d-edges');
  for (const [key, e] of Object.entries(EDGES)) {
    el.edges[key] = s('path', { d: P(e.pts), class: `d-edge ${e.cls || ''}` });
    edges.append(el.edges[key]);
  }
  edges.append(s('path', { d: 'M602,166 l12,12 M614,166 l-12,12', class: 'd-x' }));
  el.dOnce = T(766.5, 80, 'loaded', 'd-label strong', mid);
  svg.append(edges,
    T(198.5, 80, 'HTTP', 'd-label', mid),
    T(198.5, 108, 'JSON', 'd-label', mid),
    T(470, 80, 'calls', 'd-label', mid),
    el.dOnce,
    T(766.5, 108, 'at start-up', 'd-label', mid),
    T(348, 174, 'per request', 'd-label'));

  el.nodes = {};
  const node = (key, label, children) => {
    const b = BOX[key];
    const g = s('g.sys-node', { class: key, tabindex: 0, role: 'button', 'aria-label': label, dataset: { node: key } },
      s('rect', { x: b.x, y: b.y, width: b.w, height: b.h, rx: 7, class: 'd-box' }), children);
    g.addEventListener('pointerenter', () => setHover({ kind: 'node', key }));
    g.addEventListener('pointerleave', () => setHover(null));
    g.addEventListener('focus', () => setHover({ kind: 'node', key }));
    g.addEventListener('blur', () => setHover(null));
    g.addEventListener('click', () => togglePinNode(key));
    g.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        togglePinNode(key);
      }
    });
    el.nodes[key] = g;
    return g;
  };
  const at = (key) => ({ x: BOX[key].x + 14, y: BOX[key].y });
  const b = at('browser');
  const a = at('api');
  const r = at('registry');
  const sv = at('saved');
  const f = at('files');
  const x = at('forbidden');
  el.dRegTick = tickMark(r.x + 4, r.y + 74, null);
  el.dRegLive = T(r.x + 16, r.y + 78, 'checking', 'd-text');
  el.dSavedTick = tickMark(sv.x + 4, sv.y + 74, null);
  el.dSavedLive = T(sv.x + 16, sv.y + 78, 'checking', 'd-text');
  el.dForbTick = tickMark(x.x + 4, x.y + 43, null);
  el.dForbLive = T(x.x + 16, x.y + 47, 'checking', 'd-text');
  el.dots = s('g.d-dots');
  svg.append(
    node('browser', 'Browser: the screens you use', [
      T(b.x, b.y + 30, 'Browser', 'd-title'), T(b.x, b.y + 52, 'the screens you use', 'd-sub'),
      tickMark(b.x + 4, b.y + 74, true), T(b.x + 16, b.y + 78, 'works offline', 'd-text')]),
    node('api', 'FastAPI, app/main.py', [
      T(a.x, a.y + 30, 'FastAPI', 'd-title'), T(a.x, a.y + 52, 'app/main.py', 'd-mono'), T(a.x, a.y + 78, 'answers every screen', 'd-text')]),
    node('registry', 'Model registry, src/inference.py', [
      T(r.x, r.y + 30, 'Model registry', 'd-title'), T(r.x, r.y + 52, 'src/inference.py', 'd-mono'), el.dRegTick, el.dRegLive]),
    node('saved', 'Saved models, saved_models/', [
      T(sv.x, sv.y + 30, 'Saved models', 'd-title'), T(sv.x, sv.y + 52, 'saved_models/', 'd-mono'), el.dSavedTick, el.dSavedLive]),
    node('files', 'Web page and sample files', [
      T(f.x, f.y + 25, 'Web page and samples', 'd-strong'), T(f.x, f.y + 47, 'app/static/ · samples/', 'd-mono')]),
    node('forbidden', 'Training and dataset code, never imported', [
      T(x.x, x.y + 25, 'Training and dataset code', 'd-strong'), el.dForbTick, el.dForbLive]),
    el.dots);
  applyEdgeMarkers(new Set());
  return svg;
}

function applyEdgeMarkers(lit) {
  for (const [key, e] of Object.entries(EDGES)) {
    const p = el.edges[key];
    if (!p || e.cls === 'never') continue;
    const m = lit.has(key) ? 'url(#sys-arr-hl)' : e.cls === 'once' ? 'url(#sys-arr-once)' : 'url(#sys-arr)';
    p.setAttribute('marker-end', m);
    if (e.both) p.setAttribute('marker-start', m);
  }
}

function updateDiagramLive() {
  if (!el.dOnce) return;
  const hl = S.health;
  const loads = hl?.load_count;
  setText(el.dOnce, loads === 1 ? 'loaded once' : loads == null ? 'loaded' : `loaded ${loads}${TIMES}`);
  el.dOnce.setAttribute('class', `d-label strong${loads != null && loads !== 1 ? ' bad' : ''}`);
  const n = hl?.models_loaded;
  setText(el.dRegLive, n == null ? 'checking' : `${fmt.plural(n, 'model')} in memory`);
  el.dRegTick.setState(n == null ? null : n > 0);
  const fc = fileCounts();
  setText(el.dSavedLive, fc.total ? `${fc.ok}/${fc.total} files verified` : 'checking');
  el.dSavedTick.setState(fc.total ? fc.ok === fc.total : null);
  const imported = Array.isArray(hl?.forbidden_modules_imported) ? hl.forbidden_modules_imported : null;
  const shown = imported?.length > 2 ? `${imported.slice(0, 2).join(', ')}, …` : imported?.join(', ');
  setText(el.dForbLive, !imported ? (S.healthErr ? 'check unavailable' : 'checking')
    : imported.length ? `IMPORTED: ${shown}` : 'never imported, checked live');
  el.dForbLive.setAttribute('class', `d-text${imported?.length ? ' bad' : ''}`);
  el.dForbTick.setState(imported ? !imported.length : null);
}

// ------------------------------------------------------------------ highlight + hint line
function setHover(sel) {
  const same = (a, b) => (a?.kind === b?.kind && a?.key === b?.key);
  if (same(S.hover, sel)) return;
  S.hover = sel;
  applyHighlight();
}

function togglePinNode(key) {
  S.pin = S.pin?.kind === 'node' && S.pin.key === key ? null : { kind: 'node', key };
  applyHighlight();
}

function applyHighlight() {
  if (!el.svg) return;
  const sel = S.hover || S.pin;
  const nodes = new Set();
  const edges = new Set();
  let routes = new Set();
  if (sel?.kind === 'route') {
    const r = ROUTE_INDEX.get(sel.key);
    if (r) {
      ['browser', 'api', ...r.nodes].forEach((n) => nodes.add(n));
      edges.add('browser-api');
      if (r.nodes.includes('registry')) edges.add('api-registry');
      if (r.nodes.includes('files')) edges.add('files-api');
      routes.add(r.key);
    }
  } else if (sel?.kind === 'node') {
    nodes.add(sel.key);
    if (sel.key === 'saved') nodes.add('registry');
    NODE_EDGES[sel.key].forEach((e) => edges.add(e));
    routes = new Set(routesForNode(sel.key).map((r) => r.key));
  }
  el.svg.classList.toggle('has-hl', !!sel);
  for (const [k, g] of Object.entries(el.nodes)) g.classList.toggle('is-hl', nodes.has(k));
  for (const [k, p] of Object.entries(el.edges)) p.classList.toggle('is-hl', edges.has(k));
  applyEdgeMarkers(edges);
  const pinnedNode = S.pin?.kind === 'node' ? S.pin.key : null;
  for (const [k, g] of Object.entries(el.nodes)) g.setAttribute('aria-pressed', String(k === pinnedNode));
  // Every endpoint passes the browser and FastAPI, so lighting all the rows would say nothing.
  const everyRoute = sel?.kind === 'node' && (sel.key === 'browser' || sel.key === 'api');
  for (const [k, row] of el.epRows) row.row.classList.toggle('is-linked', !everyRoute && routes.has(k));
  const auditLit = sel?.kind === 'node' ? sel.key : null;
  el.filesBox?.classList.toggle('is-linked', auditLit === 'saved' || auditLit === 'registry');
  el.forbBox?.classList.toggle('is-linked', auditLit === 'forbidden');
  linkLog(sel?.kind === 'route' ? sel.key : null);
  renderHint(sel);
}

function linkLog(key) {
  if (!el.logBody) return;
  el.logBody.querySelectorAll('tr.is-linked').forEach((n) => n.classList.remove('is-linked'));
  if (!key) return;
  el.logBody.querySelectorAll(`[data-route="${CSS.escape(key)}"]`).forEach((n) => n.closest('tr')?.classList.add('is-linked'));
}

function nodeTech(key) {
  const hl = S.health;
  if (key === 'registry' && hl) return `built in lifespan() ${DOT} load_count ${hl.load_count} ${DOT} registry_load_ms ${ms1(hl.registry_load_ms)}`;
  if (key === 'saved') return 'expected SHA-256 and sizes: saved_models/weights_manifest.json';
  if (key === 'api') return `uvicorn app.main:app ${DOT} middleware: size limits, timing, request log ${DOT} errors are JSON, never a traceback`;
  if (key === 'forbidden') return `GET /health and GET /audit: forbidden_modules_imported = [${(hl?.forbidden_modules_imported || []).join(', ')}]`;
  if (key === 'files') return 'app/static/ through the StaticFiles mount; samples/unseen_student.json and stress_tests/manifest.json per call';
  if (key === 'browser') return 'index.html + ES modules from /static/; no CDN, no web fonts';
  return null;
}

function renderHint(sel) {
  if (!el.hint) return;
  if (!sel) {
    mount(el.hint, h('span.sys-hint-idle', icon('info', 15), 'Point at a box to see which endpoints use it. Click an endpoint below to call it live.'));
    return;
  }
  if (sel.kind === 'route') {
    const r = ROUTE_INDEX.get(sel.key);
    if (!r) return;
    mount(el.hint, methodTag(r.method), h('code.sys-hint-path', r.path), h('span', r.plain), h('span.sys-hint-tech.tech', r.served));
    return;
  }
  const [name, text] = NODE_INFO[sel.key];
  const rs = routesForNode(sel.key);
  const chips = rs.length && rs.length < ROUTES.length
    ? h('span.sys-hint-routes', h('span.muted', 'Used by'), rs.map((r) => h('button.sys-hint-chip', { type: 'button', onclick: () => openEndpoint(r.key, { send: true, scroll: true }) }, r.path)))
    : null;
  mount(el.hint, h('b', name), h('span', text), chips, h('span.sys-hint-tech.tech', nodeTech(sel.key)));
}

// ------------------------------------------------------------------ live call replay
function dot(pts, { color = HEX.accent, r = 4, speed = 0.5 } = {}, done) {
  if (!el.dots) return;
  S.anims += 1;
  const node = s('circle', { r, fill: color, class: 'd-dot', cx: pts[0][0], cy: pts[0][1] });
  el.dots.append(node);
  const dur = clamp(polyLen(pts) / speed, 160, 520);
  const t0 = performance.now();
  const step = (now) => {
    if (!node.isConnected) { S.anims -= 1; return; }
    const t = clamp((now - t0) / dur, 0, 1);
    const e = t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2;
    const [x, y] = polyAt(pts, e);
    node.setAttribute('cx', x.toFixed(1));
    node.setAttribute('cy', y.toFixed(1));
    if (t < 1 && S.active) {
      requestAnimationFrame(step);
      return;
    }
    node.remove();
    S.anims -= 1;
    if (t >= 1) done?.();
  };
  requestAnimationFrame(step);
}

function chain(legs, opts, done) {
  if (!legs.length) {
    done?.();
    return;
  }
  const [leg, ...rest] = legs;
  dot(leg.pts, opts, () => {
    if (leg.node) flash(el.nodes[leg.node], 'is-flash', 600);
    chain(rest, opts, done);
  });
}

function replay(item) {
  const route = routeFor(item.method, item.path);
  const ok = item.status >= 200 && item.status < 400;
  if (route) {
    flash(el.epRows.get(route.key)?.row, ok ? 'is-live' : 'is-live-bad', 900);
    updateLast(route);
  }
  if (!el.dots || !S.active) return;
  if (REDUCED || S.anims > 12) {
    flash(el.nodes.api, 'is-flash', 600);
    return;
  }
  const quiet = route?.key === 'GET /health';
  const color = !ok ? statusColor(item.status) : quiet ? HEX.ink4 : HEX.accent;
  const r = quiet ? 3 : 4.5;
  const legs = [{ pts: EDGES['browser-api'].pts, node: 'api' }];
  if (ok && route && !quiet) {
    if (route.nodes.includes('registry')) legs.push({ pts: EDGES['api-registry'].pts, node: 'registry' });
    else if (route.nodes.includes('files')) legs.push({ pts: [...EDGES['files-api'].pts].reverse(), node: 'files' });
  }
  const back = legs.map((l) => ({ pts: [...l.pts].reverse() })).reverse();
  chain(legs, { color, r }, () => chain(back, { color: quiet ? HEX.ink4 : HEX.ink3, r: r - 1 }));
}

// ------------------------------------------------------------------ call log (client side)
function handleCall(entry) {
  const resp = entry.response;
  const item = {
    id: (S.seq += 1),
    at: entry.at instanceof Date ? entry.at : new Date(),
    method: entry.method,
    path: cleanPath(entry.path),
    status: entry.status || 0,
    ms: entry.ms,
    code: entry.error || (isObj(resp) && isObj(resp.error) ? resp.error.code : null),
    ref: entry,
  };
  S.clientLog.unshift(item);
  if (S.clientLog.length > LOG_CAP) S.clientLog.length = LOG_CAP;
  if (S.clientLog[REF_CAP]) S.clientLog[REF_CAP].ref = null;
  const route = routeFor(item.method, item.path);
  if (route) S.lastByRoute.set(route.key, item);
  if (item.path === '/health') {
    S.healthRts.push({ at: item.at, ms: item.ms, status: item.status });
    if (S.healthRts.length > 40) S.healthRts.shift();
    if (item.status === 200) acceptHealth(resp, item.ms);
  }
  if (!S.built || !S.active || !S.ctx?.isActive()) return;
  replay(item);
  logSoon();
}

function seedLog() {
  [...api.log].reverse().forEach((entry) => handleCall(entry));
}

// ------------------------------------------------------------------ health polling
function acceptHealth(hl, rt) {
  if (!isObj(hl) || !('status' in hl) || !('uptime_s' in hl)) return;
  const prev = S.health;
  if (prev && prev.loaded_at === hl.loaded_at && hl.uptime_s <= prev.uptime_s) return;
  if (prev && prev.loaded_at !== hl.loaded_at) S.restarts.push({ from: prev.loaded_at, to: hl.loaded_at, seen: new Date() });
  S.health = hl;
  S.healthAt = performance.now();
  S.healthWall = new Date();
  S.healthErr = null;
  if (Number.isFinite(rt)) S.healthRt = rt;
  const recent = hl.recent || [];
  recent.forEach((e, idx) => {
    const k = `${e.time}|${e.method}|${e.path}|${e.status}|${e.ms}`;
    // recent is newest first; ord breaks ties between entries stamped in the same second
    if (!S.serverLog.has(k)) S.serverLog.set(k, { ...e, path: cleanPath(e.path), t: Date.parse(e.time), ord: Date.parse(e.time) + (recent.length - idx) / 1000 });
  });
  if (S.serverLog.size > SERVER_CAP) {
    const keep = [...S.serverLog.entries()].sort((a, b) => b[1].t - a[1].t).slice(0, SERVER_CAP);
    S.serverLog = new Map(keep);
  }
  if (S.built && hl.status === 'ok') {
    if (!S.models) retryModels();
    if (!S.samples) retrySamples();
  }
  if (S.built && S.active) renderLive();
}

function startPolling() {
  stopPolling();
  const since = performance.now() - (S.healthAt || 0);
  S.pollTimer = setTimeout(pollOnce, S.healthAt && !S.healthErr ? clamp(POLL_MS - since, 250, POLL_MS) : 0);
  S.tickTimer = setInterval(tick, 1000);
}

function stopPolling() {
  clearTimeout(S.pollTimer);
  clearInterval(S.tickTimer);
  S.pollTimer = 0;
  S.tickTimer = 0;
}

async function pollOnce() {
  S.pollTimer = 0;
  if (!S.active) return;
  if (!S.polling) {
    S.polling = true;
    try {
      const hl = await api.get('/health', { quiet: true, timeout: 4000 });
      acceptHealth(hl, hl?._roundTripMs);
    } catch (err) {
      S.healthErr = err;
      if (S.built && S.active) renderLive();
    } finally {
      S.polling = false;
    }
  }
  if (S.active && !S.pollTimer) S.pollTimer = setTimeout(pollOnce, POLL_MS);
}

function pollNow() {
  clearTimeout(S.pollTimer);
  S.pollTimer = 0;
  pollOnce();
}

function liveUptime() {
  if (!S.health) return null;
  return S.health.uptime_s + (S.healthErr ? 0 : (performance.now() - S.healthAt) / 1000);
}

function tick() {
  if (!S.built || !S.health) return;
  setText(el.uptime, hms(liveUptime()));
}

async function retryModels() {
  if (S.modelsLoading) return;
  S.modelsLoading = true;
  try {
    S.models = await store.need('models');
    S.modelsErr = null;
  } catch (err) {
    S.modelsErr = err;
  }
  S.modelsLoading = false;
  if (S.built) renderAll();
}

async function retrySamples() {
  try {
    S.samples = await store.need('samples');
    S.samplesErr = null;
  } catch (err) {
    S.samplesErr = err;
  }
  if (S.built) {
    renderNotice();
    onRecord();
  }
}

async function loadExtras() {
  await Promise.all([
    api.get('/openapi.json', { quiet: true }).then((v) => { S.openapi = isObj(v) ? v : null; S.openapiErr = null; }, (err) => { S.openapiErr = err; }),
    store.need('schema').then((v) => { S.schema = v; }, () => {}),
    store.need('stress').then((v) => { S.stress = v; S.stressErr = null; }, (err) => { S.stressErr = err; }),
  ]);
  if (S.built) renderApiExtras();
  try {
    const bench = await store.need('benchmarks');
    S.env = isObj(bench?.environment) ? bench.environment : null;
    S.benchKeys = isObj(bench) ? Object.keys(bench) : null;
    S.envErr = null;
  } catch (err) {
    S.envErr = err;
  }
  if (S.built) {
    if (isDetail()) renderRuntime();
    renderApiExtras();
  }
}

// ------------------------------------------------------------------ notices + live pill
function renderNotice() {
  if (!el.notice) return;
  const hl = S.health;
  const parts = [
    S.healthErr ? `h:${S.healthErr.code}:${S.health ? 1 : 0}` : '',
    hl && hl.status !== 'ok' ? `d:${hl.load_error}` : '',
    hl?.forbidden_modules_imported?.length ? `f:${hl.forbidden_modules_imported.join()}` : '',
    hl && hl.load_count > 1 ? `l:${hl.load_count}` : '',
    S.restarts.length ? `r:${S.restarts.length}` : '',
    S.modelsErr ? `m:${S.modelsErr.code}` : '',
    S.samplesErr ? `s:${S.samplesErr.code}` : '',
  ];
  const key = parts.join('|');
  if (key === S.noticeKey) return;
  S.noticeKey = key;
  const items = [];
  if (S.healthErr) {
    items.push(errorAlert(S.healthErr, {
      title: S.health ? 'Lost contact with the server' : undefined,
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => pollNow() }, icon('refresh', 14), 'Try again now')],
    }));
  }
  if (hl && hl.status !== 'ok') items.push(alertBox({ kind: 'error', title: 'Models not loaded', message: hl.load_error || 'The registry could not be built at start-up.', meta: `GET /health ${DOT} status "${hl.status}"` }));
  if (hl?.forbidden_modules_imported?.length) {
    items.push(alertBox({ kind: 'error', title: 'Training code is imported in the server', message: hl.forbidden_modules_imported.join(', '), meta: `GET /health ${DOT} forbidden_modules_imported` }));
  }
  if (hl && hl.load_count > 1) items.push(alertBox({ kind: 'warn', title: 'Weights loaded more than once', message: `load_count = ${hl.load_count} in this process.` }));
  if (S.restarts.length) {
    const last = S.restarts[S.restarts.length - 1];
    items.push(alertBox({
      kind: 'info', title: 'The server restarted while this page was open',
      message: `A new process started at ${fmt.time(last.to)} and loaded the weights once again; the previous one had started at ${fmt.time(last.from)}.`,
      onClose: () => { S.restarts = []; S.noticeKey = ''; },
    }));
  }
  if (S.modelsErr) items.push(errorAlert(S.modelsErr, { title: 'GET /models failed', actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => retryModels() }, icon('refresh', 14), 'Try again')] }));
  if (S.samplesErr) items.push(errorAlert(S.samplesErr, { title: 'GET /samples failed', actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => retrySamples() }, icon('refresh', 14), 'Try again')] }));
  mount(el.notice, items);
}

function renderPollIndicator() {
  if (!el.pollInd) return;
  const bad = !!S.healthErr;
  el.pollInd.className = `sys-poll${bad ? ' bad' : ''}`;
  mount(el.pollInd, h('i', { 'aria-hidden': 'true' }),
    h('span', bad ? 'Server not answering' : S.health ? 'Server online' : 'Connecting'),
    h('span.tech', bad ? `retrying every ${POLL_MS / 1000} s` : `GET /health every ${POLL_MS / 1000} s ${DOT} ${fmt.ms(S.healthRt)}`));
  flash(el.pollInd, 'beat', 500);
}

// ------------------------------------------------------------------ Detailed: files + never imported
function renderAudit(force) {
  if (!el.audit || (!force && !isDetail())) return;
  const models = S.models?.models || [];
  const shared = isObj(S.models?.shared_artifacts) ? Object.values(S.models.shared_artifacts) : [];
  const imported = S.health?.forbidden_modules_imported;
  const key = `${models.length}|${shared.length}|${S.modelsErr?.code || ''}|${Array.isArray(imported) ? imported.join() : 'x'}`;
  if (!force && key === S.auditKey) return;
  S.auditKey = key;
  const rows = [
    ...models.map((m) => ({ path: m.weights, what: `${m.name}, ${fmt.int(m.params)} parameters${m.preprocessing_parity === false ? ', parity FAILED' : ''}`, bytes: m.bytes, sha: m.sha256, ok: m.verified === true })),
    ...shared.map((f) => ({ path: f.path, what: 'shared preprocessing', bytes: f.bytes, sha: f.sha256, ok: f.verified === true })),
  ];
  const table = rows.length
    ? h('div.table-wrap', h('table.table.compact.sys-files',
      h('thead', h('tr', h('th', { scope: 'col' }, 'File'), h('th', { scope: 'col' }, 'What'), h('th.r', { scope: 'col' }, 'Size'), h('th', { scope: 'col' }, 'SHA-256'), h('th.c', { scope: 'col' }, 'Match'))),
      h('tbody', rows.map((r) => h('tr',
        h('td', h('code.sys-path', r.path)),
        h('td.muted', r.what),
        h('td.r.num', fmt.bytes(r.bytes)),
        h('td', h('code.sys-sha', { title: r.sha }, fmt.sha(r.sha, 16))),
        h('td.c', h(`span.sys-match.${r.ok ? 'ok' : 'bad'}`, icon(r.ok ? 'check' : 'x', 15), r.ok ? 'yes' : 'NO')))))))
    : S.modelsErr ? errorAlert(S.modelsErr) : skeleton(120);
  const list = Array.isArray(imported);
  el.filesBox = h('div.sys-audit-box',
    h('div.micro', 'Files checked once at start-up (GET /models)'),
    table,
    h('p.sys-note', 'The expected SHA-256 and size of every file are in saved_models/weights_manifest.json. If one differs, ModelRegistry() raises ArtifactError and no model is served (status "degraded").'));
  el.forbBox = h('div.sys-audit-box',
    h('div.micro', 'Never imported by the server (FORBIDDEN_MODULES in src/inference.py)'),
    h('ul.sys-forb-list', FORBIDDEN.map((name) => h('li', { class: imported?.includes(name) ? 'is-imported' : null }, h('code', name)))),
    h('p.sys-note', !list ? 'Waiting for GET /health.'
      : imported.length ? `IMPORTED right now: ${imported.join(', ')}.`
        : 'GET /health and GET /audit list the ones found in sys.modules: none, right now. The server also never opens data/raw/data.csv.'));
  mount(el.audit, el.filesBox, el.forbBox);
  applyHighlight();
}

// ------------------------------------------------------------------ Detailed: start-up timeline
function clockTicks(startMs, s0, s1) {
  const span = Math.max(1, s1 - s0);
  const steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400];
  const step = steps.find((st) => span / st <= 3.2) || 86400;
  const base = startMs / 1000;
  const out = [];
  for (let t = Math.ceil((base + s0) / step) * step; t <= base + s1 + 1e-6; t += step) out.push(t - base);
  return { values: out, step };
}

function renderTimeline() {
  if (!el.timeline || !isDetail()) return;
  const hl = S.health;
  if (!hl) {
    mount(el.timeline, S.healthErr ? errorAlert(S.healthErr) : skeleton(170));
    return;
  }
  const W = 470;
  const H = 168;
  const svg = chartSvg(W, H, { label: 'Start-up timeline', cls: 'sys-tl' });
  svg.append(s('defs', hatch('sys-tl-hatch', HEX.accent, HEX.accentSoft)));
  const total = Number(hl.startup_ms) || 0;
  const reg = hl.registry_load_ms;
  const L0 = 14;
  const L1 = 190;
  const R0 = 222;
  const R1 = 456;
  const y0 = 42;
  const bh = 22;
  const axisY = 128;
  const x = linear([0, Math.max(total, 1)], [L0, L1]);
  svg.append(
    s('text', { x: L0, y: 16, class: 'tl-head' }, 'START-UP, ONCE'),
    s('text', { x: R0, y: 16, class: 'tl-head' }, 'SERVING FROM MEMORY'));

  if (Number.isFinite(reg)) {
    const regBar = s('rect', { x: x(0), y: y0, width: Math.max(1, x(reg) - x(0)), height: bh, fill: HEX.accent, class: 'tl-hit tl-seg reg' });
    const warmBar = s('rect', { x: x(reg), y: y0, width: Math.max(1, x(total) - x(reg)), height: bh, fill: 'url(#sys-tl-hatch)', stroke: HEX.accent, 'stroke-width': 1, class: 'tl-hit tl-seg warm' });
    bindTip(regBar, () => tipBlock('Registry build', [`registry_load_ms = ${fmt.num(reg, 1)}`, `${pct(reg / total, 1)} of start-up`]));
    bindTip(warmBar, () => tipBlock('Warm-up', [`startup_ms ${MINUS} registry_load_ms = ${fmt.num(total - reg, 1)}`, `${pct((total - reg) / total, 1)} of start-up`]));
    svg.append(regBar, warmBar,
      s('text', { x: x(0), y: y0 + bh + 17, class: 'tl-label' }, s('tspan', { class: 'tl-strong' }, 'registry '), secs(reg)),
      s('text', { x: x(total) - 6, y: y0 + bh + 33, 'text-anchor': 'end', class: 'tl-label' }, s('tspan', { class: 'tl-strong' }, 'warm-up '), secs(total - reg)));
  } else {
    svg.append(
      s('rect', { x: x(0), y: y0, width: Math.max(1, x(total) - x(0)), height: bh, fill: HEX.paper3, stroke: HEX.error }),
      s('text', { x: x(0), y: y0 + bh + 17, class: 'tl-label bad' }, 'registry not built (load_error)'));
  }
  svg.append(
    s('line', { x1: x(total), x2: x(total), y1: y0 - 8, y2: axisY, class: 'tl-ready' }),
    s('text', { x: x(total) - 4, y: y0 - 6, 'text-anchor': 'end', class: 'tl-label' }, `ready ${secs(total)}`),
    axisBottom(x, { y: axisY, values: niceTicks(0, total / 1000, 3).map((v) => v * 1000), format: (v) => `${fmt.value(v / 1000)} s` }),
    s('path', { d: `M${L1 + 9},${axisY + 6} l6,-12 M${L1 + 16},${axisY + 6} l6,-12`, class: 'tl-break' }));

  const startMs = Date.parse(hl.loaded_at);
  const up = liveUptime();
  const readyS = total / 1000;
  const endS = Math.max(up, readyS + 1);
  const xr = linear([readyS, endS], [R0, R1]);
  svg.append(s('rect', { x: R0, y: y0 + 7, width: R1 - R0, height: bh - 14, fill: HEX.paper3 }));
  const reqs = Number.isFinite(startMs) ? (hl.recent || []).map((e) => ({ ...e, sec: (Date.parse(e.time) - startMs) / 1000 })).filter((e) => Number.isFinite(e.sec)) : [];
  const ticks = s('g');
  reqs.forEach((e) => {
    const xv = xr(clamp(e.sec, readyS, endS));
    ticks.append(s('line', { x1: xv, x2: xv, y1: y0 + 1, y2: y0 + bh - 1, stroke: statusColor(e.status), 'stroke-width': 1.3, class: 'tl-req' }));
  });
  svg.append(ticks);
  if (reqs.length) {
    const hit = s('rect', { x: R0, y: y0 - 4, width: R1 - R0, height: bh + 8, fill: 'transparent', class: 'tl-hit' });
    bindTip(hit, () => tipBlock(`The ${reqs.length} most recent logged requests`, [
      `from ${fmt.time(reqs[reqs.length - 1].time)} to ${fmt.time(reqs[0].time)}`,
      'All served by the same registry: no reload in between.']));
    svg.append(hit);
  }
  if (Number.isFinite(startMs)) {
    const ct = clockTicks(startMs, readyS, endS);
    svg.append(axisBottom(xr, { y: axisY, values: ct.values, format: (v) => clockText(startMs + v * 1000, ct.step < 60) }));
  }
  svg.append(
    s('text', { x: R1, y: y0 - 6, 'text-anchor': 'end', class: 'tl-label' }, `now, up ${hms(up)}`),
    s('text', { x: R0, y: y0 + bh + 17, class: 'tl-label' }, s('tspan', { class: 'tl-strong' }, 'load_count '), String(hl.load_count)),
    s('text', { x: R0, y: y0 + bh + 33, class: 'tl-label' }, `${fmt.int(sum(Object.values(hl.requests || {})))} requests logged since`),
    s('text', { x: L0, y: H - 6, class: 'tl-label muted' }, `started ${fmt.time(hl.loaded_at)}`),
    s('text', { x: R1, y: H - 6, 'text-anchor': 'end', class: 'tl-label muted' }, 'ticks: latest logged requests'));

  const logged = sum(Object.values(hl.requests || {}));
  const text = Number.isFinite(reg)
    ? [`Start-up took ${secs(total)}: ${pct(reg / total)} to build the registry (hash, load and parity-check every file) and ${pct((total - reg) / total)} to warm up with one SHAP prediction per model, so no request pays for the first import. `,
      hl.load_count === 1
        ? `It ran once, at ${fmt.time(hl.loaded_at)}; the process has answered ${fmt.int(logged)} logged requests since without reloading (load_count = 1).`
        : `load_count is ${hl.load_count}: the registry was built more than once in this process.`]
    : [`The registry was not built: ${hl.load_error || 'see the server log'}.`];
  mount(el.timeline, svg, phaseTable(hl), caption(2, text, 'GET /health: startup_ms, registry_load_ms, loaded_at, uptime_s, load_count, recent'));
}

// Exact start-up numbers behind Fig. 2. Hovering a row dims the other bar segment.
function phaseTable(hl) {
  const total = Number(hl.startup_ms);
  const reg = hl.registry_load_ms;
  if (!Number.isFinite(total) || total <= 0) return null;
  const rows = Number.isFinite(reg)
    ? [
      { phase: 'Registry build', field: 'registry_load_ms', ms: reg, what: 'SHA-256 of every stored file, checkpoints and preprocessor into memory, parity check', swatch: 'reg' },
      { phase: 'Warm-up', field: `startup_ms ${MINUS} registry_load_ms`, ms: total - reg, what: 'one prediction with SHAP per model', swatch: 'warm' },
    ]
    : [];
  rows.push({ phase: 'Before the first request', field: 'startup_ms', ms: total, what: `once per server start ${DOT} load_count = ${hl.load_count}`, total: true });
  return h('table.table.compact.sys-phases',
    h('thead', h('tr', h('th', { scope: 'col' }, 'Phase'), h('th.r', { scope: 'col' }, 'ms'), h('th.r', { scope: 'col' }, 'share'))),
    h('tbody', rows.map((r) => h('tr', {
      class: r.total ? 'is-total' : null,
      onpointerenter: () => el.timeline?.querySelectorAll('.tl-seg').forEach((n) => n.classList.toggle('is-dim', !!r.swatch && !n.classList.contains(r.swatch))),
      onpointerleave: () => el.timeline?.querySelectorAll('.tl-seg').forEach((n) => n.classList.remove('is-dim')),
    },
      h('td',
        h('div.sys-phase-name', r.swatch ? h(`i.sys-sw.${r.swatch}`) : null, r.phase, h('code.sys-phase-field', r.field)),
        h('div.sys-phase-what', r.what)),
      h('td.r.num', ms1(r.ms)),
      h('td.r.num', pct(r.ms / total, 1))))));
}

// ------------------------------------------------------------------ Detailed: runtime
function renderRuntime() {
  if (!el.runtime || !isDetail()) return;
  const hl = S.health;
  if (!hl) {
    mount(el.runtime, S.healthErr ? errorAlert(S.healthErr) : skeleton(220));
    return;
  }
  const env = S.env;
  const names = [['python', 'Python'], ['fastapi', 'FastAPI'], ['torch', 'PyTorch'], ['numpy', 'NumPy'], ['scikit_learn', 'scikit-learn'], ['pandas', 'pandas']];
  const cells = names.map(([k, label]) => {
    const live = hl.versions?.[k];
    const off = env?.[k];
    if (!live && !off) return null;
    let note;
    let state;
    if (live && off) {
      state = live === off ? 'match' : 'differs';
      note = live === off ? 'same as offline run' : `offline run: ${off}`;
    } else if (live) {
      state = 'live';
      note = env ? 'not recorded offline' : S.envErr ? 'offline run unknown' : 'checking offline run';
    } else {
      state = 'offline';
      note = hl.engine === 'numpy' && (k === 'torch' || k === 'scikit_learn')
        ? 'not needed: this server runs the NumPy engine'
        : 'offline run; /health does not report it';
    }
    return h('div.sys-ver', { dataset: { state } },
      h('span.sys-ver-name', label),
      h('span.sys-ver-v', live || off),
      h('span.sys-ver-note', state === 'match' ? icon('check', 12) : state === 'differs' ? icon('alert', 12) : null, note));
  });
  const matches = names.filter(([k]) => hl.versions?.[k] && env?.[k] && hl.versions[k] === env[k]).length;
  const compared = names.filter(([k]) => hl.versions?.[k] && env?.[k]).length;
  const n5 = Number(hl.requests?.['5xx']) || 0;
  const polls = S.healthRts.filter((p) => p.status === 200 && Number.isFinite(p.ms)).slice(-30);
  const pst = stats(polls.map((p) => p.ms));
  mount(el.runtime,
    h('div.sys-vers', cells),
    S.envErr ? errorAlert(S.envErr, { title: 'Offline environment unavailable' }) : null,
    runtimeFigure(hl, polls, pst),
    caption(3, [
      compared ? `${matches} of ${compared} library versions match the run that produced the benchmarks. ` : '',
      `Top bar: outcomes the server logged since start-up (/health and static files are not logged); 4xx are requests it refused with a JSON error, 5xx would be server faults: ${fmt.int(n5)} so far. `,
      pst ? `Bottom: round trip of this tab's last ${pst.n} /health polls, median ${fmt.ms(pst.median)}.` : '',
    ], 'GET /health: versions, requests; GET /benchmarks: environment; round trips measured by api.js'));
}

function runtimeFigure(hl, polls, pst) {
  const W = 470;
  const H = 150;
  const svg = chartSvg(W, H, { label: 'Request outcomes and /health round trips', cls: 'sys-rt' });
  const req = hl.requests || {};
  const parts = [['2xx', HEX.ok], ['3xx', HEX.ink3], ['4xx', HEX.warn], ['5xx', HEX.error]]
    .map(([k, c]) => ({ k, c, n: Number(req[k]) || 0 }))
    .filter((p) => p.k !== '3xx' || p.n);
  const total = sum(parts.map((p) => p.n));
  svg.append(
    s('text', { x: 14, y: 14, class: 'tl-head' }, 'REQUESTS LOGGED SINCE START-UP'),
    s('text', { x: 456, y: 14, 'text-anchor': 'end', class: 'tl-label mono' }, fmt.int(total)));
  const x = linear([0, Math.max(total, 1)], [14, 456]);
  let acc = 0;
  parts.forEach((p) => {
    if (!p.n) return;
    const rect = s('rect', { x: x(acc), y: 22, width: Math.max(1.5, x(acc + p.n) - x(acc)), height: 14, fill: p.c, class: 'tl-hit' });
    bindTip(rect, () => tipBlock(`${p.k}: ${fmt.int(p.n)}`, [`${pct(p.n / total, 1)} of ${fmt.int(total)} logged requests`]));
    svg.append(rect);
    acc += p.n;
  });
  if (!total) svg.append(s('rect', { x: 14, y: 22, width: 442, height: 14, fill: HEX.paper2 }));
  const step = 442 / parts.length;
  parts.forEach((p, i) => {
    const lx = 14 + i * step;
    svg.append(
      s('rect', { x: lx, y: 46, width: 9, height: 9, rx: 1.5, fill: p.c }),
      s('text', { x: lx + 14, y: 54, class: 'tl-label' }, s('tspan', { class: 'tl-strong' }, `${p.k} `), `${fmt.int(p.n)}${total ? ` (${pct(p.n / total, 1)})` : ''}`));
  });

  svg.append(s('text', { x: 14, y: 84, class: 'tl-head' }, polls.length ? `GET /health ROUND TRIP, THIS TAB, LAST ${polls.length}` : 'GET /health ROUND TRIP, THIS TAB'));
  if (polls.length >= 2 && pst) {
    const xs = linear([0, polls.length - 1], [14, 360]);
    const ys = linear([0, Math.max(pst.max * 1.15, 1)], [140, 94]);
    svg.append(
      s('line', { x1: 14, x2: 360, y1: 140, y2: 140, class: 'tl-base' }),
      s('line', { x1: 14, x2: 360, y1: ys(pst.median), y2: ys(pst.median), class: 'tl-median' }),
      s('path', { d: P(polls.map((p, i) => [xs(i).toFixed(1), ys(p.ms).toFixed(1)])), class: 'tl-spark' }),
      s('circle', { cx: xs(polls.length - 1), cy: ys(polls[polls.length - 1].ms), r: 3, fill: HEX.ink }),
      s('text', { x: 456, y: 108, 'text-anchor': 'end', class: 'tl-label' }, s('tspan', { class: 'tl-strong' }, 'median '), fmt.ms(pst.median)),
      s('text', { x: 456, y: 124, 'text-anchor': 'end', class: 'tl-label' }, `p95 ${fmt.ms(pst.p95)}`),
      s('text', { x: 456, y: 140, 'text-anchor': 'end', class: 'tl-label muted' }, `last ${fmt.ms(polls[polls.length - 1].ms)}`));
  } else {
    svg.append(s('text', { x: 14, y: 118, class: 'tl-label muted' }, 'Collecting polls: one every 5 s while this screen is open.'));
  }
  return svg;
}

// ------------------------------------------------------------------ record source (shared)
function sourceControl() {
  const ctl = segmented([
    { value: 'store', label: 'Current student', title: 'The record shared by Predict, Compare and Stress test' },
    { value: 'default', label: 'Default student', title: 'GET /samples, field "default"' },
  ], S.source, (v) => setSource(v), { size: 'sm', label: 'Which student to send' });
  el.sourceCtls.push(ctl);
  return ctl;
}

function setSource(v) {
  S.source = v;
  onRecord();
}

function syncSourceCtls() {
  if (S.source === 'store' && !hasStoreRecord()) S.source = 'default';
  for (const ctl of el.sourceCtls) {
    ctl.set(S.source);
    const storeBtn = ctl.querySelector('[data-value="store"]');
    if (storeBtn) {
      storeBtn.disabled = !hasStoreRecord() || S.probe.running;
      storeBtn.title = hasStoreRecord() ? 'The record shared by Predict, Compare and Stress test' : 'No student has been opened on Predict, Compare or Stress test yet';
    }
    ctl.querySelectorAll('button').forEach((b) => { if (b !== storeBtn) b.disabled = S.probe.running; });
  }
}

// ------------------------------------------------------------------ endpoints (try live)
function buildEndpointsPanel() {
  el.epRows = new Map();
  const groups = [
    ['Predictions', ROUTES.filter((r) => r.method === 'POST')],
    ['Data and status', ROUTES.filter((r) => r.method === 'GET')],
  ];
  el.apiNotes = h('div.sys-api-notes.tech');
  el.snippet = buildSnippet();
  el.apiPanel = panel({
    title: 'Endpoints',
    sub: h('span', 'Click one to call it live and see the answer time.', h('span.tech', ` JSON in, JSON out; every failure is {"error": {status, code, message, ...}}, never a traceback.`)),
    cls: 'sys-api',
    body: h('div',
      groups.map(([title, routes]) => h('div.sys-ep-group',
        h('div.micro.sys-ep-gtitle', title),
        routes.map((r) => endpointRow(r)))),
      el.apiNotes,
      el.snippet),
  });
  return el.apiPanel;
}

function endpointRow(r) {
  const lastMs = h('span.sys-ep-lastms.tech');
  const last = h('span.sys-ep-last', h('i', { 'aria-hidden': 'true' }), lastMs);
  const head = h('button.sys-ep-head', {
    type: 'button', 'aria-expanded': 'false', title: `${r.method} ${r.path}`,
    onclick: () => toggleEndpoint(r.key),
    onpointerenter: () => setHover({ kind: 'route', key: r.key }),
    onpointerleave: () => setHover(null),
    onfocus: () => setHover({ kind: 'route', key: r.key }),
    onblur: () => setHover(null),
  }, methodTag(r.method), h('code.sys-ep-path', r.path), h('span.sys-ep-plain', r.plain), last, h('span.sys-ep-chev', icon('chevronDown', 16)));
  const body = h('div.sys-ep-body', { hidden: true });
  const row = h('div.sys-ep', { dataset: { routeKey: r.key } }, head, body);
  el.epRows.set(r.key, { row, head, body, last, lastMs });
  updateLast(r);
  return row;
}

function updateLast(r) {
  const row = el.epRows.get(r.key);
  const item = S.lastByRoute.get(r.key);
  if (!row || !item) return;
  row.last.dataset.state = statusClass(item.status);
  row.last.title = `Last call: ${item.status || item.code || 'failed'} in ${fmt.ms(item.ms)}`;
  setText(row.lastMs, fmt.ms(item.ms));
}

function toggleEndpoint(key) {
  if (S.open === key) closeEndpoint();
  else openEndpoint(key, { send: true });
}

function openEndpoint(key, { send = false, scroll = false } = {}) {
  const r = ROUTE_INDEX.get(key);
  if (!r) return;
  const prev = S.open;
  S.open = key;
  S.pin = { kind: 'route', key };
  if (prev && prev !== key) renderEndpointBody(ROUTE_INDEX.get(prev));
  renderEndpointBody(r);
  applyHighlight();
  reveal(el.epRows.get(key)?.row);
  if (scroll) el.epRows.get(key)?.row.scrollIntoView({ behavior: REDUCED ? 'auto' : 'smooth', block: 'center' });
  if (send) sendEndpoint(r);
}

function closeEndpoint() {
  const prev = S.open;
  S.open = null;
  if (S.pin?.kind === 'route') S.pin = null;
  if (prev) renderEndpointBody(ROUTE_INDEX.get(prev));
  applyHighlight();
}

async function callRoute(r) {
  if (r.method === 'GET') return api.get(r.path, { quiet: true });
  const pick = pickRecord(S.source);
  if (r.key !== 'POST /predict/batch' && !pick.record) throw Object.assign(new Error('No student record is available yet: GET /samples has not answered.'), { code: 'no_record' });
  if (r.key === 'POST /predict') return api.post('/predict', { model: proposedKey(), record: pick.record, explain: false }, { quiet: true });
  if (r.key === 'POST /compare') return api.post('/compare', { models: modelKeys(), record: pick.record, explain: false }, { quiet: true });
  // POST /predict/batch: upload the server's own one-row template, exactly as a user would.
  const csv = await api.get('/template.csv', { quiet: true });
  const form = new FormData();
  form.append('file', new Blob([csv], { type: 'text/csv' }), 'eduguard_template.csv');
  form.append('models', proposedKey());
  return api.upload('/predict/batch', form, { quiet: true });
}

async function sendEndpoint(r) {
  if (S.tries.get(r.key)?.busy) return;
  const since = S.seq;
  S.tries.set(r.key, { busy: true });
  renderEndpointBody(r);
  let res;
  let err = null;
  try {
    res = await callRoute(r);
  } catch (e) {
    err = e;
  }
  const call = S.clientLog.find((c) => c.id > since && routeFor(c.method, c.path) === r);
  S.tries.set(r.key, { res, err, status: call?.status ?? err?.status ?? 0, ms: call?.ms ?? err?.roundTripMs ?? null, label: r.method === 'POST' ? postNote(r) : '' });
  if (S.built) renderEndpointBody(r);
}

function postNote(r) {
  if (r.key === 'POST /predict/batch') return `${modelName(proposedKey())} on the server's own template.csv`;
  const who = pickRecord(S.source).label;
  return r.key === 'POST /predict' ? `${modelName(proposedKey())}, ${who}` : `all ${modelKeys().length} models, ${who}`;
}

function sizeText(res) {
  if (typeof res === 'string') return `${fmt.bytes(res.length)} of text`;
  if (res && typeof res === 'object') return `${fmt.bytes(JSON.stringify(res).length)} of JSON`;
  return '';
}

function plainResult(r, res) {
  const n = (v) => fmt.int(v);
  const cls = (name) => h('b', { style: { color: classColor(name) } }, name);
  try {
    switch (r.key) {
      case 'POST /predict': return [`${res.model_name} predicts `, cls(res.prediction), `, ${fmt.pct(res.confidence, 0)} confident.`];
      case 'POST /compare': {
        const k = res.results?.length || 0;
        const maj = res.agreement?.majority;
        return [`${n(k)} models answered; ${n(res.agreement?.votes?.[maj] ?? 0)} of ${n(k)} say `, cls(maj), res.agreement?.same_input_for_all ? ', all from the same encoded input.' : '.'];
      }
      case 'POST /predict/batch': {
        const sm = res.summary || {};
        const key = res.models?.[0] || proposedKey();
        const counts = Object.entries(sm.models?.[key]?.counts || {}).filter(([, c]) => c > 0);
        return [`${fmt.plural(sm.rows, 'row')} read, ${n(sm.valid)} valid`,
          counts.length ? [`; ${modelName(key)} predicts `, counts.map(([name, c], i) => [i ? ', ' : '', cls(name), ` for ${n(c)}`]), '.'] : '.'];
      }
      case 'GET /models': {
        const ms = res.models || [];
        const files = [...ms, ...Object.values(res.shared_artifacts || {})];
        return `${fmt.plural(ms.length, 'model')}, ${n(files.filter((f) => f.verified === true).length)} of ${n(files.length)} files verified.`;
      }
      case 'GET /benchmarks': return `Saved test results for ${fmt.plural(res.models?.length || 0, 'model')}.`;
      case 'GET /dataset': return `${n(res.dataset?.students)} students, ${n(res.fields?.length)} features, explanations checked on ${n(res.explanations?.students)} test students.`;
      case 'GET /health': return `Status "${res.status}", ${fmt.plural(res.models_loaded, 'model')} loaded ${res.load_count === 1 ? 'once' : `${n(res.load_count)} times`}, up ${hms(res.uptime_s)}.`;
      case 'GET /schema': return `${n(res.raw_features?.length)} input fields in ${fmt.plural(res.groups?.length || 0, 'group')}.`;
      case 'GET /samples': return `${fmt.plural(res.students?.length || 0, 'example student')} and one default record.`;
      case 'GET /stress': return `${fmt.plural(res.cases?.length || 0, 'stress-test file')}.`;
      case 'GET /template.csv': {
        const lines = String(res).trim().split(/\r?\n/);
        return `A header of ${n(lines[0].split(';').length)} columns and ${fmt.plural(lines.length - 1, 'example row')}.`;
      }
      case 'GET /audit': {
        const files = res.files || [];
        const imp = res.forbidden_modules_imported || [];
        return `${n(res.code_map?.length)} code locations, ${n(files.filter((f) => f.verified).length)} of ${n(files.length)} fingerprints verified, training modules imported: ${imp.length ? imp.join(', ') : 'none'}.`;
      }
      case 'GET /': return `The web page itself, ${fmt.bytes(String(res).length)} of HTML.`;
      default: return '';
    }
  } catch {
    return '';
  }
}

function responseView(res) {
  if (typeof res === 'string') return h('pre.sys-code', res.length > 1200 ? `${res.slice(0, 1200)}…` : res);
  if (!isObj(res)) return null;
  const big = JSON.stringify(res).length > 20000;
  if (!big) return jsonView(res, { maxHeight: 280 });
  return h('div',
    h('div.sys-chips', Object.entries(res).map(([k, v]) => h('code.sys-chip', `${k}${Array.isArray(v) ? ` [${v.length}]` : isObj(v) ? ` {${Object.keys(v).length}}` : `: ${String(v).slice(0, 24)}`}`))),
    h('p.small.muted', 'Large response: only the top-level keys are shown.'));
}

function renderEndpointBody(r) {
  const row = r && el.epRows.get(r.key);
  if (!row) return;
  const open = S.open === r.key;
  row.row.classList.toggle('is-open', open);
  row.head.setAttribute('aria-expanded', String(open));
  row.body.hidden = !open;
  if (!open) {
    mount(row.body);
    return;
  }
  const tr = S.tries.get(r.key);
  const done = tr && !tr.busy;
  const bar = [h('button.btn.btn-sm', { type: 'button', disabled: tr?.busy || null, onclick: () => sendEndpoint(r) }, icon('play', 12), done ? 'Send again' : 'Send')];
  if (tr?.busy) bar.push(h('span.small.muted', 'Waiting for the answer…'));
  else if (done) bar.push(statusTag(tr.status, tr.err?.code), h('span.sys-ep-ms', fmt.ms(tr.ms)), tr.res !== undefined ? h('span.small.muted.tech', sizeText(tr.res)) : null);
  if (r.method === 'POST') bar.push(h('span.small.muted', done ? tr.label : postNote(r)));
  if (r.key === 'POST /predict/batch') bar.push(h('span.spacer'), h('button.btn.btn-sm.btn-quiet', { type: 'button', onclick: () => S.ctx?.navigate('batch') }, icon('upload', 14), 'Open Batch CSV'));
  let result = null;
  if (done && tr.err) result = errorAlert(tr.err, { title: tr.err.code === 'no_record' ? 'Nothing to send' : undefined });
  else if (done) result = h('p.sys-ep-summary', plainResult(r, tr.res));
  const fact = (label, value) => h('div.sys-ep-fact', h('dt', label), h('dd', value));
  mount(row.body,
    h('div.sys-ep-bar', bar),
    result,
    h('div.sys-ep-tech.tech',
      h('dl.sys-ep-dl', fact('Served from', r.served), fact('Request', requestCell(r)), fact('Key response fields', responseCell(r))),
      done && tr.res !== undefined ? responseView(tr.res) : null));
}

function openapiFields(name) {
  const schema = S.openapi?.components?.schemas?.[name];
  if (!isObj(schema?.properties)) return null;
  const required = new Set(schema.required || []);
  return Object.entries(schema.properties).map(([field, def]) => {
    const parts = [];
    if (def.default !== undefined) parts.push(`= ${JSON.stringify(def.default)}`);
    if (required.has(field)) parts.push('required');
    if (def.minimum != null || def.maximum != null) parts.push(`${fmt.value(def.minimum)} to ${fmt.value(def.maximum)}`);
    if (def.format === 'binary' || def.anyOf?.some((a) => a.format === 'binary')) parts.push('file');
    return { field, meta: parts.join(', '), description: def.description || '' };
  });
}

function requestCell(r) {
  if (r.method === 'GET') return h('span.muted', 'no body');
  const fields = r.schema ? openapiFields(r.schema) : null;
  const lines = [h('div.sys-req-type', r.multipart ? 'multipart/form-data' : 'application/json')];
  if (fields) {
    fields.forEach((f) => lines.push(h('div.sys-req-field', h('code', f.field), f.meta ? h('span.sys-req-meta', ` ${f.meta}`) : null, f.description ? h('div.sys-req-desc', f.description) : null)));
  } else {
    lines.push(h('div.sys-req-desc', S.openapiErr ? 'Field list unavailable: /openapi.json failed.' : 'Loading the field list from /openapi.json…'));
  }
  if (r.multipart && Number.isFinite(S.schema?.max_rows)) lines.push(h('div.sys-req-desc', `at most ${fmt.int(S.schema.max_rows)} rows per file (GET /schema, max_rows)`));
  return lines;
}

function responseCell(r) {
  const fields = r.key === 'GET /benchmarks' ? S.benchKeys : r.response;
  const chips = fields ? h('div.sys-chips', fields.map((f) => h('code.sys-chip', f))) : h('span.muted', S.envErr ? 'unavailable' : 'loading keys…');
  if (r.key !== 'POST /predict/batch') return chips;
  const byStatus = new Map();
  (S.stress?.cases || []).filter((c) => Number(c.expect_status) >= 400 && c.expect_code).forEach((c) => {
    const k = Number(c.expect_status);
    if (!byStatus.has(k)) byStatus.set(k, new Set());
    byStatus.get(k).add(c.expect_code);
  });
  const errors = [...byStatus.entries()].sort((a, b) => a[0] - b[0]);
  return [chips, errors.length
    ? h('div.sys-req-desc', 'refusals exercised by GET /stress: ', errors.map(([st, codes], i) => [i ? '; ' : '', h('b', String(st)), ` ${[...codes].join(', ')}`]))
    : S.stressErr ? h('div.sys-req-desc', 'error codes unavailable: GET /stress failed') : null];
}

// Detailed notes under the list; also refreshes an open endpoint once /openapi.json arrives.
function renderApiExtras() {
  if (!el.apiNotes) return;
  const notes = [];
  if (S.openapi?.paths) {
    const documented = [];
    for (const [path, ops] of Object.entries(S.openapi.paths)) for (const m of Object.keys(ops)) documented.push(`${m.toUpperCase()} ${path}`);
    const hidden = ROUTES.filter((r) => !documented.includes(r.key)).map((r) => r.key);
    notes.push(h('p', `FastAPI also serves /openapi.json, the machine-readable schema: ${fmt.plural(documented.length, 'documented operation')}${hidden.length ? `; ${hidden.join(', ')} and /stress/<name> are kept out of it on purpose` : ''}. Its /docs page would load Swagger UI from a CDN, so the app documents its API here instead and still works offline.`));
  } else if (S.openapiErr) {
    notes.push(errorAlert(S.openapiErr, { title: '/openapi.json could not be read', actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => reloadOpenapi() }, icon('refresh', 14), 'Try again')] }));
  }
  if (S.stressErr) notes.push(errorAlert(S.stressErr, { title: 'GET /stress failed' }));
  mount(el.apiNotes, notes);
  if (S.open) renderEndpointBody(ROUTE_INDEX.get(S.open));
}

async function reloadOpenapi() {
  try {
    S.openapi = await api.get('/openapi.json', { quiet: true });
    S.openapiErr = null;
  } catch (err) {
    S.openapiErr = err;
  }
  renderApiExtras();
}

// ------------------------------------------------------------------ Detailed: terminal snippet
function snippetBody() {
  return { model: S.snippet.model, explain: S.snippet.explain, record: pickRecord(S.source).record };
}

function snippetText(lang) {
  const json = JSON.stringify(snippetBody(), null, 2);
  const origin = window.location.origin;
  if (lang === 'ps') {
    return [
      "$body = @'", json, "'@",
      '$params = @{',
      "  Method      = 'Post'",
      `  Uri         = '${origin}/predict'`,
      "  ContentType = 'application/json'",
      '  Body        = $body',
      '}',
      '$r = Invoke-RestMethod @params',
      '$r | Select-Object model_name, prediction, confidence, server_ms',
    ].join('\n');
  }
  return [`curl -s -X POST ${origin}/predict \\`, '  -H "Content-Type: application/json" \\', "  --data-binary @- <<'JSON'", json, 'JSON'].join('\n');
}

const SNIPPETS = [
  { lang: 'bash', title: 'curl', sub: 'bash, Git Bash, macOS, Linux' },
  { lang: 'ps', title: 'PowerShell', sub: 'Invoke-RestMethod, Windows 5.1 and 7' },
];

function buildSnippet() {
  el.snipModelHost = h('span.sys-snip-model');
  el.snipExplain = switchCtl('explain (SHAP)', S.snippet.explain, (on) => { S.snippet.explain = on; renderSnippet(); });
  el.snipLabel = h('span.small.muted');
  el.snip = {};
  const blocks = SNIPPETS.map(({ lang, title, sub }) => {
    const code = h('pre.sys-code', { tabindex: 0, 'aria-label': `${title} command that calls POST /predict` });
    const copy = h('button.btn.btn-sm', { type: 'button', title: `Copy the ${title} command`, onclick: () => copySnippet(lang) }, icon('copy', 14), `Copy ${title}`);
    el.snip[lang] = { code, copy };
    return h('div.sys-snip-block',
      h('div.sys-snip-bhead', h('b', title), h('span.small.muted', sub), h('span.spacer'), copy),
      code);
  });
  return h('div.sys-snippet.tech',
    h('div.sys-snip-head', h('h4', 'Call POST /predict from a terminal'), el.snipLabel),
    h('div.sys-snip-controls', el.snipModelHost, el.snipExplain, sourceControl()),
    h('div.sys-snip-grid', blocks));
}

function renderSnippet() {
  if (!el.snip) return;
  const sn = S.snippet;
  const models = S.models?.models?.length ? S.models.models.map((m) => ({ value: m.key, label: m.name })) : MODEL_KEYS.map((k) => ({ value: k, label: MODEL_SHORT[k] }));
  if (!models.some((m) => m.value === sn.model)) sn.model = models[0].value;
  if (!el.snipModel || el.snipModel.options.length !== models.length) {
    el.snipModel = selectCtl(models, sn.model, (v) => { sn.model = v; renderSnippet(); }, { 'aria-label': 'Model for the command' });
    el.snipModel.classList.add('sys-snip-select');
    mount(el.snipModelHost, el.snipModel);
  }
  const pick = pickRecord(S.source);
  setText(el.snipLabel, pick.record ? `Body built from ${pick.label}; both commands send the same JSON.` : 'No student available yet.');
  for (const { lang } of SNIPPETS) {
    el.snip[lang].code.textContent = pick.record ? snippetText(lang) : '';
    el.snip[lang].copy.disabled = !pick.record;
  }
}

async function copySnippet(lang) {
  const ok = await copyText(snippetText(lang));
  toast(ok ? `${lang === 'ps' ? 'PowerShell' : 'curl'} command copied.` : 'Copy failed; select the text instead.', ok ? 'ok' : 'warn');
}

// ------------------------------------------------------------------ speed test (latency probe)
function buildProbePanel() {
  el.probeN = segmented(PROBE_SIZES.map((n) => ({ value: n, label: `${n} requests` })), S.probe.n, (v) => { S.probe.n = v; renderProbe(); }, { size: 'sm', label: 'Number of requests' });
  el.probeRun = h('button.btn.btn-sm.sys-probe-run', { type: 'button', onclick: () => (S.probe.running ? stopProbe() : runProbe()) });
  el.probeSub = h('span');
  el.probeStatus = h('div.sys-probe-status', { 'aria-live': 'polite' });
  el.probeError = h('div.sys-probe-error');
  el.probeSummary = h('div.sys-psum');
  el.probeBody = h('div.sys-probe-body.tech');
  el.probePanel = panel({
    title: 'Speed test',
    sub: el.probeSub,
    actions: [h('span.tech.sys-probe-ctl', sourceControl(), el.probeN), el.probeRun],
    cls: 'sys-probe', id: 'sys-probe',
    body: h('div', el.probeStatus, el.probeError, el.probeSummary, el.probeBody),
  });
  return el.probePanel;
}

function renderProbeHead() {
  if (!el.probeRun) return;
  const p = S.probe;
  syncSourceCtls();
  el.probeN.querySelectorAll('button').forEach((b) => { b.disabled = p.running; });
  mount(el.probeRun, p.running ? [h('span.sys-spin', { 'aria-hidden': 'true' }), 'Stop'] : [icon('play', 13), `Run ${p.n} requests`]);
  mount(el.probeSub, `Sends one student to all ${modelKeys().length} models, ${p.n} times in a row, and times each answer.`,
    h('span.tech', ` POST /compare with explain: false, one call after the other.`));
  const pick = pickRecord(S.source);
  const done = p.calls.length;
  let status;
  if (p.running) {
    status = [
      h('div.sys-progress', { role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': p.n, 'aria-valuenow': done }, h('i', { style: { width: `${(100 * done) / p.n}%` } })),
      h('span', `Request ${Math.min(done + 1, p.n)} of ${p.n}, with ${p.label}`),
    ];
  } else if (done) {
    const partial = done < p.n;
    status = h('span', `${fmt.plural(done, 'request')} at ${fmt.time(p.started)}, with ${p.label}`,
      partial ? ` ${DOT} stopped after ${done} of ${p.n}${p.stoppedByHide ? ' because you left the screen' : ''}` : '',
      pick.label !== p.label ? ` ${DOT} the chosen student has changed; run again to measure it` : '');
  } else if (p.error && p.started) {
    status = h('span', `The run started at ${fmt.time(p.started)} got no answer to its first request; nothing was measured.`);
  } else {
    status = null;
  }
  mount(el.probeStatus, status);
  el.probeStatus.hidden = !status;
}

function stopProbe() {
  S.probe.stop = true;
  renderProbeHead();
}

function parseCompare(res, i) {
  const forward = {};
  const preds = {};
  for (const r of res.results || []) {
    forward[r.model] = r.latency_breakdown_ms?.model_forward;
    preds[r.model] = { label: r.prediction, probs: JSON.stringify(r.probabilities) };
  }
  const sumForward = sum(Object.values(forward).filter((v) => Number.isFinite(v)));
  const validation = res.input?.validation_ms;
  const preprocessing = res.input?.preprocessing_ms;
  const server = res.server_ms;
  const rt = res._roundTripMs;
  return {
    i, rt, server, validation, preprocessing, forward, sumForward, preds,
    other: server - validation - preprocessing - sumForward,
    outside: rt - server,
    fingerprint: res.input?.fingerprint,
    majority: res.agreement?.majority,
  };
}

async function runProbe() {
  const p = S.probe;
  if (p.running) return;
  const pick = pickRecord(S.source);
  p.error = null;
  if (!pick.record) {
    p.error = { code: 'no_record', message: 'There is no student to send yet: open one on Predict, or wait for GET /samples.' };
    renderProbe();
    return;
  }
  Object.assign(p, { running: true, stop: false, calls: [], label: pick.label, origin: pick.origin, started: new Date(), finished: null, keys: modelKeys(), stoppedByHide: false });
  renderProbe();
  for (let i = 0; i < p.n && !p.stop; i += 1) {
    try {
      const res = await api.post('/compare', { models: p.keys, record: pick.record, explain: false }, { quiet: true, timeout: 20000 });
      p.calls.push(parseCompare(res, i + 1));
    } catch (err) {
      p.error = err;
      break;
    }
    if (S.built) renderProbe(true);
  }
  p.running = false;
  p.finished = new Date();
  if (S.built) renderProbe();
}

function analyse(calls, keys) {
  const pick = (f) => stats(calls.map(f));
  return {
    n: calls.length, keys,
    rt: pick((c) => c.rt),
    server: pick((c) => c.server),
    validation: pick((c) => c.validation),
    preprocessing: pick((c) => c.preprocessing),
    sumForward: pick((c) => c.sumForward),
    other: pick((c) => c.other),
    outside: pick((c) => c.outside),
    forward: Object.fromEntries(keys.map((k) => [k, pick((c) => c.forward[k])])),
    fingerprints: new Set(calls.map((c) => c.fingerprint)),
    changed: keys.filter((k) => new Set(calls.map((c) => c.preds[k]?.probs)).size > 1),
    // A round trip shorter than the server's own handler time is impossible on a real clock;
    // it means this browser's timer is coarse or virtual (for example a headless capture).
    clockOff: calls.filter((c) => Number.isFinite(c.rt) && Number.isFinite(c.server) && c.rt < c.server).length > calls.length / 2,
  };
}

// live: true while a run is going; the heavy Detailed figures are drawn only when it ends.
function renderProbe(live = false) {
  if (!el.probeBody) return;
  const p = S.probe;
  renderProbeHead();
  if (p.error) {
    const actions = [h('button.btn.btn-sm', { type: 'button', onclick: () => runProbe() }, icon('refresh', 14), 'Try again')];
    if (p.origin === 'store' && p.error.status === 422) {
      actions.unshift(h('button.btn.btn-sm', { type: 'button', onclick: () => { setSource('default'); runProbe(); } }, 'Use the default student'));
    }
    mount(el.probeError, p.error.code === 'no_record'
      ? alertBox({ kind: 'warn', title: 'Nothing to send', message: p.error.message })
      : errorAlert(p.error, { title: `The speed test stopped at request ${p.calls.length + 1}`, actions, onClose: () => { p.error = null; } }),
    p.calls.length ? h('p.small.muted', `The ${p.calls.length} completed requests are kept below.`) : null);
  } else {
    mount(el.probeError);
  }
  if (!p.calls.length) {
    el.bars = null;
    mount(el.probeSummary, p.running ? skeleton(120) : emptyState('clock', 'Not run yet', `Press Run to time ${p.n} requests in a row.`));
    mount(el.probeBody);
    return;
  }
  const an = analyse(p.calls, p.keys);
  renderProbeSummary(p, an);
  if (live || !isDetail()) return;
  mount(el.probeBody,
    compositionFigure(an),
    h('div.grid-2.sys-probe-grid', timingFigure(an, p.calls), perModelFigure(an, p.calls)),
    h('div.sys-probe-foot', modelTable(an), probeTakeaway(an)));
}

// Simple level: three numbers and one bar per request, updated in place while the run goes.
function renderProbeSummary(p, an) {
  if (!el.bars || el.bars.length !== p.n || !el.probeSummary.contains(el.barsWrap)) {
    el.bars = Array.from({ length: p.n }, () => h('i.sys-bar.empty'));
    el.barMed = h('span.sys-bar-med');
    el.barsWrap = h('div.sys-bars', { role: 'img', 'aria-label': 'Answer time of every request, in order' }, el.bars, el.barMed);
    el.psum = {};
    const stat = (key, label) => {
      el.psum[key] = { value: h('div.sys-psum-value'), label: h('div.sys-psum-label', label) };
      return h('div.sys-psum-stat', el.psum[key].value, el.psum[key].label);
    };
    mount(el.probeSummary,
      h('div.sys-psum-stats', stat('time', 'typical answer time'), stat('answered', 'requests answered'), stat('same', 'same answer every time')),
      h('div.sys-psum-chart', el.barsWrap, h('div.sys-bars-axis', h('span', 'first request'), h('span', 'last'))));
  }
  const useServer = an.clockOff;
  const vals = p.calls.map((c) => (useServer ? c.server : c.rt));
  const max = Math.max(1, ...vals.filter(Number.isFinite)) * 1.1;
  const med = (useServer ? an.server : an.rt)?.median;
  el.bars.forEach((bar, i) => {
    const v = vals[i];
    if (!Number.isFinite(v)) {
      bar.className = 'sys-bar empty';
      bar.style.height = '';
      bar.title = '';
      return;
    }
    bar.className = 'sys-bar';
    bar.style.height = `${Math.max(3, (100 * v) / max).toFixed(1)}%`;
    bar.title = `request ${i + 1}: ${fmt.ms(v)}`;
  });
  el.barMed.style.bottom = Number.isFinite(med) ? `${((100 * med) / max).toFixed(1)}%` : '-10px';
  el.barMed.title = `median ${fmt.ms(med)}`;
  setText(el.psum.time.value, fmt.ms(med));
  setText(el.psum.time.label, useServer ? 'typical time inside the server (median)' : 'typical answer time (median)');
  setText(el.psum.answered.value, `${p.calls.length}/${p.n}`);
  const same = an.fingerprints.size === 1 && !an.changed.length;
  setText(el.psum.same.value, same ? 'Yes' : 'No');
  setText(el.psum.same.label, same ? 'same answer every time' : 'answers changed between requests');
  el.psum.same.value.dataset.state = same ? 'ok' : 'bad';
}

function highlightModel(key) {
  if (!el.probeBody) return;
  el.probeBody.querySelectorAll('[data-model]').forEach((n) => {
    n.classList.toggle('is-hl', !!key && n.dataset.model === key);
    n.classList.toggle('is-dim', !!key && n.dataset.model !== key);
  });
}

function compositionFigure(an) {
  const W = 1000;
  const H = 136;
  const X0 = 12;
  const X1 = 988;
  const Y = 40;
  const BH = 28;
  const svg = chartSvg(W, H, { label: 'Mean composition of one probe call', cls: 'sys-comp' });
  svg.append(s('defs', hatch('sys-comp-rest', HEX.ink4, HEX.paper2, 0.45), hatch('sys-comp-out', HEX.ink4, HEX.card, 0.85)));
  const segs = [
    { key: 'validation', label: 'validate', st: an.validation, fill: HEX.rule2, ink: HEX.ink, tipText: 'input.validation_ms: field rules and range checks on the raw record' },
    { key: 'preprocessing', label: 'encode once', st: an.preprocessing, fill: HEX.ink3, ink: HEX.card, tipText: 'input.preprocessing_ms: one tensor, used by every model' },
    ...an.keys.map((k) => ({ key: k, label: modelName(k), st: an.forward[k], fill: modelColor(k), ink: HEX.card, model: k, tipText: 'results[].latency_breakdown_ms.model_forward' })),
    { key: 'other', label: 'rest of the handler', st: an.other, fill: 'url(#sys-comp-rest)', ink: HEX.ink, tipText: 'server_ms minus validation, encoding and forward passes' },
    { key: 'outside', label: 'outside the handler', st: an.outside, fill: 'url(#sys-comp-out)', ink: HEX.ink, tipText: 'round trip minus server_ms: HTTP, JSON, middleware, gzip, loopback, fetch()' },
  ];
  const total = sum(segs.map((g) => Math.max(0, g.st?.mean ?? 0))) || 1;
  const x = linear([0, total], [X0, X1]);
  let acc = 0;
  for (const g of segs) {
    g.v = Math.max(0, g.st?.mean ?? 0);
    g.x0 = x(acc);
    acc += g.v;
    g.x1 = x(acc);
  }
  for (const g of segs) {
    const w = Math.max(0.8, g.x1 - g.x0);
    const node = s('g', { class: 'comp-seg', dataset: g.model ? { model: g.model } : {} });
    node.append(s('rect', { x: g.x0, y: Y, width: w, height: BH, fill: g.fill, stroke: HEX.card, 'stroke-width': 0.8 }));
    const valueText = fmt.ms(g.v);
    const full = `${g.label} ${valueText}`;
    if (!g.model && w >= full.length * 6.6 + 12) {
      node.append(s('text', { x: g.x0 + 6, y: Y + BH / 2, 'dominant-baseline': 'middle', style: { fill: g.ink }, class: 'comp-in' }, s('tspan', { class: 'comp-strong' }, `${g.label} `), valueText));
    } else if (w >= valueText.length * 6.6 + 8) {
      node.append(s('text', { x: g.x0 + w / 2, y: Y + BH / 2, 'dominant-baseline': 'middle', 'text-anchor': 'middle', style: { fill: g.ink }, class: 'comp-in' }, valueText));
    }
    bindTip(node, () => tipBlock(g.label, [
      `mean ${fmt.ms(g.v)} ${DOT} median ${fmt.ms(g.st?.median)} ${DOT} ${pct(g.v / total, 1)} of the round trip`,
      g.tipText,
    ]));
    if (g.model) {
      node.addEventListener('pointerenter', () => highlightModel(g.model));
      node.addEventListener('pointerleave', () => highlightModel(null));
    }
    svg.append(node);
  }
  const fw = segs.filter((g) => g.model);
  if (fw.length) {
    const gx0 = fw[0].x0;
    const gx1 = fw[fw.length - 1].x1;
    const label = `${fw.length} forward passes ${DOT} ${fmt.ms(sum(fw.map((g) => g.v)))}`;
    const wide = gx1 - gx0 >= label.length * 6.6;
    svg.append(
      s('path', { d: `M${gx0},${Y - 4} V${Y - 10} H${gx1} V${Y - 4}`, class: 'comp-bracket' }),
      s('text', { x: wide ? (gx0 + gx1) / 2 : gx0, y: Y - 15, 'text-anchor': wide ? 'middle' : 'start', class: 'comp-label' }, label));
  }
  const server = an.server.mean;
  const xs = x(Math.min(server, total));
  svg.append(
    s('path', { d: `M${X0},${Y + BH + 4} V${Y + BH + 10} H${xs - 2} V${Y + BH + 4}`, class: 'comp-bracket' }),
    s('text', { x: (X0 + xs) / 2, y: Y + BH + 25, 'text-anchor': 'middle', class: 'comp-label' }, `route handler, server_ms ${fmt.ms(server)} (${pct(server / total)})`),
    s('path', { d: `M${xs + 2},${Y + BH + 4} V${Y + BH + 10} H${X1} V${Y + BH + 4}`, class: 'comp-bracket' }),
    s('text', { x: X1, y: Y + BH + 25, 'text-anchor': 'end', class: 'comp-label' }, `outside ${fmt.ms(Math.max(0, an.outside.mean))}`),
    s('text', { x: X0, y: H - 8, class: 'comp-total' }, s('tspan', { class: 'comp-strong' }, `round trip, mean of ${an.n} calls: ${fmt.ms(an.rt.mean)}`), ` ${DOT} median ${fmt.ms(an.rt.median)} ${DOT} p95 ${fmt.ms(an.rt.p95)}`));
  return h('figure.sys-fig', svg, caption(4, `Where the time of one POST /compare goes, as the mean of ${an.n} calls (means add up; medians do not). The record is validated and encoded once and the same tensor is fed to every model, so the encoding cost is paid once per request, not once per model.`, 'POST /compare: input.validation_ms, input.preprocessing_ms, results[].latency_breakdown_ms, server_ms; round trip from api.js'));
}

// Fig. 5: every call as a dot on a log axis with median, p95 and interquartile range.
function timingFigure(an, calls) {
  const first = calls[0];
  const rest = stats(calls.slice(1).map((c) => c.rt));
  const firstNote = rest && first.rt > rest.p95 ? ` The first call (${fmt.ms(first.rt)}) is slower than the p95 of the others, which is why medians are quoted rather than means.` : '';
  const gap = an.rt && an.server ? an.rt.median - an.server.median : null;
  return h('figure.sys-fig',
    h('div.sys-fig-head', distKey(false)),
    distChart(an, calls),
    caption(5, [
      `Round trip: median ${fmt.ms(an.rt?.median)}, p95 ${fmt.ms(an.rt?.p95)}. server_ms: median ${fmt.ms(an.server?.median)}, p95 ${fmt.ms(an.server?.p95)}. `,
      an.clockOff ? 'This browser reports round trips shorter than server_ms, so its timer is coarse or virtual and the round-trip row is not meaningful here.'
        : gap != null ? `The medians differ by ${fmt.ms(Math.max(0, gap))}, the time spent outside the route handler (HTTP, JSON, loopback, fetch).` : '',
      firstNote,
    ], 'POST /compare: server_ms, input.preprocessing_ms, results[].latency_breakdown_ms; round trip from api.js'));
}

function distKey(withOffline) {
  return h('div.sys-fw-key',
    h('span', h('i.sys-k-dot'), 'one call'),
    h('span', h('i.sys-k-iqr'), 'IQR'),
    h('span', h('i.sys-k-med'), 'median'),
    h('span', h('i.sys-k-p95'), 'p95'),
    withOffline ? h('span', h('i.sys-k-off'), 'offline benchmark') : null);
}

function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e += 1) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo && v <= hi) out.push(Number(v.toPrecision(3)));
    }
  }
  return out.length > 7 ? out.filter((v) => Math.abs(Math.log10(v) % 1) < 1e-9) : out;
}

function logScale(values, x0, x1, pad) {
  const lo = Math.min(...values) / pad;
  const hi = Math.max(...values) * pad;
  const lx = linear([Math.log10(lo), Math.log10(hi)], [x0, x1]);
  return { x: (v) => lx(Math.log10(clamp(v, lo, hi))), ticks: logTicks(lo, hi) };
}

function distChart(an, calls) {
  const W = 480;
  const H = 232;
  const L = 112;
  const R = 132;
  const top = 22;
  const rowH = 36;
  const k = an.keys.length;
  const rows = [
    { label: 'round trip', st: an.rt, get: (c) => c.rt, color: HEX.ink, strong: true, what: 'Measured in this tab by api.js, until the whole body has arrived.' },
    { label: 'server_ms', st: an.server, get: (c) => c.server, color: HEX.ink2, strong: true, what: 'Reported by the route handler.' },
    { label: 'encode once', st: an.preprocessing, get: (c) => c.preprocessing, color: HEX.ink3, what: 'input.preprocessing_ms' },
    { label: `${k} forward ${k === 1 ? 'pass' : 'passes'}`, st: an.sumForward, get: (c) => c.sumForward, color: HEX.ink3, what: 'Sum of results[].latency_breakdown_ms.model_forward.' },
  ].filter((r) => r.st);
  const vals = rows.flatMap((r) => calls.map(r.get)).filter((v) => v > 0);
  if (!vals.length) return emptyState('chart', 'No timings', 'The responses carried no timing fields.');
  const { x, ticks } = logScale(vals, L, W - R, 1.25);
  const axisY = top + rows.length * rowH + 4;
  const svg = chartSvg(W, H, { label: 'Distribution of round trip and server time over the probe calls', cls: 'sys-fw sys-dist' });
  svg.append(
    s('g.grid', ticks.map((v) => s('line', { x1: x(v), x2: x(v), y1: top, y2: axisY }))),
    s('g.axis', s('line', { x1: L, x2: W - R, y1: axisY, y2: axisY }), ticks.map((v) => s('text', { x: x(v), y: axisY + 15, 'text-anchor': 'middle' }, fmt.value(v)))),
    s('text', { x: (L + W - R) / 2, y: axisY + 34, 'text-anchor': 'middle', class: 'label' }, 'ms per call (log scale)'),
    s('text', { x: W - 66, y: top - 8, 'text-anchor': 'end', class: 'fw-head' }, 'median'),
    s('text', { x: W - 4, y: top - 8, 'text-anchor': 'end', class: 'fw-head' }, 'p95'));
  rows.forEach((r, ri) => {
    const mid = top + ri * rowH + rowH / 2;
    const st = r.st;
    const g = s('g', { class: 'fw-row' });
    g.append(
      s('rect', { x: 0, y: mid - rowH / 2, width: W, height: rowH, class: 'fw-bg' }),
      s('rect', { x: x(st.p25), y: mid - 8, width: Math.max(1.5, x(st.p75) - x(st.p25)), height: 16, rx: 2, class: 'fw-iqr' }),
      s('text', { x: L - 10, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', class: r.strong ? 'fw-name strong' : 'fw-name' }, r.label));
    calls.forEach((c, i) => {
      const v = r.get(c);
      if (!(v > 0)) return;
      g.append(s('circle', { cx: x(v).toFixed(1), cy: (mid + (((i * 7) % 5) - 2) * 2.6).toFixed(1), r: 2.8, style: { fill: r.color }, class: 'fw-dot' }));
    });
    g.append(
      s('line', { x1: x(st.p95), x2: x(st.p95), y1: mid - 9, y2: mid + 9, class: 'fw-p95' }),
      s('line', { x1: x(st.median), x2: x(st.median), y1: mid - 12, y2: mid + 12, class: 'fw-median' }),
      s('text', { x: W - 66, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', class: 'fw-value' }, fmt.ms(st.median)),
      s('text', { x: W - 4, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', class: 'fw-value muted' }, fmt.ms(st.p95)));
    bindTip(g, () => tipBlock(r.label, [`median ${fmt.ms(st.median)} ${DOT} p95 ${fmt.ms(st.p95)} ${DOT} n = ${st.n}`, r.what]));
    svg.append(g);
  });
  return svg;
}

function perModelFigure(an, calls) {
  const W = 480;
  const H = 232;
  const L = 104;
  const R = 62;
  const top = 24;
  const rowH = 32;
  const axisY = top + an.keys.length * rowH + 4;
  const svg = chartSvg(W, H, { label: 'Forward-pass time per model', cls: 'sys-fw' });
  const vals = [];
  for (const k of an.keys) {
    calls.forEach((c) => { if (c.forward[k] > 0) vals.push(c.forward[k]); });
    const off = modelInfo(k)?.test_metrics?.latency_ms;
    if (off > 0) vals.push(off);
  }
  if (!vals.length) return h('figure.sys-fig', emptyState('chart', 'No forward timings', 'The responses carried no model_forward values.'));
  const { x, ticks } = logScale(vals, L, W - R, 1.3);
  svg.append(
    s('g.grid', ticks.map((v) => s('line', { x1: x(v), x2: x(v), y1: top, y2: axisY }))),
    s('g.axis', s('line', { x1: L, x2: W - R, y1: axisY, y2: axisY }), ticks.map((v) => s('text', { x: x(v), y: axisY + 15, 'text-anchor': 'middle' }, fmt.value(v)))),
    s('text', { x: (L + W - R) / 2, y: axisY + 34, 'text-anchor': 'middle', class: 'label' }, 'forward pass, ms (log scale)'),
    s('text', { x: W - 4, y: top - 8, 'text-anchor': 'end', class: 'fw-head' }, 'median'));
  an.keys.forEach((k, ri) => {
    const st = an.forward[k];
    const mid = top + ri * rowH + rowH / 2;
    const off = modelInfo(k)?.test_metrics?.latency_ms;
    const g = s('g', { class: 'fw-row', dataset: { model: k } });
    g.append(
      s('rect', { x: 0, y: mid - rowH / 2, width: W, height: rowH, class: 'fw-bg' }),
      s('text', { x: L - 10, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', class: k === proposedKey() ? 'fw-name ours' : 'fw-name' }, modelName(k)));
    if (st) g.append(s('rect', { x: x(st.p25), y: mid - 8, width: Math.max(1.5, x(st.p75) - x(st.p25)), height: 16, rx: 2, class: 'fw-iqr' }));
    calls.forEach((c, i) => {
      const v = c.forward[k];
      if (!(v > 0)) return;
      g.append(s('circle', { cx: x(v).toFixed(1), cy: (mid + (((i * 7) % 5) - 2) * 2.6).toFixed(1), r: 2.8, fill: modelColor(k), class: 'fw-dot' }));
    });
    if (st) {
      g.append(
        s('line', { x1: x(st.p95), x2: x(st.p95), y1: mid - 7, y2: mid + 7, class: 'fw-p95' }),
        s('line', { x1: x(st.median), x2: x(st.median), y1: mid - 11, y2: mid + 11, class: 'fw-median' }),
        s('text', { x: W - 4, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', class: 'fw-value' }, fmt.ms(st.median)));
    }
    if (off > 0) g.append(s('path', { d: `M${x(off)},${mid - 5} l5,5 l-5,5 l-5,-5 z`, class: 'fw-off' }));
    bindTip(g, () => tipBlock(`${modelName(k)}: forward pass`, [
      st ? `median ${fmt.ms(st.median)} ${DOT} p95 ${fmt.ms(st.p95)} ${DOT} n = ${st.n}` : 'no values',
      off > 0 ? `offline benchmark ${fmt.ms(off)}` : 'no offline benchmark',
    ]));
    g.addEventListener('pointerenter', () => highlightModel(k));
    g.addEventListener('pointerleave', () => highlightModel(null));
    svg.append(g);
  });
  return h('figure.sys-fig', h('div.sys-fig-head', distKey(true)), svg,
    caption(6, 'Forward pass of each model in every call (model_forward). The diamond is the offline benchmark: the median of 5 timing runs, each the mean of 300 warm single-row forwards of the bare network on one thread. The live figure is one forward per request and also includes tensor conversion and softmax.', 'POST /compare: results[].latency_breakdown_ms.model_forward; GET /models: test_metrics.latency_ms'));
}

function modelTable(an) {
  const rows = an.keys.map((k) => {
    const st = an.forward[k];
    const off = modelInfo(k)?.test_metrics?.latency_ms;
    return { key: k, name: modelName(k), median: st?.median, p95: st?.p95, max: st?.max, offline: off > 0 ? off : null, ratio: off > 0 && st ? st.median / off : null };
  });
  const msCol = (key, label, title) => ({ key, label, align: 'r', title, format: (v) => fmt.ms(v), sortValue: (r) => r[key] ?? Infinity });
  const wrap = sortableTable({
    columns: [
      { key: 'name', label: 'Model', render: (r) => h('span.sys-model', { dataset: { model: r.key } }, h('i', { style: { background: modelColor(r.key) } }), r.name) },
      { ...msCol('median', 'Median', 'Median model_forward over the probe calls'), best: 'min' },
      { ...msCol('p95', 'p95', 'Interpolated 95th percentile'), best: 'min' },
      msCol('max', 'Max', 'Slowest of the probe calls'),
      msCol('offline', 'Offline', 'test_metrics.latency_ms from GET /models'),
      { key: 'ratio', label: `Live ${TIMES}`, align: 'r', title: 'Live median divided by the offline benchmark', format: (v) => (v == null ? DASH : `${v.toFixed(1)}${TIMES}`), sortValue: (r) => r.ratio ?? Infinity },
    ],
    rows,
    rowClass: (r) => (r.key === proposedKey() ? 'ours' : null),
    initialSort: { key: 'median', dir: 'asc' },
    compact: true,
  });
  wrap.addEventListener('pointerover', (e) => highlightModel(e.target.closest?.('tr')?.querySelector('[data-model]')?.dataset.model || null));
  wrap.addEventListener('pointerleave', () => highlightModel(null));
  return h('div.sys-probe-table', wrap);
}

function iqrOverlap(a, b) {
  return !!a && !!b && a.p25 <= b.p75 && b.p25 <= a.p75;
}

function probeTakeaway(an) {
  const out = [];
  const k = an.keys.length;
  if (an.clockOff) {
    out.push(`This browser's round-trip clock reads less than the server's handler time (median ${fmt.ms(an.rt.median)} against ${fmt.ms(an.server.median)}), so its timer is coarse or virtual; read server_ms and the per-model figures.`);
  } else {
    out.push(`Median round trip ${fmt.ms(an.rt.median)} (p95 ${fmt.ms(an.rt.p95)}) for ${k} ${k === 1 ? 'model' : 'models'} on one record, over ${an.n} calls in a row.`);
  }
  if (an.server && an.preprocessing && an.sumForward) {
    out.push(`Encoding the record once (median ${fmt.ms(an.preprocessing.median)}) costs ${an.preprocessing.median > an.sumForward.median ? 'more' : 'less'} than all ${k} forward passes together (${fmt.ms(an.sumForward.median)}).`);
  }
  const pk = proposedKey();
  const prop = an.forward[pk];
  const others = an.keys.filter((key) => key !== pk && an.forward[key]).map((key) => ({ key, st: an.forward[key] }));
  if (prop && others.length) {
    const fastest = others.reduce((a, b) => (b.st.median < a.st.median ? b : a));
    out.push(`${modelName(pk)}'s forward pass takes ${fmt.ms(prop.median)} against ${fmt.ms(fastest.st.median)} for the fastest baseline, ${modelName(fastest.key)} (${(prop.median / fastest.st.median).toFixed(1)}${TIMES}); ${iqrOverlap(prop, fastest.st) ? 'their interquartile ranges overlap, so that gap is within run-to-run noise.' : 'their interquartile ranges do not overlap.'}`);
  }
  const ratios = an.keys.map((key) => {
    const off = modelInfo(key)?.test_metrics?.latency_ms;
    return off > 0 && an.forward[key] ? an.forward[key].median / off : null;
  }).filter((v) => v != null);
  if (ratios.length) {
    out.push(`Live forward times are ${Math.min(...ratios).toFixed(1)} to ${Math.max(...ratios).toFixed(1)}${TIMES} the offline benchmark: one request at a time with tensor conversion and softmax, against a warm loop of the bare network.`);
  }
  out.push(an.fingerprints.size === 1 && !an.changed.length
    ? `All ${an.n} calls produced the same input fingerprint and identical probabilities from every model: repeated requests are deterministic.`
    : `Not deterministic: ${an.fingerprints.size} input fingerprints${an.changed.length ? `; probabilities changed for ${an.changed.map(modelName).join(', ')}` : ''}.`);
  if (an.n < 40) out.push(`With ${an.n} calls the p95 is interpolated between the two slowest calls; read it as indicative.`);
  return h('div.sys-takeaway', h('div.micro', 'What the test shows'), out.map((line) => h('p', line)));
}

// ------------------------------------------------------------------ request log
function logRows() {
  const used = new Set();
  const rows = [];
  // Both logs are in response order, so pair them oldest first: each server entry takes the
  // earliest unused tab call with the same method, path and status that arrived 0 to ~1 s
  // (+ its round trip) after the server's whole-second stamp and took at least as long.
  const server = [...S.serverLog.values()].sort((a, b) => a.ord - b.ord);
  const client = [...S.clientLog].sort((a, b) => a.at - b.at || a.id - b.id);
  for (const sv of server) {
    let best = null;
    for (const c of client) {
      if (used.has(c.id) || c.method !== sv.method || c.path !== sv.path || c.status !== sv.status) continue;
      const d = c.at.getTime() - sv.t;
      if (d < -60 || d > 1250 + (Number.isFinite(c.ms) ? c.ms : 0)) continue;
      if (Number.isFinite(c.ms) && sv.ms > c.ms + 1) continue;
      best = c;
      break;
    }
    if (best) used.add(best.id);
    rows.push({
      key: best ? `c${best.id}` : `s${sv.time}${sv.method}${sv.path}${sv.ms}`,
      t: best ? best.at.getTime() : sv.t,
      method: sv.method, path: sv.path, status: sv.status, code: best?.code || null,
      serverMs: sv.ms, rt: best ? best.ms : null, gap: best && Number.isFinite(best.ms) ? best.ms - sv.ms : null,
      seen: best ? 'both' : 'server', clientId: best?.id ?? null,
    });
  }
  for (const c of S.clientLog) {
    if (used.has(c.id)) continue;
    rows.push({ key: `c${c.id}`, t: c.at.getTime(), method: c.method, path: c.path, status: c.status, code: c.code, serverMs: null, rt: c.ms, gap: null, seen: 'browser', clientId: c.id });
  }
  return rows
    .filter((r) => S.showHealth || r.path !== '/health')
    .filter((r) => S.logFilter === 'all' || (S.logFilter === 'browser' ? r.seen !== 'server' : r.seen !== 'browser'))
    .sort((a, b) => b.t - a.t)
    .slice(0, TABLE_ROWS)
    .map((r) => ({ ...r, took: r.rt ?? r.serverMs, routeKey: routeFor(r.method, r.path)?.key || '' }));
}

const SEEN_TEXT = {
  both: ['both', 'Made by this tab and found in the server log'],
  browser: ['this tab', 'Made by this tab; not in the polled server log (never for /health)'],
  server: ['server', 'In the server log only: another tab or client, or before this page loaded'],
};

// Column 5 ("Took") is the Simple view; columns 6 to 9 are Detailed (see system.css).
const LOG_COLUMNS = [
  { key: 't', label: 'Time', render: (r) => h('span.num', fmt.time(r.t)), sortValue: (r) => r.t },
  { key: 'method', label: 'Method', render: (r) => methodTag(r.method) },
  { key: 'path', label: 'Path', render: (r) => h('code.sys-path', { dataset: { route: r.routeKey } }, r.path) },
  { key: 'status', label: 'Status', render: (r) => h('span.sys-status-cell', statusTag(r.status, r.code), r.code ? h('span.sys-code-name', r.code) : null), sortValue: (r) => r.status || 0 },
  { key: 'took', label: 'Took', align: 'r', title: 'Round trip seen by this tab, or the server time for requests from elsewhere', format: (v) => (v == null ? DASH : fmt.ms(v)), sortValue: (r) => r.took ?? -1 },
  { key: 'serverMs', label: 'Server ms', align: 'r', title: 'Logged by the server middleware: routing, handler, JSON encoding, gzip', format: (v) => (v == null ? DASH : fmt.ms(v)), sortValue: (r) => r.serverMs ?? -1 },
  { key: 'rt', label: 'Round trip', align: 'r', title: 'Measured in this tab by api.js, until the body has arrived', format: (v) => (v == null ? DASH : fmt.ms(v)), sortValue: (r) => r.rt ?? -1 },
  { key: 'gap', label: 'Outside server', align: 'r', title: 'Round trip minus server ms: network, HTTP and fetch() overhead', format: (v) => (v == null ? DASH : fmt.ms(Math.max(0, v))), sortValue: (r) => r.gap ?? -1 },
  { key: 'seen', label: 'Seen by', render: (r) => h(`span.sys-seen.${r.seen}`, { title: SEEN_TEXT[r.seen][1] }, SEEN_TEXT[r.seen][0]) },
];

function buildLogPanel() {
  el.logFilter = segmented([
    { value: 'all', label: 'All' },
    { value: 'browser', label: 'This tab' },
    { value: 'server', label: 'Server log' },
  ], S.logFilter, (v) => { S.logFilter = v; renderLog(); }, { size: 'sm', label: 'Which requests to list' });
  el.logHealth = switchCtl('/health polls', S.showHealth, (on) => { S.showHealth = on; renderLog(); }, { title: 'The server never logs /health; this tab does' });
  el.logBody = h('div.sys-log-body');
  el.logDetail = h('div.sys-log-detail');
  el.logFoot = h('span');
  return panel({
    title: 'Live requests',
    sub: h('span', 'Requests the server has answered, newest first. Click a row for details.',
      h('span.tech', ' This tab (api.js) joined with the server log (GET /health, recent), refreshed with every poll.')),
    actions: [h('span.tech.sys-log-ctl', el.logFilter, el.logHealth)],
    cls: 'sys-log', flush: true,
    body: h('div', el.logBody, el.logDetail),
    foot: h('div.tech', el.logFoot),
  });
}

const logSoon = debounce(() => renderLog(), 250);

function renderLog() {
  if (!el.logBody) return;
  const rows = logRows();
  const seen = S.logSeen;
  const isNew = (row) => !!seen && !seen.has(row.key);
  const rowClass = (row) => [row.key === S.selectedLog ? 'is-selected' : null, row.seen === 'server' ? 'is-foreign' : null, isNew(row) ? 'is-new' : null].filter(Boolean).join(' ') || null;
  if (!el.logTable) {
    el.logWrap = sortableTable({ columns: LOG_COLUMNS, rows, compact: true, initialSort: { key: 't', dir: 'desc' }, onRowClick: (row) => selectLog(row), rowClass });
    el.logTable = el.logWrap.querySelector('table');
    el.logWrap.addEventListener('pointerover', (e) => {
      const key = e.target.closest?.('tr')?.querySelector('[data-route]')?.dataset.route;
      setHover(key ? { kind: 'route', key } : null);
    });
    el.logWrap.addEventListener('pointerleave', () => setHover(null));
    el.logEmpty = h('div.sys-log-empty');
    mount(el.logBody, el.logWrap, el.logEmpty);
  } else {
    el.logTable.update(rows);
  }
  S.logSeen = new Set([...(seen || []), ...rows.map((r) => r.key)]);
  el.logWrap.hidden = !rows.length;
  mount(el.logEmpty, rows.length ? null : emptyState('database', 'Nothing to list yet', S.logFilter === 'server' ? 'The server log is empty so far, or the server has not been polled yet.' : 'No requests match this filter yet.'));
  const both = rows.filter((r) => r.seen === 'both').length;
  mount(el.logFoot,
    `${fmt.plural(rows.length, 'row')} shown (newest ${TABLE_ROWS} at most) ${DOT} ${fmt.int(both)} matched in both logs ${DOT} `,
    'a tab call matches a server entry with the same method, path and status, stamped in the second before it arrived, whose server time fits inside the round trip. The server keeps its last 80 requests and /health returns 25; this screen accumulates them while it is open.');
  if (S.selectedLog) renderLogDetail();
}

function selectLog(row) {
  S.selectedLog = S.selectedLog === row.key ? null : row.key;
  S.selectedRow = row;
  renderLog();
  renderLogDetail();
}

function renderLogDetail() {
  if (!el.logDetail) return;
  const row = S.selectedLog ? S.selectedRow : null;
  if (!row) {
    mount(el.logDetail);
    return;
  }
  const c = row.clientId != null ? S.clientLog.find((x) => x.id === row.clientId) : null;
  const ref = c?.ref;
  const resp = ref?.response;
  const route = routeFor(row.method, row.path);
  let body;
  if (!c) {
    body = h('p.small.muted', 'Made by another client (or before this page loaded): only the server log entry is known.');
  } else if (!ref) {
    body = h('p.small.muted.tech', 'The payload of older calls is not kept (only the last 40); timings are listed above.');
  } else {
    const summary = isObj(resp)
      ? Object.entries(resp).slice(0, 16).map(([k, v]) => h('code.sys-chip', `${k}${Array.isArray(v) ? `[${v.length}]` : isObj(v) ? '{}' : ''}`))
      : typeof resp === 'string' ? h('span.small', `${resp.length.toLocaleString('en-US')} characters of text`) : h('span.small.muted', 'no body');
    body = [
      isObj(resp) && isObj(resp.error) ? h('p.small', h('b', `${resp.error.code}: `), resp.error.message) : null,
      h('div.sys-log-io.tech',
        h('div', h('div.micro', 'Request body'), ref.request !== undefined ? jsonView(ref.request, { maxHeight: 200 }) : h('p.small.muted', 'No JSON body (GET, or a file upload).')),
        h('div', h('div.micro', 'Response'), h('div.sys-chips', summary))),
    ];
  }
  mount(el.logDetail,
    h('div.sys-log-detail-head',
      methodTag(row.method), h('code.sys-path', row.path), statusTag(row.status, row.code),
      h('span.small.muted', `${fmt.time(row.t)} ${DOT} took ${row.took == null ? DASH : fmt.ms(row.took)}`),
      route ? h('span.small', route.plain) : null,
      h('span.spacer'),
      h('button.btn.btn-sm.btn-quiet', { type: 'button', onclick: () => { S.selectedLog = null; renderLog(); renderLogDetail(); } }, 'Close')),
    body);
}

// ------------------------------------------------------------------ layout
function buildDiagramPanel() {
  el.svg = buildDiagram();
  el.hint = h('div.sys-hint', { 'aria-live': 'polite' });
  el.audit = h('div.sys-audit.tech');
  el.archPanel = panel({
    title: 'How it is served',
    sub: h('span.tech', 'One uvicorn process: uvicorn app.main:app'),
    cls: 'sys-arch',
    body: h('div',
      h('div.sys-diagram-wrap', el.svg),
      el.hint,
      h('div.tech', caption(1, [
        'One uvicorn process holds FastAPI and a single ModelRegistry, built in lifespan() before the first request is accepted (load_count = 1). ',
        'It reads the checkpoints and the shared preprocessing files from saved_models/ once, checks each against the SHA-256 and size in weights_manifest.json, then warms up with one SHAP prediction per model. ',
        'Every route then answers from memory; only app/static/ and small files in samples/ are read per request, and requests that run a network take MODEL_LOCK one at a time. ',
        'The training, tuning, evaluation and export modules are never imported; GET /health checks sys.modules for them on every call.',
      ], "app/main.py, src/inference.py; live: GET /health, GET /models, this tab's calls")),
      el.audit),
  });
  return el.archPanel;
}

function buildLayout(root) {
  el.notice = h('div.sys-notice');
  el.pollInd = h('span.sys-poll', { role: 'status' });
  el.mini = h('div.sys-mini.tech');
  el.timeline = h('div.sys-tl-body');
  el.runtime = h('div.sys-rt-body');
  el.sourceCtls = [];
  const facts = buildFacts();
  const startup = h('div.grid-2.sys-row.tech',
    panel({ title: 'Start-up, once per process', sub: 'What the server spent before it could answer', cls: 'sys-tl-panel', body: el.timeline }),
    panel({ title: 'Runtime', sub: 'Library versions, request outcomes, poll latency', cls: 'sys-rt-panel', body: el.runtime }));
  const endpoints = buildEndpointsPanel();
  const probe = buildProbePanel();
  const log = buildLogPanel();
  mount(root,
    pageHead({ title: 'System & API', lede: LEDE, actions: [el.pollInd] }),
    el.notice,
    facts,
    el.mini,
    buildDiagramPanel(),
    startup,
    endpoints,
    probe,
    log);
  pageTabs(root, [
    { id: 'served', label: 'How it is served', from: facts },
    { id: 'startup', label: 'Start-up and runtime', from: startup },
    { id: 'endpoints', label: 'Endpoints', from: endpoints },
    { id: 'speed', label: 'Speed test', from: probe },
    { id: 'requests', label: 'Live requests', from: log },
  ], { key: 'system' });
  S.built = true;
}

function renderDetailParts() {
  renderTimeline();
  renderRuntime();
  renderAudit();
}

function renderLive() {
  renderFacts();
  renderMini();
  updateDiagramLive();
  renderDetailParts();
  renderNotice();
  renderPollIndicator();
  logSoon();
}

function renderAll() {
  renderFacts();
  renderMini();
  updateDiagramLive();
  renderAudit(true);
  renderTimeline();
  renderRuntime();
  applyHighlight();
  renderNotice();
  renderPollIndicator();
  renderProbe();
  renderLog();
  renderApiExtras();
  renderSnippet();
  for (const r of ROUTES) updateLast(r);
}

function applyParams(params) {
  if (!params) return;
  const route = params.get('route');
  if (route) {
    const r = findRoute(route);
    if (r && S.open !== r.key) openEndpoint(r.key);
  }
  // ?probe=1 runs once per visit with that URL; coming back without it never re-runs the probe.
  if (params.get('probe') !== '1') S.probeParamDone = false;
  else if (!S.probe.running && !S.probeParamDone) {
    S.probeParamDone = true;
    runProbe();
  }
}

function onKey(evt) {
  if (!S.active || !S.ctx?.isActive()) return;
  if (evt.key === 'Escape' && (S.open || S.pin) && !typingTarget(evt)) {
    S.pin = null;
    if (S.open) closeEndpoint();
    else applyHighlight();
  }
}

function onRecord() {
  if (!S.built) return;
  renderProbeHead();
  renderSnippet();
  if (S.open) renderEndpointBody(ROUTE_INDEX.get(S.open));
}

function onDetail() {
  if (!S.built || !S.active) return;
  renderAudit(true);
  renderTimeline();
  renderRuntime();
  if (S.probe.calls.length && !S.probe.running) renderProbe();
}

export default {
  async mount(root, ctx) {
    S.ctx = ctx;
    S.root = root;
    mount(root, pageHead({ title: 'System & API' }), skeleton(110), h('div', { style: { height: '16px' } }), skeleton(320));
    api.onCall(handleCall);
    seedLog();
    S.source = hasStoreRecord() ? 'store' : 'default';
    const [hRes, mRes, sRes] = await Promise.allSettled([
      api.get('/health', { quiet: true, timeout: 6000 }),
      store.need('models'),
      store.need('samples'),
    ]);
    if (hRes.status === 'fulfilled') acceptHealth(hRes.value, hRes.value?._roundTripMs);
    else S.healthErr = hRes.reason;
    if (mRes.status === 'fulfilled') S.models = mRes.value;
    else S.modelsErr = mRes.reason;
    if (sRes.status === 'fulfilled') S.samples = sRes.value;
    else S.samplesErr = sRes.reason;
    if (S.models?.models?.some((m) => m.key === S.snippet.model) === false) S.snippet.model = S.models.models[0].key;
    buildLayout(root);
    renderAll();
    loadExtras();
    store.on('record', onRecord);
    document.addEventListener('keydown', onKey);
    window.addEventListener('detailchange', onDetail);
  },

  show(params) {
    S.active = true;
    if (!S.built) return;
    startPolling();
    renderAll();
    applyParams(params);
  },

  hide() {
    S.active = false;
    stopPolling();
    if (S.probe.running) {
      S.probe.stop = true;
      S.probe.stoppedByHide = true;
    }
    if (el.dots) mount(el.dots);
    S.hover = null;
    tip.hide();
  },
};
