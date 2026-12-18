// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/benchmarks.js.
//
// 04 Benchmarks: Lab Terminal feature F4. The held-out test evidence for SG-FusionNet
// against the four Lab 3 baselines, split into seven in-page tabs so that each part fits
// on a projector:
//
//   Overview     KPI strip with ranks, Table 1 (multi-metric), metric profile, confusion matrix
//   Curves       one-vs-rest ROC and precision-recall per class, argmax operating points
//   Calibration  reliability diagram and ECE, selective prediction with a threshold slider
//   Training     validation Macro-F1 and cross-entropy by epoch, early stopping
//   Robustness   five-seed forest plot, paired bootstrap of Macro-F1 differences
//   Specs        stored weights and checksums, dataset splits, library versions
//   Literature   where the baseline families sit in recent work
//
// Data: GET /benchmarks (experiments/dashboard/benchmarks.json, written by
// src/export_dashboard.py), GET /models (checksum and preprocessing-parity flags) and
// GET /health (serving library versions). Every number and every sentence under a figure
// is computed from those responses.
//
// URL parameters (all optional; the URL follows the state through history.replaceState):
//   tab=overview|curves|calibration|training|robustness|specs|literature
//   model=<key>                        confusion matrix (Overview) and learning curves (Training)
//   cm=counts|row                      confusion-matrix cell values
//   profile=score|delta                metric-profile scale
//   class=Dropout|Enrolled|Graduate    ROC / PR class
//   t=0.34..0.99                       selective-prediction threshold
//   metric=<key>                       seed-robustness metric
//   filter=all|uci|<model key>, ref=<n>   literature filter and highlighted study
//
// Two levels of detail (rail switch, key D). Simple, the default, keeps the comparison table,
// the confusion matrix, the ROC curves, the seed and bootstrap check and the model sizes, each
// with one plain sentence. Detailed adds every caption, table and tab the viva may ask about
// (calibration, training histories, literature). Text that only Detailed shows carries the
// class .tech, its plain twin .simple-only; structural differences (table columns, the metrics
// in a chart) are rebuilt on 'detailchange'.

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, toast, segmented, tabs,
  panel, pageHead, caption, kpi, tag, classBadge, emptyState, skeleton, sortableTable,
  copyText, download, toCsv, clamp, debounce, isDetail, CLASSES, HEX, classColor, modelColor, mix,
} from '../dom.js';
import { linear, niceTicks, chartSvg, linePath, lineChart, hBars, legend } from '../charts.js';
import { store } from '../store.js';
import { EXPERT_WORDS, rightCount, testStudent, truthline, WINDOW } from '../truthline.js';

const PROPOSED = 'sg_fusionnet';
// adv: the tab is only listed in Detailed mode (it still opens from a URL in Simple mode).
const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'errors', label: 'Confusion & metrics' },
  { id: 'curves', label: 'ROC curves' },
  { id: 'calibration', label: 'Calibration', adv: true },
  { id: 'training', label: 'Training', adv: true },
  { id: 'robustness', label: 'Robustness' },
  { id: 'specs', label: 'Specs' },
  { id: 'literature', label: 'Literature', adv: true },
];
// Figures and tables are numbered once across the whole screen, in tab order.
const FIG = { profile: 1, confusion: 2, roc: 3, pr: 4, reliability: 5, ece: 6, selVal: 7, selTest: 8, minis: 9, valF1: 10, ce: 11, seeds: 12, bootCi: 13, bootDelta: 14 };
const TBL = { master: 1, perClass: 2, selective: 3, stopping: 4, seedPairs: 5, bootstrap: 6, stored: 7, shared: 8, env: 9, splits: 10, lit: 11 };

const METRICS = [
  { key: 'accuracy', plain: 'Accuracy', th: () => 'Accuracy', title: 'Share of the test students classified correctly.' },
  { key: 'macro_precision', plain: 'Macro-P', th: () => ['Macro', h('br'), 'P'], title: 'Macro precision: unweighted mean of the three per-class precisions.' },
  { key: 'macro_recall', plain: 'Macro-R', th: () => ['Macro', h('br'), 'R'], title: 'Macro recall: unweighted mean of the three per-class recalls.' },
  { key: 'macro_f1', plain: 'Macro-F1', th: () => ['Macro', h('br'), 'F1'], title: 'Unweighted mean of the three per-class F1 scores; the primary metric, because the small Enrolled class counts as much as the others.' },
  { key: 'weighted_f1', plain: 'Weighted-F1', th: () => ['Weighted', h('br'), 'F1'], title: 'Per-class F1 weighted by the number of test students in each class.' },
  { key: 'roc_auc_ovr', plain: 'ROC-AUC', th: () => ['ROC', h('br'), 'AUC'], title: 'Area under the one-vs-rest ROC curve, averaged over the three classes.' },
  { key: 'pr_auc_ap', plain: 'PR-AUC', th: () => ['PR', h('br'), 'AUC'], title: 'Average precision (area under the precision-recall curve), averaged over the three classes.' },
  { key: 'enrolled_recall', plain: 'Enrolled recall', th: () => ['Enrolled', h('br'), 'recall'], title: 'Share of the actual Enrolled students that are predicted Enrolled.' },
  { key: 'dropout_recall', plain: 'Dropout recall', th: () => ['Dropout', h('br'), 'recall'], title: 'Share of the students who dropped out that are predicted Dropout.' },
];
// Simple mode shows the five headline metrics, in the order of the KPI strip; Detailed all nine.
const CORE = ['macro_f1', 'accuracy', 'roc_auc_ovr', 'pr_auc_ap', 'enrolled_recall'];
const shownMetrics = () => (isDetail() ? METRICS : CORE.map((k) => METRICS.find((mt) => mt.key === k)));

const KPIS = [
  { id: 'macro_f1', label: 'Macro-F1', get: (m) => m.metrics.macro_f1, better: 'max', f: (v) => fmt.num(v, 3), title: 'Unweighted mean of the per-class F1 scores (primary metric).' },
  { id: 'accuracy', label: 'Accuracy', get: (m) => m.metrics.accuracy, better: 'max', f: (v) => fmt.num(v, 3), title: 'Share of test students classified correctly.' },
  { id: 'roc_auc_ovr', label: 'ROC-AUC', get: (m) => m.metrics.roc_auc_ovr, better: 'max', f: (v) => fmt.num(v, 3), title: 'One-vs-rest ROC area, macro-averaged over the three classes.' },
  { id: 'pr_auc_ap', label: 'PR-AUC', get: (m) => m.metrics.pr_auc_ap, better: 'max', f: (v) => fmt.num(v, 3), title: 'Average precision, macro-averaged.' },
  { id: 'enrolled_recall', label: 'Enrolled recall', get: (m) => m.metrics.enrolled_recall, better: 'max', f: (v) => fmt.num(v, 3), title: 'Share of the actual Enrolled students predicted Enrolled.' },
  { id: 'params', adv: true, label: 'Parameters', get: (m) => m.params, better: 'min', f: (v) => fmt.int(v), title: 'Trainable parameters; fewer is better.' },
  { id: 'latency_ms', adv: true, label: 'CPU latency', get: (m) => m.metrics.latency_ms, better: 'min', f: (v) => v.toFixed(2), unit: 'ms', title: 'Median time of a one-row forward pass on one CPU thread (input already encoded).' },
];

const SEED_METRICS = [
  { key: 'macro_f1', label: 'Macro-F1', stored: (m) => m.metrics.macro_f1 },
  { key: 'accuracy', label: 'Accuracy', stored: (m) => m.metrics.accuracy },
  { key: 'roc_auc_ovr', label: 'ROC-AUC', stored: (m) => m.metrics.roc_auc_ovr },
  { key: 'pr_auc_ap', label: 'PR-AUC', stored: (m) => m.metrics.pr_auc_ap },
  { key: 'enrolled_recall', label: 'Enrolled recall', stored: (m) => m.metrics.enrolled_recall },
  { key: 'val_macro_f1', label: 'Val Macro-F1', stored: (m) => m.best_val_macro_f1 },
];

const S = {
  bm: null, reg: null, regErr: null, health: null, healthErr: null, byKey: new Map(),
  tab: 'overview', cls: 'Dropout', model: PROPOSED, cm: 'counts', profile: 'score',
  t: 0.6, tRange: [0.34, 0.99], metric: 'macro_f1', lit: 'all', ref: null,
  hideProfile: new Set(), hideCurves: new Set(), hideRel: new Set(), hideSel: new Set(),
  built: new Set(), dirty: new Set(), params: null, hl: null, loading: false,
  cell: null, // confusion-matrix cell [actual, predicted] picked by click; null = the weakest class
};
const el = { panes: new Map() };
let ctxRef = null;

// ------------------------------------------------------------------ helpers
const N3 = (v) => fmt.num(v, 3);
const SG = (v) => fmt.signed(v, 3);
const sum = (arr) => arr.reduce((a, b) => a + b, 0);
const mean = (arr) => (arr.length ? sum(arr) / arr.length : NaN);
const WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const word = (n) => WORDS[n] ?? String(n);

// Text for one level only: Simple shows .simple-only, Detailed shows .tech (rules in app.css).
const simpleOnly = (...c) => h('span.simple-only', c);
const techOnly = (...c) => h('span.tech', c);

// One short plain caption for Simple mode, the full numbered caption for Detailed mode.
function caps(fig, short, long, source) {
  const full = caption(fig, long, source);
  full.classList.add('tech');
  return [short && h('div.caption.simple-only', short), full];
}

// A one-sentence summary for Simple mode and the full takeaway for Detailed mode.
function summary(short, long) {
  const out = [];
  if (short) out.push(h('p.bm-short.simple-only', short));
  if (long) {
    const t = takeaway(long);
    t.classList.add('tech');
    out.push(t);
  }
  return out;
}

function goDetailed() {
  document.querySelector('.level button[data-level="detail"]')?.click();
}

function ord(n) {
  const v = n % 100;
  if (v >= 11 && v <= 13) return `${n}th`;
  return `${n}${({ 1: 'st', 2: 'nd', 3: 'rd' })[n % 10] || 'th'}`;
}

function listText(items) {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

// Competition rank: 1 + the number of values strictly better than v.
function rankAmong(values, v, better = 'max') {
  return 1 + values.filter((x) => (better === 'max' ? x > v + 1e-12 : x < v - 1e-12)).length;
}

function ordered(models, { oursLast = false } = {}) {
  const ours = models.filter((m) => m.key === PROPOSED);
  const rest = models.filter((m) => m.key !== PROPOSED);
  return oursLast ? [...rest, ...ours] : [...ours, ...rest];
}

const ourModel = () => S.byKey.get(PROPOSED);

function swatch(key) {
  return h('i.bm-sw', { style: { background: modelColor(key) }, 'aria-hidden': 'true' });
}

function modelCell(m, { bold = m.key === PROPOSED } = {}) {
  return h('span.bm-model', swatch(m.key), bold ? h('b', m.name) : h('span', m.name));
}

function tcap(n, text, source) {
  return h('div.caption', h('span.fig', `Table ${n}`), text, source && h('div.source', `source: ${source}`));
}

function tcaps(n, short, long, source) {
  const full = tcap(n, long, source);
  full.classList.add('tech');
  return [short && h('div.caption.simple-only', short), full];
}

function takeaway(...parts) {
  return h('p.bm-take', h('b', 'Takeaway. '), parts);
}

function guard(fn, what) {
  try {
    return fn();
  } catch (err) {
    console.error(err);
    return alertBox({ kind: 'error', title: `${what} could not be drawn`, message: `${err?.message || err}. The other tabs still work.` });
  }
}

function tipRows(rows) {
  return h('div.bm-tip-rows', rows.map((r) => h('div.bm-tip-row', { class: r.key === PROPOSED ? 'ours' : null },
    h('i', { style: { background: modelColor(r.key) } }),
    h('span', r.rank != null ? `${r.rank}. ${r.label}` : r.label),
    h('span.mono', r.value),
    h('span.mono.bm-tip-x', r.extra ?? ''))));
}

function clipToPlot(svg, m, width, height) {
  const layer = svg.querySelector('g[data-series]')?.parentNode;
  if (!layer) return;
  const id = `bm-clip-${Math.random().toString(36).slice(2, 9)}`;
  svg.insertBefore(s('defs', s('clipPath', { id }, s('rect', { x: m.left, y: m.top - 1, width: width - m.left - m.right, height: height - m.top - m.bottom + 2 }))), svg.firstChild);
  layer.setAttribute('clip-path', `url(#${id})`);
}

function beforeSeries(svg, ...nodes) {
  const layer = svg.querySelector('g[data-series]')?.parentNode;
  for (const node of nodes) {
    if (layer) svg.insertBefore(node, layer);
    else svg.append(node);
  }
}

function seriesGroup(svg, key) {
  return svg.querySelector(`g[data-series="${key}"]`);
}

// Series are passed with the highlighted model first, so it heads the hover tooltip; its group is
// then moved to the end of the layer so it is also drawn on top of the others.
function raiseSeries(svg, key) {
  const g = seriesGroup(svg, key);
  g?.parentNode?.append(g);
  return svg;
}

function modelLegend(hidden, onChange, labelFor) {
  const ms = ordered(S.bm.models);
  const node = legend(ms.map((m) => ({
    key: m.key, label: labelFor ? labelFor(m) : m.name, color: modelColor(m.key), line: true, active: !hidden.has(m.key),
  })), (key, on) => {
    if (on) hidden.delete(key); else hidden.add(key);
    onChange(key, on);
  });
  node.classList.add('bm-legend');
  node.querySelectorAll('button').forEach((b, i) => {
    b.dataset.hl = ms[i].key;
    b.title = 'Click to show or hide this model; hover to highlight it';
  });
  return node;
}

// ------------------------------------------------------------------ linked highlight
// Hovering a model anywhere in a pane (table row, legend entry, chart mark, model picker)
// highlights it everywhere else in that pane; the proposed model stays half visible as the
// reference. A click on a chart mark or a table row pins the highlight (click again to release);
// on the Overview the pin follows the model picked for the confusion matrix.
function hlTarget(target) {
  const node = target instanceof Element ? target.closest('[data-hl], [data-m], tr[class*="bm-m-"]') : null;
  if (!node) return { node: null, key: null };
  let key = node.getAttribute('data-hl') || node.getAttribute('data-m') || null;
  if (!key) key = /bm-m-([a-z0-9_]+)/.exec(node.getAttribute('class') || '')?.[1] || null;
  return { node, key: key && S.byKey.has(key) ? key : null };
}

function rowKey(tr) {
  return tr.getAttribute('data-hl') || /bm-m-([a-z0-9_]+)/.exec(tr.getAttribute('class') || '')?.[1] || null;
}

function wireHighlight(pane, id) {
  pane.addEventListener('pointerover', (evt) => {
    const key = hlTarget(evt.target).key || pane.dataset.pin || null;
    if (key !== S.hl) highlight(pane, key);
  });
  pane.addEventListener('pointerleave', () => highlight(pane, pane.dataset.pin || null));
  if (id === 'overview' || id === 'training') return; // there a click picks the model instead
  pane.addEventListener('click', (evt) => {
    const { node, key } = hlTarget(evt.target);
    if (!node || !key || node.closest('button, a, .bm-legend')) return;
    pinModel(pane, pane.dataset.pin === key ? null : key);
  });
}

function pinModel(pane, key) {
  if (!pane) return;
  if (key && S.byKey.has(key)) pane.dataset.pin = key;
  else delete pane.dataset.pin;
  pane.querySelectorAll('tr[class*="bm-m-"], tr[data-hl]').forEach((tr) => tr.classList.toggle('bm-pinned', !!key && rowKey(tr) === key));
  highlight(pane, pane.dataset.pin || null);
}

function highlight(pane, key) {
  S.hl = key;
  const on = key != null && S.byKey.has(key);
  const mark = (n, k) => {
    const off = on && S.byKey.has(k) && k !== key;
    n.classList.toggle('bm-dim', off && k !== PROPOSED);
    n.classList.toggle('bm-ref', off && k === PROPOSED);
  };
  pane.querySelectorAll('[data-m]').forEach((n) => mark(n, n.getAttribute('data-m')));
  pane.querySelectorAll('g[data-series]').forEach((n) => mark(n, n.getAttribute('data-series')));
  pane.querySelectorAll('tr[class*="bm-m-"], tr[data-hl]').forEach((tr) => tr.classList.toggle('bm-row-hl', on && rowKey(tr) === key));
  pane.querySelectorAll('.bm-legend button[data-hl]').forEach((b) => b.classList.toggle('bm-leg-off', on && b.dataset.hl !== key));
}

// ------------------------------------------------------------------ shell, tabs, URL
function selectTab(id) {
  if (!TABS.some((t) => t.id === id)) return;
  S.tab = id;
  el.tabs.set(id);
  el.tabs.querySelectorAll('button').forEach((b) => b.setAttribute('tabindex', b.getAttribute('aria-selected') === 'true' ? '0' : '-1'));
  for (const [key, pane] of el.panes) pane.hidden = key !== id;
  tip.hide();
  if (S.bm && (!S.built.has(id) || S.dirty.has(id))) renderPane(id);
  syncUrl();
}

function renderPane(id) {
  const pane = el.panes.get(id);
  const label = TABS.find((t) => t.id === id)?.label || id;
  S.hl = null;
  if (id === 'overview' || id === 'errors') {
    if (S.model !== PROPOSED) pane.dataset.pin = S.model;
    else delete pane.dataset.pin;
  }
  mount(pane, guard(() => PANES[id](), `The ${label} tab`));
  S.built.add(id);
  S.dirty.delete(id);
  pinModel(pane, pane.dataset.pin || null);
}

// Arrow keys move between the tabs listed at the current level of detail.
function onTabKey(evt) {
  const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
  if (!keys.includes(evt.key)) return;
  evt.preventDefault();
  const list = TABS.filter((t) => !t.adv || isDetail() || t.id === S.tab);
  const i = list.findIndex((t) => t.id === S.tab);
  const j = evt.key === 'Home' ? 0 : evt.key === 'End' ? list.length - 1 : (i + (evt.key === 'ArrowRight' ? 1 : -1) + list.length) % list.length;
  selectTab(list[j].id);
  el.tabs.querySelector(`#bm-tab-${list[j].id}`)?.focus();
}

// Simple/Detailed changes the columns, metrics and captions, so the built panes are redrawn
// (the open one now, the others when they are next opened). State in S survives.
function onDetailChange() {
  tip.hide();
  if (!S.bm || !el.panesWrap) return;
  S.built.clear();
  S.dirty.clear();
  updateLede();
  renderPane(S.tab);
}

function syncUrl() {
  if (!ctxRef?.isActive() || !S.bm) return;
  const p = new URLSearchParams();
  p.set('tab', S.tab);
  if (S.tab === 'overview' || S.tab === 'errors') {
    if (S.model !== PROPOSED) p.set('model', S.model);
    if (S.cm !== 'counts') p.set('cm', S.cm);
    if (S.profile !== 'score') p.set('profile', S.profile);
  } else if (S.tab === 'curves') {
    p.set('class', S.cls);
  } else if (S.tab === 'calibration') {
    if (Math.abs(S.t - S.bm.low_confidence_threshold) > 1e-9) p.set('t', S.t.toFixed(2));
  } else if (S.tab === 'training') {
    p.set('model', S.model);
  } else if (S.tab === 'robustness') {
    if (S.metric !== 'macro_f1') p.set('metric', S.metric);
  } else if (S.tab === 'literature') {
    if (S.lit !== 'all') p.set('filter', S.lit);
  }
  const hash = `#/benchmarks?${p}`;
  if (location.hash !== hash) history.replaceState(null, '', hash);
}
const syncUrlSoon = debounce(syncUrl, 300);

function applyParams(params) {
  const p = params || new URLSearchParams();
  const tab = p.get('tab');
  if (tab && TABS.some((t) => t.id === tab)) S.tab = tab;
  const changed = new Set();
  const cls = p.get('class');
  if (cls && CLASSES.includes(cls) && cls !== S.cls) { S.cls = cls; changed.add('curves'); }
  const model = p.get('model');
  if (model && S.byKey.has(model) && model !== S.model) { S.model = model; changed.add('overview').add('errors').add('training'); }
  const cm = p.get('cm');
  if ((cm === 'counts' || cm === 'row') && cm !== S.cm) { S.cm = cm; changed.add('errors'); }
  const profile = p.get('profile');
  if ((profile === 'score' || profile === 'delta') && profile !== S.profile) { S.profile = profile; changed.add('errors'); }
  const t = p.get('t');
  if (t != null && t !== '') {
    const v = Math.round(Number(t) * 100) / 100;
    if (Number.isFinite(v) && v >= S.tRange[0] - 1e-9 && v <= S.tRange[1] + 1e-9 && Math.abs(v - S.t) > 1e-9) { S.t = v; changed.add('calibration'); }
  }
  const metric = p.get('metric');
  if (metric && SEED_METRICS.some((d) => d.key === metric) && metric !== S.metric) { S.metric = metric; changed.add('robustness'); }
  const filter = p.get('filter');
  if (filter && (filter === 'all' || filter === 'uci' || S.byKey.has(filter)) && filter !== S.lit) { S.lit = filter; changed.add('literature'); }
  const ref = p.get('ref');
  if (ref && ref !== S.ref) { S.ref = ref; changed.add('literature'); }
  for (const id of changed) S.dirty.add(id);
  selectTab(S.tab);
}

// ------------------------------------------------------------------ loading
function loadingView() {
  return h('div.stack', { 'aria-busy': 'true' },
    h('div.bm-skel-row', Array.from({ length: 5 }, () => skeleton(96))),
    skeleton(290), skeleton(240));
}

async function load() {
  S.loading = true;
  mount(el.body, loadingView());
  try {
    S.bm = await store.need('benchmarks');
  } catch (err) {
    S.bm = null;
    S.loading = false;
    mount(el.body, errorAlert(err, {
      title: 'The benchmark data could not be loaded',
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => load() }, icon('refresh', 15), 'Try again')],
    }));
    return;
  }
  const [reg, health] = await Promise.allSettled([store.need('models'), store.need('health')]);
  S.reg = reg.status === 'fulfilled' ? reg.value : null;
  S.regErr = reg.status === 'rejected' ? reg.reason : null;
  S.health = health.status === 'fulfilled' ? health.value : null;
  S.healthErr = health.status === 'rejected' ? health.reason : null;
  S.loading = false;

  if (!Array.isArray(S.bm?.models) || !S.bm.models.length) {
    S.bm = null;
    mount(el.body, emptyState('database', 'No models in the benchmark export', 'GET /benchmarks answered, but its "models" list is empty. Re-run python -m src.export_dashboard.'));
    return;
  }
  S.byKey = new Map(S.bm.models.map((m) => [m.key, m]));
  if (!S.byKey.has(PROPOSED)) S.byKey.set(PROPOSED, S.bm.models[0]);
  if (!S.byKey.has(S.model)) S.model = PROPOSED;
  S.t = S.bm.low_confidence_threshold ?? 0.6;
  const ths = (ourModel().selective_test?.curve || []).map((p) => p.threshold).filter(Number.isFinite);
  if (ths.length) S.tRange = [Math.min(...ths), Math.max(...ths)];
  updateLede();
  S.built.clear();
  S.dirty.clear();
  const litCount = S.bm.literature?.length;
  const litTab = el.tabs.querySelector('#bm-tab-literature');
  if (litTab && litCount && !litTab.querySelector('.count')) litTab.append(h('span.count', litCount));
  mount(el.body, el.panesWrap);
  applyParams(S.params);
}

function updateLede() {
  if (!el.lede || !S.bm) return;
  const base = S.bm.models.filter((m) => m.key !== PROPOSED);
  const labs = [...new Set(base.map((m) => m.lab).filter(Boolean))];
  mount(el.lede,
    simpleOnly(`${ourModel().name} compared with ${word(base.length)} baselines on ${fmt.int(S.bm.test_rows)} test students that no model saw in training.`),
    techOnly(`${ourModel().name} against the ${base.length} ${labs.length === 1 ? `${labs[0]} ` : ''}baselines on ${fmt.int(S.bm.test_rows)} held-out test students, never used for training, early stopping or threshold choice. The numbers come from GET /benchmarks, the offline evaluation export; the Specs tab also checks them against the running server.`));
}

// ================================================================== OVERVIEW
function paneOverview() {
  return h('div.stack', kpiStrip(), truthPanel(), table1Panel());
}

function paneErrors() {
  return h('div.stack', confusionPanel(), profilePanel());
}

// Actual vs predicted, student by student (the same chart as the easy view), with the five
// models counted on the same window.
function truthPanel() {
  el.truth = truthline({
    bench: S.bm, words: EXPERT_WORDS, model: S.model, height: 230,
    onOpen: (i) => {
      const st = testStudent(S.bm.test_set, i);
      store.setRecord(st.record, st.source, 'truthline');
      ctxRef?.navigate('predict');
    },
  });
  const side = h('table.table.compact.bm-tl-table');
  el.truth.on(({ model, from, to }) => {
    if (model !== S.model) setModel(model);
    const rows = ordered(S.bm.models).map((m) => ({ m, win: rightCount(el.truth.A, m.key, from, to), all: rightCount(el.truth.A, m.key) }));
    mount(side,
      h('thead', h('tr', h('th', 'Model'), h('th.r', `${from + 1}–${to}`), h('th.r', `All ${fmt.int(el.truth.A.n)}`))),
      h('tbody', rows.map(({ m, win, all }) => h(`tr.bm-m-${m.key}${m.key === model ? '.bm-focus' : ''}`, { style: 'cursor: pointer', onclick: () => el.truth.setModel(m.key) },
        h('td', modelCell(m)), h('td.r.num', `${win}/${to - from}`), h('td.r.num', `${all} (${fmt.pct(all / el.truth.A.n, 1)})`)))));
  });
  return panel({
    cls: 'bm-tl',
    title: 'Actual vs predicted, held-out test set',
    sub: `One point per test student, ${WINDOW} at a time; the counts on the right are the correct predictions of each model`,
    body: h('div.bm-tl-grid', el.truth.node, side),
  });
}

// Correct predictions and class size of one class, read from the confusion matrix.
function classHits(m, cls) {
  const i = CLASSES.indexOf(cls);
  const row = m?.confusion?.[i];
  return row ? { tp: row[i], n: sum(row) } : null;
}

// Hovering a KPI tile, a table column or a profile row marks the same metric in all three.
function hlMetric(key) {
  const pane = el.panes.get('overview');
  if (!pane) return;
  pane.querySelectorAll('[data-metric]').forEach((n) => n.classList.toggle('bm-mhl', key != null && n.dataset.metric === key));
  const idx = key != null && el.t1cols ? el.t1cols.indexOf(key) : -1;
  el.table1?.querySelectorAll('tr').forEach((tr) => {
    [...tr.cells].forEach((c, i) => c.classList.toggle('bm-col-hl', i === idx));
  });
}

function kpiStrip() {
  const ms = S.bm.models;
  const ours = ourModel();
  const n = ms.length;
  const defs = KPIS.filter((d) => !d.adv || isDetail());
  const enr = classHits(ours, 'Enrolled');
  return h('div.bm-kpi-wrap',
    h('div.bm-kpi-head',
      h('span.micro', `${ours.name} on the ${fmt.int(S.bm.test_rows)} test students`),
      h('span.small.muted',
        simpleOnly(`Dots: all ${n} models, better to the right`),
        techOnly(`ranks on this one test split (the Robustness tab shows the noise) · dots: all ${n} models, better to the right`))),
    h('div.kpis.bm-kpis', { style: { '--n': defs.length } }, defs.map((d) => {
      const vals = ms.map((m) => ({ m, v: d.get(m) }));
      const v = d.get(ours);
      const r = rankAmong(vals.map((x) => x.v), v, d.better);
      const sorted = [...vals].sort((a, b) => (d.better === 'max' ? b.v - a.v : a.v - b.v));
      const rivals = sorted.filter((x) => x.m.key !== PROPOSED);
      const qual = d.better === 'max' ? '' : d.id === 'params' ? ' fewest' : ' fastest';
      const tied = r === 1 && rivals.length > 0 && Math.abs(rivals[0].v - v) < 1e-12;
      const unit = d.unit ? ` ${d.unit}` : '';
      let detail;
      if (tied) detail = `tied with ${rivals[0].m.name}`;
      else if (r === 1 && rivals.length) {
        const gap = Math.abs(v - rivals[0].v);
        detail = d.id === 'params' ? `${fmt.int(gap)} fewer than ${rivals[0].m.name}`
          : d.id === 'latency_ms' ? `${gap.toFixed(2)} ms under ${rivals[0].m.name}`
            : `${SG(v - rivals[0].v)} over ${rivals[0].m.name}`;
      } else detail = `${d.id === 'params' ? 'fewest' : d.id === 'latency_ms' ? 'fastest' : 'best'}: ${sorted[0].m.name} ${d.f(sorted[0].v)}${unit}`;
      const count = d.id === 'enrolled_recall' && enr ? h('small.bm-kpi-count', { title: 'Enrolled students predicted Enrolled, out of all Enrolled test students' }, `${fmt.int(enr.tp)} of ${fmt.int(enr.n)}`) : null;
      const cell = kpi(d.label, h('span', d.f(v), d.unit && h('small', d.unit), count),
        [h('div.bm-rank', `${tied ? 'tied 1st' : `${ord(r)}${qual}`} of ${n}`), rankStrip(d, vals), h('div.bm-kpi-detail.tech', detail)],
        { cls: r === 1 ? 'bm-first' : null });
      cell.querySelector('.kpi-label').title = d.title;
      cell.dataset.metric = d.id;
      cell.addEventListener('pointerenter', () => hlMetric(d.id));
      cell.addEventListener('pointerleave', () => hlMetric(null));
      return cell;
    })));
}

function rankStrip(d, vals) {
  const W = 120;
  const H = 14;
  const pad = 6;
  const xs = vals.map((x) => x.v);
  let lo = Math.min(...xs);
  let hi = Math.max(...xs);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const x = linear(d.better === 'max' ? [lo, hi] : [hi, lo], [pad, W - pad]);
  const svg = s('svg.bm-strip', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${d.label} of all ${vals.length} models` });
  append(svg, s('line', { x1: pad, x2: W - pad, y1: H / 2, y2: H / 2, stroke: HEX.rule2, 'stroke-width': 1 }));
  const drawOrder = [...vals].sort((a, b) => (a.m.key === PROPOSED) - (b.m.key === PROPOSED));
  for (const { m, v } of drawOrder) {
    const ours = m.key === PROPOSED;
    append(svg, s('circle', { cx: x(v), cy: H / 2, r: ours ? 4.6 : 3.2, fill: modelColor(m.key), stroke: ours ? '#fff' : 'none', 'stroke-width': 1.3, opacity: ours ? 1 : 0.8, 'data-m': m.key }));
  }
  bindTip(svg, () => {
    const sorted = [...vals].sort((a, b) => (d.better === 'max' ? b.v - a.v : a.v - b.v));
    return h('div', h('b', d.label), h('div.small', d.better === 'max' ? 'Higher is better.' : d.id === 'params' ? 'Fewer parameters is better.' : 'Lower is better.'),
      tipRows(sorted.map(({ m, v }) => ({ key: m.key, label: m.name, value: `${d.f(v)}${d.unit ? ` ${d.unit}` : ''}`, rank: rankAmong(xs, v, d.better) }))));
  });
  return svg;
}

function citeTags(reference) {
  return [...String(reference || '').matchAll(/\[(\d+)\]/g)].map((mm) => mm[1]);
}

function citeButtons(reference) {
  const tags = citeTags(reference);
  if (!tags.length) return null;
  return h('span.bm-cites', tags.map((t) => h('button.bm-cite', {
    type: 'button', title: `Open study [${t}] in the Literature tab`,
    onclick: (evt) => { evt.stopPropagation(); openRef(t); },
  }, `[${t}]`)));
}

function openRef(t) {
  S.ref = t;
  S.lit = 'all';
  S.dirty.add('literature');
  selectTab('literature');
}

// One honest sentence about the Macro-F1 lead, judged by the paired bootstrap when it exists.
function leadNote() {
  const ms = S.bm.models;
  const ours = ourModel();
  const f1 = [...ms].sort((a, b) => b.metrics.macro_f1 - a.metrics.macro_f1);
  if (f1.length < 2) return null;
  if (f1[0].key !== PROPOSED) return `${f1[0].name} has the highest Macro-F1 (${N3(f1[0].metrics.macro_f1)}).`;
  const second = f1[1];
  const gap = SG(ours.metrics.macro_f1 - second.metrics.macro_f1);
  const ci = S.bm.bootstrap?.comparisons?.[second.csv_name]?.delta_ci95;
  if (!ci) return `The Macro-F1 lead over ${second.name} is ${gap} on this one test split.`;
  return ci[0] <= 0 && ci[1] >= 0
    ? `The Macro-F1 lead over ${second.name} (${gap}) is within noise; see Robustness.`
    : `The Macro-F1 lead over ${second.name} (${gap}) holds in the bootstrap check; see Robustness.`;
}

function table1Panel() {
  const detail = isDetail();
  const ms = S.bm.models;
  const rows = ms.map((m, i) => ({
    key: m.key, order: i, name: m.name, ours: m.key === PROPOSED, category: m.category, reference: m.reference,
    params: m.params, ...m.metrics,
    gap: Math.abs(m.metrics.train_test_macro_f1_gap), gapSigned: m.metrics.train_test_macro_f1_gap,
  }));
  const minGap = rows.reduce((a, r) => (r.gap < a.gap ? r : a));
  const lowestTrain = rows.reduce((a, r) => (r.train_macro_f1 < a.train_macro_f1 ? r : a));
  const underfit = minGap.key === lowestTrain.key
    ? ` ${minGap.name} has the smallest gap (${SG(minGap.gapSigned)}) but also the lowest train Macro-F1 (${N3(minGap.train_macro_f1)}): it under-fits rather than generalises better.` : '';
  const gapTitle = `Train Macro-F1 minus test Macro-F1; a smaller absolute gap means less over-fitting.${underfit}`;
  const columns = [
    { key: 'name', label: 'Model', render: (r) => modelCell(S.byKey.get(r.key)) },
    { key: 'category', label: 'Role', sort: false, render: (r) => h('span.bm-cat', h('span', r.category), detail && citeButtons(r.reference)) },
    { key: 'params', label: 'Params', align: 'r', best: 'min', format: (v) => fmt.int(v), title: 'Trainable parameters; fewest is marked best.' },
    ...shownMetrics().map((mt) => ({ key: mt.key, label: detail ? mt.th() : mt.plain, align: 'r', best: 'max', format: (v) => N3(v), title: mt.title })),
  ];
  if (detail) {
    columns.push(
      {
        key: 'latency_ms', label: ['Latency', h('br'), 'ms'], align: 'r', best: 'min',
        title: 'Median time of a one-row forward pass on one CPU thread, input already encoded. Hover a value for the range over repeated runs.',
        render: (r) => h('span', { title: `median ${fmt.num(r.latency_ms, 3)} ms; range ${fmt.num(r.latency_ms_min, 3)} to ${fmt.num(r.latency_ms_max, 3)} ms over repeated runs` }, N3(r.latency_ms)),
      },
      { key: 'gap', label: ['Train−', h('br'), 'test gap'], align: 'r', best: 'min', title: gapTitle, render: (r) => SG(r.gapSigned) },
    );
  }
  const table = sortableTable({
    columns, rows, compact: true,
    rowClass: (r) => [`bm-m-${r.key}`, r.ours ? 'ours' : null, r.key === S.model ? 'bm-focus' : null].filter(Boolean).join(' '),
    onRowClick: (r) => setModel(r.key, { scroll: true }),
  });
  el.table1 = table;
  el.t1cols = columns.map((c) => c.key);
  table.addEventListener('pointerover', (evt) => {
    const c = evt.target instanceof Element ? evt.target.closest('td, th') : null;
    hlMetric(c ? el.t1cols[c.cellIndex] : null);
  });
  table.addEventListener('pointerleave', () => hlMetric(null));
  const t = S.bm.dataset?.split_counts?.test;
  const split = t ? ` (${fmt.int(t.total)} students: ${CLASSES.map((c) => `${fmt.int(t[c])} ${c}`).join(', ')})` : ` (${fmt.int(S.bm.test_rows)} students)`;
  return panel({
    cls: 'bm-t1',
    flush: true,
    title: 'Test-set comparison',
    sub: techOnly(`${fmt.int(S.bm.test_rows)} held-out students, never used for training, early stopping or threshold choice`),
    actions: [h('button.btn.btn-sm.tech', { type: 'button', title: 'Download Table 1 as a CSV file', onclick: downloadTable1 }, icon('download', 15), 'CSV')],
    body: [table, h('div.bm-capbox', tcaps(TBL.master,
      ['Underlined: best in each column. Click a model to show it in the chart above and in Confusion & metrics. ', leadNote()],
      `Stored weights of each model on the held-out test split${split}. Underlined: best in the column, highest or, for Params, Latency and the size of the train−test gap, lowest. Latency is the median one-row forward pass on one CPU thread.${underfit} Click a row to show that model in the chart above and in the confusion matrix (Fig. ${FIG.confusion}, next tab); bracketed numbers open the cited study. ${leadNote() || ''}`,
      'experiments/lab4_master_comparison.csv · GET /benchmarks'))],
  });
}

function downloadTable1() {
  const cols = ['model', 'category', 'params', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'roc_auc_ovr', 'pr_auc_ap', 'enrolled_recall', 'dropout_recall', 'latency_ms', 'train_test_macro_f1_gap'];
  const rows = S.bm.models.map((m) => ({ model: m.name, category: m.category, params: m.params, ...m.metrics }));
  download('eduguard_table1_test_metrics.csv', toCsv(rows, cols), 'text/csv');
  toast('Table 1 saved as eduguard_table1_test_metrics.csv.', 'ok');
}

function setModel(key, { scroll = false } = {}) {
  if (!S.byKey.has(key)) return;
  S.model = key;
  el.table1?.querySelectorAll('tbody tr').forEach((tr) => tr.classList.toggle('bm-focus', tr.classList.contains(`bm-m-${key}`)));
  el.cmPick?.set(key);
  renderConfusion();
  for (const id of ['overview', 'errors']) if (S.built.has(id)) pinModel(el.panes.get(id), key !== PROPOSED ? key : null);
  if (S.built.has('training')) {
    if (S.tab === 'training') renderTraining();
    else S.dirty.add('training');
  }
  el.truth?.setModel(key);
  syncUrl();
}

// ---------------------------------------------------------- confusion matrix (Fig. 2)
const ACTUAL = { Dropout: 'dropped out', Enrolled: 'were still enrolled', Graduate: 'graduated' };

function confusionPanel() {
  el.cmPick = segmented(ordered(S.bm.models).map((m) => ({ value: m.key, label: m.name })), S.model, (v) => setModel(v), { size: 'sm', label: 'Model' });
  el.cmPick.querySelectorAll('button').forEach((b) => { b.dataset.hl = b.dataset.value; });
  const mode = segmented([{ value: 'counts', label: 'Counts' }, { value: 'row', label: 'Row %' }], S.cm, (v) => { S.cm = v; renderConfusion(); syncUrl(); }, { size: 'sm', label: 'Cell values' });
  el.cm = null;
  el.cmFig = h('figure.bm-fig');
  el.cmSide = h('div.bm-cm-side');
  el.cmPanel = panel({
    cls: 'bm-cm-panel',
    title: 'Confusion matrix',
    sub: 'Rows: actual outcome · columns: predicted outcome',
    actions: [el.cmPick, mode],
    body: h('div.bm-cm-grid', el.cmFig, el.cmSide),
  });
  renderConfusion();
  return el.cmPanel;
}

// The class this model recognises least often; its diagonal cell is the default explanation.
function weakestClass(m) {
  const recalls = m.per_class.map((p) => p.recall);
  return m.per_class[recalls.indexOf(Math.min(...recalls))].class;
}

function renderConfusion() {
  if (!el.cmFig) return;
  const m = S.byKey.get(S.model) || ourModel();
  try {
    if (!el.cm) {
      el.cm = confusionChart();
      el.cmCap = h('div');
      mount(el.cmFig, el.cm.svg, el.cmCap);
    }
    el.cm.update(m);
    const total = sum(m.confusion.map(sum));
    mount(el.cmCap, caps(FIG.confusion,
      'Outlined cells are correct predictions. Hover or click a cell to see what it means.',
      `${m.name} on the ${fmt.int(total)} test students. Outlined diagonal cells are correct predictions. ${S.cm === 'row'
        ? 'Colour and large figure: share of the actual class (row %, the recall on the diagonal); small figure: count.'
        : 'Colour and large figure: number of students; small figure: share of the actual class (row %).'} Margins give the actual (right) and predicted (bottom) totals. Hover or click a cell for its meaning.`,
      'GET /benchmarks · models[].confusion, recomputed from the stored weights'));
  } catch (err) {
    el.cm = null;
    mount(el.cmFig, guard(() => { throw err; }, `Fig. ${FIG.confusion}`));
  }
  el.cmCard = h('div.bm-cell-card', { 'aria-live': 'polite' });
  mount(el.cmSide, guard(() => [
    el.cmCard,
    perClassTable(m),
    tcaps(TBL.perClass, null,
      `Per-class scores of ${m.name}.${m.key !== PROPOSED ? ` Small figures: difference to ${ourModel().name}.` : ''} AP: average precision of that class against the other two. Hover a row to highlight it in Fig. ${FIG.confusion}; click it to explain its diagonal cell.`,
      'GET /benchmarks · models[].per_class'),
    confusionSummary(m),
  ], 'The per-class table'));
  showCell(null);
}

function confusionChart() {
  const k = CLASSES.length;
  const W = 430;
  const labelW = 86;
  const top = 46;
  const cw = 92;
  const ch = 60;
  const gridW = k * cw;
  const H = top + k * ch + 36;
  const svg = chartSvg(W, H, { label: 'Confusion matrix', cls: 'bm-cm' });
  const totX = labelW + gridW + 32;
  append(svg,
    s('text.label', { x: labelW + gridW / 2, y: 12, 'text-anchor': 'middle' }, 'Predicted →'),
    s('text.label', { x: labelW - 10, y: top - 12, 'text-anchor': 'end' }, 'Actual ↓'),
    s('text.label', { x: totX, y: top - 12, 'text-anchor': 'middle' }, 'n'));
  CLASSES.forEach((c, j) => append(svg, s('text.bm-cm-cls', { class: `c${j}`, x: labelW + j * cw + cw / 2, y: top - 12, 'text-anchor': 'middle', style: { fill: classColor(c) } }, c)));
  const cells = [];
  const rowTot = [];
  const colTot = [];
  CLASSES.forEach((c, i) => {
    append(svg, s('text.bm-cm-cls', { class: `r${i}`, x: labelW - 10, y: top + i * ch + ch / 2, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fill: classColor(c) } }, c));
    cells[i] = [];
    CLASSES.forEach((c2, j) => {
      const x0 = labelW + j * cw;
      const y0 = top + i * ch;
      const g = s('g', { class: `bm-cell r${i} c${j}${i === j ? ' diag' : ''}`, tabindex: '0', role: 'button' });
      const rect = s('rect', { x: x0 + 2, y: y0 + 2, width: cw - 4, height: ch - 4, rx: 4 });
      const big = s('text.bm-cm-big', { x: x0 + cw / 2, y: y0 + ch / 2, 'text-anchor': 'middle', 'dominant-baseline': 'middle' });
      const small = s('text.bm-cm-small.tech', { x: x0 + cw / 2, y: y0 + ch / 2 + 15, 'text-anchor': 'middle', 'dominant-baseline': 'middle' });
      append(g, rect, big, small);
      g.addEventListener('pointerenter', () => showCell([i, j]));
      g.addEventListener('pointerleave', () => showCell(null));
      g.addEventListener('click', () => pickCell(i, j));
      g.addEventListener('keydown', (evt) => {
        if (evt.key === 'Enter' || evt.key === ' ') { evt.preventDefault(); pickCell(i, j); }
      });
      cells[i][j] = { g, rect, big, small };
      append(svg, g);
    });
    rowTot[i] = s('text.value', { x: totX, y: top + i * ch + ch / 2, 'text-anchor': 'middle', 'dominant-baseline': 'middle' });
    append(svg, rowTot[i]);
  });
  const by = top + k * ch + 17;
  const foot = s('g.tech');
  append(foot, s('text.label', { x: labelW - 10, y: by, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, 'n'));
  CLASSES.forEach((_, j) => {
    colTot[j] = s('text.value', { x: labelW + j * cw + cw / 2, y: by, 'text-anchor': 'middle', 'dominant-baseline': 'middle' });
    append(foot, colTot[j]);
  });
  const grand = s('text.value', { x: totX, y: by, 'text-anchor': 'middle', 'dominant-baseline': 'middle', 'font-weight': 700 });
  append(foot, grand);
  append(svg, foot);
  return {
    svg,
    // Fills change in place (CSS transition), so switching model or Counts/Row % is smooth.
    update(m) {
      const cm = m.confusion;
      const rows = cm.map(sum);
      const cols = CLASSES.map((_, j) => sum(cm.map((r) => r[j])));
      const maxCount = Math.max(...cm.flat(), 1);
      const base = m.key === PROPOSED ? HEX.accent : mix(modelColor(m.key), HEX.ink, 0.25);
      svg.setAttribute('aria-label', `Confusion matrix of ${m.name}`);
      CLASSES.forEach((a, i) => CLASSES.forEach((p, j) => {
        const n = cm[i][j];
        const share = rows[i] ? n / rows[i] : 0;
        const t = S.cm === 'row' ? share : n / maxCount;
        const c = cells[i][j];
        c.rect.style.fill = mix(HEX.card, base, 0.05 + 0.4 * t);
        c.small.style.fill = t > 0.5 ? HEX.ink : HEX.ink2;
        c.big.textContent = S.cm === 'row' ? fmt.pct(share, 1) : fmt.int(n);
        c.small.textContent = S.cm === 'row' ? `n = ${fmt.int(n)}` : fmt.pct(share, 1);
        c.g.setAttribute('aria-label', `Actual ${a}, predicted ${p}: ${fmt.int(n)} students`);
      }));
      rows.forEach((v, i) => { rowTot[i].textContent = fmt.int(v); });
      cols.forEach((v, j) => { colTot[j].textContent = fmt.int(v); });
      grand.textContent = fmt.int(sum(rows));
    },
    mark(sel, preview) {
      cells.forEach((row, i) => row.forEach((c, j) => {
        c.g.classList.toggle('on', !!sel && sel[0] === i && sel[1] === j);
        c.g.classList.toggle('peek', !!preview && sel[0] === i && sel[1] === j);
      }));
      svg.querySelectorAll('.bm-cm-cls').forEach((t) => t.classList.remove('on'));
      svg.classList.toggle('has-sel', !!sel);
      if (sel) {
        svg.querySelector(`.bm-cm-cls.r${sel[0]}`)?.classList.add('on');
        svg.querySelector(`.bm-cm-cls.c${sel[1]}`)?.classList.add('on');
      }
    },
  };
}

function pickCell(i, j) {
  const m = S.byKey.get(S.model) || ourModel();
  const current = S.cell || (() => { const w = CLASSES.indexOf(weakestClass(m)); return [w, w]; })();
  S.cell = current[0] === i && current[1] === j && S.cell ? null : [i, j];
  showCell(null);
}

// preview: a hovered cell; null shows the picked cell (default: the weakest class's diagonal).
function showCell(preview) {
  if (!el.cmCard) return;
  const m = S.byKey.get(S.model) || ourModel();
  let sel = preview || S.cell;
  if (!sel) {
    const w = CLASSES.indexOf(weakestClass(m));
    sel = [w, w];
  }
  el.cm?.mark(sel, !!preview);
  const [i, j] = sel;
  const cm = m.confusion;
  const n = cm[i][j];
  const a = CLASSES[i];
  const p = CLASSES[j];
  const rowTot = sum(cm[i]);
  const colTot = sum(cm.map((r) => r[j]));
  const share = rowTot ? n / rowTot : 0;
  const body = i === j
    ? [
      h('div.bm-cc-big', fmt.int(n), h('small', ` of ${fmt.int(rowTot)}`)),
      h('p.bm-cc-line', `students who ${ACTUAL[a] || `were ${a}`} were predicted `, h('b', { style: { color: classColor(a) } }, a), ': correct.'),
      h('p.bm-cc-sub', `Recall ${fmt.pct(share, 1)}. Of the ${fmt.int(colTot)} students predicted ${a}, ${fmt.pct(colTot ? n / colTot : 0, 1)} were right (precision).`),
    ]
    : [
      h('div.bm-cc-big', fmt.int(n)),
      h('p.bm-cc-line', `students who ${ACTUAL[a] || `were ${a}`} were predicted `, h('b', { style: { color: classColor(p) } }, p), ': a mistake.'),
      h('p.bm-cc-sub', `${fmt.pct(share, 1)} of the ${fmt.int(rowTot)} students who ${ACTUAL[a] || `were ${a}`}.`),
    ];
  el.cmCard.style.setProperty('--cc', classColor(a));
  mount(el.cmCard,
    h('div.bm-cc-head', h('span', `Actual ${a}`), h('span.bm-cc-arrow', '→'), h('span', `predicted ${p}`), h('span.spacer'),
      h('span.bm-cc-model', swatch(m.key), m.name)),
    body);
}

function perClassTable(m) {
  const detail = isDetail();
  const base = new Map(ourModel().per_class.map((p) => [p.class, p]));
  const showDelta = detail && m.key !== PROPOSED;
  const cols = detail ? [['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['pr_auc_ap', 'AP']] : [['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1']];
  return h('div.table-wrap', h('table.table.compact.bm-pc',
    h('thead', h('tr', h('th', 'Class'), cols.map(([, label]) => h('th.r', label)), detail && h('th.r', 'Support'))),
    h('tbody', m.per_class.map((p) => {
      const i = CLASSES.indexOf(p.class);
      const tr = h('tr.clickable', { title: `Explain the ${p.class} diagonal cell` },
        h('td', classBadge(p.class)),
        cols.map(([key]) => h('td.r.num', N3(p[key]), showDelta && base.has(p.class) && h('span.bm-delta', SG(p[key] - base.get(p.class)[key])))),
        detail && h('td.r.num', fmt.int(p.support)));
      tr.addEventListener('pointerenter', () => el.cm?.svg.setAttribute('data-row', String(i)));
      tr.addEventListener('pointerleave', () => el.cm?.svg.removeAttribute('data-row'));
      tr.addEventListener('click', () => { S.cell = [i, i]; showCell(null); });
      return tr;
    }))));
}

function confusionSummary(m) {
  const ours = ourModel();
  const recalls = m.per_class.map((p) => p.recall);
  const wi = recalls.indexOf(Math.min(...recalls));
  const weakest = m.per_class[wi].class;
  const ci = CLASSES.indexOf(weakest);
  const row = m.confusion[ci];
  const support = sum(row);
  const misses = CLASSES.map((c, j) => ({ c, n: row[j] })).filter((_, j) => j !== ci);
  const all = S.bm.models.every((mm) => weakestClass(mm) === weakest);
  const parts = [`${m.name} recovers ${fmt.int(row[ci])} of the ${fmt.int(support)} ${weakest} students (recall ${N3(m.per_class[wi].recall)}), its weakest class; it predicts ${listText(misses.map((x) => `${fmt.int(x.n)} as ${x.c}`))}.`];
  if (m.key !== PROPOSED) {
    const mine = ours.confusion[ci][ci];
    const d = row[ci] - mine;
    parts.push(` ${ours.name} recovers ${fmt.int(mine)}${d === 0 ? ', the same number' : d < 0 ? `, ${fmt.int(-d)} more` : `, ${fmt.int(d)} fewer`}.`);
  } else if (all) {
    parts.push(` ${weakest} is the lowest-recall class for all ${S.bm.models.length} models.`);
  }
  const di = CLASSES.indexOf('Dropout');
  if (di >= 0 && di !== ci) {
    const dRow = m.confusion[di];
    parts.push(` Of the ${fmt.int(sum(dRow))} students who dropped out, ${fmt.int(dRow[di])} are predicted Dropout.`);
  }
  const short = all
    ? `${weakest} is the hardest class for all ${S.bm.models.length} models.`
    : `${weakest} is the hardest class for ${m.name}.`;
  return summary(short, parts.join(''));
}

// ---------------------------------------------------------- metric profile (Fig. 1)
function profilePanel() {
  const holder = h('div.bm-profile');
  const draw = () => {
    mount(holder, guard(() => profileSvg(), `Fig. ${FIG.profile}`));
    const pane = el.panes.get('overview');
    if (pane && S.built.has('overview')) highlight(pane, pane.dataset.pin || null);
  };
  const mode = segmented([
    { value: 'score', label: 'Scores' },
    { value: 'delta', label: `Difference to ${ourModel().name}` },
  ], S.profile, (v) => { S.profile = v; draw(); syncUrl(); }, { size: 'sm', label: 'Profile scale' });
  draw();
  const n = shownMetrics().length;
  return panel({
    title: 'Score by metric',
    sub: techOnly('One row per metric, one dot per model; hover a row for the exact values'),
    actions: [mode],
    body: [
      modelLegend(S.hideProfile, () => draw()),
      holder,
      caps(FIG.profile,
        'Each dot is one model; further right is better. Hover a row for the exact values.',
        `The ${word(n)} test metrics of Table ${TBL.master}. The grey bar spans the lowest to the highest model; the right column gives ${ourModel().name}'s score and its rank among all ${S.bm.models.length} models. Switch to "Difference" to read every model relative to ${ourModel().name}.`,
        'GET /benchmarks · models[].metrics'),
      profileSummary(),
    ],
  });
}

function profileSvg() {
  const detail = isDetail();
  const mets = shownMetrics();
  const all = S.bm.models;
  const ours = ourModel();
  const shown = ordered(all, { oursLast: true }).filter((m) => !S.hideProfile.has(m.key));
  const delta = S.profile === 'delta';
  const W = 900;
  const labelW = 150;
  const valueW = detail ? 128 : 36;
  const rowH = detail ? 30 : 34;
  const top = detail ? 24 : 12;
  const plotBottom = top + mets.length * rowH;
  const H = plotBottom + 50;
  const val = (m, mt) => m.metrics[mt.key] - (delta ? ours.metrics[mt.key] : 0);
  const values = all.flatMap((m) => mets.map((mt) => val(m, mt)));
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (delta) { lo = Math.min(lo, -0.02); hi = Math.max(hi, 0.02); }
  const nTicks = detail ? (delta ? 6 : 7) : 4;
  const rough = niceTicks(lo, hi, nTicks);
  const step = rough.length > 1 ? rough[1] - rough[0] : 0.1;
  const d0 = Math.floor(lo / step + 1e-9) * step;
  const d1 = Math.ceil(hi / step - 1e-9) * step;
  const x = linear([d0, d1], [labelW, W - valueW]);
  const ticks = niceTicks(d0, d1, nTicks);
  const dec = step >= 0.1 - 1e-9 ? 1 : step >= 0.01 - 1e-9 ? 2 : 3;
  const svg = chartSvg(W, H, { label: `Scores of the ${all.length} models on ${mets.length} test metrics`, cls: 'bm-profile-svg' });
  append(svg, s('g.grid', ticks.map((t) => s('line', { x1: x(t), x2: x(t), y1: top, y2: plotBottom }))));
  if (detail) append(svg, s('text.label', { x: W - valueW + 14, y: top - 9 }, `${ours.name} · rank`));
  if (delta) {
    append(svg, s('line', { x1: x(0), x2: x(0), y1: top - 4, y2: plotBottom + 2, stroke: HEX.accent, 'stroke-width': 1.3, 'stroke-dasharray': '4 3' }));
    if (detail) append(svg, s('text.label', { x: x(0), y: top - 9, 'text-anchor': 'middle', style: { fill: HEX.accent } }, ours.name));
  }
  mets.forEach((mt, i) => {
    const y0 = top + i * rowH;
    const mid = y0 + rowH / 2;
    const rowVals = shown.map((m) => val(m, mt));
    const r = rankAmong(all.map((m) => m.metrics[mt.key]), ours.metrics[mt.key], 'max');
    const row = s('g.bm-prow', { 'data-metric': mt.key });
    append(row,
      s('rect.bm-prow-bg', { x: 0, y: y0, width: W, height: rowH }),
      s('text.bm-plabel', { x: labelW - 14, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', 'font-weight': mt.key === 'macro_f1' ? 700 : null }, mt.plain),
      rowVals.length > 1 && s('line', { x1: x(Math.min(...rowVals)), x2: x(Math.max(...rowVals)), y1: mid, y2: mid, stroke: HEX.rule2, 'stroke-width': 3, 'stroke-linecap': 'round' }),
      shown.map((m) => s('circle', {
        cx: x(val(m, mt)), cy: mid, r: m.key === PROPOSED ? 6.5 : 5.2, fill: modelColor(m.key), stroke: '#fff', 'stroke-width': 1.4, 'data-m': m.key,
      })),
      detail && s('text.bm-pvalue', { x: W - valueW + 14, y: mid, 'dominant-baseline': 'middle' },
        s('tspan', { fill: HEX.accent, 'font-weight': 700 }, N3(ours.metrics[mt.key])),
        s('tspan', { fill: r === 1 ? HEX.ink : HEX.ink3, dx: 10 }, `${ord(r)} of ${all.length}`)));
    row.addEventListener('pointerenter', (e) => { tip.show(e, profileTip(mt)); hlMetric(mt.key); });
    row.addEventListener('pointermove', (e) => tip.move(e));
    row.addEventListener('pointerleave', () => { tip.hide(); hlMetric(null); });
    append(svg, row);
  });
  const ay = plotBottom + 4;
  append(svg, s('g.axis',
    s('line', { x1: labelW, x2: W - valueW, y1: ay, y2: ay }),
    ticks.map((t) => [
      s('line', { x1: x(t), x2: x(t), y1: ay, y2: ay + 4 }),
      s('text', { x: x(t), y: ay + 17, 'text-anchor': 'middle' }, delta ? (Math.abs(t) < 1e-12 ? '0' : fmt.signed(t, dec)) : fmt.num(t, dec)),
    ])));
  append(svg, s('text.label', { x: (labelW + W - valueW) / 2, y: ay + 38, 'text-anchor': 'middle' },
    delta ? `Score minus ${ours.name}'s score (left of the dashed line = lower)` : 'Score on the held-out test split (higher is better)'));
  return svg;
}

function profileTip(mt) {
  const ours = ourModel();
  const all = S.bm.models;
  const detail = isDetail();
  const sorted = [...all].sort((a, b) => b.metrics[mt.key] - a.metrics[mt.key]);
  const vals = all.map((m) => m.metrics[mt.key]);
  return h('div', h('b', mt.plain), h('div.small', mt.title),
    tipRows(sorted.map((m) => ({
      key: m.key, label: m.name, value: fmt.num(m.metrics[mt.key], detail ? 4 : 3), rank: rankAmong(vals, m.metrics[mt.key]),
      extra: !detail || m.key === PROPOSED ? '' : SG(m.metrics[mt.key] - ours.metrics[mt.key]),
    }))),
    detail && h('div.small', { style: { marginTop: '4px', opacity: 0.8 } }, `Right column: difference to ${ours.name}.`));
}

function profileSummary() {
  const ms = S.bm.models;
  const ours = ourModel();
  // Short version: only the metrics on screen in Simple mode.
  const core = shownMetrics();
  const leadsOn = (mets) => {
    const leads = new Map(ms.map((m) => [m.key, []]));
    for (const mt of mets) {
      const best = Math.max(...ms.map((m) => m.metrics[mt.key]));
      ms.filter((m) => Math.abs(m.metrics[mt.key] - best) < 1e-12).forEach((m) => leads.get(m.key).push(mt.plain));
    }
    return leads;
  };
  const cl = leadsOn(core);
  const otherLeads = ms.filter((m) => m.key !== PROPOSED && cl.get(m.key).length).map((m) => `${m.name} leads ${listText(cl.get(m.key))}`);
  const short = `${ours.name} is highest on ${word(cl.get(PROPOSED).length)} of these ${word(core.length)} scores${otherLeads.length ? `; ${listText(otherLeads)}` : ''}.`;

  // Long version: all nine metrics (Detailed mode).
  const leads = leadsOn(METRICS);
  let narrow = null;
  const spreads = [];
  for (const mt of METRICS) {
    const vals = ms.map((m) => m.metrics[mt.key]);
    const best = Math.max(...vals);
    const leaders = ms.filter((m) => Math.abs(m.metrics[mt.key] - best) < 1e-12);
    const rest = vals.filter((v) => v < best - 1e-12);
    if (leaders.length === 1 && rest.length) {
      const margin = best - Math.max(...rest);
      if (!narrow || margin < narrow.margin) narrow = { margin, mt, m: leaders[0] };
    }
    spreads.push({ mt, lo: Math.min(...vals), hi: Math.max(...vals) });
  }
  spreads.sort((a, b) => (b.hi - b.lo) - (a.hi - a.lo));
  const wide = spreads[0];
  const tight = spreads[spreads.length - 1];
  const mine = leads.get(PROPOSED);
  const others = ms.filter((m) => m.key !== PROPOSED && leads.get(m.key).length)
    .map((m) => `${m.name} on ${leads.get(m.key).length} (${leads.get(m.key).join(', ')})`);
  const parts = [];
  parts.push(mine.length
    ? `${ours.name} is highest on ${mine.length} of ${METRICS.length} metrics (${mine.join(', ')})`
    : `${ours.name} is not highest on any of the ${METRICS.length} metrics`);
  parts.push(others.length ? `; ${listText(others)}. ` : '. ');
  const f1 = ms.map((m) => ({ m, v: m.metrics.macro_f1 })).sort((a, b) => b.v - a.v);
  if (f1[0].m.key === PROPOSED && f1.length > 1) {
    parts.push(`On the primary metric, Macro-F1, the lead over ${f1[1].m.name} is ${N3(f1[0].v - f1[1].v)}; the Robustness tab tests whether that exceeds noise. `);
  } else if (f1.length > 1) {
    parts.push(`On the primary metric, Macro-F1, ${f1[0].m.name} leads (${N3(f1[0].v)} against ${N3(ours.metrics.macro_f1)}). `);
  }
  parts.push(`The widest spread is ${wide.mt.plain} (${N3(wide.lo)} to ${N3(wide.hi)}); on ${tight.mt.plain} all ${ms.length} models lie within ${N3(tight.hi - tight.lo)}.`);
  if (narrow && narrow.margin < 0.005) parts.push(` Some leads are tiny: ${narrow.m.name} leads ${narrow.mt.plain} by ${N3(narrow.margin)}.`);
  return summary(short, parts.join(''));
}

// ================================================================== CURVES
function paneCurves() {
  el.curvesHolder = h('div.stack');
  renderCurves();
  return el.curvesHolder;
}

function opPoint(m, ci) {
  const cm = m.confusion;
  const tp = cm[ci][ci];
  const pos = sum(cm[ci]);
  const predPos = sum(cm.map((r) => r[ci]));
  const total = sum(cm.map(sum));
  return { tpr: pos ? tp / pos : 0, fpr: total - pos ? (predPos - tp) / (total - pos) : 0, precision: predPos ? tp / predPos : 1 };
}

function renderCurves() {
  const holder = el.curvesHolder;
  if (!holder) return;
  const detail = isDetail();
  const cls = S.cls;
  const ci = CLASSES.indexOf(cls);
  const ms = S.bm.models;
  const drawOrder = ordered(ms);
  const prev = ms[0].curves.pr[cls].prevalence;
  const margin = { top: 12, right: 14, bottom: 46, left: 52 };
  const width = 430;
  const height = 344;
  const roc = lineChart({
    width, height, margin, label: `ROC curves for ${cls}`,
    x: { domain: [0, 1], label: 'False positive rate', ticks: 5, format: (v) => fmt.num(v, 1) },
    y: { domain: [0, 1], label: 'True positive rate (recall)', ticks: 5, format: (v) => fmt.num(v, 1) },
    series: drawOrder.map((m) => {
      const c = m.curves.roc[cls];
      return { key: m.key, label: m.name, color: modelColor(m.key), width: m.key === PROPOSED ? 2.6 : 1.5, points: c.fpr.map((f, i) => [f, c.tpr[i], c.threshold[i]]) };
    }),
    diagonal: true,
    tipTitle: (xv) => (detail ? `${cls} · false positive rate ${fmt.num(xv, 3)}` : `False positive rate ${fmt.num(xv, 2)}`),
    tipValue: (yv, sr, p) => (detail ? `TPR ${fmt.num(yv, 3)} at p ≥ ${fmt.num(p[2], 3)}` : fmt.num(yv, 2)),
  });
  raiseSeries(roc, PROPOSED);
  const pr = lineChart({
    width, height, margin, label: `Precision-recall curves for ${cls}`,
    x: { domain: [0, 1], label: 'Recall', ticks: 5, format: (v) => fmt.num(v, 1) },
    y: { domain: [0, 1], label: 'Precision', ticks: 5, format: (v) => fmt.num(v, 1) },
    series: drawOrder.map((m) => {
      const c = m.curves.pr[cls];
      return { key: m.key, label: m.name, color: modelColor(m.key), width: m.key === PROPOSED ? 2.6 : 1.5, points: c.recall.map((r, i) => [r, c.precision[i], c.threshold[i]]) };
    }),
    hlines: [{ y: prev, color: HEX.ink3, dash: '2 4' }],
    tipTitle: (xv) => (detail ? `${cls} · recall ${fmt.num(xv, 3)}` : `Recall ${fmt.num(xv, 2)}`),
    tipValue: (yv, sr, p) => (detail ? `precision ${fmt.num(yv, 3)} at p ≥ ${fmt.num(p[2], 3)}` : fmt.num(yv, 2)),
  });
  raiseSeries(pr, PROPOSED);
  // The curves stay above the no-skill line except at recall 1, so its label goes just below it.
  beforeSeries(pr, s('text.label', { x: pr.scales.x(0.5), y: pr.scales.y(prev) + 15, 'text-anchor': 'middle' },
    detail ? `no skill: precision = prevalence ${N3(prev)}` : 'guessing'));
  // Label the chance diagonal in the empty lower-right half, parallel to the line.
  const dx0 = roc.scales.x(0.62);
  const dy0 = roc.scales.y(0.62);
  const angle = (-Math.atan2(roc.scales.y(0) - roc.scales.y(1), roc.scales.x(1) - roc.scales.x(0)) * 180) / Math.PI;
  beforeSeries(roc, s('text.label', { x: dx0, y: dy0, dy: 14, 'text-anchor': 'middle', transform: `rotate(${angle.toFixed(2)} ${dx0.toFixed(1)} ${dy0.toFixed(1)})` }, detail ? 'chance' : 'guessing'));
  // Open circles: the argmax operating point behind Table 1 and the confusion matrix (Detailed only).
  for (const m of drawOrder) {
    const op = opPoint(m, ci);
    const style = { r: m.key === PROPOSED ? 5 : 4.2, fill: HEX.card, stroke: modelColor(m.key), 'stroke-width': 2, class: 'tech' };
    seriesGroup(roc, m.key)?.append(s('circle', { cx: roc.scales.x(op.fpr), cy: roc.scales.y(op.tpr), ...style }));
    seriesGroup(pr, m.key)?.append(s('circle', { cx: pr.scales.x(op.tpr), cy: pr.scales.y(op.precision), ...style }));
  }
  for (const key of S.hideCurves) { roc.setVisible(key, false); pr.setVisible(key, false); }
  const leg = modelLegend(S.hideCurves, (key, on) => { roc.setVisible(key, on); pr.setVisible(key, on); },
    (m) => [m.name, h('span.bm-leg-num', detail ? `AUC ${N3(m.curves.roc[cls].auc)} · AP ${N3(m.curves.pr[cls].ap)}` : N3(m.curves.roc[cls].auc))]);
  const pick = segmented(CLASSES.map((c) => ({ value: c, label: c })), cls, (v) => { S.cls = v; renderCurves(); syncUrl(); }, { size: 'sm', label: 'Class' });
  const n = sum(ms[0].confusion.map(sum));
  mount(holder, panel({
    title: [simpleOnly(`How well each model picks out ${cls}`), techOnly(`${cls} against the other two classes`)],
    sub: [simpleOnly(`Number after each name: area under the ROC curve (1 = perfect)`), techOnly(`One-vs-rest curves on the ${fmt.int(n)} test students · ${cls} prevalence ${N3(prev)}`)],
    actions: [h('span.small.muted', 'Class'), pick],
    body: h('div.bm-anim',
      leg,
      h('div.bm-two',
        h('figure.bm-fig', h('div.bm-subhead', 'ROC curve'), roc, caps(FIG.roc,
          'Closer to the top-left corner is better.',
          `ROC curve of each model for ${cls} against the rest. Dashed diagonal: chance. Open circles: the operating point of the argmax decision behind Table ${TBL.master} and Fig. ${FIG.confusion}. Hover for the true positive rate and the probability threshold.`,
          'GET /benchmarks · models[].curves.roc')),
        h('figure.bm-fig', h('div.bm-subhead', 'Precision-recall curve'), pr, caps(FIG.pr,
          'Closer to the top-right corner is better.',
          `Precision-recall curve for ${cls}. Dotted line: a model without skill has precision equal to the prevalence (${N3(prev)}). AP is the area under each curve.`,
          'GET /benchmarks · models[].curves.pr'))),
      curvesSummary(cls)),
  }));
  const pane = el.panes.get('curves');
  if (pane && S.built.has('curves')) highlight(pane, pane.dataset.pin || null);
}

function curvesSummary(cls) {
  const ms = S.bm.models;
  const auc = (m) => m.curves.roc[cls].auc;
  const ap = (m) => m.curves.pr[cls].ap;
  const byAuc = [...ms].sort((a, b) => auc(b) - auc(a));
  const byAp = [...ms].sort((a, b) => ap(b) - ap(a));
  const parts = [`For ${cls}, the highest ROC-AUC is ${byAuc[0].name}'s (${N3(auc(byAuc[0]))})`];
  if (byAuc.length > 1) parts.push(`, then ${byAuc[1].name} (${N3(auc(byAuc[1]))})`);
  parts.push(byAp[0].key === byAuc[0].key ? `; it also has the highest AP (${N3(ap(byAp[0]))}).` : `; the highest AP is ${byAp[0].name}'s (${N3(ap(byAp[0]))}).`);
  const gap = byAuc.length > 1 ? auc(byAuc[0]) - auc(byAuc[1]) : Infinity;
  if (gap < 0.01) parts.push(` The top two differ by only ${fmt.num(gap, gap < 0.001 ? 4 : 3)} AUC and the export has no confidence interval for AUC, so this order is not a reliable ranking.`);
  const hardest = ms.every((m) => CLASSES.every((c) => c === cls || m.curves.pr[c].ap > m.curves.pr[cls].ap));
  if (hardest) parts.push(` ${cls} is the hardest class: every model's AP is lower here than for the other two (no-skill level ${N3(ms[0].curves.pr[cls].prevalence)}).`);
  const ours = ourModel();
  const r = rankAmong(ms.map(ap), ap(ours));
  if (byAp[0].key !== PROPOSED) parts.push(` ${ours.name} ranks ${ord(r)} on AP for this class (${N3(ap(ours))}).`);
  // Short version: who is on top, and whether the top of the ranking is a near tie.
  const spread = auc(byAuc[0]) - auc(byAuc[byAuc.length - 1]);
  let short = gap < 0.01
    ? `For ${cls}, ${byAuc[0].name} (${N3(auc(byAuc[0]))}) and ${byAuc[1].name} (${N3(auc(byAuc[1]))}) are almost tied on ROC area`
    : `For ${cls}, ${byAuc[0].name} has the largest ROC area (${N3(auc(byAuc[0]))})`;
  short += `; all ${ms.length} models lie within ${N3(spread)}.`;
  if (hardest) short += ` ${cls} is the hardest class to pick out.`;
  return summary(short, parts.join(''));
}

// ================================================================== CALIBRATION
function paneCalibration() {
  return h('div.stack', reliabilityPanel(), selectivePanel());
}

function confidenceBias(m) {
  const bins = m.calibration.bins;
  const n = sum(bins.map((b) => b.count));
  return n ? sum(bins.map((b) => b.count * (b.confidence - b.accuracy))) / n : 0;
}

function biasText(v) {
  if (v > 0.005) return `over-confident by ${N3(v)} on average`;
  if (v < -0.005) return `under-confident by ${N3(-v)} on average`;
  return 'close to calibrated on average';
}

function reliabilityPanel() {
  const ms = S.bm.models;
  const drawOrder = ordered(ms);
  const allBins = ms.flatMap((m) => m.calibration.bins);
  const lo = Math.floor(Math.min(...allBins.map((b) => b.low)) * 10 + 1e-9) / 10;
  const maxCount = Math.max(...allBins.map((b) => b.count), 1);
  const margin = { top: 12, right: 14, bottom: 46, left: 52 };
  const chart = lineChart({
    width: 430, height: 344, margin, label: 'Reliability diagram',
    x: { domain: [lo, 1], label: 'Mean confidence in the bin', ticks: 7, format: (v) => fmt.num(v, 1) },
    y: { domain: [0, 1], label: 'Accuracy in the bin', ticks: 5, format: (v) => fmt.num(v, 1) },
    series: drawOrder.map((m) => ({
      key: m.key, label: m.name, color: modelColor(m.key), width: m.key === PROPOSED ? 2.4 : 1.3,
      points: m.calibration.bins.map((b) => [b.confidence, b.accuracy, b.count, b.low, b.high]),
    })),
    tipTitle: (xv) => `Bin with mean confidence near ${fmt.num(xv, 2)}`,
    tipValue: (yv, sr, p) => `acc ${fmt.num(yv, 3)} · n ${p[2]}`,
  });
  raiseSeries(chart, PROPOSED);
  const { x, y } = chart.scales;
  // Key for the y = x reference, in the empty top-left corner (low confidence, high accuracy).
  const kx = x(lo) + 10;
  const ky = y(1) + 14;
  beforeSeries(chart,
    s('line', { x1: x(lo), y1: y(lo), x2: x(1), y2: y(1), stroke: HEX.ink3, 'stroke-dasharray': '4 4', 'stroke-width': 1 }),
    s('line', { x1: kx, x2: kx + 22, y1: ky, y2: ky, stroke: HEX.ink3, 'stroke-dasharray': '4 4', 'stroke-width': 1 }),
    s('text.label', { x: kx + 28, y: ky, 'dominant-baseline': 'middle' }, 'perfect calibration: accuracy = confidence'));
  for (const m of drawOrder) {
    const g = seriesGroup(chart, m.key);
    for (const b of m.calibration.bins) {
      g?.append(s('circle', { cx: x(b.confidence), cy: y(b.accuracy), r: 2 + 6 * Math.sqrt(b.count / maxCount), fill: modelColor(m.key), 'fill-opacity': 0.8, stroke: '#fff', 'stroke-width': 1 }));
    }
  }
  for (const key of S.hideRel) chart.setVisible(key, false);
  const sorted = [...ms].sort((a, b) => a.calibration.ece - b.calibration.ece);
  const eceMax = Math.max(...ms.map((m) => m.calibration.ece));
  const bars = hBars({
    items: sorted.map((m) => ({
      key: m.key, label: m.name, value: m.calibration.ece, color: modelColor(m.key), strong: m.key === PROPOSED,
      tip: () => h('div', h('b', `${m.name} · ECE ${fmt.num(m.calibration.ece, 4)}`),
        h('div', `Rank ${rankAmong(ms.map((q) => q.calibration.ece), m.calibration.ece, 'min')} of ${ms.length} (lower is better).`),
        h('div', `${m.name} is ${biasText(confidenceBias(m))}.`),
        h('div.small', 'ECE: |accuracy − confidence| per bin, weighted by the share of students in the bin.')),
    })),
    width: 430, labelWidth: 122, valueWidth: 54, rowHeight: 34,
    domain: [0, niceDomain(0, eceMax)[1]],
    format: (v) => fmt.num(v, 3), tickFormat: (v) => fmt.num(v, 2), tickCount: 4,
  });
  const binW = allBins.length ? allBins[0].high - allBins[0].low : 0.1;
  return panel({
    title: 'Calibration on the test split',
    sub: 'Does a confidence of 0.8 mean 80% correct? Top-class probability against observed accuracy',
    body: [
      modelLegend(S.hideRel, (key, on) => chart.setVisible(key, on), (m) => [m.name, h('span.bm-leg-num', `ECE ${N3(m.calibration.ece)}`)]),
      h('div.bm-two',
        h('figure.bm-fig', chart, caption(FIG.reliability, `Reliability diagram. Test students are grouped by their top-class probability in bins of width ${fmt.num(binW, 2)}; each dot is one bin, its area proportional to the number of students in it. Points below the dashed diagonal are over-confident.`, 'GET /benchmarks · models[].calibration.bins')),
        h('figure.bm-fig',
          h('div.bm-subhead', 'Expected calibration error (lower is better)'),
          bars,
          caption(FIG.ece, 'Expected calibration error per model, sorted. Hover a bar for the direction of the error.', 'GET /benchmarks · models[].calibration.ece'),
          calibrationTakeaway())),
    ],
  });
}

function calibrationTakeaway() {
  const ms = S.bm.models;
  const ours = ourModel();
  const sorted = [...ms].sort((a, b) => a.calibration.ece - b.calibration.ece);
  const best = sorted[0];
  const worst = sorted[sorted.length - 1];
  const r = rankAmong(ms.map((m) => m.calibration.ece), ours.calibration.ece, 'min');
  const parts = [];
  parts.push(best.key === PROPOSED
    ? `${ours.name} has the lowest ECE (${N3(ours.calibration.ece)}) and is ${biasText(confidenceBias(ours))}.`
    : `Lowest ECE: ${best.name} (${N3(best.calibration.ece)}). ${ours.name} ranks ${ord(r)} (${N3(ours.calibration.ece)}) and is ${biasText(confidenceBias(ours))}.`);
  if (worst.key !== best.key) {
    const top = [...worst.calibration.bins].sort((a, b) => b.high - a.high)[0];
    const n = sum(worst.calibration.bins.map((b) => b.count));
    if (top && n) {
      parts.push(` ${worst.name} is the least calibrated (${N3(worst.calibration.ece)}): ${fmt.pct(top.count / n, 0)} of its test predictions fall in the ${fmt.num(top.low, 1)}–${fmt.num(top.high, 1)} bin, where it is right ${fmt.pct(top.accuracy, 1)} of the time at a mean confidence of ${fmt.pct(top.confidence, 1)}.`);
    }
  }
  const worstF1 = [...ms].sort((a, b) => a.metrics.macro_f1 - b.metrics.macro_f1)[0];
  if (best.key !== PROPOSED && worstF1.key === best.key) {
    parts.push(` Calibration and accuracy are separate properties: ${best.name} is the best calibrated but has the lowest Macro-F1.`);
  }
  return takeaway(parts.join(''));
}

// ---------------------------------------------------------- selective prediction
function pointAt(sel, t) {
  return sel?.curve?.find((p) => Math.abs(p.threshold - t) < 1e-6) || null;
}

// Share of all of a model's errors on the split that land in the flagged group.
function errorsFlagged(p, overallAcc) {
  if (!p || overallAcc == null || overallAcc >= 1) return null;
  const flagged = 1 - p.coverage;
  if (flagged <= 0) return 0;
  if (p.flagged_accuracy == null) return null;
  return (flagged * (1 - p.flagged_accuracy)) / (1 - overallAcc);
}

function selChart(split, chosen) {
  const ms = S.bm.models;
  const key = split === 'val' ? 'selective_val' : 'selective_test';
  const drawOrder = ordered(ms);
  const accs = ms.flatMap((m) => m[key].curve.map((p) => p.accuracy).filter((v) => v != null));
  const yLo = Math.max(0, Math.floor(Math.min(...accs) * 20 + 1e-9) / 20);
  const svg = lineChart({
    width: 430, height: 330, margin: { top: 12, right: 14, bottom: 46, left: 54 },
    label: `Coverage against accuracy on the ${split === 'val' ? 'validation' : 'test'} split`,
    x: { domain: [0, 1], label: 'Coverage: share of students kept', ticks: 5, format: (v) => fmt.pct(v, 0) },
    y: { domain: [yLo, 1], label: 'Accuracy on the kept students', ticks: 5, format: (v) => fmt.pct(v, 0) },
    series: drawOrder.map((m) => ({
      key: m.key, label: m.name, color: modelColor(m.key), width: m.key === PROPOSED ? 2.4 : 1.4,
      points: m[key].curve.filter((p) => p.accuracy != null).map((p) => [p.coverage, p.accuracy, p.threshold]),
    })),
    tipTitle: (xv) => `${split === 'val' ? 'Validation' : 'Test'} · coverage ${fmt.pct(xv, 1)}`,
    tipValue: (yv, sr, p) => `${fmt.pct(yv, 1)} at t ${fmt.num(p[2], 2)}`,
  });
  raiseSeries(svg, PROPOSED);
  const { x, y } = svg.scales;
  const dots = [];
  for (const m of drawOrder) {
    const g = seriesGroup(svg, m.key);
    const c0 = pointAt(m[key], chosen);
    if (c0?.accuracy != null) g?.append(s('circle', { cx: x(c0.coverage), cy: y(c0.accuracy), r: 7, fill: 'none', stroke: modelColor(m.key), 'stroke-width': 1.3, 'stroke-dasharray': '2 2' }));
    const dot = s('circle', { r: m.key === PROPOSED ? 5.2 : 4.2, fill: modelColor(m.key), stroke: '#fff', 'stroke-width': 1.4 });
    g?.append(dot);
    dots.push({ dot, m });
  }
  for (const k of S.hideSel) svg.setVisible(k, false);
  return {
    svg,
    setVisible: (k, on) => svg.setVisible(k, on),
    update(t) {
      for (const { dot, m } of dots) {
        const p = pointAt(m[key], t);
        if (!p || p.accuracy == null) { dot.style.display = 'none'; continue; }
        dot.style.display = '';
        dot.setAttribute('cx', x(p.coverage));
        dot.setAttribute('cy', y(p.accuracy));
      }
    },
  };
}

function selTable() {
  const ms = ordered(S.bm.models);
  const cells = new Map();
  const rows = ms.map((m) => {
    const tds = Array.from({ length: 7 }, () => h('td.r.num'));
    cells.set(m.key, tds);
    return h('tr', { class: m.key === PROPOSED ? 'ours' : null, 'data-hl': m.key }, h('td', modelCell(m)), tds);
  });
  const node = h('div.table-wrap', h('table.table.compact.bm-sel',
    h('thead',
      h('tr', h('th', { rowspan: 2 }, 'Model'),
        h('th.c.bm-grp', { colspan: 3 }, 'Validation split: used to choose ', h('i', 't')),
        h('th.c.bm-grp', { colspan: 4 }, 'Test split: never used to choose ', h('i', 't'))),
      h('tr', ['Flagged', 'Acc. kept', 'Acc. flagged', 'Flagged', 'Acc. kept', 'Acc. flagged', 'Errors flagged'].map((label, i) => h('th.r', {
        title: i === 6 ? 'Share of all the model’s test errors that fall in the flagged group.' : null,
      }, label)))),
    h('tbody', rows)));
  return {
    node,
    update(t) {
      for (const m of ms) {
        const v = pointAt(m.selective_val, t);
        const te = pointAt(m.selective_test, t);
        const vals = [v ? 1 - v.coverage : null, v?.accuracy, v?.flagged_accuracy, te ? 1 - te.coverage : null, te?.accuracy, te?.flagged_accuracy, errorsFlagged(te, m.metrics.accuracy)];
        cells.get(m.key).forEach((td, i) => { td.textContent = vals[i] == null ? '—' : fmt.pct(vals[i], i === 6 ? 0 : 1); });
      }
    },
  };
}

function selTakeaway(t, chosen) {
  const ms = S.bm.models;
  const ours = ourModel();
  const pv = pointAt(ours.selective_val, t);
  const pt = pointAt(ours.selective_test, t);
  if (!pv || !pt) return takeaway(`No selective-prediction point is exported for t = ${t.toFixed(2)}.`);
  const parts = [];
  const tv = t.toFixed(2);
  const chosenNote = Math.abs(t - chosen) < 1e-9 ? ` (the deployed value)` : '';
  if (pt.coverage >= 1 && pv.coverage >= 1) {
    parts.push(`At t = ${tv}${chosenNote}, ${ours.name} flags no student on either split: every top probability is at least ${tv}.`);
  } else if (pt.coverage <= 0) {
    parts.push(`At t = ${tv}${chosenNote}, ${ours.name} flags every test student; nothing is left to classify automatically.`);
  } else {
    const caught = errorsFlagged(pt, ours.metrics.accuracy);
    parts.push(`At t = ${tv}${chosenNote}, ${ours.name} flags ${fmt.pct(1 - pv.coverage, 1)} of validation and ${fmt.pct(1 - pt.coverage, 1)} of test students. On test, the kept students are classified with ${fmt.pct(pt.accuracy, 1)} accuracy (${fmt.pct(ours.metrics.accuracy, 1)} with no flag)`);
    parts.push(pt.flagged_accuracy != null ? `, the flagged ones only ${fmt.pct(pt.flagged_accuracy, 1)}` : '');
    parts.push(caught != null ? `, so the flagged group holds ${fmt.pct(caught, 0)} of its test errors.` : '.');
    const others = ms.filter((m) => m.key !== PROPOSED)
      .map((m) => ({ m, p: pointAt(m.selective_test, t), e: errorsFlagged(pointAt(m.selective_test, t), m.metrics.accuracy) }))
      .filter((o) => o.p && o.e != null);
    if (others.length && caught != null) {
      const low = others.sort((a, b) => a.e - b.e)[0];
      if (low.e < caught) {
        const bias = confidenceBias(low.m);
        parts.push(` At the same t, ${low.m.name} flags ${fmt.pct(1 - low.p.coverage, 1)} of test students and catches ${fmt.pct(low.e, 0)} of its errors${bias > 0.005 ? `; it is over-confident by ${N3(bias)} on average, so fewer of its mistakes fall below t` : ''}.`);
      }
    }
  }
  return takeaway(parts.join(''));
}

function selectivePanel() {
  const chosen = S.bm.low_confidence_threshold;
  const charts = { val: selChart('val', chosen), test: selChart('test', chosen) };
  const [tMin, tMax] = S.tRange;
  const range = h('input.bm-range', { type: 'range', id: 'bm-t', min: tMin, max: tMax, step: 0.01, value: S.t, list: 'bm-t-ticks', 'aria-describedby': 'bm-t-note' });
  const out = h('output.bm-t-out', { for: 'bm-t' }, S.t.toFixed(2));
  const reset = h('button.btn.btn-sm', { type: 'button', onclick: () => setT(chosen) }, icon('refresh', 14), `Back to ${chosen.toFixed(2)}`);
  const table = selTable();
  const take = h('div');
  const status = h('span.small.bm-t-status');
  function setT(v, fromInput = false) {
    S.t = Math.round(clamp(v, tMin, tMax) * 100) / 100;
    if (!fromInput) range.value = String(S.t);
    out.textContent = S.t.toFixed(2);
    const isChosen = Math.abs(S.t - chosen) < 1e-9;
    reset.disabled = isChosen;
    mount(status, isChosen ? h('span.tag.outline.bm-tag-on', 'Deployed value') : tag('Exploring', 'outline'));
    charts.val.update(S.t);
    charts.test.update(S.t);
    table.update(S.t);
    mount(take, selTakeaway(S.t, chosen));
    syncUrlSoon();
  }
  range.addEventListener('input', () => setT(Number(range.value), true));
  const leg = modelLegend(S.hideSel, (key, on) => { charts.val.setVisible(key, on); charts.test.setVisible(key, on); });
  setT(S.t);
  return panel({
    title: 'Selective prediction: when to flag a student',
    sub: 'Keep a prediction only if its top probability is at least t; refer the rest to an advisor',
    body: [
      h('div.bm-slider',
        h('label.bm-t-label', { for: 'bm-t' }, 'Threshold ', h('i', 't')),
        range,
        h('datalist', { id: 'bm-t-ticks' }, h('option', { value: chosen })),
        out, status, h('span.spacer'), reset),
      h('p.bm-note', { id: 'bm-t-note' }, icon('info', 15),
        h('span', 'The deployed threshold ', h('b', `t = ${chosen.toFixed(2)}`), ' was chosen on the validation split (left); the test split (right) was never used to choose it. Moving the slider explores other values here; it does not change the threshold the API uses.')),
      leg,
      h('div.bm-two',
        h('figure.bm-fig', h('div.bm-subhead', 'Validation split'), charts.val.svg, caption(FIG.selVal, `Accuracy on the students a model keeps against the share it keeps, as t rises from ${tMin.toFixed(2)} to ${tMax.toFixed(2)}. Filled dot: the slider value; dashed ring: t = ${chosen.toFixed(2)}.`, 'GET /benchmarks · models[].selective_val')),
        h('figure.bm-fig', h('div.bm-subhead', 'Test split'), charts.test.svg, caption(FIG.selTest, `The same curves on the held-out test students, reported once for the chosen rule.`, 'GET /benchmarks · models[].selective_test'))),
      table.node,
      tcap(TBL.selective, 'Every model at the slider threshold t. Flagged: share of students below t. Acc. kept / Acc. flagged: accuracy of the automatic label in each group. Errors flagged: share of the model’s test errors that the flag catches.', 'GET /benchmarks · models[].selective_val, selective_test'),
      take,
    ],
  });
}

// ================================================================== TRAINING
function paneTraining() {
  el.trainHolder = h('div.stack');
  renderTraining();
  return el.trainHolder;
}

function selectTrainModel(key) {
  if (!S.byKey.has(key) || key === S.model) return;
  setModel(key);
  if (S.tab !== 'training') renderTraining();
}

function renderTraining() {
  if (!el.trainHolder) return;
  mount(el.trainHolder, guard(() => {
    const ms = S.bm.models;
    const m = S.byKey.get(S.model) || ourModel();
    const maxEpoch = Math.max(...ms.map((x) => x.history.epoch[x.history.epoch.length - 1]));
    const ce = ceChart(m);
    const vf = valF1Chart(ms, m, maxEpoch);
    const cut = ms.filter((x) => x.key !== m.key && x.history.val_macro_f1.some((v) => v < vf.yLo - 1e-9)).map((x) => x.name);
    const cutNote = cut.length ? ` Faded values below ${fmt.num(vf.yLo, 2)} (${listText(cut)}) run off the bottom of the axis, which is scaled to ${m.name}.` : '';
    return [
      panel({
        title: 'Training histories',
        sub: `Pick a model; all ${ms.length} share one epoch axis, so the length of each strip is its training length`,
        body: [
          h('div.bm-minis', { role: 'group', 'aria-label': 'Model whose learning curves are shown' }, ordered(ms).map((x) => miniCard(x, maxEpoch))),
          caption(FIG.minis, `Validation Macro-F1 by epoch (each strip on its own vertical scale). Dot: best epoch, whose weights were stored; shaded: the epochs trained after it; dashed line: where training stopped. “Best epoch ${m.history.best_epoch} of ${m.history.epoch[m.history.epoch.length - 1]}” reads: ${m.name} kept the weights of epoch ${m.history.best_epoch} and trained until epoch ${m.history.epoch[m.history.epoch.length - 1]}.`, 'GET /benchmarks · models[].history (experiments/logs)'),
        ],
      }),
      panel({
        title: `${m.name}: learning curves`,
        sub: `Best validation Macro-F1 at epoch ${m.history.best_epoch} of ${m.history.epoch[m.history.epoch.length - 1]}`,
        body: [
          h('div.bm-two',
            h('figure.bm-fig', h('div.bm-subhead', 'Validation Macro-F1 by epoch'), vf,
              caption(FIG.valF1, `${m.name} in colour, the other models faded for reference. The shaded band covers the epochs trained after the best one.${cutNote}`, 'GET /benchmarks · models[].history.val_macro_f1')),
            h('figure.bm-fig', h('div.bm-subhead', 'Loss by epoch'), ce.svg, ce.legend,
              caption(FIG.ce, `Cross-entropy on the training and validation splits${m.history.train_loss ? ', plus the class-balanced focal loss that was actually optimised' : ''}. Vertical line: best validation Macro-F1 epoch; dot: lowest validation cross-entropy.`, 'GET /benchmarks · models[].history'))),
          trainingTakeaway(m),
        ],
      }),
      panel({
        cls: 'bm-stop', flush: true,
        title: 'Early stopping',
        sub: 'Click a row to show its curves',
        body: [stopTable(ms), h('div.bm-capbox', tcap(TBL.stopping, 'Epochs trained, the epoch whose weights were kept, and the losses at that epoch and at the last one. A validation loss that rises after the best epoch while the training loss falls is over-fitting, which early stopping avoids.', 'GET /benchmarks · models[].history, best_val_epoch, epochs_trained'))],
      }),
    ];
  }, 'The Training tab'));
}

function miniCard(m, maxEpoch) {
  const hs = m.history;
  const W = 200;
  const H = 46;
  const p = 3;
  const f1 = hs.val_macro_f1;
  const lo = Math.min(...f1);
  const hi = Math.max(...f1);
  const x = linear([1, maxEpoch], [p, W - p]);
  const y = linear([lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.12], [H - p, p]);
  const best = hs.best_epoch;
  const last = hs.epoch[hs.epoch.length - 1];
  const bi = hs.epoch.indexOf(best);
  const bestV = bi >= 0 ? f1[bi] : m.best_val_macro_f1;
  const svg = s('svg.bm-mini-svg', { viewBox: `0 0 ${W} ${H}`, 'aria-hidden': 'true' },
    s('rect', { x: x(best), y: 0, width: Math.max(0, x(last) - x(best)), height: H, fill: HEX.paper2 }),
    s('line', { x1: x(last), x2: x(last), y1: 0, y2: H, stroke: HEX.ink3, 'stroke-dasharray': '2 2', 'stroke-width': 1 }),
    s('path', { d: linePath(hs.epoch.map((e, i) => [e, f1[i]]), x, y), fill: 'none', stroke: modelColor(m.key), 'stroke-width': 1.6, 'stroke-linejoin': 'round' }),
    s('circle', { cx: x(best), cy: y(bestV), r: 3.4, fill: modelColor(m.key), stroke: '#fff', 'stroke-width': 1.2 }));
  return h('button.bm-mini', {
    type: 'button', 'aria-pressed': String(m.key === S.model), 'data-hl': m.key,
    title: `${m.name}: best validation Macro-F1 ${N3(bestV)} at epoch ${best}; stopped at epoch ${last}`,
    onclick: () => selectTrainModel(m.key),
  },
  h('span.bm-mini-name', swatch(m.key), h('span', m.name), h('b', N3(bestV))),
  svg,
  h('span.bm-mini-meta', `best epoch ${best} of ${last}`));
}

function valF1Chart(ms, m, maxEpoch) {
  const others = ms.filter((x) => x.key !== m.key);
  const series = [m, ...others].map((x) => {
    const sel = x.key === m.key;
    return {
      key: x.key, label: x.name, color: sel ? modelColor(x.key) : mix(modelColor(x.key), HEX.card, 0.45), width: sel ? 2.6 : 1.2,
      points: x.history.epoch.map((e, i) => [e, x.history.val_macro_f1[i]]),
    };
  });
  const hs = m.history;
  const best = hs.best_epoch;
  const last = hs.epoch[hs.epoch.length - 1];
  const bi = hs.epoch.indexOf(best);
  const bestV = bi >= 0 ? hs.val_macro_f1[bi] : m.best_val_macro_f1;
  const own = hs.val_macro_f1;
  const top = Math.max(...ms.flatMap((x) => x.history.val_macro_f1));
  const yLo = Math.max(0, Math.floor(Math.min(...own) * 20 + 1e-9) / 20 - 0.05);
  const yHi = Math.min(1, Math.ceil(top * 20 - 1e-9) / 20 + 0.0001);
  const margin = { top: 14, right: 16, bottom: 46, left: 52 };
  const width = 430;
  const height = 320;
  const svg = lineChart({
    width, height, margin, label: `Validation Macro-F1 by epoch, ${m.name} highlighted`,
    x: { domain: [1, maxEpoch], label: 'Epoch', ticks: 6, format: (v) => String(Math.round(v)) },
    y: { domain: [yLo, yHi], label: 'Validation Macro-F1', ticks: 5, format: (v) => fmt.num(v, 2) },
    series,
    markers: [{ x: best, y: bestV, color: modelColor(m.key), r: 5, label: `best ${N3(bestV)}` }],
    tipTitle: (xv) => `Epoch ${Math.round(xv)}`,
    tipValue: (yv) => fmt.num(yv, 3),
  });
  raiseSeries(svg, m.key);
  clipToPlot(svg, margin, width, height);
  const { x, y } = svg.scales;
  if (last > best) {
    beforeSeries(svg,
      s('rect', { x: x(best), y: margin.top, width: x(last) - x(best), height: height - margin.top - margin.bottom, fill: HEX.paper2, opacity: 0.75 }),
      s('text.label', { x: (x(best) + x(last)) / 2, y: height - margin.bottom - 8, 'text-anchor': 'middle' }, `${last - best} epochs after the best`));
  }
  svg.yLo = yLo;
  return svg;
}

function ceChart(m) {
  const hs = m.history;
  const c = modelColor(m.key);
  const dark = mix(c, HEX.ink, 0.35);
  const series = [
    { key: 'train_ce', label: 'train cross-entropy', color: c, width: 2.2, points: hs.epoch.map((e, i) => [e, hs.train_ce[i]]) },
    { key: 'val_ce', label: 'validation cross-entropy (dashed)', color: dark, width: 2.2, dash: '6 4', points: hs.epoch.map((e, i) => [e, hs.val_ce[i]]) },
  ];
  if (Array.isArray(hs.train_loss)) {
    series.push({ key: 'train_loss', label: 'train CB-focal loss, optimised (dotted)', color: HEX.ink3, width: 1.6, dash: '2 3', points: hs.epoch.map((e, i) => [e, hs.train_loss[i]]) });
  }
  const last = hs.epoch[hs.epoch.length - 1];
  const vmin = Math.min(...hs.val_ce);
  const vminEpoch = hs.epoch[hs.val_ce.indexOf(vmin)];
  const yMax = Math.ceil(Math.max(...series.flatMap((sr) => sr.points.map((p) => p[1]))) * 10 - 1e-9) / 10;
  const svg = lineChart({
    width: 430, height: 320, margin: { top: 14, right: 16, bottom: 46, left: 52 }, label: `Loss by epoch for ${m.name}`,
    x: { domain: [1, last], label: 'Epoch', ticks: 6, format: (v) => String(Math.round(v)) },
    y: { domain: [0, yMax], label: 'Loss', ticks: 5, format: (v) => fmt.num(v, 1) },
    series,
    vlines: [{ x: hs.best_epoch, label: `best epoch ${hs.best_epoch}`, color: HEX.ink3 }],
    markers: [{ x: vminEpoch, y: vmin, color: dark, r: 4.2 }],
    tipTitle: (xv) => `Epoch ${Math.round(xv)}`,
    tipValue: (yv) => fmt.num(yv, 3),
  });
  const leg = legend(series.map((sr) => ({ key: sr.key, label: sr.label, color: sr.color, line: true })));
  leg.classList.add('bm-legend', 'bm-legend-static');
  return { svg, legend: leg };
}

function trainingTakeaway(m) {
  const ms = S.bm.models;
  const hs = m.history;
  const bi = hs.epoch.indexOf(hs.best_epoch);
  const li = hs.epoch.length - 1;
  const best = hs.best_epoch;
  const last = hs.epoch[li];
  const parts = [`${m.name} reached its best validation Macro-F1 (${N3(bi >= 0 ? hs.val_macro_f1[bi] : m.best_val_macro_f1)}) at epoch ${best} and stopped at epoch ${last}, ${last - best} epochs later.`];
  if (bi >= 0 && li > bi) {
    const trainDown = hs.train_ce[li] < hs.train_ce[bi];
    const valUp = hs.val_ce[li] > hs.val_ce[bi];
    if (trainDown && valUp) {
      parts.push(` Over those epochs the training cross-entropy kept falling (${N3(hs.train_ce[bi])} to ${N3(hs.train_ce[li])}) while the validation cross-entropy rose (${N3(hs.val_ce[bi])} to ${N3(hs.val_ce[li])}): the stored weights are the epoch-${best} checkpoint, from before this over-fitting.`);
    } else {
      parts.push(` Over those epochs the validation cross-entropy went from ${N3(hs.val_ce[bi])} to ${N3(hs.val_ce[li])} and the training cross-entropy from ${N3(hs.train_ce[bi])} to ${N3(hs.train_ce[li])}.`);
    }
  }
  const lastTrain = (x) => x.history.train_ce[x.history.train_ce.length - 1];
  if (ms.length > 1 && lastTrain(m) === Math.max(...ms.map(lastTrain)) && m.best_val_macro_f1 === Math.min(...ms.map((x) => x.best_val_macro_f1))) {
    parts.push(` Its training cross-entropy at the stop (${N3(lastTrain(m))}) is the highest of the ${ms.length} models and its best validation Macro-F1 the lowest: it under-fits rather than over-fits.`);
  }
  const after = ms.map((x) => x.epochs_trained - x.best_val_epoch);
  if (after.every((v) => v === after[0])) parts.push(` All ${ms.length} models stopped exactly ${after[0]} epochs after their best validation epoch, as expected from one shared early-stopping patience.`);
  return takeaway(parts.join(''));
}

function stopTable(ms) {
  const rows = ms.map((m) => {
    const hs = m.history;
    const bi = hs.epoch.indexOf(hs.best_epoch);
    const li = hs.epoch.length - 1;
    return {
      key: m.key, name: m.name, epochs: m.epochs_trained, best: m.best_val_epoch, after: m.epochs_trained - m.best_val_epoch,
      bestF1: m.best_val_macro_f1, valBest: bi >= 0 ? hs.val_ce[bi] : null, valLast: hs.val_ce[li], trainLast: hs.train_ce[li],
    };
  });
  const num = (v) => (v == null ? '—' : N3(v));
  return sortableTable({
    rows, compact: true,
    columns: [
      { key: 'name', label: 'Model', render: (r) => modelCell(S.byKey.get(r.key)) },
      { key: 'epochs', label: ['Epochs', h('br'), 'trained'], align: 'r' },
      { key: 'best', label: ['Best val', h('br'), 'epoch'], align: 'r', title: 'Epoch with the highest validation Macro-F1; its weights are the stored model.' },
      { key: 'after', label: ['Epochs', h('br'), 'after best'], align: 'r' },
      { key: 'bestF1', label: ['Best val', h('br'), 'Macro‑F1'], align: 'r', best: 'max', format: num },
      { key: 'valBest', label: ['Val CE', h('br'), 'at best'], align: 'r', best: 'min', format: num },
      { key: 'valLast', label: ['Val CE', h('br'), 'at stop'], align: 'r', format: num },
      { key: 'trainLast', label: ['Train CE', h('br'), 'at stop'], align: 'r', format: num },
    ],
    rowClass: (r) => [`bm-m-${r.key}`, r.key === PROPOSED ? 'ours' : null, r.key === S.model ? 'bm-focus' : null].filter(Boolean).join(' '),
    onRowClick: (r) => selectTrainModel(r.key),
  });
}

// ================================================================== ROBUSTNESS
function paneRobustness() {
  el.seedBody = h('div');
  const pick = segmented(SEED_METRICS.map((d) => ({ value: d.key, label: d.label })), S.metric, (v) => { S.metric = v; renderSeeds(); syncUrl(); }, { size: 'sm', label: 'Metric' });
  renderSeeds();
  const seeds = [...new Set(S.bm.models.flatMap((m) => m.seed_runs.map((r) => r.seed)))].sort((a, b) => a - b);
  return h('div.stack',
    panel({
      title: [simpleOnly(`Same model, ${word(seeds.length)} training runs`), techOnly(`${seeds.length} training seeds per model`)],
      sub: [simpleOnly('Each model was trained again from scratch with different random starts'), techOnly(`Each model trained from scratch with seeds ${listText(seeds.map(String))}; hover a row for every run`)],
      actions: [pick],
      body: el.seedBody,
    }),
    guard(() => bootstrapPanel(), 'The bootstrap panel'));
}

function renderSeeds() {
  if (!el.seedBody) return;
  mount(el.seedBody, guard(() => {
    const def = SEED_METRICS.find((d) => d.key === S.metric) || SEED_METRICS[0];
    return h('div.bm-anim',
      seedForest(def),
      h('div.bm-forest-key',
        h('span', h('i.bm-k-dot'), 'one training run'),
        h('span', h('i.bm-k-dia'), simpleOnly('average, bar = typical spread'), techOnly('mean, bar = ±1 standard deviation')),
        h('span', h('i.bm-k-tri'), simpleOnly('the saved model'), techOnly('stored weights (Table 1)'))),
      caps(FIG.seeds,
        null,
        `${def.label} of every seed run (${def.key === 'val_macro_f1' ? 'validation split, best epoch' : 'held-out test split'}). Models are sorted by their mean. Hover a row for every seed. The Lab 3 baselines were retrained for this study, so their seed-42 run need not equal the stored weights.`,
        'experiments/lab4_seed_robustness.csv, lab4_seed_robustness_runs.csv · GET /benchmarks'),
      h('div.bm-seed-grid', h('div.tech', seedPairTable(def)), h('div', seedSummary(def))));
  }, `Fig. ${FIG.seeds}`));
  const pane = el.panes.get('robustness');
  if (pane && S.built.has('robustness')) pinModel(pane, pane.dataset.pin || null);
}

function seedRows(def) {
  return S.bm.models.map((m) => ({
    m,
    mean: m.seed_robustness[`${def.key}_mean`],
    sd: m.seed_robustness[`${def.key}_std`],
    runs: m.seed_runs.map((r) => ({ seed: r.seed, v: r[def.key], best: r.best_val_epoch })).filter((r) => Number.isFinite(r.v)),
    stored: def.stored(m),
  })).filter((r) => Number.isFinite(r.mean)).sort((a, b) => b.mean - a.mean);
}

function seedForest(def) {
  const rows = seedRows(def);
  if (!rows.length) return emptyState('chart', 'No seed runs for this metric', '');
  const W = 900;
  const labelW = 176;
  const valueW = 160;
  const rowH = 46;
  const top = 26;
  const plotBottom = top + rows.length * rowH;
  const H = plotBottom + 46;
  const vals = rows.flatMap((r) => [r.mean - r.sd, r.mean + r.sd, r.stored, ...r.runs.map((q) => q.v)]).filter(Number.isFinite);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const rough = niceTicks(lo, hi, 6);
  const step = rough.length > 1 ? rough[1] - rough[0] : 0.01;
  const d0 = Math.floor(lo / step + 1e-9) * step;
  const d1 = Math.ceil(hi / step - 1e-9) * step;
  const x = linear([d0, d1], [labelW, W - valueW]);
  const ticks = niceTicks(d0, d1, 6);
  const dec = step >= 0.1 - 1e-9 ? 1 : step >= 0.01 - 1e-9 ? 2 : 3;
  const svg = chartSvg(W, H, { label: `${def.label} over training seeds`, cls: 'bm-forest' });
  append(svg, s('g.grid', ticks.map((t) => s('line', { x1: x(t), x2: x(t), y1: top - 4, y2: plotBottom }))));
  append(svg, s('text.label', { x: W - valueW + 16, y: top - 10 }, isDetail() ? 'mean ± s.d.' : 'average ± spread'));
  rows.forEach((r, i) => {
    const y0 = top + i * rowH;
    const mid = y0 + rowH / 2 - 3;
    const col = modelColor(r.m.key);
    const ours = r.m.key === PROPOSED;
    const g = s('g.bm-frow', { 'data-m': r.m.key });
    const xl = x(r.mean - r.sd);
    const xr = x(r.mean + r.sd);
    append(g,
      s('rect.bm-prow-bg', { x: 0, y: y0, width: W, height: rowH }),
      s('text.bm-plabel', { x: labelW - 16, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', 'font-weight': ours ? 700 : null }, r.m.name),
      s('text.bm-psub.tech', { x: labelW - 16, y: mid + 15, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, `${r.runs.length} seeds`),
      s('line', { x1: xl, x2: xr, y1: mid, y2: mid, stroke: col, 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0.55 }),
      s('line', { x1: xl, x2: xl, y1: mid - 6, y2: mid + 6, stroke: col, 'stroke-width': 1.5 }),
      s('line', { x1: xr, x2: xr, y1: mid - 6, y2: mid + 6, stroke: col, 'stroke-width': 1.5 }),
      s('path', { d: `M${x(r.mean)},${mid - 7}L${x(r.mean) + 7},${mid}L${x(r.mean)},${mid + 7}L${x(r.mean) - 7},${mid}Z`, fill: col, stroke: '#fff', 'stroke-width': 1.2 }),
      r.runs.map((q) => s('circle', { cx: x(q.v), cy: mid, r: 4.3, fill: HEX.card, 'fill-opacity': 0.6, stroke: ours ? HEX.accent : mix(col, HEX.ink, 0.25), 'stroke-width': 1.6 })),
      Number.isFinite(r.stored) && s('path', { d: `M${x(r.stored)},${mid + 8}L${x(r.stored) + 5},${mid + 16}L${x(r.stored) - 5},${mid + 16}Z`, fill: HEX.ink2 }),
      s('text.bm-pvalue', { x: W - valueW + 16, y: mid, 'dominant-baseline': 'middle' },
        s('tspan', { 'font-weight': 700, fill: ours ? HEX.accent : HEX.ink }, N3(r.mean)),
        s('tspan', { fill: HEX.ink3 }, ` ± ${N3(r.sd)}`)));
    g.addEventListener('pointerenter', (e) => tip.show(e, seedTip(def, r)));
    g.addEventListener('pointermove', (e) => tip.move(e));
    g.addEventListener('pointerleave', () => tip.hide());
    append(svg, g);
  });
  const ay = plotBottom + 2;
  append(svg, s('g.axis',
    s('line', { x1: labelW, x2: W - valueW, y1: ay, y2: ay }),
    ticks.map((t) => [s('line', { x1: x(t), x2: x(t), y1: ay, y2: ay + 4 }), s('text', { x: x(t), y: ay + 17, 'text-anchor': 'middle' }, fmt.num(t, dec))])));
  append(svg, s('text.label', { x: (labelW + W - valueW) / 2, y: ay + 37, 'text-anchor': 'middle' }, `${def.label} (higher is better)`));
  return svg;
}

function seedTip(def, r) {
  const runs = [...r.runs].sort((a, b) => a.seed - b.seed);
  const below = r.runs.filter((q) => q.v < r.stored - 1e-12).length;
  return h('div', h('b', `${r.m.name} · ${def.label}`),
    h('div.mono', `mean ${fmt.num(r.mean, 4)} ± ${fmt.num(r.sd, 4)} (${r.runs.length} seeds)`),
    h('div.bm-tip-rows', runs.map((q) => h('div.bm-tip-row', h('i', { style: { background: modelColor(r.m.key) } }), h('span', `seed ${q.seed}`), h('span.mono', fmt.num(q.v, 4)), h('span.mono.bm-tip-x', `best ep. ${q.best}`)))),
    Number.isFinite(r.stored) && h('div', { style: { marginTop: '4px' } }, `Stored weights (Table ${TBL.master}): ${fmt.num(r.stored, 4)}; ${below} of ${r.runs.length} seed runs score lower.`));
}

function seedPairTable(def) {
  const ours = ourModel();
  const mine = new Map(ours.seed_runs.map((r) => [r.seed, r[def.key]]));
  const rows = S.bm.models.filter((m) => m.key !== PROPOSED).map((m) => {
    const pairs = m.seed_runs.filter((r) => mine.has(r.seed) && Number.isFinite(r[def.key])).map((r) => mine.get(r.seed) - r[def.key]);
    return { m, pairs, wins: pairs.filter((d) => d > 1e-12).length, delta: mean(pairs), mean: m.seed_robustness[`${def.key}_mean`], sd: m.seed_robustness[`${def.key}_std`] };
  });
  return h('div',
    h('div.table-wrap', h('table.table.compact.bm-pairs',
      h('thead', h('tr',
        h('th', 'Baseline'),
        h('th.r', [def.label, h('br'), 'mean ± s.d.']),
        h('th.r', { title: `${ours.name} minus the baseline for each seed, averaged over the seeds` }, ['Mean Δ,', h('br'), 'paired by seed']),
        h('th.r', [ours.name, h('br'), 'higher on']))),
      h('tbody', rows.map((r) => h('tr', { 'data-hl': r.m.key },
        h('td', modelCell(r.m)),
        h('td.r.num', `${N3(r.mean)} ± ${N3(r.sd)}`),
        h('td.r.num', SG(r.delta)),
        h('td.r.num', `${r.wins} of ${r.pairs.length} seeds`)))))),
    tcap(TBL.seedPairs, `Seed-paired comparison: for each seed, ${ours.name}'s ${def.label} minus the baseline's, trained with the same seed.`, 'GET /benchmarks · models[].seed_runs'));
}

function seedSummary(def) {
  const rows = seedRows(def);
  if (rows.length < 2) return null;
  const [a, b] = rows;
  const ours = ourModel();
  const parts = [`${a.m.name} has the highest mean ${def.label} over the seeds (${N3(a.mean)} ± ${N3(a.sd)}); next is ${b.m.name} (${N3(b.mean)} ± ${N3(b.sd)}).`];
  const gap = a.mean - b.mean;
  const close = gap < Math.max(a.sd, b.sd);
  parts.push(close
    ? ` The gap, ${N3(gap)}, is smaller than one standard deviation, so seed noise alone can swap these two.`
    : ` The gap, ${N3(gap)}, is larger than one standard deviation of either model.`);
  const mineRow = rows.find((r) => r.m.key === PROPOSED);
  let storedNote = '';
  if (mineRow && Number.isFinite(mineRow.stored) && mineRow.runs.length) {
    const below = mineRow.runs.filter((q) => q.v < mineRow.stored - 1e-12).length;
    const above = mineRow.runs.filter((q) => q.v > mineRow.stored + 1e-12).length;
    if (below === 0) {
      parts.push(` The stored ${ours.name} weights score ${N3(mineRow.stored)}, the lowest of its ${mineRow.runs.length} seed runs, so Table ${TBL.master} does not show its best seed.`);
      storedNote = ` The saved ${ours.name} is its weakest run (${N3(mineRow.stored)}).`;
    } else if (above === 0) {
      parts.push(` The stored ${ours.name} weights score ${N3(mineRow.stored)}, the highest of its ${mineRow.runs.length} seed runs; its seed mean (${N3(mineRow.mean)}) is the fairer figure.`);
      storedNote = ` The saved ${ours.name} is its best run, so its average (${N3(mineRow.mean)}) is the fairer figure.`;
    } else parts.push(` The stored ${ours.name} weights (${N3(mineRow.stored)}) sit inside the range of its seed runs.`);
  }
  const short = `${a.m.name} has the highest average ${def.label} (${N3(a.mean)}); ${b.m.name} is ${close ? 'close enough that a different random start could swap them' : 'behind by more than the typical spread'}.${storedNote}`;
  return summary(short, parts.join(''));
}

// ---------------------------------------------------------- bootstrap
function intervalPlot({ rows, width = 430, labelW = 108, valueW = 92, rowH = 40, top = 24, domain, zero = false, axisLabel, valueHead, label, dec = 2, signed = false }) {
  const plotBottom = top + rows.length * rowH;
  const H = plotBottom + 46;
  const x = linear(domain, [labelW, width - valueW]);
  const svg = chartSvg(width, H, { label, cls: 'bm-interval' });
  const ticks = niceTicks(domain[0], domain[1], 4);
  append(svg, s('g.grid', ticks.map((t) => s('line', { x1: x(t), x2: x(t), y1: top - 4, y2: plotBottom }))));
  if (zero) append(svg, s('line', { x1: x(0), x2: x(0), y1: top - 8, y2: plotBottom + 2, stroke: HEX.ink2, 'stroke-width': 1.2 }));
  if (valueHead) append(svg, s('text.label', { x: width - valueW + 12, y: top - 10 }, valueHead));
  rows.forEach((r, i) => {
    const y0 = top + i * rowH;
    const mid = y0 + rowH / 2;
    const col = r.muted ? HEX.ink4 : modelColor(r.key);
    const g = s('g.bm-irow', { 'data-m': r.key });
    append(g,
      s('rect.bm-prow-bg', { x: 0, y: y0, width, height: rowH }),
      s('text.bm-plabel', { x: labelW - 12, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', 'font-weight': r.key === PROPOSED ? 700 : null }, r.label),
      s('line', { x1: x(r.lo), x2: x(r.hi), y1: mid, y2: mid, stroke: col, 'stroke-width': 2.4 }),
      s('line', { x1: x(r.lo), x2: x(r.lo), y1: mid - 6, y2: mid + 6, stroke: col, 'stroke-width': 1.5 }),
      s('line', { x1: x(r.hi), x2: x(r.hi), y1: mid - 6, y2: mid + 6, stroke: col, 'stroke-width': 1.5 }),
      s('circle', { cx: x(r.center), cy: mid, r: r.key === PROPOSED ? 6 : 5, fill: r.hollow ? HEX.card : col, stroke: r.hollow ? col : '#fff', 'stroke-width': r.hollow ? 2 : 1.3 }),
      s('text.bm-pvalue', { class: r.textCls || null, x: width - valueW + 12, y: mid, 'dominant-baseline': 'middle', style: r.textCls ? null : { fill: r.muted ? HEX.ink3 : HEX.ink } }, r.text));
    if (r.tip) {
      g.addEventListener('pointerenter', (e) => tip.show(e, r.tip()));
      g.addEventListener('pointermove', (e) => tip.move(e));
      g.addEventListener('pointerleave', () => tip.hide());
    }
    append(svg, g);
  });
  const ay = plotBottom + 2;
  append(svg, s('g.axis',
    s('line', { x1: labelW, x2: width - valueW, y1: ay, y2: ay }),
    ticks.map((t) => [s('line', { x1: x(t), x2: x(t), y1: ay, y2: ay + 4 }), s('text', { x: x(t), y: ay + 17, 'text-anchor': 'middle' }, signed ? (Math.abs(t) < 1e-12 ? '0' : fmt.signed(t, dec)) : fmt.num(t, dec))])));
  if (axisLabel) append(svg, s('text.label', { x: (labelW + width - valueW) / 2, y: ay + 37, 'text-anchor': 'middle' }, axisLabel));
  return svg;
}

function niceDomain(lo, hi, count = 4) {
  const rough = niceTicks(lo, hi, count);
  const step = rough.length > 1 ? rough[1] - rough[0] : 0.01;
  return [Math.floor(lo / step + 1e-9) * step, Math.ceil(hi / step - 1e-9) * step];
}

function bootstrapReading(c) {
  const [lo, hi] = c.delta_ci95;
  if (lo > 0) return { kind: 'ok', label: `${ourModel().name} better`, word: 'ours better', note: '95% CI excludes 0' };
  if (hi < 0) return { kind: 'bad', label: 'Baseline better', word: 'baseline better', note: '95% CI excludes 0' };
  return { kind: 'outline', label: 'Within noise', word: 'within noise', note: '95% CI includes 0' };
}

function bootstrapPanel() {
  const detail = isDetail();
  const bs = S.bm.bootstrap;
  const comps = bs?.comparisons || {};
  const ms = S.bm.models;
  const ours = ourModel();
  const rounds = bs?.rounds;
  const ciRows = ms.filter((m) => comps[m.csv_name]?.macro_f1_ci95).map((m) => {
    const [lo, hi] = comps[m.csv_name].macro_f1_ci95;
    return {
      key: m.key, label: m.name, center: m.metrics.macro_f1, lo, hi, text: `${N3(lo)}–${N3(hi)}`,
      tip: () => h('div', h('b', `${m.name} · test Macro-F1 ${fmt.num(m.metrics.macro_f1, 4)}`), h('div.mono', `95% CI ${fmt.num(lo, 4)} to ${fmt.num(hi, 4)}`), h('div.small', `2.5th and 97.5th percentiles over ${fmt.int(rounds)} resamples of the test students.`)),
    };
  }).sort((a, b) => b.center - a.center);
  const dRows = ms.filter((m) => m.key !== PROPOSED && comps[m.csv_name]?.delta_ci95).map((m) => {
    const c = comps[m.csv_name];
    const [lo, hi] = c.delta_ci95;
    const crosses = lo <= 0 && hi >= 0;
    const read = bootstrapReading(c);
    return {
      key: m.key, label: m.name, center: c.delta_mean, lo, hi, muted: crosses, hollow: crosses, c, m, read,
      text: detail ? `P = ${fmt.num(c.p_proposed_better, 3)}` : read.word,
      textCls: detail ? null : `bm-verdict ${read.kind}`,
      tip: () => (detail
        ? h('div', h('b', `${ours.name} − ${m.name}`),
          h('div.mono', `Δ Macro-F1 ${fmt.signed(c.delta_mean, 4)}`),
          h('div.mono', `95% CI ${fmt.signed(lo, 4)} to ${fmt.signed(hi, 4)}`),
          h('div', `${ours.name} scored higher in ${fmt.int(Math.round(c.p_proposed_better * rounds))} of ${fmt.int(rounds)} paired resamples (P = ${fmt.num(c.p_proposed_better, 3)}).`),
          h('div.small', crosses ? 'The interval includes zero: within noise.' : 'The interval excludes zero.'))
        : h('div', h('b', `${ours.name} vs ${m.name}`),
          h('div', `Ours higher in ${fmt.pct(c.p_proposed_better, 0)} of ${fmt.int(rounds)} re-draws.`))),
    };
  }).sort((a, b) => b.center - a.center);
  if (!ciRows.length && !dRows.length) return panel({ title: 'Paired bootstrap', body: emptyState('chart', 'No bootstrap results in the export', '') });
  const ciDom = niceDomain(Math.min(...ciRows.map((r) => r.lo)), Math.max(...ciRows.map((r) => r.hi)));
  const dDom = niceDomain(Math.min(0, ...dRows.map((r) => r.lo)), Math.max(0, ...dRows.map((r) => r.hi)));
  const ciSvg = intervalPlot({ rows: ciRows, domain: ciDom, valueHead: '95% CI', axisLabel: 'Test Macro-F1', label: 'Macro-F1 with bootstrap confidence intervals' });
  const dSvg = intervalPlot({
    rows: dRows, domain: dDom, zero: true, valueHead: detail ? 'P(better)' : 'verdict', valueW: 92,
    axisLabel: detail ? `Δ Macro-F1 (${ours.name} − baseline)` : 'Our Macro-F1 minus the baseline\'s',
    label: 'Paired bootstrap differences', signed: true,
  });
  const table = h('div.table-wrap', h('table.table.compact.bm-boot',
    h('thead', h('tr', h('th', 'Baseline'), h('th.r', ['Δ Macro-F1', h('br'), 'mean']), h('th.r', ['95% CI', h('br'), 'of Δ']), h('th.r', ['P(', ours.name, h('br'), 'better)']), h('th', 'Reading'))),
    h('tbody', dRows.map((r) => h('tr', { 'data-hl': r.key },
      h('td', modelCell(r.m)),
      h('td.r.num', SG(r.c.delta_mean)),
      h('td.r.num', `${SG(r.lo)} to ${SG(r.hi)}`),
      h('td.r.num', fmt.num(r.c.p_proposed_better, 3)),
      h('td', h('span.tag.outline.bm-read', { class: r.read.kind }, r.read.label), h('span.small.muted', ` ${r.read.note}`)))))));
  const sum2 = bootstrapSummary(dRows);
  return panel({
    title: [simpleOnly('Is the gap real or luck?'), techOnly(`Paired bootstrap, ${fmt.int(rounds)} resamples of the test students`)],
    sub: [
      simpleOnly(`The ${fmt.int(S.bm.test_rows)} test students were re-drawn ${fmt.int(rounds)} times and both models scored on each draw`),
      techOnly(`Each round resamples the ${fmt.int(S.bm.test_rows)} test students with replacement and scores ${ours.name} and the baseline on the same draw`),
    ],
    body: [
      h('div.bm-two.bm-boot-grid.bm-anim',
        h('figure.bm-fig.tech', ciSvg, caption(FIG.bootCi, 'Test Macro-F1 of the stored weights (dot) with its 95% bootstrap interval. Hover a row for exact bounds.', 'experiments/lab4_bootstrap.json · GET /benchmarks')),
        h('figure.bm-fig', dSvg, caps(FIG.bootDelta,
          'A bar that crosses the zero line means the gap could be luck.',
          `Difference in Macro-F1, ${ours.name} minus each baseline, on the same resampled students. Hollow grey: the 95% interval crosses zero. P: share of resamples in which ${ours.name} scores higher.`,
          'experiments/lab4_bootstrap.json · GET /benchmarks')),
        h('div.simple-only.bm-boot-side', sum2.short && h('p.bm-short', sum2.short))),
      h('div.tech',
        table,
        tcap(TBL.bootstrap, `Paired bootstrap of the Macro-F1 difference (${fmt.int(rounds)} rounds, seed ${bs?.seed ?? '—'}).`, 'experiments/lab4_bootstrap.json · GET /benchmarks'),
        sum2.long && takeaway(sum2.long)),
    ],
  });
}

function bootstrapSummary(dRows) {
  const ours = ourModel();
  const better = dRows.filter((r) => r.lo > 0);
  const noise = dRows.filter((r) => r.lo <= 0 && r.hi >= 0);
  const worse = dRows.filter((r) => r.hi < 0);
  const parts = [];
  if (better.length) parts.push(`On the same resampled students, ${ours.name}'s Macro-F1 is higher than ${listText(better.map((r) => `${r.label}'s (Δ ${SG(r.center)}, 95% CI ${SG(r.lo)} to ${SG(r.hi)})`))}, and ${better.length === 1 ? 'that interval excludes' : 'those intervals exclude'} zero.`);
  if (noise.length) parts.push(` Against ${listText(noise.map((r) => `${r.label} (Δ ${SG(r.center)}, P = ${fmt.num(r.c.p_proposed_better, 2)})`))} the interval includes zero: the difference is within noise.`);
  if (worse.length) parts.push(` ${listText(worse.map((r) => r.label))} ${worse.length === 1 ? 'scores' : 'score'} reliably higher than ${ours.name}.`);
  const edge = better.filter((r) => r.lo < 0.01).sort((a, b) => a.lo - b.lo)[0];
  if (edge) parts.push(` The ${edge.label} margin is narrow: its lower bound is only ${SG(edge.lo)}.`);
  const short = [];
  if (better.length) short.push(`${ours.name} is ahead of ${listText(better.map((r) => r.label))} by more than test-set luck explains${edge ? ` (narrowly for ${edge.label})` : ''}.`);
  if (noise.length) short.push(`Against ${listText(noise.map((r) => r.label))} the gap is too small to rule out luck.`);
  if (worse.length) short.push(`${listText(worse.map((r) => r.label))} ${worse.length === 1 ? 'is' : 'are'} reliably better.`);
  return { short: short.join(' '), long: parts.join('').trim() };
}

// ================================================================== SPECS
function paneSpecs() {
  return h('div.stack', storedPanel(), h('div.bm-specs-grid.tech', sharedPanel(), envPanel()), datasetPanel());
}

function regEntry(key) {
  return S.reg?.models?.find((m) => m.key === key) || null;
}

function checkMark(value, what) {
  if (value == null) return h('span.muted', { title: `${what}: unknown (GET /models unavailable)` }, '—');
  return value
    ? h('span.bm-ok', { title: `${what}: yes` }, icon('check', 16), h('span.sr-only', 'yes'))
    : h('span.bm-bad', { title: `${what}: no` }, icon('x', 16), h('span.sr-only', 'no'));
}

function shaButton(hash) {
  if (!hash) return h('span.muted', '—');
  const b = h('button.bm-sha', { type: 'button', 'aria-label': `Copy SHA-256 ${hash}`, onclick: async () => { if (await copyText(hash)) toast('SHA-256 copied to the clipboard.', 'ok'); } }, `${hash.slice(0, 16)}…`);
  bindTip(b, () => h('div', h('b', 'SHA-256'), h('div.mono.bm-hash', hash.slice(0, 32), h('br'), hash.slice(32)), h('div.small', 'Click to copy.')));
  return b;
}

// A file path that may wrap after "/" and "_" (the directory is muted, the file name is not).
function breakable(text) {
  return String(text).split(/(?<=[/_])/).flatMap((part, i) => (i ? [h('wbr'), part] : [part]));
}

function pathCell(path) {
  const p = String(path || '');
  const i = p.lastIndexOf('/');
  return h('span.bm-path', { title: p }, i >= 0 && h('span.bm-dir', breakable(p.slice(0, i + 1))), h('span.bm-file', breakable(i >= 0 ? p.slice(i + 1) : p)));
}

function storedPanel() {
  const detail = isDetail();
  const ms = S.bm.models;
  const rows = ms.map((m) => {
    const r = regEntry(m.key);
    return {
      key: m.key, name: m.name, family: m.family, lab: m.lab, params: m.params, size: m.size_mb, bytes: r?.bytes,
      epochs: m.epochs_trained, best: m.best_val_epoch, bestF1: m.best_val_macro_f1, file: m.file, sha: m.sha256,
      liveSha: r?.sha256, verified: r ? r.verified : null, parity: r ? r.preprocessing_parity : null,
    };
  });
  const maxParams = Math.max(...rows.map((r) => r.params || 0), 1);
  const columns = [
    { key: 'name', label: 'Model', render: (r) => h('div', modelCell(S.byKey.get(r.key)), r.family && r.family !== r.name && h('div.bm-family', r.family)) },
    { key: 'lab', label: 'Lab', render: (r) => h('span.nowrap', r.lab) },
    {
      key: 'params', label: 'Params', align: 'r', best: 'min', title: 'Trainable parameters (learned weights)',
      render: (r) => h('span.bm-pcell', h('span', fmt.int(r.params)),
        h('span.bm-pbar', { 'aria-hidden': 'true' }, h('i', { style: { width: `${((r.params || 0) / maxParams) * 100}%`, background: modelColor(r.key) } }))),
    },
    { key: 'size', label: detail ? ['Size', h('br'), 'MB'] : 'Size MB', align: 'r', render: (r) => h('span', { title: r.bytes != null ? `${fmt.int(r.bytes)} bytes on disk` : null }, fmt.num(r.size, 3)) },
  ];
  if (detail) {
    columns.push(
      { key: 'epochs', label: ['Epochs', h('br'), 'trained'], align: 'r' },
      { key: 'best', label: ['Best val', h('br'), 'epoch'], align: 'r' },
      { key: 'bestF1', label: ['Best val', h('br'), 'Macro‑F1'], align: 'r', best: 'max', format: (v) => N3(v) },
      { key: 'file', label: 'Weights file', sort: false, render: (r) => pathCell(r.file) },
      { key: 'sha', label: 'SHA-256', sort: false, render: (r) => shaButton(r.sha) },
      {
        key: 'verified', label: 'Verified', align: 'c', sort: false, num: false,
        title: 'The SHA-256 of the weights file matched saved_models/weights_manifest.json when the server loaded it.',
        render: (r) => h('span', checkMark(r.verified, 'Checksum verified at start-up'), r.liveSha && r.liveSha !== r.sha && h('span.tag.warn', { title: 'The hash in benchmarks.json differs from the one the server verified.' }, 'hash differs')),
      },
      {
        key: 'parity', label: 'Parity', align: 'c', sort: false, num: false,
        title: 'The checkpoint records the SHA-256 of the preprocessor it was trained with; it equals the preprocessor being served.',
        render: (r) => checkMark(r.parity, 'Preprocessing parity'),
      },
    );
  }
  const table = sortableTable({
    rows, compact: true, columns,
    rowClass: (r) => [`bm-m-${r.key}`, r.key === PROPOSED ? 'ours' : null].filter(Boolean).join(' '),
  });
  const verified = rows.filter((r) => r.verified === true).length;
  const parity = rows.filter((r) => r.parity === true).length;
  const same = rows.filter((r) => r.liveSha && r.liveSha === r.sha).length;
  const fewest = rows.reduce((a, r) => (r.params < a.params ? r : a));
  const most = rows.reduce((a, r) => (r.params > a.params ? r : a));
  const ours = rows.find((r) => r.key === PROPOSED);
  return panel({
    cls: ['bm-specs-t', detail ? null : 'bm-specs-simple'], flush: true,
    title: [simpleOnly('Model size'), techOnly('Stored models')],
    sub: [
      simpleOnly(`The ${word(rows.length)} saved models the server loads`),
      techOnly(S.reg ? `Registry loaded at ${fmt.time(S.reg.loaded_once_at)} · ${verified} of ${rows.length} checksums verified · ${parity} of ${rows.length} with preprocessing parity` : 'Training facts from GET /benchmarks; verification flags need GET /models'),
    ],
    body: [
      S.regErr && detail && h('div.bm-pad', errorAlert(S.regErr, { title: 'GET /models failed, so the verification columns are empty' })),
      table,
      h('div.bm-capbox',
        tcaps(TBL.stored,
          ['Params: the number of learned weights; size: the saved file on disk.',
            ours ? ` ${ours.name} has ${fmt.int(ours.params)}${ours.key === fewest.key ? ', the fewest' : ours.key === most.key ? ', the most' : `, between ${fewest.name} (${fmt.int(fewest.params)}) and ${most.name} (${fmt.int(most.params)})`}.` : ''],
          `The ${rows.length} checkpoints the server loads. Hover a hash for all 64 characters, click to copy it.${S.reg ? ` For ${same} of ${rows.length} models the hash recorded in benchmarks.json equals the one the server verified at start-up.` : ''}`,
          'GET /benchmarks · models[]; GET /models · verified, preprocessing_parity')),
    ],
  });
}

function sharedPanel() {
  const files = S.reg?.shared_artifacts;
  if (!files) {
    return panel({ title: 'Shared preprocessing artifacts', body: S.regErr ? errorAlert(S.regErr, { title: 'GET /models failed' }) : emptyState('file', 'No shared artifacts listed', '') });
  }
  const rows = Object.entries(files).map(([name, f]) => ({ name, ...f }));
  const dirs = [...new Set(rows.map((r) => String(r.path || '').replace(/[^/]*$/, '')))];
  const where = dirs.length === 1 && dirs[0] ? ` All ${rows.length} live in ${dirs[0]}.` : '';
  return panel({
    cls: 'bm-specs-t', flush: true,
    title: 'Shared preprocessing artifacts',
    sub: `One preprocessor serves all ${S.bm.models.length} models, so every model sees the same encoded input`,
    body: [
      h('div.table-wrap', h('table.table.compact',
        h('thead', h('tr', h('th', 'Artifact'), h('th.r', 'Size'), h('th', 'SHA-256'), h('th.c', 'Verified'))),
        h('tbody', rows.map((r) => h('tr',
          h('td', h('code', { title: r.path || null }, r.name)),
          h('td.r.num', { title: r.bytes != null ? `${fmt.int(r.bytes)} bytes` : null }, fmt.bytes(r.bytes)),
          h('td', shaButton(r.sha256)),
          h('td.c', checkMark(r.verified, 'Checksum verified'))))))),
      h('div.bm-capbox', tcap(TBL.shared, `${rows.filter((r) => r.verified).length} of ${rows.length} shared files matched their manifest checksum when the server started.${where}`, 'GET /models · shared_artifacts')),
    ],
  });
}

function datasetPanel() {
  const ds = S.bm.dataset;
  if (!ds) return panel({ title: 'Dataset and splits', body: emptyState('database', 'No dataset facts in the export', '') });
  const splits = Object.entries(ds.split_counts || {});
  const overlap = Object.entries(ds.overlap || {});
  const shares = CLASSES.map((c) => splits.map(([, v]) => (v.total ? v[c] / v.total : 0)));
  const maxDiff = Math.max(...shares.map((arr) => Math.max(...arr) - Math.min(...arr)));
  const allZero = overlap.length > 0 && overlap.every(([, v]) => v === 0);
  const short = `${fmt.int(ds.students)} students in ${word(splits.length)} splits with ${maxDiff < 0.01 ? 'almost the same' : 'a similar'} mix of outcomes${allZero ? '; no student record appears in two splits' : ''}.`;
  return panel({
    title: [simpleOnly('Data used'), techOnly('Dataset and splits')],
    sub: ds.name,
    body: [
      h('div.bm-ds',
        h('dl.dl.bm-dl.tech',
          h('dt', 'Students'), h('dd.mono', fmt.int(ds.students)),
          h('dt', 'Raw features'), h('dd', h('span.mono', fmt.int(ds.raw_features)), ' UCI columns, as typed in the form'),
          h('dt', 'Encoded features'), h('dd', h('span.mono', fmt.int(ds.encoded_features)), ' after scaling and one-hot encoding'),
          h('dt', 'Split seed'), h('dd.mono', String(ds.seed)),
          h('dt', 'Identical rows'), h('dd', overlap.map(([k, v]) => h('span.bm-ov', { class: v === 0 ? 'zero' : 'some' }, `${k.replace('_', ' ∩ ')} ${fmt.int(v)}`)))),
        h('div',
          h('div.table-wrap', h('table.table.compact.bm-splits',
            h('thead', h('tr', h('th', 'Split'), h('th.r', 'Students'), CLASSES.map((c) => h('th.r', c)), h('th', { style: { width: '34%' } }, 'Class mix'))),
            h('tbody', splits.map(([name, v]) => h('tr',
              h('td', h('b', name)),
              h('td.r.num', fmt.int(v.total)),
              CLASSES.map((c) => h('td.r.num', fmt.int(v[c]), h('span.bm-delta.tech', fmt.pct(v.total ? v[c] / v.total : 0, 1)))),
              h('td', splitBar(v))))))),
          tcaps(TBL.splits, null, 'Students per split and outcome; small figures are row shares.', 'experiments/split_verification.json · GET /benchmarks'))),
      summary(short, `Class shares differ by at most ${fmt.num(maxDiff * 100, 1)} percentage points between the splits, as a stratified split should.${allZero ? ' No raw feature row appears identically in two splits.' : ' Some identical raw feature rows appear in more than one split; see the counts on the left.'}`),
    ],
  });
}

function splitBar(v) {
  const bar = h('div.bm-mix', CLASSES.map((c) => h('i', { style: { width: `${v.total ? (v[c] / v.total) * 100 : 0}%`, background: classColor(c) } })));
  bindTip(bar, () => h('div', CLASSES.map((c) => h('div.mono', `${c.padEnd(9, ' ')} ${fmt.pct(v.total ? v[c] / v.total : 0, 1)} (${fmt.int(v[c])})`))));
  return bar;
}

function envPanel() {
  const train = S.bm.environment || {};
  const serve = S.health?.versions || {};
  const keys = [...new Set([...Object.keys(train), ...Object.keys(serve)])];
  const rows = keys.map((k) => ({ k, a: train[k], b: serve[k] }));
  const both = rows.filter((r) => r.a != null && r.b != null);
  const match = both.filter((r) => r.a === r.b).length;
  return panel({
    cls: 'bm-specs-t', flush: true,
    title: 'Software environment',
    sub: 'The run that exported the benchmarks against the server answering now',
    body: [
      S.healthErr && h('div.bm-pad', errorAlert(S.healthErr, { title: 'GET /health failed, so the serving column is empty' })),
      h('div.table-wrap', h('table.table.compact',
        h('thead', h('tr', h('th', 'Package'), h('th', 'Export run'), h('th', 'Serving now'), h('th.c', 'Match'))),
        h('tbody', rows.map((r) => h('tr',
          h('td', h('code', r.k.replace('_', '-'))),
          h('td.mono', r.a ?? '—'),
          h('td.mono', r.b ?? '—'),
          h('td.c', r.a != null && r.b != null ? checkMark(r.a === r.b, 'Same version') : h('span.small.muted', S.health?.engine === 'numpy' && r.b == null && (r.k === 'torch' || r.k === 'scikit_learn') ? 'not needed' : 'one side only'))))))),
      h('div.bm-capbox',
        tcap(TBL.env, `${match} of ${both.length} packages recorded on both sides have the same version.${S.health ? (S.health.engine === 'numpy' ? ' This server runs the NumPy engine, which needs neither PyTorch nor scikit-learn and gives the same predictions.' : ` The server uses ${S.health.torch_threads} torch thread${S.health.torch_threads === 1 ? '' : 's'}.`) : ''}`, 'GET /benchmarks · environment; GET /health · versions')),
    ],
  });
}

// ================================================================== LITERATURE
function citations() {
  const map = new Map();
  for (const m of S.bm.models) {
    for (const t of citeTags(m.reference)) {
      if (!map.has(t)) map.set(t, []);
      map.get(t).push(m);
    }
  }
  return map;
}

function paneLiterature() {
  const lit = S.bm.literature || [];
  if (!lit.length) return emptyState('file', 'No literature entries', 'benchmarks.json has no literature list.');
  const cited = citations();
  const isUci = (l) => /UCI/i.test(l.data || '');
  const years = lit.map((l) => Number(l.year)).filter(Number.isFinite);
  const y0 = Math.min(...years);
  const y1 = Math.max(...years);
  const filters = [
    { id: 'all', label: `All ${lit.length}`, test: () => true },
    { id: 'uci', label: `Same UCI data (${lit.filter(isUci).length})`, test: isUci },
    ...ordered(S.bm.models).filter((m) => citeTags(m.reference).length).map((m) => ({
      id: m.key, label: `${m.name} (${citeTags(m.reference).length})`, test: (l) => (cited.get(String(l.tag)) || []).some((x) => x.key === m.key), key: m.key,
    })),
  ];
  if (!filters.some((f) => f.id === S.lit)) S.lit = 'all';
  const trs = lit.map((l) => {
    const by = cited.get(String(l.tag)) || [];
    const doi = String(l.doi || '');
    return {
      l,
      tr: h('tr', { id: `bm-lit-${l.tag}`, 'data-hl': by[0]?.key || null },
        h('td.mono.bm-lit-tag', `[${l.tag}]`),
        h('td.bm-lit-study',
          h('b', l.name), h('span.muted', ` (${l.year})`),
          h('div.bm-venue', l.journal),
          doi && h('a.bm-doi', { href: `https://doi.org/${encodeURI(doi)}`, target: '_blank', rel: 'noopener noreferrer', title: `Open doi.org/${doi} in a new tab` }, `doi:${doi}`)),
        h('td', l.data, isUci(l) && h('div', tag('UCI data', 'outline'))),
        h('td', l.method),
        h('td', l.metrics),
        h('td', h('div', l.mapping), by.length ? h('div.bm-lit-models', by.map((m) => h('span.bm-chip-m', swatch(m.key), m.name))) : h('div.small.muted', 'context only, not a baseline here'))),
    };
  });
  const apply = () => {
    const f = filters.find((x) => x.id === S.lit) || filters[0];
    for (const { l, tr } of trs) tr.hidden = !f.test(l);
    chips.forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.id === S.lit)));
  };
  const chips = filters.map((f) => {
    const c = h('button.chip', { type: 'button', 'aria-pressed': String(f.id === S.lit), 'data-hl': f.key || null, onclick: () => { S.lit = f.id; apply(); syncUrl(); } }, f.key && swatch(f.key), f.label);
    c.dataset.id = f.id;
    return c;
  });
  apply();
  if (S.ref) {
    const row = trs.find((x) => String(x.l.tag) === String(S.ref));
    if (row) {
      row.tr.classList.add('bm-flash');
      requestAnimationFrame(() => row.tr.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
    }
    S.ref = null;
  }
  const uci = lit.filter(isUci).length;
  const labelExample = lit.find((l) => /binary|filter/i.test(l.data || ''));
  return panel({
    cls: 'bm-lit', flush: true,
    title: `Where this work sits in ${y0 === y1 ? y0 : `${y0}–${y1}`} literature`,
    sub: `Recent studies behind the baseline families; the bracketed numbers are the citations in Table ${TBL.master}`,
    body: [
      h('div.row.bm-chips', { role: 'group', 'aria-label': 'Filter studies' }, h('span.small.muted', 'Show'), chips),
      h('div.table-wrap', h('table.table.compact.bm-lit-table',
        h('thead', h('tr', h('th', '#'), h('th', 'Study'), h('th', 'Data'), h('th', 'Method'), h('th', 'Metrics reported'), h('th', 'Role in this project'))),
        h('tbody', trs.map((x) => x.tr)))),
      h('div.bm-capbox',
        tcap(TBL.lit, `${lit.length} studies, ${y0 === y1 ? y0 : `${y0} to ${y1}`}. DOI links open doi.org in a new tab (needs internet; everything else on this screen works offline).`, 'docs/literature.json · GET /benchmarks'),
        takeaway(`${uci} of ${lit.length} studies use the UCI dropout data, but none reports results on this project's ${fmt.int(S.bm.test_rows)}-student test split${labelExample ? `, and at least one changes the label set (${labelExample.name}: ${labelExample.data})` : ''}. Their published scores are therefore not comparable with Table ${TBL.master}; the table places the baseline families in context rather than ranking them against these papers.`)),
    ],
  });
}

const PANES = {
  overview: paneOverview,
  errors: paneErrors,
  curves: paneCurves,
  calibration: paneCalibration,
  training: paneTraining,
  robustness: paneRobustness,
  specs: paneSpecs,
  literature: paneLiterature,
};

// ================================================================== view contract
export default {
  async mount(root, ctx) {
    ctxRef = ctx;
    S.params = ctx.params;
    el.tabs = tabs(TABS.map(({ id, label }) => ({ id, label })), S.tab, (id) => selectTab(id));
    el.tabs.setAttribute('aria-label', 'Benchmark sections');
    el.tabs.querySelectorAll('button').forEach((b, i) => {
      b.id = `bm-tab-${TABS[i].id}`;
      b.setAttribute('aria-controls', `bm-pane-${TABS[i].id}`);
      b.setAttribute('tabindex', TABS[i].id === S.tab ? '0' : '-1');
      if (TABS[i].adv) b.classList.add('bm-adv');
    });
    el.tabs.addEventListener('keydown', onTabKey);
    el.more = h('button.bm-more.simple-only', { type: 'button', title: 'Switch to the Detailed view (D) for calibration, training histories and literature', onclick: goDetailed },
      'More tabs in Detailed');
    el.panesWrap = h('div.bm-panes', TABS.map(({ id }) => {
      const pane = h('section.bm-pane', { id: `bm-pane-${id}`, role: 'tabpanel', 'aria-labelledby': `bm-tab-${id}`, hidden: id !== S.tab });
      wireHighlight(pane, id);
      el.panes.set(id, pane);
      return pane;
    }));
    el.body = h('div.bm-body');
    mount(root,
      pageHead({
        title: 'Benchmarks',
        lede: 'How our model compares with the baselines on students it never saw.',
        actions: [h('a.btn.btn-sm.tech', { href: '/benchmarks', target: '_blank', rel: 'noopener', title: 'Open the JSON behind every number on this screen' }, icon('code', 15), 'GET /benchmarks')],
      }),
      h('div.bm-tabbar', el.tabs, el.more),
      el.body);
    el.lede = root.querySelector('.lede');
    window.addEventListener('detailchange', onDetailChange);
    await load();
  },

  show(params) {
    S.params = params;
    if (!S.bm) return;
    applyParams(params);
  },

  hide() {
    tip.hide();
    syncUrlSoon.cancel();
  },
};
