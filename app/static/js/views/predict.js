// 01 Predict: course features F1 (raw input), F2 (proposed vs baseline on the exact same
// input) and F3 (class, probability bars, latency, low-confidence flag and a live SHAP
// explanation beside every prediction).
//
// One model selected   -> POST /predict
// A comparison chosen  -> POST /compare with both keys: the server validates and encodes the
//                         record once and feeds that same tensor to both models.
// What-if sliders      -> while a slider moves, the same call without SHAP (about 20 ms);
//                         when it is released, the full call with SHAP. The colour of each
//                         slider track comes from one POST /predict/batch call that sweeps
//                         every slider across its range with all other fields held fixed.

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, toast, segmented, switchCtl, tabs,
  selectCtl, pageHead, caption, classBadge, emptyState, skeleton, jsonView, copyText, debounce,
  typingTarget, isDetail, clamp, CLASSES, HEX, classColor, mix,
} from '../dom.js';
import { hBars, heatmap, ternary, sparkHistogram } from '../charts.js';
import { api } from '../api.js';
import { store, fieldIndex, fieldLabel } from '../store.js';

const PREFS = 'eduguard.predict.v1';
const GROUP_TITLES = {
  'Sem-1': 'Semester 1', 'Sem-2': 'Semester 2', 'Prior edu.': 'Prior edu.', Financial: 'Financial',
  Demographic: 'Demographic', Enrollment: 'Enrollment', Family: 'Family', 'Macro-econ.': 'Macro',
};
const STEP = { count: 1, age: 1, order: 1, grade20: 0.5, grade200: 1, rate: 0.1 };
const NEGATIVE = '#8794a3';
const DENSE = '#c4ab82';

// What-if controls: the fields a teacher would actually ask about.
const SEMS = ['1st', '2nd'];
const semFields = (sem) => ({
  enrolled: `Curricular units ${sem} sem (enrolled)`,
  evaluations: `Curricular units ${sem} sem (evaluations)`,
  approved: `Curricular units ${sem} sem (approved)`,
  grade: `Curricular units ${sem} sem (grade)`,
});
const AGE = 'Age at enrollment';
const TOGGLES = [
  { name: 'Tuition fees up to date', label: 'Fees paid on time' },
  { name: 'Scholarship holder', label: 'Scholarship' },
  { name: 'Debtor', label: 'Owes the university' },
];
const GRADE_RANGE = [10, 18.5]; // passing grades on the 0-20 scale, inside the training range of both semesters
const AGE_RANGE = [17, 60];

const EXAMPLE_LABELS = {
  'at-risk-no-units': 'No units passed',
  'steady-graduate': 'Steady graduate',
  'enrolled-ours-right': 'Ours right, Residual MLP wrong',
  borderline: 'Borderline',
  'split-vote': 'Five models disagree',
  'mature-evening': 'Mature evening student',
};

const S = {
  schema: null, fields: null, samples: null, models: [], info: {},
  record: {}, source: null, edited: false,
  model: 'sg_fusionnet', against: 'resmlp', live: true,
  group: null, panel: 'whatif', seq: 0, busy: false,
  out: null, explained: null, error: null, call: null,
  explainKey: null, shapClass: null, showAll: false, tab: 'shap', layer: 1, head: 'mean',
  benchmarks: null, issuesByField: new Map(), warningsByField: new Map(),
  sweep: null, sweepSeq: 0, sweepFresh: false, sweepKeep: null, prevPred: new Map(),
  fastBusy: false, fastAgain: false,
};
const el = { rows: new Map(), groupButtons: new Map(), groupPanes: new Map(), wi: new Map(), chips: new Map(), semNotes: new Map() };
let ctxRef = null;

// ------------------------------------------------------------------ helpers
function toNumber(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v !== 'string') return null;
  const t = v.trim().replace(',', '.');
  if (t === '') return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

function cleanRecord(record = S.record) {
  const out = {};
  for (const [k, v] of Object.entries(record)) {
    if (typeof v === 'string') {
      const t = v.trim();
      const n = toNumber(t);
      out[k] = t === '' ? '' : n === null ? t : n;
    } else {
      out[k] = v;
    }
  }
  return out;
}

function valueState(field, v) {
  if (v === undefined) return 'bad';
  if (field.kind === 'nominal') {
    const n = toNumber(v);
    if (n === null || !Number.isInteger(n)) return 'bad';
    return field.options?.some((o) => o.code === n) ? 'ok' : 'warn';
  }
  const n = toNumber(v);
  if (n === null) return 'bad';
  const [lo, hi] = field.domain || [-Infinity, Infinity];
  if (n < lo || n > hi || (field.integer && !Number.isInteger(n))) return 'bad';
  const t = field.training;
  if (t && (n < t.min || n > t.max)) return 'warn';
  return 'ok';
}

function modelLabel(key) {
  const m = S.info[key];
  return m ? m.name : key;
}

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem(PREFS) || '{}');
    if (p.model && S.info[p.model]) S.model = p.model;
    if (p.against === 'none' || S.info[p.against]) S.against = p.against;
    if (typeof p.live === 'boolean') S.live = p.live;
  } catch { /* ignore */ }
  if (S.against === S.model) S.against = 'none';
}

function savePrefs() {
  try { localStorage.setItem(PREFS, JSON.stringify({ model: S.model, against: S.against, live: S.live })); } catch { /* ignore */ }
}

function sourceFromSample(sample) {
  return { id: sample.id, title: sample.title, actual: sample.actual, row: sample.source_row, tag: sample.tag, story: sample.story };
}

// ------------------------------------------------------------------ what-if record logic
function defaultGrade(sem) {
  const median = S.fields.get(semFields(sem).grade)?.training?.median ?? 12;
  return clamp(Math.round(median * 2) / 2, GRADE_RANGE[0], GRADE_RANGE[1]);
}

// One what-if change keeps the record consistent the way a real transcript is: passed units
// never exceed the evaluations taken, and the average grade is 0 exactly when nothing was
// passed. The same rule builds the sweep rows, so the slider colours match what dragging does.
function withChange(record, name, value) {
  const out = { ...record, [name]: value };
  for (const sem of SEMS) {
    const f = semFields(sem);
    if (name !== f.approved) continue;
    const evaluations = toNumber(out[f.evaluations]);
    if (evaluations === null || evaluations < value) out[f.evaluations] = value;
    const grade = toNumber(out[f.grade]);
    if (value === 0) out[f.grade] = 0;
    else if (!(grade > 0)) out[f.grade] = defaultGrade(sem);
  }
  return out;
}

function sliderDefs(record) {
  const defs = new Map();
  for (const sem of SEMS) {
    const f = semFields(sem);
    const enrolled = Math.max(0, Math.round(toNumber(record[f.enrolled]) ?? 0));
    const passed = toNumber(record[f.approved]);
    const grade = toNumber(record[f.grade]);
    defs.set(f.approved, { kind: 'passed', sem, min: 0, max: Math.max(enrolled, passed ?? 0, 1), step: 1, value: passed, enabled: enrolled > 0 || (passed ?? 0) > 0, enrolled });
    const lo = grade > 0 ? Math.min(GRADE_RANGE[0], Math.floor(grade * 2) / 2) : GRADE_RANGE[0];
    const hi = Math.max(GRADE_RANGE[1], Math.ceil((grade ?? 0) * 2) / 2);
    defs.set(f.grade, { kind: 'grade', sem, min: lo, max: hi, step: 0.5, value: grade, enabled: (passed ?? 0) > 0 });
  }
  const age = toNumber(record[AGE]);
  defs.set(AGE, { kind: 'age', min: Math.min(AGE_RANGE[0], age ?? AGE_RANGE[0]), max: Math.max(AGE_RANGE[1], age ?? 0), step: 1, value: age, enabled: age !== null });
  return defs;
}

function sweepValues(def) {
  if (!def.enabled) return [];
  const out = [];
  for (let v = def.min; v <= def.max + 1e-9; v += def.step) out.push(Math.round(v * 100) / 100);
  return out;
}

function valueText(def, v) {
  if (v === null || v === undefined) return '—';
  if (def.kind === 'passed') return `${fmt.value(v)} of ${def.enrolled}`;
  if (def.kind === 'grade') return v > 0 ? `${fmt.value(v)} / 20` : '—';
  return `${fmt.value(v)} years`;
}

// ------------------------------------------------------------------ record loading
function loadRecord(record, source, { run: doRun = true, origin } = {}) {
  S.record = { ...record };
  S.source = source;
  S.edited = false;
  S.shapClass = null;
  S.issuesByField.clear();
  S.warningsByField.clear();
  for (const name of el.rows.keys()) syncControl(name);
  syncWhatIf();
  markSweepStale(null);
  updateSourceLine();
  markPresets();
  if (origin !== 'store') store.setRecord(S.record, S.source, 'predict');
  if (doRun) {
    run({ reason: 'load' });
    refreshSweep();
  }
}

function markEdited() {
  if (S.edited) return;
  S.edited = true;
  updateSourceLine();
  markPresets();
}

// Edit from the full form (typed values, selects, steppers).
function setValue(name, value, { immediate = false } = {}) {
  if (value === undefined) delete S.record[name];
  else S.record[name] = value;
  markEdited();
  refreshFieldState(name);
  syncWhatIf();
  markSweepStale(null);
  store.setRecord(S.record, S.source ? { ...S.source, edited: true } : null, 'predict');
  if (S.live) {
    (immediate ? runNow : runSoon)();
    sweepSoon();
  }
}

// Edit from a what-if slider or toggle. While dragging, predictions skip SHAP so they come
// back in a few milliseconds; releasing the slider asks for the full answer with SHAP.
function whatIf(name, value, final) {
  const next = withChange(S.record, name, value);
  const changed = Object.keys(next).filter((k) => next[k] !== S.record[k]);
  if (!changed.length && !final) return;
  for (const k of changed) S.record[k] = next[k];
  if (changed.length) {
    markEdited();
    for (const k of changed) syncControl(k);
    markSweepStale(name);
  }
  syncWhatIf();
  store.setRecord(S.record, S.source ? { ...S.source, edited: true } : null, 'predict');
  if (!S.live) return;
  if (final) {
    S.fastAgain = false;
    runFullSoon();
    sweepSoon();
  } else {
    runFast();
  }
}

const runSoon = debounce(() => run({ reason: 'edit' }), 300);
const runFullSoon = debounce(() => run({ reason: 'edit' }), 90);
function runNow() {
  runSoon.cancel();
  run({ reason: 'edit' });
}

async function runFast() {
  if (S.fastBusy) {
    S.fastAgain = true;
    return;
  }
  S.fastBusy = true;
  try {
    await run({ reason: 'drag', explain: false });
  } finally {
    S.fastBusy = false;
    if (S.fastAgain) {
      S.fastAgain = false;
      runFast();
    }
  }
}

// ------------------------------------------------------------------ prediction
async function run({ reason = 'manual', explain = true } = {}) {
  runSoon.cancel();
  if (explain) runFullSoon.cancel();
  const seq = ++S.seq;
  const record = cleanRecord();
  const keys = [S.model];
  if (S.against !== 'none' && S.against !== S.model) keys.push(S.against);
  const compare = keys.length > 1;
  const path = compare ? '/compare' : '/predict';
  const body = compare ? { models: keys, record, explain, top_k: 12 } : { model: S.model, record, explain, top_k: 12 };
  if (explain) setBusy(true);
  try {
    const resp = await api.post(path, body, { quiet: !explain });
    if (seq !== S.seq) return;
    S.call = { path, body, status: 200, response: resp, ms: resp._roundTripMs };
    S.out = compare
      ? { results: resp.results, input: resp.input, agreement: resp.agreement, server_ms: resp.server_ms }
      : {
        results: [resp],
        input: {
          fingerprint: resp.input_fingerprint, warnings: resp.warnings || [],
          validation_ms: resp.latency_breakdown_ms?.validation, preprocessing_ms: resp.latency_breakdown_ms?.preprocessing,
        },
        agreement: null,
        server_ms: resp.server_ms,
      };
    S.error = null;
    if (explain) S.explained = S.out;
    if (!S.out.results.some((r) => r.model === S.explainKey)) S.explainKey = S.out.results[0].model;
    S.issuesByField.clear();
    S.warningsByField.clear();
    for (const w of S.out.input.warnings || []) if (w.field) S.warningsByField.set(w.field, [...(S.warningsByField.get(w.field) || []), w]);
    if (explain) renderAll();
    else {
      renderResults();
      el.explainBody?.classList.add('stale');
    }
  } catch (err) {
    if (seq !== S.seq) return;
    S.call = { path, body, status: err.status, response: err.body, ms: err.roundTripMs, error: err };
    S.error = err;
    S.issuesByField.clear();
    S.warningsByField.clear();
    for (const issue of err.issues || []) if (issue.field) S.issuesByField.set(issue.field, [...(S.issuesByField.get(issue.field) || []), issue]);
    renderAll();
    if (reason === 'load' || reason === 'paste') {
      const first = (err.issues || []).find((i) => i.field && el.rows.has(i.field));
      if (first) {
        showPanel('all');
        selectGroup(el.rows.get(first.field).field.short);
      }
    }
  } finally {
    if (seq === S.seq) setBusy(false);
  }
}

function setBusy(on) {
  S.busy = on;
  el.busy?.classList.toggle('on', on);
  el.runButton?.toggleAttribute('disabled', on);
}

// ------------------------------------------------------------------ what-if sweep (slider colours)
const sweepSoon = debounce(() => refreshSweep(), 300);

function csvCell(v) {
  const t = v === undefined || v === null ? '' : String(v);
  return /[",\n;]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
}

async function refreshSweep() {
  if (!S.schema) return;
  sweepSoon.cancel();
  const seq = ++S.sweepSeq;
  const base = cleanRecord();
  const defs = sliderDefs(base);
  const plan = [];
  const rows = [];
  for (const [name, def] of defs) {
    for (const v of sweepValues(def)) {
      plan.push({ name, value: v });
      rows.push(withChange(base, name, v));
    }
  }
  for (const t of TOGGLES) {
    for (const v of [0, 1]) {
      plan.push({ name: t.name, value: v });
      rows.push(withChange(base, t.name, v));
    }
  }
  const columns = S.schema.raw_features;
  const csv = [columns.map(csvCell).join(','), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(','))].join('\n');
  const form = new FormData();
  form.append('models', S.model);
  form.append('file', new Blob([csv], { type: 'text/csv' }), 'what-if-sweep.csv');
  const model = S.model;
  try {
    const resp = await api.upload('/predict/batch', form, { quiet: true, timeout: 20000 });
    if (seq !== S.sweepSeq) return;
    const map = new Map();
    resp.rows.forEach((row, i) => {
      const p = plan[i];
      if (!p) return;
      if (!map.has(p.name)) map.set(p.name, []);
      map.get(p.name).push({ value: p.value, pred: row.valid ? row.predictions?.[model] : null });
    });
    S.sweep = { model, map, rows: rows.length, ms: resp._roundTripMs, server_ms: resp.server_ms };
    S.sweepFresh = true;
    S.sweepKeep = null;
  } catch {
    if (seq !== S.sweepSeq) return;
    S.sweep = null;
  }
  paintBands();
}

// After an edit the colours of the other sliders are out of date until the next sweep.
// The slider being dragged keeps its colours: they were computed along that very slider.
function markSweepStale(keep) {
  if (!S.sweep) return;
  if (S.sweepFresh) S.sweepKeep = keep;
  else if (S.sweepKeep !== keep) S.sweepKeep = null;
  S.sweepFresh = false;
  for (const [name, w] of el.wi) w.row.classList.toggle('stale', name !== S.sweepKeep);
  for (const [, b] of el.chips) b.classList.add('stale');
}

function bandSvg(def, points) {
  const svg = s('svg.wi-band', { viewBox: '0 0 100 8', preserveAspectRatio: 'none', 'shape-rendering': 'crispEdges', 'aria-hidden': 'true' });
  const pts = (points || []).filter((p) => p.value >= def.min - 1e-9 && p.value <= def.max + 1e-9).sort((a, b) => a.value - b.value);
  if (!def.enabled || !pts.length) {
    append(svg, s('rect', { x: 0, y: 0, width: 100, height: 8, fill: HEX.paper3 }));
    return svg;
  }
  const span = def.max - def.min || 1;
  pts.forEach((p, i) => {
    const a = i === 0 ? def.min : (pts[i - 1].value + p.value) / 2;
    const b = i === pts.length - 1 ? def.max : (p.value + pts[i + 1].value) / 2;
    const x0 = ((a - def.min) / span) * 100;
    const x1 = ((b - def.min) / span) * 100;
    const fill = p.pred ? mix(classColor(p.pred.prediction), HEX.card, p.pred.low_confidence ? 0.6 : 0.12) : HEX.paper3;
    append(svg, s('rect', { x: x0, y: 0, width: Math.max(0.05, x1 - x0) + (i === pts.length - 1 ? 0 : 0.6), height: 8, fill }));
  });
  return svg;
}

function paintBands() {
  for (const [name, w] of el.wi) {
    if (!w.def) continue;
    mount(w.bandWrap, bandSvg(w.def, S.sweep?.model === S.model ? S.sweep.map.get(name) : null));
    w.row.classList.toggle('stale', !!S.sweep && !S.sweepFresh && name !== S.sweepKeep);
  }
  for (const [name, b] of el.chips) {
    b.classList.toggle('stale', !!S.sweep && !S.sweepFresh);
    const alt = sweepPoint(name, toNumber(S.record[name]) === 1 ? 0 : 1);
    const here = sweepPoint(name, toNumber(S.record[name]));
    b.classList.toggle('flips', !!(alt?.pred && here?.pred && alt.pred.prediction !== here.pred.prediction));
    b.style.setProperty('--flip', alt?.pred ? classColor(alt.pred.prediction) : 'transparent');
  }
  if (el.sweepNote) {
    mount(el.sweepNote, S.sweep
      ? `Slider colours: ${fmt.int(S.sweep.rows)} what-if rows through POST /predict/batch (${modelLabel(S.sweep.model)}), ${fmt.ms(S.sweep.ms)} round trip.`
      : 'Slider colours unavailable: the what-if sweep did not run.');
  }
}

function sweepPoint(name, value) {
  const pts = S.sweep?.model === S.model ? S.sweep.map.get(name) : null;
  if (!pts || value === null) return null;
  return pts.find((p) => p.value === value) || null;
}

function bandTip(evt, name, track) {
  const w = el.wi.get(name);
  const def = w?.def;
  const pts = S.sweep?.model === S.model ? S.sweep.map.get(name) : null;
  if (!def?.enabled || !pts?.length) {
    tip.hide();
    return;
  }
  const r = track.getBoundingClientRect();
  const frac = clamp((evt.clientX - r.left - 10) / Math.max(1, r.width - 20), 0, 1);
  const v = def.min + frac * (def.max - def.min);
  const p = pts.reduce((best, q) => (Math.abs(q.value - v) < Math.abs(best.value - v) ? q : best), pts[0]);
  if (!p.pred) {
    tip.hide();
    return;
  }
  tip.show(evt, h('div',
    h('b', valueText(def, p.value)),
    h('div', `${modelLabel(S.sweep.model)} would say `, h('b', p.pred.prediction), ` (${fmt.pct(p.pred.confidence, 0)}${p.pred.low_confidence ? ', unsure' : ''})`)));
}

// ------------------------------------------------------------------ what-if panel
function sliderRow(name, label) {
  const id = `wi-${name.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}`;
  const range = h('input.wi-range', { type: 'range', id });
  const val = h('output.wi-val', { for: id });
  const bandWrap = h('div.wi-bandwrap');
  const track = h('div.wi-track', bandWrap, range);
  const row = h('div.wi-row', { 'data-field': name }, h('div.wi-top', h('label', { for: id }, label), val), track);
  range.addEventListener('input', () => whatIf(name, Number(range.value), false));
  range.addEventListener('change', () => whatIf(name, Number(range.value), true));
  track.addEventListener('pointermove', (e) => bandTip(e, name, track));
  track.addEventListener('pointerleave', () => tip.hide());
  el.wi.set(name, { row, range, val, bandWrap, track, def: null });
  return row;
}

function toggleChip({ name, label }) {
  const b = h('button.wi-chip', { type: 'button', 'aria-pressed': 'false', onclick: () => whatIf(name, toNumber(S.record[name]) === 1 ? 0 : 1, true) },
    h('span.box', icon('check', 12)), label);
  bindTip(b, () => {
    const now = toNumber(S.record[name]);
    const alt = sweepPoint(name, now === 1 ? 0 : 1);
    return h('div', h('b', `${label}: ${now === 1 ? 'yes' : 'no'}`),
      alt?.pred ? h('div', `If switched, ${modelLabel(S.model)} would say `, h('b', alt.pred.prediction), ` (${fmt.pct(alt.pred.confidence, 0)})`) : h('div', 'Click to switch.'));
  });
  el.chips.set(name, b);
  return b;
}

function buildWhatIf() {
  const blocks = SEMS.map((sem) => {
    const f = semFields(sem);
    const note = h('small');
    el.semNotes.set(sem, note);
    return h('div.wi-block',
      h('div.wi-head', h('span', sem === '1st' ? 'Semester 1' : 'Semester 2'), note),
      sliderRow(f.approved, 'Units passed'),
      sliderRow(f.grade, 'Average grade'));
  });
  el.sweepNote = h('div.wi-note.tech');
  el.whatif = h('div.wi',
    h('div.wi-legend',
      h('span', 'Track colour = the answer at that value'),
      h('span.wi-swatches', CLASSES.map((c) => h('span', h('i', { style: { background: classColor(c) } }), c)),
        h('span.muted', 'paler = unsure'))),
    blocks,
    h('div.wi-block',
      h('div.wi-head', h('span', 'Money and age')),
      h('div.wi-chips', TOGGLES.map(toggleChip)),
      sliderRow(AGE, 'Age at enrolment')),
    el.sweepNote);
  return el.whatif;
}

function syncWhatIf() {
  if (!el.whatif) return;
  const defs = sliderDefs(S.record);
  for (const [name, w] of el.wi) {
    const def = defs.get(name);
    const changedRange = !w.def || w.def.min !== def.min || w.def.max !== def.max || w.def.enabled !== def.enabled;
    w.def = def;
    w.range.min = String(def.min);
    w.range.max = String(def.max);
    w.range.step = String(def.step);
    w.range.disabled = !def.enabled;
    if (document.activeElement !== w.range || Number(w.range.value) !== def.value) w.range.value = String(def.value ?? def.min);
    w.val.textContent = valueText(def, def.value);
    w.row.classList.toggle('off', !def.enabled);
    w.row.title = def.enabled ? '' : def.kind === 'grade' ? 'No unit passed, so there is no average grade. Raise "Units passed" first.' : 'No units enrolled in this semester (change it under All 36 fields).';
    if (changedRange) mount(w.bandWrap, bandSvg(def, null));
  }
  for (const sem of SEMS) {
    const enrolled = Math.round(toNumber(S.record[semFields(sem).enrolled]) ?? 0);
    el.semNotes.get(sem).textContent = `${enrolled} unit${enrolled === 1 ? '' : 's'} enrolled`;
  }
  for (const [name, b] of el.chips) b.setAttribute('aria-pressed', String(toNumber(S.record[name]) === 1));
}

// ------------------------------------------------------------------ full form
function controlFor(field) {
  const name = field.name;
  if (field.kind === 'binary') {
    const seg = segmented(field.options.map((o) => ({ value: o.code, label: o.label })), toNumber(S.record[name]), (v) => setValue(name, v, { immediate: true }), { size: 'sm', label: field.label });
    return { node: seg, set: (v) => seg.set(toNumber(v)) };
  }
  if (field.kind === 'nominal') {
    const custom = h('input.input.num', { type: 'text', inputmode: 'numeric', placeholder: 'any code', 'aria-label': `${field.label} custom code`, style: { display: 'none' } });
    const options = field.options.map((o) => ({ value: o.code, label: `${o.label}${o.rare ? ' (rare)' : ''}` }));
    const select = selectCtl([...options, { value: '__custom', label: 'Other code…' }], '', null, { 'aria-label': field.label });
    select.addEventListener('change', () => {
      if (select.value === '__custom') {
        custom.style.display = '';
        custom.value = '';
        custom.focus();
        return;
      }
      custom.style.display = 'none';
      setValue(name, Number(select.value), { immediate: true });
    });
    custom.addEventListener('input', () => setValue(name, custom.value));
    const set = (v) => {
      const n = toNumber(v);
      select.querySelector('option[data-temp]')?.remove();
      if (v === undefined || v === '') {
        select.value = '';
        custom.style.display = 'none';
        return;
      }
      if (n !== null && field.options.some((o) => o.code === n)) {
        select.value = String(n);
        custom.style.display = 'none';
      } else if (document.activeElement !== custom) {
        const opt = h('option', { value: String(v), 'data-temp': '1' }, `Code ${v} (not in training data)`);
        select.insertBefore(opt, select.lastElementChild);
        select.value = String(v);
      }
    };
    return { node: h('div.nominal', select, custom), set, input: select };
  }
  const step = STEP[field.kind] || 1;
  const input = h('input.input', { type: 'text', inputmode: field.integer ? 'numeric' : 'decimal', 'aria-label': field.label, autocomplete: 'off', spellcheck: 'false' });
  input.addEventListener('input', () => setValue(name, input.value));
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      bump(e.key === 'ArrowUp' ? step : -step);
    }
  });
  function bump(delta) {
    const current = toNumber(S.record[name]) ?? field.training?.median ?? 0;
    const next = Math.round((current + delta) * 100) / 100;
    input.value = String(next);
    setValue(name, next, { immediate: false });
  }
  const minus = h('button', { type: 'button', 'aria-label': `Decrease ${field.label}`, onclick: () => bump(-step) }, '−');
  const plus = h('button', { type: 'button', 'aria-label': `Increase ${field.label}`, onclick: () => bump(step) }, '+');
  const set = (v) => {
    if (document.activeElement === input && toNumber(input.value) === toNumber(v)) return;
    input.value = v === undefined ? '' : String(v);
  };
  return { node: h('div.stepper', minus, input, plus), set, input };
}

function fieldRow(field) {
  const control = controlFor(field);
  const spark = h('div.spark-holder');
  const msg = h('div.msg-holder');
  const unit = field.unit ? ` · ${field.unit}` : '';
  const row = h('div.fld', { 'data-field': field.name },
    h('div.fld-name',
      h('label', { title: field.help || null }, fieldLabel(S.schema, field.name)),
      h('span.help.tech', field.help, unit)),
    h('div.fld-ctl', control.node, field.histogram && spark),
    msg);
  const entry = { row, field, control, spark, msg };
  el.rows.set(field.name, entry);
  if (field.histogram) {
    bindTip(spark, () => {
      const t = field.training;
      const v = S.record[field.name];
      return h('div', h('b', 'How common this value is'),
        h('div', `Training students: ${fmt.value(t.min)} to ${fmt.value(t.max)}, typical ${fmt.value(t.median)}`),
        h('div', `This student: ${v === undefined || v === '' ? 'missing' : fmt.value(v)}`));
    });
  }
  return row;
}

function syncControl(name) {
  const entry = el.rows.get(name);
  if (!entry) return;
  entry.control.set(S.record[name]);
  refreshFieldState(name);
}

function refreshFieldState(name) {
  const entry = el.rows.get(name);
  if (!entry) return;
  const { field, spark, msg, row } = entry;
  const v = S.record[name];
  const state = valueState(field, v);
  if (field.histogram) mount(spark, sparkHistogram({ histogram: field.histogram, value: toNumber(v), training: field.training, state }));
  const input = entry.control.input;
  const serverErrors = S.issuesByField.get(name) || [];
  const serverWarnings = S.warningsByField.get(name) || [];
  if (input) {
    input.classList.toggle('bad', serverErrors.length > 0);
    input.classList.toggle('warn', !serverErrors.length && serverWarnings.length > 0);
  }
  row.classList.toggle('has-error', serverErrors.length > 0);
  mount(msg,
    serverErrors.map((i) => h('div.msg.bad', i.message)),
    serverWarnings.filter((w) => w.code !== 'rare_category' || isDetail()).map((w) => h(`div.msg.${w.code === 'rare_category' ? 'info' : 'warn'}`, w.message)));
}

function selectGroup(short) {
  S.group = short;
  el.groupButtons.forEach((b, key) => b.setAttribute('aria-pressed', String(key === short)));
  el.groupPanes.forEach((pane, key) => { pane.hidden = key !== short; });
}

function showPanel(id) {
  S.panel = id;
  el.panelTabs?.set(id);
  if (el.whatif) el.whatif.hidden = id !== 'whatif';
  if (el.allFields) el.allFields.hidden = id !== 'all';
}

function updateGroupDots() {
  let anyBad = false;
  for (const group of S.schema.groups) {
    const names = group.fields.map((f) => f.name);
    const bad = names.some((n) => S.issuesByField.has(n));
    const warn = names.some((n) => (S.warningsByField.get(n) || []).some((w) => w.code !== 'rare_category'));
    anyBad = anyBad || bad;
    const dot = el.groupButtons.get(group.short)?.querySelector('.gdot');
    if (dot) dot.className = `gdot${bad ? ' bad' : warn ? ' warn' : ''}`;
  }
  el.panelTabs?.mark('all', anyBad ? 'bad' : null);
}

function flash(node) {
  node.classList.remove('flash');
  void node.offsetWidth;
  node.classList.add('flash');
  node.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function focusField(name) {
  const w = el.wi.get(name);
  if (w?.def?.enabled) {
    showPanel('whatif');
    flash(w.row);
    w.range.focus({ preventScroll: true });
    return;
  }
  const chip = el.chips.get(name);
  if (chip) {
    showPanel('whatif');
    flash(chip);
    chip.focus({ preventScroll: true });
    return;
  }
  const entry = el.rows.get(name);
  if (!entry) return;
  showPanel('all');
  selectGroup(entry.field.short);
  flash(entry.row);
  entry.control.input?.focus({ preventScroll: true });
}

function macroPicker() {
  const contexts = S.schema.macro_contexts || [];
  const select = selectCtl([
    { value: '', label: 'Pick a year…' },
    ...contexts.map((c, i) => ({ value: String(i), label: `Unemployment ${c['Unemployment rate']}% · inflation ${c['Inflation rate']}% · GDP ${c.GDP}` })),
  ], '', (v) => {
    if (v === '') return;
    const c = contexts[Number(v)];
    for (const key of ['Unemployment rate', 'Inflation rate', 'GDP']) {
      S.record[key] = c[key];
      syncControl(key);
    }
    select.value = '';
    setValue('GDP', c.GDP, { immediate: true });
  }, { 'aria-label': 'Economic context' });
  return h('div.macro-pick', h('span.field-label', 'Economy in the enrolment year'), select,
    h('div.small.muted.tech', 'The dataset has only 10 combinations of these three indicators, one per cohort year.'));
}

// ------------------------------------------------------------------ paste drawer
function parseRaw(text) {
  const t = text.trim();
  if (!t) throw new Error('Paste a JSON object or a CSV row first.');
  const names = S.schema.raw_features;
  const canonical = new Map(names.map((n) => [n.toLowerCase(), n]));
  canonical.set('nationality', 'Nacionality');
  const typed = (v) => {
    if (typeof v !== 'string') return v;
    const n = toNumber(v);
    return n === null ? v.trim() : n;
  };
  let obj;
  if (t.startsWith('{') || t.startsWith('[')) {
    try {
      obj = JSON.parse(t);
    } catch (err) {
      throw new Error(`That is not valid JSON (${err.message}).`);
    }
    if (Array.isArray(obj)) obj = obj[0];
    if (obj && typeof obj === 'object' && obj.record && typeof obj.record === 'object') obj = obj.record;
    if (!obj || typeof obj !== 'object') throw new Error('The JSON must be an object of field: value pairs.');
  } else {
    const lines = t.split(/\r?\n/).filter((l) => l.trim());
    const count = (line, sep) => line.split(sep).length;
    const sep = [';', '\t', ','].sort((a, b) => count(lines[0], b) - count(lines[0], a))[0];
    const split = (line) => line.split(sep).map((c) => c.trim().replace(/^"(.*)"$/, '$1'));
    obj = {};
    if (lines.length >= 2) {
      const header = split(lines[0]);
      const values = split(lines[1]);
      header.forEach((name, i) => { obj[name] = values[i] ?? ''; });
    } else {
      const values = split(lines[0]);
      if (values.length < names.length) {
        throw new Error(`A row without a header needs all ${names.length} values in UCI column order; this one has ${values.length}.`);
      }
      names.forEach((name, i) => { obj[name] = values[i]; });
    }
  }
  const record = {};
  const ignored = [];
  for (const [key, value] of Object.entries(obj)) {
    const name = canonical.get(String(key).trim().toLowerCase());
    if (name) record[name] = typed(value);
    else if (String(key).toLowerCase() !== 'target') ignored.push(key);
  }
  return { record, ignored };
}

function pasteDrawer() {
  const area = h('textarea.textarea', { rows: 5, placeholder: 'Paste a JSON object, a CSV header plus one row, or one row of 36 values in UCI order.', spellcheck: 'false' });
  const feedback = h('div');
  const load = () => {
    mount(feedback);
    try {
      const { record, ignored } = parseRaw(area.value);
      const missing = S.schema.raw_features.filter((n) => !(n in record));
      loadRecord(record, { id: 'pasted', title: 'Pasted record' }, { run: false });
      run({ reason: 'paste' });
      refreshSweep();
      const notes = [];
      if (missing.length) notes.push(`${missing.length} field${missing.length > 1 ? 's are' : ' is'} missing; the server will say which.`);
      if (ignored.length) notes.push(`Ignored unknown column${ignored.length > 1 ? 's' : ''}: ${ignored.slice(0, 4).join(', ')}${ignored.length > 4 ? '…' : ''}.`);
      mount(feedback, alertBox({ kind: missing.length ? 'warn' : 'ok', title: 'Record loaded', message: notes.join(' ') || 'All 36 fields found.' }));
    } catch (err) {
      mount(feedback, alertBox({ kind: 'error', title: 'Could not read the pasted text', message: err.message }));
    }
  };
  el.pasteArea = area;
  return h('div.paste-drawer', { hidden: true },
    h('div.row', h('b.small', 'Paste raw input'), h('span.spacer'),
      h('button.btn.btn-sm', { type: 'button', onclick: () => { area.value = JSON.stringify(cleanRecord(), null, 1); } }, 'Fill with current'),
      h('button.btn.btn-sm.btn-primary', { type: 'button', onclick: load }, 'Load & predict')),
    area, feedback);
}

// ------------------------------------------------------------------ left column
function updateSourceLine() {
  if (!el.source) return;
  const src = S.source;
  if (!src) {
    mount(el.source, h('span.muted', 'Custom record'));
    return;
  }
  const parts = [];
  if (S.edited) parts.push(h('span.edited', 'Edited'), h('span.muted', `from ${EXAMPLE_LABELS[src.id] || src.title}`));
  else {
    parts.push(h('span', EXAMPLE_LABELS[src.id] || src.title));
    if (src.actual) parts.push(h('span.muted', '· real outcome'), classBadge(src.actual));
    if (src.row != null) parts.push(h('span.muted.mono.tech', `test row ${src.row}`));
  }
  mount(el.source, parts);
}

function markPresets() {
  el.presets?.querySelectorAll('[data-id]').forEach((b) => b.setAttribute('aria-pressed', String(!S.edited && S.source?.id === b.dataset.id)));
}

function buildExamples() {
  const students = S.samples.students;
  const main = students.filter((st) => !/^failure-/.test(st.id));
  const errors = students.filter((st) => /^failure-/.test(st.id));
  const chip = (sample, label) => {
    const b = h('button.ex', { type: 'button', 'data-id': sample.id, 'aria-pressed': 'false', onclick: () => loadRecord(sample.record, sourceFromSample(sample)) },
      h('i.dot', { style: { background: classColor(sample.actual) } }), label);
    bindTip(b, () => h('div', h('b', sample.title), h('div', sample.story), h('div', 'Real outcome: ', h('b', sample.actual))));
    return b;
  };
  el.presets = h('div.examples',
    h('div.ex-row', h('span.ex-label', 'Examples'), main.map((st) => chip(st, EXAMPLE_LABELS[st.id] || st.title))),
    errors.length > 0 && h('div.ex-row', h('span.ex-label', 'Model mistakes'), errors.map((st, i) => chip(st, String(i + 1)))));
  return el.presets;
}

async function randomTestStudent() {
  try {
    const b = await needBenchmarks();
    const i = Math.floor(Math.random() * b.test_set.rows.length);
    const record = Object.fromEntries(b.test_set.fields.map((f, j) => [f, b.test_set.records[i][j]]));
    loadRecord(record, { id: `test-${b.test_set.rows[i]}`, title: 'Random test student', actual: b.test_set.actual[i], row: b.test_set.rows[i] });
  } catch (err) {
    toast(err.message, 'error');
  }
}

function needBenchmarks() {
  if (S.benchmarks) return Promise.resolve(S.benchmarks);
  return store.need('benchmarks').then((b) => { S.benchmarks = b; return b; });
}

function buildLeft() {
  el.source = h('div.source-line');
  const drawer = pasteDrawer();
  const groupGrid = h('div.group-grid', S.schema.groups.map((g) => {
    const b = h('button.group-btn', { type: 'button', 'aria-pressed': 'false', title: g.group, onclick: () => selectGroup(g.short) },
      h('span', GROUP_TITLES[g.short] || g.short), h('span.gcount', g.fields.length), h('span.gdot'));
    el.groupButtons.set(g.short, b);
    return b;
  }));
  const panes = S.schema.groups.map((g) => {
    const pane = h('div.group-pane', { hidden: true },
      g.short === 'Macro-econ.' && macroPicker(),
      h('div.fields', g.fields.map(fieldRow)));
    el.groupPanes.set(g.short, pane);
    return pane;
  });
  el.allFields = h('div.all-fields', { hidden: true }, groupGrid, h('div.group-panes', panes));
  el.panelTabs = tabs([{ id: 'whatif', label: 'What if?' }, { id: 'all', label: 'All 36 fields' }], S.panel, showPanel);
  return h('section.panel.record-panel',
    h('header.panel-head.record-head',
      h('div.record-title', h('h3.panel-title', 'Student'),
        h('div.row.record-tools',
          h('button.btn.btn-quiet.btn-sm', { type: 'button', title: 'Load a random student from the test set', 'aria-label': 'Random test student', onclick: randomTestStudent }, icon('dice', 16), 'Random'),
          h('button.btn.btn-quiet.btn-sm', { type: 'button', title: 'Paste a CSV row or JSON', 'aria-label': 'Paste raw input', onclick: () => { drawer.hidden = !drawer.hidden; if (!drawer.hidden) el.pasteArea.focus(); } }, icon('edit', 16), 'Paste'),
          h('button.btn.btn-quiet.btn-sm', { type: 'button', title: 'Copy this record as JSON', 'aria-label': 'Copy record as JSON', onclick: async () => { if (await copyText(JSON.stringify(cleanRecord(), null, 2))) toast('Record copied as JSON.', 'ok'); } }, icon('copy', 16)))),
      el.source),
    buildExamples(),
    drawer,
    h('div.record-tabs', el.panelTabs),
    h('div.panel-body', buildWhatIf(), el.allFields),
    h('footer.panel-foot.tech', icon('info', 15), h('span', 'Values exactly as in the UCI CSV. The small bars under a field show how common each value was among training students; the line is this student.')));
}

// ------------------------------------------------------------------ right column
function modelBar() {
  const options = S.models.map((m) => ({ value: m.key, label: `${m.name}${m.role === 'proposed' ? ' (ours)' : ''}` }));
  el.modelSelect = selectCtl(options, S.model, (v) => {
    S.model = v;
    if (S.against === v) S.against = 'none';
    rebuildAgainst();
    savePrefs();
    run({ reason: 'switch' });
    refreshSweep();
  }, { id: 'model-select' });
  el.againstHolder = h('div.mb-field');
  el.busy = h('span.busy', h('span.spinner'), 'Updating');
  el.runButton = h('button.btn.btn-primary', { type: 'button', onclick: () => run({ reason: 'manual' }), title: 'Predict now (Ctrl + Enter)' }, icon('play', 14), 'Predict');
  rebuildAgainst();
  return h('section.panel.model-panel',
    el.busy,
    h('div.model-bar',
      h('div.mb-field', h('label.field-label', { for: 'model-select' }, 'Model'), el.modelSelect),
      el.againstHolder,
      h('div.run-group',
        switchCtl('Live', S.live, (on) => { S.live = on; savePrefs(); if (on) { run({ reason: 'live' }); refreshSweep(); } }, { title: 'Update the prediction on every change (L)' }),
        el.runButton)));
}

function rebuildAgainst() {
  const options = [{ value: 'none', label: 'Nothing' }, ...S.models.filter((m) => m.key !== S.model).map((m) => ({ value: m.key, label: `${m.name}${m.role === 'proposed' ? ' (ours)' : ''}` }))];
  el.againstSelect = selectCtl(options, S.against, (v) => { S.against = v; savePrefs(); run({ reason: 'switch' }); }, { id: 'against-select' });
  mount(el.againstHolder, h('label.field-label', { for: 'against-select' }, 'Compare with'), el.againstSelect);
}

function probBars(res, thr) {
  return h('div.probs', CLASSES.map((c) => {
    const p = res.probabilities[c];
    const top = c === res.prediction;
    return h(`div.prob${top ? '.top' : ''}`,
      h(`span.name${top ? `.c-${c}` : ''}`, c),
      h('span.bar', h('i', { style: { width: `${(p * 100).toFixed(1)}%`, background: top ? classColor(c) : HEX.rule2 } }),
        h('span.thr.tech', { style: { left: `${thr * 100}%` }, title: `Below ${fmt.pct(thr, 0)} the answer counts as unsure` })),
      h('span.val', fmt.pct(p, 1)));
  }));
}

function resultCard(res, input) {
  const info = S.info[res.model] || {};
  const ours = res.role === 'proposed';
  const actual = !S.edited ? S.source?.actual : null;
  const correct = actual ? actual === res.prediction : null;
  const u = res.uncertainty || {};
  const thr = u.threshold ?? 0.6;
  const low = !!u.low_confidence;
  const previous = S.prevPred.get(res.model);
  const flipped = previous && previous !== res.prediction;
  S.prevPred.set(res.model, res.prediction);
  const b = res.latency_breakdown_ms || {};
  const shapMs = res.explanation?.explanation_ms;
  const parts = [
    { label: 'validation', v: b.validation ?? input?.validation_ms ?? 0, color: HEX.rule2 },
    { label: 'preprocessing', v: b.preprocessing ?? input?.preprocessing_ms ?? 0, color: HEX.ink4 },
    { label: 'forward pass', v: b.model_forward ?? 0, color: ours ? HEX.accent : HEX[res.model] || HEX.ink3 },
  ];
  const total = parts.reduce((a, p) => a + p.v, 0) || 1;
  const lat = h('div.lat', parts.map((p) => h('i', { style: { width: `${(p.v / total) * 100}%`, background: p.color } })));
  bindTip(lat, () => h('div', h('b', 'Where the time went'), parts.map((p) => h('div.mono', `${p.label}: ${fmt.ms(p.v)}`))));
  const second = u.second_choice;
  return h(`article.vcard${ours ? '.ours' : ''}${low ? '.low' : ''}`, { 'data-model': res.model },
    h('header.vc-head',
      h('span.vc-name', res.model_name),
      h(`span.vc-role${ours ? '.ours' : ''}`, ours ? 'ours' : 'baseline'),
      h('span.spacer'),
      h('span.vc-lat', { title: 'Time the server needed for this prediction' }, icon('bolt', 12), fmt.ms(res.latency_ms))),
    h('div.vc-main',
      h(`div.vc-class.c-${res.prediction}${flipped ? '.flip' : ''}`, res.prediction),
      h('div.vc-conf', h('b', fmt.pct(res.confidence, 0)), ' sure')),
    probBars(res, thr),
    h('div.vc-foot',
      h(`span.vc-status${low ? '.low' : ''}`, { title: low ? `No class reaches ${fmt.pct(thr, 0)}, the threshold tuned on the validation split, so a person should review this student.` : `The top class is above the ${fmt.pct(thr, 0)} threshold tuned on the validation split.` },
        icon(low ? 'alert' : 'ok', 15), low ? 'Unsure: refer to an advisor' : 'Confident'),
      correct != null && h(`span.vc-truth.${correct ? 'ok' : 'bad'}`, icon(correct ? 'check' : 'x', 14), correct ? 'Matches the real outcome' : `Real outcome: ${actual}`)),
    h('div.vc-tech.tech',
      h('div', `${info.lab || ''} · ${fmt.int(info.params)} parameters`),
      h('div', `Runner-up ${second || '—'}, margin ${fmt.num(u.margin, 2)} · threshold ${thr.toFixed(2)}`),
      h('div', `forward ${fmt.ms(b.model_forward)}`, shapMs != null ? ` · SHAP ${fmt.ms(shapMs)}${res.explanation?.cached ? ' (cached)' : ''}` : ''),
      lat));
}

function agreement(out) {
  const [a, b] = out.results;
  const agree = a.prediction === b.prediction;
  return h(`div.agree${agree ? '.yes' : '.no'}`,
    icon(agree ? 'link' : 'alert', 15),
    agree ? h('span', 'Same student, both models say ', h('b', a.prediction)) : h('span', 'Same student, ', h('b', 'different answers')),
    h('span.spacer'),
    h('span.tech.fp', { title: 'Hash of the encoded tensor that both models received' }, 'input ', h('code', out.input.fingerprint)));
}

function renderResults() {
  const out = S.out;
  mount(el.notice);
  if (S.error) {
    append(el.notice, errorAlert(S.error));
    if (out) append(el.notice, h('div.stale-note', icon('clock', 14), 'Showing the last valid prediction until the highlighted fields are fixed.'));
  } else if (out?.input?.warnings?.length) {
    const warnings = out.input.warnings.filter((w) => w.code !== 'rare_category');
    if (warnings.length) {
      append(el.notice, alertBox({
        kind: 'warn',
        title: `Predicted, with ${fmt.plural(warnings.length, 'warning')}`,
        message: 'The record is valid but unusual. Read the answer with care.',
        issues: warnings,
      }));
    }
  }
  if (!out) {
    mount(el.results, S.error ? emptyState('alert', 'No prediction yet', 'Fix the input to get the first prediction.') : skeleton(150));
    return;
  }
  const cards = out.results.map((r) => resultCard(r, out.input));
  mount(el.results,
    out.results.length > 1 && agreement(out),
    h(`div.vcards${cards.length > 1 ? '.two' : ''}`, cards));
  el.results.classList.toggle('stale', !!S.error);
}

// ------------------------------------------------------------------ explanation
function explainResult() {
  const src = S.explained || S.out;
  return src?.results.find((r) => r.model === S.explainKey) || src?.results[0];
}

function shapPane(res) {
  const ex = res.explanation;
  if (!ex) return emptyState('info', 'No explanation', 'This response carried no SHAP values.');
  const detail = isDetail();
  const cls = S.shapClass && ex.per_class[S.shapClass] ? S.shapClass : res.prediction;
  const pc = ex.per_class[cls];
  const contributions = Object.entries(pc.contributions).map(([feature, value]) => ({ feature, value }));
  contributions.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const shown = detail && S.showAll ? contributions : contributions.slice(0, detail ? 12 : 8);
  const sum = contributions.reduce((a, c) => a + c.value, 0);
  const record = S.explained?.input?.record || cleanRecord();
  const items = shown.map(({ feature, value }) => {
    const field = S.fields.get(feature);
    const raw = record[feature];
    const valueLabel = field?.options?.find((o) => o.code === toNumber(raw))?.label;
    return {
      key: feature,
      label: fieldLabel(S.schema, feature),
      sub: valueLabel ? (valueLabel.length > 18 ? `${valueLabel.slice(0, 17)}…` : valueLabel) : fmt.value(raw),
      value,
      color: value >= 0 ? classColor(cls) : NEGATIVE,
      onClick: () => focusField(feature),
      tip: () => h('div', h('b', fieldLabel(S.schema, feature)), h('div', `Value: ${fmt.value(raw)}${valueLabel ? ` (${valueLabel})` : ''}`),
        h('div', `${value >= 0 ? 'Raises' : 'Lowers'} the chance of ${cls} by ${fmt.pct(Math.abs(value), 1)}`), h('div.small', 'Click to change this value.')),
    };
  });
  const classPick = segmented(CLASSES.map((c) => ({ value: c, label: c })), cls, (v) => { S.shapClass = v; renderExplanation(); }, { size: 'sm', label: 'Class to explain' });
  return h('div',
    h('div.row.explain-head',
      h('span.small.muted', 'Reasons for'), classPick,
      h('span.spacer'),
      h('span.tech', switchCtl('All 36 fields', S.showAll, (on) => { S.showAll = on; renderExplanation(); }))),
    h('div.equation.tech',
      h('span', `P(${cls})`), h('span.eq', '='),
      h('span', h('small', 'base '), fmt.num(pc.base_value, 3)),
      h('span.eq', '+'),
      h('span', h('small', 'Σφ '), fmt.signed(sum, 3)),
      h('span.eq', '='),
      h('b', fmt.num(pc.base_value + sum, 3)),
      h('span.muted.small', `model output ${fmt.num(pc.probability, 3)}${Math.abs(pc.residual ?? 0) >= 0.0005 ? ` · path residual ${fmt.signed(pc.residual, 3)}` : ' · adds up exactly'}`)),
    hBars({ items, width: 500, labelWidth: 240, valueWidth: 58, rowHeight: 23, diverging: true, format: (v) => fmt.signed(v, 3), tickFormat: (v) => fmt.signed(v, 2) }),
    h('div.legend.shap-legend',
      h('span', h('i', { style: { background: classColor(cls) } }), `pushes towards ${cls}`),
      h('span', h('i', { style: { background: NEGATIVE } }), `pushes away from ${cls}`)),
    h('p.caption.simple-only', 'Longer bar = bigger effect on this student. Click a bar to change that value.'),
    h('div.tech', caption(1, `${ex.method}. Base value = average P(${cls}) over ${ex.background_rows || 200} training rows; the bars add up to the gap between that base and this student. Click a bar to jump to the field.`, `${res.model_name} · POST ${S.call?.path || '/predict'} · ${fmt.ms(ex.explanation_ms)}`)));
}

function attentionPane(res) {
  const ex = res?.explanation;
  if (!ex?.attention_maps) {
    return emptyState('layers', 'Only SG-FusionNet has attention', 'Choose SG-FusionNet as the model or the comparison to see what it focused on.');
  }
  const groups = [...ex.groups].sort((a, b) => b.relevance - a.relevance);
  const rel = hBars({
    items: groups.map((g) => ({
      key: g.short, label: g.group, value: g.relevance, color: mix(HEX.accent, HEX.card, 0.22),
      tip: () => h('div', h('b', g.group), h('div', g.fields.map((f) => fieldLabel(S.schema, f)).join(', '))),
    })),
    width: 420, labelWidth: 170, valueWidth: 54, rowHeight: 24, format: (v) => fmt.pct(v, 1), tickFormat: (v) => fmt.pct(v, 0),
  });
  const g = ex.attention_branch_gate_mean ?? 0;
  const gateSplit = h('div.gate-split',
    h('span', { style: { width: `${g * 100}%`, background: HEX.accent } }, `Attention ${fmt.pct(g, 0)}`),
    h('span', { style: { width: `${(1 - g) * 100}%`, background: DENSE } }, `Dense ${fmt.pct(1 - g, 0)}`));
  if (!isDetail()) {
    return h('div.attn-simple',
      h('div',
        h('div.small.muted', { style: { marginBottom: '6px' } }, 'Which groups of fields the model looked at most'),
        rel),
      h('div.gate-block',
        h('div.row', h('b', 'How the two branches were mixed for this student')),
        gateSplit));
  }

  const tokens = ex.attention_tokens;
  const layers = ex.attention_maps;
  const layerIdx = Math.min(S.layer, layers.length) - 1;
  const heads = layers[layerIdx];
  const matrix = S.head === 'mean'
    ? heads[0].map((row, i) => row.map((_, j) => heads.reduce((a, hd) => a + hd[i][j], 0) / heads.length))
    : heads[Number(S.head)];
  const abbrev = tokens.map((t) => (t === 'CLS' ? 'CLS' : t.replace('Macro-econ.', 'Macro').replace('Prior edu.', 'Prior').replace('Demographic', 'Demo').replace('Enrollment', 'Enrol').replace('Financial', 'Fin.')));
  const map = heatmap({
    rows: tokens, cols: abbrev, values: matrix, cell: 38, labelWidth: 86, top: 26, domain: [0, Math.max(...matrix.flat())],
    format: (v) => (v * 100).toFixed(0), showValues: true, low: HEX.card, high: HEX.accent,
    highlight: (i) => i === 0,
    tip: (i, j, v) => h('div', h('b', `${tokens[i]} → ${tokens[j]}`), h('div.mono', `attention ${fmt.pct(v, 1)}`), h('div.small', i === 0 ? 'The CLS row is what the classifier token reads.' : 'Row = query token, column = key token.')),
  });
  const layerPick = segmented(layers.map((_, i) => ({ value: i + 1, label: `Layer ${i + 1}` })), S.layer, (v) => { S.layer = v; renderExplanation(); }, { size: 'sm' });
  const headPick = segmented([{ value: 'mean', label: 'Mean' }, ...heads.map((_, i) => ({ value: String(i), label: `H${i + 1}` }))], S.head, (v) => { S.head = v; renderExplanation(); }, { size: 'sm' });
  const gate = ex.gate_values || [];
  const strip = s('svg', { viewBox: `0 0 ${gate.length * 12} 18`, class: 'gate-strip', preserveAspectRatio: 'none' },
    gate.map((v, i) => s('rect', { x: i * 12 + 0.5, y: 0, width: 11, height: 18, rx: 1.5, fill: mix(DENSE, HEX.accent, v) })));
  bindTip(strip, () => h('div', h('b', `${gate.length} gate values`), h('div', 'Each square is one fused dimension: dark = mostly attention branch, light = mostly residual dense branch.')));
  return h('div',
    h('div.attn-grid',
      h('div',
        h('div.small.muted', { style: { marginBottom: '6px' } }, 'Attention rollout: how much the CLS token draws on each feature group'),
        rel,
        caption(2, 'Rollout multiplies the head-averaged attention of both layers (with residual identity), then reads the CLS row.', 'POST /predict · explanation.groups[].relevance')),
      h('div',
        h('div.row', { style: { marginBottom: '6px' } }, layerPick, headPick),
        map,
        caption(3, 'Self-attention weights for this student, in percent.', 'POST /predict · explanation.attention_maps'))),
    h('div.gate-block',
      h('div.row', h('b', 'Fusion gate'), h('span.muted.small', 'h = g ⊙ h_attention + (1 − g) ⊙ h_dense')),
      gateSplit,
      strip,
      caption(4, `The learned sigmoid gate mixes the attention branch with the residual dense branch for each of the ${gate.length} fused dimensions.`, 'POST /predict · explanation.gate_values')));
}

function positionPane(holder) {
  const res = (S.out || S.explained).results;
  mount(holder, skeleton(360));
  needBenchmarks().then((b) => {
    const key = res[0].model;
    const probs = b.test_set.probabilities[key];
    const background = probs.map((p, i) => ({ p, color: classColor(b.test_set.actual[i]), data: i }));
    const markers = res.map((r) => ({
      p: CLASSES.map((c) => r.probabilities[c]),
      color: r.role === 'proposed' ? HEX.accent : HEX[r.model] || HEX.ink2,
      label: r.model_name,
      tip: h('div', h('b', `This student · ${r.model_name}`), h('div.mono', CLASSES.map((c) => `${c[0]} ${fmt.num(r.probabilities[c], 3)}`).join('  '))),
    }));
    const chart = ternary({
      width: 480, background, markers, threshold: res[0].uncertainty?.threshold ?? 0.6,
      pointTip: (i) => h('div', h('b', `Test student · row ${b.test_set.rows[i]}`),
        h('div', 'Real outcome ', h('b', b.test_set.actual[i])),
        h('div.mono', CLASSES.map((c, j) => `${c[0]} ${probs[i][j].toFixed(3)}`).join('  ')),
        h('div.small', 'Click to load this student.')),
      onPoint: (i) => {
        const record = Object.fromEntries(b.test_set.fields.map((f, j) => [f, b.test_set.records[i][j]]));
        loadRecord(record, { id: `test-${b.test_set.rows[i]}`, title: 'Test student', actual: b.test_set.actual[i], row: b.test_set.rows[i] });
      },
    });
    const counts = CLASSES.map((c) => b.test_set.actual.filter((a) => a === c).length);
    mount(holder, h('div.position-grid',
      h('div', chart),
      h('div.position-notes',
        h('p', 'Each dot is one of the ', h('b', `${b.test_rows} test students`), `, placed by ${res[0].model_name}'s answer and coloured by what really happened.`),
        h('div.legend', { style: { flexDirection: 'column', gap: '6px' } }, CLASSES.map((c, i) => h('span', h('i', { style: { background: classColor(c), borderRadius: '50%' } }), `${c} (${counts[i]})`))),
        h('p', h('b', 'Large markers: '), 'this student under each chosen model.'),
        h('p.tech', h('b', 'Hatched hexagon: '), 'no class reaches 0.60, so a student landing here gets the low-confidence flag. ', h('b', 'Dotted lines: '), 'decision boundaries where two classes tie.'),
        h('p.small.muted', 'Click any dot to load that student.'))));
  }).catch((err) => mount(holder, errorAlert(err)));
}

function apiPane() {
  const call = S.call;
  if (!call) return emptyState('terminal', 'No request yet', '');
  const curl = `curl -X POST http://127.0.0.1:8000${call.path} -H "Content-Type: application/json" -d '${JSON.stringify(call.body)}'`;
  return h('div.api-pane',
    h('div.row',
      h('span.code-ref', `POST ${call.path}`),
      h(`span.tag.${call.status === 200 ? 'ok' : 'bad'}`, `HTTP ${call.status || 'no answer'}`),
      h('span.small.muted', `round trip ${fmt.ms(call.ms)}${call.response?.server_ms != null ? ` · server ${fmt.ms(call.response.server_ms)}` : ''}`),
      h('span.spacer'),
      h('button.btn.btn-sm', { type: 'button', onclick: async () => { if (await copyText(curl)) toast('curl command copied.', 'ok'); } }, icon('copy', 15), 'Copy as curl')),
    h('div.grid-2', { style: { marginTop: '10px' } },
      h('div', h('div.micro', 'Request body'), jsonView(call.body, { maxHeight: 380 })),
      h('div', h('div.micro', 'Response body'), jsonView(call.response ?? null, { maxHeight: 380 }))),
    caption(null, 'Exactly what the browser sent and received. The page holds no model; every number on screen comes from this response.'));
}

function renderExplanation() {
  if (!el.explainBody) return;
  if (S.tab === 'api' && !isDetail()) {
    S.tab = 'shap';
    el.explainTabs.set('shap');
  }
  const src = S.explained;
  if (!src) {
    mount(el.explainBody, S.error ? emptyState('alert', 'Nothing to explain yet', 'The explanation appears with the first valid prediction.') : skeleton(260));
    mount(el.explainModel);
    return;
  }
  const res = explainResult();
  if (src.results.length > 1 && S.tab === 'shap') {
    mount(el.explainModel, segmented(src.results.map((r) => ({ value: r.model, label: r.model_name })), res.model, (v) => { S.explainKey = v; renderExplanation(); }, { size: 'sm', label: 'Model to explain' }));
  } else {
    mount(el.explainModel);
  }
  let body;
  if (S.tab === 'shap') body = shapPane(res);
  else if (S.tab === 'attention') body = attentionPane(res.explanation?.attention_maps ? res : src.results.find((r) => r.explanation?.attention_maps));
  else if (S.tab === 'position') {
    body = h('div');
    positionPane(body);
  } else body = apiPane();
  mount(el.explainBody, body);
  el.explainBody.classList.toggle('stale', !!S.error || S.explained !== S.out);
}

function buildRight() {
  el.notice = h('div.notice-stack');
  el.results = h('div.result-stack');
  el.explainModel = h('div');
  el.explainBody = h('div.panel-body');
  el.explainTabs = tabs([
    { id: 'shap', label: 'Top reasons' },
    { id: 'attention', label: 'Attention' },
    { id: 'position', label: 'Among test students' },
    { id: 'api', label: 'API call' },
  ], S.tab, (id) => { S.tab = id; renderExplanation(); });
  el.explainTabs.querySelectorAll('button')[3]?.classList.add('tech');
  return h('div.stack.predict-right',
    modelBar(),
    el.notice,
    el.results,
    h('section.panel.explain-panel',
      h('header.panel-head', h('div', h('h3.panel-title', 'Why this answer?'), h('div.panel-sub.tech', 'SHAP (Expected Gradients), recomputed with every full prediction')), el.explainModel),
      h('div.explain-tabs', el.explainTabs),
      el.explainBody));
}

function renderAll() {
  renderResults();
  renderExplanation();
  for (const name of el.rows.keys()) refreshFieldState(name);
  updateGroupDots();
}

function onKey(evt) {
  if (!ctxRef?.isActive()) return;
  if ((evt.ctrlKey || evt.metaKey) && evt.key === 'Enter') {
    evt.preventDefault();
    run({ reason: 'manual' });
    return;
  }
  if (typingTarget(evt) || evt.ctrlKey || evt.metaKey || evt.altKey) return;
  if (evt.key === 'l' || evt.key === 'L') el.modelPanel?.querySelector('.switch input')?.click();
}

function applyParams(params) {
  if (!params) return false;
  let changed = false;
  const sample = params.get('sample');
  if (sample) {
    const found = S.samples.students.find((st) => st.id === sample);
    if (found && (S.source?.id !== found.id || S.edited)) {
      loadRecord(found.record, sourceFromSample(found), { run: false });
      changed = true;
    }
  }
  const model = params.get('model');
  if (model && S.info[model] && model !== S.model) {
    S.model = model;
    el.modelSelect.value = model;
    if (S.against === model) S.against = 'none';
    rebuildAgainst();
    changed = true;
  }
  const against = params.get('against');
  if (against && (against === 'none' || S.info[against]) && against !== S.against && against !== S.model) {
    S.against = against;
    el.againstSelect.value = against;
    changed = true;
  }
  const tab = params.get('tab');
  if (tab && ['shap', 'attention', 'position', 'api'].includes(tab)) {
    S.tab = tab;
    el.explainTabs.set(tab);
    renderExplanation();
  }
  const panel = params.get('panel');
  if (panel === 'all' || panel === 'whatif') showPanel(panel);
  const group = params.get('group');
  if (group && el.groupButtons.has(group)) {
    showPanel('all');
    selectGroup(group);
  }
  return changed;
}

export default {
  async mount(root, ctx) {
    ctxRef = ctx;
    const head = () => pageHead({ num: '01', section: 'Live model', title: 'Predict one student' });
    mount(root, head(), skeleton(420));
    // The three resources are needed before anything can be drawn. If the server is down, say so
    // in the page and wait for "Try again" (store.need forgets failed requests, so a retry refetches).
    let loaded = null;
    while (!loaded) {
      try {
        loaded = await Promise.all([store.need('schema'), store.need('samples'), store.need('models')]);
      } catch (err) {
        await new Promise((resolve) => mount(root, head(), errorAlert(err, {
          title: 'The schema, demo students or model list could not be loaded',
          actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => { mount(root, head(), skeleton(420)); resolve(); } }, icon('refresh', 15), 'Try again')],
        })));
      }
    }
    const [schema, samples, models] = loaded;
    S.schema = schema;
    S.fields = fieldIndex(schema);
    S.samples = samples;
    S.models = models.models;
    S.info = Object.fromEntries(models.models.map((m) => [m.key, m]));
    loadPrefs();

    const left = buildLeft();
    const right = buildRight();
    el.modelPanel = right.querySelector('.model-panel');
    mount(root,
      pageHead({
        num: '01', section: 'Live model', title: 'Predict one student',
        lede: 'Pick a student or drag a slider. The models answer instantly, and the bars show why.',
      }),
      h('div.predict-layout', left, right));

    selectGroup(schema.groups[0].short);
    showPanel('whatif');
    const fromUrl = ctx.params?.get('sample');
    const first = samples.students[0];
    if (fromUrl) {
      // applyParams below loads the requested sample
    } else if (store.record && Object.keys(store.record).length) {
      loadRecord(store.record, store.source?.edited ? { ...store.source } : store.source, { run: false, origin: 'store' });
      if (store.source?.edited) {
        S.edited = true;
        updateSourceLine();
        markPresets();
      }
    } else {
      loadRecord(first.record, sourceFromSample(first), { run: false });
    }
    applyParams(ctx.params);
    if (!Object.keys(S.record).length) loadRecord(first.record, sourceFromSample(first), { run: false });
    store.on('record', ({ record, source, origin }) => {
      if (origin === 'predict') return;
      loadRecord(record, source, { run: ctx.isActive(), origin: 'store' });
      if (source?.edited) {
        S.edited = true;
        updateSourceLine();
      }
      this.stale = !ctx.isActive();
    });
    document.addEventListener('keydown', onKey);
    window.addEventListener('detailchange', () => {
      renderExplanation();
      for (const name of el.rows.keys()) refreshFieldState(name);
      paintBands();
    });
    renderAll();
    refreshSweep();
    await run({ reason: 'load' });
  },

  show(params) {
    const changed = applyParams(params);
    if (changed || this.stale) {
      this.stale = false;
      run({ reason: 'load' });
      refreshSweep();
    }
  },
};
