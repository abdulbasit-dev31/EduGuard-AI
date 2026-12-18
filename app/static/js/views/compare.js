// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/compare.js.
//
// 02 Compare models: Lab Terminal feature F2 ("baseline vs proposed toggle on the same input"),
// extended from one baseline to all five stored models on the exact same student.
//
// POST /compare {models, record, explain, top_k}: the server validates and encodes the
// record ONCE and feeds that one tensor to every selected model, so a difference on this
// screen comes from the models, not from the input. The screen shows
//   - the vote grouped by class, the actual outcome when it is known, the single-input proof,
//     and how often a vote like this one was right on the held-out test set (Fig. 1)
//   - each model's answer (Table 1), with test macro-F1 from GET /models as context
//   - class probabilities per model (Fig. 2) and forward-pass latency (Fig. 3)
//   - on request, SHAP (Expected Gradients) for every model (Fig. 4) and a field-overlap table (Table 2)
//
// Simple / Detailed: Simple keeps the answers, the agreement and the charts with one plain
// sentence each. Elements with class .tech (parameter counts, timings, fingerprints, formulas,
// long captions, raw JSON) only show in Detailed (app.css); .simple-only is the plain twin.
// Fig. 1 and Fig. 4 have a different geometry per level and are redrawn on 'detailchange'.
//
// Interaction: hover a row, a dot, a bar, a legend entry or a vote to highlight that model in
// every figure; click to pin it (Esc unpins). Hover a class in the vote or in Fig. 2 to
// highlight every model that predicts it. Bars and dots glide to their new values when the
// student or the model set changes.
//
// URL parameters: sample=<demo id>, models=a,b,c, explain=1|0, focus=<model key>.
// Keyboard: Ctrl+Enter re-runs, E toggles SHAP for all models, Esc unpins.
// The student is shared with 01 Predict through store.record / store.source.

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, toast, switchCtl,
  panel, pageHead, caption, classBadge, emptyState, skeleton, sortableTable, jsonView, copyText,
  download, toCsv, debounce, typingTarget, isDetail, CLASSES, MODEL_KEYS, HEX, classColor, classSoft,
  modelColor, mix, pageTabs, reveal,
} from '../dom.js';
import { hBars, linear, chartSvg, niceTicks } from '../charts.js';
import { api } from '../api.js';
import { store, fieldIndex, fieldLabel } from '../store.js';

const TOP_K = 8;            // SHAP features requested per model (Table 2 ranks)
const SHOWN = 6;            // bars per small multiple (Fig. 4)
const NEGATIVE = '#8794a3'; // "lowers P(class)": the grey-blue shared with 01 Predict and 05 Ablation
const ABBR = { sg_fusionnet: 'SG-FN', mlp: 'MLP', resmlp: 'ResMLP', cnn1d: '1D-CNN', tabnet: 'TabNet' };
const WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'];
const EN = '–';
const MINUS = '−';

const S = {
  ready: false,
  models: [], info: {}, threshold: 0.6,
  samples: null, schema: null, fields: null,
  selected: new Set(MODEL_KEYS), explain: false,
  out: null,          // last good comparison: {resp, body, source, at, ms}
  error: null,        // last ApiError, shown in the page; S.out stays visible but stale
  errorCall: null,
  seq: 0, busy: false, stale: false,
  focus: null,        // model pinned by a click (highlighted in every figure)
  sampleNote: null, apiOpen: false,
  bench: null, benchError: null,
  overlapAll: null,   // Table 2: all fields (true) or only shared ones (false); null follows the level
};
const el = {};
// Last values drawn, so the next drawing can start there and glide to the new values.
const shown = { pbar: new Map(), lane: new Map(), winner: undefined };
let ctxRef = null;
let hoverKeys = null;   // Set of model keys under the pointer (one model, or every voter of a class)
let hoverFeature = null;
let trustMemo = { id: null, value: null };

// ------------------------------------------------------------------ helpers
const words = (n) => WORDS[n] || String(n);
const allOf = (n) => (n === 2 ? 'both' : `all ${words(n)}`);
const capital = (t) => (t ? t.charAt(0).toUpperCase() + t.slice(1) : t);
const fwdOf = (r) => r.latency_breakdown_ms?.model_forward ?? 0;
const thresholdOf = (results) => results?.[0]?.uncertainty?.threshold ?? S.threshold;
const fieldCount = (results) => Math.max(...results.map((r) => Object.keys(r.explanation?.all_contributions || {}).length), 0) || S.fields?.size || 0;
const afterPaint = (fn) => requestAnimationFrame(() => requestAnimationFrame(fn));
const sameInput = (resp) => resp?.agreement?.same_input_for_all === true
  && resp.results.every((r) => r.input_fingerprint === resp.input?.fingerprint);

// 0.9996 must not print as "100.0%": near the ends keep two decimals.
function pct(x) {
  if (x == null || Number.isNaN(x)) return fmt.pct(x);
  if ((x >= 0.995 && x < 1) || (x > 0 && x < 0.005)) return `${(x * 100).toFixed(2)}%`;
  return fmt.pct(x, 1);
}

function listText(items) {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

function toNumber(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v !== 'string') return null;
  const t = v.trim().replace(',', '.');
  if (t === '') return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

// The same cleaning 01 Predict applies before it posts, so both screens send identical JSON.
function cleanRecord(record) {
  const out = {};
  for (const [k, v] of Object.entries(record || {})) {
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

function sourceFromSample(sample) {
  return { id: sample.id, title: sample.title, actual: sample.actual, row: sample.source_row, tag: sample.tag, story: sample.story };
}

const isEdited = (src) => !!src?.edited;
const demoOf = (src) => (src && !isEdited(src) ? S.samples.students.find((st) => st.id === src.id) || null : null);
const scoredActual = (src) => (src && !isEdited(src) && CLASSES.includes(src.actual) ? src.actual : null);

function current() {
  if (store.record && Object.keys(store.record).length) return { record: store.record, source: store.source || null };
  const first = S.samples.students[0];
  if (first) return { record: first.record, source: sourceFromSample(first) };
  return { record: S.samples.default || {}, source: { id: 'default', title: 'Example student' } };
}

function shortLabel(name) {
  return fieldLabel(S.schema, name)
    .replace('Units without evaluation', 'Units w/o evaluation')
    .replace('Previous qualification grade', 'Prev. qualification grade')
    .replace('Special educational needs', 'Special needs');
}

function rawValue(name) {
  const raw = S.out?.resp?.input?.record?.[name];
  const field = S.fields?.get(name);
  const label = field?.options?.find((o) => o.code === toNumber(raw))?.label;
  return { raw, text: fmt.value(raw), label };
}

function sampleKind(tagText = '') {
  if (/error/i.test(tagText)) return 'bad';
  if (/wins/i.test(tagText)) return 'accent';
  if (/low/i.test(tagText)) return 'warn';
  if (/split/i.test(tagText)) return 'warn';
  return 'ok';
}

// Vote summary computed here, not taken from agreement.majority: on a tie the server
// reports the first class it met, which is not a majority.
function patternKey(counts, n) {
  const arr = [...counts];
  while (arr.length < Math.min(3, n)) arr.push(0);
  return arr.join(EN);
}

function votesOf(results) {
  const n = results.length;
  const groups = CLASSES.map((c) => ({ cls: c, voters: results.filter((r) => r.prediction === c) })).filter((g) => g.voters.length);
  groups.sort((a, b) => b.voters.length - a.voters.length || CLASSES.indexOf(a.cls) - CLASSES.indexOf(b.cls));
  const top = groups[0]?.voters.length || 0;
  const leaders = groups.filter((g) => g.voters.length === top);
  const tie = leaders.length > 1;
  return {
    n, groups, top, leaders, tie,
    unanimous: groups.length === 1,
    majority: !tie && top > n / 2,
    winner: tie ? null : groups[0]?.cls,
    pattern: patternKey(groups.map((g) => g.voters.length), n),
  };
}

// Where SG-FusionNet stands in the vote, in words (Table 1 captions).
function oursSide(ours, v) {
  if (v.unanimous) return 'like every other model';
  if (v.tie) return 'in a vote with no majority';
  if (v.majority) return ours.prediction === v.winner ? 'with the majority' : `against the majority (${v.winner})`;
  return ours.prediction === v.winner ? `with the largest group (${v.top} of ${v.n})` : `against the largest group (${v.winner})`;
}

// Vote patterns of the selected models over the held-out test set (GET /benchmarks).
function trustStats(keys) {
  const id = keys.join(',');
  if (trustMemo.id === id) return trustMemo.value;
  const ts = S.bench?.test_set;
  const classes = S.bench?.classes || CLASSES;
  let value = null;
  if (ts?.probabilities && Array.isArray(ts.actual)) {
    const P = keys.map((k) => ts.probabilities[k]);
    if (P.every((p) => Array.isArray(p) && p.length === ts.actual.length)) {
      const buckets = new Map();
      ts.actual.forEach((truth, i) => {
        const counts = new Map();
        for (const [m, p] of P.entries()) {
          const row = p[i];
          // The stored answer comes from the unrounded probabilities; rounded ones can look tied.
          let best = ts.predicted?.[keys[m]]?.[i];
          if (best == null) {
            best = 0;
            for (let j = 1; j < row.length; j += 1) if (row[j] > row[best]) best = j;
          }
          counts.set(classes[best], (counts.get(classes[best]) || 0) + 1);
        }
        const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
        const nums = sorted.map((e) => e[1]);
        const key = patternKey(nums, keys.length);
        let b = buckets.get(key);
        if (!b) {
          const tie = nums.length > 1 && nums[0] === nums[1];
          b = { key, nums: [...nums], n: 0, right: 0, tie, plurality: !tie && nums[0] <= keys.length / 2 };
          buckets.set(key, b);
        }
        b.n += 1;
        if (!b.tie && sorted[0][0] === truth) b.right += 1;
      });
      const list = [...buckets.values()].sort((a, b) => {
        for (let i = 0; i < 3; i += 1) {
          const d = (b.nums[i] || 0) - (a.nums[i] || 0);
          if (d) return d;
        }
        return 0;
      });
      value = { total: ts.actual.length, list, unanimousKey: patternKey([keys.length], keys.length) };
    }
  }
  trustMemo = { id, value };
  return value;
}

function bootstrapFor(key) {
  const m = S.bench?.models?.find((x) => x.key === key);
  const comps = S.bench?.bootstrap?.comparisons;
  if (!m || !comps) return null;
  return comps[m.csv_name] || null;
}

// ------------------------------------------------------------------ linked highlights
function rowKey(tr) {
  const m = /(?:^|\s)cmp-row-(\w+)/.exec(tr.className);
  return m ? m[1] : null;
}

function setHover(keys) {
  hoverKeys = keys && keys.length ? new Set(keys) : null;
  applyHighlight();
}

function linkModel(node, key, { pin = true } = {}) {
  node.addEventListener('pointerenter', () => setHover([key]));
  node.addEventListener('pointerleave', () => { if (hoverKeys?.has(key)) setHover(null); });
  if (pin) node.addEventListener('click', () => togglePin(key));
  return node;
}

// Highlights every model of a group (the voters of one class).
function linkGroup(node, keys) {
  node.addEventListener('pointerenter', () => setHover(keys));
  node.addEventListener('pointerleave', () => setHover(null));
  return node;
}

function applyHighlight() {
  if (!el.results) return;
  const live = new Set(S.out?.resp?.results?.map((r) => r.model) || []);
  const wanted = hoverKeys || (S.focus ? new Set([S.focus]) : null);
  const keys = wanted ? new Set([...wanted].filter((k) => live.has(k))) : new Set();
  const on = keys.size > 0;
  el.results.classList.toggle('has-focus', on);
  el.results.querySelectorAll('[data-model]').forEach((n) => n.classList.toggle('is-hl', on && keys.has(n.dataset.model)));
  el.results.querySelectorAll('tr[class*="cmp-row-"]').forEach((tr) => {
    const k = rowKey(tr);
    tr.classList.toggle('is-hl', on && keys.has(k));
    tr.classList.toggle('cmp-pinned', S.focus === k);
  });
  el.results.querySelectorAll('.cmp-ballot').forEach((b) => b.setAttribute('aria-pressed', String(S.focus === b.dataset.model)));
  if (el.pinSlot) {
    mount(el.pinSlot, S.focus && live.has(S.focus)
      ? h('button.chip.cmp-pin', { type: 'button', 'aria-pressed': 'true', title: 'Clear the pinned model (Esc)', onclick: () => togglePin(S.focus) },
        h('i.cmp-swatch', { style: { background: modelColor(S.focus) } }), `Pinned: ${S.info[S.focus]?.name || S.focus}`, h('span.cmp-x', '×'))
      : null);
  }
}

function togglePin(key) {
  S.focus = S.focus === key ? null : key;
  applyHighlight();
}

function linkFeature(node, feature) {
  node.addEventListener('pointerenter', () => { hoverFeature = feature; applyFeature(); });
  node.addEventListener('pointerleave', () => { if (hoverFeature === feature) { hoverFeature = null; applyFeature(); } });
  return node;
}

function applyFeature() {
  const holder = el.shapHolder;
  if (!holder) return;
  const f = hoverFeature;
  holder.classList.toggle('has-feature', !!f);
  holder.querySelectorAll('[data-feature]').forEach((n) => n.classList.toggle('is-fhl', !!f && n.dataset.feature === f));
  holder.querySelectorAll('.cmp-overlap tbody tr').forEach((tr) => {
    const name = tr.querySelector('[data-feat]')?.dataset.feat;
    tr.classList.toggle('is-fhl', !!f && name === f);
  });
}

// ------------------------------------------------------------------ running
function setBusy(on) {
  S.busy = on;
  if (!el.rerun) return;
  el.rerun.disabled = on;
  el.rerun.classList.toggle('is-busy', on);
  const n = S.selected.size;
  mount(el.rerun, on
    ? [h('span.cmp-spinner', { 'aria-hidden': 'true' }), S.explain ? `Explaining ${n}` : `Running ${n}`]
    : [icon('refresh', 15), 'Re-run']);
  el.results?.classList.toggle('is-updating', on);
}

async function run() {
  if (!S.ready) return;
  runSoon.cancel();
  const seq = ++S.seq;
  const { record, source } = current();
  const keys = MODEL_KEYS.filter((k) => S.selected.has(k) && S.info[k]);
  const body = { models: keys, record: cleanRecord(record), explain: S.explain, top_k: TOP_K };
  S.stale = false;
  setBusy(true);
  if (S.explain && !S.out?.resp?.results?.every((r) => r.explanation)) renderShap();
  try {
    const resp = await api.post('/compare', body, { timeout: 90000 });
    if (seq !== S.seq) return;
    S.out = { resp, body, source: source ? { ...source } : null, at: new Date(), ms: resp._roundTripMs };
    S.error = null;
    S.errorCall = null;
    if (S.focus && !resp.results.some((r) => r.model === S.focus)) S.focus = null;
  } catch (err) {
    if (seq !== S.seq) return;
    S.error = err;
    S.errorCall = { body, status: err?.status, response: err?.body ?? null, ms: err?.roundTripMs };
  } finally {
    if (seq === S.seq) setBusy(false);
  }
  if (seq === S.seq) renderAll();
}

const runSoon = debounce(() => run(), 260);

function renderAll() {
  try {
    renderToolbar();
    renderNotices();
    renderResults();
  } catch (err) {
    console.error(err);
    mount(el.notice, alertBox({
      kind: 'error',
      title: 'Part of this screen could not be drawn',
      message: `${err?.message || err}. The request itself finished; the raw response is under "Request and response".`,
      meta: 'client error',
    }));
  }
}

// ------------------------------------------------------------------ toolbar
function pickStudent(value) {
  if (value === '__current') {
    run();
    return;
  }
  const sample = S.samples.students.find((st) => st.id === value);
  if (!sample) return;
  S.sampleNote = null;
  store.setRecord(sample.record, sourceFromSample(sample), 'compare');
  renderToolbar();
  run();
}

function toggleModel(key) {
  if (S.selected.has(key)) {
    if (S.selected.size <= 2) {
      toast('Keep at least two models: a comparison needs a pair.', 'warn');
      return;
    }
    S.selected.delete(key);
  } else {
    S.selected.add(key);
  }
  renderChips();
  runSoon();
}

function setExplain(on) {
  if (S.explain === on) return;
  S.explain = on;
  el.explainSwitch?.set(on);
  renderShap();
  run();
}

function explainLabel() {
  return `Explain ${allOf(S.selected.size)} (SHAP)`;
}

function renderChips() {
  el.chips?.querySelectorAll('button').forEach((b) => {
    const key = b.dataset.key;
    const on = S.selected.has(key);
    b.setAttribute('aria-pressed', String(on));
    b.classList.toggle('is-locked', on && S.selected.size <= 2);
    b.title = on && S.selected.size <= 2 ? 'At least two models stay selected' : `${on ? 'Remove' : 'Add'} ${S.info[key]?.name || key}`;
  });
  if (el.explainSwitch) el.explainSwitch.lastChild.textContent = explainLabel();
}

function fillSelect() {
  const { source } = current();
  const demo = demoOf(source);
  let label = source?.title || 'Custom record';
  if (demo) label = 'Current record in 01 Predict';
  else if (isEdited(source)) label = 'Edited record';
  mount(el.select,
    h('optgroup', { label: 'From 01 Predict' },
      h('option', { value: '__current' }, label)),
    h('optgroup', { label: 'Held-out demo students' },
      S.samples.students.map((st) => h('option', { value: st.id }, st.title))));
  el.select.value = demo ? demo.id : '__current';
}

function renderSource() {
  const { source } = current();
  const parts = [];
  if (!source) {
    parts.push(h('span.muted', 'Custom record · no recorded outcome'));
  } else if (isEdited(source)) {
    parts.push(h('span.tag.outline.cmp-kind-warn', 'Edited'), h('span.muted', `from ${source.title}; actual outcome withheld`));
  } else {
    if (source.tag) parts.push(h(`span.tag.outline.cmp-kind-${sampleKind(source.tag)}`, source.tag));
    if (source.row != null) parts.push(h('span.mono.muted.tech', `test row ${source.row}`));
    if (source.actual) parts.push(h('span.tech.cmp-source-actual', h('span.muted', 'actual'), classBadge(source.actual)));
    else parts.push(h('span.muted', 'no recorded outcome'));
  }
  mount(el.source, parts);
  const story = !isEdited(source) && source?.story ? source.story : '';
  el.story.textContent = story;
  el.story.title = story;
  el.story.hidden = !story;
}

function renderToolbar() {
  if (!el.select) return;
  fillSelect();
  renderSource();
  renderChips();
  el.explainSwitch?.set(S.explain);
}

function buildToolbar() {
  el.select = h('select.select.cmp-student', { id: 'cmp-student', onchange: () => pickStudent(el.select.value) });
  el.source = h('div.cmp-source');
  el.story = h('div.cmp-story');
  el.chips = h('div.cmp-chips', { role: 'group', 'aria-label': 'Models to include (at least two)' },
    MODEL_KEYS.filter((k) => S.info[k]).map((k) => h('button.chip.cmp-chip', { type: 'button', 'data-key': k, 'aria-pressed': 'true', onclick: () => toggleModel(k) },
      h('span.cmp-check', { style: { '--c': modelColor(k) } }, icon('check', 11)), S.info[k].name)));
  el.explainSwitch = switchCtl(explainLabel(), S.explain, (on) => setExplain(on), { title: 'SHAP (Expected Gradients) for every selected model (E)' });
  el.rerun = h('button.btn.btn-primary.btn-sm.cmp-rerun', { type: 'button', title: 'Run the comparison again (Ctrl + Enter)', onclick: () => run() }, icon('refresh', 15), 'Re-run');
  return h('section.panel.cmp-toolbar',
    h('div.cmp-bar',
      h('label.cmp-label', { for: 'cmp-student' }, 'Student'),
      el.select,
      el.source,
      h('span.spacer'),
      h('button.btn.btn-sm', { type: 'button', title: 'Change this record field by field in 01 Predict', onclick: () => ctxRef.navigate('predict') }, icon('edit', 15), 'Edit in Predict')),
    el.story,
    h('div.cmp-bar.cmp-bar-models',
      h('span.cmp-label', 'Models'),
      el.chips,
      h('span.spacer'),
      el.explainSwitch,
      el.rerun));
}

// ------------------------------------------------------------------ notices
function editButton() {
  return h('button.btn.btn-sm', { type: 'button', onclick: () => ctxRef.navigate('predict') }, icon('edit', 15), 'Edit in Predict');
}

function renderNotices() {
  const parts = [];
  if (S.sampleNote) {
    parts.push(alertBox({ kind: 'warn', title: 'Unknown demo student', message: S.sampleNote, onClose: () => { S.sampleNote = null; } }));
  }
  if (S.error) {
    parts.push(errorAlert(S.error, {
      actions: [editButton(), h('button.btn.btn-sm.btn-quiet', { type: 'button', onclick: () => run() }, icon('refresh', 15), 'Try again')],
    }));
    if (S.out) {
      const src = S.out.source;
      parts.push(h('div.cmp-stale-note', icon('clock', 14),
        h('span', h('b', 'Stale. '), `Everything below is the last valid comparison (${src?.title || 'custom record'}${isEdited(src) ? ', edited' : ''}, ${fmt.time(S.out.at.toISOString())}). It does not reflect the record that just failed.`)));
    }
  } else if (S.out) {
    const warnings = S.out.resp.input?.warnings || [];
    const real = warnings.filter((w) => w.code !== 'rare_category');
    const rare = warnings.filter((w) => w.code === 'rare_category');
    if (real.length) {
      parts.push(alertBox({
        kind: 'warn',
        title: `Compared, with ${fmt.plural(real.length, 'warning')}`,
        message: `The record is valid but unusual for the training data. Every model received the same unusual input, so read ${allOf(S.out.resp.results.length)} predictions with care.`,
        issues: real,
      }));
    }
    if (rare.length) parts.push(h('div.cmp-info-note.tech', icon('info', 14), h('span', rare.map((w) => w.message).join(' '))));
  }
  mount(el.notice, parts);
}

// ------------------------------------------------------------------ verdict (+ Fig. 1)
function verdictSentence(v) {
  if (v.unanimous) return `${capital(allOf(v.n))} models predict ${v.winner}.`;
  if (v.tie) return v.groups.map((g) => `${g.cls}: ${listText(g.voters.map((r) => r.model_name))}`).join('; ') + '.';
  const dissent = v.groups.slice(1).map((g) => `${listText(g.voters.map((r) => r.model_name))} ${g.voters.length > 1 ? 'say' : 'says'} ${g.cls}`);
  return `${capital(listText(dissent))}.`;
}

function ballot(r, actual) {
  const right = actual ? r.prediction === actual : null;
  const b = h('button.cmp-ballot', {
    type: 'button', 'data-model': r.model, 'aria-pressed': String(S.focus === r.model),
    'aria-label': `${r.model_name} predicts ${r.prediction}${right == null ? '' : right ? ', right' : ', wrong'}. Click to pin.`,
  }, h('i.cmp-swatch', { style: { background: modelColor(r.model) } }), ABBR[r.model] || r.model_name);
  bindTip(b, () => h('div', h('b', r.model_name), h('div', `predicts ${r.prediction} (${pct(r.confidence)})`),
    right != null && h('div', right ? 'Matches the actual outcome.' : `Actual outcome: ${actual}.`),
    h('div.small', 'Click to pin this model in every figure.')));
  return linkModel(b, r.model);
}

// One line per class with the models that vote for it: agreement at a glance.
function voteBoard(results, actual) {
  return h('div.cmp-votes', { role: 'list', 'aria-label': 'Each model’s vote, grouped by class' }, CLASSES.map((c) => {
    const voters = results.filter((r) => r.prediction === c);
    const label = h(`span.cmp-vote-cls.c-${c}`, c);
    if (voters.length) {
      linkGroup(label, voters.map((r) => r.model));
      label.title = `Highlight the ${voters.length === 1 ? 'model' : `${words(voters.length)} models`} that predict ${c}`;
    }
    return h('div.cmp-vote-row', { role: 'listitem', class: voters.length ? null : 'is-empty' },
      label,
      h('div.cmp-vote-chips', voters.length ? voters.map((r) => ballot(r, actual)) : h('span.cmp-vote-none', 'no model')));
  }));
}

function verdictCell(results, v, actual) {
  const winner = v.tie ? null : v.winner;
  const changed = shown.winner !== undefined && shown.winner !== winner;
  shown.winner = winner;
  const big = v.tie ? h('div.cmp-big.is-none', 'No majority') : h(`div.cmp-big.c-${v.winner}`, v.winner);
  if (changed) big.classList.add('is-new');
  const kind = v.unanimous ? ['is-ok', 'Unanimous'] : v.tie ? ['is-bad', `Tie ${v.pattern}`] : ['is-warn', `Split ${v.pattern}`];
  const count = v.tie
    ? h('span', `${capital(listText(v.leaders.map((g) => g.cls)))} tie at ${v.top} each`)
    : h('span', h('b.mono', `${v.top} of ${v.n}`), v.majority ? ' models agree' : ' models, short of a majority');
  return h('div.cmp-cell.cmp-verdict-main',
    h('div.cmp-cell-label', v.tie ? 'Vote' : v.majority ? 'Majority verdict' : 'Most votes'),
    big,
    h('div.cmp-count', count, h(`span.tag.outline.cmp-vtag.${kind[0]}`, kind[1])),
    voteBoard(results, actual),
    h('p.cmp-note.tech', verdictSentence(v)));
}

function actualCell(results, v, src) {
  const actual = scoredActual(src);
  const head = h('div.cmp-cell-label', 'Actual outcome');
  if (actual) {
    const right = results.filter((r) => r.prediction === actual).length;
    const ours = results.find((r) => r.role === 'proposed');
    const line = (ok, text) => h(`div.${ok ? 'is-ok' : 'is-bad'}`, icon(ok ? 'check' : 'x', 14), text);
    return h('div.cmp-cell.cmp-truth', head,
      h('div.cmp-actual-line', h(`span.cmp-actual.c-${actual}`, actual), src?.row != null ? h('span.cmp-testrow.tech', `test row ${src.row}`) : null),
      h('div.cmp-score', h('b.mono', `${right} of ${results.length}`), ` model${results.length === 1 ? '' : 's'} right`),
      h('div.cmp-truth-lines',
        v.winner ? line(v.winner === actual, `${v.majority ? 'Majority vote' : 'Largest group'} is ${v.winner === actual ? 'right' : 'wrong'}`) : h('div.muted', 'No majority to score'),
        ours && line(ours.prediction === actual, `${ours.model_name} is ${ours.prediction === actual ? 'right' : 'wrong'}`)));
  }
  if (isEdited(src)) {
    return h('div.cmp-cell.cmp-truth', head, h('div.cmp-actual-line', h('span.cmp-actual.is-none', 'Not scored')),
      h('p.cmp-note', h('span.simple-only', 'The record was edited, so its recorded outcome no longer applies.'),
        h('span.tech', `The record was edited in 01 Predict, so the outcome recorded for “${src.title}” no longer applies.`)));
  }
  return h('div.cmp-cell.cmp-truth', head, h('div.cmp-actual-line', h('span.cmp-actual.is-none', 'Unknown')),
    h('p.cmp-note', 'This record has no recorded outcome to score the models against.'));
}

// viewBox widths are chosen so that chart text stays at or above 10.5px at 1280 wide,
// including a visible 17px scrollbar. Simple drops the share column and lengthens the bars.
function trustFigure(stats, pattern, simple) {
  const W = simple ? 340 : 350;
  const rowH = 21;
  const head = 17;
  const H = head + stats.list.length * rowH + 2;
  const xBar = 56;
  const barW = simple ? 196 : 118;
  const xShare = xBar + barW + 10;
  const xAcc = W;
  const svg = chartSvg(W, H, { label: 'Vote patterns of these models on the held-out test set' });
  append(svg,
    s('text.label', { x: 0, y: 11 }, 'vote'),
    s('text.label', { x: xBar, y: 11 }, simple ? 'how often it happened' : 'share of test students'),
    s('text.label', { x: xAcc, y: 11, 'text-anchor': 'end' }, stats.list.some((b) => b.plurality) ? 'top vote right' : 'majority right'));
  const maxShare = Math.max(...stats.list.map((b) => b.n / stats.total), 1e-6);
  stats.list.forEach((b, i) => {
    const y = head + i * rowH;
    const mid = y + rowH / 2;
    const share = b.n / stats.total;
    const len = (share / maxShare) * barW;
    const acc = b.tie ? null : b.right / b.n;
    const here = b.key === pattern;
    const g = s('g.cmp-trust-row');
    append(g,
      s('rect', { x: -4, y: y + 1, width: W + 8, height: rowH - 2, rx: 2, fill: here ? HEX.paper2 : 'transparent', class: 'row-bg' }),
      here && s('rect', { x: -4, y: y + 1, width: 3, height: rowH - 2, fill: HEX.ink }),
      s('text', { x: 4, y: mid, 'dominant-baseline': 'middle', style: { fontFamily: 'var(--mono)', fontWeight: here ? 700 : 400, fill: here ? HEX.ink : HEX.ink2 } }, b.key),
      s('rect', { x: xBar, y: mid - 5.5, width: Math.max(1.5, len), height: 11, rx: 1.5, fill: b.tie ? mix(HEX.rule2, HEX.paper, 0.3) : HEX.rule2 }),
      acc != null && acc > 0 && s('rect', { x: xBar, y: mid - 5.5, width: Math.max(1, len * acc), height: 11, rx: 1.5, fill: here ? HEX.ink : HEX.ink3 }),
      !simple && s('text.value', { x: xShare, y: mid, 'dominant-baseline': 'middle', style: { fontWeight: here ? 700 : 400 } }, `${fmt.pct(share, 1)} (${b.n})`),
      s('text.value', { x: xAcc, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fontWeight: here ? 700 : 400, fill: acc == null ? HEX.ink3 : null } }, acc == null ? 'no majority' : fmt.pct(acc, 1)));
    g.addEventListener('pointerenter', (e) => {
      g.querySelector('.row-bg').setAttribute('fill', HEX.paper2);
      tip.show(e, h('div',
        h('b', `${b.key} vote${here ? ' (this student)' : ''}`),
        h('div.mono', `${b.n} of ${stats.total} test students (${fmt.pct(share, 1)})`),
        acc == null
          ? h('div', 'A tie: no majority label to score.')
          : h('div.mono', `${b.plurality ? 'largest group' : 'majority'} right for ${b.right} of ${b.n} (${fmt.pct(acc, 1)})`),
        b.plurality && h('div.small', 'No class has more than half the votes; the largest group is scored.')));
    });
    g.addEventListener('pointermove', (e) => tip.move(e));
    g.addEventListener('pointerleave', () => {
      g.querySelector('.row-bg').setAttribute('fill', here ? HEX.paper2 : 'transparent');
      tip.hide();
    });
    append(svg, g);
  });
  return svg;
}

function trustCaption(stats, v) {
  const uni = stats.list.find((b) => b.key === stats.unanimousKey);
  const cur = stats.list.find((b) => b.key === v.pattern);
  const bits = ['Bars are scaled to the most common vote; the dark part is where the most-voted label was right.'];
  if (uni) bits.push(`Unanimous: ${fmt.pct(uni.n / stats.total, 0)} of students, right ${fmt.pct(uni.right / uni.n, 0)} of the time.`);
  if (!cur) bits.push(`A ${v.pattern} vote never occurred among the ${stats.total} test students.`);
  else if (cur !== uni) {
    bits.push(cur.tie
      ? `This ${cur.key} tie: ${fmt.pct(cur.n / stats.total, 1)} of students, with no majority label to trust.`
      : `This ${cur.key} vote: ${fmt.pct(cur.n / stats.total, 1)} of students; its ${cur.plurality ? 'largest group' : 'majority'} was right ${fmt.pct(cur.right / cur.n, 0)} of the time.`);
  } else {
    bits.push('This student’s vote is in that group.');
  }
  return bits.join(' ');
}

function trustSimple(stats, v) {
  const cur = stats.list.find((b) => b.key === v.pattern);
  if (!cur) return `A ${v.pattern} vote never happened among the ${stats.total} test students.`;
  if (cur.tie) return `A ${cur.key} tie has no majority; it happened for ${cur.n} of the ${stats.total} test students.`;
  if (cur.key === stats.unanimousKey) return `When ${allOf(v.n)} models agreed on a test student, they were right ${fmt.pct(cur.right / cur.n, 0)} of the time.`;
  return `On test students with a ${cur.key} vote like this one, the ${cur.plurality ? 'largest group' : 'majority'} was right ${fmt.pct(cur.right / cur.n, 0)} of the time.`;
}

function renderTrust() {
  if (!el.trust || !S.out) return;
  const results = S.out.resp.results;
  const v = votesOf(results);
  if (S.benchError && !S.bench) {
    mount(el.trust, errorAlert(S.benchError, { title: 'Test-set context unavailable' }));
    return;
  }
  if (!S.bench) {
    mount(el.trust, skeleton(118));
    return;
  }
  const stats = trustStats(results.map((r) => r.model));
  if (!stats) {
    mount(el.trust, h('p.cmp-note', 'The benchmark export has no per-student test probabilities for these models.'));
    return;
  }
  mount(el.trust, trustFigure(stats, v.pattern, !isDetail()),
    caption(1, [h('span.simple-only', trustSimple(stats, v)), h('span.tech', trustCaption(stats, v))],
      `GET /benchmarks · test_set, ${stats.total} rows, recounted in the browser`));
}

function proofStrip(resp) {
  const inp = resp.input || {};
  const n = resp.results.length;
  const carrying = resp.results.filter((r) => r.input_fingerprint === inp.fingerprint).length;
  const flag = resp.agreement?.same_input_for_all;
  const same = sameInput(resp);
  return h(`div.cmp-proof${same ? '' : '.is-bad'}`,
    h('span.cmp-proof-icon', icon(same ? 'link' : 'alert', 16)),
    h('div.cmp-proof-text',
      h('div.simple-only', h('b', same ? 'Same input for every model. ' : 'The models did not all get the same input. '),
        same ? `The record was checked and encoded once, then ${allOf(n)} models scored it.` : 'Press Re-run; if it repeats, report it.'),
      h('div.tech', h('b', same ? 'One input for all. ' : 'Inputs differ. '),
        `Validated once (${fmt.ms(inp.validation_ms)}) and encoded once (${fmt.ms(inp.preprocessing_ms)}); `,
        same ? `${allOf(n)} models received the tensor ` : 'not every model received the tensor ',
        h('span.mono.cmp-fp', { title: 'First 16 hex digits of the SHA-256 of the encoded float32 input' }, inp.fingerprint || '—'), '.'),
      h('div.small.muted.tech', h('code', `same_input_for_all: ${flag === true}`),
        ` · ${carrying} of ${n} results carry this fingerprint · server ${fmt.ms(resp.server_ms)} · round trip ${fmt.ms(S.out.ms)}`)),
    h(`span.tag.outline.tech.cmp-vtag.${same ? 'is-ok' : 'is-bad'}`, same ? 'Same input' : 'Check input'));
}

function verdictPanel(resp) {
  const results = resp.results;
  const v = votesOf(results);
  const src = S.out.source;
  const actual = scoredActual(src);
  el.trust = h('div.cmp-trust-body');
  const panelEl = h('section.panel.cmp-verdict',
    h('div.cmp-verdict-grid',
      verdictCell(results, v, actual),
      actualCell(results, v, src),
      h('div.cmp-cell.cmp-trust',
        h('div.cmp-cell-label', 'How often a vote like this was right'),
        el.trust)),
    proofStrip(resp));
  renderTrust();
  return panelEl;
}

// ------------------------------------------------------------------ comparison matrix (Table 1)
function probTip(r) {
  const u = r.uncertainty || {};
  const thr = u.threshold ?? S.threshold;
  return h('div',
    h('b', `${r.model_name} · class probabilities`),
    h('div.cmp-tip-grid', CLASSES.map((c) => [
      h('i', { style: { background: classColor(c) } }),
      h('span', c, c === r.prediction ? h('span.cmp-tip-pred', ' predicted') : null),
      h('span.mono', fmt.num(r.probabilities[c], 4)),
    ])),
    h('hr'),
    h('div.mono', `margin ${fmt.num(u.margin, 3)} · entropy ${fmt.num(u.entropy, 3)}`),
    h('div', u.low_confidence ? `Top probability below ${fmt.num(thr, 2)}: low confidence.` : `Top probability at or above ${fmt.num(thr, 2)}.`));
}

function modelCell(r) {
  const info = S.info[r.model] || {};
  const ours = r.role === 'proposed';
  return h('div.cmp-model',
    h('i.cmp-swatch', { style: { background: modelColor(r.model) } }),
    h('div',
      h('div.cmp-model-name', r.model_name),
      h('div.cmp-model-meta', h(`span.tag.outline${ours ? '.cmp-tag-ours' : ''}`, ours ? 'Proposed' : 'Baseline'), h('span.tech', info.lab || ''))));
}

function predCell(r, actual) {
  const right = actual ? r.prediction === actual : null;
  return h('span.cmp-pred', classBadge(r.prediction),
    right == null ? null : h(`span.cmp-truth-icon.${right ? 'is-ok' : 'is-bad'}`, { title: right ? 'Matches the actual outcome' : `Actual outcome: ${actual}` }, icon(right ? 'check' : 'x', 15)));
}

function confCell(r, thr) {
  const t = r.uncertainty?.threshold ?? thr;
  return h('span.cmp-conf', pct(r.confidence),
    r.uncertainty?.low_confidence
      ? h('span.cmp-low.simple-only', { title: `Below the ${fmt.pct(t, 0)} confidence threshold: check this prediction by hand` }, 'low')
      : null);
}

// Stacked P(Dropout) | P(Enrolled) | P(Graduate). The predicted class is solid, the others are
// tinted; widths glide from the previous student's values.
function probCell(r) {
  const from = shown.pbar.get(r.model);
  shown.pbar.set(r.model, { ...r.probabilities });
  const width = (p) => `${((p ?? 0) * 100).toFixed(2)}%`;
  const segs = CLASSES.map((c) => h('i', {
    class: c === r.prediction ? 'is-pred' : null,
    style: { width: width(from ? from[c] : r.probabilities[c]), background: classColor(c) },
  }));
  const bar = h('div.cmp-pbar', { role: 'img', 'aria-label': CLASSES.map((c) => `${c} ${pct(r.probabilities[c])}`).join(', ') }, segs);
  if (from) afterPaint(() => segs.forEach((seg, i) => { seg.style.width = width(r.probabilities[CLASSES[i]]); }));
  bindTip(bar, () => probTip(r));
  return bar;
}

function flagCell(r, thr) {
  const t = fmt.num(r.uncertainty?.threshold ?? thr, 2);
  return r.uncertainty?.low_confidence
    ? h('span.cmp-flag.is-low', { title: `Top probability ${fmt.num(r.confidence, 3)} is below ${t}` }, icon('alert', 14), 'Low', h('span.mono', `< ${t}`))
    : h('span.cmp-flag', { title: `Top probability ${fmt.num(r.confidence, 3)} is at or above ${t}` }, h('span.mono', `≥ ${t}`));
}

function f1Tip(key) {
  const name = S.info[key]?.name || key;
  const m = S.info[key]?.test_metrics;
  if (!m) return h('div', h('b', name), h('div', 'No test metrics in GET /models.'));
  const b = bootstrapFor(key);
  const ours = S.models.find((x) => x.role === 'proposed');
  const rows = S.bench?.test_rows;
  const lines = [h('b', `${name} · held-out test set${rows ? ` (${rows} students)` : ''}`),
    h('div.mono', `macro-F1 ${fmt.num(m.macro_f1, 3)}`)];
  if (b?.macro_f1_ci95) lines.push(h('div.mono', `95% CI ${fmt.num(b.macro_f1_ci95[0], 3)} to ${fmt.num(b.macro_f1_ci95[1], 3)}`));
  if (b?.delta_ci95 && ours && key !== ours.key) {
    const [lo, hi] = b.delta_ci95;
    const verdict = lo > 0 ? `${ours.name} ahead (95% CI excludes 0)` : hi < 0 ? `${name} ahead (95% CI excludes 0)` : 'within noise (95% CI includes 0)';
    lines.push(h('div', `${ours.name} − ${name}: `, h('span.mono', `${fmt.signed(b.delta_mean, 3)} [${fmt.signed(lo, 3)}, ${fmt.signed(hi, 3)}]`), ` ${verdict}`));
  }
  lines.push(h('div.small', `accuracy ${fmt.pct(m.accuracy, 1)} · ROC-AUC ${fmt.num(m.roc_auc_ovr, 3)} · Enrolled recall ${fmt.pct(m.enrolled_recall, 1)}`));
  if (!S.bench) lines.push(h('div.small', 'Bootstrap intervals appear once GET /benchmarks has loaded.'));
  return h('div', lines);
}

function f1Context(results) {
  const ours = results.find((r) => r.role === 'proposed');
  const comps = S.bench?.bootstrap?.comparisons;
  if (!comps) {
    return S.benchError
      ? 'Test macro-F1 describes each model on the held-out test set; it is context, not a score for this student.'
      : 'Loading bootstrap intervals for the test macro-F1…';
  }
  if (!ours) return 'Test macro-F1 describes each model on the held-out test set; it is context, not a score for this student.';
  const within = [];
  const above = [];
  const below = [];
  for (const r of results) {
    if (r.role === 'proposed') continue;
    const c = bootstrapFor(r.model);
    if (!c?.delta_ci95) continue;
    const item = `${r.model_name} (${fmt.signed(c.delta_mean, 3)})`;
    if (c.delta_ci95[0] > 0) above.push(item);
    else if (c.delta_ci95[1] < 0) below.push(item);
    else within.push(item);
  }
  const bits = [];
  if (within.length) bits.push(`within bootstrap noise of ${listText(within)}`);
  if (above.length) bits.push(`ahead of ${listText(above)}`);
  if (below.length) bits.push(`behind ${listText(below)}`);
  if (!bits.length) return 'Test macro-F1 describes each model on the held-out test set; it is context, not a score for this student.';
  const rounds = S.bench.bootstrap.rounds;
  const joined = bits.length === 1 ? bits[0] : `${bits.slice(0, -1).join(', ')}, and ${bits[bits.length - 1]}`;
  return `Test macro-F1 is context, not a score for this student. On the ${S.bench.test_rows || ''} held-out students ${ours.model_name} is ${joined} (Δ macro-F1; “ahead” means the 95% interval of ${fmt.int(rounds)} paired bootstrap rounds excludes zero, as in the bootstrap table on 04 Benchmarks).`;
}

function matrixCaption(resp, v) {
  const results = resp.results;
  const thr = fmt.num(thresholdOf(results), 2);
  const parts = [sameInput(resp) ? 'Every row scored the same encoded tensor.' : 'Not every row scored the same encoded tensor: compare with care.'];
  const ours = results.find((r) => r.role === 'proposed');
  if (ours) parts.push(`${ours.model_name} predicts ${ours.prediction} at ${pct(ours.confidence)}, ${oursSide(ours, v)}.`);
  const low = results.filter((r) => r.uncertainty?.low_confidence);
  parts.push(low.length
    ? `Below the ${thr} confidence threshold: ${listText(low.map((r) => `${r.model_name} (${pct(r.confidence)})`))}.`
    : `Every model clears the ${thr} confidence threshold.`);
  return parts.join(' ');
}

function matrixSimple(results, v) {
  const ours = results.find((r) => r.role === 'proposed');
  if (!ours) return v.unanimous ? `${capital(allOf(v.n))} models give the same answer.` : 'The models do not all give the same answer.';
  return `${ours.model_name} (ours) predicts ${ours.prediction} at ${pct(ours.confidence)}, ${oursSide(ours, v)}.`;
}

function exportCsv() {
  const resp = S.out?.resp;
  if (!resp) return;
  const actual = scoredActual(S.out.source) || '';
  const rows = resp.results.map((r) => ({
    model: r.model, model_name: r.model_name, role: r.role, prediction: r.prediction, actual,
    confidence: r.confidence, p_dropout: r.probabilities.Dropout, p_enrolled: r.probabilities.Enrolled, p_graduate: r.probabilities.Graduate,
    low_confidence: r.uncertainty?.low_confidence, threshold: r.uncertainty?.threshold, margin: r.uncertainty?.margin, entropy: r.uncertainty?.entropy,
    forward_ms: fwdOf(r), shared_validation_ms: resp.input?.validation_ms, shared_preprocessing_ms: resp.input?.preprocessing_ms,
    input_fingerprint: r.input_fingerprint, test_macro_f1: S.info[r.model]?.test_metrics?.macro_f1 ?? '',
  }));
  const slug = (S.out.source?.id || 'record').replace(/[^\w-]+/g, '_');
  download(`eduguard_compare_${slug}.csv`, toCsv(rows, Object.keys(rows[0])), 'text/csv');
  toast('Comparison saved as CSV.', 'ok');
}

function matrixPanel(resp) {
  const results = resp.results;
  const v = votesOf(results);
  const actual = scoredActual(S.out.source);
  const thr = thresholdOf(results);
  const rows = results.map((r, i) => ({
    key: r.model, order: i, res: r, name: r.model_name,
    params: S.info[r.model]?.params ?? null,
    prediction: r.prediction,
    confidence: r.confidence,
    low: r.uncertainty?.low_confidence ? 1 : 0,
    forward: r.latency_breakdown_ms?.model_forward ?? null,
    f1: S.info[r.model]?.test_metrics?.macro_f1 ?? null,
  }));
  // 'align' becomes a class on th and td, so 'r.tech' right-aligns a column and hides it in Simple.
  const columns = [
    { key: 'name', label: 'Model', sortValue: (row) => row.order, render: (row) => modelCell(row.res) },
    { key: 'params', label: 'Params', align: 'r.tech', format: (x) => fmt.int(x), title: 'Trainable parameters of the stored weights (GET /models)' },
    { key: 'prediction', label: 'Predicts', sortValue: (row) => CLASSES.indexOf(row.prediction), render: (row) => predCell(row.res, actual) },
    { key: 'confidence', label: 'Confidence', align: 'r', render: (row) => confCell(row.res, thr), title: 'Probability of the predicted class' },
    {
      key: 'probs', align: 'cmp-probs-col', sort: false, render: (row) => probCell(row.res), title: 'P(Dropout), P(Enrolled), P(Graduate) stacked; hover for exact values',
      label: h('span.cmp-ph', 'Probabilities', h('span.cmp-ph-keys', CLASSES.map((c) => h('i', { title: c, style: { background: classColor(c) } })))),
    },
    { key: 'low', label: 'Flag', align: 'tech', num: false, render: (row) => flagCell(row.res, thr), title: `Low confidence: top probability below ${fmt.num(thr, 2)}, the threshold chosen on the validation split` },
    { key: 'forward', label: 'Forward', align: 'r.tech', format: (x) => fmt.ms(x), best: 'min', title: 'Forward pass of this request only; the shared encoding is not included' },
    {
      key: 'f1', label: 'Test macro-F1', align: 'r.tech', best: 'max', title: 'Macro-F1 on the held-out test set (GET /models); context, not a score for this student',
      render: (row) => bindTip(h('span.cmp-f1', fmt.num(row.f1, 3)), () => f1Tip(row.key)),
    },
  ];
  const wrap = sortableTable({
    columns, rows, compact: true,
    rowClass: (row) => [row.res.role === 'proposed' ? 'ours' : '', `cmp-row-${row.key}`, S.focus === row.key ? 'cmp-pinned' : ''].filter(Boolean).join(' '),
    onRowClick: (row) => togglePin(row.key),
  });
  wrap.classList.add('cmp-matrix');
  wrap.addEventListener('pointerover', (e) => {
    const tr = e.target.closest?.('tbody tr');
    const key = tr ? rowKey(tr) : null;
    if (key && !(hoverKeys?.size === 1 && hoverKeys.has(key))) setHover([key]);
  });
  wrap.addEventListener('pointerleave', () => { if (hoverKeys) setHover(null); });
  wrap.querySelector('thead')?.addEventListener('click', () => queueMicrotask(applyHighlight));
  el.pinSlot = h('div.cmp-pin-slot');
  el.f1Note = h('span', f1Context(results));
  return panel({
    title: 'Each model’s answer',
    sub: ['Hover a row to highlight that model everywhere; click to pin it.', h('span.tech', ' Headers sort.')],
    actions: [el.pinSlot, h('button.btn.btn-quiet.btn-sm.tech', { type: 'button', title: 'Download this table as CSV', onclick: exportCsv }, icon('download', 15), 'CSV')],
    flush: true,
    cls: 'cmp-matrix-panel',
    body: [wrap, h('div.cmp-cap',
      caption(null, [h('span.fig', 'Table 1'),
        h('span.simple-only', matrixSimple(results, v)),
        h('span.tech', ` ${matrixCaption(resp, v)} `, el.f1Note)],
      'POST /compare · GET /models (params, test_metrics) · GET /benchmarks (bootstrap)'))],
  });
}

// ------------------------------------------------------------------ Fig. 2: class probabilities
// One band per class, one lane per model. Bars and dots are drawn at p = 0 and moved with a CSS
// transform, so they glide from the previous student's value to the new one.
function probFigure(results, winner) {
  const W = 480;
  const labelW = 156;
  const valueW = 54;
  const top = 20;
  const laneH = 16;
  const gap = 12;
  const axisH = 30;
  const n = results.length;
  const bandH = n * laneH;
  const plotBottom = top + CLASSES.length * bandH + (CLASSES.length - 1) * gap + 4;
  const H = plotBottom + axisH;
  const thr = thresholdOf(results);
  const x = linear([0, 1], [labelW, W - valueW]);
  const x0 = x(0);
  const span = x(1) - x(0);
  const moves = [];
  const svg = chartSvg(W, H, { label: 'Class probabilities of each model' });
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  append(svg,
    s('g.grid', ticks.map((t) => s('line', { x1: x(t), x2: x(t), y1: top - 4, y2: plotBottom }))),
    s('g.axis',
      s('line', { x1: x(0), x2: x(1), y1: plotBottom, y2: plotBottom }),
      ticks.map((t) => s('text', { x: x(t), y: plotBottom + 15, 'text-anchor': 'middle' }, `${Math.round(t * 100)}%`))),
    s('text.label', { x: x(0.5), y: H - 1, 'text-anchor': 'middle' }, 'probability'));
  CLASSES.forEach((c, ci) => {
    const y0 = top + ci * (bandH + gap);
    const band = s('g');
    const voters = results.filter((r) => r.prediction === c);
    if (c === winner) append(band, s('rect', { x: labelW - 6, y: y0 - 3, width: W - valueW - labelW + 12, height: bandH + 6, rx: 2, fill: classSoft(c), opacity: 0.5 }));
    const label = s('text.cmp-band-label', { x: 0, y: y0 + bandH / 2, 'dominant-baseline': 'middle', style: { fontWeight: 700, fontSize: '12.5px', fill: classColor(c) } }, c);
    if (voters.length) {
      linkGroup(label, voters.map((r) => r.model));
      bindTip(label, () => h('div', h('b', c), h('div', `predicted by ${listText(voters.map((r) => r.model_name))}`)));
    }
    append(band, label);
    results.forEach((r, i) => {
      const y = y0 + i * laneH + laneH / 2;
      const p = r.probabilities[c];
      const isPred = r.prediction === c;
      const col = modelColor(r.model);
      const id = `${r.model}|${c}`;
      const from = shown.lane.get(id);
      shown.lane.set(id, p);
      const start = from ?? p;
      const bar = s('rect.cmp-glide', {
        x: x0, y: y - 1.1, width: span, height: 2.2, fill: col, opacity: 0.5,
        style: { transformOrigin: `${x0}px ${y}px`, transform: `scaleX(${start})` },
      });
      const dot = s('g.cmp-glide', { style: { transform: `translateX(${(start * span).toFixed(2)}px)` } },
        isPred && s('circle', { cx: x0, cy: y, r: 7, fill: 'none', stroke: HEX.ink, 'stroke-width': 1.3 }),
        s('circle', { cx: x0, cy: y, r: r.role === 'proposed' ? 4.8 : 4.2, fill: col, stroke: HEX.card, 'stroke-width': 1 }));
      if (from != null && from !== p) {
        moves.push(() => {
          bar.style.transform = `scaleX(${p})`;
          dot.style.transform = `translateX(${(p * span).toFixed(2)}px)`;
        });
      }
      const lane = s('g.cmp-lane', { 'data-model': r.model });
      append(lane,
        s('rect', { x: 70, y: y - laneH / 2, width: W - 70, height: laneH, fill: 'transparent', class: 'row-bg' }),
        s('text', { x: labelW - 12, y, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fontWeight: r.role === 'proposed' ? 600 : 400, fill: r.role === 'proposed' ? HEX.ink : HEX.ink2 } }, r.model_name),
        s('line', { x1: x(0), x2: x(1), y1: y, y2: y, stroke: HEX.rule, 'stroke-width': 1 }),
        bar,
        dot,
        // Simple prints only the predicted value per model; the others appear when the model
        // is highlighted (and in the tooltip).
        s('text.value', { class: isPred ? null : 'cmp-v-off', x: W, y, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fontWeight: isPred ? 700 : 400, fill: isPred ? HEX.ink : HEX.ink3 } }, pct(p)));
      lane.addEventListener('pointerenter', (e) => {
        lane.querySelector('.row-bg').setAttribute('fill', HEX.paper2);
        const u = r.uncertainty || {};
        tip.show(e, h('div',
          h('b', `${r.model_name} · P(${c})`),
          h('div.mono', `${pct(p)} (${fmt.num(p, 4)})`),
          h('div', isPred
            ? (u.low_confidence ? `Its prediction, but below the ${fmt.pct(thr, 0)} threshold: flagged.` : `Its prediction, at or above the ${fmt.pct(thr, 0)} threshold.`)
            : `Not its prediction (it says ${r.prediction}).`),
          h('div.small', 'Click to pin this model.')));
      });
      lane.addEventListener('pointermove', (e) => tip.move(e));
      lane.addEventListener('pointerleave', () => {
        lane.querySelector('.row-bg').setAttribute('fill', 'transparent');
        tip.hide();
      });
      linkModel(lane, r.model);
      append(band, lane);
    });
    append(svg, band);
  });
  append(svg,
    s('line', { x1: x(thr), x2: x(thr), y1: top - 12, y2: plotBottom, stroke: HEX.ink2, 'stroke-width': 1.2, 'stroke-dasharray': '4 3', 'pointer-events': 'none' }),
    s('text.label', { x: thr > 0.5 ? x(thr) - 5 : x(thr) + 5, y: top - 8, 'text-anchor': thr > 0.5 ? 'end' : 'start', style: { fill: HEX.ink2 } }, `${fmt.pct(thr, 0)} low-confidence threshold`));
  if (moves.length) afterPaint(() => moves.forEach((f) => f()));
  return svg;
}

function widestOf(results) {
  let widest = null;
  for (const c of CLASSES) {
    let lo = results[0];
    let hi = results[0];
    for (const r of results) {
      if (r.probabilities[c] < lo.probabilities[c]) lo = r;
      if (r.probabilities[c] > hi.probabilities[c]) hi = r;
    }
    const spread = hi.probabilities[c] - lo.probabilities[c];
    if (!widest || spread > widest.spread) widest = { c, lo, hi, spread };
  }
  return widest;
}

function probCaption(results) {
  const widest = widestOf(results);
  const thr = thresholdOf(results);
  const parts = [`One band per class, one lane per model; ringed dots are each model’s prediction. Dashed line: the ${fmt.pct(thr, 0)} (${fmt.num(thr, 2)}) low-confidence threshold, chosen on the validation split.`];
  if (widest && widest.spread >= 0.1) {
    parts.push(`Widest disagreement: P(${widest.c}) runs from ${pct(widest.lo.probabilities[widest.c])} (${widest.lo.model_name}) to ${pct(widest.hi.probabilities[widest.c])} (${widest.hi.model_name}).`);
  } else if (widest) {
    parts.push(`The models are close: no class probability differs by more than ${(widest.spread * 100).toFixed(1)} percentage points between them.`);
  }
  const low = results.filter((r) => r.uncertainty?.low_confidence);
  if (low.length) parts.push(`${listText(low.map((r) => r.model_name))} ${low.length > 1 ? 'have their ringed dots' : 'has its ringed dot'} left of the line, so ${low.length > 1 ? 'they are' : 'it is'} flagged.`);
  return parts.join(' ');
}

function probSimple(results) {
  const w = widestOf(results);
  if (!w) return '';
  if (w.spread >= 0.1) return `The models differ most about ${w.c}: from ${pct(w.lo.probabilities[w.c])} (${w.lo.model_name}) to ${pct(w.hi.probabilities[w.c])} (${w.hi.model_name}).`;
  return 'The models give this student almost the same probabilities.';
}

function modelLegend(results) {
  return h('div.legend.cmp-legend', results.map((r) => linkModel(h('span', { 'data-model': r.model, title: 'Hover to highlight, click to pin' },
    h('i', { style: { background: modelColor(r.model), borderRadius: '50%' } }), r.model_name), r.model)),
  h('span', s('svg', { viewBox: '0 0 14 14', width: 14, height: 14, 'aria-hidden': 'true' },
    s('circle', { cx: 7, cy: 7, r: 5.6, fill: 'none', stroke: HEX.ink, 'stroke-width': 1.3 }),
    s('circle', { cx: 7, cy: 7, r: 3, fill: HEX.ink4 })), 'ringed: that model’s prediction'));
}

function probPanel(resp) {
  const results = resp.results;
  const v = votesOf(results);
  return panel({
    title: 'Class probabilities',
    sub: 'Each lane is one model; the ringed dot is the class it picks',
    cls: 'cmp-fig-panel',
    body: [h('div.cmp-fig2', probFigure(results, v.winner)), modelLegend(results),
      caption(2, [h('span.simple-only', probSimple(results)), h('span.tech', probCaption(results))], 'POST /compare · results[].probabilities, uncertainty.threshold')],
  });
}

// ------------------------------------------------------------------ Fig. 3: latency
function latencyFigure(resp) {
  const results = resp.results;
  const W = 330;
  const labelW = 98;
  const valueW = 60;
  const rowH = 27;
  const bench = (r) => S.info[r.model]?.test_metrics?.latency_ms;
  const maxV = Math.max(0.05, ...results.map(fwdOf), ...results.map(bench).filter(Number.isFinite));
  const ticks = niceTicks(0, maxV * 1.08, 4);
  const domain = [0, Math.max(maxV * 1.08, ticks[ticks.length - 1] || maxV)];
  const items = results.map((r) => ({
    key: r.model, label: r.model_name, value: fwdOf(r), color: modelColor(r.model), strong: r.role === 'proposed',
    tip: () => {
      const b = bench(r);
      return h('div',
        h('b', `${r.model_name} · this request`),
        h('div.mono', `forward pass   ${fmt.ms(fwdOf(r))}`),
        h('div.mono', `+ encoding     ${fmt.ms(resp.input?.preprocessing_ms)} (shared)`),
        h('div.mono', `= latency_ms   ${fmt.ms(r.latency_ms)}`),
        h('hr'),
        Number.isFinite(b) && h('div', 'Offline benchmark median: ', h('span.mono', fmt.ms(b))),
        h('div.small', 'latency_ms counts the shared encoding for every model; it ran once.'));
    },
  }));
  const svg = hBars({
    items, width: W, rowHeight: rowH, labelWidth: labelW, valueWidth: valueW, domain,
    format: (x) => fmt.ms(x), tickFormat: (x) => (x === 0 ? '0 ms' : fmt.value(x)), tickCount: 4, // unit once, so short ranges do not crowd
    label: 'Forward-pass latency per model',
  });
  const x = linear(domain, [labelW, W - valueW]);
  const top = 4; // hBars geometry without an axis label
  results.forEach((r, i) => {
    const b = bench(r);
    if (!Number.isFinite(b)) return;
    const mid = top + i * rowH + rowH / 2;
    append(svg, s('line', { x1: x(b), x2: x(b), y1: mid - 10, y2: mid + 10, stroke: HEX.ink, 'stroke-width': 1.6, 'pointer-events': 'none' }));
  });
  svg.querySelectorAll('.bar-row').forEach((row, i) => {
    if (!results[i]) return;
    row.dataset.model = results[i].model;
    linkModel(row, results[i].model);
  });
  return svg;
}

function serverTimeBar(resp) {
  const inp = resp.input || {};
  const results = resp.results;
  const segs = [
    { label: 'Validation, once', v: inp.validation_ms || 0, color: HEX.rule2 },
    { label: 'Encoding, once', v: inp.preprocessing_ms || 0, color: HEX.ink4 },
    ...results.map((r) => ({ label: `${r.model_name} forward pass`, v: fwdOf(r), color: modelColor(r.model), model: r.model })),
  ];
  const fresh = results.filter((r) => r.explanation && !r.explanation.cached);
  const cached = results.filter((r) => r.explanation?.cached).length;
  const shapMs = fresh.reduce((a, r) => a + (r.explanation.explanation_ms || 0), 0);
  if (shapMs > 0) segs.push({ label: `SHAP for ${fmt.plural(fresh.length, 'model')}`, v: shapMs, color: HEX.ink3 });
  const known = segs.reduce((a, sg) => a + sg.v, 0);
  const total = Math.max(resp.server_ms || 0, known);
  // server_ms is stamped before FastAPI serialises the response, so JSON encoding is not in it.
  segs.push({ label: 'Other server work (model lock, fingerprint, result assembly)', v: Math.max(0, total - known), color: HEX.paper3 });
  const W = 330;
  const H = 22;
  const svg = chartSvg(W, H, { label: 'Composition of the server time' });
  let x0 = 0;
  for (const sg of segs) {
    const w = total > 0 ? (sg.v / total) * W : 0;
    if (w <= 0) continue;
    const rect = s('rect', { x: x0, y: 2, width: Math.max(0.6, w), height: H - 4, fill: sg.color, stroke: HEX.card, 'stroke-width': 0.6 });
    if (sg.model) rect.dataset.model = sg.model;
    rect.addEventListener('pointerenter', (e) => tip.show(e, h('div', h('b', sg.label), h('div.mono', `${fmt.ms(sg.v)} · ${fmt.pct(sg.v / total, 1)} of ${fmt.ms(total)}`))));
    rect.addEventListener('pointermove', (e) => tip.move(e));
    rect.addEventListener('pointerleave', () => tip.hide());
    append(svg, rect);
    x0 += w;
  }
  const fwdTotal = results.reduce((a, r) => a + fwdOf(r), 0);
  const legendItems = [
    { label: 'validation', v: inp.validation_ms || 0, swatch: h('i', { style: { background: HEX.rule2 } }) },
    { label: 'encoding', v: inp.preprocessing_ms || 0, swatch: h('i', { style: { background: HEX.ink4 } }) },
    { label: `${words(results.length)} forward passes`, v: fwdTotal, swatch: h('i.cmp-multi', results.map((r) => h('b', { style: { background: modelColor(r.model) } }))) },
  ];
  if (shapMs > 0) legendItems.push({ label: `SHAP${cached ? ` (${cached} cached)` : ''}`, v: shapMs, swatch: h('i', { style: { background: HEX.ink3 } }) });
  legendItems.push({ label: 'other', v: Math.max(0, total - known), swatch: h('i', { style: { background: HEX.paper3, boxShadow: `inset 0 0 0 1px ${HEX.rule2}` } }) });
  return h('div.cmp-server.tech',
    h('div.cmp-server-head', h('span', 'Where the server time went'), h('b.mono', fmt.ms(resp.server_ms))),
    svg,
    h('div.legend.cmp-legend.cmp-legend-sm', legendItems.map((it) => h('span', it.swatch, it.label, h('span.mono.cmp-legend-v', fmt.ms(it.v))))));
}

function latencyCaption(resp) {
  const rs = resp.results;
  const sorted = [...rs].sort((a, b) => fwdOf(a) - fwdOf(b));
  const fastest = sorted[0];
  const ours = rs.find((r) => r.role === 'proposed');
  const total = rs.reduce((a, r) => a + fwdOf(r), 0);
  const enc = resp.input?.preprocessing_ms || 0;
  const parts = [];
  if (ours && fastest) {
    if (ours === fastest) parts.push(`${ours.model_name} had the fastest forward pass (${fmt.ms(fwdOf(ours))}).`);
    else parts.push(`${ours.model_name}’s forward pass took ${fmt.ms(fwdOf(ours))}, ${(fwdOf(ours) / Math.max(1e-6, fwdOf(fastest))).toFixed(1)}× the fastest (${fastest.model_name}, ${fmt.ms(fwdOf(fastest))}).`);
  }
  parts.push(`The shared encoding ran once (${fmt.ms(enc)}), ${enc >= total ? 'longer than' : 'shorter than'} ${allOf(rs.length)} forward passes together (${fmt.ms(total)}).`);
  parts.push('Black ticks: the offline benchmark median for one student on one CPU thread. A single live call is noisier; Re-run to measure again.');
  return parts.join(' ');
}

function latencyPanel(resp) {
  return panel({
    title: 'Speed per model',
    sub: [h('span.simple-only', 'Time each model took on this student'), h('span.tech', 'Forward pass of this request per model; the shared encoding is measured once')],
    cls: 'cmp-fig-panel',
    body: [h('div.cmp-fig3', latencyFigure(resp)),
      h('div.legend.cmp-legend.cmp-legend-sm',
        h('span', h('i.cmp-multi', resp.results.map((r) => h('b', { style: { background: modelColor(r.model) } }))), 'this student'),
        h('span', h('i.cmp-tick-key'), h('span.simple-only', 'typical time (offline benchmark)'), h('span.tech', 'offline benchmark median'))),
      serverTimeBar(resp),
      caption(3, [h('span.simple-only', 'Shorter bars are faster; one live call is noisier than the offline benchmark.'), h('span.tech', latencyCaption(resp))],
        'POST /compare · latency_breakdown_ms, input, server_ms · GET /models test_metrics.latency_ms')],
  });
}

// ------------------------------------------------------------------ Fig. 4 + Table 2: SHAP
function contributionsOf(r) {
  const ex = r.explanation;
  const raw = ex?.all_contributions || ex?.per_class?.[ex?.target_class || r.prediction]?.contributions || {};
  return Object.entries(raw).filter(([, v]) => Number.isFinite(v)).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
}

function shapCard(r, domain, ranks, simple) {
  const ex = r.explanation;
  const cls = ex.target_class || r.prediction;
  const entries = contributionsOf(r);
  const shown6 = entries.slice(0, SHOWN);
  const sum = entries.reduce((a, [, v]) => a + v, 0);
  const items = shown6.map(([feature, value]) => ({
    key: feature, label: shortLabel(feature), value, color: value >= 0 ? classColor(cls) : NEGATIVE,
    tip: () => {
      const val = rawValue(feature);
      return h('div', h('b', feature),
        h('div', `This student: ${val.text}${val.label ? ` (${val.label})` : ''}`),
        h('div.mono', `φ = ${fmt.signed(value, 4)} on P(${cls})`),
        h('div', `${value >= 0 ? 'Raises' : 'Lowers'} ${r.model_name}’s P(${cls}); rank ${ranks.get(feature)} of ${entries.length}.`));
    },
  }));
  // Simple: no axis numbers and no φ values (they are in the tooltips); the bars keep one shared scale.
  const chart = hBars({
    items, width: 400, rowHeight: 23, labelWidth: 170, valueWidth: simple ? 12 : 56, domain, diverging: true, ticks: simple ? false : undefined,
    format: simple ? () => '' : (x) => fmt.signed(x, 3), tickFormat: (x) => fmt.signed(x, 2), tickCount: 4, label: `Top SHAP fields for ${r.model_name}`,
  });
  chart.querySelectorAll('.bar-row').forEach((row, i) => {
    if (!shown6[i]) return;
    row.dataset.feature = shown6[i][0];
    linkFeature(row, shown6[i][0]);
  });
  const gapNote = !simple && Number.isFinite(ex.base_value)
    ? h('div.cmp-shap-eq',
      h('span', `base ${fmt.num(ex.base_value, 3)} + Σφ ${fmt.signed(sum, 3)} = `, h('b', fmt.num(ex.base_value + sum, 3))),
      h('span.muted', `model ${fmt.num(ex.predicted_probability ?? r.probabilities[cls], 3)}`))
    : null;
  return h('article.cmp-shap-card', { 'data-model': r.model },
    h('header.cmp-shap-head',
      h('i.cmp-swatch', { style: { background: modelColor(r.model) } }),
      h('b', r.model_name),
      simple ? [h('span.muted', 'why'), classBadge(cls)] : [h('span.muted', 'explains'), h(`b.c-${cls}`, `P(${cls})`)],
      h('span.spacer'),
      !simple && (ex.cached ? h('span.tag.outline', { title: `Served from the explanation cache (first computed in ${fmt.ms(ex.explanation_ms)})` }, 'cached') : h('span.mono.small.muted', fmt.ms(ex.explanation_ms)))),
    chart,
    gapNote);
}

function shapLegend(classes, simple) {
  return h('div.legend.cmp-legend',
    classes.map((c) => h('span', h('i', { style: { background: classColor(c) } }), simple ? `towards ${c}` : `raises P(${c})`)),
    h('span', h('i', { style: { background: NEGATIVE } }), simple ? 'away from the model’s answer' : 'lowers it'));
}

function guideCard(results, simple) {
  const method = results[0]?.explanation?.method || 'Expected Gradients (SHAP) on P(class)';
  const classes = [...new Set(results.map((r) => r.explanation?.target_class || r.prediction))];
  if (simple) {
    return h('article.cmp-shap-card.cmp-guide',
      h('h4', 'How to read these panels'),
      shapLegend(classes, true),
      h('p', 'Each panel shows the six details that mattered most for that model. Longer bars mattered more; all panels share one scale.'));
  }
  return h('article.cmp-shap-card.cmp-guide',
    h('h4', 'Reading these panels'),
    shapLegend(classes, false),
    h('p', 'Each panel explains that model’s own predicted class. ',
      classes.length > 1 ? 'The models predict different classes here, so a field can push one model towards one outcome and another model towards a different one. ' : '',
      'All panels share one axis, so bar lengths compare across models.'),
    h('p', `Under each panel: the base value (the model’s average P(class) on the SHAP background) plus the sum of all ${fieldCount(results)} contributions, next to the model’s real output. The gap is the approximation error.`),
    h('p.cmp-method', method, '.'));
}

function guideNote(results, simple) {
  const method = results[0]?.explanation?.method;
  const classes = [...new Set(results.map((r) => r.explanation?.target_class || r.prediction))];
  return h('div.cmp-shap-foot', shapLegend(classes, simple), !simple && method && h('p.cmp-method', method, '.'));
}

function overlapRows(results) {
  const perModel = new Map();
  for (const r of results) {
    const entries = contributionsOf(r);
    const map = new Map(entries.map(([f, v], i) => [f, { rank: i + 1, value: v }]));
    perModel.set(r.model, { entries, map, cls: r.explanation?.target_class || r.prediction, name: r.model_name });
  }
  const union = new Set();
  perModel.forEach((m) => m.entries.slice(0, TOP_K).forEach(([f]) => union.add(f)));
  return [...union].map((feature) => {
    const row = { feature, label: shortLabel(feature), ranks: {}, inTop: 0, meanAbs: 0, total: fieldCount(results) };
    let sumAbs = 0;
    for (const r of results) {
      const m = perModel.get(r.model);
      const hit = m.map.get(feature);
      row.ranks[r.model] = hit || null;
      row[r.model] = hit && hit.rank <= TOP_K ? hit.rank : null;
      if (hit && hit.rank <= TOP_K) row.inTop += 1;
      sumAbs += Math.abs(hit?.value || 0);
    }
    row.meanAbs = sumAbs / results.length;
    return row;
  });
}

// Simple shows the fields that at least two models rank in their top 8 (or the six strongest
// when fewer are shared); a button shows them all.
function overlapPick(rows, showAll) {
  if (showAll) return rows;
  const shared = rows.filter((r) => r.inTop >= 2);
  if (shared.length >= 4) return shared;
  return [...rows].sort((a, b) => b.meanAbs - a.meanAbs).slice(0, Math.max(6, shared.length));
}

function rankCell(r, row) {
  const hit = row.ranks[r.model];
  const cls = r.explanation?.target_class || r.prediction;
  const tipNode = () => h('div', h('b', `${r.model_name} · ${row.label}`),
    hit ? h('div.mono', `rank ${hit.rank} of ${row.total} · φ = ${fmt.signed(hit.value, 4)}`) : h('div', 'No contribution reported.'),
    hit && h('div', `${hit.value >= 0 ? 'raises' : 'lowers'} P(${cls})${hit.rank > TOP_K ? `; outside its top ${TOP_K}` : ''}`));
  if (!hit || hit.rank > TOP_K) return bindTip(h('span.cmp-rank.is-out', { 'aria-label': `not in the top ${TOP_K}` }), tipNode);
  const t = 1 - (hit.rank - 1) / TOP_K;
  const bg = mix(HEX.card, HEX.ink3, 0.06 + 0.4 * t);
  return bindTip(h('span.cmp-rank', { style: { background: bg } },
    String(hit.rank), h('small', hit.value >= 0 ? '+' : MINUS)), tipNode);
}

function overlapCaption(results, rows) {
  const n = results.length;
  const shared = rows.filter((r) => r.inTop === n).sort((a, b) => b.meanAbs - a.meanAbs);
  const parts = [];
  if (shared.length) parts.push(`${capital(words(shared.length))} field${shared.length > 1 ? 's are' : ' is'} in the top ${TOP_K} of ${allOf(n)} models: ${listText(shared.map((r) => r.label))}.`);
  else parts.push(`No field is in the top ${TOP_K} of every model.`);
  const ours = results.find((r) => r.role === 'proposed');
  if (ours && n > 1) {
    const top = (r) => new Set(contributionsOf(r).slice(0, TOP_K).map(([f]) => f));
    const mine = top(ours);
    const overlaps = results.filter((r) => r !== ours).map((r) => {
      const other = top(r);
      return { r, k: [...mine].filter((f) => other.has(f)).length };
    }).sort((a, b) => b.k - a.k);
    parts.push(`${ours.model_name} shares ${listText(overlaps.map((o) => `${o.k} with ${o.r.model_name}`))} of its top ${TOP_K}.`);
  }
  const classes = [...new Set(results.map((r) => r.explanation?.target_class || r.prediction))];
  if (classes.length > 1) parts.push('Ranks compare what each model leans on, but signs are relative to each model’s own predicted class.');
  return parts.join(' ');
}

function overlapSimple(results, rows) {
  const n = results.length;
  const shared = rows.filter((r) => r.inTop === n).sort((a, b) => b.meanAbs - a.meanAbs);
  return shared.length
    ? `${allOf(n) === 'both' ? 'Both' : `All ${words(n)}`} models rank ${listText(shared.map((r) => r.label))} among their top ${TOP_K}.`
    : `No field is in the top ${TOP_K} of every model.`;
}

function overlapTable(results, rows) {
  const columns = [
    {
      key: 'label', label: 'Field', render: (row) => {
        const val = rawValue(row.feature);
        const f = S.fields?.get(row.feature);
        const valueText = `${val.text}${val.label ? ` · ${val.label}` : ''}`;
        return h('div.cmp-feat', { 'data-feat': row.feature, title: `${row.feature} = ${valueText}` },
          h('span.cmp-feat-name', row.label),
          h('span.cmp-feat-val', valueText),
          f?.short ? h('span.cmp-group.tech', f.short) : null);
      },
    },
    ...results.map((r) => ({
      key: r.model, align: 'c', sortValue: (row) => (row[r.model] == null ? -1 : 100 - row[r.model]),
      label: h('span.cmp-colhead', { title: `${r.model_name}: rank among ${fieldCount(results)} fields for P(${r.explanation?.target_class || r.prediction})` }, h('i.cmp-swatch', { style: { background: modelColor(r.model) } }), ABBR[r.model] || r.model_name),
      render: (row) => rankCell(r, row),
    })),
    { key: 'inTop', label: `In top ${TOP_K}`, align: 'c', format: (x) => `${x}/${results.length}`, title: `Number of models with this field in their top ${TOP_K}` },
    { key: 'meanAbs', label: 'Mean |φ|', align: 'r.tech', format: (x) => fmt.num(x, 3), title: 'Mean absolute SHAP over the models (each for its own predicted class)' },
  ];
  const wrap = sortableTable({ columns, rows, compact: true, initialSort: { key: 'meanAbs', dir: 'desc' } });
  wrap.classList.add('cmp-overlap');
  wrap.addEventListener('pointerover', (e) => {
    const name = e.target.closest?.('tbody tr')?.querySelector('[data-feat]')?.dataset.feat;
    if (name && name !== hoverFeature) {
      hoverFeature = name;
      applyFeature();
    }
  });
  wrap.addEventListener('pointerleave', () => {
    if (hoverFeature) {
      hoverFeature = null;
      applyFeature();
    }
  });
  return wrap;
}

function shapOff() {
  return h('section.panel.cmp-shap-off',
    h('div.cmp-shap-off-body',
      icon('eye', 26),
      h('div',
        h('b', 'Explanations are off'),
        h('p', h('span.simple-only', 'Turn them on to see which details of this student each model relied on.'),
          h('span.tech', `Turn on SHAP to compute Expected Gradients attributions for each selected model on this student, then compare their top ${SHOWN} fields side by side and see which fields every model relies on. It takes longer than a plain comparison; repeated runs on the same student are served from the cache.`))),
      h('button.btn', { type: 'button', title: 'Shortcut: E', onclick: () => setExplain(true) }, icon('eye', 16), explainLabel())));
}

function renderShap() {
  const holder = el.shapHolder;
  if (!holder) return;
  hoverFeature = null;
  const simple = !isDetail();
  const resp = S.out?.resp;
  const has = resp?.results?.length && resp.results.every((r) => r.explanation);
  const head = [
    h('h2.section', 'Do the models rely on the same fields?'),
    h('p.section-lede',
      h('span.simple-only', 'Which details of this student pushed each model towards its answer?'),
      h('span.tech', 'SHAP attributions (Expected Gradients) for every selected model, computed live on this student. Hover a bar or a table row to find that field in every panel.')),
  ];
  if (!S.explain) {
    mount(holder, head, shapOff());
    return;
  }
  if (!has) {
    mount(holder, head, S.error && !S.busy
      ? emptyState('alert', 'No explanations yet', 'The last comparison failed. Fix the record, then press Re-run.')
      : h('div.cmp-shap-grid', Array.from({ length: 6 }, () => skeleton(196))));
    return;
  }
  const results = resp.results;
  const ranks = new Map(results.map((r) => [r.model, new Map(contributionsOf(r).map(([f], i) => [f, i + 1]))]));
  const maxAbs = Math.max(1e-6, ...results.flatMap((r) => contributionsOf(r).slice(0, SHOWN).map(([, v]) => Math.abs(v))));
  const tick = niceTicks(0, maxAbs, 3);
  const lim = Math.max(maxAbs, tick[tick.length - 1] || maxAbs) * 1.04;
  const domain = [-lim, lim];
  const cards = results.map((r) => shapCard(r, domain, ranks.get(r.model), simple));
  if (cards.length % 2 === 1) cards.push(guideCard(results, simple));
  const shapMs = results.filter((r) => !r.explanation.cached).reduce((a, r) => a + (r.explanation.explanation_ms || 0), 0);
  const cachedN = results.filter((r) => r.explanation.cached).length;
  const allRows = overlapRows(results);
  const showAll = S.overlapAll ?? !simple;
  const rows = overlapPick(allRows, showAll);
  const toggle = overlapPick(allRows, false).length < allRows.length
    ? h('button.btn.btn-quiet.btn-sm', { type: 'button', 'aria-pressed': String(showAll), onclick: () => { S.overlapAll = !showAll; renderShap(); } },
      icon(showAll ? 'minus' : 'plus', 14), showAll ? 'Shared fields only' : `All ${allRows.length} fields`)
    : null;
  mount(holder, head,
    panel({
      title: `Top ${SHOWN} fields per model`,
      sub: [h('span.simple-only', 'Hover a bar to find that field in every panel'), h('span.tech', 'Each model explains its own predicted class; all panels share one axis')],
      cls: 'cmp-shap-panel',
      body: [h('div.cmp-shap-grid', cards),
        results.length % 2 === 0 ? guideNote(results, simple) : null,
        caption(4, [h('span.simple-only', 'A field that appears in several panels matters to several models.'),
          h('span.tech', `${SHOWN} largest |φ| of ${fieldCount(results)} per model. Bars to the right raise that model’s probability for its predicted class; grey-blue bars lower it. A field that appears in several panels drives several models.`)],
        `POST /compare · explain: true, top_k: ${TOP_K} · ${cachedN === results.length
          ? `${allOf(cachedN)} served from the explanation cache`
          : `${fmt.ms(shapMs)} computed${cachedN ? `, ${cachedN} from cache` : ''}`}`)],
    }),
    panel({
      title: 'Do the models look at the same things?',
      sub: [h('span.simple-only', `Rank of each field for each model (1 = mattered most); blank = not in its top ${TOP_K}`),
        h('span.tech', `Rank of each field among the ${fieldCount(results)} for every model; blank = outside that model’s top ${TOP_K}`)],
      actions: toggle ? [toggle] : null,
      flush: true,
      cls: 'cmp-overlap-panel',
      body: [overlapTable(results, rows), h('div.cmp-cap', caption(null, [h('span.fig', 'Table 2'),
        h('span.simple-only', overlapSimple(results, allRows)),
        h('span.tech', ` ${overlapCaption(results, allRows)} Union of the ${words(results.length)} top-${TOP_K} lists${showAll ? '' : ` (${rows.length} of ${allRows.length} shown)`}, sorted by mean |φ|; darker = higher rank.`)],
      'POST /compare · results[].explanation.all_contributions'))],
    }));
  applyHighlight();
}

// ------------------------------------------------------------------ API call (Detailed only)
function apiPanel() {
  const call = S.error ? S.errorCall : S.out ? { body: S.out.body, status: 200, response: S.out.resp, ms: S.out.ms } : null;
  if (!call) return null;
  const body = h('div.cmp-api-body');
  const fill = () => {
    const curl = `curl -X POST ${location.origin}/compare -H "Content-Type: application/json" -d '${JSON.stringify(call.body)}'`;
    mount(body,
      h('div.row',
        h('span.small.muted', 'Exactly what the browser sent and received. The page holds no model; every number above comes from this response, GET /models and GET /benchmarks.'),
        h('span.spacer'),
        h('button.btn.btn-sm', { type: 'button', onclick: async () => { if (await copyText(curl)) toast('curl command copied.', 'ok'); } }, icon('copy', 15), 'Copy as curl')),
      h('div.grid-2.cmp-api-grid',
        h('div', h('div.micro', 'Request body'), jsonView(call.body, { maxHeight: 360 })),
        h('div', h('div.micro', 'Response body'), jsonView(call.response ?? null, { maxHeight: 360 }))));
  };
  const details = h('details.panel.cmp-api.tech', { open: S.apiOpen || null },
    h('summary',
      h('span.cmp-api-title', 'Request and response'),
      h('span.code-ref', 'POST /compare'),
      h(`span.tag.outline.cmp-vtag.${call.status === 200 ? 'is-ok' : 'is-bad'}`, `HTTP ${call.status || 'no answer'}`),
      h('span.small.muted', `round trip ${fmt.ms(call.ms)}${call.response?.server_ms != null ? ` · server ${fmt.ms(call.response.server_ms)}` : ''}`)),
    body);
  details.addEventListener('toggle', () => {
    S.apiOpen = details.open;
    if (details.open && !body.firstChild) fill();
  });
  if (S.apiOpen) fill();
  return details;
}

// ------------------------------------------------------------------ results
function resultsSkeleton() {
  return [
    h('div.panel.cmp-skel', skeleton(178)),
    h('div.panel.cmp-skel', skeleton(250)),
    h('div.cmp-figs', h('div.panel.cmp-skel', skeleton(300)), h('div.panel.cmp-skel', skeleton(300))),
  ];
}

function renderResults() {
  el.results.classList.toggle('is-stale', !!S.error && !!S.out);
  if (!S.out) {
    mount(el.results, S.error
      ? h('section.panel', emptyState('alert', 'No comparison yet', 'The record could not be compared. Fix it in 01 Predict, then come back or press Re-run.'))
      : resultsSkeleton(), el.shapHolder);
    renderShap();
    mount(el.apiHolder, apiPanel());
    return;
  }
  const resp = S.out.resp;
  const verdict = verdictPanel(resp);
  const figs = h('div.cmp-figs', probPanel(resp), latencyPanel(resp));
  mount(el.results,
    verdict,
    matrixPanel(resp),
    figs,
    el.shapHolder);
  pageTabs(el.results, [
    { id: 'answers', label: 'The five answers', from: verdict },
    { id: 'chances', label: 'Chances and speed', from: figs },
    { id: 'reasons', label: 'Reasons (SHAP)', from: el.shapHolder },
  ], { key: 'compare' });
  renderShap();
  mount(el.apiHolder, apiPanel());
  applyHighlight();
}

function loadBenchmarks() {
  store.need('benchmarks').then((b) => {
    S.bench = b;
    S.benchError = null;
    trustMemo = { id: null, value: null };
    renderTrust();
    if (el.f1Note && S.out) el.f1Note.textContent = f1Context(S.out.resp.results);
  }).catch((err) => {
    S.benchError = err;
    renderTrust();
    if (el.f1Note && S.out) el.f1Note.textContent = f1Context(S.out.resp.results);
  });
}

// ------------------------------------------------------------------ params, keys
function applyParams(params) {
  if (!params || !S.ready) return false;
  let changed = false;
  const sample = params.get('sample');
  if (sample) {
    const found = S.samples.students.find((st) => st.id === sample);
    if (!found) {
      S.sampleNote = `There is no demo student called “${sample}”. Showing the current record instead. Known ids: ${S.samples.students.map((st) => st.id).join(', ')}.`;
    } else {
      S.sampleNote = null;
      const src = store.source;
      if (!(src?.id === found.id && !src.edited)) {
        store.setRecord(found.record, sourceFromSample(found), 'compare');
        changed = true;
      }
    }
  }
  const explain = params.get('explain');
  if (explain === '1' || explain === '0') {
    const on = explain === '1';
    if (on !== S.explain) {
      S.explain = on;
      changed = true;
    }
  }
  const models = params.get('models');
  if (models) {
    const keys = models.split(',').map((k) => k.trim()).filter((k) => S.info[k]);
    if (keys.length >= 2) {
      const next = new Set(keys);
      const same = next.size === S.selected.size && [...next].every((k) => S.selected.has(k));
      if (!same) {
        S.selected = next;
        changed = true;
      }
    }
  }
  const focus = params.get('focus');
  if (focus && S.info[focus] && S.selected.has(focus)) S.focus = focus;
  return changed;
}

function onKey(evt) {
  if (!S.ready || !ctxRef?.isActive()) return;
  if ((evt.ctrlKey || evt.metaKey) && evt.key === 'Enter') {
    evt.preventDefault();
    run();
    return;
  }
  if (typingTarget(evt) || evt.ctrlKey || evt.metaKey || evt.altKey) return;
  if (evt.key === 'e' || evt.key === 'E') {
    evt.preventDefault();
    setExplain(!S.explain);
  } else if (evt.key === 'Escape' && S.focus) {
    S.focus = null;
    applyHighlight();
  }
}

// Fig. 1 and Fig. 4 change geometry with the level; everything else switches through CSS.
function onDetailChange() {
  if (!S.ready) return;
  tip.hide();
  renderTrust();
  renderShap();
}

// ------------------------------------------------------------------ mount
function head(actions) {
  return pageHead({
    title: 'Same student, five models',
    lede: [
      h('span.simple-only', 'One student record goes to SG-FusionNet (ours) and four baselines; compare their answers side by side.'),
      h('span.tech', 'The record is validated and encoded once; SG-FusionNet and the four Lab 3 baselines then score that identical tensor, so any difference below comes from the models, not from the input.'),
    ],
    actions,
  });
}

async function init(root) {
  mount(root, head(), skeleton(116), h('div', { style: { height: '16px' } }), resultsSkeleton());
  let models;
  let samples;
  let schema;
  try {
    [models, samples, schema] = await Promise.all([store.need('models'), store.need('samples'), store.need('schema')]);
  } catch (err) {
    mount(root, head(), errorAlert(err, {
      title: 'The models or demo students could not be loaded',
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => init(root) }, icon('refresh', 15), 'Try again')],
    }));
    return false;
  }
  S.models = models.models || [];
  S.info = Object.fromEntries(S.models.map((m) => [m.key, m]));
  S.threshold = models.low_confidence_threshold ?? schema.low_confidence_threshold ?? 0.6;
  S.samples = { ...samples, students: samples.students || [] };
  S.schema = schema;
  S.fields = fieldIndex(schema);
  S.selected = new Set(MODEL_KEYS.filter((k) => S.info[k]));
  if (S.selected.size < 2) {
    mount(root, head(), alertBox({ kind: 'error', title: 'Fewer than two models are loaded', message: 'GET /models lists fewer than two models, so there is nothing to compare.' }));
    return false;
  }

  el.notice = h('div.cmp-notices', { 'aria-live': 'polite' });
  el.results = h('div.cmp-results');
  el.shapHolder = h('div.cmp-shap-holder');
  el.apiHolder = h('div.cmp-api-holder');
  mount(root,
    head([h('span.small.muted.cmp-keys.tech', h('kbd', 'Ctrl'), ' + ', h('kbd', 'Enter'), ' re-runs · ', h('kbd', 'E'), ' toggles SHAP · ', h('kbd', 'Esc'), ' unpins')]),
    buildToolbar(),
    el.notice,
    el.results,
    el.apiHolder);
  S.ready = true;

  applyParams(ctxRef.params);
  if (!store.record || !Object.keys(store.record).length) {
    const first = S.samples.students[0];
    if (first) store.setRecord(first.record, sourceFromSample(first), 'compare');
  }
  renderToolbar();
  renderNotices();
  renderResults();
  if (!el.bound) {
    el.bound = true;
    store.on('record', ({ origin }) => {
      if (origin === 'compare' || !S.ready) return;
      renderToolbar();
      if (ctxRef.isActive()) runSoon();
      else S.stale = true;
    });
    document.addEventListener('keydown', onKey);
    window.addEventListener('detailchange', onDetailChange);
  }
  loadBenchmarks();
  await run();
  return true;
}

export default {
  async mount(root, ctx) {
    ctxRef = ctx;
    root.classList.add('cmp-page');
    await init(root);
  },

  show(params) {
    if (!S.ready) return;
    const changed = applyParams(params);
    renderToolbar();
    renderNotices();
    if (S.benchError && !S.bench) loadBenchmarks();
    if (changed || S.stale) run();
    else applyHighlight();
  },

  hide() {
    tip.hide();
    hoverKeys = null;
    hoverFeature = null;
    applyHighlight();
    applyFeature();
  },
};
