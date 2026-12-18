// Check a student: choose a face, read the answer and the three main reasons, change something.
//
// Every change asks POST /predict. While a slider moves the reasons are left out, so the
// answer follows the finger; on release the full answer with SHAP reasons replaces it.

import { h, mount, fmt, icon, toast, errorAlert, classColor, isDetail, selectCtl } from '../dom.js';
import { api } from '../api.js';
import { store, fieldIndex } from '../store.js';
import { AGE, SEMS, semFields, sliderDefs, toNumber, withChange } from '../whatif.js';
import { MOOD } from './art.js';
import {
  OURS, OUTCOME, actualOf, card, chances, currentStudent, easyHead, exampleStudents, helpDot, loadInto,
  outcomeIcon, reasons, sourceOf, studentFace, studentName, studentStrip, sureRing, truthLine,
} from './kit.js';

const SWITCHES = [
  { name: 'Tuition fees up to date', label: 'Fees paid on time', tip: 'Fees paid on time|Has the student paid the university fees by the due date?' },
  { name: 'Scholarship holder', label: 'Has a scholarship', tip: 'Scholarship|Does the student get money to help with studies?' },
  { name: 'Debtor', label: 'Owes money', tip: 'Owes money|Does the student still owe money to the university?' },
];

const S = { fields: null, schema: null, samples: null, record: {}, source: null, original: null, seq: 0, fast: false, again: false, result: null, stale: false };
const el = { sliders: new Map(), switches: new Map() };
let ctx = null;

const head = (facts) => easyHead('Check a student', 'Click a student. The AI says what may happen, and why.', facts);

// ------------------------------------------------------------------ the student
function use(record, source, { ask = true, tell = true } = {}) {
  S.record = { ...record };
  S.source = source;
  S.original = source?.edited ? null : { record: { ...record }, source };
  if (tell) store.setRecord(S.record, S.source, 'easy-predict');
  drawDetails();
  if (ask) run();
}

function change(name, value, final) {
  S.record = withChange(S.fields, S.record, name, value);
  S.source = S.source ? { ...S.source, edited: true } : null;
  store.setRecord(S.record, S.source, 'easy-predict');
  drawDetails();
  if (final) run();
  else runFast();
}

function slider(name, label, tip) {
  const id = `ez-${name.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}`;
  const out = h('output', { for: id });
  const range = h('input', { type: 'range', id });
  range.addEventListener('input', () => change(name, Number(range.value), false));
  range.addEventListener('change', () => change(name, Number(range.value), true));
  const row = h('div.ez-slider', { 'data-tip': tip }, h('div.ez-slider-top', h('label', { for: id }, label), out), range);
  el.sliders.set(name, { row, range, out, tip });
  return row;
}

function detailsForm() {
  const passed = (sem, n) => slider(semFields(sem).approved, `Subjects passed, semester ${n}`, `Subjects passed|How many subjects the student passed in semester ${n}. Drag to change it.`);
  const grade = (sem, n) => slider(semFields(sem).grade, `Average grade, semester ${n}`, `Average grade|Average mark in semester ${n}, out of 20. 10 is a pass.`);
  return [
    SEMS.map((sem, i) => passed(sem, i + 1)),
    h('div.ez-switches', SWITCHES.map(({ name, label, tip }) => {
      const state = h('span.yn');
      const b = h('button.ez-switch', { type: 'button', 'aria-pressed': 'false', 'data-tip': tip, onclick: () => change(name, toNumber(S.record[name]) === 1 ? 0 : 1, true) }, label, state);
      el.switches.set(name, { b, state });
      return b;
    })),
    h('details.ez-extra', h('summary', 'Grades and age'),
      SEMS.map((sem, i) => grade(sem, i + 1)),
      slider(AGE, 'Age when starting', 'Age|How old the student was on the first day.')),
  ];
}

function valueText(def) {
  if (def.kind === 'passed') return `${fmt.value(def.value)} of ${def.enrolled}`;
  if (def.kind === 'grade') return def.value > 0 ? `${fmt.value(def.value)} / 20` : 'none';
  return `${fmt.value(def.value)} years`;
}

function drawDetails() {
  const defs = sliderDefs(S.record);
  for (const [name, w] of el.sliders) {
    const def = defs.get(name);
    const value = def.value ?? def.min;
    Object.assign(w.range, { min: String(def.min), max: String(def.max), step: String(def.step), disabled: !def.enabled });
    w.range.value = String(value);
    w.range.style.setProperty('--p', `${((value - def.min) / (def.max - def.min || 1)) * 100}%`);
    w.out.textContent = valueText(def);
    w.row.classList.toggle('off', !def.enabled);
    w.row.setAttribute('data-tip', def.enabled ? w.tip : def.kind === 'grade' ? 'Average grade|Nothing was passed, so there is no grade yet. Raise "Subjects passed" first.' : 'Subjects passed|The student took no subjects in this semester.');
  }
  for (const [name, { b, state }] of el.switches) {
    const on = toNumber(S.record[name]) === 1;
    b.setAttribute('aria-pressed', String(on));
    state.textContent = on ? 'Yes' : 'No';
  }
  el.undo.hidden = !(S.source?.edited && S.original);
}

// ------------------------------------------------------------------ the answer
async function run({ explain = true } = {}) {
  const seq = ++S.seq;
  if (explain) S.again = false; // a waiting quick run must not replace the full answer
  el.answer.classList.add('busy');
  try {
    const result = await api.post('/predict', { model: OURS, record: S.record, explain, top_k: 36 }, { quiet: !explain });
    if (seq !== S.seq) return;
    S.result = result;
    drawAnswer(result);
  } catch (err) {
    if (seq !== S.seq) return;
    S.result = null;
    el.answer.className = 'ez-card';
    mount(el.answer, errorAlert(err, { actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => run() }, icon('refresh', 15), 'Try again')] }));
  } finally {
    if (seq === S.seq) el.answer.classList.remove('busy');
  }
}

async function runFast() {
  if (S.fast) {
    S.again = true;
    return;
  }
  S.fast = true;
  try {
    await run({ explain: false });
  } finally {
    S.fast = false;
    if (S.again) {
      S.again = false;
      runFast();
    }
  }
}

function drawAnswer(res) {
  const top = res.prediction;
  const low = !!res.uncertainty?.low_confidence;
  const odd = (res.warnings || []).filter((w) => w.code !== 'rare_category');
  el.answer.className = `ez-card ez-answer o-${top}`;
  if (res.explanation) el.why = whyList(res);
  else if (el.why) el.why.style.opacity = '.4';
  mount(el.answer,
    h('div.ez-answer-top', { 'aria-live': 'polite' },
      h('div.ez-answer-pic', { 'data-tip': OUTCOME[top].tip }, studentFace(S.record, S.source, { size: 92, mood: MOOD[top], ring: classColor(top) }), h('span', outcomeIcon(top, 20))),
      h('div',
        h('p.who', studentName(S.source)),
        h('p.big', OUTCOME[top].headline),
        h('p.advice', low ? 'The AI is not sure. A person should decide.' : OUTCOME[top].advice)),
      sureRing(res.confidence, low, classColor(top))),
    h('div.ez-answer-body',
      h('div', h('h2', 'Chances'), chances(res.probabilities, top)),
      h('div', h('h2', 'Why?', helpDot('Why?|The three groups of details that pushed this answer the most. Experts call the method SHAP.'), h('a.ez-all', { href: '#/explain', 'data-tip': 'All reasons|Follow every reason for this student, step by step.' }, 'See all reasons')), el.why)),
    h('div.ez-answer-foot',
      odd.length > 0
        ? h('p.ez-note', { 'data-tip': `Why unusual?|${odd[0].message}`, tabindex: '0' }, icon('alert', 18), 'Very different from the students the AI learned from. Be careful.')
        : truthLine(actualOf(S.source), top) || h('p.ez-truth', { 'data-tip': 'Just a guess|The AI compares this student with 3,096 students from the past.', tabindex: '0' }, icon('info', 18), 'This is a guess. A person should make the final decision.'),
      isDetail() && h('span.ez-ms', { 'data-tip': 'Time|Time of this answer in the server: checking, encoding, the model and SHAP.', tabindex: '0' }, `${fmt.num(res.latency_ms, 0)} ms`),
      h('a.btn', { href: '#/compare', 'data-tip': 'Ask 5 AIs|See what four other AIs say about this same student.' }, icon('scale', 17), 'Ask 5 AIs')));
}

// Expert view only: type any value into any of the 36 fields and send it as it is. A wrong
// value comes back as a clear message (HTTP 422), never as a crash.
function valueTester() {
  const names = S.schema.groups.flatMap((g) => g.fields.map((f) => f.name));
  const field = selectCtl(names.map((n) => ({ value: n, label: n })), 'Age at enrollment', null, { 'aria-label': 'Field' });
  const value = h('input.input', { type: 'text', value: '120', 'aria-label': 'Value', size: 7 });
  const out = h('p.ez-tester-out', { 'aria-live': 'polite' }, 'Try 120, 95 or abc.');
  const send = async () => {
    const record = { ...S.record, [field.value]: value.value };
    try {
      const res = await api.post('/predict', { model: OURS, record, explain: false });
      const warn = (res.warnings || [])[0];
      mount(out, h('b.ok', 'HTTP 200'), ` · ${res.prediction}, P = ${fmt.num(res.confidence, 2)}`, warn ? ` · warning: ${warn.message}` : '');
    } catch (err) {
      mount(out, h('b.bad', `HTTP ${err.status || '–'} ${err.code || ''}`), ' · ', err.issues?.[0]?.message || err.message);
    }
  };
  value.addEventListener('keydown', (evt) => { if (evt.key === 'Enter') send(); });
  return h('details.ez-tester-box',
    h('summary', { 'data-tip': 'Any value|Sends this student with one value changed, exactly as typed. Wrong values come back as a clear message.' }, 'Type any value'),
    h('div.ez-tester', field, value, h('button.btn.btn-sm', { type: 'button', onclick: send }, 'Send'), out));
}

// The three groups of details with the largest effect, each as one sentence.
function whyList(res) {
  const list = reasons(S.schema, S.fields, S.record, res.explanation.per_class[res.prediction].contributions);
  return h('ul.ez-why', list.map(({ label, icon: pic, value, text }) => {
    const size = Math.abs(value);
    const word = value < 0 ? 'Speaks against it' : size >= 0.1 ? 'Strong reason' : size >= 0.04 ? 'Medium reason' : 'Weak reason';
    return h(value < 0 ? 'li.away' : 'li', { tabindex: '0', 'data-tip': `${word}|${value < 0 ? 'Lowers' : 'Raises'} the chance of "${OUTCOME[res.prediction].label}" by about ${Math.round(size * 100)} points out of 100.` },
      h('span.pic', icon(pic, 18)), h('div', h('b', label), h('span', text)), h('small', icon(value < 0 ? 'down' : 'up', 15), word));
  }));
}

// ------------------------------------------------------------------ page
function applyParams(params) {
  const wanted = params?.get('sample');
  const sample = wanted && S.samples.students.find((st) => st.id === wanted);
  if (!sample || (S.source?.id === sample.id && !S.source.edited)) return false;
  const known = exampleStudents(S.samples).find((st) => st.id === wanted);
  use(sample.record, sourceOf(known || { ...sample, name: 'A student it got wrong', row: sample.source_row }));
  return true;
}

export default {
  async mount(root, context) {
    ctx = context;
    const [schema, samples] = await loadInto(root, head, ['schema', 'samples']);
    S.schema = schema;
    S.fields = fieldIndex(schema);
    S.samples = samples;
    const strip = studentStrip(samples, (err) => toast(err.message, 'error'));
    el.answer = h('section.ez-card.ez-answer', { style: { minHeight: '340px' } });
    el.undo = h('button.btn.btn-sm', { type: 'button', hidden: true, 'data-tip': 'Undo|Puts this student back to how they were.', onclick: () => use(S.original.record, S.original.source) }, icon('refresh', 15), 'Undo');
    mount(root, head([
      ['Model', 'SG-FusionNet'],
      ['Not sure', `max P < ${fmt.num(schema.low_confidence_threshold ?? 0.6, 2)}`],
      ['Why', 'SHAP'],
      ['API', 'POST /predict'],
    ]), strip.node,
      h('div.ez-check', el.answer,
        card({ title: 'What if…?', tip: 'What if?|Change something and watch the answer change.', right: el.undo }, detailsForm(), isDetail() && valueTester())));
    store.on('record', ({ record, source, origin }) => {
      if (origin === 'easy-predict') return;
      use(record, source, { ask: ctx.isActive(), tell: false });
      S.stale = !ctx.isActive();
    });
    const now = currentStudent(samples);
    use(now.record, now.source, { ask: false, tell: !store.record });
    strip.sync();
    if (!applyParams(ctx.params)) run();
  },

  show(params) {
    const asked = applyParams(params);
    if (S.stale && !asked) run();
    S.stale = false;
  },
};
