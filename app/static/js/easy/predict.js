// Check a student: choose someone, change the details, read the answer and the reasons.
//
// Every change asks POST /predict. While a slider moves the reasons are left out, so the
// answer follows the finger; on release the full answer with SHAP reasons replaces it.

import { h, mount, fmt, icon, toast, errorAlert, HEX, classColor } from '../dom.js';
import { api } from '../api.js';
import { store, fieldIndex } from '../store.js';
import { AGE, SEMS, semFields, sliderDefs, toNumber, withChange } from '../whatif.js';
import {
  OURS, OUTCOME, WORDS, actualOf, avatar, card, chances, currentStudent, describe, easyHead, exampleStudents, loadInto,
  outcomeIcon, outcomeTag, randomStudent, sourceOf, studentName, sureWord, truthLine,
} from './kit.js';

const SWITCHES = [
  { name: 'Tuition fees up to date', label: 'Fees paid on time', tip: 'Fees paid on time|Has the student paid the university fees by the due date?' },
  { name: 'Scholarship holder', label: 'Has a scholarship', tip: 'Scholarship|Does the student get money to help with studies?' },
  { name: 'Debtor', label: 'Owes money', tip: 'Owes money|Does the student still owe money to the university?' },
];
const REASONS = 5;

const S = { fields: null, samples: null, record: {}, source: null, seq: 0, fast: false, again: false, result: null, stale: false };
const el = { sliders: new Map(), switches: new Map() };
let ctx = null;

const head = () => easyHead('Check a student', 'Pick a student. The computer says what will probably happen, and why.');

// ------------------------------------------------------------------ the student
function use(record, source, { ask = true, tell = true } = {}) {
  S.record = { ...record };
  S.source = source;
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

function exampleGrid() {
  el.examples = exampleStudents(S.samples).map((st) => h('button.ez-person', {
    type: 'button', 'data-id': st.id, 'aria-pressed': 'false',
    'data-tip': `${st.name}|A real student from the past. ${describe(S.fields, st.record, semFields('1st').approved)} and ${describe(S.fields, st.record, semFields('2nd').approved).replace('Passed ', '')}.`,
    onclick: () => use(st.record, sourceOf(st)),
  }, avatar(36), h('span', h('b', st.name), h('small', st.note))));
  return h('div.ez-people-grid', el.examples);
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
  const semester = (sem) => {
    const f = semFields(sem);
    const n = sem === '1st' ? 1 : 2;
    return h('div',
      h('h3', `Semester ${n}`),
      slider(f.approved, 'Units passed', `Units passed|How many subjects the student passed in semester ${n}. Drag to change it.`),
      slider(f.grade, 'Average grade', `Average grade|Average mark in semester ${n}, out of 20. 10 is a pass.`));
  };
  return [
    h('div.ez-sems', SEMS.map(semester)),
    h('hr.ez-rule'),
    h('div.ez-switches', SWITCHES.map(({ name, label, tip }) => {
      const state = h('span.yn');
      const b = h('button.ez-switch', { type: 'button', 'aria-pressed': 'false', 'data-tip': tip, onclick: () => change(name, toNumber(S.record[name]) === 1 ? 0 : 1, true) }, label, state);
      el.switches.set(name, { b, state });
      return b;
    })),
    slider(AGE, 'Age when starting', 'Age|How old the student was on the first day.'),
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
    w.row.setAttribute('data-tip', def.enabled ? w.tip : def.kind === 'grade' ? 'Average grade|Nothing was passed, so there is no grade yet. Raise "Units passed" first.' : 'Units passed|The student took no units in this semester.');
  }
  for (const [name, { b, state }] of el.switches) {
    const on = toNumber(S.record[name]) === 1;
    b.setAttribute('aria-pressed', String(on));
    state.textContent = on ? 'Yes' : 'No';
  }
  for (const b of el.examples) b.setAttribute('aria-pressed', String(!S.source?.edited && S.source?.id === b.dataset.id));
  el.who.textContent = studentName(S.source);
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
    if (result.explanation) drawReasons(result);
    else el.why.style.opacity = '.45';
  } catch (err) {
    if (seq !== S.seq) return;
    S.result = null;
    el.answer.className = 'ez-card';
    mount(el.answer, errorAlert(err, { actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => run() }, icon('refresh', 15), 'Try again')] }));
    mount(el.why);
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
  const low = !!res.uncertainty?.low_confidence;
  const odd = (res.warnings || []).filter((w) => w.code !== 'rare_category');
  el.answer.className = `ez-card ez-answer o-${res.prediction}`;
  mount(el.answer,
    h('div.ez-answer-top', { 'aria-live': 'polite' },
      h('div.ez-answer-pic', { 'data-tip': OUTCOME[res.prediction].tip }, outcomeIcon(res.prediction, 46)),
      h('div',
        h('p.who', studentName(S.source)),
        h('p.big', OUTCOME[res.prediction].headline),
        h('p.advice', low ? 'The computer is not sure. A person should decide.' : OUTCOME[res.prediction].advice)),
      h('div.ez-sure', { 'data-tip': WORDS.sure, tabindex: '0' }, h('b', fmt.pct(res.confidence, 0)), h('span', sureWord(res.confidence, low)))),
    h('div.ez-answer-body',
      chances(res.probabilities, res.prediction),
      odd.length > 0 && h('div.ez-note', { 'data-tip': `Why unusual?|${odd[0].message}`, tabindex: '0' }, icon('alert', 19), h('span', 'This student is very different from the students the computer learned from. Be careful with this answer.')),
      truthLine(actualOf(S.source), res.prediction)));
}

function drawReasons(res) {
  const top = res.prediction;
  const list = Object.entries(res.explanation.per_class[top].contributions)
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, REASONS);
  const largest = Math.abs(list[0]?.value) || 1;
  el.why.style.opacity = '';
  mount(el.why,
    h('div.ez-reasons', list.map(({ name, value }) => {
      const towards = value >= 0;
      const size = Math.abs(value);
      const word = size >= 0.1 ? 'Big effect' : size >= 0.04 ? 'Medium effect' : 'Small effect';
      const help = S.fields.get(name)?.help || '';
      return h(`div.ez-reason.o-${top}${towards ? '' : '.away'}`, {
        tabindex: '0',
        'data-tip': `${word}|${towards ? 'Raises' : 'Lowers'} the chance of ${top} by about ${fmt.pct(size, 0)}. ${help}`,
      },
      h('span.arrow', icon(towards ? 'up' : 'down', 17)),
      h('span', describe(S.fields, S.record, name)),
      h('span', h('small', word), h('span.ez-bar', h('i', { style: { width: `${(size / largest) * 100}%`, background: towards ? classColor(top) : HEX.ink4 } }))));
    })),
    h('hr.ez-rule'),
    h('div.ez-key',
      h('span', h('i', { style: { background: classColor(top) } }), `makes ${top} more likely`),
      h('span', h('i', { style: { background: HEX.ink4 } }), `makes ${top} less likely`)));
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
    S.fields = fieldIndex(schema);
    S.samples = samples;
    el.answer = h('section.ez-card', { style: { minHeight: '240px' } });
    el.why = h('div', { style: { minHeight: '220px' } });
    el.who = h('span');
    const surprise = h('button.btn', {
      type: 'button', 'data-tip': 'Surprise me|Takes one real student out of the 664 test students.',
      onclick: async () => {
        try {
          const st = await randomStudent();
          use(st.record, st.source);
        } catch (err) { toast(err.message, 'error'); }
      },
    }, icon('dice', 17), 'Surprise me');
    mount(root, head(),
      h('div.ez-check',
        h('div.ez-stack',
          card({ step: '1', title: 'Choose a student', right: surprise }, exampleGrid()),
          card({ step: '2', title: 'Change the details', tip: 'Change the details|Move a slider or press a switch. The answer changes at once.', sub: ['Now showing: ', el.who] }, detailsForm())),
        h('div.ez-stack',
          el.answer,
          card({
            title: 'Why did it say this?', tip: 'Why?|The five details of this student that pushed the answer the most.',
            right: h('a.btn', { href: '#/compare', 'data-tip': 'Ask all 5 models|See what four other models say about this same student.' }, icon('scale', 17), 'Ask all 5 models'),
          }, el.why))),
      h('p.ez-more', 'Three possible results: ', outcomeTag('Dropout'), ' ', outcomeTag('Enrolled'), ' ', outcomeTag('Graduate'),
        '. For all 36 details, open the ', h('a', { href: '#/predict?panel=all', 'data-expert': '' }, 'expert view'), '.'));
    store.on('record', ({ record, source, origin }) => {
      if (origin === 'easy-predict') return;
      use(record, source, { ask: ctx.isActive(), tell: false });
      S.stale = !ctx.isActive();
    });
    const now = currentStudent(samples);
    use(now.record, now.source, { ask: false, tell: !store.record });
    if (!applyParams(ctx.params)) run();
  },

  show(params) {
    const asked = applyParams(params);
    if (S.stale && !asked) run();
    S.stale = false;
  },
};
