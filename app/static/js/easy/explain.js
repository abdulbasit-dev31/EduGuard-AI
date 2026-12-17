// Explainable AI: why the AI gives this answer to this student, what it looks at in general,
// and checks of the reasons themselves.
//
// The left card is the live SHAP explanation of POST /predict: the average answer plus the
// effect of every group is the answer. The rest is GET /dataset (src/dataset_analysis.py),
// worked out with the same code for the 664 test students.

import { h, mount, fmt, icon, panel, toast, errorAlert, skeleton, sortableTable, CLASSES } from '../dom.js';
import { api } from '../api.js';
import { store, fieldIndex } from '../store.js';
import { MOOD } from './art.js';
import { GROUPS, OURS, OUTCOME, card, currentStudent, easyHead, fieldWords, labelOf, loadInto, reasons, studentFace, studentName, studentStrip } from './kit.js';

const SHOWN = 5; // groups drawn one by one; the other three are added together
const of100 = (x) => Math.round(x * 100);
const signed = (p) => (p > 0 ? `+${p}` : p < 0 ? `−${-p}` : '0');

const S = { schema: null, samples: null, fields: null, why: null, record: {}, source: null, seq: 0, stale: false };
const el = {};
let ctx = null;

const head = () => easyHead('Explainable AI', 'An AI should say why. Choose a student and follow the reasons.');

// ------------------------------------------------------------------ this student
// The path from the average answer to this student's answer, in whole points. "Everything
// else" takes the rounding, so the numbers on screen always add up.
function path(res) {
  const part = res.explanation.per_class[res.prediction];
  const all = reasons(S.schema, S.fields, S.record, part.contributions, 8);
  const start = of100(part.base_value);
  const end = of100(part.probability);
  const steps = all.slice(0, SHOWN).map((g) => ({ ...g, points: of100(g.value) }));
  steps.push({
    label: 'Everything else', icon: 'plus', text: all.slice(SHOWN).map((g) => g.label).join(', '),
    points: end - start - steps.reduce((sum, g) => sum + g.points, 0),
  });
  let at = start;
  for (const g of steps) {
    g.from = at;
    at += g.points;
    g.to = at;
  }
  return { start, end, steps };
}

function drawWhy(res) {
  const c = res.prediction;
  const { start, end, steps } = path(res);
  const ends = steps.flatMap((g) => [g.from, g.to]);
  const lo = Math.min(0, ...ends);
  const hi = Math.max(100, ...ends);
  const x = (p) => ((p - lo) / (hi - lo)) * 100;
  const track = (a, b, cls) => h('span.ez-track', h(`i.${cls}`, { style: { left: `${x(Math.min(a, b))}%`, width: `${Math.max(0.6, Math.abs(x(b) - x(a)))}%` } }));
  const row = (cls, pic, label, text, bar, value, tip) => h(`li.${cls}`, { 'data-tip': tip, tabindex: '0' },
    h('span.pic', pic), h('div', h('b', label), text && h('span', text)), bar, h('b.v', value));
  const name = studentName(S.source);
  const effect = (g) => (g.points === 0 ? `Hardly changes the chance of “${labelOf(c)}”.`
    : `${g.points < 0 ? 'Lowers' : 'Raises'} the chance of “${labelOf(c)}” from ${g.from} to ${g.to} out of 100.`);
  el.why.className = `ez-card ez-whycard o-${c}`;
  mount(el.why,
    h('header.ez-card-head', h('h2', 'Why “', h('span.said', OUTCOME[c].headline), `” for ${name}?`,
      res.uncertainty?.low_confidence && h('span.ez-unsure', { 'data-tip': 'Not sure|The chance is below 60 of 100, so a person should decide.', tabindex: '0' }, icon('alert', 15), 'Not sure')), h('p', 'Chance, out of 100')),
    h('ol.ez-way',
      row('end', icon('users', 17), 'An average student', null, track(0, start, 'base'), String(start),
        `The start: ${start} of 100|The AI judged 100 past students. On average it gave “${labelOf(c)}” this chance.`),
      steps.map((g) => row(g.points < 0 ? 'less' : 'more', icon(g.icon, 17), g.label, g.text, track(g.from, g.to, g.points < 0 ? 'less' : 'more'), signed(g.points),
        `${g.label}: ${signed(g.points)}|${effect(g)}`)),
      row('end', studentFace(S.record, S.source, { size: 30, mood: MOOD[c] }), name, null, track(0, end, 'more'), String(end),
        `The answer: ${end} of 100|The average student plus all the reasons gives the chance of “${labelOf(c)}” for this student.`)));
  drawTables(res);
}

// ------------------------------------------------------------------ all students
function general() {
  const groups = [...S.why.groups].sort((a, b) => b.shap - a.shap);
  const top = groups[0];
  return card({ title: 'What matters most to our AI?', tip: `Points|How far each group moves the answer, up or down, on average over the ${S.why.students} test students.` },
    h('div.ez-rows', groups.map((g) => h('a.ez-row', { href: `#/features?group=${encodeURIComponent(g.short)}`, 'data-tip': `${GROUPS[g.short].label}|Moves the answer by about ${of100(g.shap)} points out of 100 on average. Click to see its details.` },
      h('span.name', icon(GROUPS[g.short].icon, 18), GROUPS[g.short].label),
      h('span.ez-bar', h('i', { style: { width: `${(g.shap / top.shap) * 100}%` } })),
      h('b.v', String(of100(g.shap)))))),
    h('p.ez-say', `Top reason for ${of100(top.strongest_for)} of 100 students: ${GROUPS[top.short].label.toLowerCase()}.`));
}

function proofs() {
  const { adds_up: sum, deletion: hide, stability: twice } = S.why;
  const tile = (pic, title, say, tip, cls) => h(`div.ez-proof.${cls}`, { 'data-tip': tip, tabindex: '0' }, h('span.pic', icon(pic, 20)), h('div', h('b', title), h('p', say)));
  return h('div.ez-proofs',
    tile('ok', 'The sum is right', `All reasons together give the answer. Biggest gap: ${fmt.num(sum.largest * 100, 1)} points.`,
      `Check 1|We added up the reasons for all ${S.why.students} test students and compared the sum with the answer of the AI.`, 'good'),
    tile('ok', 'The reasons matter', `Hide the top ${hide.groups_removed}: ${of100(hide.strongest)} points less. Hide any ${hide.groups_removed}: only ${of100(hide.random)} less.`,
      'Check 2|If a reason matters, the answer must change when we hide it. Hidden details were replaced with those of other students.', 'good'),
    tile('ok', 'The reasons are steady', `Asked twice: for ${of100(twice.same_strongest_group)} of 100 students the top reason is the same.`,
      'Check 3|The second time, the AI compared each student with 100 other past students.', 'good'),
    tile('alert', 'A reason is not a cause', 'It shows what the AI looked at, not why a student left.',
      'Remember|Unpaid fees may be a sign of money trouble at home. Only a talk with the student can tell.', 'warn'));
}

// ------------------------------------------------------------------ expert view only
function drawTables(res) {
  const per = res.explanation.per_class;
  const rows = S.schema.groups.flatMap((g) => g.fields.map((f) => ({
    name: f.name, group: g.short, value: S.record[f.name], ...Object.fromEntries(CLASSES.map((c) => [c, per[c].contributions[f.name]])),
  })));
  const columns = [
    { key: 'name', label: 'Feature', render: (r) => h('span', { title: fieldWords(r.name).tip }, r.name) },
    { key: 'group', label: 'Group' },
    { key: 'value', label: 'Value', align: 'r', sort: false, format: fmt.value },
    ...CLASSES.map((c) => ({ key: c, label: `SHAP, P(${c})`, align: 'r', sortValue: (r) => Math.abs(r[c]), format: (v) => fmt.signed(v, 4) })),
  ];
  const total = (c) => Object.values(per[c].contributions).reduce((a, b) => a + b, 0);
  const { agreement, stability, deletion: hide, adds_up: sum } = S.why;
  const check = (name, how, result) => h('tr', h('th', { scope: 'row' }, name), h('td', how), h('td.num', result));
  mount(el.tech,
    panel({
      title: `All ${rows.length} SHAP values of this student`, sub: `${res.explanation.method}. Click a column to sort by size.`, flush: true,
      body: sortableTable({ columns, rows, compact: true, initialSort: { key: res.prediction, dir: 'desc' } }),
      foot: h('span', CLASSES.map((c) => `${c}: base ${fmt.num(per[c].base_value)} ${fmt.signed(total(c))} = ${fmt.num(per[c].base_value + total(c))}, model ${fmt.num(per[c].probability)}`).join(' · ')),
    }),
    panel({
      title: 'Checks of the explanations', sub: `${S.why.students} test students, ${S.why.background_rows} background rows, ${S.why.path_steps} path points. Written by src/dataset_analysis.py.`, flush: true,
      body: h('div.table-wrap', h('table.table.compact',
        h('thead', h('tr', h('th', 'Property'), h('th', 'How it was measured'), h('th', 'Result'))),
        h('tbody',
          check('Completeness', '|base value + sum of SHAP values − probability|, all three classes', `mean ${fmt.num(sum.mean, 4)}, max ${fmt.num(sum.largest, 4)}`),
          check('Faithfulness', `Mean drop of P(predicted class) when ${hide.groups_removed} of the 8 groups are replaced with background values: strongest / random / weakest`, `${fmt.num(hide.strongest)} / ${fmt.num(hide.random)} / ${fmt.num(hide.weakest)}`),
          check('Stability', 'Second background sample with another seed: mean correlation of the 8 group values; same strongest group', `r = ${fmt.num(stability.correlation)}; ${fmt.pct(stability.same_strongest_group)}`),
          check('Second method', `Permutation importance, ${agreement.permutation_repeats} shuffles: rank correlation over the 36 features (the top three groups are the same)`, `ρ = ${fmt.num(agreement.rank_correlation_permutation, 2)}`),
          check('Second estimator', 'GradientSHAP of the Lab 4 evaluation: rank correlation over the 36 features', `ρ = ${fmt.num(agreement.rank_correlation_lab4_gradientshap, 4)}`)))),
    }));
}

// ------------------------------------------------------------------ page
async function ask() {
  const seq = ++S.seq;
  ({ record: S.record, source: S.source } = currentStudent(S.samples));
  if (!el.why.firstChild) mount(el.why, skeleton(290));
  el.why.classList.add('busy');
  try {
    const res = await api.post('/predict', { model: OURS, record: S.record, explain: true, top_k: 36 });
    if (seq === S.seq) drawWhy(res);
  } catch (err) {
    if (seq !== S.seq) return;
    el.why.className = 'ez-card ez-whycard';
    mount(el.why, errorAlert(err, { actions: [h('button.btn.btn-sm', { type: 'button', onclick: ask }, icon('refresh', 15), 'Try again')] }));
  }
}

export default {
  async mount(root, context) {
    ctx = context;
    let data;
    [S.schema, S.samples, data] = await loadInto(root, head, ['schema', 'samples', 'dataset']);
    S.fields = fieldIndex(S.schema);
    S.why = data.explanations;
    const strip = studentStrip(S.samples, (err) => toast(err.message, 'error'));
    el.why = h('section.ez-card.ez-whycard', { 'aria-live': 'polite' });
    el.tech = h('div.tech.ez-tech');
    mount(root, head(), strip.node, h('div.ez-explain', el.why, general()), proofs(), el.tech);
    strip.sync();
    store.on('record', () => {
      if (ctx.isActive()) ask();
      else S.stale = true;
    });
    ask();
  },

  show() {
    if (S.stale) ask();
    S.stale = false;
  },
};
