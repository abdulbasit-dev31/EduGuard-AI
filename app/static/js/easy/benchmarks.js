// How good is it?: the test students one by one (what really happened, and what an AI said),
// one honest comparison with the other AIs, and the mistakes. Every number is read from
// GET /benchmarks. The comparison uses the average of five training runs, because one run can be
// lucky; the hover text gives the single run.

import { h, mount, fmt, segmented, isDetail, HEX, CLASSES, MODEL_SHORT, classColor } from '../dom.js';
import { store } from '../store.js';
import { EASY_WORDS, EXPERT_WORDS, testStudent, truthline } from '../truthline.js';
import { MOOD, ROBOT, robot } from './art.js';
import { MODEL_HELP, OURS, WORDS, modelName, card, easyHead, helpDot, labelOf, loadInto, outcomeIcon, people, studentFace, term } from './kit.js';

const of100 = (x) => Math.round(x * 100);

// Two ways to ask "which AI is best?". The note is written from the numbers, so it stays true.
const QUESTIONS = [
  { value: 'macro_f1', label: 'Fair score', tip: 'Fair score|All three results count the same, even if one group is small. Experts call it Macro-F1.' },
  { value: 'accuracy', label: 'Right answers', tip: 'Right answers|Out of 100 students, how many did the AI get right?' },
];

const S = { b: null, q: 'macro_f1', shown: OURS };
const el = {};
let ctx = null;

const head = (facts) => easyHead('How good is it?', ['We tested it on ', term('664 real students', WORDS.test), ' it had never seen.'], facts);

function scoreCard(ours) {
  const right = of100(ours.metrics.accuracy);
  return card({ cls: 'ez-score' },
    h('p.ez-huge', 'Right for ', h('span', String(right)), ' of 100'),
    people([
      { n: right, color: HEX.Graduate, tip: `Right answer|${right} of every 100 students.` },
      { n: 100 - right, color: HEX.rule2, tip: `Wrong answer|${100 - right} of every 100 students.` },
    ], { columns: 25, label: `${right} of 100 people are coloured`, size: 19 }),
    h('p.ez-say', 'Use it to notice students early, not to judge them.'));
}

// The chart like a forecast: each point is one test student. Click a point to open the student.
function truthCard() {
  el.truth = truthline({
    bench: S.b, words: isDetail() ? EXPERT_WORDS : EASY_WORDS, height: 196,
    onOpen: (i) => {
      const st = testStudent(S.b.test_set, i);
      store.setRecord(st.record, st.source, 'truthline');
      ctx.navigate('predict');
    },
  });
  el.truth.on(({ model }) => {
    S.shown = model;
    el.race?.querySelectorAll('[data-model]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.model === model)));
  });
  return card({
    title: 'What really happened, and what the AI said', cls: 'ez-truthcard',
    tip: 'Two lines|Each point is one of the 664 students the AI never saw. The thick green-blue line is what really happened, the thin orange line is what the AI said. Where they lie on top of each other, the AI was right.',
  }, el.truth.node);
}

// A method that is not a neural network, measured by cross-validation: an honest reference point.
function classical() {
  const best = Math.max(...(S.b.final_training?.classical || []).map((r) => r[S.q]));
  return best > 0 ? `A classic method that is not deep learning (gradient boosting) reaches about ${fmt.num(best * 100, 0)}.` : '';
}

// The same comparison for the one training run that each AI uses in this app.
function singleRun() {
  const one = (m) => m.metrics[S.q];
  const best = S.b.models.reduce((a, b) => (one(b) > one(a) ? b : a));
  const ours = S.b.models.find((m) => m.key === OURS);
  if (best.key === OURS) return 'In the single run used in this app, ours is first too.';
  const gap = S.q === 'accuracy' ? `${Math.round((one(best) - one(ours)) * S.b.test_rows)} more of the ${S.b.test_rows} students right`
    : `${fmt.num((one(best) - one(ours)) * 100, 1)} points more`;
  return `In the single run used in this app, ${MODEL_SHORT[best.key]} got ${gap}.`;
}

function drawRace() {
  const q = QUESTIONS.find((x) => x.value === S.q);
  const rows = S.b.models.map((m) => ({ m, v: m.seed_robustness[`${S.q}_mean`] })).sort((a, b) => b.v - a.v);
  const place = rows.findIndex((r) => r.m.key === OURS) + 1;
  const ours = rows[place - 1];
  const gap = (a, b) => Math.abs(a - b) * 100;
  const note = place === 1
    ? `Ours is first here${gap(ours.v, rows[1].v) < 1 ? ', but only just' : ''}.`
    : `Ours is number ${place} here, ${fmt.num(gap(rows[0].v, ours.v), 1)} points behind the first.`;
  mount(el.race,
    h('div.ez-rows', rows.map(({ m, v }) => {
      const mine = m.key === OURS;
      return h(`button.ez-row.ez-pick${mine ? '.mine' : ''}`, {
        type: 'button', 'data-model': m.key, 'aria-pressed': String(m.key === S.shown), onclick: () => el.truth?.setModel(m.key),
        'data-tip': `${MODEL_HELP[m.key].split('|')[0]}|${MODEL_HELP[m.key].split('|')[1] || ''} Click to see its answers in the chart.`,
      },
        h('span.name', robot(ROBOT[m.key], { size: 24, star: mine }), modelName(m.key)),
        h('span.ez-bar', h('i', { style: { width: `${v * 100}%`, background: mine ? HEX.accent : HEX.ink4 } })),
        h('b.v', fmt.num(v * 100, 1)));
    })),
    h('p.ez-say', note, ' ', helpDot(`${q.tip} Every AI was trained five times; this is the average. ${singleRun()} ${classical()}`)));
}

function groupCard(ours) {
  const rows = CLASSES.map((c) => ours.per_class.find((p) => p.class === c));
  const hardest = rows.reduce((a, b) => (b.recall < a.recall ? b : a));
  return card({ title: 'Which students does it find?', tip: 'Which students does it find?|We take 100 students of each group and count how many the AI recognised.' },
    h('div.ez-rows', rows.map((r) => h(`div.ez-row.o-${r.class}`, { tabindex: '0', 'data-tip': `${labelOf(r.class)}|Of every 100 students in this group, the AI recognised ${of100(r.recall)}.` },
      h('span.name', outcomeIcon(r.class, 19), labelOf(r.class)),
      h('span.ez-bar', h('i', { style: { width: `${r.recall * 100}%`, background: HEX[r.class] } })),
      h('b.v', String(of100(r.recall)))))),
    h('p.ez-say', 'Found out of every 100. ', h('b', labelOf(hardest.class)), ' is the hardest group, for every AI we tried.'));
}

function sureCard(samples) {
  const { probabilities, predicted, actual } = S.b.test_set;
  const line = S.b.low_confidence_threshold;
  const part = { sure: { n: 0, right: 0 }, unsure: { n: 0, right: 0 } };
  probabilities[OURS].forEach((p, i) => {
    const top = Math.max(...p);
    const k = top >= line ? part.sure : part.unsure;
    k.n += 1;
    if (CLASSES[predicted ? predicted[OURS][i] : p.indexOf(top)] === actual[i]) k.right += 1;
  });
  const fact = (k, title, tip) => h('div.ez-fact', { 'data-tip': tip, tabindex: '0' }, h('b', `${of100(k.right / k.n)} of 100`), h('span', title));
  const wrong = S.b.failure_cases.map((c) => ({ ...c, id: `failure-${c.case}`, record: samples.students.find((st) => st.id === `failure-${c.case}`)?.record })).filter((c) => c.record);
  return card({ title: 'Does it know when it is not sure?', tip: 'Not sure|Below 60% the AI says "Not sure", so that a person looks at the student.' },
    h('div.ez-two',
      fact(part.sure, 'right when it is sure', `When it is sure|This was the case for ${part.sure.n} of the 664 test students.`),
      fact(part.unsure, 'right when it is not sure', `When it is not sure|This was the case for ${part.unsure.n} of the 664 test students.`)),
    h('div.ez-wrong', { 'data-tip': 'Mistakes|The AI was sure about these five, and still wrong. The ring shows what really happened. Click a face to look at the student.' }, h('span', 'Five students it got wrong:'),
      wrong.map((c) => h('button', {
        type: 'button', 'aria-label': `Mistake ${c.case}: it said ${labelOf(c.predicted)}, but really ${labelOf(c.actual)}`,
        'data-tip': `It said “${labelOf(c.predicted)}”|But really: ${labelOf(c.actual)}. Click to look at this student.`,
        onclick: () => ctx.navigate('predict', { sample: c.id }),
      }, studentFace(c.record, { id: c.id }, { size: 38, mood: MOOD[c.actual], ring: classColor(c.actual) })))));
}

export default {
  async mount(root, context) {
    ctx = context;
    let samples;
    [S.b, samples] = await loadInto(root, head, ['benchmarks', 'samples']);
    const ours = S.b.models.find((m) => m.key === OURS);
    el.race = h('div');
    const pick = segmented(QUESTIONS.map((q) => ({ value: q.value, label: q.label })), S.q, (v) => { S.q = v; drawRace(); }, { label: 'Which question?' });
    pick.querySelectorAll('button').forEach((b, i) => b.setAttribute('data-tip', QUESTIONS[i].tip));
    const m = ours.metrics;
    const runs = ours.seed_robustness;
    mount(root, head([
      ['Accuracy', fmt.num(m.accuracy)],
      ['Macro-F1', fmt.num(m.macro_f1)],
      ['ROC-AUC', fmt.num(m.roc_auc_ovr)],
      ['5 runs', `${fmt.num(runs.macro_f1_mean)} ± ${fmt.num(runs.macro_f1_std)}`],
    ]),
      h('div.ez-bench-top', truthCard(), card({ title: 'Our AI and four others', right: pick, cls: 'ez-racecard' }, el.race)),
      h('div.ez-bench-bottom', scoreCard(ours), groupCard(ours), sureCard(samples)));
    drawRace();
  },
};
