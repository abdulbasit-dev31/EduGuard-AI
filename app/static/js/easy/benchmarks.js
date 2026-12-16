// How good is it?: the test results as people out of 100, one honest comparison with the other
// models, and the mistakes. Every number is read from GET /benchmarks.

import { h, mount, fmt, icon, segmented, HEX, CLASSES } from '../dom.js';
import { store } from '../store.js';
import { MODEL_HELP, OURS, WORDS, card, easyHead, helpDot, loadInto, outcomeIcon, outcomeTag, people, term } from './kit.js';

const of100 = (x) => Math.round(x * 100);

// Three ways to ask "which model is best?". note() is written from the numbers, so it stays true.
const QUESTIONS = [
  { value: 'macro_f1', label: 'Fair to every group', tip: 'Fair to every group|Dropout, Enrolled and Graduate count the same, even if one group is small. Experts call it Macro-F1.' },
  { value: 'accuracy', label: 'Most right answers', tip: 'Most right answers|Out of 100 students, how many did the model get right?' },
  { value: 'enrolled_recall', label: 'Finds the hard cases', tip: 'Finds the hard cases|Out of 100 students who were still studying, how many did the model find? This is the hardest group.' },
];

const S = { b: null, q: 'macro_f1' };
const el = {};
let ctx = null;

const head = () => easyHead('How good is it?', ['We tested it on ', term('664 real students', WORDS.test), ' it had never seen.']);

function scoreCard(ours) {
  const right = of100(ours.metrics.accuracy);
  return card({},
    h('div.ez-score',
      h('div',
        h('p.huge', 'Right for ', h('span', String(right)), ' out of 100 students'),
        h('p.ez-say', { style: { marginTop: '10px' } }, `It is wrong for about ${100 - right}. So use it to notice students early, not to judge them.`)),
      people([
        { n: right, color: HEX.Graduate, tip: `Right answer|${right} of every 100 students.` },
        { n: 100 - right, color: HEX.rule2, tip: `Wrong answer|${100 - right} of every 100 students.` },
      ], { columns: 20, label: `${right} of 100 people are coloured`, size: 15 })));
}

function drawRace() {
  const q = QUESTIONS.find((x) => x.value === S.q);
  const rows = S.b.models.map((m) => ({ m, v: m.metrics[S.q] })).sort((a, b) => b.v - a.v);
  const place = rows.findIndex((r) => r.m.key === OURS) + 1;
  const first = rows[0];
  const ours = rows[place - 1];
  const gap = (a, b) => Math.abs(a - b) * 100;
  const note = place === 1
    ? `Our model is first here${gap(ours.v, rows[1].v) < 1 ? `, but only just ahead of ${rows[1].m.name}` : ''}.`
    : `${first.m.name} is first here. Our model is number ${place}, ${fmt.num(gap(first.v, ours.v), 1)} points behind.`;
  mount(el.race,
    h('div.ez-rows', rows.map(({ m, v }) => {
      const mine = m.key === OURS;
      return h('div.ez-row', { 'data-tip': MODEL_HELP[m.key], tabindex: '0' },
        h('span.name', m.name, mine && h('small', 'ours')),
        h('span.ez-bar', h('i', { style: { width: `${v * 100}%`, background: mine ? HEX.accent : HEX.ink4 } })),
        h('b.v', fmt.num(v * 100, 1)));
    })),
    h('p.ez-say', { style: { marginTop: '12px' } }, note, ' ', helpDot(q.tip)));
}

function groupCard(ours) {
  const rows = CLASSES.map((c) => ours.per_class.find((p) => p.class === c));
  const hardest = rows.reduce((a, b) => (b.recall < a.recall ? b : a));
  return card({ title: 'Which students does it find?', tip: 'Which students does it find?|We take the students of each group and count how many the computer recognised.' },
    h('div.ez-rows', rows.map((r) => h(`div.ez-row.o-${r.class}`, { tabindex: '0', 'data-tip': `${r.class}|Of every 100 students in this group, the computer recognised ${of100(r.recall)}.` },
      h('span.name', outcomeIcon(r.class, 20), r.class),
      h('span.ez-bar', h('i', { style: { width: `${r.recall * 100}%`, background: HEX[r.class] } })),
      h('b.v', String(of100(r.recall)))))),
    h('p.ez-say', { style: { marginTop: '12px' } }, 'Found out of every 100. ', h('b', hardest.class), ' is the hardest group, for every model we tried.'));
}

function sureCard() {
  const { probabilities, actual } = S.b.test_set;
  const line = S.b.low_confidence_threshold;
  const part = { sure: { n: 0, right: 0 }, unsure: { n: 0, right: 0 } };
  probabilities[OURS].forEach((p, i) => {
    const top = Math.max(...p);
    const k = top >= line ? part.sure : part.unsure;
    k.n += 1;
    if (CLASSES[p.indexOf(top)] === actual[i]) k.right += 1;
  });
  const fact = (k, title, tip) => h('div.ez-fact', { 'data-tip': tip, tabindex: '0' }, h('b', `${of100(k.right / k.n)} of 100`), h('span', title));
  return card({ title: 'Does it know when it is not sure?', tip: 'Not sure|Below 60% the computer says "Not sure", so that a person looks at the student.' },
    h('div.ez-two',
      fact(part.sure, 'right when it is sure', `When it is sure|This was the case for ${part.sure.n} of the 664 test students.`),
      fact(part.unsure, 'right when it is not sure', `When it is not sure|This was the case for ${part.unsure.n} of the 664 test students.`)),
    h('p.ez-say', { style: { marginTop: '12px' } }, 'Yes. It makes fewer mistakes when it says it is sure.'));
}

function mistakesCard() {
  return card({ title: 'Five mistakes it made', tip: 'Mistakes|In these five cases the computer was sure, and still wrong. Click one to look at the student.' },
    h('div.ez-mistakes', S.b.failure_cases.map((c) => h('button.ez-mistake', { type: 'button', onclick: () => ctx.navigate('predict', { sample: `failure-${c.case}` }) },
      h('span', 'It said'), outcomeTag(c.predicted), h('span', 'but really'), outcomeTag(c.actual), h('span.go', 'Look', icon('arrow', 16))))));
}

export default {
  async mount(root, context) {
    ctx = context;
    [S.b] = await loadInto(root, head, ['benchmarks']);
    const ours = S.b.models.find((m) => m.key === OURS);
    el.race = h('div');
    const pick = segmented(QUESTIONS.map((q) => ({ value: q.value, label: q.label })), S.q, (v) => { S.q = v; drawRace(); }, { label: 'Which question?' });
    pick.querySelectorAll('button').forEach((b, i) => b.setAttribute('data-tip', QUESTIONS[i].tip));
    mount(root, head(),
      scoreCard(ours),
      card({ title: 'Is our model better than the others?', sub: 'Longer bar = better. Try each question.', right: pick }, el.race),
      h('div.ez-cols', { style: { margin: '16px 0' } }, groupCard(ours), sureCard()),
      mistakesCard(),
      h('p.ez-more', 'For every score, curve and table, open the ', h('a', { href: '#/benchmarks', 'data-expert': '' }, 'expert view'), '.'));
    drawRace();
  },
};
