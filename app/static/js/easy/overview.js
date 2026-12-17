// Overview: the whole project on one page. The problem, the idea, and five steps that lead to
// the pages with the details. Every number comes from GET /dataset and GET /benchmarks.

import { h, mount, fmt, icon, panel, HEX, CLASSES } from '../dom.js';
import { ROBOT, robot } from './art.js';
import { OURS, OUTCOME, card, easyHead, labelOf, loadInto, outOf100, outcomeTag, people } from './kit.js';

const IDEA = [
  ['search', 'After the first year it finds students', 'who may drop out, while there is time to help.'],
  ['help', 'It says why', 'in plain words.'],
  ['alert', 'It says when it is not sure', 'and a person should decide.'],
];

const head = () => easyHead('Overview', 'The whole project in one minute.');

function problem(data) {
  const share = outOf100(data.outcomes);
  return card({ title: `Of 100 students, ${share[0]} left without finishing` },
    people(CLASSES.map((c, i) => ({ n: share[i], color: HEX[c], tip: `${labelOf(c)}: ${share[i]} of 100|${OUTCOME[c].tip.split('|')[1]}` })),
      { columns: 25, size: 22, label: CLASSES.map((c, i) => `${share[i]} of 100: ${labelOf(c)}`).join(', ') }),
    h('div.ez-keys', CLASSES.map((c, i) => h('span', h('b', String(share[i])), outcomeTag(c)))),
    h('p.ez-say', `These are the real numbers of ${fmt.int(data.students)} students.`));
}

const idea = () => card({ title: 'Our idea: let an AI warn early' },
  h('div.ez-idea', robot(ROBOT[OURS], { size: 104, star: true }),
    h('ul.ez-promises', IDEA.map(([pic, what, why]) => h('li', h('span.pic', icon(pic, 19)), h('span', h('b', what), ' ', why))))));

// The five steps; each one opens the page that explains it.
function steps(data, b) {
  const ours = b.models.find((m) => m.key === OURS);
  const right = Math.round(ours.metrics.accuracy * 100);
  const list = [
    ['data', 'database', 'The data', fmt.int(data.students), 'students from the past', 'The data|Who they are, and what happened to them.'],
    ['features', 'grid', 'The features', String(data.features), 'details about each student', `The features|Grades, fees, age, family and more, in ${data.groups} groups.`],
    ['architecture', 'cpu', 'The AI', String(b.models.length), 'AIs compared, one is our own', 'The AI|Ours is called SG-FusionNet. See how it works in five steps.'],
    ['benchmarks', 'target', 'The exam', `${right} of 100`, 'new students judged right', `The exam|${b.test_rows} real students the AI had never seen.`],
    ['explain', 'search', 'The reasons', 'Why?', 'answered for every student', 'Explainable AI|See which details moved the answer up or down.'],
  ];
  return h('nav.ez-steps', { 'aria-label': 'The project in five steps' }, list.map(([id, pic, name, big, say, tip]) => h('a.ez-step', { href: `#/${id}`, 'data-tip': tip },
    h('span.pic', icon(pic, 22)), h('span.name', name), h('b', big), h('span.say', say))));
}

// Expert view only: the same project in the words of the report.
function facts(data, b) {
  const ours = b.models.find((m) => m.key === OURS);
  const rows = [
    ['Task', 'Three-class classification on tabular data: Dropout, Enrolled or Graduate at the end of the normal duration of the course'],
    ['Input', `${data.features} raw features in ${data.groups} semantic groups, encoded to ${b.dataset.encoded_features} columns (nine nominal fields one-hot, the rest standardised on the training split)`],
    ['Model', `SG-FusionNet: one token per group, multi-head self-attention and a gated residual dense branch, ${fmt.int(ours.params)} parameters; class-balanced focal loss and self-distillation`],
    ['Protocol', `Stratified 70 / 15 / 15 split, seed ${b.dataset.seed}; the ${b.test_rows} test students were never used for training, tuning or choosing`],
    ['Result', `Accuracy ${fmt.num(ours.metrics.accuracy)}, Macro-F1 ${fmt.num(ours.metrics.macro_f1)}, ROC-AUC ${fmt.num(ours.metrics.roc_auc_ovr)} on the test split`],
    ['Explanations', 'SHAP values (Expected Gradients) for every answer, checked on all test students'],
  ];
  return h('div.tech.ez-tech', panel({ title: 'The project in technical words', flush: true,
    body: h('div.table-wrap', h('table.table.compact', h('tbody', rows.map(([k, v]) => h('tr', h('th', { scope: 'row' }, k), h('td', v)))))) }));
}

export default {
  async mount(root) {
    const [{ dataset }, b] = await loadInto(root, head, ['dataset', 'benchmarks']);
    mount(root, head(),
      h('div.ez-cols', problem(dataset), idea()),
      steps(dataset, b),
      h('p.ez-remember', icon('info', 19), h('span', h('b', 'Good to know: '),
        'the AI helps people decide, it does not decide for them. It learned from students in Portugal. Before real use at COMSATS it must learn from COMSATS students.')),
      facts(dataset, b));
  },
};
