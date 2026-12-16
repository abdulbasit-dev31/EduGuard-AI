// How it works: five steps from a student's details to the answer, told with the student that
// is open on the other screens. The mix in step 4 and the answer in step 5 are the live
// numbers of one POST /predict.

import { h, mount, fmt, icon, toast, errorAlert, skeleton } from '../dom.js';
import { api } from '../api.js';
import { store, fieldIndex } from '../store.js';
import { GROUPS, OURS, OUTCOME, WORDS, card, chances, currentStudent, describe, easyHead, loadInto, studentName, studentPicker } from './kit.js';

const SHOWN = ['Curricular units 1st sem (approved)', 'Curricular units 2nd sem (approved)', 'Curricular units 2nd sem (grade)', 'Tuition fees up to date', 'Scholarship holder', 'Age at enrollment', 'Course', 'Daytime/evening attendance'];
const PLAY_MS = 3800;

const STEPS = [
  { icon: 'user', name: 'Student details', title: 'It starts with 36 details about one student', say: 'Grades, fees, age, family and more. The computer turns each one into a number. These are eight of them.', tip: 'Step 1|The 36 details a university already has on file.', body: () => h('ul.ez-facts', SHOWN.map((n) => h('li', describe(S.fields, S.record, n)))) },
  { icon: 'grid', name: 'Sort into groups', title: 'The details are sorted into 8 groups', say: 'Things that belong together stay together, like papers in folders.', tip: 'Step 2|Details that belong together go into the same group.', body: groupsBody },
  { icon: 'eye', name: 'Two readers', title: 'Two readers study the student', say: 'They work at the same time and look in different ways.', tip: 'Step 3|Two parts of the model look at the same student in different ways.', body: readersBody },
  { icon: 'scale', name: 'Mix', title: 'Their opinions are mixed', say: 'For every student the computer decides again how much to listen to each reader.', tip: 'Step 4|The model decides how much to trust each reader for this student.', body: mixBody },
  { icon: 'target', name: 'Answer', title: 'Out comes the answer', say: 'Three chances that add up to 100%. The biggest one is the answer.', tip: 'Step 5|The chance of each of the three results.', body: answerBody },
];

const S = { fields: null, samples: null, schema: null, record: {}, source: null, result: null, error: null, step: 0, seq: 0, timer: null, stale: false };
const el = { stops: [] };
let ctx = null;

const head = () => easyHead('How it works', 'From a student’s details to the answer, in five steps.');

function groupsBody() {
  return h('div.ez-groups', S.schema.groups.map((g) => {
    const meta = GROUPS[g.short];
    return h('div.ez-group', { 'data-tip': meta.tip, tabindex: '0' },
      h('header', icon(meta.icon, 20), meta.label),
      h('p', `${g.fields.length} details, such as: ${describe(S.fields, S.record, (g.fields.find((f) => SHOWN.includes(f.name)) || g.fields[0]).name).toLowerCase()}`));
  }));
}

function readersBody() {
  return h('div.ez-readers',
    h('div.ez-reader', { 'data-tip': 'Reader 1|Experts call it self-attention over the 8 groups.', tabindex: '0' },
      h('b', 'Reader 1 looks at the groups'), h('p', 'It asks: which groups matter for this student, and how do they affect each other? For example, good grades but unpaid fees.')),
    h('div.ez-reader.b', { 'data-tip': 'Reader 2|Experts call it the residual dense branch.', tabindex: '0' },
      h('b', 'Reader 2 looks at everything at once'), h('p', 'It reads all 36 details together and catches small signs that the groups may hide.')));
}

function live(draw) {
  if (S.error) return errorAlert(S.error, { actions: [h('button.btn.btn-sm', { type: 'button', onclick: ask }, icon('refresh', 15), 'Try again')] });
  return S.result ? draw(S.result) : skeleton(90);
}

function mixBody() {
  return live((res) => {
    const g = res.explanation?.attention_branch_gate_mean ?? 0.5;
    return h('div', h('div.ez-mix',
      h('span', { style: { width: `${g * 100}%` }, 'data-tip': `Reader 1: ${fmt.pct(g, 0)}|How much the model listens to the reader of the groups.`, tabindex: '0' }, `Reader 1 (groups): ${fmt.pct(g, 0)}`),
      h('span', { style: { width: `${(1 - g) * 100}%` }, 'data-tip': `Reader 2: ${fmt.pct(1 - g, 0)}|How much the model listens to the reader of everything.`, tabindex: '0' }, `Reader 2 (everything): ${fmt.pct(1 - g, 0)}`)),
    h('p.ez-say', { style: { marginTop: '12px' } }, `This is the mix for "${studentName(S.source)}". Choose another student and it changes a little.`));
  });
}

function answerBody() {
  return live((res) => h('div', { style: { maxWidth: '640px', display: 'grid', gap: '14px' } },
    chances(res.probabilities, res.prediction),
    h('p.ez-say', h('b', OUTCOME[res.prediction].headline), `, ${fmt.pct(res.confidence, 0)} sure. `, h('a', { href: '#/predict' }, 'See the reasons'))));
}

function draw() {
  const step = STEPS[S.step];
  el.stops.forEach((b, i) => {
    b.classList.toggle('done', i < S.step);
    if (i === S.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  });
  el.back.disabled = S.step === 0;
  el.next.disabled = S.step === STEPS.length - 1;
  mount(el.play, icon(S.timer ? 'x' : 'play', 16), S.timer ? 'Stop' : 'Play all steps');
  mount(el.stage, h('h2', step.title), h('p.ez-say', step.say), step.body());
}

function go(i) {
  stop();
  S.step = Math.min(STEPS.length - 1, Math.max(0, i));
  draw();
}

function stop() {
  clearInterval(S.timer);
  S.timer = null;
}

function play() {
  if (S.timer) {
    stop();
    draw();
    return;
  }
  S.step = 0;
  S.timer = setInterval(() => {
    if (S.step < STEPS.length - 1) S.step += 1;
    if (S.step === STEPS.length - 1) stop();
    draw();
  }, PLAY_MS);
  draw();
}

async function ask() {
  const seq = ++S.seq;
  ({ record: S.record, source: S.source } = currentStudent(S.samples));
  S.result = null;
  S.error = null;
  draw();
  try {
    const result = await api.post('/predict', { model: OURS, record: S.record, explain: true, top_k: 1 });
    if (seq === S.seq) S.result = result;
  } catch (err) {
    if (seq === S.seq) S.error = err;
  }
  if (seq === S.seq) draw();
}

export default {
  async mount(root, context) {
    ctx = context;
    [S.schema, S.samples] = await loadInto(root, head, ['schema', 'samples']);
    S.fields = fieldIndex(S.schema);
    const picker = studentPicker(S.samples, (err) => toast(err.message, 'error'));
    el.stage = h('div.ez-stage', { 'aria-live': 'polite' });
    el.play = h('button.btn.btn-primary', { type: 'button', onclick: play });
    el.back = h('button.btn', { type: 'button', onclick: () => go(S.step - 1) }, icon('back', 17), 'Back');
    el.next = h('button.btn', { type: 'button', onclick: () => go(S.step + 1) }, 'Next', icon('arrow', 17));
    el.stops = STEPS.map((st, i) => h('button.ez-stop', { type: 'button', 'data-tip': st.tip, onclick: () => go(i) }, h('span.pic', icon(st.icon, 25)), `${i + 1}. ${st.name}`));
    mount(root, head(),
      card({ title: 'Follow one student', tip: `Follow one student|The numbers in step 4 and 5 are real and come from the computer now. ${WORDS.model.split('|')[1]}`, right: picker.node },
        h('div.ez-path', el.stops), el.stage,
        h('div.ez-nav', el.play, h('span', { style: { flex: '1' } }), el.back, el.next)),
      h('p.ez-more', 'For the full drawing with every layer, the code and the file checks, open the ', h('a', { href: '#/architecture', 'data-expert': '' }, 'expert view'), '.'));
    picker.sync();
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

  hide: stop,
};
