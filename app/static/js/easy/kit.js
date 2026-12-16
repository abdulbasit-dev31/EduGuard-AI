// kit.js: the building blocks of the easy screens, and all their plain-word vocabulary.
//
//   OUTCOME.Dropout                 icon, sentence and explanation for one result
//   MODEL_HELP.mlp                  one sentence about each model
//   describe(fields, record, name)  one detail of a student as a short sentence
//   helpDot(text) / term(label, text)   the small "?" and a dotted word with an explanation
//   easyHead / card / outcomeTag / chances / people / avatar   page pieces
//
// Explanations are data-tip texts ("Title|One short sentence"); help.js shows them.

import { h, s, mount, icon, fmt, CLASSES, classColor, errorAlert, skeleton } from '../dom.js';
import { store } from '../store.js';
import { toNumber } from '../whatif.js';

export const OURS = 'sg_fusionnet';

export const OUTCOME = {
  Dropout: {
    icon: 'leave', headline: 'Likely to drop out',
    tip: 'Dropout|The student leaves the university without finishing.',
    advice: 'A teacher should talk to this student soon.',
  },
  Enrolled: {
    icon: 'book', headline: 'Likely to need more time',
    tip: 'Enrolled|The normal course time is over, but the student has not finished and is still studying.',
    advice: 'Extra help now can keep this student on track.',
  },
  Graduate: {
    icon: 'cap', headline: 'Likely to graduate',
    tip: 'Graduate|The student finishes the course on time.',
    advice: 'This student is doing well.',
  },
};

export const MODEL_HELP = {
  sg_fusionnet: 'SG-FusionNet (ours)|The model we built. It sorts the details into 8 groups and learns which groups matter for each student.',
  mlp: 'MLP|The simplest model here. It mixes all the details together in a few steps.',
  resmlp: 'Residual MLP|Like the simple model, but deeper, with shortcuts that help it learn.',
  cnn1d: '1D-CNN|Looks at a few neighbouring details at a time, the way photo models look at small patches.',
  tabnet: 'TabNet|Made for tables. It picks a few details, looks at them, then picks some more.',
};

export const WORDS = {
  sure: 'How sure|100% means completely sure. Below 60% the computer says it is not sure, and a person should decide.',
  model: 'Model|A computer program that learned from 3,096 past students.',
  test: 'Test students|664 real students that were kept aside. No model saw them while learning, so this is a fair exam.',
};

// The eight groups of details, with a picture and a plain name for each.
export const GROUPS = {
  'Sem-1': { label: 'Semester 1', icon: 'calendar', tip: 'Semester 1|Units taken and passed, exams and grades in the first semester.' },
  'Sem-2': { label: 'Semester 2', icon: 'calendar', tip: 'Semester 2|Units taken and passed, exams and grades in the second semester.' },
  'Prior edu.': { label: 'Earlier school', icon: 'book', tip: 'Earlier school|What the student studied before, and the grades.' },
  Financial: { label: 'Money', icon: 'money', tip: 'Money|Fees paid, money owed, scholarship, living away from home.' },
  Demographic: { label: 'The student', icon: 'user', tip: 'The student|Age, gender, marital status, nationality.' },
  Enrollment: { label: 'Joining', icon: 'edit', tip: 'Joining|The course, how they applied, day or evening classes.' },
  Family: { label: 'Family', icon: 'home', tip: 'Family|Education and jobs of the mother and father.' },
  'Macro-econ.': { label: 'The country', icon: 'globe', tip: 'The country|Unemployment, prices and growth in the year the student joined.' },
};

const yes = (v) => toNumber(v) === 1;
const option = (field, v) => field?.options?.find((o) => o.code === toNumber(v))?.label ?? `code ${v}`;
const units = (n) => `${fmt.value(n)} unit${toNumber(n) === 1 ? '' : 's'}`;

// One detail of the student, said the way a person would say it.
export function describe(fields, record, name) {
  const v = record[name];
  const sem = /^Curricular units (1st|2nd) sem \((.+)\)$/.exec(name);
  if (sem) {
    const when = `in semester ${sem[1] === '1st' ? 1 : 2}`;
    const signed = record[`Curricular units ${sem[1]} sem (enrolled)`];
    switch (sem[2]) {
      case 'approved': return `Passed ${fmt.value(v)} of ${units(signed)} ${when}`;
      case 'grade': return toNumber(v) > 0 ? `Average grade ${fmt.value(v)} out of 20 ${when}` : `No grade ${when}, nothing was passed`;
      case 'enrolled': return `Signed up for ${units(v)} ${when}`;
      case 'evaluations': return `Took ${fmt.value(v)} exam${toNumber(v) === 1 ? '' : 's'} ${when}`;
      case 'without evaluations': return `${units(v)} with no exam ${when}`;
      default: return `${units(v)} counted from earlier study ${when}`;
    }
  }
  const field = fields.get(name);
  switch (name) {
    case 'Tuition fees up to date': return yes(v) ? 'Fees are paid on time' : 'Fees are not paid on time';
    case 'Scholarship holder': return yes(v) ? 'Has a scholarship' : 'Has no scholarship';
    case 'Debtor': return yes(v) ? 'Owes money to the university' : 'Owes no money';
    case 'Displaced': return yes(v) ? 'Studies away from home' : 'Studies near home';
    case 'International': return yes(v) ? 'Comes from another country' : 'Comes from the same country';
    case 'Educational special needs': return yes(v) ? 'Has special learning needs' : 'No special learning needs';
    case 'Gender': return yes(v) ? 'Male student' : 'Female student';
    case 'Daytime/evening attendance': return yes(v) ? 'Daytime classes' : 'Evening classes';
    case 'Age at enrollment': return `Was ${fmt.value(v)} years old when starting`;
    case 'Admission grade': return `Entrance score ${fmt.value(v)} out of 200`;
    case 'Previous qualification (grade)': return `Earlier school grade ${fmt.value(v)} out of 200`;
    case 'Application order': return `This course was choice number ${fmt.value(v)}`;
    case 'Unemployment rate': return `Unemployment in the country was ${fmt.value(v)}%`;
    case 'Inflation rate': return `Prices in the country changed by ${fmt.value(v)}%`;
    case 'GDP': return `The country's economy changed by ${fmt.value(v)}%`;
    case 'Course': return `Course: ${option(field, v)}`;
    case 'Nacionality': return `Nationality: ${option(field, v)}`;
    case 'Marital status': return `Marital status: ${option(field, v)}`;
    case 'Application mode': return `Way of applying: ${option(field, v)}`;
    case 'Previous qualification': return `Earlier education: ${option(field, v)}`;
    case "Mother's qualification": return `Mother's education: ${option(field, v)}`;
    case "Father's qualification": return `Father's education: ${option(field, v)}`;
    case "Mother's occupation": return `Mother's job: ${option(field, v)}`;
    case "Father's occupation": return `Father's job: ${option(field, v)}`;
    default: return `${name}: ${fmt.value(v)}`;
  }
}

// ------------------------------------------------------------------ example students
const STUDENT_NAMES = {
  'at-risk-no-units': ['Passed nothing', 'No units in two semesters'],
  'steady-graduate': ['Steady student', 'Passed every unit'],
  'enrolled-ours-right': ['Slow progress', 'Passed some units'],
  borderline: ['In between', 'Good, but missed two units'],
  'split-vote': ['Hard to tell', 'Passed about half'],
  'mature-evening': ['Older student', 'Evening classes, fees late'],
};

export function studentName(source) {
  if (!source) return 'Your own student';
  const name = STUDENT_NAMES[source.id]?.[0] || source.name || source.title || 'Student';
  return source.edited ? `${name} (changed)` : name;
}

export const exampleStudents = (samples) => samples.students.filter((st) => STUDENT_NAMES[st.id])
  .map((st) => ({ id: st.id, name: STUDENT_NAMES[st.id][0], note: STUDENT_NAMES[st.id][1], actual: st.actual, record: st.record, row: st.source_row, title: st.title }));

export const sourceOf = (st) => ({ id: st.id, title: st.title, name: st.name, actual: st.actual, row: st.row });

// A real student from the 664 that no model saw while learning.
export async function randomStudent() {
  const { test_set: t } = await store.need('benchmarks');
  const i = Math.floor(Math.random() * t.rows.length);
  return {
    record: Object.fromEntries(t.fields.map((f, j) => [f, t.records[i][j]])),
    source: { id: `test-${t.rows[i]}`, title: 'Random test student', name: `Student no. ${t.rows[i]}`, actual: t.actual[i], row: t.rows[i] },
  };
}

// The student every screen shares: the one in use, or the first example.
export function currentStudent(samples) {
  if (store.record && Object.keys(store.record).length) return { record: store.record, source: store.source };
  const first = exampleStudents(samples)[0];
  return { record: first.record, source: sourceOf(first) };
}

// What really happened is only known for an unchanged student from the past.
export const actualOf = (source) => (source && !source.edited ? source.actual || null : null);

// ------------------------------------------------------------------ pieces
export function helpDot(text) {
  return h('button.q', { type: 'button', 'data-tip': text, 'aria-label': `What is this? ${text.split('|')[0]}` }, '?');
}

export function term(label, text) {
  return h('span.term', { 'data-tip': text, tabindex: '0' }, label);
}

export function easyHead(title, lede, ...actions) {
  return h('header.ez-head',
    h('div', h('h1', title), lede && h('p', lede)),
    actions.length > 0 && h('div.ez-head-actions', actions));
}

export function card({ title, tip, sub, right, cls, step } = {}, ...body) {
  return h('section.ez-card', { class: cls || null },
    title && h('header.ez-card-head',
      h('div', h('h2', step && h('span.ez-step', step), title, tip && helpDot(tip)), sub && h('p', sub)),
      right && h('div.ez-card-right', right)),
    body);
}

export const outcomeIcon = (name, size = 20) => icon(OUTCOME[name].icon, size);

export function outcomeTag(name, size = 16) {
  return h(`span.ez-tag.o-${name}`, { 'data-tip': OUTCOME[name].tip, tabindex: '0' }, outcomeIcon(name, size), name);
}

// Three labelled bars: the chance of each result.
export function chances(probabilities, top) {
  return h('div.ez-chances', CLASSES.map((c) => {
    const p = probabilities[c];
    return h(`div.ez-chance.o-${c}${c === top ? '.top' : ''}`, { 'data-tip': `${c}: ${fmt.pct(p, 0)} chance|${OUTCOME[c].tip.split('|')[1]}`, tabindex: '0' },
      h('span.ez-chance-name', outcomeIcon(c, 18), c),
      h('span.ez-bar', h('i', { style: { width: `${Math.max(p * 100, 0.8)}%`, background: classColor(c) } })),
      h('b', fmt.pct(p, 0)));
  }));
}

export function sureWord(confidence, low) {
  if (low) return 'Not sure';
  return confidence >= 0.85 ? 'Very sure' : 'Fairly sure';
}

const PERSON = 'M6 1.2a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5zM1.6 14.5v-2.6c0-2.4 1.9-4.3 4.4-4.3s4.4 1.9 4.4 4.3v2.6z';

// One small person per student, coloured by group. groups: [{n, color, tip}]
export function people(groups, { columns = 20, label, size = 26 } = {}) {
  const list = groups.flatMap((g) => Array.from({ length: g.n }, () => g));
  const rows = Math.ceil(list.length / columns);
  const across = Math.min(columns, list.length);
  return s('svg.ez-people', { viewBox: `0 0 ${across * 15} ${rows * 19}`, role: 'img', 'aria-label': label || null, style: { maxWidth: `${across * size}px` } },
    list.map((g, i) => s('g', { transform: `translate(${(i % columns) * 15 + 1.5} ${Math.floor(i / columns) * 19 + 1.5})`, 'data-tip': g.tip || null },
      s('rect', { x: -1.5, y: -1.5, width: 15, height: 19, fill: 'transparent' }),
      s('path', { d: PERSON, fill: g.color }))));
}

export const avatar = (size = 34) => s('svg.ez-avatar', { viewBox: '0 0 32 32', width: size, height: size, 'aria-hidden': 'true' },
  s('circle', { cx: 16, cy: 16, r: 16, fill: 'var(--accent-soft)' }),
  s('circle', { cx: 16, cy: 12.4, r: 4.6, fill: 'var(--accent)' }),
  s('path', { d: 'M7.4 25.2c.9-4.4 4.2-7 8.6-7s7.7 2.6 8.6 7a13.6 13.6 0 0 1-17.2 0z', fill: 'var(--accent)' }));

// The sentence under a result when we know what happened to this student.
export function truthLine(actual, predicted) {
  if (!actual) return null;
  const ok = actual === predicted;
  return h(`p.ez-truth.${ok ? 'ok' : 'bad'}`, { 'data-tip': 'What really happened|This is a real student from the past, so we can check the answer.', tabindex: '0' },
    icon(ok ? 'ok' : 'error', 19), h('span', 'What really happened: ', h('b', actual), ok ? '. The computer was right.' : '. The computer was wrong.'));
}

// A drop-down of example students plus a random one, shared by the Compare and How it works
// screens. Choosing one changes the student on every screen.
export function studentPicker(samples, onError) {
  const list = exampleStudents(samples);
  const select = h('select.select', { 'aria-label': 'Choose a student' });
  const sync = () => {
    const { source } = currentStudent(samples);
    const known = !source?.edited && list.some((st) => st.id === source?.id);
    mount(select,
      !known && h('option', { value: '' }, studentName(source)),
      list.map((st) => h('option', { value: st.id }, st.name)));
    select.value = known ? source.id : '';
  };
  select.addEventListener('change', () => {
    const st = list.find((x) => x.id === select.value);
    if (st) store.setRecord(st.record, sourceOf(st), 'picker');
  });
  const random = h('button.btn', {
    type: 'button', 'data-tip': 'Surprise me|Takes one real student out of the 664 test students.',
    onclick: async () => {
      try {
        const st = await randomStudent();
        store.setRecord(st.record, st.source, 'picker');
      } catch (err) { onError?.(err); }
    },
  }, icon('dice', 17), 'Surprise me');
  store.on('record', sync);
  return { node: h('div.ez-picker', avatar(36), select, random), sync };
}

// Load what a screen needs; if that fails, explain and offer another try.
export async function loadInto(root, head, needs) {
  for (;;) {
    mount(root, head(), skeleton(180), h('div', { style: { height: '16px' } }), skeleton(260));
    try {
      return await Promise.all(needs.map((n) => store.need(n)));
    } catch (err) {
      await new Promise((resolve) => {
        mount(root, head(), errorAlert(err, {
          title: 'This page could not be loaded',
          actions: [h('button.btn.btn-sm', { type: 'button', onclick: resolve }, icon('refresh', 15), 'Try again')],
        }));
      });
    }
  }
}
