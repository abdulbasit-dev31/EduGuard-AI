// kit.js: the building blocks of the pages, and all their plain-word vocabulary.
//
//   OUTCOME.Dropout                 plain name, icon, sentence and explanation of one result
//   MODEL_HELP.mlp                  one sentence about each AI model
//   fieldWords(name)                the plain name of one of the 36 details, and what it means
//   describe(fields, record, name)  one detail of a student as a short sentence
//   reasons(schema, ...)            the groups of details that pushed an answer the most
//   studentStrip(samples)           the row of faces on top of three screens
//   easyHead(title, lede, facts)   the page title; the expert view shows facts instead of lede
//   card / outcomeTag / chances / sureRing / people   page pieces
//
// Explanations are data-tip texts ("Title|One short sentence"); help.js shows them.

import { h, s, mount, icon, fmt, CLASSES, classColor, errorAlert, skeleton, isDetail } from '../dom.js';
import { store } from '../store.js';
import { toNumber } from '../whatif.js';
import { face, lookOf } from './art.js';

export const OURS = 'sg_fusionnet';

// The data calls the second result "Enrolled". On the easy screens it is "Still studying".
export const OUTCOME = {
  Dropout: {
    label: 'Dropout', icon: 'leave', headline: 'May drop out',
    tip: 'Dropout|The student leaves the course without finishing. In this data, moving to another course or university counts too.',
    advice: 'Talk to this student soon.',
  },
  Enrolled: {
    label: 'Still studying', icon: 'book', headline: 'Needs more time',
    tip: 'Still studying|The course time is over, but the student has not finished yet. The data calls this "Enrolled".',
    advice: 'Extra help now can keep this student on track.',
  },
  Graduate: {
    label: 'Graduate', icon: 'cap', headline: 'Will likely graduate',
    tip: 'Graduate|The student finishes the course on time.',
    advice: 'This student is doing well.',
  },
};
// The expert view uses the official names of the data (Enrolled instead of Still studying).
export const labelOf = (c) => (isDetail() ? c : OUTCOME[c].label);
export const modelName = (key) => (key !== OURS ? MODEL_HELP[key].split('|')[0] : isDetail() ? 'SG-FusionNet (ours)' : 'Our AI');

export const MODEL_HELP = {
  sg_fusionnet: 'SG-FusionNet (ours)|The AI we built. It sorts the details into 8 groups and learns which groups matter for each student.',
  mlp: 'MLP|The simplest AI here. It mixes all the details together in a few steps.',
  resmlp: 'Residual MLP|Like the simple one, but deeper, with shortcuts that help it learn.',
  cnn1d: '1D-CNN|Looks at a few neighbouring details at a time, the way photo AIs look at small patches.',
  tabnet: 'TabNet|Made for tables. It picks a few details, looks at them, then picks some more.',
};

export const WORDS = {
  sure: 'How sure|100% means completely sure. Below 60% the AI says it is not sure, and a person should decide.',
  model: 'AI|A computer program that learned from 3,096 past students.',
  test: 'Test students|664 real students that were kept aside. No AI saw them while learning, so this is a fair exam.',
};

// The eight groups of details, with a picture and a plain name for each.
export const GROUPS = {
  'Sem-1': { label: 'Semester 1', icon: 'calendar', tip: 'Semester 1|Subjects taken and passed, exams and grades in the first semester.' },
  'Sem-2': { label: 'Semester 2', icon: 'calendar', tip: 'Semester 2|Subjects taken and passed, exams and grades in the second semester.' },
  'Prior edu.': { label: 'Earlier school', icon: 'book', tip: 'Earlier school|What the student studied before, and the grades.' },
  Financial: { label: 'Money', icon: 'money', tip: 'Money|Fees paid, money owed, scholarship, living away from home.' },
  Demographic: { label: 'The student', icon: 'user', tip: 'The student|Age, gender, marital status, nationality.' },
  Enrollment: { label: 'Joining', icon: 'edit', tip: 'Joining|The course, how they applied, day or evening classes.' },
  Family: { label: 'Family', icon: 'home', tip: 'Family|Education and jobs of the mother and father.' },
  'Macro-econ.': { label: 'The country', icon: 'globe', tip: 'The country|People without work, prices and growth in Portugal at that time.' },
};

// A short name and one sentence for each of the 36 details. {n} is the semester.
const SEM_WORDS = {
  approved: ['Subjects passed', 'How many subjects the student passed in semester {n}.'],
  grade: ['Average grade', 'The average mark of the passed subjects in semester {n}, out of 20. 10 is a pass.'],
  enrolled: ['Subjects taken', 'How many subjects the student signed up for in semester {n}.'],
  evaluations: ['Exams taken', 'How many exams and tests the student took in semester {n}.'],
  'without evaluations': ['Subjects with no exam', 'Subjects of semester {n} where the student never took an exam.'],
  credited: ['Subjects from before', 'Subjects of semester {n} already counted from earlier study.'],
};
const FIELD_WORDS = {
  'Previous qualification': ['Earlier education', 'The highest schooling the student had before this course.'],
  'Previous qualification (grade)': ['Earlier school grade', 'The grade from the schooling before this course, from 0 to 200.'],
  'Admission grade': ['Entrance score', 'The score that gave the student a place, from 0 to 200.'],
  Debtor: ['Owes money', 'Does the student owe money to the university?'],
  'Tuition fees up to date': ['Fees paid on time', 'Are the university fees paid up to date?'],
  'Scholarship holder': ['Scholarship', 'Does the student get money to help with studies?'],
  Displaced: ['Away from home', 'Does the student live away from home to study?'],
  Gender: ['Gender', 'As written in the university’s records.'],
  'Age at enrollment': ['Age', 'How old the student was when starting the course.'],
  'Marital status': ['Marital status', 'Single, married, divorced and so on.'],
  Nacionality: ['Nationality', 'The country the student comes from.'],
  International: ['From abroad', 'Does the student come from outside Portugal?'],
  'Educational special needs': ['Special needs', 'Does the student need extra help to learn?'],
  'Application mode': ['Way of applying', 'How the student got a place: the normal way or a special way.'],
  'Application order': ['Choice number', 'Was this course the student’s first choice, the second, or later?'],
  Course: ['Course', 'Which of the 17 courses the student takes.'],
  'Daytime/evening attendance': ['Day or evening', 'Are the classes during the day or in the evening?'],
  "Mother's qualification": ['Mother’s education', 'The highest schooling of the mother.'],
  "Father's qualification": ['Father’s education', 'The highest schooling of the father.'],
  "Mother's occupation": ['Mother’s job', 'The kind of work the mother does.'],
  "Father's occupation": ['Father’s job', 'The kind of work the father does.'],
  'Unemployment rate': ['People without work', 'How many people in Portugal had no job (unemployment).'],
  'Inflation rate': ['Prices', 'How fast prices in Portugal went up (inflation).'],
  GDP: ['The economy', 'Was the economy of Portugal growing or shrinking (GDP)?'],
};
const SEM_FIELD = /^Curricular units (1st|2nd) sem \((.+)\)$/;
export function fieldWords(name) {
  const sem = SEM_FIELD.exec(name);
  const [label, tip] = sem ? SEM_WORDS[sem[2]] : FIELD_WORDS[name];
  return { label, tip: tip.replace('{n}', sem?.[1] === '1st' ? '1' : '2') };
}

const yes = (v) => toNumber(v) === 1;
const option = (field, v) => field?.options?.find((o) => o.code === toNumber(v))?.label ?? `code ${v}`;
const units = (n) => `${fmt.value(n)} subject${toNumber(n) === 1 ? '' : 's'}`;

// One detail of the student, said the way a person would say it.
export function describe(fields, record, name) {
  const v = record[name];
  const sem = SEM_FIELD.exec(name);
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

// Why this answer: the effects of the 36 details, added up per group. (SHAP effects can be
// added, so a group's number is exact.) Each group gets one plain sentence.
const GROUP_TEXT = { Family: () => 'Parents’ education and jobs', 'Macro-econ.': () => 'Jobs and prices in the country that year' };
for (const [group, sem] of [['Sem-1', '1st'], ['Sem-2', '2nd']]) {
  GROUP_TEXT[group] = (record) => {
    const of = (what) => record[`Curricular units ${sem} sem (${what})`];
    const grade = toNumber(of('grade')) > 0 ? `, average grade ${fmt.value(of('grade'))}` : '';
    return `Passed ${fmt.value(of('approved'))} of ${units(of('enrolled'))}${grade}`;
  };
}

export function reasons(schema, fields, record, contributions, n = 3) {
  return schema.groups.map((g) => {
    const parts = g.fields.map((f) => ({ name: f.name, value: contributions[f.name] ?? 0 }));
    const value = parts.reduce((sum, p) => sum + p.value, 0);
    const lead = parts.reduce((x, y) => (y.value * Math.sign(value) > x.value * Math.sign(value) ? y : x));
    return { ...GROUPS[g.short], value, text: GROUP_TEXT[g.short]?.(record) ?? describe(fields, record, lead.name) };
  }).sort((x, y) => Math.abs(y.value) - Math.abs(x.value)).slice(0, n);
}

// ------------------------------------------------------------------ example students
// The records are real, the names and faces are invented.
const STUDENTS = {
  'at-risk-no-units': { name: 'Sara', note: 'Passed nothing', look: { skin: 1, hair: 1, shirt: 1, style: 'long' } },
  'steady-graduate': { name: 'Hina', note: 'Passed everything', look: { skin: 0, hair: 0, shirt: 1, style: 'scarf' } },
  'enrolled-ours-right': { name: 'Nadia', note: 'Passed 5 of 8', look: { skin: 2, hair: 0, shirt: 2, style: 'bun', glasses: true } },
  borderline: { name: 'Ali', note: 'Fees not paid', look: { skin: 1, hair: 2, shirt: 0, style: 'short' } },
  'split-vote': { name: 'Omar', note: 'Hard to tell', look: { skin: 2, hair: 0, shirt: 4, style: 'curly' } },
  'mature-evening': { name: 'Rashid', note: 'Age 55, fees late', look: { skin: 1, hair: 0, shirt: 5, style: 'old', old: true, glasses: true } },
};

export function studentName(source) {
  if (!source) return 'Your own student';
  const name = STUDENTS[source.id]?.name || source.name || source.title || 'Student';
  return source.edited ? `${name} (changed)` : name;
}

// The face of any student; mood shows the answer (sad, calm, happy).
export function studentFace(record, source, options) {
  const seed = String(source?.id ?? '').replace(/\D/g, '');
  return face(STUDENTS[source?.id]?.look || lookOf(record, seed), options);
}

export const exampleStudents = (samples) => Object.entries(STUDENTS).map(([id, st]) => {
  const x = samples.students.find((y) => y.id === id);
  return x && { id, name: st.name, note: st.note, actual: x.actual, record: x.record, row: x.source_row, title: x.title };
}).filter(Boolean);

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

// The page title. In the expert view one row of key numbers replaces the plain sentence:
// facts = [[name, value, {tip, href}], ...]; href opens the JSON the numbers come from.
export function easyHead(title, lede, facts) {
  const list = isDetail() && Array.isArray(facts) ? facts.filter(Boolean) : [];
  return h('header.ez-head', h('h1', title), list.length ? factRow(list) : h('p', lede));
}

export function factRow(facts) {
  return h('ul.ez-facts-row', facts.map(([name, value, more = {}]) => {
    const body = [h('span', name), h('b', value)];
    return h('li', { 'data-tip': more.tip || null, tabindex: more.tip && !more.href ? '0' : null },
      more.href ? h('a', { href: more.href, target: '_blank', rel: 'noopener' }, body) : body);
  }));
}

export function card({ title, tip, sub, right, cls } = {}, ...body) {
  return h('section.ez-card', { class: cls || null },
    title && h('header.ez-card-head',
      h('div', h('h2', title, tip && helpDot(tip)), sub && h('p', sub)),
      right && h('div.ez-card-right', right)),
    body);
}

export const outcomeIcon = (name, size = 20) => icon(OUTCOME[name].icon, size);

export function outcomeTag(name, size = 16) {
  return h(`span.ez-tag.o-${name}`, { 'data-tip': OUTCOME[name].tip, tabindex: '0' }, outcomeIcon(name, size), labelOf(name));
}

// Whole numbers that add up to exactly 100 (largest remainder), for "32 of 100 students".
export function outOf100(counts) {
  const total = counts.reduce((a, b) => a + b, 0);
  const exact = counts.map((c) => (c * 100) / total);
  const out = exact.map(Math.floor);
  const order = exact.map((x, i) => [x - out[i], i]).sort((a, b) => b[0] - a[0]);
  for (let i = 0; out.reduce((a, b) => a + b, 0) < 100; i += 1) out[order[i][1]] += 1;
  return out;
}

// Three labelled bars: the chance of each result.
export function chances(probabilities, top) {
  return h('div.ez-chances', CLASSES.map((c) => {
    const p = probabilities[c];
    return h(`div.ez-chance.o-${c}${c === top ? '.top' : ''}`, { 'data-tip': `${labelOf(c)}: ${fmt.pct(p, 0)} chance|${OUTCOME[c].tip.split('|')[1]}`, tabindex: '0' },
      h('span.ez-chance-name', outcomeIcon(c, 17), labelOf(c)),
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

// How sure, as a ring that fills up.
export function sureRing(confidence, low, color) {
  const round = 2 * Math.PI * 34;
  return h('div.ez-sure', { 'data-tip': WORDS.sure, tabindex: '0' },
    s('svg', { viewBox: '0 0 80 80', 'aria-hidden': 'true' },
      s('circle', { cx: 40, cy: 40, r: 34, fill: '#fff', stroke: '#fff', 'stroke-width': 9 }),
      s('circle', { cx: 40, cy: 40, r: 34, fill: 'none', stroke: color, 'stroke-width': 9, 'stroke-dasharray': `${round * confidence} ${round}`, transform: 'rotate(-90 40 40)' })),
    h('b', fmt.pct(confidence, 0)), h('span', sureWord(confidence, low)));
}

// The sentence under a result when we know what happened to this student.
export function truthLine(actual, predicted, who = 'The AI was') {
  if (!actual) return null;
  const ok = actual === predicted;
  return h(`p.ez-truth.${ok ? 'ok' : 'bad'}`, { 'data-tip': 'What really happened|This is a real student from the past, so we can check the answer.', tabindex: '0' },
    icon(ok ? 'ok' : 'error', 19), h('span', 'What really happened: ', h('b', labelOf(actual)), `. ${who} ${ok ? 'right' : 'wrong'}.`));
}

// The row of faces on top of "Check a student", "Ask 5 AIs" and "How it works". Choosing one
// changes the student on every screen.
export function studentStrip(samples, onError) {
  const list = exampleStudents(samples);
  const buttons = list.map((st) => h('button.ez-person', {
    type: 'button', 'data-id': st.id, 'data-tip': `${st.name}|The record is from a real past student. The name and the face are invented.`,
    onclick: () => store.setRecord(st.record, sourceOf(st), 'strip'),
  }, studentFace(st.record, st, { size: 42 }), h('span', h('b', st.name), h('small', st.note))));
  const other = h('button.ez-person', {
    type: 'button', 'data-tip': 'Random|Takes one real student out of the 664 test students.',
    onclick: async () => {
      try {
        const st = await randomStudent();
        store.setRecord(st.record, st.source, 'strip');
      } catch (err) { onError?.(err); }
    },
  });
  const sync = () => {
    const { record, source } = currentStudent(samples);
    const known = list.some((st) => st.id === source?.id);
    buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === source?.id)));
    other.setAttribute('aria-pressed', String(!known));
    mount(other, known ? h('span.pic', icon('dice', 22)) : studentFace(record, source, { size: 42 }),
      h('span', h('b', known ? 'Random' : studentName(source).replace('Student no.', 'No.')), h('small', known ? 'Any student' : 'Click for another')));
  };
  store.on('record', sync);
  return { node: h('div.ez-strip', { role: 'group', 'aria-label': 'Choose a student' }, buttons, other), sync };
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
