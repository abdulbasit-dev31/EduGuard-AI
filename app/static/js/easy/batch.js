// Check a whole class: give it a CSV file, get three big numbers and a list that starts with
// the students who need help first. One request: POST /predict/batch with our model.

import { h, mount, fmt, icon, errorAlert, download, toCsv, CLASSES, classColor } from '../dom.js';
import { api } from '../api.js';
import { store } from '../store.js';
import { OURS, OUTCOME, card, easyHead, outcomeIcon, outcomeTag, people } from './kit.js';

const DEMO = '/class_demo.csv';
const PAGE = 10;
const MANY = { Dropout: 'may drop out', Enrolled: 'may need more time', Graduate: 'should graduate' };

const S = { seq: 0, rows: [], bad: [], filter: 'all', limit: PAGE, file: '' };
const el = {};
let ctx = null;

// ------------------------------------------------------------------ reading names
// The server ignores columns that start with "_", so a class file can carry names. They are
// read here, in the browser, only to label the rows.
function parseLine(line, sep) {
  const out = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < line.length; i += 1) {
    const c = line[i];
    if (c === '"') {
      if (quoted && line[i + 1] === '"') { cell += '"'; i += 1; } else quoted = !quoted;
    } else if (c === sep && !quoted) {
      out.push(cell);
      cell = '';
    } else cell += c;
  }
  return [...out, cell];
}

async function namesIn(blob) {
  const lines = (await blob.text()).replace(/^﻿/, '').split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) return [];
  const sep = [';', '\t', ','].sort((a, b) => lines[0].split(b).length - lines[0].split(a).length)[0];
  const header = parseLine(lines[0], sep).map((c) => c.trim().toLowerCase());
  const name = header.findIndex((c) => ['_student', '_name', '_id'].includes(c));
  const note = header.indexOf('_profile');
  if (name < 0 && note < 0) return [];
  return lines.slice(1).map((line) => {
    const cells = parseLine(line, sep);
    return { name: name >= 0 ? cells[name]?.trim() : '', note: note >= 0 ? cells[note]?.trim() : '' };
  });
}

// ------------------------------------------------------------------ sending the file
async function check(blob, name) {
  const seq = ++S.seq;
  mount(el.result, card({ title: `Checking ${name}…` }, h('div.ez-meter', h('i', { style: { width: '60%', background: 'var(--accent)', transition: 'width 2s' } }))));
  const form = new FormData();
  form.append('file', blob, name);
  form.append('models', OURS);
  try {
    const [out, names] = await Promise.all([api.upload('/predict/batch', form), namesIn(blob).catch(() => [])]);
    if (seq !== S.seq) return;
    S.file = name;
    S.filter = 'all';
    S.limit = PAGE;
    const label = (r) => ({ ...r, name: names[r.row - 1]?.name || `Student ${r.row}`, note: names[r.row - 1]?.note || '' });
    S.rows = out.rows.filter((r) => r.valid).map((r) => ({ ...label(r), ...r.predictions[OURS] }))
      .sort((a, b) => b.probabilities.Dropout - a.probabilities.Dropout);
    S.bad = out.rows.filter((r) => !r.valid).map(label);
    S.score = out.summary.models[OURS];
    draw();
    el.result.scrollIntoView({ block: 'start', behavior: 'smooth' });
  } catch (err) {
    if (seq !== S.seq) return;
    mount(el.result, card({ title: 'This file could not be used' }, errorAlert(err), h('p.ez-more', 'Not sure what the file should look like? Download the empty form above, or try the demo class.')));
  }
}

async function demo() {
  try {
    const res = await fetch(DEMO);
    if (!res.ok) throw new Error(`The demo class could not be opened (HTTP ${res.status}).`);
    await check(await res.blob(), 'Demo class.csv');
  } catch (err) {
    mount(el.result, errorAlert(err, { title: 'The demo class could not be opened' }));
  }
}

// ------------------------------------------------------------------ the result
function draw() {
  const count = (c) => S.rows.filter((r) => r.prediction === c).length;
  el.counts = new Map(CLASSES.map((c) => {
    const b = h(`button.ez-count.o-${c}`, { type: 'button', 'aria-pressed': 'false', 'data-tip': `${OUTCOME[c].tip} Click to see only these students.`, onclick: () => setFilter(S.filter === c ? 'all' : c) },
      h('span.pic', outcomeIcon(c, 28)), h('span', h('b', fmt.int(count(c))), MANY[c]));
    return [c, b];
  }));
  el.list = h('div');
  el.pills = h('div.ez-filter');
  const known = S.score.accuracy != null;
  mount(el.result,
    S.rows.length > 0 && card({
      title: `${fmt.plural(S.rows.length, 'student')} checked`, sub: S.file,
      right: h('button.btn', { type: 'button', 'data-tip': 'Save the list|Downloads the results as a file you can open in Excel.', onclick: save }, icon('download', 17), 'Save the list'),
    },
    h('div.ez-counts', [...el.counts.values()]),
    S.rows.length <= 120 && h('div', { style: { marginTop: '18px' } },
      people(CLASSES.map((c) => ({ n: count(c), color: classColor(c), tip: `${c}|${count(c)} of ${S.rows.length} students. Each person is one student.` })), { columns: 20, label: CLASSES.map((c) => `${count(c)} ${c}`).join(', ') })),
    known && h('p.ez-say', { style: { marginTop: '14px' } }, 'This file also says what really happened. The computer was right for ', h('b', `${Math.round(S.score.accuracy * S.score.scored_rows)} of ${S.score.scored_rows}`), ' students.')),
    S.bad.length > 0 && card({ title: `${fmt.plural(S.bad.length, 'row')} could not be read`, tip: 'Why?|Some values are missing or impossible. The other students were still checked.' },
      h('div.ez-scroll', h('table.ez-list', h('tbody', S.bad.slice(0, 50).map((r) => h('tr', h('td', h('b', r.name), h('small', `row ${r.row}`)), h('td', r.errors.map((e) => h('div', e.message))))))))),
    S.rows.length > 0 && card({ title: 'Who needs help first?', tip: 'The order|The student with the highest chance of dropping out is at the top.', sub: 'Click a student to see why.', right: el.pills }, el.list));
  drawList();
}

function setFilter(f) {
  S.filter = f;
  S.limit = PAGE;
  drawList();
}

function drawList() {
  for (const [c, b] of el.counts) b.setAttribute('aria-pressed', String(S.filter === c));
  mount(el.pills, ['all', ...CLASSES].map((f) => h('button.ez-pill', { type: 'button', 'aria-pressed': String(S.filter === f), onclick: () => setFilter(f) }, f === 'all' ? 'All' : f)));
  const rows = S.rows.filter((r) => S.filter === 'all' || r.prediction === S.filter);
  const shown = rows.slice(0, S.limit);
  mount(el.list,
    rows.length === 0 ? h('p.ez-say', 'No students in this group.') : h('table.ez-list',
      h('thead', h('tr', h('th', 'Student'), h('th', 'Result'), h('th', { 'data-tip': 'Chance of dropping out|Out of 100. A longer bar means more danger.' }, 'Chance of dropping out'))),
      h('tbody', shown.map((r) => {
        const open = () => {
          store.setRecord(r.record, { id: `file-${r.row}`, title: r.name, name: r.name, actual: r.actual || null }, 'easy-batch');
          ctx.navigate('predict');
        };
        return h('tr.go', { onclick: open },
          h('td', h('a', { href: '#/predict', onclick: (e) => { e.preventDefault(); e.stopPropagation(); open(); } }, h('b', r.name)), r.note && h('small', r.note)),
          h('td', outcomeTag(r.prediction), r.low_confidence && h('span.ez-unsure', { 'data-tip': 'Not sure|The computer is less than 60% sure. A person should look at this student.', tabindex: '0' }, icon('alert', 15), 'Not sure')),
          h('td', h('span.ez-risk', h('span.ez-bar', h('i', { style: { width: `${r.probabilities.Dropout * 100}%`, background: classColor('Dropout') } })), h('b', fmt.pct(r.probabilities.Dropout, 0)))));
      }))),
    rows.length > shown.length && h('p', { style: { marginTop: '12px' } }, h('button.btn', { type: 'button', onclick: () => { S.limit += 50; drawList(); } }, `Show more (${fmt.int(rows.length - shown.length)} left)`)));
}

function save() {
  const rows = S.rows.map((r) => ({
    Student: r.name, Result: r.prediction, 'How sure': fmt.pct(r.confidence, 1),
    'Chance of Dropout': fmt.pct(r.probabilities.Dropout, 1), 'Chance of Enrolled': fmt.pct(r.probabilities.Enrolled, 1), 'Chance of Graduate': fmt.pct(r.probabilities.Graduate, 1),
    Note: r.low_confidence ? 'Not sure: a person should check' : '',
  }));
  download('class_results.csv', `﻿${toCsv(rows, Object.keys(rows[0]))}`, 'text/csv');
}

// ------------------------------------------------------------------ page
export default {
  async mount(root, context) {
    ctx = context;
    const input = h('input.sr-only', { type: 'file', accept: '.csv,.txt,text/csv', tabindex: '-1', 'aria-hidden': 'true' });
    input.addEventListener('change', () => {
      if (input.files[0]) check(input.files[0], input.files[0].name);
      input.value = '';
    });
    const drop = h('button.ez-drop', { type: 'button', onclick: () => input.click() }, icon('upload', 44), h('b', 'Drop your class file here'), h('span', 'or click to choose it (CSV file, up to 5,000 students)'));
    const over = (on) => (e) => { e.preventDefault(); drop.classList.toggle('over', on); };
    drop.addEventListener('dragover', over(true));
    drop.addEventListener('dragleave', over(false));
    drop.addEventListener('drop', (e) => {
      over(false)(e);
      const file = e.dataTransfer?.files?.[0];
      if (file) check(file, file.name);
    });
    el.result = h('div', { style: { marginTop: '16px', scrollMarginTop: '12px' } });
    mount(root,
      easyHead('Check a whole class', 'Give it a list of students. It shows who needs help first.'),
      card({},
        h('div.ez-upload',
          h('div', drop, input),
          h('div.ez-drop-side',
            h('button.btn.btn-primary', { type: 'button', 'data-tip': 'Demo class|20 invented students, ready to try. No file needed.', onclick: demo }, icon('users', 20), 'Try the demo class (20 students)'),
            h('a.btn', { href: '/template.csv', download: 'eduguard_template.csv', 'data-tip': 'Empty form|A file with the right columns and one example student. Fill it in with Excel.' }, icon('download', 20), 'Download the empty form'),
            h('p.ez-more', { style: { marginTop: '2px' } }, 'The file is only read to make the answers. It is not saved.')))),
      el.result);
  },
};
