// Try to break it: one button sends 24 bad or strange inputs, the same ones the expert screen
// uses (bench.js). A test passes when the app answers with a clear message or a careful answer.

import { h, mount, fmt, icon, toast, errorAlert } from '../dom.js';
import { asApiError, buildCases, cleanRecord, evaluate, prepare } from '../bench.js';
import { card, easyHead, helpDot, loadInto } from './kit.js';

const PAUSE_MS = 90; // so the class can follow each tick

// Plain names for the 24 cases.
const NAMES = {
  F01: 'A correct file', F02: 'A correct file, columns mixed up', F03: 'Some columns are missing', F04: 'An empty file', F05: 'Only titles, no students',
  F06: 'A damaged file', F07: 'A photo pretending to be a list', F08: 'An Excel file', F09: 'A normal text letter', F10: 'A student aged 120',
  F11: 'A student aged 95', F12: 'A course nobody knows', F13: 'Numbers with commas', F14: 'The same column twice', F15: '5,001 students at once',
  J01: 'A student with no details', J02: 'A message cut in half', J03: 'Asking a model that does not exist', J04: 'A file name instead of a student',
  J05: 'Impossible age and debt', J06: 'Letters instead of a grade', J07: 'Three details deleted', J08: 'A message that is far too long', J09: 'An extreme student, two models',
};

const S = { cases: [], base: null, results: new Map(), open: null, running: false };
const el = { tests: new Map() };

const head = () => easyHead('Try to break it', 'We send it broken files and impossible numbers. It should explain the problem and never crash.');

const ICONS = { pass: 'ok', fail: 'error', running: 'clock' };

async function runCase(c) {
  S.results.set(c.id, { state: 'running' });
  drawTest(c);
  let data = null;
  let err = null;
  try {
    const request = await prepare(c, S.base);
    data = await request.send();
  } catch (e) { err = asApiError(e); }
  S.results.set(c.id, { state: evaluate(c, data, err).pass ? 'pass' : 'fail', data, err });
  drawTest(c);
  drawScore();
}

async function runAll() {
  if (S.running) return;
  S.running = true;
  S.results.clear();
  S.open = null;
  S.cases.forEach(drawTest);
  drawScore();
  drawMessage();
  for (const c of S.cases) {
    await runCase(c);
    await new Promise((r) => { setTimeout(r, PAUSE_MS); });
  }
  S.running = false;
  drawScore();
  const bad = S.cases.filter((c) => S.results.get(c.id)?.state !== 'pass').length;
  toast(bad ? `${bad} of ${S.cases.length} tests did not go as planned.` : `All ${S.cases.length} tests handled safely.`, bad ? 'warn' : 'ok');
}

function drawScore() {
  const done = S.cases.filter((c) => ['pass', 'fail'].includes(S.results.get(c.id)?.state));
  const passed = done.filter((c) => S.results.get(c.id).state === 'pass').length;
  mount(el.score, String(passed), h('small', ` of ${S.cases.length}`));
  el.bar.style.width = `${(done.length / S.cases.length) * 100}%`;
  el.bar.classList.toggle('bad', passed < done.length);
  el.say.textContent = !done.length ? 'Press the button to send every test.' : S.running ? 'Testing…' : passed === done.length ? 'handled safely. Nothing crashed.' : 'handled safely.';
  el.run.disabled = S.running;
}

function drawTest(c) {
  const state = S.results.get(c.id)?.state;
  const b = el.tests.get(c.id);
  b.className = `ez-test ${state || ''}`;
  b.setAttribute('aria-pressed', String(S.open === c.id));
  mount(b, icon(ICONS[state] || 'play', 21), NAMES[c.id] || c.title);
}

async function open(c) {
  const before = S.open;
  S.open = c.id;
  for (const id of [before, c.id]) if (id) drawTest(S.cases.find((x) => x.id === id));
  if (!['pass', 'fail'].includes(S.results.get(c.id)?.state)) await runCase(c);
  if (S.open !== c.id) return;
  drawMessage();
  el.message.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); // it may be off screen on a phone
}

// What a user would see for the opened test.
function drawMessage() {
  const c = S.cases.find((x) => x.id === S.open);
  if (!c) {
    mount(el.message, h('p.ez-say', 'Click any test to see the answer the app gives.'));
    return;
  }
  const { data, err, state } = S.results.get(c.id);
  let body;
  if (err) {
    body = [h('p.ez-say', h('b', 'The app said no, and explained why:')), errorAlert(err)];
  } else if (data.summary) {
    const { valid, invalid, with_warnings: odd } = data.summary;
    const problems = data.rows.flatMap((r) => [...r.errors, ...r.warnings.filter((w) => w.severity !== 'info')].map((e) => `Row ${r.row}: ${e.message}`));
    body = [
      h('p.ez-say', h('b', `The app checked ${fmt.plural(valid, 'student')}`), invalid ? ` and skipped ${fmt.plural(invalid, 'bad row')}.` : odd ? ', and warned that they are unusual.' : '. Everything was fine.'),
      problems.length > 0 && h('div.ez-note', icon('alert', 19), h('div', problems.slice(0, 4).map((x) => h('div', x)))),
    ];
  } else {
    const odd = (data.input?.warnings || []).filter((w) => w.severity !== 'info');
    body = [
      h('p.ez-say', h('b', 'The app answered, but with a warning:')),
      odd.length > 0 && h('div.ez-note', icon('alert', 19), h('div', odd.slice(0, 4).map((w) => h('div', w.message)))),
    ];
  }
  mount(el.message, h('div.ez-result', { 'aria-live': 'polite' },
    h('h3', NAMES[c.id] || c.title, ' ', helpDot(`What did we send?|${c.detail}`)),
    body,
    state === 'fail' && h('p.ez-say', 'This is not the answer we expected. The expert view shows the details.')));
}

export default {
  async mount(root) {
    const [manifest, samples] = await loadInto(root, head, ['stress', 'samples']);
    S.base = cleanRecord(samples.default);
    S.cases = buildCases(manifest, true);
    el.score = h('span.huge');
    el.say = h('p.ez-say', { 'aria-live': 'polite' });
    el.bar = h('i');
    el.run = h('button.btn.btn-primary', { type: 'button', 'data-tip': 'Run all tests|Sends all 24 tests, one after another. Takes a few seconds.', onclick: runAll }, icon('play', 17), `Run all ${S.cases.length} tests`);
    el.message = h('div', { style: { minHeight: '150px', scrollMargin: '130px 0 20px' } });
    for (const c of S.cases) el.tests.set(c.id, h('button.ez-test', { type: 'button', 'data-tip': `${NAMES[c.id] || c.title}|Click to send it and see the answer.`, onclick: () => open(c) }));
    mount(root, head(),
      card({},
        h('div.ez-test-head', el.score, h('div', el.say, h('div.ez-meter', { style: { marginTop: '8px' } }, el.bar)), el.run)),
      card({ title: 'What the app answers', tip: 'The answer|This is exactly what a user would see.' }, el.message),
      card({ title: 'The tests', tip: 'The tests|A green tick means the app handled it safely.' }, h('div.ez-tests', [...el.tests.values()])),
      h('p.ez-more', 'To try your own file or build an extreme student, open the ', h('a', { href: '#/stress', 'data-expert': '' }, 'expert view'), '.'));
    S.cases.forEach(drawTest);
    drawScore();
    drawMessage();
  },
};
