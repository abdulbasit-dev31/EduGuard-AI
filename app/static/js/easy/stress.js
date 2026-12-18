// Try to break it: one button sends 24 bad or strange inputs, the prepared files and requests
// of bench.js. A test passes when the app answers with a clear message or a careful answer.

import { h, mount, fmt, icon, toast, errorAlert } from '../dom.js';
import { asApiError, buildCases, cleanRecord, evaluate, prepare } from '../bench.js';
import { ROBOT, robot } from './art.js';
import { card, easyHead, helpDot, loadInto } from './kit.js';

const PAUSE_MS = 90; // so the class can follow each tick

// Plain names for the 24 cases.
const NAMES = {
  F01: 'A correct file', F02: 'Columns mixed up', F03: 'Columns missing', F04: 'An empty file', F05: 'Titles, no students',
  F06: 'A damaged file', F07: 'A photo, not a list', F08: 'An Excel file', F09: 'A letter', F10: 'A student aged 120',
  F11: 'A student aged 95', F12: 'An unknown course', F13: 'Numbers with commas', F14: 'A column twice', F15: '5,001 students',
  J01: 'No details at all', J02: 'Half a message', J03: 'An AI that is not there', J04: 'A file name only',
  J05: 'An impossible age', J06: 'Letters as a grade', J07: 'Three details gone', J08: 'A giant message', J09: 'An extreme student',
};

const S = { cases: [], base: null, results: new Map(), open: null, running: false };
const el = { tests: new Map() };

const head = (facts) => easyHead('Try to break it', 'We send broken files and impossible numbers. The app should explain the problem and never crash.', facts);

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
  el.say.textContent = !done.length ? 'tests done. Press the button to start.' : S.running ? 'Testing…' : 'handled safely.';
  el.run.disabled = S.running;
}

function drawTest(c) {
  const state = S.results.get(c.id)?.state;
  const b = el.tests.get(c.id);
  b.className = `ez-test ${state || ''}`;
  b.setAttribute('aria-pressed', String(S.open === c.id));
  mount(b, icon(ICONS[state] || 'play', 18), NAMES[c.id] || c.title);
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
    mount(el.message, h('div.ez-empty', robot(ROBOT.sg_fusionnet, { size: 70 }), h('p.ez-say', 'Click any test to see what the app answers.')));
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
    el.message = h('div', { style: { scrollMargin: '80px 0 20px' } });
    for (const c of S.cases) el.tests.set(c.id, h('button.ez-test', { type: 'button', 'data-tip': `${NAMES[c.id] || c.title}|Click to send it and see the answer.`, onclick: () => open(c) }));
    const files = S.cases.filter((c) => c.kind === 'file').length;
    mount(root, head([
      ['Cases', `${files} files + ${S.cases.length - files} JSON`],
      ['Answers', '200 400 404 413 415 422'],
      ['Files', 'GET /stress', { href: '/stress' }],
    ]),
      h('section.ez-card.ez-test-head', el.run, el.score, h('div', el.say, h('div.ez-meter', el.bar))),
      h('div.ez-lab',
        card({ title: `${S.cases.length} tests`, tip: 'The tests|A green tick means the app handled it safely.' }, h('div.ez-tests', [...el.tests.values()])),
        card({ title: 'What the app answers', tip: 'The answer|This is exactly what a user would see.' }, el.message)));
    S.cases.forEach(drawTest);
    drawScore();
    drawMessage();
  },
};
