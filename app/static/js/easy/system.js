// Behind the scenes: the trip of one question from the browser to the models and back, a
// speed test with real requests, and four promises checked live against GET /health.

import { h, mount, fmt, icon, errorAlert } from '../dom.js';
import { api } from '../api.js';
import { store } from '../store.js';
import { OURS, WORDS, card, currentStudent, easyHead, loadInto, outcomeTag } from './kit.js';

const PLACES = [
  { icon: 'screen', name: 'Your screen', say: 'You choose a student.', tip: 'Your screen|The page only shows things. The thinking happens on the server.' },
  { icon: 'shield', name: 'The checker', say: 'Looks for missing or impossible values.', tip: 'The checker|If something is wrong, you get a clear message instead of a bad answer.' },
  { icon: 'cpu', name: 'The model', say: 'Works out the three chances.', tip: WORDS.model },
  { icon: 'target', name: 'The answer', say: 'Comes back to your screen.', tip: 'The answer|The result, how sure it is, and the reasons.' },
];
const HOPS_MS = 420;
const RUNS = 10;

const S = { samples: null, busy: false };
const el = { places: [] };

const head = () => easyHead('Behind the scenes', 'What happens when you press a button.');
const wait = (ms) => new Promise((r) => { setTimeout(r, ms); });
const light = (i) => el.places.forEach((p, j) => p.classList.toggle('on', j === i));

const askOnce = () => api.post('/predict', { model: OURS, record: currentStudent(S.samples).record, explain: false }, { quiet: true });

// One real question; the boxes light up more slowly than the server works, so people can follow.
async function send() {
  if (S.busy) return;
  S.busy = true;
  el.send.disabled = true;
  mount(el.sent, 'On its way…');
  try {
    const answer = askOnce();
    answer.catch(() => {}); // reported by the await below
    for (let i = 0; i < PLACES.length - 1; i += 1) {
      light(i);
      await wait(HOPS_MS);
    }
    const res = await answer;
    light(PLACES.length - 1);
    mount(el.sent, 'Answer: ', outcomeTag(res.prediction), ` after ${Math.round(res._roundTripMs)} milliseconds. The boxes light up slowly so you can follow.`);
  } catch (err) {
    light(-1);
    mount(el.sent, errorAlert(err));
  } finally {
    S.busy = false;
    el.send.disabled = false;
  }
}

async function speed() {
  el.speedButton.disabled = true;
  const times = [];
  try {
    for (let i = 0; i < RUNS; i += 1) {
      mount(el.speed, h('span.ez-say', `Question ${i + 1} of ${RUNS}…`));
      times.push((await askOnce())._roundTripMs);
    }
    times.sort((a, b) => a - b);
    const typical = (times[RUNS / 2 - 1] + times[RUNS / 2]) / 2;
    mount(el.speed, h('span.huge', `${Math.max(1, Math.round(typical))} ms`),
      h('span.ez-say', `for one answer. That is about ${fmt.int(Math.max(1, Math.floor(1000 / typical)))} answers in one second.`));
  } catch (err) {
    mount(el.speed, errorAlert(err));
  } finally {
    el.speedButton.disabled = false;
  }
}

function drawChecks(hl) {
  const item = (ok, good, bad, tip) => h(`li${ok ? '' : '.bad'}`, { 'data-tip': tip, tabindex: '0' }, icon(ok ? 'ok' : 'error', 21), h('span', ok ? good : bad));
  mount(el.checks,
    item(hl.status === 'ok', `${hl.models_loaded} models are ready`, 'The models are not ready', 'Ready|The models wait in memory, so answers come fast.'),
    item(hl.load_count === 1, 'The models were loaded only once', `The models were loaded ${hl.load_count} times`, 'Loaded once|They are read from disk at the start, not for every question.'),
    item(hl.checksums_verified !== false, 'The model files were not changed', 'The model files could not be checked', 'Not changed|Every model file has a fingerprint. It is checked at the start.'),
    item(!hl.forbidden_modules_imported?.length, 'Nothing is learning while you use it', 'Training code is loaded on the server', 'Not learning|The models finished learning before. Your questions do not change them.'));
}

export default {
  async mount(root) {
    [S.samples] = await loadInto(root, head, ['samples']);
    el.places = PLACES.map((p) => h('div.ez-place', { 'data-tip': p.tip, tabindex: '0' }, h('span.pic', icon(p.icon, 26)), h('b', p.name), h('p', p.say)));
    el.send = h('button.btn.btn-primary', { type: 'button', 'data-tip': 'Send a question|Sends the student you chose to the server and follows the trip.', onclick: send }, icon('play', 17), 'Send a question');
    el.sent = h('p.ez-say', { style: { marginTop: '16px', minHeight: '32px' }, 'aria-live': 'polite' }, 'Press the button and follow the question.');
    el.speed = h('div.ez-speed', { 'aria-live': 'polite', style: { minHeight: '52px' } }, h('span.ez-say', `Ask ${RUNS} questions in a row and measure the time.`));
    el.speedButton = h('button.btn', { type: 'button', 'data-tip': 'Speed test|1,000 milliseconds (ms) is one second.', onclick: speed }, icon('clock', 17), 'Test the speed');
    el.checks = h('ul.ez-checks');
    mount(root, head(),
      card({ title: 'The trip of one question', right: el.send }, h('div.ez-route', el.places), el.sent),
      card({ title: 'How fast is it?', right: el.speedButton }, el.speed),
      card({ title: 'Is everything in order?', tip: 'In order?|These four things are checked on the server right now.' }, el.checks),
      h('p.ez-more', 'For every address, live request and software version, open the ', h('a', { href: '#/system', 'data-expert': '' }, 'expert view'), '.'));
  },

  async show() {
    try { drawChecks(await store.refresh('health')); } catch (err) { mount(el.checks, errorAlert(err)); }
  },
};
