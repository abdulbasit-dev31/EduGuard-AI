// Ask 5 AIs: the same student goes to our model and four others (POST /compare encodes the
// record once for all of them). Each one is drawn as a small robot with its answer.

import { h, mount, fmt, icon, toast, errorAlert, skeleton, CLASSES } from '../dom.js';
import { api } from '../api.js';
import { store } from '../store.js';
import { ROBOT, robot } from './art.js';
import { MODEL_HELP, OURS, WORDS, modelName, actualOf, currentStudent, easyHead, helpDot, loadInto, outcomeTag, studentName, studentStrip, truthLine } from './kit.js';

const S = { samples: null, agreed: null, seq: 0, stale: false };
const el = {};
let ctx = null;

const head = (facts) => easyHead('Ask 5 AIs', 'Five AIs look at the same student. When they agree, you can trust the answer more.', facts);

// How often the models were right on the test students when exactly n of 5 agreed.
function agreementRecord(benchmarks) {
  const { probabilities, predicted, actual } = benchmarks.test_set;
  const keys = Object.keys(probabilities);
  const out = new Map();
  actual.forEach((truth, i) => {
    const votes = new Map();
    for (const k of keys) {
      const p = probabilities[k][i];
      const pick = CLASSES[predicted ? predicted[k][i] : p.indexOf(Math.max(...p))]; // unrounded answer
      votes.set(pick, (votes.get(pick) || 0) + 1);
    }
    const [pick, n] = [...votes].sort((a, b) => b[1] - a[1])[0];
    const tie = [...votes.values()].filter((v) => v === n).length > 1;
    if (tie) return;
    const row = out.get(n) || { total: 0, right: 0 };
    row.total += 1;
    if (pick === truth) row.right += 1;
    out.set(n, row);
  });
  return out;
}

async function run() {
  const seq = ++S.seq;
  const { record, source } = currentStudent(S.samples);
  el.result.style.opacity = '.5';
  try {
    const out = await api.post('/compare', { record, explain: false });
    if (seq === S.seq) draw(out, source);
  } catch (err) {
    if (seq !== S.seq) return;
    mount(el.result, errorAlert(err, { actions: [h('button.btn.btn-sm', { type: 'button', onclick: run }, icon('refresh', 15), 'Try again')] }));
  } finally {
    if (seq === S.seq) el.result.style.opacity = '';
  }
}

function voter(r) {
  const ours = r.model === OURS;
  const low = r.uncertainty?.low_confidence;
  return h(`div.ez-vote.o-${r.prediction}${ours ? '.ours' : ''}`, { 'data-tip': MODEL_HELP[r.model], tabindex: '0' },
    robot(ROBOT[r.model], { size: 66, star: ours }),
    h('b', ours ? modelName(OURS) : r.model_name),
    outcomeTag(r.prediction),
    h('small', { 'data-tip': `${fmt.pct(r.confidence, 0)} sure|${WORDS.sure.split('|')[1]}` }, low ? `${fmt.pct(r.confidence, 0)}, not sure` : `${fmt.pct(r.confidence, 0)} sure`));
}

function draw({ results }, source) {
  const votes = CLASSES.map((c) => ({ c, n: results.filter((r) => r.prediction === c).length }));
  const most = Math.max(...votes.map((v) => v.n));
  const winners = votes.filter((v) => v.n === most);
  const tie = winners.length > 1;
  const winner = winners[0].c;
  const past = tie ? null : S.agreed?.get(most);
  mount(el.result,
    h('p.ez-vote-line', { 'aria-live': 'polite' }, `${studentName(source)}: `, tie
      ? 'the AIs do not agree. A person should decide.'
      : [most === results.length ? `all ${most} AIs say ` : `${most} of ${results.length} AIs say `, outcomeTag(winner, 20)]),
    h('div.ez-votes', results.map(voter)),
    h('div.ez-answer-foot',
      (!tie && truthLine(actualOf(source), winner, most === results.length ? 'They were' : 'Most were')) || h('span'),
      past && h('p.ez-say', most === 5 ? 'When all 5 agree, they are right ' : `When only ${most} of 5 agree, they are right `,
        h('b', `${Math.round((past.right / past.total) * 100)} times out of 100`), ' ',
        helpDot(`How do we know?|We checked the 664 test students. ${most === 5 ? 'All five' : `${most} of five`} agreed on ${past.total} of them and were right on ${past.right}.`))));
}

export default {
  async mount(root, context) {
    ctx = context;
    [S.samples] = await loadInto(root, head, ['samples']);
    const strip = studentStrip(S.samples, (err) => toast(err.message, 'error'));
    el.result = h('section.ez-card', { style: { minHeight: '280px' } }, skeleton(250));
    mount(root, head([
      ['Baselines', 'MLP · ResMLP · 1D-CNN · TabNet'],
      ['Input', 'encoded once'],
      ['API', 'POST /compare'],
    ]), strip.node, el.result);
    strip.sync();
    store.on('record', () => {
      if (ctx.isActive()) run();
      else S.stale = true;
    });
    store.need('benchmarks').then((b) => { S.agreed = agreementRecord(b); }).catch(() => {}).finally(run);
  },

  show() {
    if (S.stale) run();
    S.stale = false;
  },
};
