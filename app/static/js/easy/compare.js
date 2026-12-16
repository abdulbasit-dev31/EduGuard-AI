// Ask all 5 models: the same student goes to our model and four others (POST /compare encodes
// the record once for all of them). Each model drops its vote into one of three boxes.

import { h, mount, fmt, icon, toast, errorAlert, skeleton, CLASSES } from '../dom.js';
import { api } from '../api.js';
import { store } from '../store.js';
import {
  MODEL_HELP, OURS, OUTCOME, WORDS, actualOf, card, currentStudent, easyHead, helpDot, loadInto, outcomeIcon, studentName, studentPicker, truthLine,
} from './kit.js';

const S = { samples: null, agreed: null, seq: 0, stale: false };
const el = {};
let ctx = null;

const head = () => easyHead('Ask all 5 models', 'Five computer models look at the same student. When they agree, you can trust the answer more.');

// How often the models were right on the test students when exactly n of 5 agreed.
function agreementRecord(benchmarks) {
  const { probabilities, actual } = benchmarks.test_set;
  const keys = Object.keys(probabilities);
  const out = new Map();
  actual.forEach((truth, i) => {
    const votes = new Map();
    for (const k of keys) {
      const p = probabilities[k][i];
      const pick = CLASSES[p.indexOf(Math.max(...p))];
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
  const unsure = r.uncertainty?.low_confidence;
  return h(`div.ez-voter${ours ? '.ours' : ''}`, { 'data-tip': MODEL_HELP[r.model], tabindex: '0' },
    icon('cpu', 18), h('span', r.model_name, ours && ' (ours)'),
    h('small', { 'data-tip': `${fmt.pct(r.confidence, 0)} sure|${WORDS.sure.split('|')[1]}` }, unsure && 'not sure, ', fmt.pct(r.confidence, 0)));
}

function draw({ results }, source) {
  const votes = CLASSES.map((c) => ({ c, list: results.filter((r) => r.prediction === c) }));
  const most = Math.max(...votes.map((v) => v.list.length));
  const winners = votes.filter((v) => v.list.length === most);
  const tie = winners.length > 1;
  const winner = winners[0].c;
  const past = tie ? null : S.agreed?.get(most);
  mount(el.result,
    h('p.ez-vote-line', { 'aria-live': 'polite' }, tie
      ? 'The models do not agree. A person should decide.'
      : most === results.length ? `All ${most} models say ${winner}.` : `${most} of ${results.length} models say ${winner}.`),
    h('div.ez-votes', votes.map(({ c, list }) => h(`div.ez-box.o-${c}${!tie && c === winner ? '.win' : ''}`,
      h('header', { 'data-tip': OUTCOME[c].tip, tabindex: '0' }, h('span', outcomeIcon(c, 22), c), h('b', String(list.length))),
      list.length ? list.map(voter) : h('p.none', 'No votes')))),
    h('div', { style: { display: 'grid', gap: '10px', marginTop: '16px' } },
      past && h('p.ez-say', `When ${most === 5 ? 'all 5' : `only ${most} of 5`} models agreed on past students, they were right `,
        h('b', `${Math.round((past.right / past.total) * 100)} times out of 100`), '. ', helpDot(`How do we know?|We checked the 664 test students. ${most === 5 ? 'All five' : `${most} of five`} agreed on ${past.total} of them and were right on ${past.right}.`)),
      !tie && truthLine(actualOf(source), winner)));
  el.name.textContent = studentName(source);
}

export default {
  async mount(root, context) {
    ctx = context;
    [S.samples] = await loadInto(root, head, ['samples']);
    const picker = studentPicker(S.samples, (err) => toast(err.message, 'error'));
    el.result = h('div', { style: { minHeight: '300px' } }, skeleton(280));
    el.name = h('span');
    mount(root, head(),
      card({ step: '1', title: 'Choose a student', right: h('a.btn', { href: '#/predict', 'data-tip': 'Change the details|Open this same student in "Check a student".' }, icon('edit', 17), 'Change details') }, picker.node),
      card({ step: '2', title: 'See the votes', tip: 'Votes|Each model gives one answer. The number beside it is how sure that model is.', sub: ['Student: ', el.name] }, el.result),
      h('p.ez-more', 'For speeds, reasons and exact numbers, open the ', h('a', { href: '#/compare', 'data-expert': '' }, 'expert view'), '.'));
    picker.sync();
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
