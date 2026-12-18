// Parts of the AI: switch one part of the model off and see the score that the retrained
// model got without it (averages over five training runs). Below it: what the extra lessons
// of the final model brought. Every number comes from GET /benchmarks.

import { h, mount, fmt, icon, HEX } from '../dom.js';
import { lessons, part as picture } from './art.js';
import { card, easyHead, helpDot, loadInto } from './kit.js';

const PARTS = [
  { variant: 'E_no_semantic_groups', art: 'sorter', name: 'The sorter', what: 'Puts the 36 details into 8 groups that belong together.', tip: 'The sorter|Experts call it semantic grouping. Without it the details are cut into 8 random-looking pieces.' },
  { variant: 'B_no_attention', art: 'connector', name: 'The connector', what: 'Sees how the groups affect each other.', tip: 'The connector|Experts call it self-attention. It decides which groups matter together for this student, such as money and grades.' },
  { variant: 'C_no_dense_fusion', art: 'reader', name: 'The second reader', what: 'Reads everything at once, for a second opinion.', tip: 'The second reader|Experts call it the residual dense branch. Its answer is mixed with the first one.' },
  { variant: 'D_plain_ce', art: 'fair', name: 'Fair practice', what: 'Gives small groups extra attention while learning.', tip: 'Fair practice|Experts call it class-balanced focal loss. Without it the AI mostly learns from the biggest group.' },
];

const S = { off: null, rows: null };
const el = { parts: [] };

const head = (facts) => easyHead('Parts of the AI', 'Our AI has four special parts. Click one to switch it off and see what happens.', facts);

const bar = (label, row, color, tip) => h('div.ez-row', { 'data-tip': tip, tabindex: '0' },
  h('span.name', label),
  h('span.ez-bar', h('i', { style: { width: `${row.macro_f1_mean * 100}%`, background: color } })),
  h('b.v', fmt.num(row.macro_f1_mean * 100, 1)));

function lessonsCard(t) {
  const row = (name) => t.cross_validation.find((r) => r.model === name);
  const before = row(t.before);
  const after = row(t.after);
  const measured = `Average of ${after.runs} tests on ${fmt.int(t.students)} students. The 664 exam students were not used.`;
  return card({ title: 'Extra lessons', tip: `Extra lessons|We trained ${t.teachers} teacher AIs. Each one judged students it had never seen. Our AI then learned from the real results and from their opinions. Experts call it self-distillation.` },
    h('div.ez-lessons', lessons(t.teachers), h('p', h('b', `${t.teachers} teacher AIs`), ' taught our AI what they know.')),
    h('div.ez-rows',
      bar('Before', before, HEX.ink4, `Before the extra lessons|${measured}`),
      bar('After', after, HEX.accent, `After the extra lessons|${measured}`)));
}

function draw() {
  el.parts.forEach((b, i) => {
    const off = PARTS[i].variant === S.off;
    b.setAttribute('aria-pressed', String(off));
    mount(b.querySelector('.state'), icon(off ? 'x' : 'check', 16), off ? 'Off' : 'On');
  });
  const full = S.rows.get('A_full');
  const now = S.off ? S.rows.get(S.off) : full;
  const part = PARTS.find((p) => p.variant === S.off);
  const change = (now.macro_f1_mean - full.macro_f1_mean) * 100;
  const lower = now.seeds_below_A_macro_f1;
  mount(el.out,
    h('div.ez-rows',
      bar('All parts on', full, HEX.accent, 'All parts on|The complete AI before its extra lessons, trained five times. This is the average score out of 100.'),
      part && bar('Without this part', now, HEX.ink4, `Without ${part.name.toLowerCase()}|The same AI trained five times without this part.`)),
    h('p.ez-say', { 'aria-live': 'polite' }, part
      ? ['Without ', h('b', part.name.toLowerCase()), ', the score goes ', h('b', change < 0 ? `down by ${fmt.num(-change, 1)} points` : `up by ${fmt.num(change, 1)} points`),
        `. It was lower in ${lower} of 5 tries. This is a small change: a hint, not proof. `,
        helpDot('Why not proof?|Each AI was trained five times and the score changes a little every time. These differences are small enough to be luck.')]
      : 'Everything is on. Click a part above to switch it off.'));
}

export default {
  async mount(root) {
    const [b] = await loadInto(root, head, ['benchmarks']);
    S.rows = new Map(b.ablation.multiseed.map((r) => [r.variant, r]));
    el.out = h('div', { style: { minHeight: '124px' } });
    el.parts = PARTS.map((p) => h('button.ez-part', { type: 'button', 'aria-pressed': 'false', 'data-tip': p.tip, onclick: () => { S.off = S.off === p.variant ? null : p.variant; draw(); } },
      picture(p.art), h('b', p.name), h('span.what', p.what), h('span.state')));
    const delta = (prefix) => {
      const row = b.ablation.multiseed.find((r) => r.variant.startsWith(prefix));
      return row ? fmt.signed(row.delta_macro_f1_mean, 3) : '–';
    };
    mount(root, head([
      ['ΔMacro-F1, 5 seeds', `attention ${delta('B')} · dense ${delta('C')} · loss ${delta('D')} · groups ${delta('E')}`],
    ]),
      h('div.ez-parts', el.parts),
      h('div.ez-cols',
        card({ title: 'The score', tip: 'Score|Out of 100. All three results count the same. Experts call it Macro-F1.' }, el.out),
        lessonsCard(b.final_training)));
    draw();
  },
};
