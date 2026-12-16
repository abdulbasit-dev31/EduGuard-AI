// What each part does: switch one part of the model off and see the score that the retrained
// model got without it. Scores are the averages over five training runs in GET /benchmarks.

import { h, mount, fmt, icon, HEX } from '../dom.js';
import { card, easyHead, helpDot, loadInto } from './kit.js';

const PARTS = [
  { variant: 'B_no_attention', icon: 'link', name: 'The connector', what: 'Sees how the groups affect each other, such as money and grades.', tip: 'The connector|Experts call it self-attention. It decides which groups matter together for this student.' },
  { variant: 'C_no_dense_fusion', icon: 'eye', name: 'The second reader', what: 'Reads all 36 details at once, as a second opinion.', tip: 'The second reader|Experts call it the residual dense branch. Its answer is mixed with the first one.' },
  { variant: 'D_plain_ce', icon: 'scale', name: 'Fair practice', what: 'Gives small groups extra attention while learning.', tip: 'Fair practice|Experts call it class-balanced focal loss. Without it the model mostly learns from the biggest group.' },
  { variant: 'E_no_semantic_groups', icon: 'grid', name: 'The sorter', what: 'Sorts the 36 details into 8 groups that belong together.', tip: 'The sorter|Experts call it semantic grouping. Without it the details are cut into 8 random-looking pieces.' },
];

const S = { off: null, rows: null };
const el = { parts: [] };

const head = () => easyHead('What each part does', 'Our model has four special parts. Switch one off and see what happens to the score.');

function draw() {
  el.parts.forEach((b, i) => {
    const off = PARTS[i].variant === S.off;
    b.setAttribute('aria-pressed', String(off));
    mount(b.querySelector('.state'), icon(off ? 'x' : 'check', 16), off ? 'Switched off' : 'On');
  });
  const full = S.rows.get('A_full');
  const now = S.off ? S.rows.get(S.off) : full;
  const part = PARTS.find((p) => p.variant === S.off);
  const change = (now.macro_f1_mean - full.macro_f1_mean) * 100;
  const bar = (label, row, color, tip) => h('div.ez-row', { 'data-tip': tip, tabindex: '0' },
    h('span.name', label),
    h('span.ez-bar', h('i', { style: { width: `${row.macro_f1_mean * 100}%`, background: color } })),
    h('b.v', fmt.num(row.macro_f1_mean * 100, 1)));
  const lower = now.seeds_below_A_macro_f1;
  mount(el.out,
    h('div.ez-rows',
      bar('All parts on', full, HEX.accent, 'All parts on|The complete model, trained five times. This is the average score out of 100.'),
      part && bar('Without this part', now, HEX.ink4, `Without ${part.name.toLowerCase()}|The same model trained five times without this part.`)),
    h('p.ez-say', { style: { marginTop: '14px' }, 'aria-live': 'polite' }, part
      ? ['Without ', h('b', part.name.toLowerCase()), ', the score goes ', h('b', change < 0 ? `down by ${fmt.num(-change, 1)} points` : `up by ${fmt.num(change, 1)} points`),
        `. It was lower in ${lower} of 5 tries. `,
        helpDot('Is this proof?|No. Each model was trained five times and the score changes a little every time. These differences are small enough to be luck.')]
      : 'Everything is on. Click a part above to switch it off.'),
    part && h('p.ez-more', 'These changes are small, so they are hints and not proof.'));
}

export default {
  async mount(root) {
    const [b] = await loadInto(root, head, ['benchmarks']);
    S.rows = new Map(b.ablation.multiseed.map((r) => [r.variant, r]));
    el.out = h('div', { style: { minHeight: '190px' } });
    el.parts = PARTS.map((p) => h('button.ez-part', { type: 'button', 'aria-pressed': 'false', 'data-tip': p.tip, onclick: () => { S.off = S.off === p.variant ? null : p.variant; draw(); } },
      h('span.pic', icon(p.icon, 25)), h('b', p.name), h('span.what', p.what), h('span.state')));
    mount(root, head(),
      card({ step: '1', title: 'Click a part to switch it off' }, h('div.ez-parts', el.parts)),
      card({ step: '2', title: 'See the score', tip: 'Score|Out of 100. All three results count the same. Experts call it Macro-F1.' }, el.out),
      h('p.ez-more', 'For every training run, the settings search and the error study, open the ', h('a', { href: '#/ablation', 'data-expert': '' }, 'expert view'), '.'));
    draw();
  },
};
