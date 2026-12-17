// The features: the 36 details in their 8 groups. Choose a group, then a detail, and see what
// happened to the students with each value, and how much our AI uses that detail.
// All numbers come from GET /dataset: the bars count all 4,424 students, the use is the mean
// absolute SHAP value over the 664 test students.

import { h, mount, fmt, icon, panel, sortableTable, CLASSES } from '../dom.js';
import { GROUPS, card, easyHead, fieldWords, labelOf, loadInto, outcomeIcon } from './kit.js';

const FEW = 50; // smaller parts are drawn, but the sentence under the chart leaves them out
const MIXED = 'All others';
const KIND = { grade20: 'grade, 0 to 20', grade200: 'grade, 0 to 200', order: 'rank', rate: 'rate, %', age: 'years' };
const LINK = [[0.295, 'Strong link', 'strong'], [0.145, 'Some link', 'some'], [0, 'Weak link', 'weak']]; // Cramér's V

const S = { data: null, group: 'Sem-2', field: null };
const el = { groups: new Map() };

const head = () => easyHead('The features', 'A feature is one detail about a student. The AI reads 36 of them, in 8 groups.');
const perHundred = (part, i) => Math.round((part.outcomes[i] / part.n) * 100);
const inGroup = (short) => S.data.fields.filter((f) => f.group === short).sort((a, b) => b.shap - a.shap);

function useText(shap) {
  const p = Math.round(shap * 100);
  const word = shap >= 0.04 ? 'a lot' : shap >= 0.015 ? 'somewhat' : 'only a little';
  return `Our AI uses it ${word}: on average it moves the answer by ${shap < 0.01 ? 'less than 1 point' : `about ${fmt.plural(p, 'point')}`} out of 100.`;
}

// ------------------------------------------------------------------ the details of one group
function drawList() {
  const most = Math.max(...S.data.fields.map((f) => f.shap));
  mount(el.list,
    h('header.ez-card-head', h('h2', GROUPS[S.group].label), h('p', 'Used by our AI')),
    h('div.ez-details', inGroup(S.group).map((f) => {
      const { label, tip } = fieldWords(f.name);
      return h('button.ez-detail', {
        type: 'button', 'aria-pressed': String(f.name === S.field), 'data-tip': `${label}|${tip} ${useText(f.shap)}`, onclick: () => choose(S.group, f.name),
      }, h('span', label), h('span.ez-bar', h('i', { style: { width: `${Math.max(1.5, (f.shap / most) * 100)}%` } })));
    })));
}

// ------------------------------------------------------------------ one detail and the results
// One sentence read from the bars: the part with the most and the part with the fewest dropouts.
function sentence(parts) {
  const big = parts.filter((p) => p.n >= FEW && p.label !== MIXED).map((p) => ({ ...p, share: perHundred(p, 0) })).sort((a, b) => b.share - a.share);
  if (big.length < 2) return 'Almost everybody is in one group, so there is nothing to compare.';
  const [high, low] = [big[0], big[big.length - 1]];
  if (high.share - low.share < 5) return `Hardly any difference: in every group ${low.share} to ${high.share} of 100 students dropped out.`;
  return [h('b', high.label), `: ${high.share} of 100 dropped out. `, h('b', low.label), `: ${low.share} of 100.`];
}

function bar(part) {
  const share = CLASSES.map((c, i) => perHundred(part, i));
  return h('div.ez-part-row', { 'data-tip': `${part.label}|${fmt.plural(part.n, 'student')}: ${CLASSES.map((c, i) => `${fmt.int(part.outcomes[i])} ${labelOf(c)}`).join(', ')}.`, tabindex: '0' },
    h('span.name', part.label),
    h('span.ez-stack', CLASSES.map((c, i) => part.outcomes[i] > 0 && h(`i.o-${c}`, { style: { flexGrow: String(part.outcomes[i]) } }, share[i] >= 7 && String(share[i])))),
    h('small', fmt.int(part.n)));
}

function drawChart() {
  const f = S.data.fields.find((x) => x.name === S.field);
  const { label, tip } = fieldWords(f.name);
  const [, word, level] = LINK.find(([from]) => f.link >= from);
  mount(el.chart,
    h('header.ez-card-head',
      h('div', h('h2', label), h('p', tip)),
      h(`span.ez-link.${level}`, { 'data-tip': `${word}|How closely this detail goes together with the result, for all ${fmt.int(S.data.dataset.students)} students. It does not prove that one causes the other.`, tabindex: '0' }, icon('link', 15), word)),
    h('div.ez-part-row.heads', h('span', 'Of 100 students'), h('span', CLASSES.map((c) => h(`span.o-${c}`, outcomeIcon(c, 15), labelOf(c)))), h('small', 'How many')),
    h('div.ez-part-rows', f.parts.map(bar)),
    h('p.ez-say', sentence(f.parts)));
}

function choose(group, field) {
  const list = inGroup(group);
  S.group = group;
  S.field = (list.find((f) => f.name === field) || list[0]).name;
  for (const [short, b] of el.groups) b.setAttribute('aria-pressed', String(short === group));
  drawList();
  drawChart();
}

// ------------------------------------------------------------------ expert view only
function table() {
  const open = (f) => {
    choose(f.group, f.name);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };
  const columns = [
    { key: 'name', label: 'Feature (UCI name)', render: (f) => h('span', { title: fieldWords(f.name).tip }, f.name) },
    { key: 'group', label: 'Group' },
    { key: 'kind', label: 'Type', format: (v) => KIND[v] || v },
    { key: 'distinct', label: 'Values', align: 'r' },
    { key: 'range', label: 'Min / median / max', sort: false, render: (f) => h('span.num', f.range ? [f.range[0], f.range[1], f.range[3]].map(fmt.value).join(' / ') : 'codes') },
    { key: 'link', label: 'Cramér’s V', align: 'r', title: 'Link between the parts in the chart and the outcome, all 4,424 students: 0 none, 1 perfect', format: (v) => fmt.num(v, 2) },
    { key: 'shap', label: 'Mean |SHAP|', align: 'r', title: 'Mean absolute SHAP value for the predicted class, 664 test students', format: (v) => fmt.num(v, 3) },
    { key: 'permutation_f1', label: 'F1 loss if shuffled', align: 'r', title: 'Permutation importance: mean drop of the test Macro-F1 over 30 shuffles', format: (v) => fmt.signed(v, 3) },
    { key: 'dropout_direction', label: 'Value vs P(Dropout)', align: 'r', title: 'Rank correlation between the value and its SHAP value for Dropout. Negative: a higher value lowers the chance of Dropout in our model', sortValue: (f) => f.dropout_direction ?? 0, format: (v) => (v == null ? '–' : fmt.signed(v, 2)) },
  ];
  return h('div.tech.ez-tech', panel({
    title: 'All 36 features', sub: 'Click a column to sort; click a row to see its chart. No feature has missing values.', flush: true,
    body: sortableTable({ columns, rows: S.data.fields, compact: true, initialSort: { key: 'shap', dir: 'desc' }, onRowClick: open }),
    foot: [
      h('span', 'SHAP and shuffling agree on the strongest features and differ on the small ones: features that say the same thing share their importance, so shuffling one of them alone changes little. The last column is the effect inside the model while the other features stay in place, so its sign can differ from the chart.'),
      h('span', 'Features that go together the most (Spearman): ', S.data.dataset.related_pairs.map((p) => `${p.a} and ${p.b} ${fmt.num(p.rank_correlation, 2)}`).join('; '), '.')],
  }));
}

function apply(params) {
  const group = params?.get('group');
  if (GROUPS[group]) choose(group, params.get('field'));
}

export default {
  async mount(root) {
    [S.data] = await loadInto(root, head, ['dataset']);
    el.list = card();
    el.chart = card();
    const tabs = Object.entries(GROUPS).map(([short, g]) => {
      const b = h('button.ez-tab', { type: 'button', 'data-tip': g.tip, onclick: () => choose(short) },
        h('span.pic', icon(g.icon, 19)), h('b', g.label), h('small', `${inGroup(short).length} details`));
      el.groups.set(short, b);
      return b;
    });
    mount(root, head(),
      h('div.ez-tabs', { role: 'group', 'aria-label': 'Choose a group' }, tabs),
      h('div.ez-feature', el.list, el.chart),
      table());
    choose(S.group);
  },

  show: apply,
};
