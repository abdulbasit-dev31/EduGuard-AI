// The data: who the students are, what happened to them, whether the file is clean and how it
// was shared out. Every number comes from GET /dataset (written by src/dataset_analysis.py and
// recounted from the raw file in tests/test_dataset_analysis.py).

import { h, mount, fmt, icon, panel, HEX, CLASSES } from '../dom.js';
import { fieldIndex } from '../store.js';
import { photo } from './art.js';
import { OUTCOME, card, easyHead, labelOf, loadInto, outOf100, outcomeIcon } from './kit.js';

const SPLITS = [
  { key: 'train', name: 'Learning', say: 'The AI studies these students and what happened to them.' },
  { key: 'val', name: 'Practice test', say: 'Used to choose the best settings.' },
  { key: 'test', name: 'Final exam', say: 'Locked away. The AI never learned from them.' },
];
const sum = (list) => list.reduce((a, b) => a + b, 0);

const head = () => easyHead('The data', 'The AI learned from real students of the past.');

function who(d) {
  const women = outOf100([d.women, d.men])[0];
  const fact = (big, say, tip) => h('div.ez-fact', { 'data-tip': tip, tabindex: '0' }, h('b', big), h('span', say));
  return card({ title: 'Who are they?', tip: `Where is it from?|${d.source}. It is a public dataset that researchers use: number 697 of the UCI collection.` },
    h('div.ez-who-are', photo('studying', 'A student behind an open book'),
      h('div.ez-two',
        fact(fmt.int(d.students), 'students in Portugal', `${d.source}|Each student is one row of a table. They started their course between 2008 and 2019.`),
        fact(String(d.courses), 'different courses', 'Courses|Nursing is the biggest one. There are also management, social service, computing and more.'),
        fact(`${d.age.median} years`, 'typical starting age', `Age|The youngest was ${d.age.youngest}, the oldest ${d.age.oldest}. ${outOf100([d.age.share_20_or_younger, 1 - d.age.share_20_or_younger])[0]} of 100 were 20 or younger.`),
        fact(`${women} of 100`, 'are women', `Women and men|${fmt.int(d.women)} women and ${fmt.int(d.men)} men.`))));
}

function what(d) {
  const share = outOf100(d.outcomes);
  return card({ title: 'What happened to them?', tip: 'The result|This is what the AI has to guess. It was written down when the normal time of the course was over.' },
    h('div.ez-rows.tall', [2, 0, 1].map((i) => {
      const c = CLASSES[i];
      return h(`div.ez-row.o-${c}`, { 'data-tip': `${labelOf(c)}: ${share[i]} of 100|${OUTCOME[c].tip.split('|')[1]}`, tabindex: '0' },
        h('span.name', outcomeIcon(c, 19), labelOf(c)),
        h('span.ez-bar', h('i', { style: { width: `${(d.outcomes[i] / Math.max(...d.outcomes)) * 100}%`, background: HEX[c] } })),
        h('b.v', fmt.int(d.outcomes[i])));
    })),
    h('p.ez-say', 'The groups are not equally big. While learning, a mistake in a small group counts more, so the AI cannot ignore it.'));
}

function shared(d) {
  return card({ title: 'How did the AI use them?', tip: 'Why three parts?|An exam is only fair with new questions. So the last part was kept away from the AI.' },
    h('div.ez-share', SPLITS.map((x) => {
      const n = sum(d.splits[x.key]);
      return h(`span.${x.key}`, { style: { flexGrow: String(n) }, 'data-tip': `${x.name}|${fmt.int(n)} of the ${fmt.int(d.students)} students. In each part the three results are mixed in the same way.`, tabindex: '0' }, fmt.int(n));
    })),
    h('ul.ez-legend', SPLITS.map((x) => h(`li.${x.key}`, h('i'), h('span', h('b', `${x.name}. `), x.say)))));
}

function clean(d, schema) {
  const q = d.quality;
  const [code, empty] = Object.entries(q.empty_by_course)[0];
  const course = fieldIndex(schema).get('Course').options.find((o) => String(o.code) === code)?.label;
  const line = (ok, good, bad, tip) => h(`li${ok ? '' : '.bad'}`, { 'data-tip': tip, tabindex: '0' }, icon(ok ? 'ok' : 'error', 20), h('span', ok ? good : bad));
  return card({ title: 'Is the data clean?', tip: 'Clean|We looked for mistakes in the file before we used it.' },
    h('ul.ez-checks',
      line(q.missing_cells === 0, 'Nothing is missing', `${q.missing_cells} boxes are empty`, `Nothing is missing|All ${d.features} details are filled in for all ${fmt.int(d.students)} students.`),
      line(q.duplicate_rows === 0, 'Nothing is repeated', `${q.duplicate_rows} rows are repeated`, 'Nothing is repeated|No two rows of the file are the same.'),
      line(q.passed_more_than_taken + q.grade_without_pass === 0, 'The numbers make sense', 'Some numbers do not fit together', 'The numbers make sense|For example, nobody passed more subjects than they took.'),
      line(q.students_in_two_splits === 0, 'No exam student was used for learning', 'Some students are in two parts', 'A fair exam|We checked that no student is in two parts.'),
      h('li.warn', { 'data-tip': `${empty} empty study records|They are all from one course: ${course}. Their subjects, exams and grades are all zero, so the AI knows less about them.`, tabindex: '0' },
        icon('alert', 20), h('span', `One weak point: ${empty} students have no study record`))));
}

// Expert view only: counts per split, and where the file comes from.
function details(d) {
  const row = (name, counts) => h('tr', h('th', { scope: 'row' }, name),
    [...counts, sum(counts)].map((n) => h('td.r.num', fmt.int(n))), counts.map((n) => h('td.r.num', fmt.pct(n / sum(counts)))));
  const link = (href, text) => h('a', { href, target: '_blank', rel: 'noopener' }, text);
  return h('div.tech.ez-tech', panel({
    title: 'Outcome counts per split', sub: 'Stratified 70 / 15 / 15 split with seed 42, locked by row index.', flush: true,
    body: h('div.table-wrap', h('table.table.compact',
      h('thead', h('tr', h('th', 'Split'), [...CLASSES, 'Total'].map((c) => h('th.r', c)), CLASSES.map((c) => h('th.r', `${c} %`)))),
      h('tbody', row('All', d.outcomes), row('Train', d.splits.train), row('Validation', d.splits.val), row('Test', d.splits.test)))),
    foot: h('span', `${d.name}, ${d.source}. Enrolments ${d.joined}. Licence ${d.license}. `, link(d.url, 'Dataset'), ' · ', link(d.paper, 'Data paper'),
      '. SHA-256 of data/raw/data.csv: ', h('code', `${d.sha256.slice(0, 16)}…`)),
  }));
}

export default {
  async mount(root) {
    const [{ dataset: d }, schema] = await loadInto(root, head, ['dataset', 'schema']);
    mount(root, head(), h('div.ez-cols', who(d), what(d), shared(d), clean(d, schema)), details(d));
  },
};
