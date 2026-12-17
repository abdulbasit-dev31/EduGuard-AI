// Home: what the app is for, in one look. A photo, one question, two buttons, and the three
// answers the AI can give.

import { h, icon, mount, CLASSES } from '../dom.js';
import { photo } from './art.js';
import { OUTCOME, outcomeIcon } from './kit.js';

const ANSWERS = {
  Dropout: { photo: 'leaving', alt: 'A person with a backpack, seen from behind, on a street', say: 'Leaves university without finishing.' },
  Enrolled: { photo: 'studying', alt: 'A student behind an open book, next to a pile of books', say: 'Needs more time to finish.' },
  Graduate: { photo: 'graduates', alt: 'Graduates in gowns, seen from behind', say: 'Finishes the course on time.' },
};

export default {
  async mount(root) {
    mount(root,
      h('section.ez-hero',
        h('div.ez-hero-text',
          h('h1', 'Will this student finish university?'),
          h('p', 'EduGuard AI looks at a student’s record and shows who may need help, while there is still time.'),
          h('div.ez-hero-actions',
            h('a.btn.btn-primary', { href: '#/predict' }, icon('user', 18), 'Check a student'),
            h('a.btn', { href: '#/batch' }, icon('users', 18), 'Check a class'))),
        h('figure', photo('campus', 'A COMSATS University building with a long path and trees in front'),
          h('figcaption', 'COMSATS Abbottabad. Photo: Majidiqbalwiki, ', h('a', { href: 'https://creativecommons.org/licenses/by-sa/3.0/', target: '_blank', rel: 'noopener' }, 'CC BY-SA 3.0')))),
      h('h2.ez-title', 'The AI gives one of three answers'),
      h('div.ez-answers', CLASSES.map((c) => h(`article.ez-kind.o-${c}`, { 'data-tip': OUTCOME[c].tip, tabindex: '0' },
        photo(ANSWERS[c].photo, ANSWERS[c].alt),
        h('div', h('span.pic', outcomeIcon(c, 20)), h('div', h('h3', OUTCOME[c].label), h('p', ANSWERS[c].say)))))),
      h('nav.ez-learn', { 'aria-label': 'Learn more' },
        h('span', 'Want to know more?'),
        h('a', { href: '#/architecture' }, 'How it works'),
        h('a', { href: '#/benchmarks' }, 'How good is it?'),
        h('a', { href: '#/stress' }, 'Try to break it')));
  },
};
