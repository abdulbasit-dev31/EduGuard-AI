// What really happened, and what the AI said: the held-out test students one by one, as two
// lines over the three results, like "measured" and "predicted" in a forecast.
//
// Everything is read from GET /benchmarks (test_set): the stored answers of the five models for
// the 664 test students, the same answers that every score in the app is computed from.
//
//   const t = truthline({ bench, words, onOpen })   words: see EASY_WORDS / EXPERT_WORDS
//   t.node                 the chart with its controls
//   t.setModel(key)        show another model
//   t.on(fn)               fn({ model, from, to, right, n }) after every change
//   rightCount(A, key, from, to), testAnswers(bench), testStudent(test_set, i)

import { h, s, append, mount, fmt, selectCtl, segmented, CLASSES, MODEL_KEYS, MODEL_SHORT, HEX } from './dom.js';
import { chartSvg, svgPoint } from './charts.js';

export const REAL = '#0a9ba3'; // what really happened; checked against #e5732a for colour-blind readers
export const SAID = '#e5732a'; // what the AI said
export const WINDOW = 83;      // 664 test students = 8 windows of 83

const W = 960;
const M = { top: 16, right: 12, bottom: 32, left: 150 };

export const EASY_WORDS = {
  cls: { Dropout: 'Dropout', Enrolled: 'Still studying', Graduate: 'Graduate' },
  model: (key) => (key === 'sg_fusionnet' ? 'Our AI' : MODEL_SHORT[key]),
  modelLabel: 'AI',
  windowLabel: 'Students',
  window: (a, b) => `${a} to ${b}`,
  tested: 'As tested',
  sorted: 'Sorted',
  real: 'What really happened',
  said: 'What the AI said',
  sure: (p) => `${Math.round(p * 100)}% sure`,
  verdict: (ok) => (ok ? 'Right' : 'Wrong'),
  summary: (name, right, n, all, total) => [h('b', `${name} was right for ${right} of these ${n}`), ` (${all} of all ${total}). Red = a mistake. Point at a student to see more.`],
  student: (row) => `Student no. ${row}`,
  really: 'Really',
};

export const EXPERT_WORDS = {
  cls: { Dropout: 'Dropout', Enrolled: 'Enrolled', Graduate: 'Graduate' },
  model: (key) => MODEL_SHORT[key],
  modelLabel: 'Model',
  windowLabel: 'Window',
  window: (a, b) => `Test students ${a}–${b}`,
  tested: 'Test order',
  sorted: 'Sorted by outcome',
  real: 'Actual',
  said: 'Predicted',
  sure: (p) => `p = ${fmt.num(p, 2)}`,
  verdict: (ok) => (ok ? 'correct' : 'error'),
  summary: (name, right, n, all, total) => [h('b', `${name}: ${right} of ${n} correct`), ` in this window (${fmt.pct(right / n, 1)}; ${all} of ${total} overall). Shaded columns are errors; hover for one student, click to open it in Predict.`],
  student: (row) => `UCI row ${row}`,
  really: 'Actual',
};

export function testAnswers(bench) {
  const t = bench.test_set;
  const actual = t.actual.map((c) => CLASSES.indexOf(c));
  const said = {};
  const sure = {};
  for (const [key, rows] of Object.entries(t.probabilities)) {
    // The stored answer comes from the unrounded probabilities; rounded ones can look tied.
    said[key] = t.predicted?.[key] || rows.map((p) => p.indexOf(Math.max(...p)));
    sure[key] = rows.map((p) => Math.max(...p));
  }
  return { t, actual, said, sure, n: actual.length };
}

export function rightCount(A, key, from = 0, to = A.n) {
  let right = 0;
  for (let i = from; i < to; i += 1) if (A.said[key][i] === A.actual[i]) right += 1;
  return right;
}

// One test student as the record and source that every screen understands.
export function testStudent(t, i) {
  return {
    record: Object.fromEntries(t.fields.map((f, j) => [f, t.records[i][j]])),
    source: { id: `test-${t.rows[i]}`, title: 'Test student', name: `Student no. ${t.rows[i]}`, actual: t.actual[i], row: t.rows[i] },
  };
}

export function truthline({ bench, words = EASY_WORDS, model = 'sg_fusionnet', height = 220, onOpen } = {}) {
  const A = testAnswers(bench);
  const keys = MODEL_KEYS.filter((k) => A.said[k]);
  const st = { model: keys.includes(model) ? model : keys[0], win: 0, order: 'sorted', at: null, list: [] };
  const listeners = new Set();
  const windows = Math.ceil(A.n / WINDOW);
  const span = (w) => [w * WINDOW, Math.min(A.n, (w + 1) * WINDOW)];

  const modelSel = selectCtl(keys.map((k) => ({ value: k, label: words.model(k) })), st.model, (v) => set({ model: v }), { 'aria-label': words.modelLabel });
  const winSel = selectCtl(Array.from({ length: windows }, (_, w) => ({ value: w, label: words.window(span(w)[0] + 1, span(w)[1]) })), 0,
    (v) => set({ win: Number(v) }), { 'aria-label': words.windowLabel });
  const orderSel = segmented([{ value: 'sorted', label: words.sorted }, { value: 'tested', label: words.tested }], st.order, (v) => set({ order: v }), { size: 'sm', label: 'Order' });
  const plot = h('div.tl-plot');
  const read = h('p.tl-read', { 'aria-live': 'polite' });
  const lineKey = (cls, text) => h(`span.tl-key.${cls}`, h('i'), text);
  const node = h('div.tl',
    h('div.tl-ctl',
      h('label', h('span', words.modelLabel), modelSel),
      h('label', h('span', words.windowLabel), winSel),
      orderSel,
      h('span.tl-legend', lineKey('real', words.real), lineKey('said', words.said))),
    plot, read);

  function set(next) {
    Object.assign(st, next);
    if (next.model) modelSel.value = st.model;
    st.at = null;
    draw();
    emit();
  }

  function emit() {
    const [from, to] = span(st.win);
    const info = { model: st.model, from, to, n: to - from, right: rightCount(A, st.model, from, to) };
    listeners.forEach((fn) => fn(info));
  }

  function order() {
    const [from, to] = span(st.win);
    const list = Array.from({ length: to - from }, (_, k) => from + k);
    const said = A.said[st.model];
    if (st.order === 'sorted') list.sort((a, b) => A.actual[a] - A.actual[b] || said[a] - said[b] || a - b);
    return list;
  }

  function summary() {
    const list = st.list;
    const right = list.filter((i) => A.said[st.model][i] === A.actual[i]).length;
    mount(read, words.summary(words.model(st.model), right, list.length, rightCount(A, st.model), A.n));
  }

  function describe(i) {
    const said = CLASSES[A.said[st.model][i]];
    const ok = said === A.t.actual[i];
    mount(read,
      h('b', words.student(A.t.rows[i])), ' · ',
      `${words.really}: `, h('b', words.cls[A.t.actual[i]]), ' · ',
      `${words.model(st.model)}: `, h('b', words.cls[said]), ` (${words.sure(A.sure[st.model][i])}) · `,
      h(`b.${ok ? 'tl-ok' : 'tl-bad'}`, words.verdict(ok)));
  }

  function draw() {
    const list = order();
    st.list = list;
    const said = A.said[st.model];
    const iw = W - M.left - M.right;
    const step = iw / list.length;
    const x = (k) => M.left + step * (k + 0.5);
    const y = (c) => M.top + (2 - c) * ((height - M.top - M.bottom) / 2);
    const svg = chartSvg(W, height, { label: `${words.real} and ${words.said.toLowerCase()} for ${list.length} test students`, cls: 'tl-svg' });
    svg.setAttribute('tabindex', '0');

    for (const c of [2, 1, 0]) {
      append(svg,
        s('line.tl-grid', { x1: M.left, x2: W - M.right, y1: y(c), y2: y(c) }),
        s('circle', { cx: 12, cy: y(c), r: 5, fill: HEX[CLASSES[c]] }),
        s('text.tl-level', { x: 24, y: y(c), 'dominant-baseline': 'middle' }, words.cls[CLASSES[c]]));
    }
    const misses = s('g');
    list.forEach((i, k) => {
      if (said[i] !== A.actual[i]) append(misses, s('rect.tl-miss', { x: x(k) - step / 2, y: M.top - 8, width: step, height: height - M.top - M.bottom + 16 }));
    });
    const path = (of) => list.map((i, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)},${y(of[i]).toFixed(1)}`).join('');
    append(svg, misses, s('path.tl-real', { d: path(A.actual) }), s('path.tl-said', { d: path(said) }));

    // Under the plot: the test numbers, or the three groups when sorted.
    const base = height - M.bottom + 18;
    if (st.order === 'tested') {
      list.forEach((i, k) => {
        const no = i + 1;
        if (no === list[0] + 1 || no % 10 === 0) append(svg, s('text.tl-tick', { x: x(k), y: base, 'text-anchor': 'middle' }, String(no)));
      });
    } else {
      for (const c of [0, 1, 2]) {
        const ks = list.map((i, k) => (A.actual[i] === c ? k : -1)).filter((k) => k >= 0);
        if (!ks.length) continue;
        const a = x(ks[0]) - step / 2;
        const b = x(ks[ks.length - 1]) + step / 2;
        append(svg,
          s('path.tl-brace', { d: `M${a + 2},${base - 12}V${base - 8}H${b - 2}V${base - 12}` }),
          s('text.tl-tick', { x: (a + b) / 2, y: base + 6, 'text-anchor': 'middle' }, `${ks.length} ${words.cls[CLASSES[c]]}`));
      }
    }

    const cross = s('g.tl-cross', { visibility: 'hidden' },
      s('line', { y1: M.top - 8, y2: height - M.bottom + 8 }),
      s('circle.r', { r: 6 }), s('circle.s', { r: 4 }));
    const hit = s('rect', { x: M.left, y: 0, width: iw, height, fill: 'transparent', style: 'cursor: pointer' });
    append(svg, cross, hit);

    const show = (k) => {
      if (k == null) {
        st.at = null;
        cross.setAttribute('visibility', 'hidden');
        summary();
        return;
      }
      st.at = k;
      const i = list[k];
      cross.setAttribute('visibility', 'visible');
      cross.querySelector('line').setAttribute('x1', x(k));
      cross.querySelector('line').setAttribute('x2', x(k));
      for (const [sel, of] of [['.r', A.actual], ['.s', said]]) {
        const dot = cross.querySelector(sel);
        dot.setAttribute('cx', x(k));
        dot.setAttribute('cy', y(of[i]));
      }
      describe(i);
    };
    const at = (evt) => Math.max(0, Math.min(list.length - 1, Math.floor((svgPoint(svg, evt).x - M.left) / step)));
    hit.addEventListener('pointermove', (evt) => show(at(evt)));
    hit.addEventListener('pointerleave', () => show(null));
    hit.addEventListener('click', (evt) => onOpen?.(list[at(evt)]));
    svg.addEventListener('keydown', (evt) => {
      if (evt.key === 'ArrowRight' || evt.key === 'ArrowLeft') {
        evt.preventDefault();
        const k = st.at == null ? 0 : st.at + (evt.key === 'ArrowRight' ? 1 : -1);
        show(Math.max(0, Math.min(list.length - 1, k)));
      } else if (evt.key === 'Enter' && st.at != null) {
        onOpen?.(list[st.at]);
      } else if (evt.key === 'Escape') {
        show(null);
      }
    });
    svg.addEventListener('blur', () => show(null));
    mount(plot, svg);
    summary();
  }

  draw();
  return {
    node,
    A,
    setModel: (key) => { if (keys.includes(key) && key !== st.model) set({ model: key }); },
    on: (fn) => { listeners.add(fn); emit(); return () => listeners.delete(fn); },
  };
}
