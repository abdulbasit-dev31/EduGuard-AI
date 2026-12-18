// dom.js: the small DOM, formatting and control toolkit every view uses.
//
//   h('div.panel', {onclick}, child, ...)   HTML element ('tag.class.class' shorthand)
//   s('rect', {x: 1, width: 4})            SVG element (same signature)
//   fmt.pct / num / int / ms / signed ...   number formatting (true minus sign)
//   icon('check', 18)                       inline line icon (stroke = currentColor)
//   tip.show / bindTip(el, () => node)      one shared tooltip
//   alertBox({...}) / errorAlert(apiError)  in-page alerts (never raw tracebacks)
//   toast('Saved', 'ok')                    transient message, bottom right
//   segmented / switchCtl / tabs / selectCtl / panel / pageHead / caption / kpi / sortableTable
//
// Attributes: class (string or array), style (object, supports --custom props),
// on<event> functions, dataset, text, html (trusted static markup only), value,
// checked; true sets an empty attribute, null/false/undefined is skipped.
// Children: nodes, strings, numbers, arrays (flattened), null/false (skipped).

const SVG_NS = 'http://www.w3.org/2000/svg';

function isAttrs(value) {
  return value != null && typeof value === 'object' && !(value instanceof Node) && !Array.isArray(value);
}

function joinClass(value) {
  return Array.isArray(value) ? value.filter(Boolean).join(' ') : String(value);
}

function setAttrs(el, attrs, svg) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null || value === false) continue;
    if (key === 'class' || key === 'className') {
      const extra = joinClass(value);
      const current = el.getAttribute('class');
      el.setAttribute('class', current ? `${current} ${extra}` : extra);
    } else if (key === 'style' && typeof value === 'object') {
      for (const [prop, v] of Object.entries(value)) {
        if (v == null) continue;
        if (prop.startsWith('--')) el.style.setProperty(prop, v);
        else el.style[prop] = v;
      }
    } else if (key.startsWith('on') && typeof value === 'function') {
      el.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === 'dataset') {
      Object.assign(el.dataset, value);
    } else if (key === 'text') {
      el.textContent = value;
    } else if (key === 'html') {
      el.innerHTML = value;
    } else if (!svg && (key === 'value' || key === 'checked' || key === 'selected' || key === 'disabled')) {
      el[key] = value;
    } else if (value === true) {
      el.setAttribute(key, '');
    } else {
      el.setAttribute(key, value);
    }
  }
}

export function append(el, ...children) {
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false || child === true) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

function build(svg, tag, attrs, children) {
  if (!isAttrs(attrs)) {
    children.unshift(attrs);
    attrs = {};
  }
  const [name, ...classes] = tag.split('.');
  const el = svg ? document.createElementNS(SVG_NS, name || 'g') : document.createElement(name || 'div');
  if (classes.length) el.setAttribute('class', classes.join(' '));
  setAttrs(el, attrs, svg);
  return append(el, children);
}

export const h = (tag, attrs, ...children) => build(false, tag, attrs, children);
export const s = (tag, attrs, ...children) => build(true, tag, attrs, children);

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function mount(el, ...children) {
  clear(el);
  return append(el, children);
}

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// ---------------------------------------------------------------- numbers
const MINUS = '\u2212';
const dash = '\u2014';

// Round half away from zero. The metrics are stored with 4 decimals, and a value such as 0.7575 is
// 0.75749999... in binary, so a bare toFixed(3) would print 0.757 where the report says 0.758.
const fixed = (x, d) => (Number(x) * (1 + 1e-12)).toFixed(d);

export const fmt = {
  pct: (x, d = 1) => (x == null || Number.isNaN(x) ? dash : `${fixed(x * 100, d)}%`),
  num: (x, d = 3) => (x == null || Number.isNaN(x) ? dash : fixed(x, d).replace('-', MINUS)),
  int: (x) => (x == null ? dash : Math.round(x).toLocaleString('en-US')),
  ms: (x) => {
    if (x == null) return dash;
    const v = Number(x);
    return `${v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : Math.round(v)} ms`;
  },
  signed: (x, d = 3) => {
    if (x == null) return dash;
    const v = Number(x);
    const rounded = fixed(Math.abs(v), d);
    if (Number(rounded) === 0) return `\u00b1${rounded}`;
    return `${v > 0 ? '+' : MINUS}${rounded}`;
  },
  signedPct: (x, d = 1) => (x == null ? dash : `${x > 0 ? '+' : x < 0 ? MINUS : '\u00b1'}${fixed(Math.abs(x * 100), d)} pp`),
  bytes: (n) => (n == null ? dash : n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`),
  sha: (x, n = 12) => (x ? `${x.slice(0, n)}\u2026` : dash),
  value: (v) => {
    if (v == null || v === '') return dash;
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    return Number.isInteger(n) ? String(n) : String(Math.round(n * 100) / 100).replace('-', MINUS);
  },
  time: (iso) => {
    if (!iso) return dash;
    const d = new Date(iso);
    return d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  },
  plural: (n, word, many = `${word}s`) => `${fmt.int(n)} ${n === 1 ? word : many}`,
};

export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

// True when the user picked the Detailed level (rail switch or key D).
export const isDetail = () => document.body.classList.contains('detail');

export function debounce(fn, ms = 250) {
  let timer;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => clearTimeout(timer);
  return wrapped;
}

// ---------------------------------------------------------------- colours
export const CLASSES = ['Dropout', 'Enrolled', 'Graduate'];
export const MODEL_KEYS = ['sg_fusionnet', 'mlp', 'resmlp', 'cnn1d', 'tabnet'];
export const MODEL_SHORT = { sg_fusionnet: 'SG-FusionNet', mlp: 'MLP', resmlp: 'Residual MLP', cnn1d: '1D-CNN', tabnet: 'TabNet' };

// Hex values mirror the CSS variables; use them for SVG fills and colour maths.
export const HEX = {
  Dropout: '#d13f35', Enrolled: '#c48600', Graduate: '#00866a',
  DropoutSoft: '#fbe6e4', EnrolledSoft: '#faf0d9', GraduateSoft: '#dcf2ec',
  sg_fusionnet: '#1d4f91', mlp: '#7f8fa3', resmlp: '#a58b67', cnn1d: '#6f8f6c', tabnet: '#9c7189',
  ink: '#17212b', ink2: '#435262', ink3: '#5c6b7c', ink4: '#94a3b3',
  paper: '#f3f6f9', paper2: '#e9eef3', paper3: '#dde4eb', card: '#ffffff',
  rule: '#dfe6ed', rule2: '#c3ced9', accent: '#1d4f91', accentSoft: '#e4edf8',
  warn: '#8a5200', error: '#a92a21', ok: '#00866a',
};
export const classColor = (name) => HEX[name] || HEX.ink3;
export const classSoft = (name) => HEX[`${name}Soft`] || HEX.paper2;
export const modelColor = (key) => HEX[key] || HEX.ink3;

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function mix(a, b, t) {
  const A = hexToRgb(a);
  const B = hexToRgb(b);
  const c = A.map((x, i) => Math.round(x + (B[i] - x) * clamp(t, 0, 1)));
  return `#${c.map((x) => x.toString(16).padStart(2, '0')).join('')}`;
}

// ---------------------------------------------------------------- icons
const ICONS = {
  check: 'M5 12.5l4.2 4.2L19 7',
  x: 'M6.5 6.5l11 11M17.5 6.5l-11 11',
  alert: 'M12 4 2.8 19.5h18.4L12 4zM12 10v4.6M12 17.1v.4',
  info: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 11v5.4M12 7.9v.4',
  error: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM9 9l6 6M15 9l-6 6',
  ok: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM8.2 12.3l2.6 2.6 5-5.4',
  upload: 'M12 15.5V4.5M7.5 9 12 4.5 16.5 9M4.5 15v3.2c0 .9.7 1.6 1.6 1.6h11.8c.9 0 1.6-.7 1.6-1.6V15',
  download: 'M12 4.5v11M7.5 11 12 15.5 16.5 11M4.5 15v3.2c0 .9.7 1.6 1.6 1.6h11.8c.9 0 1.6-.7 1.6-1.6V15',
  play: 'M8 5.5v13l10.5-6.5L8 5.5z',
  refresh: 'M19.5 11.5a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5v5h-5',
  copy: 'M9 9h9.5v11H9zM6 15H5.5V4.5H15V5',
  arrow: 'M4.5 12h15M14 6.5l5.5 5.5-5.5 5.5',
  back: 'M19.5 12h-15M10 6.5 4.5 12l5.5 5.5',
  bolt: 'M13 3 5.5 13.5h5.5L10 21l8-10.5h-5.5L13 3z',
  shield: 'M12 3.2 19.2 6v5.6c0 4.4-3 8.1-7.2 9.2-4.2-1.1-7.2-4.8-7.2-9.2V6L12 3.2z',
  layers: 'M12 3.5 3 8l9 4.5L21 8l-9-4.5zM3 12l9 4.5 9-4.5M3 16l9 4.5 9-4.5',
  file: 'M13.5 3.5H7a1.5 1.5 0 0 0-1.5 1.5v14A1.5 1.5 0 0 0 7 20.5h10a1.5 1.5 0 0 0 1.5-1.5V8.5l-5-5zM13.5 3.5v5h5',
  code: 'M8.5 7 3.5 12l5 5M15.5 7l5 5-5 5M13.2 5l-2.4 14',
  eye: 'M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5S2.5 12 2.5 12zM12 9.2a2.8 2.8 0 1 0 0 5.6 2.8 2.8 0 0 0 0-5.6z',
  sliders: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5',
  keyboard: 'M3.5 6.5h17v11h-17zM7 10h.5M10.5 10h.5M14 10h.5M17 10h.5M8 14h8',
  screen: 'M3.5 4.5h17v11h-17zM8.5 20h7M12 15.5V20',
  flask: 'M9.5 3.5h5M10.5 3.5v6L5 18.5c-.6 1 .1 2 1.2 2h11.6c1.1 0 1.8-1 1.2-2l-5.5-9v-6M7.6 14.5h8.8',
  target: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9zM12 11.3v1.4',
  link: 'M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1',
  search: 'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.3 15.3 20 20',
  clock: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5V12l3 2',
  grid: 'M4 4h6.5v6.5H4zM13.5 4H20v6.5h-6.5zM4 13.5h6.5V20H4zM13.5 13.5H20V20h-6.5z',
  chart: 'M4 20V4M4 20h16M8 16v-5M12 16V8M16 16v-3',
  cpu: 'M7 7h10v10H7zM10 10h4v4h-4zM9.5 3.5V7M14.5 3.5V7M9.5 17v3.5M14.5 17v3.5M3.5 9.5H7M3.5 14.5H7M17 9.5h3.5M17 14.5h3.5',
  database: 'M12 3.5c4.4 0 7.5 1.3 7.5 3s-3.1 3-7.5 3-7.5-1.3-7.5-3 3.1-3 7.5-3zM4.5 6.5v11c0 1.7 3.1 3 7.5 3s7.5-1.3 7.5-3v-11M4.5 12c0 1.7 3.1 3 7.5 3s7.5-1.3 7.5-3',
  commit: 'M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7zM3 12h5.5M15.5 12H21',
  scale: 'M12 4v16M5 20h14M6.5 7.5h11M6.5 7.5 3.5 14c0 1.4 1.3 2.5 3 2.5s3-1.1 3-2.5l-3-6.5zM17.5 7.5 14.5 14c0 1.4 1.3 2.5 3 2.5s3-1.1 3-2.5l-3-6.5z',
  user: 'M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM4.5 20.5c.8-3.6 3.8-6 7.5-6s6.7 2.4 7.5 6',
  dice: 'M5 5h14v14H5zM9 9h.2M15 9h.2M12 12h.2M9 15h.2M15 15h.2',
  chevron: 'M9 6l6 6-6 6',
  chevronDown: 'M6 9l6 6 6-6',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  edit: 'M4.5 19.5l1-4L15.8 5.2a2 2 0 0 1 2.8 0l.2.2a2 2 0 0 1 0 2.8L8.5 18.5l-4 1zM13.5 7.5l3 3',
  terminal: 'M3.5 5h17v14h-17zM7 9.5l3 2.5-3 2.5M12.5 15h4.5',
  beaker: 'M7 3.5h10M8.5 3.5V19a1.5 1.5 0 0 0 1.5 1.5h4a1.5 1.5 0 0 0 1.5-1.5V3.5M8.5 12h7',
  leave: 'M13.5 4.5h-7v15h7M10.5 12h9M16 8.5l3.5 3.5-3.5 3.5',
  book: 'M12 6.6c-2-1.4-4.6-2.1-8-2.1v13c3.4 0 6 .7 8 2.1 2-1.4 4.6-2.1 8-2.1v-13c-3.4 0-6 .7-8 2.1zM12 6.6v13',
  cap: 'M12 5 2.5 9.5 12 14l9.5-4.5L12 5zM6.5 11.6v4.7c1.5 1.3 3.3 1.9 5.5 1.9s4-.6 5.5-1.9v-4.7M21.5 9.6v5.2',
  users: 'M9 5.5a3.2 3.2 0 1 0 0 6.4 3.2 3.2 0 0 0 0-6.4zM3 19.5c.6-3.3 2.9-5.2 6-5.2s5.4 1.9 6 5.2M15.6 5.8a3 3 0 0 1 0 5.8M17.4 14.7c2 .6 3.3 2.2 3.7 4.8',
  server: 'M4.5 4.5h15v6h-15zM4.5 13.5h15v6h-15zM8 7.5h.2M8 16.5h.2M12 7.5h4M12 16.5h4',
  menu: 'M4 7h16M4 12h16M4 17h16',
  money: 'M3.5 6.5h17v11h-17zM12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM6.6 12h.2M17.2 12h.2',
  home: 'M4 11.3 12 4.8l8 6.5v8.2H4zM10 19.5v-5h4v5',
  globe: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM3.5 12h17M12 3.5c2.6 2.4 3.8 5.2 3.8 8.5s-1.2 6.1-3.8 8.5c-2.6-2.4-3.8-5.2-3.8-8.5s1.2-6.1 3.8-8.5z',
  calendar: 'M4.5 6h15v13.5h-15zM4.5 10.2h15M8.5 3.8v4M15.5 3.8v4',
  up: 'M12 19V5.5M6.5 11 12 5.5l5.5 5.5',
  fold: 'M6.5 9.5 12 15l5.5-5.5',
  down: 'M12 5v13.5M6.5 13l5.5 5.5 5.5-5.5',
  help: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM9.6 9.6c.2-1.4 1.2-2.2 2.5-2.2 1.4 0 2.4.9 2.4 2.1 0 1.7-2.4 2-2.4 3.7M12.1 16.3v.3',
  text: 'M4 19 9 6l5 13M5.8 15h6.4M15.5 19l2.8-7.5L21 19M16.4 16.8h3.8',
  lock: 'M6.5 10.5h11v9.5h-11zM8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5',
};

export function icon(name, size = 18, attrs = {}) {
  const d = ICONS[name] || ICONS.info;
  const fill = name === 'play' ? 'currentColor' : 'none';
  return s('svg', { viewBox: '0 0 24 24', width: size, height: size, 'aria-hidden': 'true', class: 'icon', ...attrs },
    s('path', { d, fill, stroke: 'currentColor', 'stroke-width': 1.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
}

// The brand mark: a shield holding three bars in the outcome colours.
export function brandMark(size = 30, { light = true } = {}) {
  const stroke = light ? '#e3eaf2' : HEX.accent;
  return s('svg', { viewBox: '0 0 32 32', width: size, height: size, 'aria-hidden': 'true' },
    s('path', { d: 'M16 2.6 27 6.7v8.1c0 6.9-4.6 12.2-11 14.6C9.6 27 5 21.7 5 14.8V6.7L16 2.6z', fill: 'none', stroke, 'stroke-width': 1.6, 'stroke-linejoin': 'round' }),
    s('rect', { x: 10, y: 15.5, width: 3, height: 6.5, rx: 0.6, fill: '#cf5a40' }),
    s('rect', { x: 14.5, y: 12, width: 3, height: 10, rx: 0.6, fill: '#cf9a30' }),
    s('rect', { x: 19, y: 8.5, width: 3, height: 13.5, rx: 0.6, fill: '#4b9a7c' }));
}

// ---------------------------------------------------------------- tooltip
let tipEl = null;

function placeTip(evt) {
  if (!tipEl) return;
  const pad = 14;
  const { innerWidth: W, innerHeight: H } = window;
  const r = tipEl.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + r.width > W - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > H - 8) y = evt.clientY - r.height - pad;
  tipEl.style.left = `${Math.max(8, x)}px`;
  tipEl.style.top = `${Math.max(8, y)}px`;
}

export const tip = {
  show(evt, content) {
    if (!tipEl) tipEl = document.body.appendChild(h('div.tip', { role: 'tooltip' }));
    mount(tipEl, content);
    document.getElementById('hint')?.classList.remove('on'); // never two explanations at once
    tipEl.classList.add('on');
    placeTip(evt);
  },
  move: placeTip,
  hide() {
    if (tipEl) tipEl.classList.remove('on');
  },
};

export function bindTip(el, content) {
  el.addEventListener('pointerenter', (e) => tip.show(e, typeof content === 'function' ? content() : content));
  el.addEventListener('pointermove', (e) => tip.move(e));
  el.addEventListener('pointerleave', () => tip.hide());
  return el;
}

// ---------------------------------------------------------------- alerts
const ALERT_ICON = { error: 'error', warn: 'alert', info: 'info', ok: 'ok' };

export function alertBox({ kind = 'error', title, message, issues = [], meta, actions, onClose } = {}) {
  const box = h(`div.alert.alert-${kind}`, { role: kind === 'error' ? 'alert' : 'status' },
    icon(ALERT_ICON[kind] || 'info', 20),
    h('div',
      title && h('p.alert-title', title),
      message && h('p', message),
      issues.length > 0 && h('ul', issues.slice(0, 12).map((issue) =>
        h('li', issue.field ? h('span.f', issue.row ? `row ${issue.row} \u00b7 ${issue.field}` : issue.field) : h('span.f', issue.row ? `row ${issue.row}` : issue.code || 'issue'),
          h('span', issue.message)))),
      issues.length > 12 && h('p.small', `\u2026and ${issues.length - 12} more.`),
      actions && h('div.row', { style: { marginTop: '10px' } }, actions),
      meta && h('div.meta', meta)),
    onClose ? h('button.x', { type: 'button', 'aria-label': 'Dismiss', onclick: () => { box.remove(); onClose(); } }, '\u00d7') : h('span'));
  return box;
}

const ERROR_TITLES = {
  missing_fields: 'Missing columns',
  invalid_values: 'Some values need fixing',
  empty_input: 'Nothing to predict',
  bad_type: 'Unexpected input type',
  not_csv: 'This is not a CSV file',
  unsupported_file_type: 'Wrong file type',
  empty_file: 'The file is empty',
  corrupted_file: 'The file looks corrupted',
  bad_csv: 'The CSV cannot be read',
  no_rows: 'No data rows',
  too_many_rows: 'Too many rows',
  file_too_large: 'File too large',
  payload_too_large: 'Request too large',
  duplicate_field: 'Duplicate column',
  unknown_model: 'Unknown model',
  bad_request: 'Malformed request',
  no_file: 'No file chosen',
  network: 'Cannot reach the server',
  timeout: 'The server took too long',
  internal_error: 'Unexpected server error',
  models_unavailable: 'Models not loaded',
  http_error: 'Request failed',
};

export function errorTitle(code) {
  return ERROR_TITLES[code] || 'Request failed';
}

export function errorAlert(err, { title, onClose, actions } = {}) {
  const status = err?.status;
  const meta = [status ? `HTTP ${status}` : null, err?.code, err?.reference ? `ref ${err.reference}` : null].filter(Boolean).join(' \u00b7 ');
  return alertBox({
    kind: err?.code === 'network' ? 'warn' : 'error',
    title: title || errorTitle(err?.code),
    message: [err?.message || 'Something went wrong.', err?.hint].filter(Boolean).join(' '),
    issues: err?.issues || [],
    meta,
    onClose,
    actions,
  });
}

let toastHost = null;

export function toast(message, kind = 'info', ms = 3200) {
  if (!toastHost) toastHost = document.body.appendChild(h('div.toasts', { 'aria-live': 'polite' }));
  const el = h(`div.toast.${kind}`, icon(ALERT_ICON[kind] || 'info', 18), h('div', message));
  toastHost.append(el);
  setTimeout(() => {
    el.style.transition = 'opacity .3s';
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 320);
  }, ms);
}

// ---------------------------------------------------------------- controls
// segmented([{value, label, title}], value, onChange, {size: 'sm'}) -> element with .set(value)
export function segmented(options, value, onChange, { size, label } = {}) {
  const el = h(`div.seg${size === 'sm' ? '.sm' : ''}`, { role: 'group', 'aria-label': label || null });
  const buttons = options.map((opt) => {
    const b = h('button', { type: 'button', title: opt.title || null, 'aria-pressed': String(opt.value === value), onclick: () => { el.set(opt.value); onChange?.(opt.value); } }, opt.label);
    b.dataset.value = String(opt.value);
    return b;
  });
  append(el, buttons);
  el.set = (v) => buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i].value === v)));
  return el;
}

export function switchCtl(label, checked, onChange, { title } = {}) {
  const input = h('input', { type: 'checkbox', checked, onchange: () => onChange?.(input.checked) });
  const el = h('label.switch', { title: title || null }, input, h('span.track'), h('span', label));
  el.set = (v) => { input.checked = v; };
  el.input = input;
  return el;
}

// tabs([{id, label, count, dot: 'warn'|'bad'}], active, onChange) -> element with .set(id) and .mark(id, dot)
export function tabs(items, active, onChange) {
  const el = h('div.tabs', { role: 'tablist' });
  const buttons = new Map();
  for (const item of items) {
    const b = h('button', { type: 'button', role: 'tab', 'aria-selected': String(item.id === active), onclick: () => { el.set(item.id); onChange?.(item.id); } },
      item.label, item.count != null && h('span.count', item.count), item.dot && h(`span.dot.${item.dot}`));
    buttons.set(item.id, b);
    el.append(b);
  }
  el.set = (id) => buttons.forEach((b, key) => b.setAttribute('aria-selected', String(key === id)));
  el.mark = (id, dot) => {
    const b = buttons.get(id);
    if (!b) return;
    b.querySelector('.dot')?.remove();
    if (dot) b.append(h(`span.dot.${dot}`));
  };
  return el;
}

// pageTabs(root, groups, {key}): a long page shown as tabs, one part at a time.
// groups: [{id, label, from}], where `from` is the top-level child of root that starts the
// part; everything up to the next part's `from` belongs to it. Children before the first part
// stay above the tabs. The chosen tab is remembered per key for the session.
// reveal(node) opens the tab that holds node (for code that scrolls to something).
const pageTabMemory = new Map();
export function pageTabs(root, groups, { key } = {}) {
  const head = root.querySelector(':scope > .page-head');
  const kids = [...root.children].filter((c) => c !== head);
  const parts = groups.filter((g) => g.from && kids.includes(g.from));
  if (parts.length < 2) return null;
  const starts = parts.map((g) => kids.indexOf(g.from));
  const spot = document.createComment('tabs');
  root.insertBefore(spot, kids[starts[0]]);
  const panes = new Map();
  parts.forEach((g, i) => {
    const pane = h('div.page-tab', { role: 'tabpanel', 'data-tab': g.id, 'aria-label': g.label });
    pane.append(...kids.slice(starts[i], i + 1 < parts.length ? starts[i + 1] : kids.length));
    panes.set(g.id, pane);
  });
  let active = parts.some((g) => g.id === pageTabMemory.get(key)) ? pageTabMemory.get(key) : parts[0].id;
  const show = (id) => {
    if (!panes.has(id)) return;
    active = id;
    if (key) pageTabMemory.set(key, id);
    bar.set(id);
    panes.forEach((pane, k) => { pane.hidden = k !== id; });
    window.dispatchEvent(new Event('resize'));
  };
  const bar = tabs(parts.map((g) => ({ id: g.id, label: g.label })), active, show);
  bar.classList.add('page-tabbar');
  bar.setAttribute('aria-label', 'Parts of this page');
  spot.replaceWith(bar, h('div.page-tabs', [...panes.values()]));
  root.addEventListener('page-reveal', (evt) => {
    const pane = evt.target instanceof Element ? evt.target.closest('.page-tab') : null;
    if (pane?.hidden) show(pane.dataset.tab);
  });
  show(active);
  return { show, bar, active: () => active };
}

export function reveal(node) {
  node?.dispatchEvent(new CustomEvent('page-reveal', { bubbles: true }));
}

// selectCtl([{value, label, group?, disabled?}], value, onChange, attrs)
export function selectCtl(options, value, onChange, attrs = {}) {
  const el = h('select.select', { ...attrs, onchange: () => onChange?.(el.value) });
  let group = null;
  let groupName = null;
  for (const opt of options) {
    const node = h('option', { value: String(opt.value), disabled: opt.disabled || null }, opt.label);
    if (opt.group) {
      if (opt.group !== groupName) {
        groupName = opt.group;
        group = el.appendChild(h('optgroup', { label: opt.group }));
      }
      group.append(node);
    } else {
      el.append(node);
    }
  }
  el.value = String(value);
  return el;
}

export function panel({ title, sub, actions, body, foot, cls, id, flush } = {}) {
  return h(`section.panel${flush ? '.flush' : ''}`, { id: id || null, class: cls || null },
    (title || actions) && h('header.panel-head',
      h('div', title && h('h3.panel-title', title), sub && h('div.panel-sub', sub)),
      actions && h('div.row', actions)),
    body !== undefined && h('div.panel-body', body),
    foot && h('footer.panel-foot', foot));
}

export function pageHead({ title, lede, actions }) {
  return h('header.page-head',
    h('div',
      h('h1.title', title),
      lede && h('p.lede', lede)),
    actions && h('div.head-actions', actions));
}

export function caption(fig, text, source) {
  return h('div.caption', fig != null && h('span.fig', `Fig. ${fig}`), text, source && h('div.source', `source: ${source}`));
}

export function kpi(label, value, note, { cls } = {}) {
  return h('div.kpi', { class: cls || null }, h('div.kpi-label', label), h('div.kpi-value', value), note && h('div.kpi-note', note));
}

export function tag(text, kind = '') {
  return h(`span.tag${kind ? `.${kind}` : ''}`, text);
}

export function classBadge(name, extra) {
  return h(`span.badge.c-${name}`, name, extra);
}

export function emptyState(iconName, title, text) {
  return h('div.empty', icon(iconName, 34), h('b', title), text && h('div.small', text));
}

export function skeleton(height = 120, width = '100%') {
  return h('div.skeleton', { style: { height: `${height}px`, width } });
}

// sortableTable({columns: [{key, label, align: 'r'|'c', format(v,row), render(row), sort: true, best: 'max'|'min', title}],
//               rows, rowClass(row), initialSort: {key, dir: 'desc'}, onRowClick(row), compact})
export function sortableTable({ columns, rows, rowClass, initialSort, onRowClick, compact } = {}) {
  let sort = initialSort ? { ...initialSort } : null;
  const table = h(`table.table${compact ? '.compact' : ''}`);
  const thead = h('thead');
  const tbody = h('tbody');
  table.append(thead, tbody);

  const bestOf = new Map();
  for (const col of columns) {
    if (!col.best) continue;
    const values = rows.map((r) => r[col.key]).filter((v) => typeof v === 'number');
    if (values.length) bestOf.set(col.key, col.best === 'min' ? Math.min(...values) : Math.max(...values));
  }

  function drawHead() {
    mount(thead, h('tr', columns.map((col) => {
      const active = sort && sort.key === col.key;
      const th = h(`th${col.align ? `.${col.align}` : ''}`, { title: col.title || null, class: col.sort !== false ? 'sortable' : null, scope: 'col' },
        col.label, active && h('span.arrow', sort.dir === 'asc' ? '\u2191' : '\u2193'));
      if (col.sort !== false) {
        th.addEventListener('click', () => {
          sort = { key: col.key, dir: active && sort.dir === 'desc' ? 'asc' : 'desc' };
          drawHead();
          drawBody();
        });
      }
      return th;
    })));
  }

  function drawBody() {
    const ordered = [...rows];
    if (sort) {
      const col = columns.find((c) => c.key === sort.key);
      const get = col?.sortValue || ((r) => r[sort.key]);
      ordered.sort((a, b) => {
        const va = get(a);
        const vb = get(b);
        const cmp = typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb));
        return sort.dir === 'asc' ? cmp : -cmp;
      });
    }
    mount(tbody, ordered.map((row) => {
      const tr = h('tr', { class: [rowClass?.(row), onRowClick ? 'clickable' : null] });
      if (onRowClick) tr.addEventListener('click', () => onRowClick(row));
      for (const col of columns) {
        const value = row[col.key];
        const content = col.render ? col.render(row) : col.format ? col.format(value, row) : value;
        const isBest = bestOf.has(col.key) && value === bestOf.get(col.key);
        tr.append(h(`td${col.align ? `.${col.align}` : ''}`, { class: [col.num !== false && typeof value === 'number' ? 'num' : null] },
          isBest ? h('span.best', { title: 'Best in column' }, content) : content));
      }
      return tr;
    }));
  }

  drawHead();
  drawBody();
  table.update = (newRows) => { rows = newRows; drawBody(); };
  return h('div.table-wrap', table);
}

// ---------------------------------------------------------------- misc
function escapeHtml(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function jsonView(value, { maxHeight } = {}) {
  const text = escapeHtml(JSON.stringify(value, null, 2) ?? 'null');
  const html = text.replace(/("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
    (m, str, colon, lit, num) => {
      if (str) return colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`;
      if (lit) return `<span class="b">${lit}</span>`;
      return `<span class="n">${num}</span>`;
    });
  return h('pre.json-view', { html, style: maxHeight ? { maxHeight: `${maxHeight}px` } : null });
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = h('textarea', { style: { position: 'fixed', opacity: '0' } }, text);
    document.body.append(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok;
  }
}

export function download(filename, content, type = 'text/plain') {
  const url = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
  const a = h('a', { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function toCsv(rows, columns, sep = ',') {
  const esc = (v) => {
    const t = v == null ? '' : String(v);
    return /[",;\n\t]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
  };
  return [columns.map(esc).join(sep), ...rows.map((r) => columns.map((c) => esc(r[c])).join(sep))].join('\n');
}

// True when the keyboard event comes from a text field (so global shortcuts must not fire).
export function typingTarget(evt) {
  const t = evt.target;
  return t instanceof HTMLElement && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName));
}
