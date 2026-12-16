// help.js: one short explanation for anything on screen.
//
// Any element with data-tip="Title|One short sentence" shows that sentence when you point at
// it, reach it with Tab, or tap it on a touch screen. Plain title="..." attributes are shown
// in the same bubble, so the whole app explains itself the same way.
//
//   h('span', {'data-tip': 'Dropout|The student leaves before finishing.'}, 'Dropout')
//
// The bubble sits next to the element (or next to the pointer when the element is large) and
// is linked with aria-describedby, so screen readers read it too.

import { h, mount } from './dom.js';

const TARGET = '[data-tip], [title]';
const CONTROL = 'a, button, input, select, textarea, label, summary, [role="button"]';
const GAP = 10;
const OPEN_DELAY = 110;

let bubble = null;
let current = null;
let timer = null;

function textOf(el) {
  return el.getAttribute('data-tip') || el.getAttribute('title') || '';
}

function place(el, pointer) {
  const r = el.getBoundingClientRect();
  const b = bubble.getBoundingClientRect();
  const W = document.documentElement.clientWidth;
  const H = window.innerHeight;
  const large = r.width > 420 || r.height > 150;
  const cx = large && pointer ? pointer.x : r.left + r.width / 2;
  const top = large && pointer ? pointer.y - 12 : r.top;
  const bottom = large && pointer ? pointer.y + 16 : r.bottom;
  const below = top - b.height - GAP < 8 && bottom + b.height + GAP < H;
  const x = Math.min(W - b.width - 8, Math.max(8, cx - b.width / 2));
  const y = below ? bottom + GAP : Math.max(8, top - b.height - GAP);
  bubble.style.left = `${Math.round(x)}px`;
  bubble.style.top = `${Math.round(y)}px`;
  bubble.style.setProperty('--arrow', `${Math.round(Math.min(b.width - 16, Math.max(16, cx - x)))}px`);
  bubble.classList.toggle('below', below);
}

function show(el, pointer) {
  const text = textOf(el);
  if (!text || !el.isConnected || document.querySelector('.tip.on')) return;
  hide();
  if (!bubble) bubble = document.body.appendChild(h('div.hint', { id: 'hint', role: 'tooltip' }));
  // Take the native tooltip away while ours is open; hide() puts it back.
  const native = el.getAttribute('title');
  if (native !== null) el.removeAttribute('title');
  const cut = text.indexOf('|');
  mount(bubble, cut > 0 && h('b', text.slice(0, cut)), h('span', cut > 0 ? text.slice(cut + 1) : text));
  const described = el.getAttribute('aria-describedby');
  if (!described) el.setAttribute('aria-describedby', 'hint');
  current = { el, native, described };
  place(el, pointer);
  bubble.classList.add('on');
}

export function hide() {
  clearTimeout(timer);
  bubble?.classList.remove('on');
  if (!current) return;
  const { el, native, described } = current;
  if (native !== null && !el.hasAttribute('title')) el.setAttribute('title', native);
  if (!described) el.removeAttribute('aria-describedby');
  current = null;
}

export function startHelp() {
  document.addEventListener('pointerover', (e) => {
    if (e.pointerType === 'touch') return;
    const el = e.target.closest?.(TARGET);
    if (el === current?.el) return;
    clearTimeout(timer);
    if (!el) {
      hide();
      return;
    }
    const pointer = { x: e.clientX, y: e.clientY };
    timer = setTimeout(() => show(el, pointer), current ? 0 : OPEN_DELAY);
  });
  document.addEventListener('pointerout', (e) => {
    if (e.pointerType !== 'touch' && !e.relatedTarget) hide();
  });
  document.addEventListener('focusin', (e) => {
    const el = e.target.closest?.(TARGET);
    if (el && e.target.matches(':focus-visible')) show(el);
  });
  document.addEventListener('focusout', hide);
  // A click uses the control, so the hint steps aside. On things that do nothing when clicked
  // (and on touch screens, which cannot hover) a tap opens the hint instead.
  document.addEventListener('click', (e) => {
    const el = e.target.closest?.(TARGET);
    const passive = el && (el.matches('.q') || !e.target.closest(CONTROL));
    if (passive) show(el, { x: e.clientX, y: e.clientY });
    else hide();
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
  window.addEventListener('scroll', hide, { passive: true, capture: true });
}
