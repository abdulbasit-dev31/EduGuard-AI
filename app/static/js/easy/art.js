// art.js: the drawings of the easy screens, as plain SVG.
//
//   face(look, {size, mood, ring})   a student; look comes from lookOf(record, seed)
//   robot(color, {size, star})       one AI model
//   part(name)                       a small picture for each part of our model
//   lessons(n)                       n small teacher robots and the robot they teach
//   campus()                         the Computer Science department, as a drawing
//   photo(name, alt)                 a real photo from img/photos (all CC0, see CREDITS.md there)
//
// The faces are invented. They only follow the gender and the age in the record.

import { h, s, HEX } from '../dom.js';

const INK = '#22303c';
const SKIN = ['#f2c9a5', '#e3ab80', '#c98d62', '#a8714a'];
const SHIRT = ['#2a66b5', '#b4553f', '#3c8069', '#8a5a94', '#c08a2b', '#4d6a86'];
const HAIR = ['#2a211d', '#4a3225', '#161616', '#6b4630'];
const SCARF = ['#7b4a86', '#2f7c8c', '#b0525f', '#3d5f9a', '#5d7a3e'];
const GREY = '#a9b0b6';

const MOUTH = { happy: 'M33.5 44.2c2.4 3.6 10.6 3.6 13 0', calm: 'M35 45.6h10', sad: 'M33.8 47.2c2.4-3 10-3 12.4 0' };

const hairShort = (c) => s('path', { d: 'M24.2 35C22 20 30 12.5 41 12.5c10.5 0 16.8 8 14.8 22.5-1.6-5-3.4-7.8-6.2-9.8-6.6 2.6-14.8 2.5-20.4.5-2.4 2.3-3.9 5-5 9.300z', fill: c });
const hairCurly = (c) => s('path', { d: 'M24 36c-3.4-3-3-7 0-8.6-1-5 2.6-8.8 6.8-8.6 1.8-4.8 8-6.4 11.4-3.6 4.6-2 9.8 1.2 10 5.8 4.2 1 5.4 5.6 3 8.6 1.6 2.6.8 5-1 6.4-.6-3.8-2-7-4.6-9.2-6.6 2-13.8 2-19.6 0-3 2-5 5-6 9.200z', fill: c });
const hairOld = (c) => [
  s('path', { d: 'M24.4 38c-2.4-7-1-13.5 3-17.5 1.2 4-1 8-1 12z', fill: c }),
  s('path', { d: 'M55.6 38c2.4-7 1-13.5-3-17.5-1.2 4 1 8 1 12z', fill: c }),
  s('path', { d: 'M33.5 43c2-2.6 11-2.6 13 0-3.5 1-9.5 1-13 0z', fill: c })];
const longBack = (c) => s('path', { d: 'M20.5 61c-2.6-12-1.8-24 .8-32C24 19 31 13.5 40 13.500S56 19 58.7 29c2.6 8 3.4 20 .8 32-5 2.6-9.5 2.4-13 .5h-13c-3.5 1.9-8 2.1-13-.5z', fill: c });
const fringe = (c) => s('path', { d: 'M24.6 35C24 22.5 30.5 16.5 40 16.500S56 22.5 55.4 35c-6.4-1.4-11.4-4.6-14-9.8-3 5.2-9 8.6-16.8 9.800z', fill: c });

let clips = 0;

// look: {man, old, skin, hair, shirt, style, glasses}; style: short | curly | long | bun | scarf
export function face(look, { size = 52, mood = 'calm', ring = null } = {}) {
  const skin = SKIN[look.skin % SKIN.length];
  const hair = look.old ? GREY : HAIR[look.hair % HAIR.length];
  const shirt = SHIRT[look.shirt % SHIRT.length];
  const scarf = SCARF[look.shirt % SCARF.length];
  const st = look.style;
  const clip = `face-clip-${clips += 1}`;
  return s('svg.ez-face', { viewBox: '-4 -4 88 88', width: size, height: size, 'aria-hidden': 'true' },
    s('clipPath', { id: clip }, s('circle', { cx: 40, cy: 40, r: 40 })),
    s('circle', { cx: 40, cy: 40, r: 40, fill: '#dce7f3' }),
    s('g', { 'clip-path': `url(#${clip})` },
      st === 'long' && longBack(hair),
      st === 'bun' && s('circle', { cx: 40, cy: 12.5, r: 7, fill: hair }),
      st === 'scarf' && s('path', { d: 'M19.5 48C17 26 25 12 40 12s23 14 20.5 36c-1 9-5 15-10 19h-21c-5-4-9-10-10-19z', fill: scarf }),
      s('path', { d: 'M9 86c0-17 12.5-25.5 31-25.500S71 69 71 86z', fill: st === 'scarf' ? scarf : shirt }),
      s('path', { d: 'M34 50h12v9.500c0 3-3 5.5-6 5.500s-6-2.5-6-5.500z', fill: skin }),
      s('path', { d: 'M34 54c3 2.6 9 2.6 12 0v2.600c-3 2.6-9 2.6-12 0z', fill: '#000', opacity: '.1' }),
      st !== 'scarf' && [s('circle', { cx: 25, cy: 37.5, r: 3, fill: skin }), s('circle', { cx: 55, cy: 37.5, r: 3, fill: skin })],
      s('ellipse', { cx: 40, cy: 36, rx: 15, ry: 17, fill: skin }),
      st === 'short' && hairShort(hair),
      st === 'curly' && hairCurly(hair),
      st === 'old' && hairOld(hair),
      (st === 'long' || st === 'bun') && fringe(hair),
      st === 'scarf' && [
        s('path', { d: 'M23.5 40C22 25 29 17 40 17s18 8 16.5 23c-.8-10-6.5-16-16.5-16s-15.7 6-16.5 16z', fill: scarf }),
        s('path', { d: 'M25 46c3.5 7 9 9.5 15 9.500S51.5 53 55 46c4 7 5.5 14 5 22H20c-.5-8 1-15 5-22z', fill: scarf }),
        s('path', { d: 'M28 56c7 5 17 5 24-1', fill: 'none', stroke: '#000', 'stroke-width': 1.2, opacity: '.18' })],
      s('circle', { cx: 34, cy: 37, r: 1.7, fill: INK }),
      s('circle', { cx: 46, cy: 37, r: 1.7, fill: INK }),
      look.glasses && s('path', { d: 'M29 37a5 5 0 1 0 10 0 5 5 0 1 0-10 0zM41 37a5 5 0 1 0 10 0 5 5 0 1 0-10 0zM39 36.500h2', fill: 'none', stroke: INK, 'stroke-width': 1.4 }),
      s('path', { d: MOUTH[mood], fill: 'none', stroke: INK, 'stroke-width': 1.8, 'stroke-linecap': 'round' })),
    ring && s('circle', { cx: 40, cy: 40, r: 41, fill: 'none', stroke: ring, 'stroke-width': 5 }));
}

// A steady look for any record: the same student always gets the same face.
export function lookOf(record, seed = 0) {
  const man = Number(record.Gender) === 1;
  const age = Number(record['Age at enrollment']) || 20;
  const n = Math.abs(Math.trunc(Number(seed) || 0));
  const old = age >= 48;
  const style = man ? (old ? 'old' : ['short', 'curly'][n % 2]) : ['long', 'scarf', 'bun'][n % 3];
  return { man, old, skin: n % 3, hair: (n * 7) % 4, shirt: (n * 5 + 1) % 6, style, glasses: old || n % 5 === 3 };
}

export const MOOD = { Dropout: 'sad', Enrolled: 'calm', Graduate: 'happy' };

// ------------------------------------------------------------------ robots: one per model
export const ROBOT = { sg_fusionnet: HEX.accent, mlp: '#66788c', resmlp: '#8d7048', cnn1d: '#557a52', tabnet: '#875a73' };

export function robot(color, { size = 34, star = false, glasses = false } = {}) {
  return s('svg.ez-robot', { viewBox: '0 0 64 64', width: size, height: size, 'aria-hidden': 'true' },
    s('path', { d: 'M32 17V9', stroke: color, 'stroke-width': 3, 'stroke-linecap': 'round' }),
    star ? s('path', { d: 'M32 0l2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z', fill: '#e0a21b' }) : s('circle', { cx: 32, cy: 7, r: 4, fill: color }),
    s('rect', { x: 5, y: 29, width: 6, height: 13, rx: 3, fill: color }),
    s('rect', { x: 53, y: 29, width: 6, height: 13, rx: 3, fill: color }),
    s('rect', { x: 10, y: 17, width: 44, height: 37, rx: 11, fill: color }),
    s('rect', { x: 16, y: 25, width: 32, height: 20, rx: 8, fill: '#fff' }),
    s('circle', { cx: 25, cy: 34, r: 3.2, fill: color }),
    s('circle', { cx: 39, cy: 34, r: 3.2, fill: color }),
    glasses && s('path', { d: 'M19.5 34a5.5 5.5 0 1 0 11 0 5.5 5.5 0 1 0-11 0zM33.5 34a5.5 5.5 0 1 0 11 0 5.5 5.5 0 1 0-11 0zM30.5 34h3', fill: 'none', stroke: INK, 'stroke-width': 1.6 }),
    s('path', { d: 'M27 41c2.5 1.8 7.5 1.8 10 0', stroke: color, 'stroke-width': 2, fill: 'none', 'stroke-linecap': 'round' }),
    s('path', { d: 'M22 54h20v6H22z', fill: color, opacity: '.55' }));
}

// ------------------------------------------------------------------ the parts of our model
const paper = (x, y, c, r = 0) => s('g', { transform: `translate(${x} ${y}) rotate(${r})` },
  s('rect', { width: 17, height: 21, rx: 2, fill: '#fff', stroke: c, 'stroke-width': 2 }),
  s('path', { d: 'M4 7h9M4 11.500h9M4 16h5', stroke: c, 'stroke-width': 1.8, 'stroke-linecap': 'round' }));
const folder = (x, y, c) => s('g', { transform: `translate(${x} ${y})` },
  s('path', { d: 'M0 4a2 2 0 0 1 2-2h8l3 4h13a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2z', fill: c }),
  s('path', { d: 'M0 10h28v12a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2z', fill: '#fff', opacity: '.28' }));
const person = (x, y, c, k = 1) => s('g', { transform: `translate(${x} ${y}) scale(${k})`, fill: c },
  s('circle', { cx: 6, cy: 3.5, r: 3.5 }), s('path', { d: 'M0 17v-3.500A6 6 0 0 1 6 8a6 6 0 0 1 6 5.500V17z' }));

const PARTS = {
  sorter: () => [paper(6, 3, HEX.ink3, -8), paper(32, 1, HEX.ink3), paper(60, 1, HEX.ink3, 8),
    s('path', { d: 'M48 27v7M44.5 31l3.5 4 3.5-4', stroke: HEX.ink3, 'stroke-width': 2, fill: 'none', 'stroke-linecap': 'round' }),
    folder(3, 38, HEX.accent), folder(34, 38, HEX.Graduate), folder(65, 38, HEX.Enrolled)],
  connector: () => [
    s('path', { d: 'M20 18 48 32M76 18 48 32M20 50l28-18M76 50 48 32M20 18v32M76 18v32', stroke: '#9fb3c8', 'stroke-width': 2.5 }),
    s('circle', { cx: 20, cy: 17, r: 9, fill: HEX.Graduate }), s('circle', { cx: 76, cy: 17, r: 9, fill: HEX.Enrolled }),
    s('circle', { cx: 20, cy: 50, r: 9, fill: HEX.Dropout }), s('circle', { cx: 76, cy: 50, r: 9, fill: '#7f8fa3' }),
    s('circle', { cx: 48, cy: 33, r: 12, fill: HEX.accent })],
  reader: () => [paper(8, 22, HEX.ink3, -10), s('g', { transform: 'translate(34 2) scale(.94)' }, robot('#4d6a86', { size: 64, glasses: true }))],
  fair: () => [
    s('path', { d: 'M48 10v44M34 57h28', stroke: HEX.accent, 'stroke-width': 4, 'stroke-linecap': 'round' }),
    s('path', { d: 'M16 16h64M16 16 6 40M16 16l10 24M80 16 70 40M80 16l10 24', stroke: HEX.accent, 'stroke-width': 2.5, fill: 'none', 'stroke-linecap': 'round' }),
    s('path', { d: 'M4 40h24c0 6-5 10-12 10S4 46 4 40zM68 40h24c0 6-5 10-12 10s-12-4-12-10z', fill: '#b9cbe2' }),
    person(7, 26, HEX.Graduate, 0.8), person(16, 26, HEX.Graduate, 0.8), person(75, 26, HEX.Enrolled, 0.8)],
};
export const part = (name) => s('svg.ez-partart', { viewBox: '0 0 96 64', 'aria-hidden': 'true' }, PARTS[name]());

export function lessons(n) {
  const across = Math.ceil(n / 3);
  const width = across * 24 + 92;
  return s('svg.ez-lessonart', { viewBox: `0 0 ${width} 74`, 'aria-hidden': 'true' },
    Array.from({ length: n }, (_, i) => s('g', { transform: `translate(${(i % across) * 24} ${Math.floor(i / across) * 25})` },
      robot('#8aa3c2', { size: 22 }))),
    s('path', { d: `M${across * 24 + 6} 37h18m-6-6 6 6-6 6`, stroke: HEX.ink3, 'stroke-width': 2.5, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
    s('g', { transform: `translate(${across * 24 + 32} 7)` }, robot(HEX.accent, { size: 58, star: true })));
}

// ------------------------------------------------------------------ campus
// A drawing, not a survey of the real building. The picture is cropped from the sides when the
// space is narrow, so everything important stays near the middle.
const tree = (x, y, k, c) => s('g', { transform: `translate(${x} ${y}) scale(${k})` },
  s('path', { d: 'M-3 0c1-14 1-26 0-40h6c-1 14-1 26 0 40z', fill: '#7a5a41' }),
  s('path', { d: 'M0-92c12 0 17 8 16 16 9 2 13 10 10 18 5 9-2 20-13 19-7 5-19 5-26 0-11 1-18-10-13-19-3-8 1-16 10-18-1-8 4-16 16-16z', fill: c }));
const cypress = (x, y, k) => s('path', { transform: `translate(${x} ${y}) scale(${k})`, d: 'M0-96c9 22 14 44 12 76-1 12-5 18-12 20-7-2-11-8-12-20-2-32 3-54 12-76z', fill: '#2f6b55' });
const walker = (x, y, k, shirt, hair, bag) => s('g', { transform: `translate(${x} ${y}) scale(${k})` },
  s('path', { d: 'M-5-22-8 0h4l4-14L4 0h4L5-22z', fill: '#33475b' }),
  bag && s('rect', { x: 3, y: -42, width: 8, height: 17, rx: 3, fill: bag }),
  s('path', { d: 'M-7-20v-17c0-5 3-8 7-8s7 3 7 8v17z', fill: shirt }),
  s('circle', { cx: 0, cy: -51, r: 6, fill: SKIN[1] }),
  s('path', { d: 'M-6.500-50c-1-11 14-11 13 0-3-3-9-3-13 0z', fill: hair }));
export function campus() {
  const win = (x, y) => [s('rect', { x, y, width: 26, height: 34, rx: 2, fill: '#9fc3de' }), s('path', { d: `M${x} ${y + 34}V${y + 10}L${x + 16} ${y}h10z`, fill: '#c3dcee' }), s('path', { d: `M${x + 13} ${y}v34M${x} ${y + 17}h26`, stroke: '#f6efe4', 'stroke-width': 2 })];
  const label = (y, size, text, weight = 600) => s('text', { x: 320, y, 'text-anchor': 'middle', 'font-size': size, 'font-weight': weight, fill: '#fff' }, text);
  return s('svg.ez-campus', { viewBox: '0 86 640 272', preserveAspectRatio: 'xMidYMid slice', role: 'img', 'aria-label': 'Drawing of the Department of Computer Science, COMSATS University Islamabad, Attock Campus' },
    s('rect', { width: 640, height: 420, fill: '#cfe3f2' }),
    s('circle', { cx: 560, cy: 124, r: 20, fill: '#f6d98a' }),
    s('path', { d: 'M50 136c4-13 22-15 28-4 8-6 22-2 22 8H46c-3 0-1-4 4-4zM158 116c4-11 18-12 23-3 7-5 18-2 18 7h-45c-2 0-1-4 4-4z', fill: '#fff' }),
    s('path', { d: 'M0 236c50-40 86-46 130-26 46-44 92-50 142-12 60-40 110-36 160 4 44-30 90-34 208 22v90H0z', fill: '#a9bfb4' }),
    s('path', { d: 'M0 262c90-26 180-30 320-22s230 2 320 20v160H0z', fill: '#8fb68a' }),
    // wings
    [92, 400].map((x) => [
      s('rect', { x, y: 168, width: 148, height: 142, fill: '#d9a988' }),
      s('path', { d: `M${x} 168h148v10H${x}zM${x} 238h148v7H${x}z`, fill: '#f6efe4' }),
      [0, 1, 2].map((i) => [win(x + 16 + i * 45, 192), win(x + 16 + i * 45, 258)])]),
    // middle block with the name
    s('rect', { x: 232, y: 136, width: 176, height: 174, fill: '#c98f6c' }),
    s('path', { d: 'M224 136 320 96l96 40z', fill: '#8e4a34' }),
    s('path', { d: 'M248 131 320 102l72 29z', fill: '#a65c42' }),
    s('rect', { x: 240, y: 146, width: 160, height: 60, rx: 4, fill: '#1d4f91' }),
    label(165, 12.5, 'COMSATS University', 700), label(180, 11, 'Attock Campus'), label(197, 11, 'Computer Science'),
    [252, 278, 350, 376].map((x) => s('rect', { x, y: 222, width: 12, height: 80, fill: '#f6efe4' })),
    s('path', { d: 'M296 302v-52c0-13 11-24 24-24s24 11 24 24v52z', fill: '#24405f' }),
    s('path', { d: 'M320 228v74M300 262h40', stroke: '#6f93b8', 'stroke-width': 2 }),
    s('path', { d: 'M240 302h160v6H240zM230 308h180v6H230zM220 314h200v6H220z', fill: '#efe5d6' }),
    // path, flag, trees and students
    s('path', { d: 'M286 320h68l76 100H210z', fill: '#eadfcd' }),
    s('path', { d: 'M446 318V92', stroke: '#7d8894', 'stroke-width': 3 }),
    s('path', { d: 'M448 94h50v32h-50z', fill: '#0b6b45' }), s('path', { d: 'M448 94h12v32h-12z', fill: '#fff' }),
    s('path', { d: 'M486 103a9 9 0 1 0 2 13 7.500 7.500 0 1 1-2-13z', fill: '#fff' }), s('circle', { cx: 486, cy: 106, r: 1.8, fill: '#fff' }),
    cypress(76, 322, 1.15), cypress(566, 322, 1.15), tree(34, 336, 1.2, '#4c8c62'), tree(610, 340, 1.3, '#4c8c62'), tree(206, 338, 0.72, '#5f9d6a'), tree(434, 342, 0.72, '#5f9d6a'),
    walker(282, 350, 0.9, SHIRT[0], HAIR[0], '#c08a2b'), walker(303, 352, 0.9, SHIRT[1], SCARF[1]), walker(366, 342, 0.8, SHIRT[2], HAIR[1], '#4d6a86'));
}

// ------------------------------------------------------------------ photos
export const photo = (name, alt = '', attrs = {}) => h('img.ez-photo', { src: `/static/img/photos/${name}.webp`, alt, width: 1000, height: 667, decoding: 'async', ...attrs });
