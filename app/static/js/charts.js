// charts.js: hand-rolled SVG chart primitives (no chart library, works offline).
//
// Every chart uses a fixed viewBox and scales with its container (width: 100%),
// so it can be drawn while its view is hidden. Never measure the DOM.
//
//   linear([d0, d1], [r0, r1])        scale with .invert() and .ticks(n)
//   band(keys, [r0, r1], padding)     band scale with .bandwidth
//   chartSvg(w, h, {label})           <svg class="chart">
//   axisLeft / axisBottom             axes with optional grid lines
//   lineChart({...})                  multi-series lines, crosshair tooltip, .setVisible(key, on)
//   hBars({...})                      horizontal bars (plain or diverging around zero)
//   heatmap({...})                    matrix of cells (confusion matrix, attention map)
//   ternary({...})                    3-class probability simplex with decision regions
//   sparkHistogram({...})             tiny training histogram with a value marker
//   legend(items, onToggle)           HTML legend; buttons toggle series

import { s, h, fmt, HEX, mix, clamp, tip, append } from './dom.js';

export function niceTicks(lo, hi, count = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const raw = (hi - lo) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm >= 7.5 ? 10 : norm >= 3.5 ? 5 : norm >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

export function linear([d0, d1], [r0, r1]) {
  const span = d1 - d0 || 1;
  const f = (x) => r0 + ((x - d0) / span) * (r1 - r0);
  f.invert = (y) => d0 + ((y - r0) / (r1 - r0 || 1)) * span;
  f.ticks = (n = 5) => niceTicks(Math.min(d0, d1), Math.max(d0, d1), n);
  f.domain = [d0, d1];
  f.range = [r0, r1];
  return f;
}

export function band(keys, [r0, r1], padding = 0.25) {
  const step = (r1 - r0) / Math.max(1, keys.length);
  const bw = step * (1 - padding);
  const f = (key) => r0 + keys.indexOf(key) * step + (step - bw) / 2;
  f.bandwidth = bw;
  f.step = step;
  f.keys = keys;
  return f;
}

export function chartSvg(width, height, { label, cls } = {}) {
  return s('svg', { viewBox: `0 0 ${width} ${height}`, class: ['chart', cls], role: 'img', 'aria-label': label || null, preserveAspectRatio: 'xMidYMid meet' });
}

export function svgPoint(svg, evt) {
  const m = svg.getScreenCTM();
  if (!m) return { x: 0, y: 0 };
  return new DOMPoint(evt.clientX, evt.clientY).matrixTransform(m.inverse());
}

export function axisLeft(scale, { x = 0, ticks = 5, format = (v) => v, grid = 0, label, values } = {}) {
  const g = s('g.axis');
  const tickValues = values || scale.ticks(ticks);
  if (grid) append(g, s('g.grid', tickValues.map((v) => s('line', { x1: x, x2: x + grid, y1: scale(v), y2: scale(v) }))));
  append(g, s('line', { x1: x, x2: x, y1: scale.range[0], y2: scale.range[1] }));
  for (const v of tickValues) {
    append(g, s('text', { x: x - 6, y: scale(v), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, format(v)));
  }
  if (label) {
    const mid = (scale.range[0] + scale.range[1]) / 2;
    append(g, s('text.label', { transform: `translate(${x - 40} ${mid}) rotate(-90)`, 'text-anchor': 'middle' }, label));
  }
  return g;
}

export function axisBottom(scale, { y = 0, ticks = 5, format = (v) => v, grid = 0, label, values, labelOffset = 32 } = {}) {
  const g = s('g.axis');
  const tickValues = values || scale.ticks(ticks);
  if (grid) append(g, s('g.grid', tickValues.map((v) => s('line', { x1: scale(v), x2: scale(v), y1: y, y2: y - grid }))));
  append(g, s('line', { x1: scale.range[0], x2: scale.range[1], y1: y, y2: y }));
  for (const v of tickValues) {
    append(g, s('line', { x1: scale(v), x2: scale(v), y1: y, y2: y + 4 }));
    append(g, s('text', { x: scale(v), y: y + 16, 'text-anchor': 'middle' }, format(v)));
  }
  if (label) append(g, s('text.label', { x: (scale.range[0] + scale.range[1]) / 2, y: y + labelOffset, 'text-anchor': 'middle' }, label));
  return g;
}

export function linePath(points, x, y) {
  let d = '';
  points.forEach(([a, b], i) => {
    if (b == null || a == null) return;
    d += `${d ? 'L' : 'M'}${x(a).toFixed(2)},${y(b).toFixed(2)}`;
  });
  return d;
}

// lineChart({width, height, margin, x: {domain, label, ticks, format}, y: {...},
//            series: [{key, label, color, points: [[x, y], ...], dash, width, area, step}],
//            markers: [{x, y, color, label, r}], vlines: [{x, label, color, dash}], hlines: [...],
//            diagonal: true, tipTitle: (x) => string, tipValue: (y, series) => string, hover: true})
export function lineChart(opts) {
  const { width = 640, height = 320, series = [], markers = [], vlines = [], hlines = [] } = opts;
  const m = { top: 14, right: 18, bottom: 44, left: 52, ...(opts.margin || {}) };
  const xo = opts.x || {};
  const yo = opts.y || {};
  const allX = series.flatMap((sr) => sr.points.map((p) => p[0]));
  const allY = series.flatMap((sr) => sr.points.map((p) => p[1])).filter((v) => v != null);
  const xd = xo.domain || [Math.min(...allX), Math.max(...allX)];
  const yd = yo.domain || [Math.min(...allY), Math.max(...allY)];
  const x = linear(xd, [m.left, width - m.right]);
  const y = linear(yd, [height - m.bottom, m.top]);
  const svg = chartSvg(width, height, { label: opts.label });
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  append(svg,
    axisLeft(y, { x: m.left, ticks: yo.ticks || 5, format: yo.format || ((v) => v), grid: iw, label: yo.label, values: yo.values }),
    axisBottom(x, { y: height - m.bottom, ticks: xo.ticks || 6, format: xo.format || ((v) => v), grid: ih, label: xo.label, values: xo.values }));

  if (opts.diagonal) {
    append(svg, s('line', { x1: x(xd[0]), y1: y(yd[0]), x2: x(xd[1]), y2: y(yd[1]), stroke: HEX.rule2, 'stroke-dasharray': '4 4' }));
  }
  for (const line of hlines) {
    append(svg, s('line', { x1: m.left, x2: width - m.right, y1: y(line.y), y2: y(line.y), stroke: line.color || HEX.ink3, 'stroke-dasharray': line.dash || '3 3' }),
      line.label && s('text.label', { x: width - m.right - 4, y: y(line.y) - 5, 'text-anchor': 'end' }, line.label));
  }
  for (const line of vlines) {
    append(svg, s('line', { x1: x(line.x), x2: x(line.x), y1: m.top, y2: height - m.bottom, stroke: line.color || HEX.ink3, 'stroke-dasharray': line.dash || '3 3' }),
      line.label && s('text.label', { x: x(line.x) + 4, y: m.top + 10 }, line.label));
  }

  const groups = new Map();
  const layer = s('g');
  for (const sr of series) {
    const g = s('g', { 'data-series': sr.key });
    let pts = sr.points;
    if (sr.step) {
      pts = [];
      sr.points.forEach((p, i) => {
        if (i > 0) pts.push([p[0], sr.points[i - 1][1]]);
        pts.push(p);
      });
    }
    if (sr.area) {
      const d = `${linePath(pts, x, y)}L${x(pts[pts.length - 1][0])},${y(yd[0])}L${x(pts[0][0])},${y(yd[0])}Z`;
      append(g, s('path', { d, fill: sr.color, opacity: 0.08, stroke: 'none' }));
    }
    append(g, s('path', { d: linePath(pts, x, y), fill: 'none', stroke: sr.color, 'stroke-width': sr.width || 2, 'stroke-dasharray': sr.dash || null, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    groups.set(sr.key, g);
    append(layer, g);
  }
  append(svg, layer);

  for (const mk of markers) {
    append(svg, s('circle', { cx: x(mk.x), cy: y(mk.y), r: mk.r || 4.5, fill: mk.color || HEX.ink, stroke: '#fff', 'stroke-width': 1.5 }),
      mk.label && s('text.value', { x: x(mk.x) + 8, y: y(mk.y) - 8 }, mk.label));
  }

  const visible = new Set(series.map((sr) => sr.key));
  svg.setVisible = (key, on) => {
    const g = groups.get(key);
    if (!g) return;
    g.style.display = on ? '' : 'none';
    if (on) visible.add(key); else visible.delete(key);
  };

  if (opts.hover !== false && series.length) {
    const rule = s('line', { y1: m.top, y2: height - m.bottom, stroke: HEX.ink3, 'stroke-width': 1, opacity: 0 });
    const dots = s('g');
    const overlay = s('rect', { x: m.left, y: m.top, width: iw, height: ih, fill: 'transparent' });
    append(svg, rule, dots, overlay);
    overlay.addEventListener('pointermove', (evt) => {
      const p = svgPoint(svg, evt);
      const xv = x.invert(p.x);
      const hits = [];
      for (const sr of series) {
        if (!visible.has(sr.key) || !sr.points.length) continue;
        let best = sr.points[0];
        for (const pt of sr.points) if (Math.abs(pt[0] - xv) < Math.abs(best[0] - xv)) best = pt;
        if (best[1] != null) hits.push({ series: sr, point: best });
      }
      if (!hits.length) return;
      const xr = hits[0].point[0];
      rule.setAttribute('x1', x(xr));
      rule.setAttribute('x2', x(xr));
      rule.setAttribute('opacity', 0.6);
      dots.replaceChildren(...hits.map(({ series: sr, point }) => s('circle', { cx: x(point[0]), cy: y(point[1]), r: 3.5, fill: sr.color, stroke: '#fff', 'stroke-width': 1.2 })));
      const title = opts.tipTitle ? opts.tipTitle(xr, hits) : `${xo.label || 'x'} = ${fmt.value(xr)}`;
      tip.show(evt, h('div',
        h('b', title),
        h('div', { style: { marginTop: '4px', display: 'grid', gap: '2px' } }, hits.map(({ series: sr, point }) =>
          h('div', { style: { display: 'flex', gap: '8px', alignItems: 'center' } },
            h('i', { style: { width: '10px', height: '3px', background: sr.color, display: 'inline-block' } }),
            h('span', { style: { flex: 1 } }, sr.label || sr.key),
            h('span.mono', opts.tipValue ? opts.tipValue(point[1], sr, point) : fmt.num(point[1], 3)))))));
    });
    overlay.addEventListener('pointerleave', () => {
      rule.setAttribute('opacity', 0);
      dots.replaceChildren();
      tip.hide();
    });
  }
  svg.scales = { x, y };
  return svg;
}

// hBars({items: [{key, label, sub, value, color, tip, onClick, strong}], width, rowHeight, labelWidth,
//        valueWidth, domain, format, diverging, axisLabel, ticks})
export function hBars(opts) {
  const { items = [], width = 560, rowHeight = 24, labelWidth = 220, valueWidth = 64, format = (v) => fmt.num(v, 3) } = opts;
  const top = opts.axisLabel ? 8 : 4;
  const bottom = opts.ticks === false ? 6 : 28;
  const height = top + items.length * rowHeight + bottom;
  const maxAbs = Math.max(1e-9, ...items.map((it) => Math.abs(it.value)));
  const domain = opts.domain || (opts.diverging ? [-maxAbs, maxAbs] : [0, maxAbs]);
  const x = linear(domain, [labelWidth, width - valueWidth]);
  const svg = chartSvg(width, height, { label: opts.label });
  const zero = x(clamp(0, domain[0], domain[1]));

  if (opts.ticks !== false) {
    const ticks = x.ticks(opts.tickCount || 4);
    append(svg, s('g.grid', ticks.map((v) => s('line', { x1: x(v), x2: x(v), y1: top, y2: top + items.length * rowHeight }))));
    append(svg, s('g.axis', ticks.map((v) => s('text', { x: x(v), y: height - 10, 'text-anchor': 'middle' }, opts.tickFormat ? opts.tickFormat(v) : fmt.value(v)))));
  }
  append(svg, s('line', { x1: zero, x2: zero, y1: top - 2, y2: top + items.length * rowHeight + 2, stroke: HEX.ink3, 'stroke-width': 1 }));

  items.forEach((it, i) => {
    const yTop = top + i * rowHeight;
    const mid = yTop + rowHeight / 2;
    const barH = Math.min(14, rowHeight - 8);
    const x1 = x(clamp(it.value, domain[0], domain[1]));
    const row = s('g', { class: it.onClick ? 'bar-row clickable' : 'bar-row', style: it.onClick ? { cursor: 'pointer' } : null });
    append(row,
      s('rect', { x: 0, y: yTop, width, height: rowHeight, fill: 'transparent', class: 'row-bg' }),
      s('text', { x: labelWidth - 10, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fontWeight: it.strong ? 600 : 400 } },
        it.label, it.sub != null && it.sub !== '' && s('tspan', { fill: HEX.ink3 }, ` = ${it.sub}`)),
      s('rect', { x: Math.min(zero, x1), y: mid - barH / 2, width: Math.max(1, Math.abs(x1 - zero)), height: barH, rx: 1.5, fill: it.color || HEX.accent, opacity: it.muted ? 0.45 : 1 }),
      s('text.value', { x: width - 4, y: mid, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, format(it.value)));
    if (it.tip) {
      row.addEventListener('pointerenter', (e) => { row.querySelector('.row-bg').setAttribute('fill', HEX.paper2); tip.show(e, typeof it.tip === 'function' ? it.tip() : it.tip); });
      row.addEventListener('pointermove', (e) => tip.move(e));
      row.addEventListener('pointerleave', () => { row.querySelector('.row-bg').setAttribute('fill', 'transparent'); tip.hide(); });
    }
    if (it.onClick) row.addEventListener('click', () => it.onClick(it));
    append(svg, row);
  });
  if (opts.axisLabel) append(svg, s('text.label', { x: zero, y: height - 1, 'text-anchor': 'middle' }, opts.axisLabel));
  return svg;
}

// heatmap({rows, cols, values, width, cell, labelWidth, top, low, high, domain, format, showValues,
//          rowTitle, colTitle, tip: (r, c, v) => node, onCell, highlight: (r, c) => bool})
export function heatmap(opts) {
  const { rows, cols, values } = opts;
  const labelWidth = opts.labelWidth ?? 90;
  const top = opts.top ?? 28;
  const cell = opts.cell ?? 44;
  const width = labelWidth + cols.length * cell + 8;
  const height = top + rows.length * cell + (opts.colTitle ? 26 : 8);
  const flat = values.flat();
  const [lo, hi] = opts.domain || [Math.min(...flat), Math.max(...flat)];
  const low = opts.low || HEX.paper;
  const high = opts.high || HEX.accent;
  const svg = chartSvg(width, height, { label: opts.label });
  const format = opts.format || ((v) => fmt.num(v, 2));

  cols.forEach((c, j) => append(svg, s('text', { x: labelWidth + j * cell + cell / 2, y: top - 9, 'text-anchor': 'middle', style: { fontSize: '10.5px' }, fill: HEX.ink2 }, c)));
  rows.forEach((r, i) => {
    append(svg, s('text', { x: labelWidth - 8, y: top + i * cell + cell / 2, 'text-anchor': 'end', 'dominant-baseline': 'middle', style: { fontSize: '10.5px' }, fill: HEX.ink2 }, r));
    cols.forEach((c, j) => {
      const v = values[i][j];
      const t = hi === lo ? 0 : (v - lo) / (hi - lo);
      const fill = mix(low, high, t);
      const g = s('g');
      append(g, s('rect', { x: labelWidth + j * cell + 1, y: top + i * cell + 1, width: cell - 2, height: cell - 2, rx: 2, fill, stroke: opts.highlight?.(i, j) ? HEX.ink : 'none', 'stroke-width': 1.5 }));
      if (opts.showValues !== false && cell >= 26) {
        append(g, s('text', { x: labelWidth + j * cell + cell / 2, y: top + i * cell + cell / 2, 'text-anchor': 'middle', 'dominant-baseline': 'middle', fill: t > 0.55 ? '#fff' : HEX.ink, style: { fontFamily: 'var(--mono)', fontSize: cell >= 50 ? '12px' : '10px' } }, opts.cellText ? opts.cellText(v, i, j) : format(v)));
      }
      if (opts.tip) {
        g.addEventListener('pointerenter', (e) => tip.show(e, opts.tip(i, j, v)));
        g.addEventListener('pointermove', (e) => tip.move(e));
        g.addEventListener('pointerleave', () => tip.hide());
      }
      if (opts.onCell) {
        g.style.cursor = 'pointer';
        g.addEventListener('click', () => opts.onCell(i, j, v));
      }
      append(svg, g);
    });
  });
  if (opts.colTitle) append(svg, s('text.label', { x: labelWidth + (cols.length * cell) / 2, y: height - 6, 'text-anchor': 'middle' }, opts.colTitle));
  if (opts.rowTitle) append(svg, s('text.label', { x: 10, y: top - 9 }, opts.rowTitle));
  return svg;
}

// ternary({width, classes, background: [{p: [d, e, g], color, data}], onPoint(data), pointTip(data),
//          markers: [{p, color, label, ring}], threshold, regions: true})
// Vertices: classes[1] top, classes[0] bottom-left, classes[2] bottom-right.
export function ternary(opts) {
  const classes = opts.classes || ['Dropout', 'Enrolled', 'Graduate'];
  const width = opts.width || 460;
  const pad = 38;
  const side = width - pad * 2;
  const triH = (side * Math.sqrt(3)) / 2;
  const height = triH + pad * 2 + 6;
  const V = [
    [pad, pad + triH],
    [pad + side / 2, pad],
    [pad + side, pad + triH],
  ];
  const pos = (p) => [p[0] * V[0][0] + p[1] * V[1][0] + p[2] * V[2][0], p[0] * V[0][1] + p[1] * V[1][1] + p[2] * V[2][1]];
  const pt = (p) => pos(p).map((v) => v.toFixed(2)).join(',');
  const svg = chartSvg(width, height, { label: opts.label || 'Probability simplex' });
  const center = [1 / 3, 1 / 3, 1 / 3];

  if (opts.regions !== false) {
    classes.forEach((c, i) => {
      const a = [0, 0, 0];
      a[i] = 1;
      const mids = [0, 1, 2].filter((j) => j !== i).map((j) => {
        const q = [0, 0, 0];
        q[i] = 0.5;
        q[j] = 0.5;
        return q;
      });
      append(svg, s('polygon', { points: [pt(a), pt(mids[0]), pt(center), pt(mids[1])].join(' '), fill: classSoftHex(c), opacity: 0.55 }));
    });
  }

  const thr = opts.threshold ?? 0.6;
  if (thr > 0.5) {
    const hex = [];
    const order = [[0, 1], [1, 2], [2, 0]];
    for (const [a, b] of order) {
      const p1 = [0, 0, 0];
      p1[a] = thr;
      p1[b] = 1 - thr;
      const p2 = [0, 0, 0];
      p2[a] = 1 - thr;
      p2[b] = thr;
      hex.push(pt(p1), pt(p2));
    }
    const patternId = `hatch-${Math.random().toString(36).slice(2, 8)}`;
    append(svg, s('defs', s('pattern', { id: patternId, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
      s('line', { x1: 0, y1: 0, x2: 0, y2: 6, stroke: HEX.ink3, 'stroke-width': 0.8, opacity: 0.35 }))));
    append(svg, s('polygon', { points: hex.join(' '), fill: `url(#${patternId})`, stroke: HEX.ink3, 'stroke-width': 0.8, 'stroke-dasharray': '3 3' }));
  }

  const grid = s('g', { stroke: HEX.rule2, 'stroke-width': 0.6, opacity: 0.8 });
  for (const t of [0.2, 0.4, 0.6, 0.8]) {
    for (let i = 0; i < 3; i += 1) {
      const others = [0, 1, 2].filter((j) => j !== i);
      const a = [0, 0, 0];
      a[i] = t;
      a[others[0]] = 1 - t;
      const b = [0, 0, 0];
      b[i] = t;
      b[others[1]] = 1 - t;
      const [x1, y1] = pos(a);
      const [x2, y2] = pos(b);
      append(grid, s('line', { x1, y1, x2, y2 }));
    }
  }
  append(svg, grid);
  for (let i = 0; i < 3; i += 1) {
    const j = (i + 1) % 3;
    const mid = [0, 0, 0];
    mid[i] = 0.5;
    mid[j] = 0.5;
    const [x1, y1] = pos(mid);
    const [x2, y2] = pos(center);
    append(svg, s('line', { x1, y1, x2, y2, stroke: HEX.ink3, 'stroke-width': 0.8, 'stroke-dasharray': '2 3' }));
  }
  append(svg, s('polygon', { points: V.map((v) => v.join(',')).join(' '), fill: 'none', stroke: HEX.ink2, 'stroke-width': 1.2 }));

  const labelPos = [
    [V[0][0] - 6, V[0][1] + 20, 'start'],
    [V[1][0], V[1][1] - 12, 'middle'],
    [V[2][0] + 6, V[2][1] + 20, 'end'],
  ];
  classes.forEach((c, i) => append(svg, s('text', { x: labelPos[i][0], y: labelPos[i][1], 'text-anchor': labelPos[i][2], fill: classColorHex(c), style: { fontWeight: 700, fontSize: '12px' } }, c)));

  if (opts.background?.length) {
    const layer = s('g');
    opts.background.forEach((b, idx) => {
      const [cx, cy] = pos(b.p);
      const dot = s('circle', { cx: cx.toFixed(1), cy: cy.toFixed(1), r: b.r || 2.3, fill: b.color || HEX.ink3, opacity: b.opacity ?? 0.42 });
      dot.dataset.i = idx;
      append(layer, dot);
    });
    if (opts.pointTip || opts.onPoint) {
      layer.style.cursor = opts.onPoint ? 'pointer' : 'default';
      layer.addEventListener('pointerover', (e) => {
        const i = e.target?.dataset?.i;
        if (i == null) return;
        e.target.setAttribute('r', 5);
        e.target.setAttribute('opacity', 1);
        if (opts.pointTip) tip.show(e, opts.pointTip(opts.background[i].data, opts.background[i]));
      });
      layer.addEventListener('pointermove', (e) => tip.move(e));
      layer.addEventListener('pointerout', (e) => {
        const i = e.target?.dataset?.i;
        if (i == null) return;
        e.target.setAttribute('r', opts.background[i].r || 2.3);
        e.target.setAttribute('opacity', opts.background[i].opacity ?? 0.42);
        tip.hide();
      });
      if (opts.onPoint) {
        layer.addEventListener('click', (e) => {
          const i = e.target?.dataset?.i;
          if (i != null) { tip.hide(); opts.onPoint(opts.background[i].data, opts.background[i]); }
        });
      }
    }
    append(svg, layer);
  }

  const markers = opts.markers || [];
  if (markers.length > 1) {
    const [x1, y1] = pos(markers[0].p);
    const [x2, y2] = pos(markers[1].p);
    append(svg, s('line', { x1, y1, x2, y2, stroke: HEX.ink2, 'stroke-width': 1, 'stroke-dasharray': '2 2' }));
  }
  const [ox, oy] = pos(center);
  markers.forEach((mk, i) => {
    const [cx, cy] = pos(mk.p);
    const g = s('g', { class: 'ternary-marker' });
    append(g,
      s('circle', { cx, cy, r: 11, fill: 'none', stroke: mk.color, 'stroke-width': 1, opacity: 0.45 }),
      s('circle', { cx, cy, r: 6.5, fill: mk.color, stroke: '#fff', 'stroke-width': 2 }));
    if (mk.label) {
      let dx = ox - cx;
      let dy = oy - cy;
      const len = Math.hypot(dx, dy);
      if (len < 1) { dx = 1; dy = 0; } else { dx /= len; dy /= len; }
      const lx = cx + dx * 20;
      const ly = cy + dy * 20 + i * 15 + 4;
      append(g, s('text', { x: lx, y: ly, 'text-anchor': dx >= 0 ? 'start' : 'end', fill: HEX.ink, style: { fontWeight: 700, fontSize: '11.5px', paintOrder: 'stroke', stroke: '#fffdf8', strokeWidth: '3px' } }, mk.label));
    }
    if (mk.tip) {
      g.addEventListener('pointerenter', (e) => tip.show(e, mk.tip));
      g.addEventListener('pointermove', (e) => tip.move(e));
      g.addEventListener('pointerleave', () => tip.hide());
    }
    append(svg, g);
  });
  svg.project = pos;
  return svg;
}

function classColorHex(c) {
  return HEX[c] || HEX.ink;
}

function classSoftHex(c) {
  return HEX[`${c}Soft`] || HEX.paper2;
}

// sparkHistogram({histogram: {edges, counts}, value, training: {min, max}, width, height, state: 'ok'|'warn'|'bad'})
export function sparkHistogram({ histogram, value, training, width = 176, height = 16, state = 'ok' }) {
  const svg = s('svg.spark', { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  if (!histogram?.counts?.length) return svg;
  const { edges, counts } = histogram;
  let lo = edges[0];
  let hi = edges[edges.length - 1];
  const v = Number(value);
  if (Number.isFinite(v)) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  const x = linear([lo, hi], [1, width - 1]);
  const maxC = Math.max(...counts, 1);
  counts.forEach((c, i) => {
    const x0 = x(edges[i]);
    const x1 = x(edges[i + 1]);
    const bh = c ? Math.max(1.5, Math.sqrt(c / maxC) * (height - 3)) : 0;
    const inside = training ? edges[i + 1] > training.min && edges[i] < training.max + 1e-9 : true;
    append(svg, s('rect', { x: x0 + 0.4, y: height - bh, width: Math.max(0.8, x1 - x0 - 0.8), height: bh, class: inside ? 'in' : null }));
  });
  if (Number.isFinite(v)) {
    const xv = x(v);
    append(svg, s('line', { x1: xv, x2: xv, y1: 0, y2: height, class: `mark ${state === 'ok' ? '' : state}` }));
  }
  return svg;
}

// legend([{key, label, color, line, active}], onToggle(key, active)) -> div.legend
export function legend(items, onToggle) {
  return h('div.legend', items.map((it) => {
    const swatch = h(`i${it.line ? '.line' : ''}`, { style: { background: it.color } });
    if (!onToggle) return h('span', swatch, it.label);
    const b = h('button', { type: 'button', 'aria-pressed': String(it.active !== false) }, swatch, it.label);
    b.addEventListener('click', () => {
      const on = b.getAttribute('aria-pressed') !== 'true';
      b.setAttribute('aria-pressed', String(on));
      onToggle(it.key, on);
    });
    return b;
  }));
}
