// Chart geometry (pure, testable in Node) + small SVG builders. Missing values (null) create GAPS: they are never drawn as zero.
import { svg, h } from './dom.js';

export const polar = (cx, cy, r, a) => [cx + r * Math.sin(a), cy - r * Math.cos(a)];            // a = radians clockwise from 12 o'clock
const f = (n) => Math.round(n * 100) / 100;

export function donutArcs(slices, { cx = 50, cy = 50, r = 40, thickness = 12 } = {}) {
  const pos = slices.filter((s) => Number.isFinite(s.value) && s.value > 0); const total = pos.reduce((a, s) => a + s.value, 0);
  if (total <= 0) return []; let a0 = 0; const ri = r - thickness; const out = [];
  for (const s of pos) {
    const frac = s.value / total; let a1 = a0 + frac * 2 * Math.PI;
    if (frac > 0.99999) {                                                                          // a single slice: draw a full ring from two half arcs
      out.push({ ...s, frac, d: `M ${f(cx)} ${f(cy - r)} A ${r} ${r} 0 1 1 ${f(cx)} ${f(cy + r)} A ${r} ${r} 0 1 1 ${f(cx)} ${f(cy - r)} M ${f(cx)} ${f(cy - ri)} A ${ri} ${ri} 0 1 0 ${f(cx)} ${f(cy + ri)} A ${ri} ${ri} 0 1 0 ${f(cx)} ${f(cy - ri)} Z` });
    } else {
      const [x0, y0] = polar(cx, cy, r, a0), [x1, y1] = polar(cx, cy, r, a1), [x2, y2] = polar(cx, cy, ri, a1), [x3, y3] = polar(cx, cy, ri, a0), large = frac > 0.5 ? 1 : 0;
      out.push({ ...s, frac, d: `M ${f(x0)} ${f(y0)} A ${r} ${r} 0 ${large} 1 ${f(x1)} ${f(y1)} L ${f(x2)} ${f(y2)} A ${ri} ${ri} 0 ${large} 0 ${f(x3)} ${f(y3)} Z` });
    }
    a0 = a1;
  }
  return out;
}

// Splits a series into continuous runs; a null/NaN y ends the current run (a gap).
export function segmentsWithGaps(points) {
  const segs = []; let cur = [];
  for (const p of points) {
    if (p && Number.isFinite(p.y) && Number.isFinite(p.x)) cur.push(p); else if (cur.length) { segs.push(cur); cur = []; }
  }
  if (cur.length) segs.push(cur); return segs;
}
export const scaleLinear = ([d0, d1], [r0, r1]) => (v) => (d1 === d0 ? (r0 + r1) / 2 : r0 + ((v - d0) / (d1 - d0)) * (r1 - r0));
export const linePath = (seg, sx, sy) => seg.map((p, i) => `${i ? 'L' : 'M'} ${f(sx(p.x))} ${f(sy(p.y))}`).join(' ');

export function donutChart({ slices, size = 150, thickness = 16, centerText = '', centerSub = '', label = 'chart' }) {
  const arcs = donutArcs(slices, { cx: 50, cy: 50, r: 44, thickness: thickness * (100 / size) });
  const root = svg('svg', { viewBox: '0 0 100 100', width: size, height: size, role: 'img', 'aria-label': label, class: 'chart-donut' },
    svg('circle', { cx: 50, cy: 50, r: 44 - thickness * (100 / size) / 2, fill: 'none', stroke: 'rgba(255,255,255,.07)', 'stroke-width': thickness * (100 / size) }),
    arcs.map((a) => svg('path', { d: a.d, fill: a.color, 'fill-rule': 'evenodd', stroke: 'rgba(5,10,24,.9)', 'stroke-width': .6 })),
    centerText ? svg('text', { x: 50, y: centerSub ? 50 : 53, 'text-anchor': 'middle', class: 'donut-center' }, centerText) : null,
    centerSub ? svg('text', { x: 50, y: 62, 'text-anchor': 'middle', class: 'donut-sub' }, centerSub) : null);
  return root;
}

export function stackedBar(parts, { label = 'distribution' } = {}) {
  return h('div', { class: 'stackbar', role: 'img', 'aria-label': label }, parts.filter((p) => p.frac > 0).map((p) => h('i', { style: { width: `${(p.frac * 100).toFixed(2)}%`, background: p.color }, title: `${p.label}: ${(p.frac * 100).toFixed(1)}%` })));
}

// Line chart with honest gaps. series: [{name, color, points:[{x, y|null}]}]
export function lineChart({ series, width = 420, height = 170, xDomain, yDomain = [0, 1], xTicks = 5, yTicks = 4, formatX = (v) => v, formatY = (v) => v, label = 'line chart' }) {
  const m = { l: 40, r: 12, t: 10, b: 24 }; const sx = scaleLinear(xDomain, [m.l, width - m.r]); const sy = scaleLinear(yDomain, [height - m.b, m.t]);
  const grid = []; for (let i = 0; i <= yTicks; i++) { const v = yDomain[0] + ((yDomain[1] - yDomain[0]) * i) / yTicks; grid.push(svg('line', { x1: m.l, x2: width - m.r, y1: sy(v), y2: sy(v), class: 'grid-line' }), svg('text', { x: m.l - 6, y: sy(v) + 3.5, 'text-anchor': 'end', class: 'axis-text' }, String(formatY(v)))); }
  for (let i = 0; i <= xTicks; i++) { const v = xDomain[0] + ((xDomain[1] - xDomain[0]) * i) / xTicks; grid.push(svg('text', { x: sx(v), y: height - 6, 'text-anchor': 'middle', class: 'axis-text' }, String(formatX(v)))); }
  const lines = series.flatMap((s) => segmentsWithGaps(s.points).map((seg) => seg.length === 1
    ? svg('circle', { cx: sx(seg[0].x), cy: sy(seg[0].y), r: 2.6, fill: s.color })
    : svg('path', { d: linePath(seg, sx, sy), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' })));
  return svg('svg', { viewBox: `0 0 ${width} ${height}`, width: '100%', role: 'img', 'aria-label': label, class: 'chart-line' }, grid, lines);
}
