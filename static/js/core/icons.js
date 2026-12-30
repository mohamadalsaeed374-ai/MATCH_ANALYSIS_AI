// Stroke icons authored for this project (simple geometric paths). Each entry: array of path strings or [tag, attrs] shapes.
import { svg, h } from './dom.js';
const P = (...d) => d;
export const ICONS = {
  home: P('M3.5 11 12 4l8.5 7', 'M5.5 9.5V20h13V9.5', 'M10 20v-5.5h4V20'),
  video: P(['rect', { x: 3, y: 5.5, width: 13.5, height: 13, rx: 2.5 }], 'M16.5 10.5 21 8v8l-4.5-2.5'),
  users: P(['circle', { cx: 9, cy: 8.5, r: 3.2 }], 'M3 19.5c.6-3.3 3.1-5 6-5s5.4 1.7 6 5', ['circle', { cx: 17, cy: 9.5, r: 2.4 }], 'M16.5 14.7c2.3.2 3.9 1.7 4.5 4.3'),
  ball: P(['circle', { cx: 12, cy: 12, r: 8.5 }], 'M12 7.6l3.6 2.6-1.4 4.2H9.8L8.4 10.2z', 'M12 7.6V3.6M15.6 10.2l3.5-1.2M14.2 14.4l2.2 3.2M9.8 14.4l-2.2 3.2M8.4 10.2 4.9 9'),
  pitch: P(['rect', { x: 3, y: 5, width: 18, height: 14, rx: 1.5 }], 'M12 5v14', ['circle', { cx: 12, cy: 12, r: 2.6 }], 'M3 9.5h2.8v5H3M21 9.5h-2.8v5H21'),
  flame: P('M12 3c.6 3.2 4.7 5 4.7 9.4A4.7 4.7 0 0 1 12 17a4.7 4.7 0 0 1-4.7-4.6c0-2 1-3.2 2-4.2.2 1.5.9 2.2 1.7 2.5C10.6 8.3 11.2 5.5 12 3z', 'M12 21v-2'),
  network: P(['circle', { cx: 6, cy: 7, r: 2 }], ['circle', { cx: 18, cy: 6, r: 2 }], ['circle', { cx: 12, cy: 17, r: 2 }], ['circle', { cx: 5, cy: 17, r: 1.6 }], 'M7.7 8l3 7.3M16.6 7.5 13.3 15M8 7.3l8 -.9M6.2 15.5 6 9'),
  pie: P('M12 3.5a8.5 8.5 0 1 0 8.5 8.5H12z', 'M14.5 3.7A8.5 8.5 0 0 1 20.3 9.5h-5.8z'),
  chart: P('M4 20V10', 'M10 20V4', 'M16 20v-8', 'M21 20H3'),
  report: P('M6 3.5h8l4 4V20.5H6z', 'M14 3.5v4h4', 'M9 12h6M9 15.5h6M9 9h2'),
  settings: P(['circle', { cx: 12, cy: 12, r: 3 }], 'M12 3v2.4M12 18.6V21M3 12h2.4M18.6 12H21M5.6 5.6l1.7 1.7M16.7 16.7l1.7 1.7M5.6 18.4l1.7-1.7M16.7 7.3l1.7-1.7'),
  info: P(['circle', { cx: 12, cy: 12, r: 9 }], 'M12 11v5.5', ['circle', { cx: 12, cy: 7.8, r: .6 }]),
  play: P('M7 4.5v15l12-7.5z'), pause: P('M8 5v14M16 5v14'), stop: P(['rect', { x: 6, y: 6, width: 12, height: 12, rx: 1.5 }]),
  upload: P('M12 16V4M7 9l5-5 5 5', 'M4 16v3.5h16V16'), download: P('M12 4v12M7 11l5 5 5-5', 'M4 19.5h16'),
  alert: P('M12 3.5 21.5 20h-19z', 'M12 10v4.5', ['circle', { cx: 12, cy: 17.2, r: .6 }]), check: P('M4.5 12.5l5 5 10-11'), x: P('M5 5l14 14M19 5 5 19'),
  refresh: P('M20 11a8 8 0 1 0-2.3 5.6', 'M20 4v7h-7'), clock: P(['circle', { cx: 12, cy: 12, r: 9 }], 'M12 7v5l3.2 2'), gpu: P(['rect', { x: 3, y: 7, width: 18, height: 10, rx: 2 }], ['circle', { cx: 9, cy: 12, r: 2.3 }], 'M15 10.5h3M15 13.5h3M6 17v2M18 17v2'),
  shield: P('M12 3 5 6v5.5c0 4.4 2.8 7.6 7 9.5 4.2-1.9 7-5.1 7-9.5V6z', 'M9 12l2.2 2.2L15.5 10'), eye: P('M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z', ['circle', { cx: 12, cy: 12, r: 2.8 }]),
  crosshair: P(['circle', { cx: 12, cy: 12, r: 7 }], 'M12 2.5v5M12 16.5v5M2.5 12h5M16.5 12h5'), layers: P('M12 3.5 3 8.5l9 5 9-5z', 'M3 13l9 5 9-5'), bolt: P('M13 3 5 13.5h6L10 21l9-11h-6z'),
  target: P(['circle', { cx: 12, cy: 12, r: 8.5 }], ['circle', { cx: 12, cy: 12, r: 4.5 }], ['circle', { cx: 12, cy: 12, r: .8 }]), lock: P(['rect', { x: 5, y: 10.5, width: 14, height: 10, rx: 2 }], 'M8 10.5V8a4 4 0 0 1 8 0v2.5'),
  hourglass: P('M7 3.5h10M7 20.5h10', 'M8 3.5c0 4 4 5 4 8.5S8 16.5 8 20.5M16 3.5c0 4-4 5-4 8.5s4 4.5 4 8.5'),
  trash: P('M4 7h16', 'M9 7V5.5h6V7', 'M7 7l.8 12.5h8.4L17 7', 'M10 11v5', 'M14 11v5'),
  activity: P('M3 12h4l2.5-7 4 14L17 12h4'),
};

export function icon(name, size = 20) {
  const shapes = ICONS[name] || ICONS.info;
  const s = svg('svg', { viewBox: '0 0 24 24', width: size, height: size, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.8, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true', focusable: 'false' },
    shapes.map((d) => (typeof d === 'string' ? svg('path', { d }) : svg(d[0], d[1]))));
  return h('span', { class: 'ico' }, s);
}
export function applyStaticIcons(root = document) { root.querySelectorAll('[data-icon]').forEach((n) => n.replaceChildren(icon(n.dataset.icon).firstChild)); }
