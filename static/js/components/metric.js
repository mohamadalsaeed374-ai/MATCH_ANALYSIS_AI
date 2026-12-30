// Renders backend metric records. THE rule of the application: unavailable -> an em dash plus the reason, never a zero.
import { h } from '../core/dom.js';
import { kindLabel, kindHelp } from '../core/kinds.js';
import { metricDisplay } from '../core/format.js';

export function kindBadge(kind, reason) {
  const title = [kindHelp(kind), reason].filter(Boolean).join(' · ');
  return h('span', { class: `badge ${kind}`, title, 'data-kind': kind }, kindLabel(kind));
}
export function metricBlock({ label, rec, format, unit, note }) {
  const d = metricDisplay(rec, format);
  return h('div', { class: `metric${d.available ? '' : ' is-unavailable'}`, dataset: { kind: d.kind } },
    h('div', { class: 'm-label' }, label, kindBadge(d.kind, d.reason)),
    h('div', { class: 'm-value' }, d.text, d.available && unit ? h('small', null, unit) : null),
    d.available ? (note ? h('div', { class: 'm-note' }, note) : null) : h('div', { class: 'm-note' }, `Why: ${d.reason}`));
}
