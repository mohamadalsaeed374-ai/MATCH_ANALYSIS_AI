// Loading / empty / error / unavailable states: every view uses these so the application always says what is going on.
import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';

export function loadingState(message = 'Loading…') {
  return h('div', { class: 'state', role: 'status', 'aria-live': 'polite' }, h('div', { class: 'spinner', 'aria-hidden': 'true' }), h('p', null, message));
}
export function skeletonGrid(n = 6) {
  return h('div', { class: 'kpi-row', 'aria-busy': 'true', 'aria-label': 'Loading' }, Array.from({ length: n }, () => h('div', { class: 'panel' }, h('div', { class: 'skeleton', style: { height: '92px', margin: '14px' } }))));
}
export function emptyState({ icon: ic = 'info', title, text, actions = [] } = {}) {
  return h('div', { class: 'state' }, h('div', { class: 'state-ico' }, icon(ic, 26)), h('h3', null, title), text ? h('p', null, text) : null, actions.length ? h('div', { class: 'row', style: { justifyContent: 'center' } }, actions) : null);
}
export function errorState(err, { title = 'Something went wrong', onRetry } = {}) {
  const msg = (err && err.message) || 'Unexpected error';
  const detail = err && (err.code || err.status) ? [err.code, err.status ? `HTTP ${err.status}` : null].filter(Boolean).join(' · ') : '';
  return h('div', { class: 'state error', role: 'alert' }, h('div', { class: 'state-ico' }, icon('alert', 26)), h('h3', null, title), h('p', null, msg),
    err && err.hint ? h('p', { class: 'muted' }, err.hint) : null, detail ? h('div', { class: 'detail' }, detail) : null,
    onRetry ? h('button', { class: 'btn primary', type: 'button', onclick: onRetry }, icon('refresh', 16), 'Try again') : null);
}
export function unavailableState(reason, title = 'Unavailable') {
  return h('div', { class: 'state warn' }, h('div', { class: 'state-ico' }, icon('lock', 26)), h('h3', null, title), h('p', null, reason || 'This cannot be computed from the available data.'));
}
