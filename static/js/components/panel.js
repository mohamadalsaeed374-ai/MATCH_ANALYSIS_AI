import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
export function panel({ title, icon: ic, actions, className = '', flush = false } = {}, ...body) {
  return h('section', { class: `panel ${className}`.trim() },
    title ? h('div', { class: 'panel-head' }, h('h2', { class: 'panel-title' }, ic ? icon(ic, 18) : null, title), actions ? h('div', { class: 'panel-actions' }, actions) : null) : null,
    h('div', { class: `panel-body${flush ? ' flush' : ''}` }, body));
}
export function pageHead(title, sub, actions) {
  return h('div', { class: 'page-head' }, h('div', null, h('h1', { class: 'page-title' }, title), sub ? h('p', { class: 'page-sub' }, sub) : null), actions ? h('div', { class: 'row' }, actions) : null);
}
