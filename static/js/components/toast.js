import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
export function toast(text, level = 'info', ms = 5000) {
  const host = document.getElementById('toasts'); if (!host) return;
  const t = h('div', { class: `toast ${level}`, role: level === 'bad' ? 'alert' : 'status' }, icon(level === 'good' ? 'check' : level === 'bad' ? 'alert' : 'info', 18), h('div', null, text));
  host.append(t); setTimeout(() => t.remove(), ms);
}
