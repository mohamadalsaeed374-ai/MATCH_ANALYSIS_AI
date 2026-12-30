// Stage 3.9 — System Readiness: the pre-run check on one screen. Every status comes from GET /api/prerun (real probes); nothing is simulated here.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, errorState } from '../components/states.js';
import { endpoints } from '../core/api.js';

const SUB = 'Can this computer run a real analysis? Every check below is performed live: nothing is assumed.';
const STATE = {
  READY:             { cls: 'pass', label: 'READY', ico: 'shield' },
  READY_WITH_LIMITS: { cls: 'warn', label: 'READY WITH LIMITS', ico: 'alert' },
  NOT_READY:         { cls: 'fail', label: 'REAL ANALYSIS NOT READY', ico: 'alert' },
};
const ST = { PASS: { cls: 'pass', txt: 'PASS' }, WARNING: { cls: 'warn', txt: 'WARNING' }, FAIL: { cls: 'fail', txt: 'FAIL' } };
const worst = (checks) => (checks.some((c) => c.status === 'FAIL') ? 'FAIL' : checks.some((c) => c.status === 'WARNING') ? 'WARNING' : 'PASS');
const pill = (status) => h('span', { class: `rd-pill ${ST[status].cls}`, dataset: { status } }, ST[status].txt);

function checkRow(c) {
  return h('li', { class: `rd-row ${ST[c.status].cls}`, dataset: { check: c.id, status: c.status } },
    pill(c.status),
    h('div', { class: 'rd-main' }, h('div', { class: 'rd-label' }, c.label), h('div', { class: 'rd-detail' }, c.detail),
      c.fix && c.status !== 'PASS' ? h('div', { class: 'rd-fix' }, h('b', null, 'How to fix: '), c.fix) : null));
}

export default {
  mount(root) {
    let dead = false, rep = null, err = null, busy = null;     // busy: null | 'quick' | 'deep'
    const paint = () => {
      if (dead) return;
      if (!rep && !err) return mount(root, pageHead('System Readiness', SUB), loadingState('Checking this computer…'));
      if (err && !rep) return mount(root, pageHead('System Readiness', SUB), errorState(err, { title: 'The readiness check could not be loaded', onRetry: () => run(false) }));
      const o = rep.overall, s = STATE[o.state] || STATE.NOT_READY, c = rep.counts;
      const actions = [
        h('button', { class: 'btn', type: 'button', id: 'rd-rerun', disabled: !!busy, onclick: () => run(false) }, icon('refresh', 15), busy === 'quick' ? 'Checking…' : 'Run check again'),
        h('button', { class: 'btn', type: 'button', id: 'rd-deep', disabled: !!busy, title: 'Loads the YOLO model and reads its classes (can take several seconds)', onclick: () => run(true) }, icon('target', 15), busy === 'deep' ? 'Loading model…' : 'Deep model check'),
      ];
      mount(root, pageHead('System Readiness', SUB, actions),
        h('section', { class: `rd-hero ${s.cls}`, id: 'rd-hero', dataset: { state: o.state } },
          h('div', { class: 'rd-hero-ico' }, icon(s.ico, 34)),
          h('div', { class: 'rd-hero-text' }, h('div', { class: 'rd-state' }, s.label), h('p', { class: 'rd-summary' }, o.summary),
            h('div', { class: 'rd-counts' }, h('span', { class: 'rd-count pass' }, `${c.PASS} PASS`), h('span', { class: 'rd-count warn' }, `${c.WARNING} WARNING`), h('span', { class: 'rd-count fail' }, `${c.FAIL} FAIL`),
              h('span', { class: 'rd-when' }, `checked ${rep.generated_at}${rep.deep ? ' · deep' : ''}`))),
          h('div', { class: 'rd-features' }, rep.features.map((f) => h('div', { class: `rd-feature ${ST[f.status].cls}`, title: f.reasons.join('\n'), dataset: { feature: f.id, status: f.status } }, pill(f.status), h('span', null, f.label))))),
        h('div', { class: 'grid g-12 rd-grid' },
          rep.groups.map((g) => { const w = worst(g.checks);
            return h('div', { class: g.id === 'readiness' || g.id === 'yolo' ? 'span-6' : 'span-6' },
              panel({ title: g.title, icon: g.id === 'yolo' ? 'target' : g.id === 'video' ? 'video' : g.id === 'gpu_cpu' ? 'activity' : g.id === 'storage' ? 'report' : g.id === 'readiness' ? 'shield' : g.id === 'python' ? 'info' : 'settings',
                actions: pill(w), className: `rd-panel ${ST[w].cls}` }, h('ul', { class: 'rd-list', dataset: { group: g.id } }, g.checks.map(checkRow)))); })),
        panel({ title: 'Log file & recent problems', icon: 'report' },
          h('p', { class: 'muted' }, rep.log_file ? `Errors are written to ${rep.log_file}` : 'No log file is available (the log folder is not writable): errors appear in the console only.'),
          (rep.recent_problems || []).length ? h('ul', { class: 'rd-log' }, rep.recent_problems.map((l) => h('li', null, l))) : h('p', { class: 'muted' }, 'No warnings or errors have been logged yet.')));
    };
    async function run(deep) {
      busy = deep ? 'deep' : 'quick'; err = null; paint();
      try { rep = await endpoints.prerun(deep); } catch (e) { err = e; }
      busy = null; paint();
    }
    run(false);
    return () => { dead = true; };
  },
};
