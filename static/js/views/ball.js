// Stage 3.8 — Ball Tracking: detection coverage, status timeline, and a caveat about airborne projection.
import { h, mount } from '../core/dom.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { metricBlock } from '../components/metric.js';
import { endpoints } from '../core/api.js';
import { fmtNumber, fmtPercent } from '../core/format.js';

const SUB = 'Ball detection coverage and status over time.';
const STATUS_COLOR = { detected: '#2ecc71', predicted: '#f5a623', lost: '#e5484d', none: '#e5484d' };

function timeline(recs, last, step) {
  const canvas = h('canvas', { class: 'ball-timeline', width: 1200, height: 46 }); const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#0b1424'; ctx.fillRect(0, 0, 1200, 46); const w = Math.max(1, 1200 * step / (last + 1));
  for (const r of recs) { ctx.fillStyle = STATUS_COLOR[r.ball ? r.ball.status : 'none'] || '#666'; ctx.fillRect(1200 * r.f / (last + 1), 0, Math.ceil(w), 46); }
  return canvas;
}
export default {
  mount(root, { store }) {
    let dead = false, recs = null, err = null, loadedFor = null; const unsubs = [];
    const paint = () => {
      if (dead) return; const s = store.state;
      if (s.matchLoading) return mount(root, pageHead('Ball Tracking', SUB), loadingState());
      if (!s.matchId) return mount(root, pageHead('Ball Tracking', SUB), emptyState({ icon: 'ball', title: 'No analysis loaded', text: 'Select an analysis from the top bar.' }));
      if (s.matchError || err) return mount(root, pageHead('Ball Tracking', SUB), errorState(s.matchError || err, { title: 'Could not load ball data', onRetry: load }));
      const b = (s.stats && s.stats.ball) || null; const m = (s.meta && s.meta.meta) || {}; const last = m.last_frame_index || 0, stride = m.stride || 1;
      if (!b) return mount(root, pageHead('Ball Tracking', SUB), emptyState({ icon: 'ball', title: 'No ball statistics', text: 'This analysis has no ball statistics.' }));
      const fr = b.frames || {}; const total = (fr.detected || 0) + (fr.predicted || 0) + (fr.lost || 0);
      const step = Math.max(stride, Math.ceil((last + 1) / 1200));
      mount(root, pageHead('Ball Tracking', SUB),
        h('div', { class: 'grid g-12' },
          h('div', { class: 'span-4' }, panel({ title: 'Coverage', icon: 'ball' },
            metricBlock({ label: 'Detection rate', rec: b.detection_rate, format: (v) => fmtPercent(v, 1), note: b.detection_rate && b.detection_rate.basis }),
            h('p', { class: 'muted' }, `Detected ${fr.detected ?? 0} · predicted ${fr.predicted ?? 0} · lost ${fr.lost ?? 0} (of ${total} frames)`),
            h('p', { class: 'muted' }, b.note || ''))),
          h('div', { class: 'span-8' }, panel({ title: 'Ball status timeline', icon: 'activity' },
            recs ? h('div', null, timeline(recs, last, step),
              h('p', { class: 'muted' }, h('span', { style: { color: STATUS_COLOR.detected } }, '■ detected  '), h('span', { style: { color: STATUS_COLOR.predicted } }, '■ predicted (not an observation)  '), h('span', { style: { color: STATUS_COLOR.lost } }, '■ lost / no ball  '), `· one slice per processed frame, sampled every ${step} frame(s)`))
              : loadingState('Loading timeline…')))));
    };
    async function load() {
      const id = store.state.matchId; if (!id || loadedFor === id) return; loadedFor = id; recs = null; err = null; paint();
      try { const m = (store.state.meta && store.state.meta.meta) || {}; const last = m.last_frame_index || 0, stride = m.stride || 1;
        const res = await endpoints.frames(id, { start: 0, end: last, step: Math.max(stride, Math.ceil((last + 1) / 1200)), limit: 1300 }); if (dead || store.state.matchId !== id) return; recs = res.frames || []; }
      catch (e) { err = e; loadedFor = null; }
      paint();
    }
    unsubs.push(store.on('match', () => { load(); paint(); })); load(); paint();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
