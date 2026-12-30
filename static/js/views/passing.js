// Stage 3.6 — Passing network / pass table. Completion rate is permanently unavailable.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState, unavailableState } from '../components/states.js';
import { metricBlock } from '../components/metric.js';
import { endpoints } from '../core/api.js';
import { fmtNumber, DASH } from '../core/format.js';
import { drawPitchSurface, pitchToCanvas } from '../core/pitch_draw.js';
import { COLORS } from '../core/colors.js';

// Draw one team's passing network on the pitch. Nodes are track identities (one player may be split over several ids).
function networkCanvas(L, W, nets, names) {
  const canvas = h('canvas', { class: 'tactical-canvas', width: 900, height: Math.round(900 * W / L) });
  const ctx = canvas.getContext('2d'); const pad = 24; drawPitchSurface(ctx, L, W, pad);
  const cw = canvas.width, ch = canvas.height; let drawn = 0;
  for (const t of ['TEAM_1', 'TEAM_2']) {
    const net = nets[t] && nets[t].value; if (!net) continue;
    const color = COLORS[t]; const byId = new Map((net.nodes || []).map((n) => [n.id, n]));
    const maxC = Math.max(1, ...(net.edges || []).map((e) => e.count));
    for (const e of net.edges || []) {
      const a = byId.get(e.from), b = byId.get(e.to); if (!a || !b || !a.avg_xy || !b.avg_xy) continue;
      const [x1, y1] = pitchToCanvas(a.avg_xy[0], a.avg_xy[1], L, W, pad, cw, ch), [x2, y2] = pitchToCanvas(b.avg_xy[0], b.avg_xy[1], L, W, pad, cw, ch);
      ctx.strokeStyle = color; ctx.globalAlpha = 0.85; ctx.lineWidth = 2 + 6 * e.count / maxC; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      const ang = Math.atan2(y2 - y1, x2 - x1), mx = (x1 + x2) / 2, my = (y1 + y2) / 2;        // arrow head at the midpoint: direction of the pass
      ctx.globalAlpha = 1; ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(mx + 9 * Math.cos(ang), my + 9 * Math.sin(ang));
      ctx.lineTo(mx - 6 * Math.cos(ang) + 6 * Math.sin(ang), my - 6 * Math.sin(ang) - 6 * Math.cos(ang)); ctx.lineTo(mx - 6 * Math.cos(ang) - 6 * Math.sin(ang), my - 6 * Math.sin(ang) + 6 * Math.cos(ang)); ctx.closePath(); ctx.fill();
      drawn += 1;
    }
    for (const n of net.nodes || []) {
      if (!n.avg_xy) continue; const [x, y] = pitchToCanvas(n.avg_xy[0], n.avg_xy[1], L, W, pad, cw, ch);
      ctx.globalAlpha = 1; ctx.fillStyle = color; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 11, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = '600 11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(`#${n.id}`, x, y);
    }
  }
  ctx.globalAlpha = 1;
  return { canvas, drawn };
}

export default {
  mount(root, { store }) {
    let dead = false;
    let data = null;
    let err = null;
    let loading = false;
    const unsubs = [];

    const paint = () => {
      if (dead) return;
      const s = store.state;
      if (s.matchLoading) {
        mount(root, pageHead('Passing Network', 'Estimated passes from ball travel between controlled touches.'), loadingState());
        return;
      }
      if (!s.matchId) {
        mount(root, pageHead('Passing Network', 'Estimated passes from ball travel between controlled touches.'),
          emptyState({ icon: 'network', title: 'No analysis loaded', text: 'Select an analysis. Passes need a detected ball and calibrated frames.' }));
        return;
      }
      if (loading) {
        mount(root, pageHead('Passing Network', 'Estimated passes from ball travel between controlled touches.'), loadingState('Loading passes…'));
        return;
      }
      if (err) {
        mount(root, pageHead('Passing Network', 'Estimated passes from ball travel between controlled touches.'),
          errorState(err, { title: 'Could not load passes', onRetry: load }));
        return;
      }

      const passes = data && data.passes;
      if (!passes) {
        mount(root, pageHead('Passing Network', 'Estimated passes from ball travel between controlled touches.'),
          unavailableState('Pass data is not available for this analysis.'));
        return;
      }

      const count = passes.count || passes;
      const list = Array.isArray(passes.passes) ? passes.passes : (passes.items || passes.list || []);        // API: passes.passes[]
      const networks = data.networks || {};

      let tableBody;
      if (!list.length) {
        tableBody = h('p', { class: 'muted' }, 'No individual passes were recorded (or the list is empty).');
      } else {
        tableBody = h('div', { class: 'table-wrap' },
          h('table', { class: 'data-table' },
            h('thead', null, h('tr', null,
              h('th', null, 'From'), h('th', null, 'To'), h('th', null, 'Team'),
              h('th', null, 'Length (m)'), h('th', null, 'Conf.'), h('th', null, 'Frames'), h('th', null, 'Flags'))),
            h('tbody', null, list.slice(0, 80).map((p) =>
              h('tr', null,
                h('td', null, p.from_id != null ? `#${p.from_id}` : DASH),
                h('td', null, p.to_id != null ? `#${p.to_id}` : DASH),
                h('td', null, p.team || DASH),
                h('td', null, p.length_m != null ? fmtNumber(p.length_m, 1) : DASH),
                h('td', null, p.confidence != null ? fmtNumber(p.confidence, 2) : DASH),
                h('td', null, `${p.start_frame}–${p.end_frame}`),
                h('td', null, (p.flags || []).join(', ') || '—'))))));
      }

      const net1 = networks.TEAM_1;
      const net2 = networks.TEAM_2;
      const edgesOf = (n) => (n && n.value && Array.isArray(n.value.edges)) ? n.value.edges.length : 0;
      const netNote = (n, t) => !n ? null : (n.kind === 'unavailable'
        ? h('p', { class: 'muted' }, `${store.teamName(t)}: network unavailable — ${n.reason || 'no reason given'}`)
        : h('p', { class: 'muted' }, `${store.teamName(t)} network: ${edgesOf(n)} edge(s) · ${n.basis || ''}`));
      const st = s.stats || {}; const pm = (st.calibration && st.calibration.pitch_m) || [105, 68];
      const net = networkCanvas(pm[0] || 105, pm[1] || 68, networks);

      mount(root,
        pageHead('Passing Network', 'Evidence-based passes only. Pass completion rate is permanently unavailable (failed passes cannot be observed reliably).'),
        h('div', { class: 'grid g-12' },
          h('div', { class: 'span-4' },
            panel({ title: 'Summary', icon: 'network' },
              metricBlock({ label: 'Pass events', rec: count, format: (v) => fmtNumber(v, 0) }),
              metricBlock({ label: 'Pass completion', rec: passes.pass_completion || { kind: 'unavailable', value: null, reason: 'failed passes cannot be observed reliably' } }),
              netNote(net1, 'TEAM_1'), netNote(net2, 'TEAM_2'),
              h('p', { class: 'muted' }, 'Nodes are tracker identities at their average pitch position; arrows show pass direction; line width = number of passes.')),
            ),
          h('div', { class: 'span-8' },
            panel({ title: 'Passing network on the pitch', icon: 'network' },
              net.drawn ? net.canvas : h('p', { class: 'muted' }, 'No passing network can be drawn: no estimated passes with calibrated positions.'))),
          h('div', { class: 'span-12' },
            panel({ title: 'Pass list (first 80)', icon: 'report' }, tableBody))));
    };

    async function load() {
      const id = store.state.matchId;
      if (!id) { paint(); return; }
      loading = true; err = null; paint();
      try { data = await endpoints.passes(id, store.state.attack || ''); }
      catch (e) { err = e; data = null; }
      finally { loading = false; paint(); }
    }

    unsubs.push(store.on('match', load));
    load();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
