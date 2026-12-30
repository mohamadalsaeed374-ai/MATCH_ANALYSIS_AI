// Overview: KPI row, possession, insights and the structure of the sections that arrive in Stage 3.
// Every number comes from the backend's metric records; unavailable values render as an em dash with the reason (never as 0).
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { metricBlock, kindBadge } from '../components/metric.js';
import { loadingState, skeletonGrid, emptyState, errorState, unavailableState } from '../components/states.js';
import { DASH, fmtPercent, fmtInt, fmtNumber, metricDisplay, topPlayer, isNum } from '../core/format.js';
import { donutChart } from '../core/charts.js';
import { COLORS, teamClass } from '../core/colors.js';
import { ROUTES } from '../core/routes.js';

const kpi = (ic, ...body) => h('div', { class: 'panel kpi-card' }, h('div', { class: 'kpi-ico' }, icon(ic, 22)), h('div', { class: 'kpi-body' }, body));

function possessionKpi(stats, store) {
  const rec = stats.possession.summary.possession_share, d = metricDisplay(rec, (v) => v), share = (t) => (d.available && isNum(rec.value[t]) ? rec.value[t] : null);
  const row = (t) => { const v = share(t); return h('div', { class: 'poss-row', dataset: { team: t } }, h('span', { class: 'poss-name' }, h('i', { class: `team-dot ${teamClass(t)}` }), store.teamName(t)), h('b', { class: 'poss-val' }, v == null ? DASH : fmtPercent(v, 1)),
    h('div', { class: `bar ${teamClass(t)}` }, h('i', { style: { width: v == null ? '0%' : `${(v * 100).toFixed(1)}%` } }))); };
  return kpi('pie', h('div', { class: `metric${d.available ? '' : ' is-unavailable'}`, dataset: { kind: d.kind } }, h('div', { class: 'm-label' }, 'Possession', kindBadge(d.kind, d.reason)), row('TEAM_1'), row('TEAM_2'),
    h('div', { class: 'm-note' }, d.available ? `Share of ASSIGNED time (${fmtPercent(stats.possession.summary.assigned_fraction, 0)} of processed frames)` : `Why: ${d.reason}`)));
}

function kpis(stats, store) {
  const cal = stats.calibration, ids = stats.tracking.unique_track_identities;
  const bestSpeed = topPlayer(stats.players, (p) => (p.speed && p.speed.value ? p.speed.value.max_kmh : null));
  const speedRec = bestSpeed ? { kind: bestSpeed.player.speed.kind, value: bestSpeed.value } : { kind: 'unavailable', value: null, reason: 'needs a calibrated pitch and a known frame rate' };
  return h('div', { class: 'kpi-row' },
    possessionKpi(stats, store),
    kpi('ball', metricBlock({ label: 'Ball detection rate', rec: stats.ball.detection_rate, format: (v) => fmtPercent(v, 1), note: 'Frames with a real ball detection' })),
    kpi('crosshair', metricBlock({ label: 'Pitch calibrated', rec: { kind: 'measured', value: cal.calibrated_fraction }, format: (v) => fmtPercent(v, 0), note: `approximate ${fmtPercent(cal.approximate_fraction, 0)} · uncalibrated ${fmtPercent(cal.uncalibrated_fraction, 0)} of frames` })),
    kpi('users', metricBlock({ label: 'Tracked identities', rec: ids, format: (v) => fmtInt(v.player || 0), note: 'Track IDs, not real players (one player can span several IDs)' })),
    kpi('network', metricBlock({ label: 'Passes detected', rec: stats.passes.count, format: fmtInt, note: stats.passes.count.estimated != null ? `${stats.passes.count.estimated} estimated · ${stats.passes.count.low_confidence} low confidence` : null })),
    kpi('bolt', metricBlock({ label: 'Top measured speed', rec: speedRec, format: (v) => fmtNumber(v, 1), unit: 'km/h', note: bestSpeed ? `Track ID ${bestSpeed.player.track_id} · maximum speed is noise-sensitive` : null })));
}

function possessionPanel(stats, store) {
  const rec = stats.possession.summary.possession_share, d = metricDisplay(rec, (v) => v);
  if (!d.available) return panel({ title: 'Possession analysis', icon: 'pie', className: 'span-4' }, unavailableState(d.reason, 'Possession unavailable'));
  const t = ['TEAM_1', 'TEAM_2'], lead = rec.value.TEAM_1 >= rec.value.TEAM_2 ? 'TEAM_1' : 'TEAM_2';
  return panel({ title: 'Possession analysis', icon: 'pie', className: 'span-4', actions: kindBadge(d.kind, d.reason) },
    h('div', { class: 'poss-panel' }, donutChart({ slices: t.map((k) => ({ value: rec.value[k], color: COLORS[k] })), size: 150, centerText: fmtPercent(rec.value[lead], 0), centerSub: store.teamName(lead), label: 'Possession share' }),
      h('div', { class: 'legend col' }, t.map((k) => h('span', null, h('i', { class: `team-dot ${teamClass(k)}` }), `${store.teamName(k)} `, h('b', null, fmtPercent(rec.value[k], 1)))))),
    d.reason ? h('p', { class: 'muted small' }, d.reason) : null);
}

function insightsPanel(store) {
  const list = store.state.insights || [];
  return panel({ title: 'Key insights', icon: 'bolt', className: 'span-5' },
    list.length ? h('ul', { class: 'insights' }, list.map((i) => h('li', { class: i.kind === 'unavailable' ? 'dim' : '' }, icon(i.kind === 'unavailable' || i.kind === 'info' ? 'info' : 'check', 17), h('span', { class: 'grow' }, i.text), kindBadge(i.kind)))) : emptyState({ title: 'No insights', text: 'The backend produced none for this analysis.' }));
}

function notDetectedPanel(stats) {
  const row = (label, reason) => h('li', null, h('span', { class: 'grow' }, label), h('b', { class: 'dash' }, DASH), kindBadge('unavailable', reason));
  return panel({ title: 'Not detected by this engine', icon: 'lock', className: 'span-3' },
    h('ul', { class: 'plain' }, row('Final score', 'The engine does not detect goals or the scoreboard.'), row('Shots', 'The engine does not detect shots.'), row('Pass accuracy', stats.passes.pass_completion.reason), row('Player names / photos', 'Only anonymous track IDs exist.')),
    h('p', { class: 'muted small' }, 'These are never estimated or filled in.'));
}

// Quick links to the interactive sections (all of them are built; this is navigation, not a placeholder).
function sectionLinks(navigate) {
  const spec = [['video', 'span-4'], ['tactical', 'span-4'], ['heatmaps', 'span-4'], ['passing', 'span-6'], ['players', 'span-6']];
  return spec.map(([id, span]) => { const r = ROUTES.find((x) => x.id === id);
    return panel({ title: r.title, icon: r.icon, className: `section-link ${span}` }, h('div', { class: 'state compact' }, h('p', null, r.sub),
      h('button', { class: 'btn sm primary', type: 'button', onclick: () => navigate(id) }, 'Open section'))); });
}

export default {
  mount(root, { store, navigate }) {
    const head = pageHead('Overview', 'Summary of the loaded analysis, straight from the backend.');
    function render() {
      const s = store.state;
      if (s.matches === null) return mount(root, head, skeletonGrid(6));
      if (!s.matches.length) return mount(root, head, panel({}, s.matchesError ? errorState(s.matchesError, { title: 'Could not load analyses', onRetry: () => store.loadMatches() })
        : emptyState({ icon: 'video', title: 'No analysis yet', text: 'Upload a match video and run an analysis. Every number on this dashboard comes from a real analysis: nothing is shown until one exists.', actions: [h('button', { class: 'btn primary', type: 'button', onclick: () => navigate('video') }, icon('upload', 16), 'Go to Video Analysis')] })));
      if (s.matchLoading) return mount(root, head, skeletonGrid(6));
      if (s.matchError) return mount(root, head, panel({}, errorState(s.matchError, { title: 'Could not load this analysis', onRetry: () => store.selectMatch(s.matchId) })));
      if (!s.stats) return mount(root, head, loadingState('Loading analysis…'));
      const warnings = s.meta.meta.warnings || [];
      mount(root, head, kpis(s.stats, store),
        warnings.length ? h('details', { class: 'notes-details', open: warnings.length < 3 }, h('summary', null, icon('info', 16), ` Analysis notes (${warnings.length})`), h('ul', { class: 'bullets' }, warnings.map((w) => h('li', null, w)))) : null,
        h('div', { class: 'grid g-12', style: { marginTop: '16px' } }, possessionPanel(s.stats, store), insightsPanel(store), notDetectedPanel(s.stats), sectionLinks(navigate)));
    }
    const offs = [store.on('match', render), store.on('matches', render)]; render();
    return () => offs.forEach((o) => o());
  },
};
