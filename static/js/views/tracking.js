// Stage 3.8 — Player Tracking: tracked identities, team assignment and tracking confidence. Statistics are per TRACK identity.
import { h, mount } from '../core/dom.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { metricBlock, kindBadge } from '../components/metric.js';
import { fmtNumber, fmtPercent, DASH } from '../core/format.js';
import { COLORS } from '../core/colors.js';

const SUB = 'Tracked identities, team assignment and tracking confidence.';
export default {
  mount(root, { store }) {
    let dead = false; const unsubs = [];
    const paint = () => {
      if (dead) return; const s = store.state;
      if (s.matchLoading) return mount(root, pageHead('Player Tracking', SUB), loadingState());
      if (!s.matchId) return mount(root, pageHead('Player Tracking', SUB), emptyState({ icon: 'users', title: 'No analysis loaded', text: 'Select an analysis from the top bar.' }));
      if (s.matchError) return mount(root, pageHead('Player Tracking', SUB), errorState(s.matchError, { title: 'Could not load tracking data', onRetry: () => store.selectMatch(s.matchId) }));
      const st = s.stats || {}, tr = st.tracking || {}, players = Object.values(st.players || {});
      const assign = (s.meta && s.meta.teams && s.meta.teams.assignments) || {};
      const uniq = tr.unique_track_identities && tr.unique_track_identities.value || {};
      const conf = tr.identity_confidence && tr.identity_confidence.value || {};
      const ps = tr.point_status_counts && tr.point_status_counts.value || {};
      const rows = players.slice().sort((a, b) => (a.role || '').localeCompare(b.role || '') || (a.track_id ?? 0) - (b.track_id ?? 0)).map((p) => {
        const a = assign[String(p.track_id)]; const team = p.role === 'player' ? (a ? a.label : 'UNKNOWN') : '—';
        const c = p.identity_confidence && p.identity_confidence.value;
        return h('tr', null, h('td', null, `#${p.track_id}`), h('td', null, p.role || DASH),
          h('td', null, team === 'TEAM_1' || team === 'TEAM_2' ? h('span', null, h('i', { class: 'team-dot', style: { background: COLORS[team], display: 'inline-block', width: '10px', height: '10px', borderRadius: '50%', marginRight: '6px' } }), store.teamName(team)) : (team === '—' ? '—' : 'Unknown')),
          h('td', null, a && a.confidence != null ? fmtNumber(a.confidence, 2) : DASH), h('td', null, c ? `${fmtNumber(c.mean, 2)} (min ${fmtNumber(c.min, 2)})` : DASH),
          h('td', null, String(p.observed_frames ?? DASH)), h('td', null, `${p.calibrated_positions ?? 0} / ${p.approximate_positions ?? 0}`));
      });
      mount(root, pageHead('Player Tracking', SUB),
        h('div', { class: 'grid g-12' },
          h('div', { class: 'span-4' }, panel({ title: 'Tracking summary', icon: 'users' },
            h('div', { class: 'metric' }, h('div', { class: 'm-label' }, 'Track identities', kindBadge((tr.unique_track_identities || {}).kind || 'unavailable')),
              h('div', { class: 'm-value' }, String(Object.values(uniq).reduce((a, b) => a + b, 0))),
              h('div', { class: 'm-note' }, `players ${uniq.player ?? 0} · goalkeepers ${uniq.goalkeeper ?? 0} · referees ${uniq.referee ?? 0}`)),
            metricBlock({ label: 'Mean identity confidence', rec: conf.mean_of_track_means != null ? { kind: (tr.identity_confidence || {}).kind, value: conf.mean_of_track_means } : { kind: 'unavailable', value: null, reason: 'no identity confidence recorded' }, format: (v) => fmtNumber(v, 2) }),
            h('p', { class: 'muted' }, `Positions: ${ps.calibrated ?? 0} calibrated · ${ps.approximate ?? 0} approximate · ${ps.unavailable ?? 0} unavailable`),
            h('p', { class: 'muted' }, (tr.unique_track_identities && tr.unique_track_identities.note) || 'One real player may appear under several ids after tracking fragmentation.'))),
          h('div', { class: 'span-8' }, panel({ title: `Identities (${rows.length})`, icon: 'users' },
            rows.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'data-table' },
              h('thead', null, h('tr', null, ['ID', 'Role', 'Team', 'Team conf.', 'Identity conf.', 'Frames seen', 'Cal. / approx. pos.'].map((t) => h('th', null, t)))), h('tbody', null, rows)))
              : h('p', { class: 'muted' }, 'No tracked identities in this analysis.')))));
    };
    unsubs.push(store.on('match', paint)); paint();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
