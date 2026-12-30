// Stage 3.6 — Per-identity statistics. Keys are track identities, not real player names.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { metricBlock, kindBadge } from '../components/metric.js';
import { metricDisplay, fmtNumber, fmtPercent, DASH } from '../core/format.js';
import { COLORS } from '../core/colors.js';

export default {
  mount(root, { store }) {
    let dead = false;
    const unsubs = [];

    const paint = () => {
      if (dead) return;
      const s = store.state;
      if (s.matchLoading) {
        mount(root, pageHead('Player Statistics', 'Distance, speed and involvement per tracked identity.'), loadingState());
        return;
      }
      if (!s.matchId) {
        mount(root, pageHead('Player Statistics', 'Distance, speed and involvement per tracked identity.'),
          emptyState({ icon: 'chart', title: 'No analysis loaded', text: 'Select an analysis from the top bar.' }));
        return;
      }
      if (s.matchError) {
        mount(root, pageHead('Player Statistics', 'Distance, speed and involvement per tracked identity.'),
          errorState(s.matchError, { title: 'Could not load statistics', onRetry: () => store.selectMatch(s.matchId) }));
        return;
      }
      const stats = s.stats;
      if (!stats) {
        mount(root, pageHead('Player Statistics', 'Distance, speed and involvement per tracked identity.'), loadingState());
        return;
      }

      const players = stats.players || {};
      const rows = Object.entries(players)
        .map(([key, p]) => ({ key, ...p }))
        .filter((p) => p.role === 'player' || p.role === 'goalkeeper')
        .sort((a, b) => (b.observed_frames || 0) - (a.observed_frames || 0));

      if (!rows.length) {
        mount(root, pageHead('Player Statistics', 'Distance, speed and involvement per tracked identity.'),
          emptyState({ icon: 'chart', title: 'No player identities', text: 'This analysis has no player/goalkeeper tracks in the statistics dictionary.' }));
        return;
      }

      const cards = rows.map((p) => {
        const dist = metricDisplay(p.distance_m);
        const speed = metricDisplay(p.speed);
        const teamColor = COLORS[p.team] || COLORS.UNKNOWN;
        return h('div', { class: 'player-card panel' },
          h('div', { class: 'player-card-head' },
            h('span', { class: 'dot', style: { background: teamColor } }),
            h('strong', null, `${p.role === 'goalkeeper' ? 'GK' : 'P'} #${p.track_id != null ? p.track_id : p.key}`),
            h('span', { class: 'muted' }, p.team && p.team !== 'UNKNOWN' ? p.team.replace('TEAM_', 'T') : '—')),
          h('div', { class: 'player-metrics' },
            metricBlock({ label: 'Distance', rec: p.distance_m, unit: 'm', format: (v) => fmtNumber(v, 1) }),
            metricBlock({ label: 'Avg speed', rec: p.speed && (p.speed.average || p.speed), unit: 'm/s', format: (v) => fmtNumber(v, 2) }),
            metricBlock({ label: 'Max speed', rec: p.speed && (p.speed.maximum || p.speed.max), unit: 'm/s', format: (v) => fmtNumber(v, 2) }),
            metricBlock({ label: 'Observed', rec: p.observed_seconds || { kind: 'measured', value: p.observed_frames }, unit: p.observed_seconds ? 's' : ' frames', format: (v) => fmtNumber(v, 0) })),
          p.distance_m && p.distance_m.bias_warning
            ? h('p', { class: 'warn-text' }, p.distance_m.bias_warning)
            : null,
          p.identity_note ? h('p', { class: 'muted', style: { fontSize: '12px' } }, p.identity_note) : null);
      });

      mount(root,
        pageHead('Player Statistics', 'Per TRACK identity (not real names or shirt numbers). Unavailable metrics show as an em dash.'),
        h('p', { class: 'muted', style: { marginBottom: '12px' } },
          `${rows.length} identities · distances need calibration · walking-pace distance may be biased upward by tracker jitter`),
        h('div', { class: 'player-grid' }, cards));
    };

    unsubs.push(store.on('match', paint));
    paint();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
