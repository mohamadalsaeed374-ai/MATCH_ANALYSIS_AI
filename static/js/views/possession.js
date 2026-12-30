// Stage 3.6 — Possession view. Shares and timeline; gaps stay gaps.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState, unavailableState } from '../components/states.js';
import { metricBlock } from '../components/metric.js';
import { endpoints } from '../core/api.js';
import { donutChart, stackedBar } from '../core/charts.js';
import { COLORS } from '../core/colors.js';
import { fmtPercent, metricDisplay } from '../core/format.js';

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
        mount(root, pageHead('Possession', 'Estimated possession from ball-control evidence.'), loadingState());
        return;
      }
      if (!s.matchId) {
        mount(root, pageHead('Possession', 'Estimated possession from ball-control evidence.'),
          emptyState({ icon: 'pie', title: 'No analysis loaded', text: 'Select an analysis. Possession needs a detected ball and calibrated frames.' }));
        return;
      }
      if (loading) {
        mount(root, pageHead('Possession', 'Estimated possession from ball-control evidence.'), loadingState('Loading possession…'));
        return;
      }
      if (err) {
        mount(root, pageHead('Possession', 'Estimated possession from ball-control evidence.'),
          errorState(err, { title: 'Could not load possession', onRetry: load }));
        return;
      }

      const poss = (data && data.possession) || (s.stats && s.stats.possession) || null;
      const timeline = (data && data.timeline) || null;
      if (!poss) {
        mount(root, pageHead('Possession', 'Estimated possession from ball-control evidence.'),
          unavailableState('Possession data is not available for this analysis.'));
        return;
      }

      const t1 = poss.TEAM_1 || poss.teams && poss.teams.TEAM_1;
      const t2 = poss.TEAM_2 || poss.teams && poss.teams.TEAM_2;
      // stats shape: possession may be a top-level metric record or nested
      const share1 = (t1 && (t1.share || t1)) || poss.share_team_1;
      const share2 = (t2 && (t2.share || t2)) || poss.share_team_2;

      const d1 = metricDisplay(share1);
      const d2 = metricDisplay(share2);
      const slices = [];
      if (d1.available) slices.push({ value: share1.value, color: COLORS.TEAM_1, label: store.teamName('TEAM_1') });
      if (d2.available) slices.push({ value: share2.value, color: COLORS.TEAM_2, label: store.teamName('TEAM_2') });

      let timelineBody = h('p', { class: 'muted' }, 'No timeline bins.');
      if (timeline && timeline.bins) {
        timelineBody = h('div', { class: 'poss-timeline' },
          timeline.bins.map((b, i) => {
            if (b.shares == null) return h('div', { class: 'poss-bin gap', title: `Bin ${i}: no assigned possession` });
            if (typeof b.shares.TEAM_1 !== 'number' || typeof b.shares.TEAM_2 !== 'number')
              return h('div', { class: 'poss-bin gap', title: `Bin ${i}: share unavailable` });      // never turn "unknown" into 0
            const s1 = b.shares.TEAM_1, s2 = b.shares.TEAM_2;
            return h('div', { class: 'poss-bin', title: `Bin ${i}` },
              stackedBar([
                { frac: s1, color: COLORS.TEAM_1, label: 'T1' },
                { frac: s2, color: COLORS.TEAM_2, label: 'T2' },
              ]));
          }));
      }

      mount(root,
        pageHead('Possession', 'Estimated from evidence that the ball moved with a player. Gaps are not filled with 50/50.'),
        h('div', { class: 'grid g-12' },
          h('div', { class: 'span-5' },
            panel({ title: 'Share', icon: 'pie' },
              slices.length
                ? h('div', { class: 'poss-panel' },
                    donutChart({
                      slices,
                      size: 160,
                      centerText: d1.available ? fmtPercent(share1.value, 0) : '—',
                      centerSub: store.teamName('TEAM_1'),
                      label: 'Possession share',
                    }),
                    h('div', { class: 'legend col' },
                      metricBlock({ label: store.teamName('TEAM_1'), rec: share1, format: (v) => fmtPercent(v, 1) }),
                      metricBlock({ label: store.teamName('TEAM_2'), rec: share2, format: (v) => fmtPercent(v, 1) })))
                : unavailableState((poss.kind === 'unavailable' && poss.reason) || 'Possession share unavailable.'))),
          h('div', { class: 'span-7' },
            panel({ title: 'Over time', icon: 'chart' },
              h('p', { class: 'muted' }, 'Each column is a time bin. Empty columns are honest gaps (no assigned possession).'),
              timelineBody))));
    };

    async function load() {
      const id = store.state.matchId;
      if (!id) { paint(); return; }
      loading = true; err = null; paint();
      try { data = await endpoints.possession(id, 18); }
      catch (e) { err = e; data = null; }
      finally { loading = false; paint(); }
    }

    unsubs.push(store.on('match', load));
    load();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
