// Heatmaps view. Grid only when backend says available; never invent coverage or label approximate data as measured.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, unavailableState, errorState } from '../components/states.js';
import { endpoints } from '../core/api.js';

const zoneText = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%`
  : Array.isArray(v) ? v.map((x) => (typeof x === 'number' ? `${(x * 100).toFixed(0)}%` : String(x))).join(' · ') : String(v));

export default {
  mount(root, { store }) {
    let dead = false;
    let scope = 'team';
    let team = 'TEAM_1';
    let role = 'player';
    let trackId = '';
    let startFrame = '';
    let endFrame = '';
    let includeApprox = false;
    let data = null;
    let err = null;
    let loading = false;
    let reqSeq = 0;
    const unsubs = [];

    const playerTracks = () => Object.entries((store.state.stats && store.state.stats.players) || {})
      .map(([key, p]) => ({ key, id: String(p.track_id), label: `${p.role === 'goalkeeper' ? 'Goalkeeper' : p.role === 'referee' ? 'Referee' : 'Player'} #${p.track_id}${p.role === 'player' && p.team && p.team !== 'UNKNOWN' ? ` (${store.teamName(p.team)})` : ''}` }))
      .sort((a, b) => Number(a.id) - Number(b.id));

    function params() {
      const p = { scope, grid: 0 };
      if (scope === 'team') p.team = team;
      if (scope === 'player') { p.role = role; if (trackId !== '') p.id = Number(trackId); }
      if (startFrame !== '' && Number.isFinite(Number(startFrame))) p.start = Math.max(0, Math.round(Number(startFrame)));
      if (endFrame !== '' && Number.isFinite(Number(endFrame))) p.end = Math.max(0, Math.round(Number(endFrame)));
      if (includeApprox) p.approx = 1;
      return p;
    }

    const paint = () => {
      if (dead) return;
      const s = store.state;
      if (s.matchLoading) { mount(root, pageHead('Heatmaps', 'Team, individual and all-player heatmaps with optional time range.'), loadingState()); return; }
      if (!s.matchId) {
        mount(root, pageHead('Heatmaps', 'Heatmaps need calibrated pitch positions.'),
          unavailableState('Select an analysis to view heatmaps. Heatmaps need calibrated positions.'));
        return;
      }

      const tracks = playerTracks();
      if (scope === 'player' && !trackId && tracks.length) trackId = tracks[0].id;
      const m = (s.meta && s.meta.meta) || {};
      const lastFrame = Math.max(0, (m.last_frame_index || 0));

      const controls = h('div', { class: 'hm-controls' },
        h('div', { class: 'row gap', style: { flexWrap: 'wrap' } },
          h('label', null, 'Scope ',
            h('select', { class: 'hm-scope', onchange: (e) => { scope = e.target.value; load(); } },
              h('option', { value: 'team', selected: scope === 'team' }, 'Team'),
              h('option', { value: 'player', selected: scope === 'player' }, 'Individual player / track'),
              h('option', { value: 'all', selected: scope === 'all' }, 'All players'))),
          scope === 'team' ? h('label', null, 'Team ',
            h('select', { onchange: (e) => { team = e.target.value; load(); } },
              h('option', { value: 'TEAM_1', selected: team === 'TEAM_1' }, store.teamName('TEAM_1')),
              h('option', { value: 'TEAM_2', selected: team === 'TEAM_2' }, store.teamName('TEAM_2')))) : null,
          scope === 'player' ? h('label', null, 'Track ',
            h('select', { class: 'hm-track', onchange: (e) => { const found = tracks.find((t) => t.id === e.target.value); trackId = e.target.value; role = found ? (found.label.startsWith('Goalkeeper') ? 'goalkeeper' : found.label.startsWith('Referee') ? 'referee' : 'player') : 'player'; load(); } },
              tracks.map((t) => h('option', { value: t.id, selected: String(t.id) === String(trackId) }, t.label)))) : null,
          h('button', { class: 'btn sm', type: 'button', onclick: load }, icon('refresh', 14), 'Refresh')),
        h('div', { class: 'row gap', style: { flexWrap: 'wrap', marginTop: '10px' } },
          h('label', null, 'Start frame ',
            h('input', { type: 'number', class: 'frame-input hm-start', min: 0, max: lastFrame, placeholder: '0', value: startFrame,
              onchange: (e) => { startFrame = e.target.value; load(); } })),
          h('label', null, 'End frame ',
            h('input', { type: 'number', class: 'frame-input hm-end', min: 0, max: lastFrame, placeholder: String(lastFrame), value: endFrame,
              onchange: (e) => { endFrame = e.target.value; load(); } })),
          h('label', { class: 'row gap' },
            h('input', { type: 'checkbox', class: 'hm-approx', checked: includeApprox,
              onchange: (e) => { includeApprox = e.target.checked; load(); } }),
            'Include approximate positions (labelled low confidence)')));

      let body;
      if (loading) body = loadingState('Loading heatmap…');
      else if (err) body = errorState(err, { title: 'Heatmap request failed', onRetry: load });
      else if (!data) body = loadingState();
      else if (data.available === false) body = unavailableState(data.reason || 'Not enough calibrated samples for a heatmap.');
      else {
        const png = endpoints.heatmapPngUrl(s.matchId, params());
        const zones = data.zones || {};
        const approx = data.quality === 'approximate';
        body = h('div', { class: 'grid g-12' },
          h('div', { class: 'span-8' },
            h('div', { class: 'row gap', style: { marginBottom: '8px' } },
              h('span', { class: `chip ${approx ? 'warn' : 'good'}` }, (data.quality || '').toUpperCase()),
              approx ? h('span', { class: 'warn-text' }, 'Uses approximate calibration positions — not precise measurements.') : null),
            h('img', { class: 'heatmap-img', src: png, alt: 'Heatmap' }),
            h('p', { class: 'muted', style: { marginTop: '8px' } },
              `Samples: ${data.n_samples ?? '—'} · approximate used: ${data.n_approximate_used ?? 0} · approximate included by option: ${data.include_approximate ? 'yes' : 'no'}`),
            h('a', { class: 'btn sm', href: png, download: `heatmap-${s.matchId}-${scope}.png` }, icon('download', 14), 'Download PNG')),
          h('div', { class: 'span-4' },
            h('h4', { class: 'sec-title' }, 'Zone shares'),
            Object.keys(zones).length
              ? h('ul', { class: 'plain' }, Object.entries(zones).filter(([k]) => Array.isArray(zones[k]) || typeof zones[k] === 'number').map(([k, v]) =>
                  h('li', null, h('span', null, k.replace(/_/g, ' ')), h('b', null, zoneText(v)))))
              : h('p', { class: 'muted' }, 'No zone breakdown.'),
            h('ul', { class: 'cal-details' }, (data.notes || []).map((n) => h('li', null, n)))));
      }

      mount(root,
        pageHead('Heatmaps', 'Team, individual and all-player heatmaps built from calibrated positions unless approximate samples are explicitly enabled.'),
        panel({ title: 'Heatmap', icon: 'flame' }, controls, body));
    };

    async function load() {
      const id = store.state.matchId;
      if (!id) return;
      const my = ++reqSeq;
      loading = true; err = null; paint();
      try {
        const next = await endpoints.heatmap(id, params());
        if (dead || my !== reqSeq || id !== store.state.matchId) return;
        data = next;
      } catch (e) {
        if (dead || my !== reqSeq) return;
        err = e; data = null;
      } finally {
        if (!dead && my === reqSeq) { loading = false; paint(); }
      }
    }

    unsubs.push(store.on('match', () => { data = null; err = null; load(); }));
    if (store.state.matchId) load(); else paint();
    return () => { dead = true; reqSeq++; unsubs.forEach((u) => u()); };
  },
};
