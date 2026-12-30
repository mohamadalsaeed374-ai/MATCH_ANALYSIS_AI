// Stage 3.5 — Interactive tactical pitch (top-down). Positions only where calibration allows.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { endpoints } from '../core/api.js';
import { FramesCache } from '../core/frames_cache.js';
import { drawPitchSurface, drawTacticalEntities, visibleTacticalPoints } from '../core/pitch_draw.js';
import { COLORS } from '../core/colors.js';
import { fmtNumber, DASH } from '../core/format.js';

export default {
  mount(root, { store }) {
    let dead = false;
    let cache = null;
    let frame = 0;
    let record = null;
    let selected = null; // { role, id }
    let trail = null;
    let calInfo = null;
    let loading = false;
    let err = null;
    const unsubs = [];
    let canvas = null;

    const paint = () => {
      if (dead) return;
      const s = store.state;
      const metaWrap = s.meta;
      const m = metaWrap && metaWrap.meta;

      if (s.matchLoading) {
        mount(root, pageHead('Tactical Pitch', 'Players and ball on the pitch where calibration allows.'), loadingState('Loading analysis…'));
        return;
      }
      if (!s.matchId || !m) {
        mount(root, pageHead('Tactical Pitch', 'Players and ball on the pitch where calibration allows.'),
          emptyState({
            icon: 'pitch',
            title: 'No analysis loaded',
            text: 'Select an analysis from the top bar. Positions appear only on frames with a usable pitch calibration.',
          }));
        return;
      }
      if (err) {
        mount(root, pageHead('Tactical Pitch', 'Players and ball on the pitch where calibration allows.'),
          errorState(err, { title: 'Could not load tactical data', onRetry: () => reload(s.matchId, m) }));
        return;
      }

      const stats = s.stats || {};
      const pitchM = (stats.calibration && stats.calibration.pitch_m) || [105, 68];
      const L = pitchM[0] || 105, W = pitchM[1] || 68;
      const assumed = stats.calibration && stats.calibration.pitch_dimensions_assumed;
      const last = m.last_frame_index || 0;
      const stride = m.stride || 1;
      const calStatus = record && record.calibration ? record.calibration.status : (calInfo ? 'see log' : '—');
      const showApprox = !s.system || !s.system.settings || s.system.settings.show_approximate_positions !== false;

      const canvasHost = h('div', { class: 'tactical-stage' });
      const people = (record && record.people) || [];
      const list = h('div', { class: 'tactical-list' },
        people.length ? people.map((p) => {
          const on = selected && selected.id === p.id && selected.role === p.role;
          const hasPos = p.pitch_xy && p.status !== 'unavailable';
          return h('button', {
            type: 'button',
            class: `tactical-item${on ? ' selected' : ''}${hasPos ? '' : ' dim'}`,
            disabled: !hasPos,
            onclick: () => selectPerson(p),
          },
            h('span', { class: 'dot', style: { background: colorOf(p) } }),
            h('span', null, `${p.role === 'goalkeeper' ? 'GK' : p.role === 'referee' ? 'REF' : 'P'} #${p.id}`),
            h('span', { class: 'muted' }, p.team && p.team !== 'UNKNOWN' ? p.team.replace('TEAM_', 'T') : ''),
            h('span', { class: 'muted' }, p.status || DASH));
        }) : h('p', { class: 'muted' }, 'No people in this frame record.'));

      mount(root,
        pageHead('Tactical Pitch', 'Players and ball on the pitch where calibration allows. Approximate positions are hollow; unavailable positions are not drawn.'),
        h('div', { class: 'grid g-12' },
          h('div', { class: 'span-8' },
            panel({ title: 'Pitch', icon: 'pitch' },
              h('div', { class: 'row gap tactical-bar' },
                h('button', { class: 'btn sm', type: 'button', onclick: () => setFrame(frame - stride) }, '−' + stride),
                h('label', { class: 'frame-label' }, 'Frame ',
                  h('input', {
                    type: 'number', class: 'frame-input', min: 0, max: last, value: frame,
                    onchange: (e) => setFrame(Number(e.target.value) || 0),
                  }),
                  h('span', { class: 'muted' }, ` / ${last}`)),
                h('button', { class: 'btn sm', type: 'button', onclick: () => setFrame(frame + stride) }, '+' + stride),
                h('input', {
                  type: 'range', class: 'sp-scrub', min: 0, max: last, step: stride, value: frame,
                  oninput: (e) => setFrame(Number(e.target.value) || 0),
                }),
                h('span', { class: `chip ${calStatus === 'calibrated' ? 'good' : calStatus === 'approximate' ? 'warn' : ''}` },
                  h('i', { class: 'dot' }), String(calStatus).toUpperCase())),
              canvasHost,
              h('div', { class: 'tactical-legend row gap' },
                h('span', null, h('i', { class: 'leg filled' }), 'Calibrated'),
                h('span', null, h('i', { class: 'leg hollow' }), 'Approximate'),
                h('span', null, h('i', { class: 'leg ball' }), 'Ball'),
                assumed ? h('span', { class: 'warn-text' }, 'Pitch size is assumed (105×68 m) — distances scale with it.') : null))),
          h('div', { class: 'span-4' },
            panel({ title: 'Visible identities', icon: 'users' }, list),
            panel({ title: 'Frame info', icon: 'info', className: 'mt' },
              h('div', { class: 'kv' },
                h('dt', null, 'Frame'), h('dd', null, String(frame)),
                h('dt', null, 'Time'), h('dd', null, record ? `${fmtNumber(record.t, 3)} s` : DASH),
                h('dt', null, 'Calibration'), h('dd', null, calStatus),
                h('dt', null, 'People drawn'), h('dd', null, String(visibleTacticalPoints(record, showApprox).length)),
                h('dt', null, 'Ball'), h('dd', null, record && record.ball ? `${record.ball.status} / ${record.ball.pitch_status || DASH}` : DASH),
                h('dt', null, 'Scene cut'), h('dd', null, record && record.scene_cut ? 'yes' : 'no')),
              selected ? h('p', { class: 'muted', style: { marginTop: '10px' } },
                `Trail for ${selected.role} #${selected.id}` + (trail ? ` (${trail.length} points)` : ' (loading…)')) : null))));

      requestAnimationFrame(() => {
        if (dead || !canvasHost.isConnected) return;
        canvasHost.replaceChildren();
        canvas = h('canvas', { class: 'tactical-canvas', width: 900, height: Math.round(900 * W / L) });
        canvasHost.append(canvas);
        const ctx = canvas.getContext('2d');
        const pad = 28;
        drawPitchSurface(ctx, L, W, pad);
        drawTacticalEntities(ctx, record, L, W, pad, {
          selectedId: selected ? selected.id : null,
          trail,
          showApproximate: showApprox,
        });
        // click to select nearest player
        canvas.onclick = (ev) => {
          if (!record) return;
          const rect = canvas.getBoundingClientRect();
          const mx = (ev.clientX - rect.left) * (canvas.width / rect.width);
          const my = (ev.clientY - rect.top) * (canvas.height / rect.height);
          let best = null, bestD = 18;
          for (const p of people) {
            if (!p.pitch_xy || p.status === 'unavailable') continue;
            const sx = pad + p.pitch_xy[0] * (canvas.width - 2 * pad) / L;
            const sy = pad + p.pitch_xy[1] * (canvas.height - 2 * pad) / W;
            const d = Math.hypot(sx - mx, sy - my);
            if (d < bestD) { bestD = d; best = p; }
          }
          if (best) selectPerson(best);
        };
      });
    };

    function colorOf(p) {
      if (p.role === 'referee') return COLORS.REFEREE;
      if (p.role === 'goalkeeper') return COLORS.GOALKEEPER;
      return COLORS[p.team] || COLORS.UNKNOWN;
    }

    async function selectPerson(p) {
      selected = { role: p.role, id: p.id };
      trail = null;
      paint();
      try {
        const res = await endpoints.trajectory(store.state.matchId, p.role, p.id);
        trail = res.points || [];
      } catch {
        trail = [];
      }
      paint();
    }

    async function setFrame(f) {
      const s = store.state;
      const m = s.meta && s.meta.meta;
      if (!m || !cache) return;
      const last = m.last_frame_index || 0;
      frame = Math.max(0, Math.min(last, Math.round(f)));
      await cache.ensure(frame);
      const look = cache.lookup(frame);
      record = look.stale ? null : look.record;
      paint();
    }

    async function reload(matchId, m) {
      loading = true; err = null; selected = null; trail = null; record = null;
      paint();
      try {
        cache = new FramesCache(matchId, {
          stride: m.stride || 1,
          lastFrame: m.last_frame_index || 0,
          window: 300,
        });
        frame = 0;
        await cache.ensure(0);
        const look = cache.lookup(0);
        record = look.record;
        try { calInfo = await endpoints.calibration(matchId); } catch { calInfo = null; }
      } catch (e) {
        err = e;
      } finally {
        loading = false;
        paint();
      }
    }

    const onMatch = () => {
      const s = store.state;
      const m = s.meta && s.meta.meta;
      if (s.matchId && m) reload(s.matchId, m);
      else paint();
    };
    unsubs.push(store.on('match', onMatch));
    unsubs.push(store.on('system', paint));
    onMatch();

    return () => {
      dead = true;
      unsubs.forEach((u) => u());
      if (cache) cache.clear();
    };
  },
};
