// Stage 3.7 — Reports & exports. Links hit real backend download routes only.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { toast } from '../components/toast.js';
import { endpoints } from '../core/api.js';
import { fmtDate } from '../core/format.js';

function downloadLink(href, label, ico = 'download') {
  return h('a', { class: 'btn sm', href, download: true, target: '_blank', rel: 'noopener' }, icon(ico, 14), label);
}

export default {
  mount(root, { store }) {
    let dead = false;
    let requesting = false;
    const unsubs = [];

    const paint = () => {
      if (dead) return;
      const s = store.state;
      if (s.matchLoading) {
        mount(root, pageHead('Reports', 'Download analysis exports. Everything stays on this computer.'), loadingState());
        return;
      }
      if (!s.matchId) {
        mount(root, pageHead('Reports', 'Download analysis exports. Everything stays on this computer.'),
          emptyState({ icon: 'report', title: 'No analysis loaded', text: 'Select an analysis from the top bar to export its results.' }));
        return;
      }
      if (s.matchError) {
        mount(root, pageHead('Reports', 'Download analysis exports. Everything stays on this computer.'),
          errorState(s.matchError, { title: 'Could not load analysis', onRetry: () => store.selectMatch(s.matchId) }));
        return;
      }

      const meta = s.meta && s.meta.meta;
      const hasAnnotated = s.meta && s.meta.has_annotated;
      const id = s.matchId;
      const name = (meta && meta.video && meta.video.display_name) || id;

      mount(root,
        pageHead('Reports', 'Download analysis exports produced by this application. Nothing is uploaded anywhere.'),
        panel({ title: 'Current analysis', icon: 'report' },
          h('div', { class: 'kv' },
            h('dt', null, 'Match'), h('dd', null, name),
            h('dt', null, 'Created'), h('dd', null, meta && meta.created_utc ? fmtDate(meta.created_utc) : '—'),
            h('dt', null, 'Frames analysed'), h('dd', null, String(meta && meta.frames_processed != null ? meta.frames_processed : '—')),
            h('dt', null, 'Synthetic'), h('dd', null, meta && meta.synthetic ? 'yes — test data only' : 'no')),
          meta && meta.synthetic
            ? h('p', { class: 'warn-text', style: { marginTop: '10px' } }, 'This analysis is SYNTHETIC TEST DATA, not real match footage.')
            : null),
        panel({ title: 'Data exports', icon: 'download', className: 'mt' },
          h('p', { class: 'muted' }, 'JSON and CSV files generated from the stored analysis. Open or save them locally.'),
          h('div', { class: 'row gap', style: { flexWrap: 'wrap', marginTop: '12px' } },
            downloadLink(endpoints.exportJsonUrl(id), 'Full JSON'),
            downloadLink(endpoints.exportPlayersUrl(id), 'Players CSV'),
            downloadLink(endpoints.exportPassesUrl(id), 'Passes CSV'),
            downloadLink(endpoints.exportTrajectoriesUrl(id), 'Trajectories CSV'),
            downloadLink(endpoints.reportHtmlUrl(id), 'HTML report', 'report'))),
        panel({ title: 'Annotated video', icon: 'video', className: 'mt' },
          h('p', { class: 'muted' },
            'Renders boxes onto a local copy of the video (OpenCV mp4v). The file is for download only — it is not browser-playable in Chromium.'),
          h('div', { class: 'row gap', style: { marginTop: '12px' } },
            hasAnnotated
              ? downloadLink(endpoints.annotatedUrl(id), 'Download annotated.mp4')
              : h('button', {
                  class: 'btn sm primary', type: 'button', disabled: requesting,
                  onclick: requestAnnotated,
                }, icon('play', 14), requesting ? 'Queuing…' : 'Render annotated video'),
            hasAnnotated
              ? h('span', { class: 'chip good' }, h('i', { class: 'dot' }), 'Ready')
              : h('span', { class: 'muted' }, 'Not rendered yet'))));
    };

    async function requestAnnotated() {
      const id = store.state.matchId;
      if (!id || requesting) return;
      requesting = true; paint();
      try {
        await endpoints.requestAnnotated(id);
        toast('Annotated video job queued — watch progress under Video Analysis', 'good');
        // Refresh match meta after a short delay so has_annotated can update once done
        store.selectMatch(id);
      } catch (e) {
        toast(e.message || 'Could not start annotation', 'bad');
      } finally {
        requesting = false; paint();
      }
    }

    unsubs.push(store.on('match', paint));
    paint();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
