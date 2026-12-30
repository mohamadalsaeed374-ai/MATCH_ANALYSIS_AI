import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { kindBadge } from '../components/metric.js';
import { KINDS, kindHelp } from '../core/kinds.js';

export default {
  mount(root, { store }) {
    const render = () => {
      const sys = store.state.system, app = sys && sys.app;
      mount(root, pageHead('About', 'Project identity, purpose, privacy and validation status.'),
        h('div', { class: 'grid g-12' },
          panel({ className: 'span-5 about-identity glow' },
            h('div', { class: 'about-brand' }, h('img', { src: '/static/assets/logo.svg', alt: '', width: 84, height: 84 }), h('div', null, h('div', { class: 'about-name' }, 'MATCH ANALYSIS AI'), h('div', { class: 'about-tag' }, 'Football Intelligence'))),
            h('dl', { class: 'kv about-roles' }, h('dt', null, 'Project Owner & Developer'), h('dd', null, 'Mohammed Alsaeed'), h('dt', null, 'Project Supervisor'), h('dd', null, 'Eng. Hasan Hajjar'),
              h('dt', null, 'Version'), h('dd', null, app ? app.version : '—')),
            h('div', { class: 'divider' }),
            h('p', { class: 'identity-official' }, h('span', null, 'MATCH ANALYSIS AI'), h('span', null, 'Developed & Owned by Mohammed Alsaeed'), h('span', null, 'Supervised by Eng. Hasan Hajjar'), h('span', { class: 'copy' }, 'Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.'))),
          panel({ title: 'What this application does', icon: 'target', className: 'span-7' },
            h('p', null, 'MATCH ANALYSIS AI analyses football match video entirely on this computer: it detects and tracks players and the ball, assigns teams from jersey colours, calibrates the pitch from visible markings, and derives heatmaps, passing, possession and movement statistics.'),
            h('p', { class: 'muted' }, 'Detection needs a football-specific YOLO model and its Python dependencies. Where evidence is missing, the application says so instead of guessing.')),
          panel({ title: 'How to read every number', icon: 'shield', className: 'span-7' },
            h('div', { class: 'col' }, KINDS.map((k) => h('div', { class: 'row', style: { alignItems: 'flex-start' } }, kindBadge(k), h('span', { class: 'grow' }, kindHelp(k))))),
            h('p', { class: 'muted small' }, 'Unavailable values are shown as an em dash (—) together with the reason. They are never shown as zero.')),
          panel({ title: 'Privacy', icon: 'lock', className: 'span-5' },
            h('p', null, 'Everything runs locally. The server listens on 127.0.0.1 only, videos are never uploaded anywhere, and the interface loads no external scripts, fonts or images.')),
          panel({ title: 'Validation status', icon: 'alert', className: 'span-12' },
            h('ul', { class: 'bullets' },
              h('li', null, 'The analysis engine and this application are verified with automated tests on SYNTHETIC data only.'),
              h('li', null, 'Real YOLO detection and accuracy on real match footage have NOT been tested.'),
              h('li', null, 'Pitch calibration needs manually marked landmarks; there is no automatic landmark detector.'),
              h('li', null, 'Statistics are per tracked identity: one real player can appear under several IDs. Heatmaps and team shape describe players seen in the broadcast view only.'),
              h('li', null, app ? `Python ${sys.python} · OpenCV ${sys.opencv} · ${sys.platform}` : 'Runtime information unavailable (server not reachable).')))));
    };
    const off = store.on('system', render); render(); return off;
  },
};
