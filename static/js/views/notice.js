// Honest placeholder for sections whose full functionality is built in a later stage. Nothing here is simulated.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';

export default {
  mount(root, { route }) {
    mount(root, pageHead(route.title, route.sub),
      panel({ className: 'stage-notice' },
        h('div', { class: 'state warn' }, h('div', { class: 'state-ico' }, icon('hourglass', 26)), h('h3', null, `${route.title} is built in Stage ${route.stage}`),
          h('p', null, 'This section is not functional in the current build. Nothing on this page is simulated, and no data is shown until the section is implemented against the backend.')),
        h('div', { class: 'grid g-12', style: { marginTop: '8px' } },
          h('div', { class: 'span-6' }, h('h4', { class: 'sec-title' }, 'What it will show'), h('ul', { class: 'bullets' }, (route.will || []).map((t) => h('li', null, t)))),
          h('div', { class: 'span-6' }, h('h4', { class: 'sec-title' }, 'Backend endpoints it will use (already verified)'), h('ul', { class: 'bullets mono' }, (route.endpoints || []).map((t) => h('li', null, t)))))));
  },
};
