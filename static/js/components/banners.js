// Global notices: server unreachable, SYNTHETIC test data, real detection unavailable. Shown on every page.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';

const notice = (cls, ic, ...kids) => h('div', { class: `notice ${cls}`, role: cls === 'bad' ? 'alert' : 'status' }, icon(ic, 18), h('div', null, ...kids));

export function renderBanners(slot, { system, systemError, meta }) {
  const out = [];
  if (systemError) out.push(notice('bad', 'alert', h('b', null, 'The local server is not responding. '), systemError.message, systemError.hint ? h('div', { class: 'detail' }, systemError.hint) : null));
  const testDet = system && system.test_detector_active, synth = meta && meta.meta && meta.meta.synthetic;
  if (testDet || synth) out.push(notice('synthetic', 'alert', h('b', null, 'SYNTHETIC TEST DATA'), ' — produced by a test-only detector. This is NOT an analysis of real football footage.'));
  if (system && !system.real_detection_available && !testDet) out.push(notice('warn', 'alert', h('b', null, 'Real detection is not available on this computer. '), system.real_detection_message || '',
    system.detector && system.detector.hint ? h('div', { class: 'detail' }, system.detector.hint) : null));
  if (system && system.settings_warning) out.push(notice('warn', 'alert', system.settings_warning));
  mount(slot, ...out);
}
