// Stage 3.7 — Settings. Only keys accepted by SettingsStore are shown; PUT rejects unknowns.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, errorState } from '../components/states.js';
import { toast } from '../components/toast.js';
import { endpoints } from '../core/api.js';

const BACKENDS = [
  ['auto', 'Auto'],
  ['builtin', 'Built-in tracker'],
  ['ultralytics-botsort', 'Ultralytics BoT-SORT'],
  ['ultralytics-bytetrack', 'Ultralytics ByteTrack'],
];

export default {
  mount(root, { store }) {
    let dead = false;
    let data = null;
    let err = null;
    let loading = true;
    let saving = false;
    let draft = null;
    const unsubs = [];

    const paint = () => {
      if (dead) return;
      if (loading) {
        mount(root, pageHead('Settings', 'Analysis defaults stored on this computer only.'), loadingState('Loading settings…'));
        return;
      }
      if (err && !data) {
        mount(root, pageHead('Settings', 'Analysis defaults stored on this computer only.'),
          errorState(err, { title: 'Could not load settings', onRetry: load }));
        return;
      }
      const d = draft || data || {};

      mount(root,
        pageHead('Settings', 'Defaults applied when you start a new analysis. Stored in data/settings.json on this machine.'),
        panel({ title: 'Detection & tracking', icon: 'settings' },
          field('Device', h('select', {
            value: d.device, onchange: (e) => set('device', e.target.value),
          }, ['auto', 'cuda', 'cpu'].map((v) => h('option', { value: v, selected: d.device === v }, v)))),
          field('Tracker backend', h('select', {
            value: d.tracker_backend, onchange: (e) => set('tracker_backend', e.target.value),
          }, BACKENDS.map(([v, lab]) => h('option', { value: v, selected: d.tracker_backend === v }, lab)))),
          field('Default stride', h('input', {
            type: 'number', min: 1, max: 30, value: d.default_stride,
            class: 'frame-input', style: { width: '80px' },
            onchange: (e) => set('default_stride', Math.max(1, Math.min(30, Number(e.target.value) || 1))),
          })),
          h('p', { class: 'muted' }, 'Stride 1 = every frame. Higher values are faster but reduce temporal resolution.')),
        panel({ title: 'Pitch dimensions', icon: 'pitch', className: 'mt' },
          field('Length (m)', h('input', {
            type: 'number', min: 90, max: 120, step: 0.1, value: d.pitch_length,
            class: 'frame-input', style: { width: '100px' },
            onchange: (e) => set('pitch_length', Number(e.target.value)),
          })),
          field('Width (m)', h('input', {
            type: 'number', min: 45, max: 90, step: 0.1, value: d.pitch_width,
            class: 'frame-input', style: { width: '100px' },
            onchange: (e) => set('pitch_width', Number(e.target.value)),
          })),
          field('Dimensions confirmed', h('input', {
            type: 'checkbox', checked: !!d.pitch_dimensions_confirmed,
            onchange: (e) => set('pitch_dimensions_confirmed', !!e.target.checked),
          })),
          h('p', { class: 'muted' }, 'Leave unconfirmed if you are using the default 105×68 m assumption. Metric distances scale with these values.')),
        panel({ title: 'Display', icon: 'eye', className: 'mt' },
          field('Show approximate positions', h('input', {
            type: 'checkbox', checked: d.show_approximate_positions !== false,
            onchange: (e) => set('show_approximate_positions', !!e.target.checked),
          })),
          h('p', { class: 'muted' }, 'Approximate positions come from a usable but not fully verified calibration.')),
        h('div', { class: 'row gap', style: { marginTop: '16px' } },
          h('button', {
            class: 'btn primary', type: 'button', disabled: saving || !draft,
            onclick: save,
          }, icon('check', 14), saving ? 'Saving…' : 'Save settings'),
          h('button', {
            class: 'btn', type: 'button', disabled: !draft || saving,
            onclick: () => { draft = null; paint(); },
          }, 'Discard')));
    };

    function field(label, control) {
      return h('div', { class: 'settings-row' },
        h('label', { class: 'settings-label' }, label),
        h('div', { class: 'settings-control' }, control));
    }

    function set(key, value) {
      draft = { ...(draft || data), [key]: value };
      paint();
    }

    async function load() {
      loading = true; err = null; paint();
      try {
        data = await endpoints.getSettings();
        draft = null;
      } catch (e) {
        err = e;
      } finally {
        loading = false; paint();
      }
    }

    async function save() {
      if (!draft || saving) return;
      saving = true; paint();
      try {
        data = await endpoints.putSettings(draft);
        draft = null;
        toast('Settings saved', 'good');
        // Refresh system so detector status reflects any relevant change
        if (store.loadSystem) store.loadSystem();
      } catch (e) {
        toast(e.message || 'Could not save settings', 'bad');
      } finally {
        saving = false; paint();
      }
    }

    load();
    return () => { dead = true; unsubs.forEach((u) => u()); };
  },
};
