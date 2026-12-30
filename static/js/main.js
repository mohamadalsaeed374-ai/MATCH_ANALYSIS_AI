// MATCH ANALYSIS AI - application entry point. Developed & Owned by Mohammed Alsaeed.
import { Store } from './core/store.js';
import { endpoints } from './core/api.js';
import { applyStaticIcons, icon } from './core/icons.js';
import { createRouter } from './core/router.js';
import { h, mount } from './core/dom.js';
import { renderBanners } from './components/banners.js';
import { fmtResolution, fmtDuration, fmtInt, fmtDate, fmtNumber, DASH } from './core/format.js';

const store = new Store(endpoints);
const $ = (id) => document.getElementById(id);
let router = null;
applyStaticIcons();

function setActiveNav(route) {
  document.querySelectorAll('#nav .nav-item').forEach((a) => { const on = a.dataset.route === route.id; a.classList.toggle('active', on); if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
}

let pickerSig = '';
function renderMatchPicker() {
  const s = store.state, sel = $('match-select'), list = s.matches || [];
  const sig = JSON.stringify([s.matches === null, list.map((m) => m.id), s.matchId]);      // 'still loading' and 'loaded, but empty' must differ if (sig === pickerSig) return; pickerSig = sig;
  sel.replaceChildren();
  if (!list.length) { sel.append(h('option', { value: '' }, s.matches === null ? 'Loading analyses…' : 'No analyses yet')); sel.disabled = true; return; }
  sel.disabled = false;
  list.forEach((m) => sel.append(h('option', { value: m.id, selected: m.id === s.matchId }, `${m.display_name} — ${fmtDate(m.created_utc)}${m.synthetic ? '  [SYNTHETIC TEST DATA]' : ''}`)));
}
$('match-select').addEventListener('change', (e) => store.selectMatch(e.target.value));

function chip(label, value, cls = '') { return h('span', { class: `chip ${cls}` }, label ? `${label} ` : '', h('b', null, value)); }
function renderChips() {
  const m = store.state.meta && store.state.meta.meta, box = $('match-chips');
  if (!m) return mount(box, store.state.matchLoading ? chip('', 'Loading…') : null);
  const v = m.video, eff = m.stride > 1 ? ` (analysed every ${m.stride}th frame)` : '';
  mount(box, m.synthetic ? h('span', { class: 'chip synthetic' }, 'SYNTHETIC TEST DATA') : null, chip('Resolution', fmtResolution(v.width, v.height)), chip('Frame rate', v.fps_known ? `${fmtNumber(v.fps_used, 2)} fps${eff}` : `${DASH} (unknown)`),
    chip('Duration', fmtDuration(v.duration_s)), chip('Frames analysed', fmtInt(m.frames_processed)), chip('Tracker', m.tracker_backend), h('span', { class: 'chip good' }, h('i', { class: 'dot' }), 'Analysis complete'));
}

function renderStatus() {
  const s = store.state, sys = s.system, left = $('status-left'), right = $('status-right');
  let sysChip;
  if (s.systemError) sysChip = h('span', { class: 'chip bad' }, h('i', { class: 'dot' }), 'Server unreachable');
  else if (!sys) sysChip = h('span', { class: 'chip' }, h('i', { class: 'dot' }), 'Checking system…');
  else if (sys.analysis_possible) sysChip = h('span', { class: 'chip good' }, h('i', { class: 'dot' }), 'System ready');
  else sysChip = h('span', { class: 'chip warn' }, h('i', { class: 'dot' }), 'Analysis unavailable (real detection not installed)');
  const gpu = sys && sys.detector && sys.detector.gpu, gpuText = !sys ? DASH : gpu.cuda_available ? gpu.device_name : 'none detected (CPU)';
  const job = s.job, proc = job ? `${job.stage} ${job.progress.percent == null ? '' : job.progress.percent + '%'}`.trim() : 'Idle';
  mount(left, sysChip, h('span', { class: 'status-sep' }), h('span', null, icon('gpu', 15), ' GPU: ', h('b', null, gpuText)), h('span', { class: 'status-sep' }), h('span', null, 'Processing: ', h('b', { class: job ? 'busy' : '' }, proc)));
  const id = s.matchId;
  mount(right, id ? h('a', { class: 'btn sm', href: endpoints.exportJsonUrl(id), download: `match-${id}.json` }, icon('download', 15), 'Export JSON') : h('button', { class: 'btn sm', type: 'button', disabled: true, title: 'No analysis loaded' }, icon('download', 15), 'Export JSON'),
    h('button', { class: 'btn sm', type: 'button', onclick: () => router.navigate('reports') }, icon('report', 15), 'Reports'),
    h('button', { class: 'btn sm primary', type: 'button', onclick: () => router.navigate('video') }, icon('video', 15), 'New analysis'));
}

function renderAll() {
  const s = store.state; renderMatchPicker(); renderChips(); renderStatus();
  renderBanners($('banner-slot'), { system: s.system, systemError: s.systemError, meta: s.meta });
}
store.on('*', renderAll);
router = createRouter({ outlet: $('view'), ctx: { store, endpoints, navigate: (id) => router.navigate(id) }, onRoute: setActiveNav });
renderAll();
store.init().catch((e) => console.error(e));
