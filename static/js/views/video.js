// Video Analysis: upload, background jobs, persistent manual pitch calibration and a persistent synced player.
// Lifecycle invariant: store/job polling NEVER replaces ancestors of <video> or reloads the calibration image.
import { h, mount } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { panel, pageHead } from '../components/panel.js';
import { loadingState, emptyState, errorState } from '../components/states.js';
import { toast } from '../components/toast.js';
import { mountSyncedPlayer } from '../components/synced_player.js';
import { endpoints } from '../core/api.js';
import { playerMountKey, ratioToVideoPoint, snapProcessedFrame, processedMaxFrame } from '../core/video_utils.js';
import { fmtBytes, fmtDuration, fmtResolution, fmtNumber, DASH } from '../core/format.js';

const ALLOWED = new Set(['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']);
const MAX_HINT = '8 GB';
const ACTIVE = (st) => st === 'queued' || st === 'running' || st === 'paused' || st === 'cancelling';

function extOf(name) { const i = (name || '').lastIndexOf('.'); return i >= 0 ? name.slice(i).toLowerCase() : ''; }
function jobStateClass(state) {
  if (state === 'complete') return 'good';
  if (state === 'failed' || state === 'cancelled') return 'bad';
  if (state === 'paused' || state === 'cancelling') return 'warn';
  if (state === 'running' || state === 'queued') return 'busy';
  return '';
}
function progressBar(pct, label) {
  const p = Math.max(0, Math.min(100, pct == null ? 0 : pct));
  return h('div', { class: 'progress-wrap', role: 'progressbar', 'aria-valuenow': String(Math.round(p)), 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-label': label || 'Progress' },
    h('div', { class: 'progress' }, h('i', { style: { width: `${p}%` } })),
    h('span', { class: 'progress-label' }, `${Math.round(p)}%`));
}
function statusChip(status) {
  const cls = status === 'calibrated' ? 'good' : status === 'approximate' ? 'warn' : 'bad';
  return h('span', { class: `chip ${cls}` }, h('i', { class: 'dot' }), (status || 'uncalibrated').toUpperCase());
}
const cloneLandmarks = (lms) => lms.map((l) => ({ name: l.name, x: l.x, y: l.y, confidence: l.confidence == null ? 1.0 : l.confidence }));

export default {
  mount(root, { store, navigate }) {
    let dead = false;
    let abortUpload = null;
    let playerCleanup = null;
    let activePlayerKey = null;
    let activePlayerMatchId = null;
    let playbackInfoSig = '';
    const unsubs = [];

    // ---- persistent DOM shell: these containers and their ancestors are never replaced during polling ----
    const mainHost = h('div');
    const playbackInfo = h('div');
    const playbackHost = h('div', { class: 'playback-host' });
    const playbackEmpty = h('div');
    const playbackPanel = h('section', { class: 'panel mt' },
      h('div', { class: 'panel-head' }, h('h2', { class: 'panel-title' }, icon('eye', 18), 'Playback + overlay')),
      h('div', { class: 'panel-body' }, playbackInfo, playbackHost, playbackEmpty));

    const cal = {
      videoId: null, videoMeta: null, frameIndex: 0, stride: 1,
      pitchLength: 105.0, pitchWidth: 68.0, pitchDimensionsConfirmed: false,
      confirmChoice: null,        // explicit "Size confirmed" tick/untick: { length, width, value }
      frameUrl: null, frameNatural: null, catalogue: null, cataloguePitch: '',
      selectedName: null,
      placed: [],                 // ALWAYS original-video pixel coordinates
      drafts: new Map(),          // unsaved per-frame drafts kept while browsing frames inside this view
      checking: false, saving: false, loadingProfile: false,
      result: null, error: null, saveError: null,
      anchors: [], checks: [], updatedUtc: null, loadWarning: null,
      profileFailed: false,       // saved calibration could not be read: saving is blocked so it cannot be overwritten
    };
    let calOpenSeq = 0, calCheckSeq = 0;
    let calCanvasReady = false;

    const calEmpty = h('div');
    const calNoticeHost = h('div');
    const calFrameBarHost = h('div');
    const calCanvasHost = h('div', { class: 'cal-canvas-host' });
    const catalogueHost = h('div');
    const placedHost = h('div');
    const resultHost = h('div');
    const anchorsHost = h('div');
    const savedTitle = h('h4', { class: 'sec-title', style: { marginTop: '14px' } }, 'Saved calibration');
    const calLayout = h('div', { class: 'grid g-12 cal-layout' },
      h('div', { class: 'span-8' }, calCanvasHost),
      h('div', { class: 'span-4' },
        h('h4', { class: 'sec-title' }, 'Landmark catalogue'), catalogueHost,
        h('h4', { class: 'sec-title', style: { marginTop: '14px' } }, 'Placed on this frame'), placedHost,
        resultHost, savedTitle, anchorsHost));
    const calContent = h('div', {}, calNoticeHost, calFrameBarHost, calLayout);
    const calPanelBody = h('div', { class: 'panel-body' }, calEmpty, calContent);
    const calPanelOuter = h('section', { class: 'panel mt cal-panel' },
      h('div', { class: 'panel-head' }, h('h2', { class: 'panel-title' }, icon('crosshair', 18), 'Pitch calibration')),
      calPanelBody);

    mount(root, pageHead('Video Analysis', 'Upload a local match video, calibrate pitch landmarks, start analysis, and watch tracking overlays. Everything stays on this computer.'), mainHost, playbackPanel, calPanelOuter);

    // Canvas and image are created ONCE and only resized/redrawn; changing points never reloads the JPEG.
    const calStage = h('div', { class: 'cal-stage' });
    const calImg = h('img', { class: 'cal-frame', alt: 'Calibration frame', draggable: 'false' });
    const calCanvas = h('canvas', { class: 'cal-overlay' });
    const calCanvasMsg = h('div', { class: 'state' });
    calStage.append(calImg, calCanvas);
    calCanvasHost.append(calStage, calCanvasMsg);

    function videoDims() {
      const v = cal.videoMeta || {};
      return { w: Number(v.width) || (cal.frameNatural && cal.frameNatural.w) || 1280,
               h: Number(v.height) || (cal.frameNatural && cal.frameNatural.h) || 720 };
    }
    function maxVideoFrame() { return Math.max(0, ((cal.videoMeta && cal.videoMeta.frame_count) || 1) - 1); }

    function sizeCalCanvas() {
      const dims = videoDims();
      const natW = (cal.frameNatural && cal.frameNatural.w) || dims.w;
      const natH = (cal.frameNatural && cal.frameNatural.h) || dims.h;
      const avail = Math.max(200, (calCanvasHost.clientWidth || natW) - 6);
      const dw = Math.max(1, Math.round(Math.min(natW, avail)));
      const dh = Math.max(1, Math.round(dw * natH / natW));
      calImg.width = dw; calImg.height = dh; calImg.style.width = `${dw}px`; calImg.style.height = `${dh}px`;
      calCanvas.width = dw; calCanvas.height = dh; calCanvas.style.width = `${dw}px`; calCanvas.style.height = `${dh}px`;
      drawCalOverlay();
    }

    function drawCalOverlay() {
      if (dead) return;
      const dims = videoDims();
      const ctx = calCanvas.getContext('2d');
      ctx.clearRect(0, 0, calCanvas.width, calCanvas.height);
      if (!calImg.complete || !calImg.naturalWidth) return;
      const sx = calCanvas.width / dims.w, sy = calCanvas.height / dims.h;

      const lines = (cal.result && cal.result.pitch_lines) || [];
      ctx.strokeStyle = 'rgba(0, 220, 180, 0.85)';
      ctx.lineWidth = 1.5;
      for (const poly of lines) {
        if (!poly || poly.length < 2) continue;
        ctx.beginPath(); ctx.moveTo(poly[0][0] * sx, poly[0][1] * sy);
        for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0] * sx, poly[i][1] * sy);
        ctx.stroke();
      }

      const reproj = (cal.result && cal.result.reprojection) || [];
      for (const r of reproj) {
        ctx.beginPath(); ctx.strokeStyle = r.outlier ? 'rgba(239,68,68,0.9)' : 'rgba(47,123,255,0.9)'; ctx.lineWidth = 1.5;
        const fx = r.fitted[0] * sx, fy = r.fitted[1] * sy;
        ctx.arc(fx, fy, 7, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(r.clicked[0] * sx, r.clicked[1] * sy); ctx.lineTo(fx, fy); ctx.stroke();
      }

      for (const p of cal.placed) {
        const x = p.x * sx, y = p.y * sy;
        ctx.beginPath(); ctx.fillStyle = 'rgba(255, 210, 40, 0.95)'; ctx.strokeStyle = 'rgba(0,0,0,0.7)'; ctx.lineWidth = 2;
        ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.font = '600 11px system-ui, sans-serif';
        ctx.fillStyle = '#fff'; ctx.strokeStyle = 'rgba(0,0,0,0.7)'; ctx.lineWidth = 3;
        ctx.strokeText(p.name, x + 9, y - 9); ctx.fillText(p.name, x + 9, y - 9);
      }
    }

    calImg.addEventListener('load', () => {
      if (dead || !cal.videoId) return;
      cal.frameNatural = { w: calImg.naturalWidth, h: calImg.naturalHeight };
      sizeCalCanvas();
      paintCalRight();
      // setFrame/openCalibration call runCheck before the new JPEG has loaded, so that call exits early: run it now.
      if (cal.placed.length >= 4 && !cal.checking && !cal.result && !cal.error) runCheck(true);
    });
    calImg.addEventListener('error', () => {
      if (dead) return;
      calCanvasMsg.style.display = '';
      mount(calCanvasMsg, h('p', { class: 'error-text' }, 'Could not load this frame.'));
    });
    calCanvas.addEventListener('click', (ev) => {
      if (cal.loadingProfile) { toast('Saved calibration is still loading; try again in a moment.', 'info'); return; }
      if (!cal.videoId || !cal.frameNatural || !calImg.complete) { toast('Frame is still loading.', 'info'); return; }
      if (!cal.selectedName) { toast('Select a landmark name first, then click its position on the frame.', 'info'); return; }
      const rect = calCanvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dims = videoDims();
      const pt = ratioToVideoPoint((ev.clientX - rect.left) / rect.width, (ev.clientY - rect.top) / rect.height, dims.w, dims.h);
      placeLandmark(cal.selectedName, pt.x, pt.y);
    });

    const calRo = new ResizeObserver(() => {
      if (!dead && cal.videoId && calImg.complete && calImg.naturalWidth) sizeCalCanvas();
    });
    calRo.observe(calCanvasHost);

    function paintCalCanvasVisibility() {
      const show = !!(cal.videoId && cal.frameUrl);
      calStage.style.display = show ? 'inline-block' : 'none';
      calCanvasMsg.style.display = show ? 'none' : '';
      if (!show) mount(calCanvasMsg, h('p', { class: 'muted' }, 'Loading frame…'));
      if (show && calImg.getAttribute('src') !== cal.frameUrl) calImg.setAttribute('src', cal.frameUrl);
    }

    function paintMain() {
      if (dead) return;
      const s = store.state;
      const sys = s.system;
      const analysisOk = sys && sys.analysis_possible;
      const modelMissing = sys && !sys.analysis_possible;

      const up = s.upload;
      let uploadBody;
      if (up && up.phase === 'uploading') {
        uploadBody = h('div', { class: 'upload-active' },
          h('div', { class: 'row gap' }, icon('upload', 20), h('strong', null, up.name || 'Uploading…')),
          progressBar(up.percent, 'Upload progress'),
          h('p', { class: 'muted' }, `${fmtBytes(up.loaded)} of ${fmtBytes(up.total)}`),
          h('button', { class: 'btn sm', type: 'button', onclick: () => { if (abortUpload) abortUpload.abort(); } }, 'Cancel upload'));
      } else if (up && up.phase === 'done' && up.video) {
        uploadBody = h('div', { class: 'upload-done good-soft' },
          h('div', { class: 'state-ico' }, icon('check', 22)),
          h('div', null, h('h3', null, 'Upload complete'),
            h('p', null, `${up.video.display_name} · ${fmtResolution(up.video.width, up.video.height)} · ${fmtDuration(up.video.duration_s)} · ${fmtBytes(up.video.size_bytes)}`),
            up.video.browser_playable_hint === false ? h('p', { class: 'warn-text' }, 'This codec may not play in the browser. Analysis still works; a still-frame fallback will be used.') : null),
          h('button', { class: 'btn sm', type: 'button', onclick: () => store.clearUpload() }, 'Dismiss'));
      } else if (up && up.phase === 'error') {
        uploadBody = errorState(up.error, { title: 'Upload failed', onRetry: () => store.clearUpload() });
      } else {
        const fileInput = h('input', {
          type: 'file', accept: [...ALLOWED].join(','), class: 'sr-only', 'aria-hidden': 'true',
          onchange: (e) => { const f = e.target.files && e.target.files[0]; e.target.value = ''; if (f) startUpload(f); },
        });
        uploadBody = h('div', {},
          h('div', {
            class: 'dropzone', tabindex: '0', role: 'button', 'aria-label': 'Upload a video file',
            ondragover: (e) => { e.preventDefault(); e.currentTarget.classList.add('drag'); },
            ondragleave: (e) => e.currentTarget.classList.remove('drag'),
            ondrop: (e) => { e.preventDefault(); e.currentTarget.classList.remove('drag'); const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) startUpload(f); },
            onclick: () => fileInput.click(),
            onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } },
          },
            h('div', { class: 'state-ico' }, icon('upload', 28)),
            h('h3', null, 'Drop a match video here'),
            h('p', null, `or click to choose a file · ${[...ALLOWED].join(', ')} · max ${MAX_HINT}`),
            h('p', { class: 'muted' }, 'Everything stays on this computer. Nothing is uploaded to the internet.')),
          fileInput);
      }

      const job = s.job;
      let jobCard;
      if (job) {
        const p = job.progress || {};
        const controls = [];
        if (job.state === 'running' || job.state === 'queued') {
          controls.push(h('button', { class: 'btn sm', type: 'button', onclick: () => act(() => store.pauseJob(job.id), 'Paused') }, icon('pause', 14), 'Pause'));
          controls.push(h('button', { class: 'btn sm', type: 'button', onclick: () => act(() => store.cancelJob(job.id), 'Cancelling…') }, icon('x', 14), 'Cancel'));
        } else if (job.state === 'paused') {
          controls.push(h('button', { class: 'btn sm primary', type: 'button', onclick: () => act(() => store.resumeJob(job.id), 'Resumed') }, icon('play', 14), 'Resume'));
          controls.push(h('button', { class: 'btn sm', type: 'button', onclick: () => act(() => store.cancelJob(job.id), 'Cancelling…') }, icon('x', 14), 'Cancel'));
        } else if (job.state === 'cancelling') controls.push(h('span', { class: 'muted' }, 'Cancelling…'));
        jobCard = panel({ title: job.kind === 'annotation' ? 'Rendering annotated video' : 'Analysis in progress', icon: 'activity', className: 'job-card' },
          h('div', { class: 'job-head' }, h('span', { class: `chip ${jobStateClass(job.state)}` }, h('i', { class: 'dot' }), job.state), h('span', { class: 'muted' }, job.stage || '')),
          p.percent != null ? progressBar(p.percent, 'Analysis progress') : h('div', { class: 'progress-wrap' }, h('div', { class: 'progress running' }, h('i', { style: { width: '35%' } }))),
          h('div', { class: 'job-meta' },
            h('span', null, 'Frames: ', h('b', null, `${fmtNumber(p.frames_done, 0)}${p.frames_total != null ? ' / ' + fmtNumber(p.frames_total, 0) : ''}`)),
            p.processing_fps != null ? h('span', null, 'Speed: ', h('b', null, `${fmtNumber(p.processing_fps, 1)} fps`)) : null,
            p.eta_s != null ? h('span', null, 'ETA: ', h('b', null, fmtDuration(p.eta_s))) : null,
            p.elapsed_s != null ? h('span', null, 'Elapsed: ', h('b', null, fmtDuration(p.elapsed_s))) : null),
          controls.length ? h('div', { class: 'row gap', style: { marginTop: '10px' } }, controls) : null,
          job.error ? h('p', { class: 'error-text' }, job.error.message, job.error.hint ? h('span', { class: 'muted' }, ' — ', job.error.hint) : null) : null);
      } else {
        jobCard = panel({ title: 'No active job', icon: 'activity', className: 'job-card idle' },
          h('p', { class: 'muted' }, 'Upload a video, optionally calibrate landmarks, then start an analysis. Only one heavy job runs at a time.'));
      }

      let videosBody;
      if (s.videos === null) videosBody = loadingState('Loading videos…');
      else if (s.videosError) videosBody = errorState(s.videosError, { title: 'Could not load videos', onRetry: () => store.loadVideos() });
      else if (!s.videos.length) videosBody = emptyState({ icon: 'video', title: 'No videos yet', text: 'Upload a match recording to begin.' });
      else {
        videosBody = h('div', { class: 'video-list' }, s.videos.map((v) => {
          const busy = job && job.video_id === v.id && ACTIVE(job.state);
          const calOn = cal.videoId === v.id;
          return h('div', { class: `video-row${calOn ? ' selected' : ''}` },
            h('div', { class: 'video-info' },
              h('div', { class: 'video-name' }, v.display_name),
              h('div', { class: 'video-meta muted' }, fmtResolution(v.width, v.height), ' · ', v.fps_known ? `${fmtNumber(v.fps, 2)} fps` : 'fps unknown', ' · ',
                fmtDuration(v.duration_s), ' · ', fmtBytes(v.size_bytes),
                v.browser_playable_hint === false ? h('span', { class: 'chip warn', style: { marginLeft: '8px' } }, 'limited playback') : null)),
            h('div', { class: 'video-actions row gap' },
              h('button', { class: `btn sm${calOn ? ' primary' : ''}`, type: 'button', title: 'Open calibration tool on this video', onclick: () => openCalibration(v) },
                icon('crosshair', 14), calOn ? 'Calibrating' : 'Calibrate'),
              h('button', { class: 'btn sm primary', type: 'button', disabled: !analysisOk || busy || !!(job && ACTIVE(job.state)),
                title: !analysisOk ? 'Real detection is not available' : (job && ACTIVE(job.state) ? 'A job is already running' : 'Start analysis (uses this video\'s saved calibration)'),
                onclick: () => startAnalysis(v) }, icon('play', 14), 'Analyse'),
              h('button', { class: 'btn sm', type: 'button', disabled: busy, title: busy ? 'This video is being processed' : 'Delete video', onclick: () => deleteVideo(v) },
                icon('trash', 14), 'Delete')));
        }));
      }

      const modelBanner = modelMissing
        ? h('div', { class: 'banner warn', role: 'status' }, h('div', { class: 'banner-ico' }, icon('alert', 18)),
            h('div', null, h('strong', null, 'Real detection is unavailable'), h('p', null, (sys.detector && sys.detector.reason) || 'A football YOLO model and the required packages are not installed.'),
              sys.detector && sys.detector.hint ? h('p', { class: 'muted' }, sys.detector.hint) : null,
              h('p', { class: 'muted' }, 'Manual pitch calibration still works without the detection model; saved anchors are used whenever real analysis runs.')))
        : null;

      const recent = (s.jobs || []).filter((j) => !ACTIVE(j.state)).slice(0, 6);
      const recentBody = !recent.length ? h('p', { class: 'muted' }, 'No finished jobs yet.')
        : h('div', { class: 'job-history' }, recent.map((j) => h('div', { class: 'job-hist-row' },
            h('span', { class: `chip ${jobStateClass(j.state)}` }, j.state), h('span', null, j.kind),
            j.match_id ? h('button', { class: 'btn sm link', type: 'button', onclick: () => { store.selectMatch(j.match_id); navigate('overview'); } }, 'Open analysis') : null,
            j.error ? h('span', { class: 'error-text' }, j.error.message) : null)));

      mount(mainHost, modelBanner,
        h('div', { class: 'grid g-12 video-grid' },
          h('div', { class: 'span-7' }, panel({ title: 'Upload', icon: 'upload' }, uploadBody), panel({ title: 'Uploaded videos', icon: 'video', className: 'mt' }, videosBody)),
          h('div', { class: 'span-5' }, jobCard, panel({ title: 'Recent jobs', icon: 'clock', className: 'mt' }, recentBody))));
    }

    function syncPlayer() {
      const s = store.state;
      const m = s.meta && s.meta.meta;
      if (!m || !m.video_id) {
        // Same-match metadata refresh (e.g. changing attack direction) is transient: keep the playing element alive.
        if (s.matchLoading && activePlayerMatchId && s.matchId === activePlayerMatchId) {
          playbackHost.style.display = '';
          playbackEmpty.replaceChildren(h('p', { class: 'muted', style: { marginTop: '8px' } }, 'Refreshing analysis statistics…'));
          return;
        }
        if (playerCleanup) { try { playerCleanup(); } catch { /* ignore */ } playerCleanup = null; }
        activePlayerKey = null; activePlayerMatchId = null;
        playbackHost.style.display = 'none';
        playbackInfo.replaceChildren();
        playbackEmpty.replaceChildren(emptyState({
          icon: 'eye', title: 'No analysis loaded for playback',
          text: 'Run an analysis, then select it in the top bar. The original video plays with tracking boxes synchronised to each frame.',
        }));
        return;
      }

      const vmeta = (s.videos || []).find((v) => v.id === m.video_id) || null;
      const key = playerMountKey({ matchId: s.matchId, meta: m, videoMeta: vmeta });
      if (key !== activePlayerKey) {
        if (playerCleanup) { try { playerCleanup(); } catch { /* ignore */ } }
        activePlayerKey = key; activePlayerMatchId = s.matchId;
        playbackHost.style.display = '';
        const sysSettings = (s.system && s.system.settings) || {};
        playerCleanup = mountSyncedPlayer(playbackHost, {
          matchId: s.matchId, videoId: m.video_id, meta: m, videoMeta: vmeta,
          showApproximate: sysSettings.show_approximate_positions !== false,
        });
      }
      playbackHost.style.display = '';
      const infoSig = JSON.stringify([m.video_id, m.video && m.video.display_name, m.stride, m.frames_processed, m.synthetic]);
      if (infoSig !== playbackInfoSig) {
        playbackInfoSig = infoSig;
        mount(playbackInfo, h('p', { class: 'muted', style: { marginBottom: '10px' } },
          m.synthetic ? 'SYNTHETIC TEST DATA — ' : '',
          `${(m.video && m.video.display_name) || 'video'} · stride ${m.stride} · ${m.frames_processed} frames analysed`));
      }
      playbackEmpty.replaceChildren();
    }

    function paintCalibration() {
      if (dead) return;
      calPanelOuter.dataset.loading = cal.loadingProfile ? 'true' : 'false';
      calEmpty.style.display = cal.videoId ? 'none' : '';
      calContent.style.display = cal.videoId ? '' : 'none';
      if (!cal.videoId) {
        mount(calEmpty, emptyState({
          icon: 'crosshair', title: 'No video selected for calibration',
          text: 'Click Calibrate on a video above. Mark at least 4 well-spread pitch landmarks (6+ is better), then check the fit before analysing. Saved calibrations persist on this computer.',
        }));
        return;
      }

      const notices = [];
      if (cal.loadingProfile) notices.push(loadingState('Loading saved calibration for this video…'));
      if (cal.loadWarning) notices.push(h('div', { class: 'banner warn', role: 'status' }, h('p', null, cal.loadWarning)));
      if (cal.anchors.length) {
        notices.push(h('p', { class: 'muted saved-calibration-label' },
          `Saved calibration on this video: ${cal.anchors.length} anchor${cal.anchors.length === 1 ? '' : 's'} · stored in original video pixels (${videoDims().w}×${videoDims().h})` +
          (cal.updatedUtc ? ` · updated ${cal.updatedUtc}` : '')));
      } else if (!cal.profileFailed) {
        notices.push(h('p', { class: 'muted saved-calibration-label' }, 'No saved calibration for this video yet. Saving stores it on this computer and reuses it in future analyses.'));
      }
      notices.push(h('p', { class: 'muted small' },
        'L_ and R_ names belong to fixed pitch ends: keep them consistent, then inspect the green projected pitch lines over the white lines in the image. Click coordinates are converted from preview size to original video pixels.'));
      mount(calNoticeHost, notices);

      paintCalCanvasVisibility();
      paintCalRight();
    }

    function paintCalFrameBar() {
      if (!cal.videoId) return;
      const topMax = processedMaxFrame(maxVideoFrame(), cal.stride);
      mount(calFrameBarHost, h('div', { class: 'cal-frame-bar row gap' },
        h('button', { class: 'btn sm', type: 'button', disabled: cal.frameIndex <= 0, title: 'Previous analysed frame', onclick: () => setFrame(cal.frameIndex - cal.stride) }, '◀ Prev'),
        h('label', { class: 'frame-label' }, 'Frame ',
          h('input', { type: 'number', min: 0, max: topMax, value: cal.frameIndex, class: 'frame-input cal-frame-input',
            onchange: (e) => setFrame(Number(e.target.value) || 0) }),
          h('span', { class: 'muted' }, ` / ${topMax}`)),
        h('button', { class: 'btn sm', type: 'button', disabled: cal.frameIndex >= topMax, title: 'Next analysed frame', onclick: () => setFrame(cal.frameIndex + cal.stride) }, 'Next ▶'),
        h('button', { class: 'btn sm', type: 'button', onclick: () => setFrame(Math.floor(topMax / 2 / cal.stride) * cal.stride) }, 'Mid'),
        h('label', { class: 'frame-label' }, 'Stride ',
          h('input', { type: 'number', min: 1, max: 30, class: 'frame-input cal-stride', value: cal.stride,
            title: 'Must match analysis stride: anchors are placed on analysed frames only',
            onchange: (e) => changeStride(e.target.value) })),
        h('label', { class: 'frame-label' }, 'Pitch L ',
          h('input', { type: 'number', min: 90, max: 120, step: 0.1, class: 'frame-input cal-plen', value: cal.pitchLength,
            onchange: (e) => changePitchDim('pitchLength', Number(e.target.value), 90, 120) })),
        h('label', { class: 'frame-label' }, 'W ',
          h('input', { type: 'number', min: 45, max: 90, step: 0.1, class: 'frame-input cal-pwid', value: cal.pitchWidth,
            onchange: (e) => changePitchDim('pitchWidth', Number(e.target.value), 45, 90) })),
        h('label', { class: 'frame-label', title: 'Uncheck if 105×68 (or current dimensions) are an assumption; metric values will be flagged' },
          h('input', { type: 'checkbox', checked: cal.pitchDimensionsConfirmed, onchange: (e) => changeConfirmed(e.target.checked) }), 'Size confirmed'),
        h('span', { class: 'muted grow' }, (cal.videoMeta && cal.videoMeta.display_name) || ''),
        h('button', { class: 'btn sm primary cal-check-btn', type: 'button', disabled: cal.placed.length < 4 || cal.checking || cal.loadingProfile,
          title: cal.placed.length < 4 ? 'Place at least 4 landmarks' : 'Run calibration check in original video coordinates', onclick: () => runCheck(false) },
          icon('target', 14), cal.checking ? 'Checking…' : 'Check fit')));
    }

    function paintCalRight() {
      if (dead || !cal.videoId) return;
      paintCalFrameBar();
      if (!cal.catalogue) mount(catalogueHost, loadingState('Loading landmark catalogue…'));
      else {
        const groups = { Left: [], Centre: [], Right: [] };
        for (const lm of cal.catalogue.landmarks) {
          const g = lm.group === 'left' ? 'Left' : lm.group === 'right' ? 'Right' : 'Centre';
          groups[g].push(lm);
        }
        mount(catalogueHost, h('div', { class: 'lm-groups' },
          Object.entries(groups).map(([g, items]) => h('div', { class: 'lm-group' },
            h('div', { class: 'sec-title' }, g),
            h('div', { class: 'lm-list' }, items.map((lm) => {
              const placed = cal.placed.find((p) => p.name === lm.name);
              const sel = cal.selectedName === lm.name;
              return h('button', { type: 'button', class: `lm-item${sel ? ' selected' : ''}${placed ? ' placed' : ''}`, title: lm.label, disabled: cal.loadingProfile,
                onclick: () => { if (cal.loadingProfile) return; cal.selectedName = lm.name; paintCalRight(); } },
                h('span', { class: 'lm-code' }, lm.name), h('span', { class: 'lm-label' }, lm.label), placed ? h('span', { class: 'lm-mark' }, '✓') : null);
            }))))));
      }

      mount(placedHost, h('div', {},
        h('p', { class: 'muted small' }, `Original video pixels · ${videoDims().w}×${videoDims().h}`),
        cal.placed.length ? h('div', { class: 'placed-list' }, cal.placed.map((p) => h('div', { class: 'placed-row' },
          h('code', null, p.name), h('span', { class: 'muted' }, `${Math.round(p.x)}, ${Math.round(p.y)}`),
          h('button', { class: 'btn sm', type: 'button', title: `Remove ${p.name}`, 'aria-label': `Remove ${p.name}`, onclick: () => removePlaced(p.name) }, icon('x', 12)))))
          : h('p', { class: 'muted' }, 'No landmarks placed on this frame yet. Select a name, then click the matching point on the frame.'),
        cal.placed.length ? h('button', { class: 'btn sm', type: 'button', style: { marginTop: '8px' }, onclick: clearPlaced }, 'Clear frame points') : null));

      let resultBody = null;
      if (cal.checking) resultBody = loadingState('Checking calibration…');
      else if (cal.error) resultBody = errorState(cal.error, { title: 'Calibration check failed', onRetry: () => runCheck(false) });
      else if (cal.result) {
        const ex = cal.result.explanation || {};
        const q = ex.quality || {};
        resultBody = h('div', { class: 'cal-result' },
          h('div', { class: 'row gap' }, statusChip(ex.status), h('span', { class: 'muted' }, `confidence ${fmtNumber(ex.confidence, 2)}`)),
          h('p', { class: 'cal-headline' }, ex.headline || ''),
          h('div', { class: 'job-meta' },
            h('span', null, 'Used: ', h('b', null, `${q.landmarks_used ?? DASH} / ${q.landmarks_given ?? DASH}`)),
            q.reprojection_error_px != null ? h('span', null, 'Reproj: ', h('b', null, `${fmtNumber(q.reprojection_error_px, 1)} px`)) : null,
            q.cross_validated_error_m != null ? h('span', null, 'CV error: ', h('b', null, `${fmtNumber(q.cross_validated_error_m, 2)} m`)) : null,
            q.pitch_area_covered != null ? h('span', null, 'Coverage: ', h('b', null, fmtNumber(q.pitch_area_covered, 2))) : null),
          h('ul', { class: 'cal-details' }, (ex.details || []).map((d) => h('li', { class: d.level || '' }, d.text))));
      } else {
        const savedCheck = cal.checks.find((c) => c.frame === cal.frameIndex);
        resultBody = h('div', { class: 'cal-result' },
          savedCheck ? h('p', { class: 'muted' }, `Saved anchor check: ${String(savedCheck.status).toUpperCase()} · confidence ${fmtNumber(savedCheck.confidence, 2)}. Click Check fit to refresh after editing.`) : null,
          h('p', { class: 'muted' }, 'Place at least 4 landmarks and click Check fit. Four-point fits are approximate only; 6+ well-spread points allow cross-validation.'));
      }

      const canSave = !!(cal.result && cal.result.explanation && cal.result.explanation.can_place_positions && !cal.saving && !cal.profileFailed);
      const saveBlock = h('div', { class: 'row gap', style: { marginTop: '10px', flexWrap: 'wrap' } },
        h('button', { class: 'btn sm primary save-calibration-btn', type: 'button', disabled: !canSave,
          title: canSave ? 'Persist this frame anchor and pitch settings on this computer (previous saved anchors on other frames are kept)' : cal.profileFailed ? 'Saving is disabled until the saved calibration loads' : 'Run Check fit and get a usable result before saving',
          onclick: saveCalibration }, icon('check', 14), cal.saving ? 'Saving…' : 'Save calibration to this video'),
        !canSave && !cal.saving ? h('span', { class: 'muted small' }, cal.profileFailed ? 'Saving disabled: click Calibrate again to reload the saved calibration' : 'Usable check required to save') : null);
      if (cal.saveError) saveBlock.append(h('p', { class: 'error-text', style: { width: '100%' } }, `Save failed (previous saved calibration was kept): ${cal.saveError.message}`));
      mount(resultHost, h('div', { style: { marginTop: '14px' } }, h('h4', { class: 'sec-title' }, 'Result & save'), resultBody, saveBlock));

      savedTitle.textContent = `Saved calibration (${cal.anchors.length})`;
      mount(anchorsHost, cal.anchors.length
        ? h('div', { class: 'anchor-list' }, cal.anchors.map((a) => {
            const chk = cal.checks.find((c) => c.frame === a.frame);
            const onGrid = a.frame % cal.stride === 0;
            return h('div', { class: 'anchor-row' },
              h('div', { class: 'grow' }, h('div', null, `Frame ${a.frame} · ${a.landmarks.length} landmarks`),
                h('div', { class: onGrid ? 'muted small' : 'warn-text small' },
                  chk ? `${chk.status} · conf ${fmtNumber(chk.confidence, 2)}` : 'saved', onGrid ? '' : ` · outside current stride ${cal.stride} grid (will be skipped at this stride)`)),
              h('button', { class: 'btn sm', type: 'button', title: `Load frame ${a.frame}`, onclick: () => setFrame(a.frame) }, 'Open'),
              h('button', { class: 'btn sm', type: 'button', disabled: cal.saving, title: `Delete saved anchor at frame ${a.frame}`, 'aria-label': `Delete saved anchor at frame ${a.frame}`,
                onclick: () => removeSavedAnchor(a.frame) }, icon('x', 12)));
          }))
        : h('p', { class: 'muted' }, 'No anchors saved yet. Saved anchors are stored per video and loaded automatically when you analyse this video.'));
    }

    function invalidateCurrentCheck() {
      calCheckSeq++;
      cal.checking = false;
      cal.result = null; cal.error = null; cal.saveError = null;
      drawCalOverlay();
    }

    function placeLandmark(name, x, y) {
      const rest = cal.placed.filter((p) => p.name !== name);
      cal.placed = [...rest, { name, x, y, confidence: 1.0 }];
      cal.drafts.set(cal.frameIndex, cloneLandmarks(cal.placed));
      invalidateCurrentCheck();
      if (cal.catalogue) {
        const names = cal.catalogue.landmarks.map((l) => l.name);
        const idx = names.indexOf(name);
        let next = null;
        for (let i = 1; i <= names.length; i++) {
          const cand = names[(idx + i) % names.length];
          if (!cal.placed.find((p) => p.name === cand)) { next = cand; break; }
        }
        cal.selectedName = next;
      }
      paintCalRight();
    }

    function removePlaced(name) {
      cal.placed = cal.placed.filter((p) => p.name !== name);
      cal.drafts.set(cal.frameIndex, cloneLandmarks(cal.placed));
      invalidateCurrentCheck(); paintCalRight();
    }
    function clearPlaced() {
      cal.placed = [];
      cal.drafts.set(cal.frameIndex, []);
      invalidateCurrentCheck(); paintCalRight();
    }

    function loadFrameForState(preservePlaced = false) {
      cal.frameIndex = snapProcessedFrame(cal.frameIndex, maxVideoFrame(), cal.stride);
      const nextUrl = endpoints.videoFrameUrl(cal.videoId, cal.frameIndex, 1280);
      if (nextUrl !== cal.frameUrl) cal.frameNatural = null;
      else if (calImg.complete && calImg.naturalWidth) cal.frameNatural = { w: calImg.naturalWidth, h: calImg.naturalHeight };
      cal.frameUrl = nextUrl;
      if (!preservePlaced) {
        if (cal.drafts.has(cal.frameIndex)) cal.placed = cloneLandmarks(cal.drafts.get(cal.frameIndex));
        else {
          const saved = cal.anchors.find((a) => a.frame === cal.frameIndex);
          cal.placed = saved ? cloneLandmarks(saved.landmarks) : [];
        }
      }
    }

    function draftFor(frame) {
      if (cal.drafts.has(frame)) return cloneLandmarks(cal.drafts.get(frame));
      const saved = cal.anchors.find((a) => a.frame === frame);
      return saved ? cloneLandmarks(saved.landmarks) : [];
    }

    async function setFrame(idx) {
      if (!cal.videoId) return;
      cal.drafts.set(cal.frameIndex, cloneLandmarks(cal.placed));
      cal.frameIndex = snapProcessedFrame(idx, maxVideoFrame(), cal.stride);
      invalidateCurrentCheck();
      loadFrameForState(true);
      cal.placed = draftFor(cal.frameIndex);
      paintCalibration();
      if (cal.placed.length >= 4) await runCheck(true);
    }

    function changeStride(value) {
      const s = Math.max(1, Math.min(30, Math.round(Number(value) || 1)));
      if (s === cal.stride) return;
      cal.stride = s;
      invalidateCurrentCheck();
      cal.frameIndex = snapProcessedFrame(cal.frameIndex, maxVideoFrame(), s);
      cal.placed = draftFor(cal.frameIndex);
      loadFrameForState(true);
      paintCalibration();
    }

    function changePitchDim(field, value, lo, hi) {
      if (!Number.isFinite(value) || value < lo || value > hi) { paintCalibration(); toast(`Pitch value must be between ${lo} and ${hi}.`, 'bad'); return; }
      if (cal[field] === value) return;
      cal[field] = value; invalidateCurrentCheck();
      // A confirmation belongs to one pitch size: restore the explicit choice for this size, else inherit from Settings.
      const st = (store.state.system && store.state.system.settings) || {};
      cal.pitchDimensionsConfirmed = choiceApplies() ? cal.confirmChoice.value
        : !!st.pitch_dimensions_confirmed && cal.pitchLength === st.pitch_length && cal.pitchWidth === st.pitch_width;
      refreshCatalogue();
      paintCalRight();
    }
    function changeConfirmed(value) {
      if (cal.pitchDimensionsConfirmed === !!value) return;
      cal.pitchDimensionsConfirmed = !!value;
      cal.confirmChoice = { length: cal.pitchLength, width: cal.pitchWidth, value: !!value };
      invalidateCurrentCheck(); paintCalRight();
    }
    function choiceApplies() {
      return !!cal.confirmChoice && cal.confirmChoice.length === cal.pitchLength && cal.confirmChoice.width === cal.pitchWidth;
    }

    async function refreshCatalogue() {
      const pitchKey = `${cal.pitchLength}x${cal.pitchWidth}`;
      if (cal.catalogue && cal.cataloguePitch === pitchKey) return;
      try {
        const catalogue = await endpoints.pitchLandmarks({ pitchLength: cal.pitchLength, pitchWidth: cal.pitchWidth });
        if (dead || pitchKey !== `${cal.pitchLength}x${cal.pitchWidth}`) return;   // pitch size changed meanwhile
        cal.catalogue = catalogue; cal.cataloguePitch = pitchKey;
        if (cal.videoId) paintCalRight();
      } catch (e) { if (!dead) toast(e.message || 'Could not load landmark names', 'bad'); }
    }

    async function openCalibration(video) {
      const my = ++calOpenSeq;
      const s = store.state;
      const settings = (s.system && s.system.settings) || {};
      cal.videoId = video.id; cal.videoMeta = video;
      cal.stride = settings.default_stride || 1;
      cal.pitchLength = settings.pitch_length || 105; cal.pitchWidth = settings.pitch_width || 68;
      cal.pitchDimensionsConfirmed = !!settings.pitch_dimensions_confirmed;
      cal.confirmChoice = null;
      cal.frameIndex = 0; cal.placed = []; cal.drafts = new Map(); cal.result = null; cal.error = null; cal.saveError = null;
      cal.selectedName = null; cal.anchors = []; cal.checks = []; cal.loadWarning = null; cal.updatedUtc = null;
      cal.loadingProfile = true; cal.profileFailed = false; invalidateCurrentCheck();
      cal.frameUrl = null;
      loadFrameForState(true);
      paintCalibration();

      refreshCatalogue();   // independent of the saved calibration: a failure there must not hide the landmarks
      try {
        const prof = await endpoints.videoCalibration(video.id);
        if (dead || my !== calOpenSeq || cal.videoId !== video.id) return;
        cal.anchors = prof.anchors || []; cal.checks = prof.checks || [];
        cal.pitchLength = prof.pitch_length; cal.pitchWidth = prof.pitch_width; cal.pitchDimensionsConfirmed = !!prof.pitch_dimensions_confirmed;
        if (prof.pitch_confirmation_explicit === true) {
          cal.confirmChoice = { length: cal.pitchLength, width: cal.pitchWidth, value: cal.pitchDimensionsConfirmed };
        }
        cal.stride = prof.stride || cal.stride; cal.loadWarning = prof.load_warning || null; cal.updatedUtc = prof.updated_utc || null;
        cal.loadingProfile = false;
        loadFrameForState(true);
        cal.placed = draftFor(cal.frameIndex);
        paintCalibration();
        await refreshCatalogue();
        if (cal.placed.length >= 4 && !dead && my === calOpenSeq) await runCheck(true);
      } catch (e) {
        if (dead || my !== calOpenSeq) return;
        cal.loadingProfile = false; cal.profileFailed = true;
        cal.loadWarning = `Could not load saved calibration: ${e.message || e}. Saving is disabled so it cannot be overwritten; click Calibrate again to retry.`;
        paintCalibration();
        toast(e.message || 'Could not open calibration', 'bad');
      }
    }

    async function runCheck(quiet = false) {
      if (!cal.videoId || cal.placed.length < 4) {
        if (!quiet) toast('Place at least 4 landmarks before checking.', 'bad');
        return;
      }
      if (!cal.frameNatural) { if (!quiet) toast('Frame is still loading.', 'info'); return; }
      const my = ++calCheckSeq;
      const targetFrame = cal.frameIndex, targetVideo = cal.videoId;
      const dims = videoDims();
      cal.checking = true; cal.error = null; cal.result = null; cal.saveError = null;
      paintCalRight();
      try {
        const body = {
          landmarks: cloneLandmarks(cal.placed),
          image_width: dims.w, image_height: dims.h,
          pitch_length: cal.pitchLength, pitch_width: cal.pitchWidth,
          pitch_dimensions_confirmed: cal.pitchDimensionsConfirmed,
        };
        const res = await endpoints.calibrationCheck(body);
        if (dead || my !== calCheckSeq || targetFrame !== cal.frameIndex || targetVideo !== cal.videoId) return;
        cal.result = res;
        const st = (res.explanation && res.explanation.status) || 'uncalibrated';
        if (!quiet) toast(`Calibration: ${st}`, st === 'calibrated' ? 'good' : st === 'approximate' ? 'info' : 'bad');
      } catch (e) {
        if (dead || my !== calCheckSeq) return;
        cal.error = e;
        toast(e.message || 'Calibration check failed', 'bad');
      } finally {
        if (!dead && my === calCheckSeq) {
          cal.checking = false;
          paintCalRight(); drawCalOverlay();
        }
      }
    }

    async function putAnchors(nextAnchors) {
      const saved = await endpoints.saveVideoCalibration(cal.videoId, {
        pitch_length: cal.pitchLength, pitch_width: cal.pitchWidth, pitch_dimensions_confirmed: cal.pitchDimensionsConfirmed,
        ...(choiceApplies() ? { pitch_confirmation_explicit: true } : {}),
        stride: cal.stride, anchors: nextAnchors.map((a) => ({ frame: a.frame, landmarks: cloneLandmarks(a.landmarks) })),
      });
      cal.anchors = saved.anchors || []; cal.checks = saved.checks || [];
      cal.loadWarning = saved.load_warning || null; cal.updatedUtc = saved.updated_utc || null;
      return saved;
    }

    async function saveCalibration() {
      if (!cal.result || !(cal.result.explanation && cal.result.explanation.can_place_positions) || cal.saving || cal.profileFailed) return;
      cal.saving = true; cal.saveError = null; paintCalRight();
      const frame = cal.frameIndex;
      const next = cal.anchors.filter((a) => a.frame !== frame).concat([{ frame, landmarks: cloneLandmarks(cal.placed) }]);
      try {
        await putAnchors(next);
        cal.drafts.delete(frame);
        toast(`Calibration saved on this computer for frame ${frame}`, 'good');
      } catch (e) {
        cal.saveError = e;
        toast(e.message || 'Could not save calibration', 'bad', 8000);
      } finally {
        cal.saving = false;
        if (!dead) { paintCalibration(); drawCalOverlay(); }
      }
    }

    async function removeSavedAnchor(frame) {
      if (cal.saving) return;
      cal.saving = true; cal.saveError = null; paintCalRight();
      try {
        await putAnchors(cal.anchors.filter((a) => a.frame !== frame));
        toast(`Saved anchor at frame ${frame} removed`, 'info');
      } catch (e) {
        cal.saveError = e;
        toast(e.message || 'Could not remove saved anchor', 'bad');
      } finally {
        cal.saving = false;
        if (!dead) paintCalibration();
      }
    }

    async function startUpload(file) {
      const ext = extOf(file.name);
      if (!ALLOWED.has(ext)) { toast(`Unsupported format (${ext || 'unknown'}). Use: ${[...ALLOWED].join(', ')}`, 'bad'); return; }
      const ctl = new AbortController(); abortUpload = ctl;
      try { await store.uploadVideo(file, { signal: ctl.signal }); toast('Video uploaded successfully', 'good'); }
      catch (e) { if (e.code !== 'aborted') toast(e.message || 'Upload failed', 'bad'); }
      finally { abortUpload = null; }
    }

    async function startAnalysis(video) {
      const options = {};   // omit anchors: backend uses this video's persisted manual calibration automatically
      try {
        await store.startAnalysis(video.id, options);
        toast('Analysis started' + (cal.videoId === video.id && cal.anchors.length ? ` (using ${cal.anchors.length} saved calibration anchor(s))` : ''), 'good');
      } catch (e) {
        toast(e.message || 'Could not start analysis', 'bad');
        if (e.hint) toast(e.hint, 'info', 8000);
      }
    }

    async function deleteVideo(video) {
      if (!window.confirm(`Delete “${video.display_name}”? This cannot be undone.`)) return;
      try {
        await store.deleteVideo(video.id);
        if (cal.videoId === video.id) {
          ++calOpenSeq; ++calCheckSeq;
          Object.assign(cal, { videoId: null, videoMeta: null, frameUrl: null, frameNatural: null, placed: [], result: null, anchors: [], checks: [], error: null });
          cal.drafts.clear(); paintCalibration();
        }
        toast('Video deleted', 'good');
      } catch (e) { toast(e.message || 'Could not delete video', 'bad'); }
    }

    async function act(fn, okMsg) {
      try { await fn(); if (okMsg) toast(okMsg, 'info'); }
      catch (e) { toast(e.message || 'Action failed', 'bad'); }
    }

    // Only playback-relevant events touch the playback region, and syncPlayer only mounts when playerMountKey changes.
    unsubs.push(store.on('videos', paintMain));
    unsubs.push(store.on('job', paintMain));
    unsubs.push(store.on('jobs', paintMain));
    unsubs.push(store.on('upload', paintMain));
    unsubs.push(store.on('system', () => { paintMain(); }));
    unsubs.push(store.on('match', () => { syncPlayer(); }));
    paintMain();
    syncPlayer();
    paintCalibration();
    store.loadVideos();

    return () => {
      if (dead) return;
      dead = true; ++calOpenSeq; ++calCheckSeq;
      unsubs.forEach((u) => u());
      calRo.disconnect();
      calImg.removeAttribute('src');
      if (abortUpload) abortUpload.abort();
      if (playerCleanup) { try { playerCleanup(); } catch { /* ignore */ } playerCleanup = null; }
    };
  },
};
