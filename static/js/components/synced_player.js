// Synchronised video + tracking overlay (Stage 3.4; lifecycle hardened for Stage 4.2A stability).
// Seek policy from Stage 3.1 evidence: target (frame + 0.25) / fps; prefer rVFC mediaTime; never hold a stale overlay.
import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { endpoints } from '../core/api.js';
import { FramesCache } from '../core/frames_cache.js';
import { drawOverlay } from '../core/overlay_draw.js';
import { fmtDuration, fmtNumber } from '../core/format.js';

/**
 * Mount a synced player into `host` once. The caller owns lifetime via the returned cleanup function.
 * Normal data refreshes never call this again and never recreate the <video> element.
 */
export function mountSyncedPlayer(host, opts) {
  const meta = opts.meta || {};
  const video = meta.video || {};
  const fps = video.fps_used || video.fps || 0;
  const fpsKnown = video.fps_known !== false && fps > 0;
  const stride = meta.stride || 1;
  const lastFrame = meta.last_frame_index != null ? meta.last_frame_index : (video.frame_count ? video.frame_count - 1 : 0);
  const vw = video.width || 1280;
  const vh = video.height || 720;
  const ptsMode = video.time_source === 'container_pts' || video.time_source === 'mixed_pts_and_index';
  const playableHint = opts.videoMeta ? opts.videoMeta.browser_playable_hint !== false : true;
  const showApproximate = opts.showApproximate !== false;

  let dead = false;
  const cache = new FramesCache(opts.matchId, { stride, lastFrame, window: 400 });
  let currentFrame = 0;
  let useStill = !playableHint;
  let raf = 0;
  let rVFCHandle = null;
  let videoEl = null;
  let canvas = null;
  let stillImg = null;
  let seeking = false;
  let seekSeq = 0;
  let renderSeq = 0;
  let lastPlayIconPlaying = null;

  const root = h('div', { class: 'synced-player' });
  const stage = h('div', { class: 'sp-stage' });
  const controls = h('div', { class: 'sp-controls row gap' });
  const statusLine = h('div', { class: 'sp-status muted' });
  root.append(stage, controls, statusLine);
  host.replaceChildren(root);

  // Persistent controls: updating frame numbers must never replace the range input under a user's pointer.
  const playIconBox = h('span', { class: 'inline-ico' });
  const playText = h('span', null, 'Play');
  const playBtn = h('button', { class: 'btn sm primary', type: 'button', onclick: togglePlay }, playIconBox, playText);
  const backBtn = h('button', { class: 'btn sm', type: 'button', onclick: () => step(-stride) }, `−${stride}`);
  const fwdBtn = h('button', { class: 'btn sm', type: 'button', onclick: () => step(stride) }, `+${stride}`);
  const frameInput = h('input', {
    type: 'number', class: 'frame-input', min: 0, max: lastFrame, value: currentFrame,
    onchange: (e) => seekToFrame(Number(e.target.value) || 0),
  });
  const scrub = h('input', {
    type: 'range', class: 'sp-scrub', min: 0, max: lastFrame, value: currentFrame, step: stride,
    onchange: (e) => seekToFrame(Number(e.target.value) || 0),
  });
  const fpsLabel = h('span', { class: 'muted' }, fpsKnown ? `${fmtNumber(fps, 2)} fps · stride ${stride}` : 'fps unknown — overlay by frame only');
  controls.append(playBtn, backBtn, fwdBtn, h('label', { class: 'frame-label' }, 'Frame ', frameInput, h('span', { class: 'muted' }, ` / ${lastFrame}`)), scrub, fpsLabel);

  function setStatus(text) {
    const next = text || '';
    if (statusLine.textContent !== next) statusLine.textContent = next;
  }

  function refreshControls() {
    if (dead) return;
    const playing = !useStill && videoEl && !videoEl.paused && !videoEl.ended;
    playBtn.disabled = useStill;
    playText.textContent = playing ? 'Pause' : 'Play';
    if (playing !== lastPlayIconPlaying) {
      playIconBox.replaceChildren(icon(playing ? 'pause' : 'play', 14));
      lastPlayIconPlaying = playing;
    }
    backBtn.disabled = currentFrame <= 0;
    fwdBtn.disabled = currentFrame >= lastFrame;
    frameInput.max = lastFrame;
    scrub.max = lastFrame;
    if (document.activeElement !== frameInput) frameInput.value = currentFrame;
    if (document.activeElement !== scrub) scrub.value = currentFrame;
  }

  function frameFromTime(t) {
    if (!fpsKnown) return 0;
    if (ptsMode) {
      const f = cache.frameAtTime(t, 1.5 * stride / fps + 0.05);
      if (f != null) return Math.max(0, Math.min(lastFrame, f));
    }
    return Math.max(0, Math.min(lastFrame, Math.floor(t * fps + 1e-4)));
  }

  function timeForFrame(f) {
    if (!fpsKnown) return 0;
    if (ptsMode) { const tt = cache.timeOfFrame(f); if (tt != null) return tt + 0.25 / fps; }
    return (f + 0.25) / fps;
  }

  // The canvas covers the picture itself, not the element: a wide window adds black bars (object-fit: contain).
  function fitCanvas(el) {
    if (!canvas || !el || dead) return;
    const boxW = el.clientWidth, boxH = el.clientHeight;
    if (!boxW || !boxH) return;
    const natW = el.videoWidth || el.naturalWidth || vw, natH = el.videoHeight || el.naturalHeight || vh;
    const scale = Math.min(boxW / natW, boxH / natH);
    const cw = natW * scale, ch = natH * scale;
    const w = Math.round(cw), ht = Math.round(ch);
    if (canvas.width !== w || canvas.height !== ht) { canvas.width = w; canvas.height = ht; }
    canvas.style.left = `${el.offsetLeft + (boxW - cw) / 2}px`;
    canvas.style.top = `${el.offsetTop + (boxH - ch) / 2}px`;
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;
  }

  function clearOverlay() {
    if (canvas) canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  }

  function releaseVideo() {
    if (!videoEl) return;
    const old = videoEl;
    videoEl = null;
    try { old.pause(); } catch { /* ignore */ }
    old.removeAttribute('src');
    try { old.load(); } catch { /* ignore */ }
  }

  function layoutStage() {
    stopLoop();
    releaseVideo();
    stillImg = null; canvas = null;
    stage.replaceChildren();
    if (useStill) {
      stillImg = h('img', { class: 'sp-video', alt: 'Still frame', draggable: 'false' });
      canvas = h('canvas', { class: 'sp-overlay' });
      stage.append(stillImg, canvas);
      stillImg.addEventListener('load', () => {
        if (dead || !stillImg) return;
        fitCanvas(stillImg);
        updateOverlay(currentFrame);
      });
      loadStill(currentFrame);
    } else {
      videoEl = h('video', {
        class: 'sp-video',
        src: endpoints.videoFileUrl(opts.videoId),
        controls: false,
        playsinline: 'true',
        preload: 'auto',
      });
      canvas = h('canvas', { class: 'sp-overlay' });
      stage.append(videoEl, canvas);
      videoEl.addEventListener('loadedmetadata', onMeta);
      videoEl.addEventListener('error', onVideoError);
      videoEl.addEventListener('seeked', onSeeked);
      videoEl.addEventListener('timeupdate', onTimeUpdate);
      videoEl.addEventListener('play', startLoop);
      videoEl.addEventListener('playing', refreshControls);
      videoEl.addEventListener('pause', stopLoop);
      videoEl.addEventListener('ended', stopLoop);
    }
    refreshControls();
  }

  function onVideoError(ev) {
    // Ignore late events from an element that was already replaced or unmounted, and never loop fallback.
    if (dead || useStill || !videoEl || (ev && ev.currentTarget && ev.currentTarget !== videoEl)) return;
    useStill = true;
    setStatus('This codec is not playable in the browser — using still-frame mode.');
    layoutStage();
  }

  function onMeta() {
    if (dead || !videoEl) return;
    fitCanvas(videoEl);
    updateOverlay(currentFrame);
    refreshControls();
  }

  function togglePlay() {
    if (!videoEl || useStill || dead) return;
    if (videoEl.paused || videoEl.ended) {
      if (videoEl.ended) { try { videoEl.currentTime = 0; } catch { /* ignore */ } }
      const p = videoEl.play();
      if (p && typeof p.catch === 'function') {
        p.catch((err) => {
          if (dead) return;
          // An interrupted play() (new pause/seek or element lifecycle) is NOT a codec failure.
          if (err && (err.name === 'AbortError' || err.name === 'NotAllowedError')) {
            if (err.name === 'NotAllowedError') setStatus('Playback was blocked by the browser. Click Play again.');
            return;
          }
          setStatus(`Playback could not start: ${(err && err.message) || 'media error'}. Use frame stepping or try again.`);
          refreshControls();
        });
      }
    } else {
      videoEl.pause();
    }
    refreshControls();
  }

  function step(delta) {
    // Base the step on the media element's actual position, not a possibly older rVFC frame at pause time.
    const base = !useStill && videoEl && fpsKnown ? frameFromTime(videoEl.currentTime) : currentFrame;
    seekToFrame(base + delta);
  }

  async function seekToFrame(f) {
    if (dead) return;
    f = Math.max(0, Math.min(lastFrame, Math.round(f)));
    currentFrame = f;
    const my = ++seekSeq;
    if (useStill) {
      await loadStill(f);
      if (dead || my !== seekSeq) return;
      await updateOverlay(f);
      refreshControls();
      return;
    }
    if (!videoEl || !fpsKnown) {
      await updateOverlay(f);
      refreshControls();
      return;
    }
    if (ptsMode) { try { await cache.ensure(f); } catch { /* falls back to idx / fps below */ } }
    if (dead || my !== seekSeq || !videoEl) return;
    seeking = true;
    videoEl.currentTime = timeForFrame(f);
    refreshControls();
  }

  async function loadStill(f) {
    if (!stillImg || dead) return;
    const target = endpoints.videoFrameUrl(opts.videoId, f, 1280);
    if (stillImg.getAttribute('src') !== target) stillImg.setAttribute('src', target);
  }

  function onSeeked() {
    if (dead || !videoEl) return;
    seeking = false;
    const f = frameFromTime(videoEl.currentTime);
    currentFrame = f;
    updateOverlay(f);
    refreshControls();
  }

  function onTimeUpdate() {
    if (dead || seeking || !videoEl || videoEl.paused) return;
    if (typeof videoEl.requestVideoFrameCallback !== 'function') {
      const f = frameFromTime(videoEl.currentTime);
      if (f !== currentFrame) {
        currentFrame = f;
        updateOverlay(f);
        refreshControls();
      }
    }
  }

  function startLoop() {
    stopLoop();
    if (dead || !videoEl) return;
    if (typeof videoEl.requestVideoFrameCallback === 'function') {
      const tick = (now, meta) => {
        if (dead || !videoEl || videoEl.paused) return;
        const t = meta && typeof meta.mediaTime === 'number' ? meta.mediaTime : videoEl.currentTime;
        const f = frameFromTime(t);
        if (f !== currentFrame) { currentFrame = f; updateOverlay(f); refreshControls(); }
        rVFCHandle = videoEl.requestVideoFrameCallback(tick);
      };
      rVFCHandle = videoEl.requestVideoFrameCallback(tick);
    } else {
      const tick = () => {
        if (dead || !videoEl || videoEl.paused) return;
        const f = frameFromTime(videoEl.currentTime);
        if (f !== currentFrame) { currentFrame = f; updateOverlay(f); refreshControls(); }
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }
    refreshControls();
  }

  function stopLoop() {
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    if (rVFCHandle != null && videoEl && videoEl.cancelVideoFrameCallback) {
      try { videoEl.cancelVideoFrameCallback(rVFCHandle); } catch { /* ignore */ }
      rVFCHandle = null;
    }
    refreshControls();
  }

  async function updateOverlay(frame) {
    const cv = canvas;
    if (!cv || dead) return;
    const my = ++renderSeq;
    // Never leave another frame's boxes on screen while this frame's data is still on the network.
    if (!cache.ready(frame)) { clearOverlay(); setStatus('Loading tracking data…'); }
    try {
      await cache.ensure(frame);
    } catch {
      if (!dead && my === renderSeq) { clearOverlay(); setStatus('Could not load tracking data for this region.'); }
      return;
    }
    // An older network response must never overwrite an overlay drawn for a newer video frame.
    if (dead || my !== renderSeq || cv !== canvas) return;
    const { record, gap, stale } = cache.lookup(frame);
    const dw = cv.width, dh = cv.height;
    if (!dw || !dh) return;
    const ctx = cv.getContext('2d');
    if (stale || !record) {
      ctx.clearRect(0, 0, dw, dh);
      if (!fpsKnown) setStatus('Frame rate unknown — cannot map time to tracking frames.');
      else if (stale) setStatus(`No tracking for frame ${frame} (nearest record is ${gap} frames away; stride is ${stride}).`);
      else setStatus(`No tracking record at or before frame ${frame}.`);
      return;
    }
    drawOverlay(ctx, record, { scaleX: dw / vw, scaleY: dh / vh, showApproximate });
    const n = (record.people || []).length;
    const ball = record.ball ? record.ball.status : 'none';
    const cal = record.calibration ? record.calibration.status : '';
    setStatus(`Frame ${record.f} · t=${fmtNumber(record.t, 3)}s · ${n} people · ball ${ball}` +
      (cal ? ` · cal ${cal}` : '') + (gap ? ` · gap ${gap}` : '') + (record.scene_cut ? ' · SCENE CUT' : ''));
  }

  const ro = new ResizeObserver(() => {
    if (dead) return;
    const el = useStill ? stillImg : videoEl;
    if (el && el.clientWidth) {
      fitCanvas(el);
      updateOverlay(currentFrame);
    }
  });
  ro.observe(stage);

  layoutStage();
  updateOverlay(0);

  return () => {
    if (dead) return;
    dead = true;
    seekSeq++; renderSeq++;
    stopLoop();
    ro.disconnect();
    cache.clear();
    releaseVideo();
  };
}
