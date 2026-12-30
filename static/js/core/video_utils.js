// Pure helpers for stable player identity, preview/video coordinate spaces and stride-aware manual anchors.

/** Identity of the mounted player. Only changes that genuinely require a new player instance affect this key. */
export function playerMountKey({ matchId, meta, videoMeta } = {}) {
  if (!matchId || !meta || !meta.video_id) return null;
  const v = meta.video || {};
  const fps = v.fps_used || v.fps || 0;
  return JSON.stringify([
    String(matchId), String(meta.video_id),
    meta.stride || 1,
    meta.last_frame_index != null ? meta.last_frame_index : (v.frame_count ? v.frame_count - 1 : 0),
    fps, v.fps_known !== false, v.time_source || '', v.width || 1280, v.height || 720,
    videoMeta ? videoMeta.browser_playable_hint !== false : true,
  ]);
}

/** Map a point from a source pixel space (e.g. preview JPEG) to another (original video), clamped to its bounds. */
export function pointBetweenSpaces(x, y, fromW, fromH, toW, toH) {
  const vals = [x, y, fromW, fromH, toW, toH];
  if (!vals.every((n) => Number.isFinite(n)) || fromW <= 0 || fromH <= 0 || toW <= 0 || toH <= 0) {
    throw new RangeError('point coordinate spaces must be positive finite dimensions with finite coordinates');
  }
  const nx = Math.max(0, Math.min(1, x / fromW));
  const ny = Math.max(0, Math.min(1, y / fromH));
  return { x: nx * toW, y: ny * toH };
}

/** Map fractional coordinates inside a displayed element (0..1) to original-video pixel coordinates. */
export function ratioToVideoPoint(rx, ry, videoW, videoH) {
  return pointBetweenSpaces(rx, ry, 1, 1, videoW, videoH);
}

export function processedMaxFrame(maxFrame, stride = 1) {
  const s = Number.isFinite(stride) && stride >= 1 ? Math.round(stride) : 1;
  const last = Math.max(0, Math.floor(Number(maxFrame) || 0));
  return Math.floor(last / s) * s;
}

/** Nearest source frame actually processed for `stride` (multiples of stride, never a skipped frame). */
export function snapProcessedFrame(frame, maxFrame, stride = 1) {
  const s = Number.isFinite(stride) && stride >= 1 ? Math.round(stride) : 1;
  const top = processedMaxFrame(maxFrame, s);
  const f = Math.round(Number(frame) || 0);
  return Math.max(0, Math.min(top, Math.round(f / s) * s));
}
