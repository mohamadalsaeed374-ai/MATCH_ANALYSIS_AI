// Windowed cache of processed frame records for overlay sync.
// Records exist only at multiples of stride; never invent data for missing frames.
import { endpoints } from './api.js';

export class FramesCache {
  constructor(matchId, { stride = 1, lastFrame = 0, window = 500 } = {}) {
    this.matchId = matchId;
    this.stride = Math.max(1, stride || 1);
    this.lastFrame = lastFrame || 0;
    this.window = window;
    this.byF = new Map();   // f -> record
    // Fixed chunks: each one is requested once. Aligned to stride so a frame and its record share a chunk.
    this.chunkSize = Math.ceil(this.window / 4 / this.stride) * this.stride;
    this._loaded = new Set();
    this._inflight = new Map();
    this._failed = new Map();   // chunk -> { at, error }: no request storm while the server is failing
  }

  /** Nearest processed record at or before `frame`. null if none or gap >= stride. */
  lookup(frame) {
    if (frame == null || frame < 0) return { record: null, gap: null, stale: false };
    let best = null;
    for (const f of this.byF.keys()) {
      if (f <= frame && (best === null || f > best)) best = f;
    }
    if (best === null) return { record: null, gap: null, stale: false };
    const gap = frame - best;
    if (gap >= this.stride) return { record: null, gap, stale: true };
    return { record: this.byF.get(best), gap, stale: false };
  }

  /**
   * Frame index of the processed record at or before time `t` (seconds), using the TRUE timestamps stored in the records
   * (exact for variable-frame-rate video). null when no timed record is close enough: the caller must then fall back
   * and the frame-based lookup reports the gap honestly.
   */
  frameAtTime(t, maxGapS) {
    if (typeof t !== 'number' || !isFinite(t)) return null;
    let best = null;
    for (const rec of this.byF.values()) {
      if (typeof rec.t !== 'number') continue;
      if (rec.t <= t + 0.002 && (best === null || rec.t > best.t)) best = rec;
    }
    if (best === null) return null;
    if (maxGapS != null && t - best.t > maxGapS) return null;
    return best.f;
  }

  /** Container time (s) of the record at frame `f`, or null if not loaded / untimed. */
  timeOfFrame(f) {
    const rec = this.byF.get(f);
    return rec && typeof rec.t === 'number' ? rec.t : null;
  }

  /** True when the records for `frame` are already here, so it can be drawn without waiting for the network. */
  ready(frame) { return this._loaded.has(Math.floor(frame / this.chunkSize)); }

  /** Resolves when the chunk holding `frame` is loaded; also fetches the next chunk ahead of playback. */
  async ensure(frame) {
    const c = Math.floor(frame / this.chunkSize);
    const current = this._load(c);
    this._load(c + 1).catch(() => { /* reported when that chunk is actually needed */ });
    return current;
  }

  _load(c) {
    const start = c * this.chunkSize;
    if (this._loaded.has(c) || start > this.lastFrame) return Promise.resolve();
    if (this._inflight.has(c)) return this._inflight.get(c);
    const failed = this._failed.get(c);
    if (failed && Date.now() - failed.at < 1000) return Promise.reject(failed.error);
    const end = Math.min(this.lastFrame, start + this.chunkSize - 1);
    const p = endpoints.frames(this.matchId, { start, end, limit: this.chunkSize + 10 })
      .then((res) => {
        for (const rec of res.frames || []) this.byF.set(rec.f, rec);
        this._loaded.add(c);
        this._failed.delete(c);
      })
      .catch((error) => { this._failed.set(c, { at: Date.now(), error }); throw error; })
      .finally(() => this._inflight.delete(c));
    this._inflight.set(c, p);
    return p;
  }

  clear() { this.byF.clear(); this._loaded.clear(); this._inflight.clear(); this._failed.clear(); }
}
