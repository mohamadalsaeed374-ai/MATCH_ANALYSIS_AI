import test from 'node:test'; import assert from 'node:assert/strict';
import { FramesCache } from '../../static/js/core/frames_cache.js';

const mk = (recs, stride = 1) => { const c = new FramesCache('m', { stride, lastFrame: 100 }); for (const r of recs) c.byF.set(r.f, r); return c; };

test('frameAtTime picks the record at or before the TRUE time (variable frame rate)', () => {
  const c = mk([{ f: 28, t: 1.12 }, { f: 29, t: 1.16 }, { f: 30, t: 2.0 }, { f: 31, t: 2.04 }]);   // a 0.84 s hole between frame 29 and 30
  assert.equal(c.frameAtTime(1.17), 29); assert.equal(c.frameAtTime(2.0), 30); assert.equal(c.frameAtTime(2.035), 30); assert.equal(c.frameAtTime(2.04), 31);
});
test('frameAtTime refuses a record that is too old (never hold a stale overlay)', () => {
  const c = mk([{ f: 29, t: 1.16 }, { f: 30, t: 2.0 }]);
  assert.equal(c.frameAtTime(1.9, 0.1), null); assert.equal(c.frameAtTime(1.9), 29);
});
test('frameAtTime ignores untimed records and bad input', () => {
  const c = mk([{ f: 1, t: null }, { f: 2 }]);
  assert.equal(c.frameAtTime(5), null); assert.equal(c.frameAtTime(NaN), null); assert.equal(c.frameAtTime(undefined), null);
  assert.equal(mk([]).frameAtTime(1), null);
});
test('frameAtTime before the first record is null', () => { assert.equal(mk([{ f: 5, t: 0.2 }]).frameAtTime(0.1), null); });
test('timeOfFrame returns the stored time or null', () => {
  const c = mk([{ f: 3, t: 0.12 }, { f: 4, t: null }]);
  assert.equal(c.timeOfFrame(3), 0.12); assert.equal(c.timeOfFrame(4), null); assert.equal(c.timeOfFrame(99), null);
});
