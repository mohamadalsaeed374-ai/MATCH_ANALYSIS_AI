// Regression: the cache must not issue one request per video frame (that cancelled every draw and froze the boxes).
import test from 'node:test'; import assert from 'node:assert/strict';
import { FramesCache } from '../../static/js/core/frames_cache.js';
import { api } from '../../static/js/core/api.js';

function fakeServer({ fail = false } = {}) {
  const calls = [];
  api.get = async (url) => {
    const q = new URL(url, 'http://x').searchParams;
    const start = Number(q.get('start')), end = Number(q.get('end'));
    calls.push(start);
    if (fail) throw new Error('down');
    const frames = []; for (let f = start; f <= end; f++) frames.push({ f, t: f / 25, people: [] });
    return { frames };
  };
  return calls;
}

test('playing 500 frames requests each chunk exactly once', async () => {
  const calls = fakeServer(); const c = new FramesCache('m', { stride: 1, lastFrame: 1501, window: 400 });
  for (let f = 0; f < 500; f++) { await c.ensure(f); assert.equal(c.lookup(f).record.f, f); }
  assert.deepEqual(calls, [0, 100, 200, 300, 400, 500]);
});
test('stride 3: the record of every frame is in the loaded chunk', async () => {
  const c = new FramesCache('m', { stride: 3, lastFrame: 900, window: 400 }); assert.equal(c.chunkSize % 3, 0);
  fakeServer(); await c.ensure(102); assert.equal(c.ready(104), true); assert.equal(c.lookup(104).record.f, 104);
});
test('a failing server is not asked again for the same chunk on every frame', async () => {
  const calls = fakeServer({ fail: true }); const c = new FramesCache('m', { lastFrame: 1501, window: 400 });
  for (let f = 0; f < 50; f++) await assert.rejects(c.ensure(f));
  assert.equal(calls.length, 2); assert.equal(c.ready(10), false);
});
