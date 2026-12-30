import test from 'node:test';
import assert from 'node:assert/strict';
import { playerMountKey, pointBetweenSpaces, ratioToVideoPoint, snapProcessedFrame, processedMaxFrame } from '../../static/js/core/video_utils.js';
import { visibleTacticalPoints } from '../../static/js/core/pitch_draw.js';

const META = (over = {}) => ({ video_id: 'v1', stride: 1, last_frame_index: 200,
  video: { fps: 25, fps_used: 25, fps_known: true, time_source: 'container_pts', width: 1920, height: 1080, ...over } });

test('player mount key is stable across ordinary object/meta refresh and changes only with identity inputs', () => {
  const a = playerMountKey({ matchId: 'm1', meta: META(), videoMeta: { browser_playable_hint: true } });
  const b = playerMountKey({ matchId: 'm1', meta: META(), videoMeta: { browser_playable_hint: true } });
  assert.equal(a, b);
  assert.notEqual(a, playerMountKey({ matchId: 'm2', meta: META(), videoMeta: { browser_playable_hint: true } }));
  assert.notEqual(a, playerMountKey({ matchId: 'm1', meta: META({ fps_used: 50 }), videoMeta: { browser_playable_hint: true } }));
  assert.equal(playerMountKey({ matchId: 'm1', meta: null }), null);
});

test('preview clicks map to ORIGINAL 1920x1080 pixels and back without mixing coordinate spaces', () => {
  // A 1280x720 preview represents a 1920x1080 video.
  const p = pointBetweenSpaces(320, 180, 1280, 720, 1920, 1080);
  assert.deepEqual(p, { x: 480, y: 270 });
  const r = pointBetweenSpaces(p.x, p.y, 1920, 1080, 1280, 720);
  assert.deepEqual(r, { x: 320, y: 180 });
  assert.deepEqual(ratioToVideoPoint(1, 1, 1920, 1080), { x: 1920, y: 1080 });
  assert.deepEqual(ratioToVideoPoint(2, -1, 1920, 1080), { x: 1920, y: 0 });
  assert.throws(() => pointBetweenSpaces(1, 1, 0, 720, 1920, 1080), RangeError);
});

test('manual frame indices snap to processed stride grid only', () => {
  assert.equal(processedMaxFrame(61, 2), 60);
  assert.equal(snapProcessedFrame(31, 61, 2), 32);
  assert.equal(snapProcessedFrame(30, 61, 2), 30);
  assert.equal(snapProcessedFrame(61, 61, 2), 60);
  assert.equal(snapProcessedFrame(7, 61, 1), 7);
});

test('approximate positions are filtered from tactical drawing when disabled by setting', () => {
  const rec = { people: [
    { id: 1, status: 'calibrated', pitch_xy: [10, 20] },
    { id: 2, status: 'approximate', pitch_xy: [30, 40] },
    { id: 3, status: 'unavailable', pitch_xy: null },
  ] };
  assert.deepEqual(visibleTacticalPoints(rec, true).map((p) => p.id), [1, 2]);
  assert.deepEqual(visibleTacticalPoints(rec, false).map((p) => p.id), [1]);
});
