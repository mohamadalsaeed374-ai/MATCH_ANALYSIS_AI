import test from 'node:test'; import assert from 'node:assert/strict';
import { DASH, fmtNumber, fmtInt, fmtPercent, fmtDuration, fmtBytes, fmtFps, fmtResolution, fmtDate, metricDisplay, topPlayer, isNum } from '../../static/js/core/format.js';

test('the unavailable marker is an em dash (U+2014)', () => { assert.equal(DASH, '\u2014'); assert.equal(DASH.length, 1); });
test('null, undefined, NaN, Infinity and strings are NEVER formatted as zero', () => {
  for (const v of [null, undefined, NaN, Infinity, -Infinity, 'x', {}, []]) {
    assert.equal(fmtNumber(v), DASH, String(v)); assert.equal(fmtInt(v), DASH); assert.equal(fmtPercent(v), DASH); assert.equal(fmtDuration(v), DASH); assert.equal(fmtBytes(v), DASH);
  }
});
test('a REAL zero is preserved (it is data, not "unavailable")', () => { assert.equal(fmtNumber(0), '0.0'); assert.equal(fmtInt(0), '0'); assert.equal(fmtPercent(0), '0%'); assert.equal(fmtDuration(0), '00:00'); });
test('numbers', () => { assert.equal(fmtNumber(3.14159, 2), '3.14'); assert.equal(fmtInt(1234567.4), '1,234,567'); assert.equal(fmtPercent(0.5384, 1), '53.8%'); assert.equal(fmtPercent(1), '100%'); });
test('durations', () => { assert.equal(fmtDuration(65), '01:05'); assert.equal(fmtDuration(3661), '1:01:01'); assert.equal(fmtDuration(59.6), '01:00'); assert.equal(fmtDuration(-1), DASH); });
test('bytes, fps, resolution, dates', () => {
  assert.equal(fmtBytes(512), '512 B'); assert.equal(fmtBytes(2048), '2.0 KB'); assert.equal(fmtBytes(5 * 1024 ** 3), '5.0 GB');
  assert.equal(fmtFps(25), '25 fps'); assert.equal(fmtFps(29.97), '29.97 fps'); assert.equal(fmtFps(0), DASH); assert.equal(fmtFps(null), DASH);
  assert.equal(fmtResolution(1280, 720), '1280 \u00d7 720'); assert.equal(fmtResolution(null, 720), DASH);
  assert.equal(fmtDate('2026-11-17T10:05:59Z'), '2026-11-17 10:05 UTC'); assert.equal(fmtDate('garbage'), DASH); assert.equal(fmtDate(null), DASH);
});
test('metricDisplay: unavailable records always become the dash and carry the reason', () => {
  for (const rec of [null, undefined, { kind: 'unavailable', value: null, reason: 'no ball' }, { kind: 'unavailable', value: 5, reason: 'corrupt: value must be ignored' }, { kind: 'measured', value: null }, { kind: 'estimated', value: undefined }]) {
    const d = metricDisplay(rec); assert.equal(d.text, DASH); assert.equal(d.available, false); assert.equal(d.kind, 'unavailable'); assert.ok(d.reason);
  }
  assert.equal(metricDisplay({ kind: 'unavailable', value: null, reason: 'no ball' }).reason, 'no ball');
});
test('metricDisplay: available records keep their kind and value (including a real zero)', () => {
  assert.deepEqual(metricDisplay({ kind: 'measured', value: 12.34 }), { kind: 'measured', text: '12.3', reason: null, available: true });
  assert.equal(metricDisplay({ kind: 'estimated', value: 0 }).text, '0.0'); assert.equal(metricDisplay({ kind: 'low_confidence', value: 0.5, reason: 'weak' }, (v) => fmtPercent(v)).reason, 'weak');
  assert.equal(metricDisplay({ kind: 'measured', value: { a: 1 } }, (v) => fmtInt(v.b)).text, DASH);                // a formatter that cannot render -> dash, never "0"
});
test('topPlayer ignores non-players and missing values', () => {
  const players = { 'player:1': { role: 'player', id: 1, v: 5 }, 'player:2': { role: 'player', id: 2, v: 9 }, 'player:3': { role: 'player', id: 3, v: null }, 'goalkeeper:9': { role: 'goalkeeper', v: 99 }, 'player:4': { role: 'player', v: NaN } };
  assert.equal(topPlayer(players, (p) => p.v).player.id, 2); assert.equal(topPlayer(players, (p) => p.v).value, 9);
  assert.equal(topPlayer({}, (p) => p.v), null); assert.equal(topPlayer(null, (p) => p.v), null); assert.equal(topPlayer({ a: { role: 'player', v: null } }, (p) => p.v), null);
  assert.equal(topPlayer({ a: { role: 'player', v: 0 } }, (p) => p.v).value, 0);                                          // zero is a legitimate maximum
});
test('isNum', () => { assert.ok(isNum(0)); assert.ok(!isNum('0')); assert.ok(!isNum(NaN)); });
