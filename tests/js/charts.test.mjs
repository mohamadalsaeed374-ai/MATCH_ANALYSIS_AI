import test from 'node:test'; import assert from 'node:assert/strict';
import { polar, donutArcs, segmentsWithGaps, scaleLinear, linePath } from '../../static/js/core/charts.js';

const near = (a, b, e = 0.02) => assert.ok(Math.abs(a - b) <= e, `${a} !~ ${b}`);
test('polar: 0 = 12 o\'clock, clockwise', () => { const [x0, y0] = polar(50, 50, 40, 0); near(x0, 50); near(y0, 10); const [x1, y1] = polar(50, 50, 40, Math.PI / 2); near(x1, 90); near(y1, 50); const [x2, y2] = polar(50, 50, 40, Math.PI); near(x2, 50); near(y2, 90); });
test('donut: slices become arcs whose fractions sum to 1', () => {
  const arcs = donutArcs([{ value: 538, color: 'a' }, { value: 462, color: 'b' }]); assert.equal(arcs.length, 2); near(arcs[0].frac, 0.538, 1e-9); near(arcs[0].frac + arcs[1].frac, 1, 1e-9);
  for (const a of arcs) assert.match(a.d, /^M [\d. -]+ A [\d. -]+ L [\d. -]+ A [\d. -]+ Z$/);
});
test('donut: zero, negative, NaN and missing values draw nothing (no phantom slice)', () => {
  assert.deepEqual(donutArcs([]), []); assert.deepEqual(donutArcs([{ value: 0, color: 'a' }]), []); assert.deepEqual(donutArcs([{ value: NaN, color: 'a' }, { value: -3, color: 'b' }, { value: null, color: 'c' }]), []);
  assert.equal(donutArcs([{ value: 5, color: 'a' }, { value: NaN, color: 'b' }, { value: -1, color: 'c' }]).length, 1);
});
test('donut: a single slice is drawn as a full ring', () => { const [a] = donutArcs([{ value: 1, color: 'a' }]); assert.equal(a.frac, 1); assert.equal((a.d.match(/ A /g) || []).length, 4); assert.ok(a.d.endsWith('Z')); });
test('donut: a slice larger than half uses the large-arc flag', () => { assert.match(donutArcs([{ value: 3 }, { value: 1 }])[0].d, / A 40 40 0 1 1 /); assert.match(donutArcs([{ value: 1 }, { value: 3 }])[0].d, / A 40 40 0 0 1 /); });
test('missing values create GAPS, never zeros', () => {
  const pts = [{ x: 0, y: 0.5 }, { x: 1, y: 0.6 }, { x: 2, y: null }, { x: 3, y: undefined }, { x: 4, y: NaN }, { x: 5, y: 0.4 }, { x: 6, y: 0.45 }, { x: 7, y: null }, { x: 8, y: 0.9 }];
  const segs = segmentsWithGaps(pts); assert.deepEqual(segs.map((s) => s.map((p) => p.x)), [[0, 1], [5, 6], [8]]);
  assert.ok(segs.flat().every((p) => Number.isFinite(p.y)), 'no null was turned into a number');
});
test('all-missing series produces no segments; a real zero is kept', () => { assert.deepEqual(segmentsWithGaps([{ x: 0, y: null }, { x: 1, y: null }]), []); assert.deepEqual(segmentsWithGaps([]), []); assert.deepEqual(segmentsWithGaps([{ x: 0, y: 0 }]).map((s) => s.length), [1]); assert.deepEqual(segmentsWithGaps([null, { x: 1, y: 2 }]).length, 1); });
test('scaleLinear and linePath', () => {
  const s = scaleLinear([0, 10], [100, 200]); assert.equal(s(0), 100); assert.equal(s(10), 200); assert.equal(s(5), 150); assert.equal(scaleLinear([5, 5], [0, 10])(5), 5);
  assert.equal(linePath([{ x: 0, y: 0 }, { x: 10, y: 1 }], scaleLinear([0, 10], [0, 100]), scaleLinear([0, 1], [50, 0])), 'M 0 50 L 100 0');
});
