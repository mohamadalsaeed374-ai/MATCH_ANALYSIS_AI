import test from 'node:test'; import assert from 'node:assert/strict';
import { KINDS, KIND_LABEL, KIND_HELP, kindLabel, kindHelp, isKind, isUnavailable } from '../../static/js/core/kinds.js';
import { ROUTES, DEFAULT_ROUTE, routeById, parseHash } from '../../static/js/core/routes.js';
import { COLORS, colorForPerson, teamClass } from '../../static/js/core/colors.js';
import { ICONS } from '../../static/js/core/icons.js';

test('exactly the four evidence kinds, with readable labels', () => {
  assert.deepEqual(KINDS, ['measured', 'estimated', 'low_confidence', 'unavailable']);
  assert.deepEqual(KINDS.map(kindLabel), ['MEASURED', 'ESTIMATED', 'LOW CONFIDENCE', 'UNAVAILABLE']); assert.equal(kindLabel('nonsense'), 'UNKNOWN');
  for (const k of KINDS) { assert.ok(kindHelp(k).length > 20, k); assert.ok(isKind(k)); } assert.ok(!isKind('info')); assert.match(KIND_HELP.unavailable, /never zero/);
});
test('isUnavailable treats missing records and null values as unavailable, never as zero', () => {
  assert.ok(isUnavailable(null)); assert.ok(isUnavailable(undefined)); assert.ok(isUnavailable({ kind: 'unavailable', value: null })); assert.ok(isUnavailable({ kind: 'measured', value: null }));
  assert.ok(!isUnavailable({ kind: 'measured', value: 0 })); assert.ok(!isUnavailable({ kind: 'estimated', value: { TEAM_1: 1 } }));
});
test('thirteen unique sections with the required titles, in order', () => {
  assert.equal(ROUTES.length, 13); assert.equal(new Set(ROUTES.map((r) => r.id)).size, 13);
  assert.deepEqual(ROUTES.map((r) => r.title), ['Overview', 'Video Analysis', 'Player Tracking', 'Ball Tracking', 'Tactical Pitch', 'Heatmaps', 'Passing Network', 'Possession', 'Player Statistics', 'Reports', 'Settings', 'System Readiness', 'About']);
  for (const r of ROUTES) { assert.ok(r.title && r.icon && r.module && r.sub && [2, 3].includes(r.stage), r.id); assert.ok(r.icon in ICONS, `icon ${r.icon} of ${r.id} must exist`); assert.match(r.module, /^views\/[a-z]+\.js$/); }
});
test('no section is a placeholder any more; the notice view stays only as a fallback', () => {
  assert.deepEqual(ROUTES.filter((x) => x.module === 'views/notice.js').map((x) => x.id), []);
  for (const r of ROUTES.filter((x) => x.module === 'views/notice.js')) { assert.equal(r.stage, 3, r.id); assert.ok(r.will.length >= 2 && r.endpoints.length >= 1, r.id); }
  assert.deepEqual(ROUTES.filter((x) => x.stage === 2).map((x) => x.id), ['overview', 'about']);
});
test('hash parsing falls back to the overview for anything unknown', () => {
  assert.equal(DEFAULT_ROUTE, 'overview'); assert.equal(parseHash('#/heatmaps'), 'heatmaps'); assert.equal(parseHash('#/heatmaps?x=1'), 'heatmaps');
  for (const bad of ['', '#', '#/', '#/nope', '#/../../etc', '#/OVERVIEW', null, undefined, '#/<script>', 'heatmaps']) assert.equal(parseHash(bad), 'overview', String(bad));
  assert.equal(routeById('video').title, 'Video Analysis'); assert.equal(routeById('x'), null);
});
test('colours are valid hex, distinct and map roles/teams correctly', () => {
  for (const [k, v] of Object.entries(COLORS)) assert.match(v, /^#[0-9a-f]{6}$/, k);
  assert.equal(new Set(Object.values(COLORS)).size, Object.keys(COLORS).length);
  assert.equal(colorForPerson({ role: 'player', team: 'TEAM_1' }), COLORS.TEAM_1); assert.equal(colorForPerson({ role: 'player', team: 'TEAM_2' }), COLORS.TEAM_2);
  assert.equal(colorForPerson({ role: 'player', team: 'UNKNOWN' }), COLORS.UNKNOWN); assert.equal(colorForPerson({ role: 'player' }), COLORS.UNKNOWN);
  assert.equal(colorForPerson({ role: 'goalkeeper', team: 'TEAM_1' }), COLORS.GOALKEEPER); assert.equal(colorForPerson({ role: 'referee', team: 'TEAM_2' }), COLORS.REFEREE); assert.equal(colorForPerson(null), COLORS.UNKNOWN);
  assert.deepEqual(['TEAM_1', 'TEAM_2', 'UNKNOWN', 'x'].map(teamClass), ['t1', 't2', 'unknown', 'unknown']);
});
test('every icon is a non-empty list of path strings or [tag, attrs] shapes', () => {
  assert.ok(Object.keys(ICONS).length >= 25);
  for (const [name, shapes] of Object.entries(ICONS)) { assert.ok(Array.isArray(shapes) && shapes.length, name); for (const s of shapes) assert.ok(typeof s === 'string' ? /^[MmLlHhVvCcSsAaZz0-9 .,\-]+$/.test(s) : (Array.isArray(s) && typeof s[0] === 'string' && typeof s[1] === 'object'), `${name}: ${JSON.stringify(s)}`); }
});
