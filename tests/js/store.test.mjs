import test from 'node:test'; import assert from 'node:assert/strict';
import { Store } from '../../static/js/core/store.js';
import { ApiError } from '../../static/js/core/api.js';

const deferred = () => { let res, rej; const p = new Promise((a, b) => { res = a; rej = b; }); return { p, res, rej }; };
const META = (id) => ({ meta: { id, team_names: { TEAM_1: 'Reds', TEAM_2: 'Whites' } } });
const mkEp = (over = {}) => ({ system: async () => ({ analysis_possible: true }), matches: async () => ({ matches: [{ id: 'A' }, { id: 'B' }] }), match: async (id) => META(id), stats: async (id, attack) => ({ id, attack }),
  insights: async () => ({ insights: [{ text: 'x' }] }), jobs: async () => ({ jobs: [] }), ...over });
const done = (store) => store.stopPolling();

test('init loads system + matches and opens the newest analysis', async () => {
  const s = new Store(mkEp()); const seen = []; s.on('*', () => seen.push(1)); await s.init(); done(s);
  assert.equal(s.state.matchId, 'A'); assert.equal(s.state.meta.meta.id, 'A'); assert.deepEqual(s.state.stats, { id: 'A', attack: '' }); assert.equal(s.state.matchLoading, false); assert.ok(seen.length >= 4);
});
test('with no analyses nothing is selected and nothing is fabricated', async () => {
  const s = new Store(mkEp({ matches: async () => ({ matches: [] }) })); await s.init(); done(s);
  assert.equal(s.state.matchId, null); assert.equal(s.state.meta, null); assert.equal(s.state.stats, null); assert.deepEqual(s.state.matches, []);
});
test('a slow response for an OLD selection can never overwrite a newer one', async () => {
  const slowA = deferred(); const s = new Store(mkEp({ match: (id) => (id === 'A' ? slowA.p : Promise.resolve(META(id))) }));
  const pa = s.selectMatch('A'); const pb = s.selectMatch('B'); await pb; assert.equal(s.state.matchId, 'B'); assert.equal(s.state.meta.meta.id, 'B');
  slowA.res(META('A')); await pa; assert.equal(s.state.matchId, 'B'); assert.equal(s.state.meta.meta.id, 'B'); assert.equal(s.state.stats.id, 'B'); assert.equal(s.state.matchLoading, false);
});
test('a failing OLD request cannot surface an error on a newer, healthy selection', async () => {
  const slowA = deferred(); const s = new Store(mkEp({ match: (id) => (id === 'A' ? slowA.p : Promise.resolve(META(id))) }));
  const pa = s.selectMatch('A'); await s.selectMatch('B'); slowA.rej(new ApiError({ code: 'boom', message: 'late failure' })); await pa; assert.equal(s.state.matchError, null); assert.equal(s.state.meta.meta.id, 'B');
});
test('API failures are kept as errors, never as empty data', async () => {
  const err = new ApiError({ status: 500, code: 'internal_error', message: 'unexpected' });
  const s = new Store(mkEp({ stats: async () => { throw err; } })); await s.selectMatch('A');
  assert.equal(s.state.matchError, err); assert.equal(s.state.meta, null); assert.equal(s.state.stats, null); assert.equal(s.state.matchLoading, false);
  const s2 = new Store(mkEp({ system: async () => { throw new ApiError({ network: true, code: 'network', message: 'down' }); }, matches: async () => { throw new ApiError({ code: 'x', message: 'y' }); } })); await s2.loadSystem(); await s2.loadMatches();
  assert.equal(s2.state.systemError.network, true); assert.equal(s2.state.system, null); assert.deepEqual(s2.state.matches, []); assert.ok(s2.state.matchesError);
});
test('the attack direction is passed to the backend and reloads the match', async () => {
  const calls = []; const s = new Store(mkEp({ stats: async (id, a) => { calls.push(a); return { id }; } })); await s.selectMatch('A');
  await s.setAttack('TEAM_1:1,TEAM_2:-1'); await s.setAttack(''); assert.deepEqual(calls, ['', 'TEAM_1:1,TEAM_2:-1', '']);
});
test('team names come from the analysis, with honest fallbacks', async () => {
  const s = new Store(mkEp()); assert.equal(s.teamName('TEAM_1'), 'Team 1'); assert.equal(s.teamName('UNKNOWN'), 'Unknown'); await s.selectMatch('A'); assert.equal(s.teamName('TEAM_1'), 'Reds'); assert.equal(s.teamName('TEAM_2'), 'Whites');
});
test('a throwing subscriber cannot break the others', async () => {
  const s = new Store(mkEp()); let ok = 0; const orig = console.error; console.error = () => {}; s.on('match', () => { throw new Error('bad view'); }); s.on('match', () => { ok++; });
  await s.selectMatch('A'); console.error = orig; assert.ok(ok >= 1);
});
test('job polling reports the active job and emits only on change', async () => {
  let jobs = [{ id: 'j', state: 'running', progress: { percent: 10 } }]; const s = new Store(mkEp({ jobs: async () => ({ jobs }) })); let n = 0, nj = 0; s.on('job', () => n++); s.on('jobs', () => nj++);
  s.startPolling(15); await new Promise((r) => setTimeout(r, 60)); assert.equal(s.state.job.id, 'j'); const first = n, firstJobs = nj; await new Promise((r) => setTimeout(r, 60)); assert.equal(n, first, 'no job emit while unchanged'); assert.equal(nj, firstJobs, 'no jobs-list emit while unchanged');
  jobs = [{ id: 'j', state: 'complete', progress: { percent: 100 } }]; await new Promise((r) => setTimeout(r, 60)); assert.equal(s.state.job, null); assert.ok(n > first); s.stopPolling();
});
