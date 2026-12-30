import test from 'node:test'; import assert from 'node:assert/strict';
import { api, endpoints, ApiError } from '../../static/js/core/api.js';

const jsonRes = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } });
const withFetch = async (impl, fn) => { const orig = globalThis.fetch; globalThis.fetch = impl; try { await fn(); } finally { globalThis.fetch = orig; } };

test('GET returns parsed JSON and does NOT send the mutating-request header', () => withFetch(async (url, init) => { assert.equal(init.method, 'GET'); assert.equal(init.headers['X-MAI-Client'], undefined); return jsonRes({ ok: 1 }); }, async () => { assert.deepEqual(await api.get('/api/health'), { ok: 1 }); }));
test('POST / PUT / DELETE always send X-MAI-Client and JSON bodies', async () => {
  const seen = []; await withFetch(async (url, init) => { seen.push(init); return jsonRes({}); }, async () => { await api.post('/p', { a: 1 }); await api.put('/q', { b: 2 }); await api.del('/r'); });
  assert.ok(seen.every((i) => i.headers['X-MAI-Client'] === '1')); assert.equal(seen[0].body, '{"a":1}'); assert.equal(seen[0].headers['Content-Type'], 'application/json'); assert.equal(seen[2].body, undefined);
});
test('backend errors become ApiError with code, message, hint and status', () => withFetch(async () => jsonRes({ error: { code: 'model_missing', message: 'Real detection is unavailable', hint: 'pip install ...' } }, 409), async () => {
  await assert.rejects(api.post('/api/analyze', {}), (e) => { assert.ok(e instanceof ApiError); assert.deepEqual([e.status, e.code, e.message, e.hint, e.network], [409, 'model_missing', 'Real detection is unavailable', 'pip install ...', false]); return true; });
}));
test('non-JSON error pages (e.g. a proxy) still produce a clear ApiError', () => withFetch(async () => new Response('<html>oops</html>', { status: 502, headers: { 'content-type': 'text/html' } }), async () => {
  await assert.rejects(api.get('/x'), (e) => { assert.equal(e.code, 'http_502'); assert.match(e.message, /502/); return true; });
}));
test('an unreadable JSON body is reported, not swallowed', () => withFetch(async () => new Response('{broken', { status: 200, headers: { 'content-type': 'application/json' } }), async () => {
  await assert.rejects(api.get('/x'), (e) => e.code === 'bad_json');
}));
test('server unreachable -> a network ApiError that tells the user what to check', () => withFetch(async () => { throw new TypeError('Failed to fetch'); }, async () => {
  await assert.rejects(api.get('/x'), (e) => { assert.equal(e.network, true); assert.equal(e.code, 'network'); assert.match(e.hint, /running/); return true; });
}));
test('timeouts and cancellation are distinct errors', async () => {
  const hang = (url, init) => new Promise((_, rej) => init.signal.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError'))));
  await withFetch(hang, async () => { await assert.rejects(api.get('/x', { timeoutMs: 20 }), (e) => e.code === 'timeout'); const c = new AbortController(); const p = api.get('/x', { signal: c.signal, timeoutMs: 5000 }); c.abort('user'); await assert.rejects(p, (e) => e.code === 'aborted'); });
});
test('named endpoints build the documented URLs (attack is URL-encoded, absent when unset)', () => withFetch(async (url) => jsonRes({ url }), async () => {
  assert.equal((await endpoints.stats('m1', 'TEAM_1:1,TEAM_2:-1')).url, '/api/matches/m1/stats?attack=TEAM_1%3A1%2CTEAM_2%3A-1'); assert.equal((await endpoints.stats('m1', '')).url, '/api/matches/m1/stats');
  assert.equal((await endpoints.insights('m1')).url, '/api/matches/m1/insights'); assert.equal((await endpoints.system()).url, '/api/system'); assert.equal((await endpoints.jobs()).url, '/api/jobs'); assert.equal(endpoints.exportJsonUrl('m1'), '/api/matches/m1/export.json');
}));
