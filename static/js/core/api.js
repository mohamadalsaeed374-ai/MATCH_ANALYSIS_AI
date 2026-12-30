// Thin client for the local JSON API (see docs/API.md). No business logic lives here: it only transports requests and normalises errors.
export class ApiError extends Error {
  constructor({ status = 0, code = 'error', message = 'Request failed', hint = '', network = false } = {}) {
    super(message); this.name = 'ApiError'; this.status = status; this.code = code; this.hint = hint; this.network = network;
  }
}
const MUTATING = new Set(['POST', 'PUT', 'DELETE', 'PATCH']);

async function request(method, path, { json, headers = {}, signal, timeoutMs = 30000 } = {}) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort('timeout'), timeoutMs);
  if (signal) signal.addEventListener('abort', () => ctl.abort(signal.reason), { once: true });
  const init = { method, headers: { Accept: 'application/json', ...headers }, signal: ctl.signal };
  if (MUTATING.has(method)) init.headers['X-MAI-Client'] = '1';          // required by the backend for every mutating request
  if (json !== undefined) { init.headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(json); }
  let res;
  try { res = await fetch(path, init); }
  catch (e) {
    clearTimeout(timer);
    if (ctl.signal.aborted) throw new ApiError({ code: ctl.signal.reason === 'timeout' ? 'timeout' : 'aborted', message: ctl.signal.reason === 'timeout' ? 'The request timed out.' : 'The request was cancelled.' });
    throw new ApiError({ network: true, code: 'network', message: 'Cannot reach the local MATCH ANALYSIS AI server.', hint: 'Check that the application is still running in its terminal window.' });
  }
  clearTimeout(timer);
  let body = null;
  if ((res.headers.get('content-type') || '').includes('application/json')) {
    try { body = await res.json(); } catch { throw new ApiError({ status: res.status, code: 'bad_json', message: 'The server sent an unreadable response.' }); }
  }
  if (!res.ok) {
    const e = (body && body.error) || {};
    throw new ApiError({ status: res.status, code: e.code || `http_${res.status}`, message: e.message || `Server error (${res.status})`, hint: e.hint || '' });
  }
  return body;
}

export const api = {
  get: (p, o) => request('GET', p, o), post: (p, json, o) => request('POST', p, { ...o, json }),
  put: (p, json, o) => request('PUT', p, { ...o, json }), del: (p, o) => request('DELETE', p, o),
};

const att = (attack) => (attack ? `?attack=${encodeURIComponent(attack)}` : '');

/**
 * Upload a file with real progress via XMLHttpRequest.
 * The backend requires Content-Length and the raw bytes; fetch does not expose upload progress reliably.
 * @param {File} file
 * @param {{ onProgress?: (pct: number, loaded: number, total: number) => void, signal?: AbortSignal }} [opts]
 * @returns {Promise<object>} video metadata (201)
 */
export function uploadFile(file, { onProgress, signal } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const name = encodeURIComponent(file.name || 'video.mp4');
    xhr.open('POST', `/api/upload?filename=${name}`);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('X-MAI-Client', '1');
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.timeout = 0; // large files; no artificial timeout

    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable || !onProgress) return;
      onProgress(Math.min(100, (ev.loaded / ev.total) * 100), ev.loaded, ev.total);
    };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText || 'null'); } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      const e = (body && body.error) || {};
      reject(new ApiError({ status: xhr.status, code: e.code || `http_${xhr.status}`, message: e.message || `Upload failed (${xhr.status})`, hint: e.hint || '' }));
    };
    xhr.onerror = () => reject(new ApiError({ network: true, code: 'network', message: 'Cannot reach the local MATCH ANALYSIS AI server.', hint: 'Check that the application is still running in its terminal window.' }));
    xhr.ontimeout = () => reject(new ApiError({ code: 'timeout', message: 'The upload timed out.' }));
    xhr.onabort = () => reject(new ApiError({ code: 'aborted', message: 'The upload was cancelled.' }));

    if (signal) {
      if (signal.aborted) { xhr.abort(); return; }
      signal.addEventListener('abort', () => xhr.abort(), { once: true });
    }
    xhr.send(file);
  });
}

// Named endpoints (the ones the foundation needs; Stage 3 adds the rest HERE, so every URL lives in one place).
export const endpoints = {
  system: () => api.get('/api/system'),
  /** Stage 3.9 pre-run system check. deep=true also loads the YOLO model (slow). */
  prerun: (deep = false) => api.get(`/api/prerun${deep ? '?deep=1' : ''}`),
  settings: () => api.get('/api/settings'),
  matches: () => api.get('/api/matches'),
  match: (id) => api.get(`/api/matches/${id}`),
  stats: (id, attack) => api.get(`/api/matches/${id}/stats${att(attack)}`),
  insights: (id, attack) => api.get(`/api/matches/${id}/insights${att(attack)}`),
  jobs: () => api.get('/api/jobs'),
  job: (id) => api.get(`/api/jobs/${id}`),
  cancelJob: (id) => api.post(`/api/jobs/${id}/cancel`),
  pauseJob: (id) => api.post(`/api/jobs/${id}/pause`),
  resumeJob: (id) => api.post(`/api/jobs/${id}/resume`),
  videos: () => api.get('/api/videos'),
  video: (id) => api.get(`/api/videos/${id}`),
  deleteVideo: (id) => api.del(`/api/videos/${id}`),
  analyze: (videoId, options) => api.post('/api/analyze', { video_id: videoId, options: options || {} }),
  upload: uploadFile,
  pitchLandmarks: ({ pitchLength, pitchWidth } = {}) => {
    const q = new URLSearchParams();
    if (pitchLength != null) q.set('pitch_length', String(pitchLength));
    if (pitchWidth != null) q.set('pitch_width', String(pitchWidth));
    const qs = q.toString();
    return api.get(`/api/pitch/landmarks${qs ? `?${qs}` : ''}`);
  },
  calibrationCheck: (body) => api.post('/api/calibration/check', body),
  videoCalibration: (id) => api.get(`/api/videos/${encodeURIComponent(id)}/calibration`),
  saveVideoCalibration: (id, body) => api.put(`/api/videos/${encodeURIComponent(id)}/calibration`, body),
  /** Still-frame JPEG URL for a video (used by the calibration canvas). */
  videoFrameUrl: (id, index = 0, maxWidth = 1280) =>
    `/api/videos/${id}/frame?index=${encodeURIComponent(index)}&max_width=${encodeURIComponent(maxWidth)}`,
  videoFileUrl: (id) => `/api/videos/${id}/file`,
  frames: (matchId, { start = 0, end, step = 1, limit = 600 } = {}) => {
    const q = new URLSearchParams();
    q.set('start', String(start));
    if (end != null) q.set('end', String(end));
    q.set('step', String(step));
    q.set('limit', String(limit));
    return api.get(`/api/matches/${matchId}/frames?${q}`);
  },
  frameAt: (matchId, idx) => api.get(`/api/matches/${matchId}/frame/${idx}`),
  trajectory: (matchId, role, id) =>
    api.get(`/api/matches/${matchId}/trajectory?role=${encodeURIComponent(role)}&id=${encodeURIComponent(id)}`),
  calibration: (matchId) => api.get(`/api/matches/${matchId}/calibration`),
  heatmap: (matchId, params = {}) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v != null && v !== '') q.set(k, String(v));
    const qs = q.toString();
    return api.get(`/api/matches/${matchId}/heatmap${qs ? `?${qs}` : ''}`);
  },
  heatmapPngUrl: (matchId, params = {}) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v != null && v !== '') q.set(k, String(v));
    const qs = q.toString();
    return `/api/matches/${matchId}/heatmap.png${qs ? `?${qs}` : ''}`;
  },
  possession: (matchId, bins = 18) => api.get(`/api/matches/${matchId}/possession?bins=${encodeURIComponent(bins)}`),
  passes: (matchId, attack = '') => api.get(`/api/matches/${matchId}/passes${attack ? `?attack=${encodeURIComponent(attack)}` : ''}`),
  exportJsonUrl: (id) => `/api/matches/${id}/export.json`,
  exportPlayersUrl: (id) => `/api/matches/${id}/export/players.csv`,
  exportPassesUrl: (id) => `/api/matches/${id}/export/passes.csv`,
  exportTrajectoriesUrl: (id) => `/api/matches/${id}/export/trajectories.csv`,
  reportHtmlUrl: (id) => `/api/matches/${id}/report.html`,
  annotatedUrl: (id) => `/api/matches/${id}/annotated.mp4`,
  requestAnnotated: (id) => api.post(`/api/matches/${id}/annotated`),
  getSettings: () => api.get('/api/settings'),
  putSettings: (patch) => api.put('/api/settings', patch),
};
