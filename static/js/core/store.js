// Application state + loading. Views read state and subscribe to topics; they never fetch the shared data themselves.
import { endpoints, ApiError } from './api.js';

const LS = { match: 'mai.matchId', attack: 'mai.attack' };
const ls = { get(k) { try { return window.localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { v == null ? window.localStorage.removeItem(k) : window.localStorage.setItem(k, v); } catch { /* storage unavailable: fine */ } } };

const ACTIVE_STATES = new Set(['queued', 'running', 'paused', 'cancelling']);

export class Store {
  constructor(ep = endpoints) {
    this.ep = ep; this.subs = new Map(); this._sel = 0; this._pollTimer = null;
    this.state = {
      system: null, systemError: null,
      matches: null, matchesError: null,
      matchId: null, meta: null, stats: null, insights: null, matchLoading: false, matchError: null,
      job: null,                // active job (or null)
      jobs: [],                 // recent jobs list
      videos: null, videosError: null,
      upload: null,             // { phase, percent, loaded, total, name, error } while uploading
      attack: ls.get(LS.attack) || '',
    };
  }
  on(topic, fn) { if (!this.subs.has(topic)) this.subs.set(topic, new Set()); this.subs.get(topic).add(fn); return () => this.subs.get(topic).delete(fn); }
  emit(topic) { (this.subs.get(topic) || []).forEach((fn) => { try { fn(this.state); } catch (e) { console.error(e); } }); (this.subs.get('*') || []).forEach((fn) => fn(this.state)); }

  async loadSystem() {
    try { this.state.system = await this.ep.system(); this.state.systemError = null; } catch (e) { this.state.systemError = e; }
    this.emit('system');
  }
  async loadMatches() {
    try { this.state.matches = (await this.ep.matches()).matches; this.state.matchesError = null; } catch (e) { this.state.matchesError = e; this.state.matches = this.state.matches || []; }
    this.emit('matches');
  }
  async loadVideos() {
    try { this.state.videos = (await this.ep.videos()).videos; this.state.videosError = null; } catch (e) { this.state.videosError = e; this.state.videos = this.state.videos || []; }
    this.emit('videos');
  }
  // Loads meta + statistics + insights for one match. Responses from an older selection are ignored (no mixed-up state).
  async selectMatch(id) {
    const my = ++this._sel; const s = this.state;
    s.matchId = id || null; ls.set(LS.match, id || null);
    s.meta = s.stats = s.insights = null; s.matchError = null; s.matchLoading = !!id; this.emit('match');
    if (!id) return;
    try {
      const [m, st, ins] = await Promise.all([this.ep.match(id), this.ep.stats(id, s.attack), this.ep.insights(id, s.attack)]);
      if (my !== this._sel) return;
      s.meta = m; s.stats = st; s.insights = ins.insights;
    } catch (e) { if (my !== this._sel) return; s.matchError = e; }
    s.matchLoading = false; this.emit('match');
  }
  setAttack(attack) { this.state.attack = attack || ''; ls.set(LS.attack, attack || null); if (this.state.matchId) return this.selectMatch(this.state.matchId); this.emit('match'); return Promise.resolve(); }

  async init() {
    await Promise.all([this.loadSystem(), this.loadMatches(), this.loadVideos()]);
    const list = this.state.matches || []; const saved = ls.get(LS.match);
    const pick = list.find((m) => m.id === saved) || list[0] || null;
    await this.selectMatch(pick ? pick.id : null);
    this.startPolling();
  }

  // Light poll of the job list so the status bar and Video view stay truthful about background work.
  startPolling(ms = 2000) {
    if (this._pollTimer) return;
    let inFlight = false;
    const tick = async () => {
      if (inFlight) return;   // never stack overlapping polls when the local server is busy with a GPU job
      inFlight = true;
      try {
        const { jobs } = await this.ep.jobs();
        const prevActive = this.state.job;
        const prevJobs = this.state.jobs || [];
        const nextJobs = jobs.slice(0, 12);
        const active = jobs.find((j) => ACTIVE_STATES.has(j.state)) || null;
        this.state.jobs = nextJobs;
        this.state.job = active;
        const activeChanged = JSON.stringify(active) !== JSON.stringify(prevActive);
        const jobsChanged = JSON.stringify(nextJobs) !== JSON.stringify(prevJobs);
        if (activeChanged) this.emit('job');
        // When an analysis finishes successfully, refresh matches so the new one appears.
        if (prevActive && prevActive.kind === 'analysis' && prevActive.state !== 'complete' && active === null) {
          const finished = jobs.find((j) => j.id === prevActive.id);
          if (finished && finished.state === 'complete' && finished.match_id) {
            await this.loadMatches();
            await this.selectMatch(finished.match_id);
          }
        }
        if (jobsChanged) this.emit('jobs');   // idle polling with no change is silent (no UI/player churn)
      } catch { /* server unreachable: shown by the system status */ }
      finally { inFlight = false; }
    };
    tick(); this._pollTimer = setInterval(tick, ms);
  }
  stopPolling() { clearInterval(this._pollTimer); this._pollTimer = null; }

  // ---- Stage 3.2 actions -------------------------------------------------
  async uploadVideo(file, { signal } = {}) {
    if (!file) throw new ApiError({ code: 'bad_request', message: 'No file selected.' });
    this.state.upload = { phase: 'uploading', percent: 0, loaded: 0, total: file.size, name: file.name, error: null };
    this.emit('upload');
    try {
      const meta = await this.ep.upload(file, {
        signal,
        onProgress: (pct, loaded, total) => {
          this.state.upload = { phase: 'uploading', percent: pct, loaded, total, name: file.name, error: null };
          this.emit('upload');
        },
      });
      this.state.upload = { phase: 'done', percent: 100, loaded: file.size, total: file.size, name: file.name, error: null, video: meta };
      this.emit('upload');
      await this.loadVideos();
      return meta;
    } catch (e) {
      this.state.upload = { phase: 'error', percent: 0, loaded: 0, total: file.size, name: file.name, error: e };
      this.emit('upload');
      throw e;
    }
  }
  clearUpload() { this.state.upload = null; this.emit('upload'); }

  async startAnalysis(videoId, options = {}) {
    const job = await this.ep.analyze(videoId, options);
    this.state.job = job;
    this.state.jobs = [job, ...(this.state.jobs || []).filter((j) => j.id !== job.id)].slice(0, 12);
    this.emit('job'); this.emit('jobs');
    return job;
  }
  async cancelJob(id) {
    const job = await this.ep.cancelJob(id);
    this.state.job = ACTIVE_STATES.has(job.state) ? job : null;
    this.emit('job'); return job;
  }
  async pauseJob(id) {
    const job = await this.ep.pauseJob(id);
    this.state.job = job; this.emit('job'); return job;
  }
  async resumeJob(id) {
    const job = await this.ep.resumeJob(id);
    this.state.job = job; this.emit('job'); return job;
  }
  async deleteVideo(id) {
    await this.ep.deleteVideo(id);
    await this.loadVideos();
  }

  teamName(label) { const n = this.state.meta && this.state.meta.meta.team_names; return (n && n[label]) || (label === 'TEAM_1' ? 'Team 1' : label === 'TEAM_2' ? 'Team 2' : 'Unknown'); }
}
export { ApiError };
