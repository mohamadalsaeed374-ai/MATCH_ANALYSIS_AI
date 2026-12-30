// Pure formatting helpers (no DOM). The unavailable marker is an EM DASH; a null/undefined/NaN value is never shown as 0.
export const DASH = '—';
export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
export const fmtNumber = (v, digits = 1) => (isNum(v) ? v.toFixed(digits) : DASH);
export const fmtInt = (v) => (isNum(v) ? Math.round(v).toLocaleString('en-US') : DASH);
export const fmtPercent = (frac, digits = 0) => (isNum(frac) ? `${(frac * 100).toFixed(digits)}%` : DASH);
export const fmtDuration = (s) => {
  if (!isNum(s) || s < 0) return DASH;
  const t = Math.round(s), h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60, p = (n) => String(n).padStart(2, '0');
  return h ? `${h}:${p(m)}:${p(sec)}` : `${p(m)}:${p(sec)}`;
};
export const fmtBytes = (b) => {
  if (!isNum(b) || b < 0) return DASH;
  const u = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0, v = b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i === 0 ? 0 : 1)} ${u[i]}`;
};
export const fmtFps = (v) => (isNum(v) && v > 0 ? `${Number.isInteger(v) ? v : v.toFixed(2)} fps` : DASH);
export const fmtResolution = (w, h) => (isNum(w) && isNum(h) ? `${w} × ${h}` : DASH);
export const fmtDate = (iso) => { if (!iso) return DASH; const d = new Date(iso); return Number.isNaN(d.getTime()) ? DASH : d.toISOString().slice(0, 16).replace('T', ' ') + ' UTC'; };

// Turns a backend metric record {kind, value, reason?} into display text. Unavailable / null values ALWAYS become the dash.
// `format(value)` renders an available value (default: number with 1 decimal).
export function metricDisplay(rec, format = (v) => fmtNumber(v, 1)) {
  const none = { kind: 'unavailable', text: DASH, reason: (rec && rec.reason) || 'no data', available: false };
  if (!rec || rec.kind === 'unavailable' || rec.value === null || rec.value === undefined) return none;
  const text = format(rec.value);
  if (text === DASH || text == null) return { ...none, reason: rec.reason || 'no usable value' };
  return { kind: rec.kind, text, reason: rec.reason || null, available: true };
}

// Selection helper for display only: the player whose metric is largest. Returns null when none is available.
export function topPlayer(players, pick) {
  let best = null;
  for (const p of Object.values(players || {})) {
    if (p.role !== 'player') continue;
    const v = pick(p);
    if (isNum(v) && (best === null || v > best.value)) best = { player: p, value: v };
  }
  return best;
}
