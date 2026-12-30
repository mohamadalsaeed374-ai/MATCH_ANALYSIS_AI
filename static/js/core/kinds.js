// The four evidence levels every statistic carries. Mirrors src/metric_types.py (measured | estimated | low_confidence | unavailable).
export const KINDS = ['measured', 'estimated', 'low_confidence', 'unavailable'];
export const KIND_LABEL = { measured: 'MEASURED', estimated: 'ESTIMATED', low_confidence: 'LOW CONFIDENCE', unavailable: 'UNAVAILABLE', info: 'INFO' };
export const KIND_HELP = {
  measured: 'Computed directly from calibrated tracked positions (no inference about events).',
  estimated: 'Inferred from temporal evidence (for example possession or passes).',
  low_confidence: 'An estimate backed by weak evidence: shown, but flagged.',
  unavailable: 'Cannot be computed from the data. The value is empty (an em dash), never zero.',
  info: 'Information, not a statistic.',
};
export const kindLabel = (k) => KIND_LABEL[k] || 'UNKNOWN';
export const kindHelp = (k) => KIND_HELP[k] || '';
export const isKind = (k) => KINDS.includes(k);
// A metric record is unavailable when its kind says so OR it carries no value. A missing record is unavailable too (never 0).
export const isUnavailable = (rec) => !rec || rec.kind === 'unavailable' || rec.value === null || rec.value === undefined;
