// Team / role colours. IDENTICAL to src/overlay_renderer.py (BGR there, RGB here): tests/test_frontend_foundation.py checks the parity.
export const COLORS = {
  TEAM_1: '#962346',      // burgundy
  TEAM_2: '#f0f0f0',      // white
  UNKNOWN: '#a5a5a5',     // team not determined
  GOALKEEPER: '#64c85a',
  REFEREE: '#28dcff',     // cyan
  BALL: '#ffdc3c',
  OUTLINE: '#141414',
};
export function colorForPerson(p) {
  if (!p) return COLORS.UNKNOWN;
  if (p.role === 'referee') return COLORS.REFEREE;
  if (p.role === 'goalkeeper') return COLORS.GOALKEEPER;
  return COLORS[p.team] || COLORS.UNKNOWN;
}
export const teamClass = (t) => (t === 'TEAM_1' ? 't1' : t === 'TEAM_2' ? 't2' : 'unknown');
