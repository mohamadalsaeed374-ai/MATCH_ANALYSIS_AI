// Top-down pitch drawing helpers (metres -> canvas). Geometry matches pitch_model.py defaults.
import { COLORS } from './colors.js';

const PEN_DEPTH = 16.5, PEN_HALF_W = 20.16;
const GOAL_DEPTH = 5.5, GOAL_HALF_W = 9.16;
const SPOT_DIST = 11.0, CIRCLE_R = 9.15;

/** Map pitch metres (x along length, y across width) to canvas pixels. Origin top-left of pitch. */
export function pitchToCanvas(x, y, L, W, pad, cw, ch) {
  const sx = (cw - 2 * pad) / L;
  const sy = (ch - 2 * pad) / W;
  return [pad + x * sx, pad + y * sy];
}

export function drawPitchSurface(ctx, L, W, pad = 24) {
  const cw = ctx.canvas.width, ch = ctx.canvas.height;
  ctx.clearRect(0, 0, cw, ch);
  // grass
  const grd = ctx.createLinearGradient(0, 0, 0, ch);
  grd.addColorStop(0, '#1a5c34');
  grd.addColorStop(1, '#0f3d22');
  ctx.fillStyle = grd;
  ctx.fillRect(0, 0, cw, ch);

  const line = (x1, y1, x2, y2) => {
    const [a, b] = pitchToCanvas(x1, y1, L, W, pad, cw, ch);
    const [c, d] = pitchToCanvas(x2, y2, L, W, pad, cw, ch);
    ctx.moveTo(a, b); ctx.lineTo(c, d);
  };
  const circle = (cx, cy, r) => {
    const [x, y] = pitchToCanvas(cx, cy, L, W, pad, cw, ch);
    const rx = r * (cw - 2 * pad) / L;
    const ry = r * (ch - 2 * pad) / W;
    ctx.moveTo(x + rx, y);
    ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
  };

  ctx.strokeStyle = 'rgba(255,255,255,0.85)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  // outer
  line(0, 0, L, 0); line(L, 0, L, W); line(L, W, 0, W); line(0, W, 0, 0);
  // halfway
  line(L / 2, 0, L / 2, W);
  // centre circle + spot
  circle(L / 2, W / 2, CIRCLE_R);
  circle(L / 2, W / 2, 0.35);
  // penalty / goal areas both sides
  for (const side of [0, 1]) {
    const sx = (d) => (side === 0 ? d : L - d);
    for (const [depth, hw] of [[PEN_DEPTH, PEN_HALF_W], [GOAL_DEPTH, GOAL_HALF_W]]) {
      line(sx(0), W / 2 - hw, sx(depth), W / 2 - hw);
      line(sx(depth), W / 2 - hw, sx(depth), W / 2 + hw);
      line(sx(depth), W / 2 + hw, sx(0), W / 2 + hw);
    }
    circle(sx(SPOT_DIST), W / 2, 0.3);
  }
  ctx.stroke();
}

/** Pure filter used by the tactical map and the show_approximate_positions setting. */
export function visibleTacticalPoints(record, showApproximate = true) {
  return ((record && record.people) || []).filter((p) => p.pitch_xy && p.status !== 'unavailable' &&
    (showApproximate || p.status !== 'approximate'));
}

/**
 * Draw players and ball from one frame record.
 * Approximate = hollow circle; calibrated = filled; unavailable = skipped.
 */
export function drawTacticalEntities(ctx, record, L, W, pad, { selectedId = null, trail = null, showApproximate = true } = {}) {
  if (!record) return;
  const cw = ctx.canvas.width, ch = ctx.canvas.height;

  // trail first
  if (trail && trail.length > 1) {
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 2;
    let started = false;
    for (const pt of trail) {
      // points: [frame, x_m, y_m, status, uncertainty_m]
      if (pt[1] == null || pt[2] == null || (!showApproximate && pt[3] === 'approximate')) { started = false; continue; }
      const [x, y] = pitchToCanvas(pt[1], pt[2], L, W, pad, cw, ch);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  for (const p of visibleTacticalPoints(record, showApproximate)) {
    const [mx, my] = p.pitch_xy;
    const [x, y] = pitchToCanvas(mx, my, L, W, pad, cw, ch);
    const color = p.role === 'referee' ? COLORS.REFEREE
      : p.role === 'goalkeeper' ? COLORS.GOALKEEPER
      : (COLORS[p.team] || COLORS.UNKNOWN);
    const r = p.id === selectedId ? 8 : 6;
    const approx = p.status === 'approximate';

    // uncertainty halo
    if (p.uncertainty_m && p.uncertainty_m > 0) {
      const ur = p.uncertainty_m * (cw - 2 * pad) / L;
      ctx.beginPath();
      ctx.fillStyle = 'rgba(255,255,255,0.08)';
      ctx.arc(x, y, ur, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    if (approx) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    } else {
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = COLORS.OUTLINE;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    // id label
    ctx.font = '600 10px system-ui, sans-serif';
    ctx.fillStyle = '#fff';
    ctx.fillText(String(p.id), x + r + 3, y + 3);
  }

  const ball = record.ball;
  if (ball && ball.pitch_xy && ball.pitch_status !== 'unavailable' && (showApproximate || ball.pitch_status !== 'approximate')) {
    const [mx, my] = ball.pitch_xy;
    const [x, y] = pitchToCanvas(mx, my, L, W, pad, cw, ch);
    ctx.beginPath();
    if (ball.status === 'predicted') {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = COLORS.BALL;
      ctx.lineWidth = 2;
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.fillStyle = COLORS.BALL;
      ctx.strokeStyle = COLORS.OUTLINE;
      ctx.lineWidth = 1.5;
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}
