// Canvas overlay drawing for tracking boxes. Colours match colors.js / overlay_renderer.py.
import { COLORS, colorForPerson } from './colors.js';

/**
 * Draw one processed frame record onto a canvas covering the video display.
 * @param {CanvasRenderingContext2D} ctx
 * @param {object|null} record  expanded frame record from /frames
 * @param {{ scaleX: number, scaleY: number, showIds?: boolean, showTeams?: boolean }} opts
 *   scale maps ORIGINAL video pixels -> canvas pixels
 */
export function drawOverlay(ctx, record, opts = {}) {
  const { scaleX = 1, scaleY = 1, showIds = true, showTeams = true } = opts;
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!record) return;

  for (const p of record.people || []) {
    const box = p.box;
    if (!box || box.length < 4) continue;
    const [x1, y1, x2, y2] = box;
    const sx1 = x1 * scaleX, sy1 = y1 * scaleY, sx2 = x2 * scaleX, sy2 = y2 * scaleY;
    const color = colorForPerson(p);
    const lw = Math.max(2, Math.round(2 * Math.min(scaleX, scaleY)));

    // Corner brackets (same idea as the Python renderer)
    const bw = Math.min(14 * Math.min(scaleX, scaleY), (sx2 - sx1) * 0.35, (sy2 - sy1) * 0.35);
    ctx.strokeStyle = COLORS.OUTLINE;
    ctx.lineWidth = lw + 2;
    strokeBrackets(ctx, sx1, sy1, sx2, sy2, bw);
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    strokeBrackets(ctx, sx1, sy1, sx2, sy2, bw);

    if (showIds) {
      const label = [
        p.role === 'goalkeeper' ? 'GK' : p.role === 'referee' ? 'REF' : '',
        `#${p.id}`,
        showTeams && p.team && p.team !== 'UNKNOWN' ? p.team.replace('TEAM_', 'T') : '',
        p.ambiguous ? '?' : '',
      ].filter(Boolean).join(' ');
      const fs = Math.max(11, Math.round(12 * Math.min(scaleX, scaleY)));
      ctx.font = `600 ${fs}px system-ui, sans-serif`;
      const tw = ctx.measureText(label).width + 8;
      const th = fs + 6;
      const lx = sx1, ly = Math.max(0, sy1 - th - 2);
      ctx.fillStyle = 'rgba(0,0,0,0.65)';
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = color;
      ctx.fillText(label, lx + 4, ly + fs);
    }
  }

  // Ball
  const ball = record.ball;
  if (ball && ball.xy) {
    const [bx, by] = ball.xy;
    const x = bx * scaleX, y = by * scaleY;
    const r = Math.max(5, 7 * Math.min(scaleX, scaleY));
    ctx.beginPath();
    if (ball.status === 'predicted') {
      ctx.strokeStyle = COLORS.BALL;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (ball.status === 'lost') {
      // draw nothing for lost
    } else {
      ctx.fillStyle = COLORS.BALL;
      ctx.strokeStyle = COLORS.OUTLINE;
      ctx.lineWidth = 2;
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

function strokeBrackets(ctx, x1, y1, x2, y2, arm) {
  ctx.beginPath();
  // top-left
  ctx.moveTo(x1, y1 + arm); ctx.lineTo(x1, y1); ctx.lineTo(x1 + arm, y1);
  // top-right
  ctx.moveTo(x2 - arm, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + arm);
  // bottom-left
  ctx.moveTo(x1, y2 - arm); ctx.lineTo(x1, y2); ctx.lineTo(x1 + arm, y2);
  // bottom-right
  ctx.moveTo(x2 - arm, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - arm);
  ctx.stroke();
}
