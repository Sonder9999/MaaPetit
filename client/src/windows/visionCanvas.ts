/** 游戏画面内透明穿透视觉叠加层 Canvas 渲染器（纯函数，支持真实游戏客户区坐标系等比映射）。 */
import type {
  VisionOverlayBackpackSlot,
  VisionOverlayBox,
  VisionOverlayFrame,
  VisionOverlayOptions,
  VisionOverlayWaypoint,
} from './visionTypes';

export interface VisionRenderInput {
  ctx: CanvasRenderingContext2D;
  cssW: number;
  cssH: number;
  dpr: number;
  frame: VisionOverlayFrame | null;
  options: VisionOverlayOptions;
  nowMs: number;
  pulsePhase: number;
}

export interface VisionCoordTransform {
  scaleX: number;
  scaleY: number;
  sourceW: number;
  sourceH: number;
}

const CATEGORY_COLORS: Record<string, string> = {
  fish_shadow: '#38bdf8',
  bobber: '#facc15',
  charge_ring: '#fb923c',
  tree: '#4ade80',
  flower: '#f472b6',
  collision: '#f87171',
  obstacle: '#f87171',
  backpack: '#a78bfa',
  default: '#22d3ee',
};

const BACKPACK_STATE_COLORS: Record<string, string> = {
  matched: '#34d399',
  scanning: '#38bdf8',
  selected: '#facc15',
  empty: '#94a3b8',
  unknown: '#fb923c',
};

/** 计算源坐标系（游戏截图分辨率）到叠加层 CSS 画布的线性缩放因子。 */
export function computeVisionTransform(
  cssW: number,
  cssH: number,
  sourceW: number,
  sourceH: number,
): VisionCoordTransform {
  const safeSrcW = Math.max(1, sourceW || cssW || 1);
  const safeSrcH = Math.max(1, sourceH || cssH || 1);
  return {
    scaleX: cssW / safeSrcW,
    scaleY: cssH / safeSrcH,
    sourceW: safeSrcW,
    sourceH: safeSrcH,
  };
}

export function mapVisionPoint(
  x: number,
  y: number,
  tf: VisionCoordTransform,
): [number, number] {
  return [x * tf.scaleX, y * tf.scaleY];
}

export function mapVisionRect(
  x: number,
  y: number,
  w: number,
  h: number,
  tf: VisionCoordTransform,
): [number, number, number, number] {
  return [x * tf.scaleX, y * tf.scaleY, w * tf.scaleX, h * tf.scaleY];
}

export function isVisionFrameExpired(
  frame: VisionOverlayFrame | null,
  nowMs: number,
): boolean {
  if (!frame || frame.clear) return true;
  if (frame.ts_ms <= 0 || frame.ttl_ms <= 0) return false;
  return nowMs - frame.ts_ms > frame.ttl_ms;
}

function resolveBoxColor(box: VisionOverlayBox): string {
  if (box.color && box.color.trim().length > 0) return box.color.trim();
  const cat = (box.category || '').trim().toLowerCase();
  return CATEGORY_COLORS[cat] || CATEGORY_COLORS.default;
}

function drawLabelPill(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  accent: string,
): void {
  if (!text) return;
  ctx.save();
  ctx.font = '600 11px "Noto Sans SC", system-ui, sans-serif';
  const metrics = ctx.measureText(text);
  const padX = 5;
  const pillW = Math.ceil(metrics.width) + padX * 2;
  const pillH = 17;
  const drawX = Math.max(2, x);
  const drawY = Math.max(2, y - pillH - 2);

  ctx.fillStyle = 'rgba(15, 23, 42, 0.84)';
  ctx.fillRect(drawX, drawY, pillW, pillH);
  ctx.fillStyle = accent;
  ctx.fillRect(drawX, drawY, 2.5, pillH);
  ctx.fillStyle = '#f8fafc';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(text, drawX + padX + 1, drawY + pillH * 0.5 + 0.5);
  ctx.restore();
}

function drawDetectionBox(
  ctx: CanvasRenderingContext2D,
  box: VisionOverlayBox,
  tf: VisionCoordTransform,
): void {
  const [sx, sy, sw, sh] = mapVisionRect(box.x, box.y, box.w, box.h, tf);
  if (sw < 1 || sh < 1) return;
  const color = resolveBoxColor(box);
  const cat = (box.category || '').trim().toLowerCase();

  ctx.save();
  if (cat === 'charge_ring') {
    const cx = sx + sw * 0.5;
    const cy = sy + sh * 0.5;
    const rx = Math.max(4, sw * 0.5);
    const ry = Math.max(4, sh * 0.5);
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (box.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
  } else {
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.75)';
    ctx.lineWidth = 3.5;
    ctx.strokeRect(sx, sy, sw, sh);

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    if (box.dashed) ctx.setLineDash([5, 4]);
    ctx.strokeRect(sx, sy, sw, sh);

    // 边角高光刻度，提升亮/暗游戏场景可读性。
    const corner = Math.max(4, Math.min(12, Math.min(sw, sh) * 0.25));
    ctx.setLineDash([]);
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(sx, sy + corner);
    ctx.lineTo(sx, sy);
    ctx.lineTo(sx + corner, sy);
    ctx.moveTo(sx + sw - corner, sy);
    ctx.lineTo(sx + sw, sy);
    ctx.lineTo(sx + sw, sy + corner);
    ctx.moveTo(sx + sw, sy + sh - corner);
    ctx.lineTo(sx + sw, sy + sh);
    ctx.lineTo(sx + sw - corner, sy + sh);
    ctx.moveTo(sx + corner, sy + sh);
    ctx.lineTo(sx, sy + sh);
    ctx.lineTo(sx, sy + sh - corner);
    ctx.stroke();
  }

  const scoreSuffix =
    typeof box.score === 'number' && Number.isFinite(box.score)
      ? ` ${Math.round(box.score * 100)}%`
      : '';
  const caption = `${(box.label || box.category || '').trim()}${scoreSuffix}`.trim();
  if (caption) {
    drawLabelPill(ctx, sx, sy, caption, color);
  }
  ctx.restore();
}

function drawWaypointOverlay(
  ctx: CanvasRenderingContext2D,
  wp: VisionOverlayWaypoint,
  tf: VisionCoordTransform,
  cssW: number,
  cssH: number,
  pulsePhase: number,
): void {
  const [tx, ty] = mapVisionPoint(wp.target_x, wp.target_y, tf);
  const [ox, oy] =
    typeof wp.origin_x === 'number' && typeof wp.origin_y === 'number'
      ? mapVisionPoint(wp.origin_x, wp.origin_y, tf)
      : [cssW * 0.5, cssH * 0.54];
  const color = wp.collision_warning ? '#f87171' : '#38bdf8';

  ctx.save();
  // 航点连线与箭头
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.78)';
  ctx.lineWidth = 4.4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(tx, ty);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.setLineDash(wp.collision_warning ? [7, 5] : []);
  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  ctx.setLineDash([]);

  const angle = Math.atan2(ty - oy, tx - ox);
  const headLen = 12;
  ctx.fillStyle = color;
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.85)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(tx, ty);
  ctx.lineTo(tx - headLen * Math.cos(angle - Math.PI / 6), ty - headLen * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(tx - headLen * Math.cos(angle + Math.PI / 6), ty - headLen * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // 目标脉冲环
  const pulseR = 10 + Math.sin(pulsePhase * 1.4) * 3;
  ctx.beginPath();
  ctx.arc(tx, ty, pulseR, 0, Math.PI * 2);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.stroke();

  const parts: string[] = [];
  if (wp.label) parts.push(wp.label);
  if (typeof wp.distance === 'number' && Number.isFinite(wp.distance)) {
    parts.push(`${wp.distance.toFixed(1)}m`);
  }
  if (wp.collision_warning && wp.warning_text) {
    parts.push(wp.warning_text);
  }
  if (parts.length > 0) {
    drawLabelPill(ctx, tx + 10, ty - 4, parts.join(' | '), color);
  }
  ctx.restore();
}

function drawBackpackSlot(
  ctx: CanvasRenderingContext2D,
  slot: VisionOverlayBackpackSlot,
  tf: VisionCoordTransform,
): void {
  const [sx, sy, sw, sh] = mapVisionRect(slot.x, slot.y, slot.w, slot.h, tf);
  if (sw < 2 || sh < 2) return;
  const state = (slot.state || 'scanning').trim().toLowerCase();
  const color = BACKPACK_STATE_COLORS[state] || BACKPACK_STATE_COLORS.scanning;

  ctx.save();
  ctx.fillStyle = state === 'selected' ? 'rgba(250, 204, 21, 0.16)' : 'rgba(15, 23, 42, 0.14)';
  ctx.fillRect(sx, sy, sw, sh);
  ctx.strokeStyle = color;
  ctx.lineWidth = state === 'selected' ? 2.2 : 1.4;
  ctx.strokeRect(sx, sy, sw, sh);

  if (typeof slot.index === 'number') {
    ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
    ctx.fillRect(sx + 1, sy + 1, 18, 13);
    ctx.fillStyle = color;
    ctx.font = '700 9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(slot.index), sx + 10, sy + 8);
  }

  if (slot.name) {
    const conf =
      typeof slot.confidence === 'number' && Number.isFinite(slot.confidence)
        ? ` ${Math.round(slot.confidence * 100)}%`
        : '';
    drawLabelPill(ctx, sx, sy + sh + 18, `${slot.name}${conf}`, color);
  }
  ctx.restore();
}

/** 渲染单帧游戏画面内透明视觉叠加层；帧过期或 clear=true 时清空画布。 */
export function renderVisionCanvas(input: VisionRenderInput): VisionCoordTransform | null {
  const { ctx, cssW, cssH, dpr, frame, options, nowMs, pulsePhase } = input;
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  if (!options.enabled || isVisionFrameExpired(frame, nowMs) || !frame) {
    ctx.restore();
    return null;
  }

  const tf = computeVisionTransform(cssW, cssH, frame.source_w, frame.source_h);
  ctx.globalAlpha = Math.max(0.2, Math.min(1.0, options.opacity));

  if (options.showBackpackSlots && frame.backpack_slots.length > 0) {
    for (const slot of frame.backpack_slots) {
      drawBackpackSlot(ctx, slot, tf);
    }
  }

  if (options.showYoloBoxes && frame.boxes.length > 0) {
    for (const box of frame.boxes) {
      drawDetectionBox(ctx, box, tf);
    }
  }

  if (options.showNavGuides && frame.waypoint) {
    drawWaypointOverlay(ctx, frame.waypoint, tf, cssW, cssH, pulsePhase);
  }

  ctx.restore();
  return tf;
}
