import { describe, expect, it, vi } from 'vitest';
import {
  computeVisionTransform,
  isVisionFrameExpired,
  mapVisionPoint,
  mapVisionRect,
  renderVisionCanvas,
} from '@/windows/visionCanvas';
import { DEFAULT_VISION_OVERLAY_OPTIONS, type VisionOverlayFrame } from '@/windows/visionTypes';

function makeMockCtx() {
  return {
    save: vi.fn(),
    restore: vi.fn(),
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    beginPath: vi.fn(),
    closePath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    ellipse: vi.fn(),
    stroke: vi.fn(),
    fill: vi.fn(),
    setLineDash: vi.fn(),
    fillText: vi.fn(),
    measureText: vi.fn(() => ({ width: 48 })),
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineCap: 'butt',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
  } as unknown as CanvasRenderingContext2D;
}

describe('visionCanvas coordinate mapping and rendering', () => {
  it('maps game source coordinates proportionally to overlay canvas', () => {
    const tf = computeVisionTransform(1280, 720, 1920, 1080);
    const [px, py] = mapVisionPoint(960, 540, tf);
    expect(px).toBeCloseTo(640, 3);
    expect(py).toBeCloseTo(360, 3);
    const [rx, ry, rw, rh] = mapVisionRect(192, 108, 384, 216, tf);
    expect([rx, ry, rw, rh]).toEqual([128, 72, 256, 144]);
  });

  it('detects expired and cleared frames accurately', () => {
    const base: VisionOverlayFrame = {
      seq: 1,
      ts_ms: 1000,
      source_w: 1920,
      source_h: 1080,
      ttl_ms: 500,
      clear: false,
      headline: '',
      status: '',
      boxes: [],
      waypoint: null,
      backpack_slots: [],
      backpack_summary: '',
    };
    expect(isVisionFrameExpired(base, 1400)).toBe(false);
    expect(isVisionFrameExpired(base, 1600)).toBe(true);
    expect(isVisionFrameExpired({ ...base, clear: true }, 1100)).toBe(true);
  });

  it('renders boxes, charge rings, waypoint warnings, and backpack slots', () => {
    const ctx = makeMockCtx();
    const frame: VisionOverlayFrame = {
      seq: 3,
      ts_ms: 2000,
      source_w: 1920,
      source_h: 1080,
      ttl_ms: 2500,
      clear: false,
      headline: 'Auto Fishing',
      status: 'Tracking bobber',
      boxes: [
        { x: 400, y: 300, w: 120, h: 80, label: 'fish_shadow', category: 'fish_shadow', score: 0.92 },
        { x: 600, y: 400, w: 64, h: 64, label: 'charge', category: 'charge_ring', score: 0.85 },
      ],
      waypoint: {
        target_x: 1100,
        target_y: 520,
        label: 'Spot 2',
        distance: 4.5,
        collision_warning: true,
        warning_text: 'Cliff',
      },
      backpack_slots: [
        { x: 100, y: 800, w: 64, h: 64, index: 1, name: 'Carp', state: 'matched', confidence: 0.96 },
      ],
      backpack_summary: '1/24',
    };

    const tf = renderVisionCanvas({
      ctx,
      cssW: 1920,
      cssH: 1080,
      dpr: 1.5,
      frame,
      options: { ...DEFAULT_VISION_OVERLAY_OPTIONS, enabled: true },
      nowMs: 2200,
      pulsePhase: 0.5,
    });

    expect(tf).not.toBeNull();
    expect((ctx.strokeRect as unknown as ReturnType<typeof vi.fn>).mock.calls.length).toBeGreaterThan(0);
    expect((ctx.ellipse as unknown as ReturnType<typeof vi.fn>).mock.calls.length).toBeGreaterThan(0);
    expect((ctx.fillText as unknown as ReturnType<typeof vi.fn>).mock.calls.some((c) => String(c[0]).includes('fish_shadow'))).toBe(true);
  });
});
