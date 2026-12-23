import { describe, expect, it, vi } from 'vitest';
import { computeViewportTransform, renderMinimapCanvas } from '@/windows/minimapCanvas';
import { EMPTY_OVERRIDES, type MinimapFishingTour } from '@/windows/minimapTypes';

function makeMockCtx() {
  return {
    save: vi.fn(),
    restore: vi.fn(),
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    drawImage: vi.fn(),
    beginPath: vi.fn(),
    closePath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    rect: vi.fn(),
    clip: vi.fn(),
    stroke: vi.fn(),
    fill: vi.fn(),
    setLineDash: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    fillText: vi.fn(),
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
  } as unknown as CanvasRenderingContext2D;
}

describe('minimapCanvas overlay enhancements', () => {
  it('autoZoomFollow adjusts scale dynamically to frame player and target', () => {
    const pose = { x: 100, y: 100, yaw_deg: 0, sigma_xy: 4, sigma_yaw: 2, confidence: 0.9, source: 'test' };
    const closeVp = computeViewportTransform(320, 260, 800, 600, 'follow', 1.2, pose, true, [130, 120]);
    const farVp = computeViewportTransform(320, 260, 800, 600, 'follow', 1.2, pose, true, [380, 320]);
    expect(closeVp.scale).toBeGreaterThan(farVp.scale);
  });

  it('renders fused base layers and fishing tour cleanly without errors', () => {
    const ctx = makeMockCtx();
    const fakePano = { complete: true, naturalWidth: 800, naturalHeight: 600 } as HTMLImageElement;
    const fakeCache = { complete: true, naturalWidth: 800, naturalHeight: 600 } as HTMLImageElement;
    const tour: MinimapFishingTour = {
      tour_points: [
        { x: 100, y: 120, yaw_deg: 45, sweep_deg: 60, status: 'visited' },
        { x: 200, y: 140, yaw_deg: 90, sweep_deg: 50, status: 'current' },
        { x: 260, y: 210, yaw_deg: 180, status: 'pending' },
      ],
      current_index: 1,
      visited_indices: [0],
      target_xy: [200, 140],
      heading_deg: 82,
      reanchored_seq: 2,
    };

    const vp = renderMinimapCanvas({
      ctx,
      cssW: 320,
      cssH: 260,
      dpr: 2,
      panoImg: fakePano,
      cacheImg: fakeCache,
      baseLayer: 'fused',
      worldW: 800,
      worldH: 600,
      viewMode: 'follow',
      zoom: 1.2,
      autoZoomFollow: true,
      displayPose: { x: 160, y: 130, yaw_deg: 82, sigma_xy: 3.5, sigma_yaw: 2, confidence: 0.9, source: 'test' },
      trees: [],
      overrides: EMPTY_OVERRIDES,
      currentPath: [],
      remainingRouteIds: [],
      currentTargetId: null,
      targetPoint: null,
      fishingTour: tour,
      draftRect: null,
      pulsePhase: 1.0,
    });

    expect(vp.scale).toBeGreaterThan(0);
    expect((ctx.drawImage as unknown as ReturnType<typeof vi.fn>).mock.calls.length).toBe(2);
    expect((ctx.fillText as unknown as ReturnType<typeof vi.fn>).mock.calls.some((c) => c[0] === '2')).toBe(true);
  });

  it('renders cleanly when fishingTour is absent', () => {
    const ctx = makeMockCtx();
    const vp = renderMinimapCanvas({
      ctx,
      cssW: 320,
      cssH: 260,
      dpr: 1,
      panoImg: null,
      cacheImg: null,
      baseLayer: 'cache',
      worldW: 800,
      worldH: 600,
      viewMode: 'overview',
      zoom: 1.0,
      displayPose: null,
      trees: [],
      overrides: EMPTY_OVERRIDES,
      currentPath: [],
      remainingRouteIds: [],
      currentTargetId: null,
      fishingTour: null,
      draftRect: null,
      pulsePhase: 0,
    });
    expect(vp.worldW).toBe(800);
    expect(vp.worldH).toBe(600);
  });
});
