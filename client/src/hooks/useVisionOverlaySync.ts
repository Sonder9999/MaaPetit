/** 同步游戏画面内透明视觉叠加层开关与显示选项到 Rust overlay/vision.rs。 */
import { useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { isTauri } from '@/utils/paths';
import {
  DEFAULT_VISION_OVERLAY_OPTIONS,
  type VisionOverlayOptions,
} from '@/windows/visionTypes';

export function useVisionOverlaySync(
  options: Partial<VisionOverlayOptions>,
  ready = true,
): void {
  const enabled = Boolean(options.enabled);
  const showYoloBoxes = options.showYoloBoxes ?? DEFAULT_VISION_OVERLAY_OPTIONS.showYoloBoxes;
  const showNavGuides = options.showNavGuides ?? DEFAULT_VISION_OVERLAY_OPTIONS.showNavGuides;
  const showBackpackSlots = options.showBackpackSlots ?? DEFAULT_VISION_OVERLAY_OPTIONS.showBackpackSlots;
  const opacity = options.opacity ?? DEFAULT_VISION_OVERLAY_OPTIONS.opacity;

  useEffect(() => {
    if (!ready || !isTauri()) return;
    void invoke('sync_vision_overlay', {
      options: {
        enabled,
        showYoloBoxes,
        showNavGuides,
        showBackpackSlots,
        opacity,
      },
    }).catch((err) => {
      console.warn('[VisionOverlay] sync_vision_overlay failed:', err);
    });
  }, [ready, enabled, showYoloBoxes, showNavGuides, showBackpackSlots, opacity]);
}
