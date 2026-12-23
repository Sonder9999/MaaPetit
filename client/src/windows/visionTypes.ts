/** 透明穿透游戏画面视觉叠加层类型定义（与 Rust commands/overlay/vision.rs 及 Python debug_hud.py 对齐）。 */

export interface VisionOverlayBox {
  x: number;
  y: number;
  w: number;
  h: number;
  label?: string;
  category?: string;
  score?: number | null;
  color?: string | null;
  dashed?: boolean;
}

export interface VisionOverlayWaypoint {
  target_x: number;
  target_y: number;
  origin_x?: number | null;
  origin_y?: number | null;
  label?: string;
  distance?: number | null;
  collision_warning?: boolean;
  warning_text?: string;
}

export interface VisionOverlayBackpackSlot {
  x: number;
  y: number;
  w: number;
  h: number;
  index?: number;
  name?: string;
  state?: string;
  confidence?: number | null;
}

export interface VisionOverlayFrame {
  seq: number;
  ts_ms: number;
  source_w: number;
  source_h: number;
  ttl_ms: number;
  clear: boolean;
  headline: string;
  status: string;
  boxes: VisionOverlayBox[];
  waypoint: VisionOverlayWaypoint | null;
  backpack_slots: VisionOverlayBackpackSlot[];
  backpack_summary: string;
}

export interface VisionOverlayOptions {
  enabled: boolean;
  showYoloBoxes: boolean;
  showNavGuides: boolean;
  showBackpackSlots: boolean;
  opacity: number;
}

export const DEFAULT_VISION_OVERLAY_OPTIONS: VisionOverlayOptions = {
  enabled: false,
  showYoloBoxes: true,
  showNavGuides: true,
  showBackpackSlots: true,
  opacity: 0.92,
};
