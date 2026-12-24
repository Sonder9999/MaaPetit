"""两阶段 M 图定位、弱纹理绿线差分直解、地标锚点与统一位置/航向同步入口。

完整吸收 BetterPetitPlanet ``TwoStageMapLocalizer``、``MapPanOdometry``、``MapZoomReader``、
``AtlasRegistration`` 与 ``LandmarkLocalizer``，并收口 MaaPetit 现有分散定位器接口：
- 缩放滑条读数与双帧端点确认（Min/Max）；
- M 图平移里程计与四象限搜索约束（带中心轴缓冲，防对称池塘/雪地跨象限误跳）；
- RGB + 光照无关 Sobel 梯度幅值加权融合配准；
- 16x16 绿色区域加载网格差分直解亚区块偏移，修复雪地/纯草地 ``WeakTexture`` 失败；
- 四向固定海岸/码头地标锚点兜底定位；
- 统一输出 ``MapSyncResult`` 供 ``PoseEstimator2D`` 与上层导航/小地图消费。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import math
from typing import Any, Protocol

import cv2
import numpy as np

from maapetit.agent.img_types import Frame
from .game_cache import WorldGrid
from .map_player_locator import MapPlayerLocateState, locate_map_player

ZONE_SEA = 1


class _CoastGeometryLike(Protocol):
    dock_mask: np.ndarray[Any, Any]
    ocean: np.ndarray[Any, Any]


class _NavHeightLike(Protocol):
    height: np.ndarray[Any, Any]


class TerrainSnapshotLike(Protocol):
    grid: WorldGrid
    shape: tuple[int, int]
    coast_ground: np.ndarray[Any, Any]
    coast_geometry: _CoastGeometryLike
    walkable: np.ndarray[Any, Any]
    land_elevation: np.ndarray[Any, Any]
    nav: _NavHeightLike


TerrainSnapshot = TerrainSnapshotLike

CHUNK_CELLS = 16
ATLAS_DOWNSAMPLE = 0.25
DEFAULT_MIN_SCORE = 0.65
DEFAULT_MIN_PEAK_MARGIN = 0.04
DEFAULT_MIN_TEXTURE_STD = 8.0
DEFAULT_MIN_GRADIENT_MEAN = 3.0
CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM = 0.0225
CN_PERSPECTIVE_ASPECT_Y_OVER_X = 0.895

# 归一化 ROI (x0, y0, x1, y1)
SLIDER_ROI = (0.020, 0.335, 0.055, 0.585)
MAP_BOTTOM_BAR_ROI = (0.060, 0.706, 0.346, 0.769)
REGISTRATION_VIEW_ROI = (0.200, 0.120, 0.800, 0.675)
LOAD_GRID_TOGGLE_UV = (0.892, 0.056)
MAP_CENTER_SCROLL_UV = (0.500, 0.500)

MIN_ZOOM_MAX_FRACTION = 0.05
MAX_ZOOM_MIN_FRACTION = 0.95
TRACK_TOP_NORM_Y = 0.3514
TRACK_BOTTOM_NORM_Y = 0.5202


class MapZoomEndpoint(StrEnum):
    UNKNOWN = "unknown"
    MIN = "min"
    MID = "mid"
    MAX = "max"


@dataclass(frozen=True, slots=True)
class MapZoomReading:
    """M 图左侧缩放滑条读数。"""

    fraction: float | None
    endpoint: MapZoomEndpoint
    bottom_bar_detected: bool


@dataclass(frozen=True, slots=True)
class AtlasSpec:
    """拼接底图与世界栅格的像素比例定义。"""

    pixels_per_cell: float
    grid_col_at_px0: float = 0.0
    grid_row_at_px0: float = 0.0


@dataclass(frozen=True, slots=True)
class MaxZoomProjection:
    """单尺度最大缩放投影参数。"""

    viewport_width: int
    viewport_height: int
    projection_id: str
    atlas_px_per_screen_w: float
    atlas_px_per_screen_h: float
    scale_y_ratio: float = 1.0

    def matches_viewport(self, width: int, height: int) -> bool:
        return (
            self.viewport_width == int(width)
            and self.viewport_height == int(height)
            and math.isfinite(self.atlas_px_per_screen_w)
            and self.atlas_px_per_screen_w > 0.0
            and math.isfinite(self.atlas_px_per_screen_h)
            and self.atlas_px_per_screen_h > 0.0
        )


@dataclass(frozen=True, slots=True)
class MapSearchBounds:
    """由 M 图平移里程计与铭牌 UV 推导的物理象限搜索边界。"""

    min_col: float
    max_col: float
    min_row: float
    max_row: float
    coarse_center: tuple[float, float] | None = None
    quadrant_label: str = "Center"

    @property
    def is_valid(self) -> bool:
        return (
            math.isfinite(self.min_col)
            and math.isfinite(self.max_col)
            and math.isfinite(self.min_row)
            and math.isfinite(self.max_row)
            and self.max_col > self.min_col
            and self.max_row > self.min_row
        )

    def is_constrained(self, width_cells: float, height_cells: float) -> bool:
        return self.is_valid and (
            self.min_col > 0.5
            or self.max_col < width_cells - 0.5
            or self.min_row > 0.5
            or self.max_row < height_cells - 0.5
        )

    def contains(self, col: float, row: float) -> bool:
        return self.min_col <= col <= self.max_col and self.min_row <= row <= self.max_row


@dataclass(frozen=True, slots=True)
class GridDiffLines:
    """同视角开关区域负荷绿线差分提取的两组垂直线与两条水平线。"""

    x0_intercept_norm: float
    x0_slope_per_y: float
    x1_intercept_norm: float
    x1_slope_per_y: float
    y0_norm: float
    y1_norm: float


@dataclass(frozen=True, slots=True)
class PerspectiveGridFit:
    """透视矫正后的 16 格区块局部投影模型。"""

    col0: float
    col_span: float
    x0_intercept_norm: float
    x0_slope_per_y: float
    x1_intercept_norm: float
    x1_slope_per_y: float
    row0: float
    row1: float
    y0_norm: float
    y1_norm: float

    def project(self, anchor_uv: tuple[float, float]) -> tuple[float, float] | None:
        u, v = float(anchor_uv[0]), float(anchor_uv[1])
        x0 = self.x0_intercept_norm + self.x0_slope_per_y * v
        x1 = self.x1_intercept_norm + self.x1_slope_per_y * v
        p_at_y = (x1 - x0) / self.col_span
        x0_y1 = self.x0_intercept_norm + self.x0_slope_per_y * self.y1_norm
        x1_y1 = self.x1_intercept_norm + self.x1_slope_per_y * self.y1_norm
        p_at_y1 = (x1_y1 - x0_y1) / self.col_span
        dy = self.y1_norm - self.y0_norm
        if not math.isfinite(p_at_y) or abs(p_at_y) < 1e-9 or abs(dy) < 1e-9:
            return None
        col = self.col0 + (u - x0) / p_at_y
        row = self.row0 + (self.row1 - self.row0) * ((v - self.y0_norm) / dy) * (p_at_y1 / p_at_y)
        if not (math.isfinite(col) and math.isfinite(row)):
            return None
        return (col, row)


@dataclass(frozen=True, slots=True)
class GridDiffResolveOptions:
    """``try_resolve_from_grid_diff`` 可选参数包。"""

    projection: MaxZoomProjection | None = None
    world_wh: tuple[int, int] | None = None
    is_plausible_cell: Callable[[int, int], bool] | None = None


@dataclass(frozen=True, slots=True)
class AtlasRegistrationRequest:
    """``register_frame_to_atlas`` 的聚合输入参数。"""

    anchor_uv: tuple[float, float]
    nameplate_uv_box: tuple[float, float, float, float] | None = None
    perspective_grid: PerspectiveGridFit | None = None
    prior_cell: tuple[float, float] | None = None
    max_prior_radius_cells: float | None = None
    search_bounds: MapSearchBounds | None = None
    min_score: float = DEFAULT_MIN_SCORE
    min_peak_margin: float = DEFAULT_MIN_PEAK_MARGIN


@dataclass(frozen=True, slots=True)
class AtlasRegistrationResult:
    """Atlas 单帧配准或绿线差分直解结果。"""

    col: float
    row: float
    score: float
    second_peak_margin: float
    error_cells: float
    used_perspective_grid: bool = False
    mode: str = "rgb"


@dataclass(frozen=True, slots=True)
class LandmarkAnchor:
    """固定海岸/码头或场景地标锚点。"""

    name: str
    col: float
    row: float
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class LandmarkObservation:
    """地标匹配观测结果。"""

    col: float
    row: float
    layer: int
    yaw_deg: float | None
    error_cells: float
    score: float
    matched_count: int
    is_unique: bool


@dataclass(frozen=True, slots=True)
class MapSyncResult:
    """统一 M 图位置与航向同步结果，供 ``PoseEstimator2D`` 与 Wave 2 消费。"""

    succeeded: bool
    cell_xy: tuple[float, float] | None = None
    world_xy: tuple[float, float] | None = None
    pano_xy: tuple[float, float] | None = None
    yaw_deg: float | None = None
    yaw_known: bool = False
    confidence: float = 0.0
    error_cells: float = 0.0
    source: str = "none"
    stage_trace: tuple[str, ...] = ()
    quadrant: str = "Center"
    used_perspective_grid: bool = False
    elevation_tier: int | None = None
    z_m: float | None = None
    discovered_name: str = ""
    offscreen_dir: tuple[float, float] | None = None
    message: str = ""


# --------------------------------------------------------------------------------------
# 1. M 图缩放滑条读数（MapZoomReader）
# --------------------------------------------------------------------------------------
def _uv_rect_to_px(width: int, height: int, rect: tuple[float, float, float, float]) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(width, int(round(rect[0] * width))))
    y0 = max(0, min(height, int(round(rect[1] * height))))
    x1 = max(x0, min(width, int(round(rect[2] * width))))
    y1 = max(y0, min(height, int(round(rect[3] * height))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def classify_zoom_endpoint(fraction: float | None) -> MapZoomEndpoint:
    if fraction is None or not math.isfinite(fraction):
        return MapZoomEndpoint.UNKNOWN
    if fraction <= MIN_ZOOM_MAX_FRACTION:
        return MapZoomEndpoint.MIN
    if fraction >= MAX_ZOOM_MIN_FRACTION:
        return MapZoomEndpoint.MAX
    return MapZoomEndpoint.MID


def is_two_frame_min_confirmed(f1: float | None, f2: float | None) -> bool:
    return f1 is not None and f2 is not None and f1 <= MIN_ZOOM_MAX_FRACTION and f2 <= MIN_ZOOM_MAX_FRACTION


def is_two_frame_max_confirmed(f1: float | None, f2: float | None) -> bool:
    return f1 is not None and f2 is not None and f1 >= MAX_ZOOM_MIN_FRACTION and f2 >= MAX_ZOOM_MIN_FRACTION


def estimate_zoom_fraction(frame_bgr: Frame | None) -> float | None:
    """读取左侧黄色缩放滑条上沿并映射至 ``[0.0 (Min), 1.0 (Max)]``。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim != 3:
        return None
    h, w = frame_bgr.shape[:2]
    rect = _uv_rect_to_px(w, h, SLIDER_ROI)
    if rect is None:
        return None
    rx, ry, rw, rh = rect
    sub = frame_bgr[ry : ry + rh, rx : rx + rw]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((15, 90, 75), dtype=np.uint8), np.array((34, 255, 255), dtype=np.uint8))
    min_run = max(4, int(round(w * 0.012)))

    top_row = -1
    for r in range(rh):
        row_px = sub[r].astype(np.int16)
        row_m = mask[r] > 0
        run_start = 0
        for c in range(1, rw + 1):
            similar = c < rw and int(np.max(np.abs(row_px[c] - row_px[run_start]))) <= 2
            if similar:
                continue
            if run_start > 0 and c < rw and (c - run_start) >= min_run and bool(row_m[run_start]):
                if int(np.count_nonzero(row_m[run_start:c])) >= min_run:
                    top_row = r
                    break
            run_start = c
        if top_row >= 0:
            break

    if top_row < 0:
        return None
    ny = (ry + top_row) / float(h)
    frac = (TRACK_BOTTOM_NORM_Y - ny) / (TRACK_BOTTOM_NORM_Y - TRACK_TOP_NORM_Y)
    return max(0.0, min(1.0, frac))


def read_map_zoom(frame_bgr: Frame | None) -> MapZoomReading:
    """读取缩放比例、端点分类及底栏存在性。"""
    frac = estimate_zoom_fraction(frame_bgr)
    bottom_bar = False
    if frame_bgr is not None and frac is not None and frame_bgr.ndim == 3:
        h, w = frame_bgr.shape[:2]
        rect = _uv_rect_to_px(w, h, MAP_BOTTOM_BAR_ROI)
        if rect is not None:
            rx, ry, rw, rh = rect
            hsv = cv2.cvtColor(frame_bgr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
            light = cv2.inRange(hsv, np.array((0, 0, 140), dtype=np.uint8), np.array((180, 95, 255), dtype=np.uint8))
            bottom_bar = (int(cv2.countNonZero(light)) / float(max(1, rw * rh))) >= 0.035
    return MapZoomReading(fraction=frac, endpoint=classify_zoom_endpoint(frac), bottom_bar_detected=bottom_bar)


# --------------------------------------------------------------------------------------
# 2. M 图平移里程计与象限搜索边界（MapPanOdometry）
# --------------------------------------------------------------------------------------
class MapPanOdometry:
    """追踪 M 图从默认岛心出发的平移步进，生成粗略位置先验与象限裁剪边界。"""

    _MIN_ZOOM_CELLS_PER_MS_X = 0.48
    _MIN_ZOOM_CELLS_PER_MS_Y = 0.40
    _MAX_ZOOM_CELLS_PER_MS_X = 0.28
    _MAX_ZOOM_CELLS_PER_MS_Y = 0.26
    _MIN_ZOOM_VIEW_X = 148.0
    _MIN_ZOOM_VIEW_Y = 92.0
    _MAX_ZOOM_VIEW_X = 79.0
    _MAX_ZOOM_VIEW_Y = 49.5

    def __init__(self, width_cells: int, height_cells: int) -> None:
        self.width = max(16, int(width_cells))
        self.height = max(16, int(height_cells))
        self.cam_col = self.width * 0.5
        self.cam_row = self.height * 0.5
        self.net_hold_x_ms = 0
        self.net_hold_y_ms = 0
        self.steps: list[tuple[str, int, bool]] = []

    def record_pan(self, keys: str, hold_ms: int, *, is_max_zoom: bool) -> None:
        ms = int(round(hold_ms))
        key_set = set(keys.upper())
        sx = (1 if "D" in key_set else 0) - (1 if "A" in key_set else 0)
        sy = (1 if "S" in key_set else 0) - (1 if "W" in key_set else 0)
        if ms <= 0 or (sx == 0 and sy == 0):
            return
        self.steps.append((keys.upper(), ms, bool(is_max_zoom)))
        self.net_hold_x_ms += sx * ms
        self.net_hold_y_ms += sy * ms

        diag = 0.78 if (sx != 0 and sy != 0) else 1.0
        rate_x = self._MAX_ZOOM_CELLS_PER_MS_X if is_max_zoom else self._MIN_ZOOM_CELLS_PER_MS_X
        rate_y = self._MAX_ZOOM_CELLS_PER_MS_Y if is_max_zoom else self._MIN_ZOOM_CELLS_PER_MS_Y
        margin_x = min(self.width * 0.12, 18.0)
        margin_y = min(self.height * 0.12, 18.0)
        self.cam_col = max(margin_x, min(self.width - margin_x, self.cam_col + sx * ms * rate_x * diag))
        self.cam_row = max(margin_y, min(self.height - margin_y, self.cam_row + sy * ms * rate_y * diag))

    def estimate_player_cell(
        self,
        anchor_uv: tuple[float, float],
        *,
        is_max_zoom: bool,
        target_center: tuple[float, float] = (0.50, 0.43),
    ) -> tuple[float, float]:
        vw = self._MAX_ZOOM_VIEW_X if is_max_zoom else self._MIN_ZOOM_VIEW_X
        vh = self._MAX_ZOOM_VIEW_Y if is_max_zoom else self._MIN_ZOOM_VIEW_Y
        col = max(0.0, min(self.width - 1.0, self.cam_col + (anchor_uv[0] - target_center[0]) * vw))
        row = max(0.0, min(self.height - 1.0, self.cam_row + (anchor_uv[1] - target_center[1]) * vh))
        return (col, row)

    def build_search_bounds(
        self,
        anchor_uv: tuple[float, float],
        *,
        is_max_zoom: bool,
        target_center: tuple[float, float] = (0.50, 0.43),
    ) -> MapSearchBounds:
        cx, cy = self.width * 0.5, self.height * 0.5
        est = self.estimate_player_cell(anchor_uv, is_max_zoom=is_max_zoom, target_center=target_center)
        dx, dy = est[0] - cx, est[1] - cy
        commit_x = max(8.0, min(15.0, self.width * 0.07))
        commit_y = max(8.0, min(15.0, self.height * 0.07))
        buf_x = max(10.0, min(24.0, self.width * 0.12))
        buf_y = max(10.0, min(24.0, self.height * 0.12))

        min_col, max_col = 0.0, float(self.width)
        min_row, max_row = 0.0, float(self.height)
        h_tag = ""
        v_tag = ""
        if dx <= -commit_x:
            max_col = min(float(self.width), cx + buf_x)
            h_tag = "W"
        elif dx >= commit_x:
            min_col = max(0.0, cx - buf_x)
            h_tag = "E"
        if dy <= -commit_y:
            max_row = min(float(self.height), cy + buf_y)
            v_tag = "N"
        elif dy >= commit_y:
            min_row = max(0.0, cy - buf_y)
            v_tag = "S"
        label = (v_tag + h_tag) or "Center"
        return MapSearchBounds(min_col, max_col, min_row, max_row, coarse_center=est, quadrant_label=label)


def compute_pan_hold_ms(
    error_uv: float,
    *,
    is_vertical: bool,
    is_max_zoom: bool,
    damping: float = 1.0,
    max_hold_ms: int = -1,
) -> int:
    """与 BPP ``TwoStageMapLocalizer.ComputePanHoldMs`` 一致的防过冲平移按键时长。"""
    gain = (190.0 if is_vertical else 280.0) if is_max_zoom else (230.0 if is_vertical else 300.0)
    default_max = 110 if is_max_zoom else 140
    cap = min(max_hold_ms, default_max) if max_hold_ms > 0 else default_max
    min_ms = min(20, cap)
    clamped_d = max(0.25, min(1.0, float(damping)))
    raw = int(round(abs(float(error_uv)) * gain * clamped_d))
    return max(min_ms, min(cap, raw))


# --------------------------------------------------------------------------------------
# 3. Atlas 配准与 16x16 绿色区域加载网格差分直解（AtlasRegistration）
# --------------------------------------------------------------------------------------
def build_aspect_normalized_default_projection(
    viewport_wh: tuple[int, int],
    atlas_spec: AtlasSpec,
) -> MaxZoomProjection:
    """分辨率无关的默认最大缩放投影。"""
    vw, vh = int(viewport_wh[0]), int(viewport_wh[1])
    if vw <= 0 or vh <= 0 or atlas_spec.pixels_per_cell <= 0.0:
        raise ValueError("Invalid viewport or atlas pixels_per_cell.")
    aspect = vw / float(vh)
    px_w = (aspect / CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM) * atlas_spec.pixels_per_cell
    px_h = (1.0 / (CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM * CN_PERSPECTIVE_ASPECT_Y_OVER_X)) * atlas_spec.pixels_per_cell
    return MaxZoomProjection(vw, vh, "cn-aspect-default", px_w, px_h, scale_y_ratio=1.01)


def _find_1d_peaks(profile: Frame, max_peaks: int, min_dist: int) -> list[tuple[int, float]]:
    work = np.asarray(profile, dtype=np.float64).copy()
    n = work.size
    out: list[tuple[int, float]] = []
    for _ in range(max_peaks):
        if n == 0:
            break
        idx = int(np.argmax(work))
        val = float(work[idx])
        if val <= 0.0:
            break
        out.append((idx, val))
        work[max(0, idx - min_dist) : min(n, idx + min_dist + 1)] = 0.0
    return out


def _refine_1d_centroid(profile: Frame, peak_idx: int, radius: int) -> float:
    lo = max(0, peak_idx - radius)
    hi = min(int(profile.size) - 1, peak_idx + radius)
    seg = np.maximum(0.0, np.asarray(profile[lo : hi + 1], dtype=np.float64))
    total = float(seg.sum())
    if total <= 1e-9:
        return float(peak_idx)
    coords = np.arange(lo, hi + 1, dtype=np.float64)
    return float((coords * seg).sum() / total)


def _select_best_pair_pos(positions: Sequence[float], expected_px: float | None) -> tuple[float, float]:
    if len(positions) <= 2 or expected_px is None or expected_px <= 1.0:
        return float(positions[0]), float(positions[1])
    best_pair = (float(positions[0]), float(positions[1]))
    best_err = float("inf")
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            err = abs((positions[j] - positions[i]) - expected_px)
            if err < best_err:
                best_err = err
                best_pair = (float(positions[i]), float(positions[j]))
    return best_pair


def _select_best_peak_pair(peaks: Sequence[tuple[int, float]], expected_px: float | None) -> tuple[tuple[int, float], tuple[int, float]]:
    if len(peaks) <= 2:
        return peaks[0], peaks[1]
    if expected_px is None or expected_px <= 1.0:
        top2 = sorted(sorted(peaks, key=lambda p: p[1], reverse=True)[:2], key=lambda p: p[0])
        return top2[0], top2[1]
    best = (peaks[0], peaks[1])
    best_score = -float("inf")
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            rel_err = abs((peaks[j][0] - peaks[i][0]) - expected_px) / expected_px
            sc = (peaks[i][1] + peaks[j][1]) - rel_err * 20.0
            if sc > best_score:
                best_score = sc
                best = (peaks[i], peaks[j])
    return best


def _fit_col_line(x_field: Frame, peak_x: int, x_roi: tuple[int, int, int, int], img_wh: tuple[int, int]) -> tuple[float, float] | None:
    w, h = img_wh
    rx, ry, _rw, rh = x_roi
    seg_h = max(4, int(round(h * 0.052)))
    step_h = max(4, int(round(h * 0.046)))
    rad = max(3, int(round(w * 0.014)))
    pts_y: list[float] = []
    pts_x: list[float] = []
    for k in range(0, rh - seg_h + 1, step_h):
        prof = x_field[k : k + seg_h, :].mean(axis=0)
        lo = max(0, peak_x - rad)
        hi = min(prof.size - 1, peak_x + rad)
        if float(prof[lo : hi + 1].max()) > 2.0:
            x_pos = _refine_1d_centroid(prof, peak_x, rad) + rx
            y_pos = ry + k + seg_h * 0.5
            pts_y.append(y_pos / float(h))
            pts_x.append(x_pos / float(w))
    if len(pts_y) < 2:
        return None
    slope, intercept = np.polyfit(np.asarray(pts_y), np.asarray(pts_x), 1)
    return float(intercept), float(slope)


def try_extract_grid_diff_lines(
    no_grid_bgr: Frame,
    grid_bgr: Frame,
    *,
    expected_dx_norm: float | None = None,
    expected_dy_norm: float | None = None,
) -> GridDiffLines | None:
    """从同视角（关网格/开网格）帧差中提取 16x16 绿线透视几何。"""
    if no_grid_bgr.size == 0 or grid_bgr.size == 0 or no_grid_bgr.shape != grid_bgr.shape:
        return None
    h, w = no_grid_bgr.shape[:2]
    abs_diff = cv2.absdiff(grid_bgr, no_grid_bgr).astype(np.float32)
    mean_diff = np.clip(abs_diff.mean(axis=2) - 7.0, 0.0, 50.0)

    y_roi = _uv_rect_to_px(w, h, (0.165, 0.119, 0.849, 0.731))
    x_roi = _uv_rect_to_px(w, h, (0.285, 0.125, 0.730, 0.674))
    if y_roi is None or x_roi is None:
        return None

    yx, yy, yw, yh = y_roi
    y_prof = mean_diff[yy : yy + yh, yx : yx + yw].mean(axis=1)
    y_peaks = sorted(
        (p for p in _find_1d_peaks(y_prof, 5, max(4, int(round(h * 0.10)))) if p[1] > 2.5),
        key=lambda p: p[0],
    )
    if len(y_peaks) < 2:
        return None
    rad_y = max(2, int(round(h * 0.009)))
    row_lines = [_refine_1d_centroid(y_prof, p[0], rad_y) + yy for p in y_peaks]
    row0_px, row1_px = _select_best_pair_pos(row_lines, None if expected_dy_norm is None else expected_dy_norm * h)

    xx, xy, xw, xh = x_roi
    x_field = mean_diff[xy : xy + xh, xx : xx + xw].copy()
    band = max(2, int(round(h * 0.011)))
    for ry_px in row_lines:
        r0 = max(0, min(xh, int(round(ry_px - xy - band))))
        r1 = max(0, min(xh, int(round(ry_px - xy + band))))
        if r1 > r0:
            x_field[r0:r1, :] = 0.0

    x_prof = x_field.mean(axis=0)
    x_peaks = sorted(
        (p for p in _find_1d_peaks(x_prof, 5, max(4, int(round(w * 0.088)))) if p[1] > 1.0),
        key=lambda p: p[0],
    )
    if len(x_peaks) < 2:
        return None
    xp0, xp1 = _select_best_peak_pair(x_peaks, None if expected_dx_norm is None else expected_dx_norm * w)
    col0 = _fit_col_line(x_field, xp0[0], x_roi, (w, h))
    col1 = _fit_col_line(x_field, xp1[0], x_roi, (w, h))
    if col0 is None or col1 is None:
        return None
    return GridDiffLines(col0[0], col0[1], col1[0], col1[1], row0_px / float(h), row1_px / float(h))


def try_calibrate_projection_from_grid_diff(
    no_grid_bgr: Frame,
    grid_bgr: Frame,
    atlas_spec: AtlasSpec,
    *,
    reference: MaxZoomProjection | None = None,
) -> MaxZoomProjection | None:
    """利用同视角绿线差分直接标定单尺度 ``MaxZoomProjection``。"""
    if atlas_spec.pixels_per_cell <= 0.0:
        return None
    h, w = no_grid_bgr.shape[:2]
    exp_dx: float | None = None
    exp_dy: float | None = None
    if reference is not None and reference.matches_viewport(w, h):
        exp_dx = (CHUNK_CELLS * atlas_spec.pixels_per_cell) / reference.atlas_px_per_screen_w
        exp_dy = (CHUNK_CELLS * atlas_spec.pixels_per_cell) / (reference.atlas_px_per_screen_h * reference.scale_y_ratio)

    lines = try_extract_grid_diff_lines(no_grid_bgr, grid_bgr, expected_dx_norm=exp_dx, expected_dy_norm=exp_dy)
    if lines is None:
        return None
    mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
    dx = (lines.x1_intercept_norm + lines.x1_slope_per_y * mid_y) - (lines.x0_intercept_norm + lines.x0_slope_per_y * mid_y)
    dy = lines.y1_norm - lines.y0_norm
    if not (math.isfinite(dx) and math.isfinite(dy) and dx > 0.04 and dy > 0.04):
        return None
    if exp_dx is not None and exp_dy is not None:
        if not (0.72 <= dx / exp_dx <= 1.28 and 0.72 <= dy / exp_dy <= 1.28):
            return None
    return MaxZoomProjection(
        viewport_width=w,
        viewport_height=h,
        projection_id="grid-diff-calibrated",
        atlas_px_per_screen_w=(CHUNK_CELLS / dx) * atlas_spec.pixels_per_cell,
        atlas_px_per_screen_h=(CHUNK_CELLS / dy) * atlas_spec.pixels_per_cell,
        scale_y_ratio=1.0,
    )


def _compute_gradient_feature(bgr: Frame) -> Frame:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.GaussianBlur(mag, (3, 3), 0.0)


def _has_sufficient_texture(bgr: Frame) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    std_val = float(np.std(gray))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = float(np.mean(cv2.magnitude(gx, gy)))
    return std_val >= DEFAULT_MIN_TEXTURE_STD and math.isfinite(energy) and energy >= DEFAULT_MIN_GRADIENT_MEAN


def _prepare_work_mats(
    frame_bgr: Frame,
    atlas_bgr: Frame,
    projection: MaxZoomProjection,
    nameplate_box: tuple[float, float, float, float] | None,
) -> tuple[Frame, Frame, tuple[int, int, int, int]] | None:
    fh, fw = frame_bgr.shape[:2]
    vrect = _uv_rect_to_px(fw, fh, REGISTRATION_VIEW_ROI)
    if vrect is None:
        return None
    vx, vy, vw, vh = vrect
    view = frame_bgr[vy : vy + vh, vx : vx + vw].copy()
    if nameplate_box is not None:
        prect = _uv_rect_to_px(fw, fh, nameplate_box)
        if prect is not None:
            px, py, pw, ph = prect
            lx0, ly0 = max(0, px - vx), max(0, py - vy)
            lx1, ly1 = min(vw, px + pw - vx), min(vh, py + ph - vy)
            if lx1 > lx0 and ly1 > ly0:
                mean_bgr = tuple(int(round(v)) for v in view.mean(axis=(0, 1)))
                view[ly0:ly1, lx0:lx1] = mean_bgr

    aw = max(8, int(round(atlas_bgr.shape[1] * ATLAS_DOWNSAMPLE)))
    ah = max(8, int(round(atlas_bgr.shape[0] * ATLAS_DOWNSAMPLE)))
    tw = max(8, int(round((vw / float(fw)) * projection.atlas_px_per_screen_w * ATLAS_DOWNSAMPLE)))
    th = max(8, int(round((vh / float(fh)) * projection.atlas_px_per_screen_h * projection.scale_y_ratio * ATLAS_DOWNSAMPLE)))
    if tw >= aw or th >= ah:
        return None
    work_atlas = cv2.resize(atlas_bgr, (aw, ah), interpolation=cv2.INTER_AREA)
    template = cv2.resize(view, (tw, th), interpolation=cv2.INTER_AREA)
    return work_atlas, template, vrect


def _compute_allowed_score_rect(
    scores_shape: tuple[int, int],
    template_wh: tuple[int, int],
    atlas_spec: AtlasSpec,
    anchor_in_view: tuple[float, float],
    bounds: MapSearchBounds | None,
) -> tuple[int, int, int, int]:
    sh, sw = scores_shape
    if bounds is None or not bounds.is_valid:
        return (0, 0, sw, sh)
    scale = atlas_spec.pixels_per_cell * ATLAS_DOWNSAMPLE
    tw, th = template_wh
    ax, ay = anchor_in_view
    x0 = max(0, int(math.floor((bounds.min_col - atlas_spec.grid_col_at_px0) * scale - ax * tw)))
    x1 = min(sw, int(math.ceil((bounds.max_col - atlas_spec.grid_col_at_px0) * scale - ax * tw)) + 1)
    y0 = max(0, int(math.floor((bounds.min_row - atlas_spec.grid_row_at_px0) * scale - ay * th)))
    y1 = min(sh, int(math.ceil((bounds.max_row - atlas_spec.grid_row_at_px0) * scale - ay * th)) + 1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0)
    return (x0, y0, x1 - x0, y1 - y0)


def _mask_outside_rect(scores: Frame, rect: tuple[int, int, int, int]) -> None:
    rx, ry, rw, rh = rect
    if rw <= 0 or rh <= 0:
        scores[:, :] = -1.0
        return
    if ry > 0:
        scores[:ry, :] = -1.0
    if ry + rh < scores.shape[0]:
        scores[ry + rh :, :] = -1.0
    if rx > 0:
        scores[ry : ry + rh, :rx] = -1.0
    if rx + rw < scores.shape[1]:
        scores[ry : ry + rh, rx + rw :] = -1.0


def _top_two_peaks(scores: Frame, suppress_rad: int) -> tuple[float, float, tuple[int, int]]:
    _, best_val, _, best_loc = cv2.minMaxLoc(scores)
    suppressed = scores.copy()
    bx, by = int(best_loc[0]), int(best_loc[1])
    x0, y0 = max(0, bx - suppress_rad), max(0, by - suppress_rad)
    x1, y1 = min(scores.shape[1], bx + suppress_rad + 1), min(scores.shape[0], by + suppress_rad + 1)
    suppressed[y0:y1, x0:x1] = -1.0
    _, second_val, _, _ = cv2.minMaxLoc(suppressed)
    b_val = float(best_val) if math.isfinite(best_val) else -1.0
    s_val = float(second_val) if math.isfinite(second_val) else -1.0
    return b_val, s_val, (bx, by)


def _eval_bounded_prior(
    scores: Frame,
    allowed: tuple[int, int, int, int],
    prior_px: tuple[int, int],
    rad_cells: float,
    scale_px: float,
) -> tuple[float, float, tuple[int, int]]:
    ax, ay, aw, ah = allowed
    bound_rad = max(8, int(round(rad_cells * scale_px)))
    x0 = max(ax, prior_px[0] - bound_rad)
    y0 = max(ay, prior_px[1] - bound_rad)
    x1 = min(ax + aw, prior_px[0] + bound_rad + 1)
    y1 = min(ay + ah, prior_px[1] + bound_rad + 1)
    if x1 - x0 <= 4 or y1 - y0 <= 4:
        return (-1.0, -1.0, (0, 0))

    local = scores[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist_ratio = np.hypot(xx - prior_px[0], yy - prior_px[1]) / max(1e-6, rad_cells * scale_px)
    valid = np.isfinite(local) & (local > -0.99) & (dist_ratio <= 1.05)
    if not np.any(valid):
        return (-1.0, -1.0, (0, 0))
    rank = np.where(valid, local - 0.08 * (dist_ratio ** 2), -1e9)
    flat_idx = int(np.argmax(rank))
    ry_i, rx_i = divmod(flat_idx, local.shape[1])
    best_raw = float(local[ry_i, rx_i])
    bg_mean = float(local[valid].mean())
    second = min(best_raw - DEFAULT_MIN_PEAK_MARGIN, bg_mean) if (best_raw - bg_mean) >= 0.10 else best_raw
    return (best_raw, second, (x0 + rx_i, y0 + ry_i))


def _evaluate_score_map(
    scores: Frame,
    allowed: tuple[int, int, int, int],
    template_and_anchor: tuple[tuple[int, int], tuple[float, float]],
    atlas_spec: AtlasSpec,
    request: AtlasRegistrationRequest,
) -> tuple[float, float, tuple[int, int]]:
    if allowed[2] <= 0 or allowed[3] <= 0:
        return (-1.0, -1.0, (0, 0))
    (tw, th), anchor_in_view = template_and_anchor
    scale = atlas_spec.pixels_per_cell * ATLAS_DOWNSAMPLE
    if request.prior_cell is not None:
        px = int(round((request.prior_cell[0] - atlas_spec.grid_col_at_px0) * scale - anchor_in_view[0] * tw))
        py = int(round((request.prior_cell[1] - atlas_spec.grid_row_at_px0) * scale - anchor_in_view[1] * th))
        if request.max_prior_radius_cells is not None and request.max_prior_radius_cells > 0.0:
            return _eval_bounded_prior(scores, allowed, (px, py), request.max_prior_radius_cells, scale)
    return _top_two_peaks(scores, max(6, min(tw, th) // 5))


def register_frame_to_atlas(
    frame_bgr: Frame,
    atlas_bgr: Frame,
    atlas_spec: AtlasSpec,
    projection: MaxZoomProjection,
    request: AtlasRegistrationRequest,
) -> AtlasRegistrationResult | None:
    """将最大缩放 M 图帧注册到拼接底图；弱纹理/昼夜色偏时自动启用 RGB+Sobel 梯度融合。"""
    if frame_bgr.size == 0 or atlas_bgr.size == 0 or not projection.matches_viewport(frame_bgr.shape[1], frame_bgr.shape[0]):
        return None
    mats = _prepare_work_mats(frame_bgr, atlas_bgr, projection, request.nameplate_uv_box)
    if mats is None:
        return None
    work_atlas, template, vrect = mats
    if not _has_sufficient_texture(template):
        return None

    vx, vy, vw, vh = vrect
    fh, fw = frame_bgr.shape[:2]
    anchor_in_view = ((request.anchor_uv[0] * fw - vx) / float(vw), (request.anchor_uv[1] * fh - vy) / float(vh))
    rgb_scores = cv2.matchTemplate(work_atlas, template, cv2.TM_CCOEFF_NORMED)
    score_hw = (int(rgb_scores.shape[0]), int(rgb_scores.shape[1]))
    tpl_wh = (int(template.shape[1]), int(template.shape[0]))
    allowed = _compute_allowed_score_rect(score_hw, tpl_wh, atlas_spec, anchor_in_view, request.search_bounds)
    _mask_outside_rect(rgb_scores, allowed)

    best_v, second_v, best_loc = _evaluate_score_map(
        rgb_scores, allowed, (tpl_wh, anchor_in_view), atlas_spec, request
    )
    margin = best_v - second_v
    atlas_w_cells = atlas_bgr.shape[1] / atlas_spec.pixels_per_cell
    atlas_h_cells = atlas_bgr.shape[0] / atlas_spec.pixels_per_cell
    quad_constrained = request.search_bounds is not None and request.search_bounds.is_constrained(atlas_w_cells, atlas_h_cells)

    eff_min = min(request.min_score, 0.58) if (request.prior_cell is not None and request.max_prior_radius_cells is not None) else request.min_score
    eff_margin = min(request.min_peak_margin, 0.025) if best_v >= 0.78 else request.min_peak_margin
    strong_distinct = (best_v >= 0.56 and margin >= 0.18) or (quad_constrained and best_v >= 0.54 and margin >= 0.10)
    accepted = strong_distinct or (best_v >= eff_min and margin >= eff_margin)
    mode = "rgb"
    final_score, final_margin, final_loc = best_v, margin, best_loc

    if not accepted:
        grad_scores = cv2.matchTemplate(
            _compute_gradient_feature(work_atlas), _compute_gradient_feature(template), cv2.TM_CCOEFF_NORMED
        )
        fused = (0.55 * rgb_scores + 0.45 * grad_scores).astype(np.float32)
        _mask_outside_rect(fused, allowed)
        fb, fs, floc = _evaluate_score_map(
            fused, allowed, (tpl_wh, anchor_in_view), atlas_spec, request
        )
        f_margin = fb - fs
        rgb_at = float(rgb_scores[floc[1], floc[0]]) if (0 <= floc[1] < rgb_scores.shape[0] and 0 <= floc[0] < rgb_scores.shape[1]) else -1.0
        has_constraint = quad_constrained or (request.prior_cell is not None and request.max_prior_radius_cells is not None)
        fused_ok = (
            ((fb >= 0.60 and f_margin >= 0.04 and rgb_at >= 0.50) or (fb >= 0.48 and f_margin >= 0.06 and rgb_at >= 0.30) or (fb >= 0.44 and f_margin >= 0.14 and rgb_at >= 0.28))
            if has_constraint
            else ((fb >= 0.66 and f_margin >= 0.05 and rgb_at >= 0.54) or (fb >= 0.58 and f_margin >= 0.08 and rgb_at >= 0.40))
        )
        if not fused_ok:
            return None
        final_score, final_margin, final_loc, mode = max(fb, rgb_at), f_margin, floc, "rgb_grad_fused"

    if request.perspective_grid is not None:
        proj_pt = request.perspective_grid.project(request.anchor_uv)
        if proj_pt is not None:
            return AtlasRegistrationResult(proj_pt[0], proj_pt[1], final_score, final_margin, 0.35, True, mode)

    atlas_x = (final_loc[0] + anchor_in_view[0] * template.shape[1]) / ATLAS_DOWNSAMPLE
    atlas_y = (final_loc[1] + anchor_in_view[1] * template.shape[0]) / ATLAS_DOWNSAMPLE
    col = atlas_spec.grid_col_at_px0 + atlas_x / atlas_spec.pixels_per_cell
    row = atlas_spec.grid_row_at_px0 + atlas_y / atlas_spec.pixels_per_cell
    return AtlasRegistrationResult(col, row, final_score, final_margin, 0.60, False, mode)


def try_resolve_from_grid_diff(
    frame_pair: tuple[Frame, Frame],
    atlas_bgr: Frame,
    atlas_spec: AtlasSpec,
    request: AtlasRegistrationRequest,
    options: GridDiffResolveOptions | None = None,
) -> AtlasRegistrationResult | None:
    """弱纹理雪地/纯草地直解：从 16x16 绿线差分锁定亚区块偏移，再在象限/先验内投票定区块。"""
    no_grid_bgr, grid_bgr = frame_pair
    opts = GridDiffResolveOptions() if options is None else options
    proj = opts.projection or try_calibrate_projection_from_grid_diff(no_grid_bgr, grid_bgr, atlas_spec)
    if proj is None:
        proj = build_aspect_normalized_default_projection((no_grid_bgr.shape[1], no_grid_bgr.shape[0]), atlas_spec)
    exp_dx = (CHUNK_CELLS * atlas_spec.pixels_per_cell) / proj.atlas_px_per_screen_w
    exp_dy = (CHUNK_CELLS * atlas_spec.pixels_per_cell) / (proj.atlas_px_per_screen_h * proj.scale_y_ratio)
    lines = try_extract_grid_diff_lines(no_grid_bgr, grid_bgr, expected_dx_norm=exp_dx, expected_dy_norm=exp_dy)
    if lines is None:
        return None
    rel_fit = PerspectiveGridFit(
        0.0, float(CHUNK_CELLS), lines.x0_intercept_norm, lines.x0_slope_per_y,
        lines.x1_intercept_norm, lines.x1_slope_per_y, 0.0, float(CHUNK_CELLS), lines.y0_norm, lines.y1_norm,
    )
    rel = rel_fit.project(request.anchor_uv)
    mats = None if rel is None else _prepare_work_mats(no_grid_bgr, atlas_bgr, proj, request.nameplate_uv_box)
    if rel is None or mats is None:
        return None

    work_atlas, template, vrect = mats
    vx, vy, vw, vh = vrect
    fh, fw = no_grid_bgr.shape[:2]
    anchor_in_view = ((request.anchor_uv[0] * fw - vx) / float(vw), (request.anchor_uv[1] * fh - vy) / float(vh))
    rgb_scores = cv2.matchTemplate(work_atlas, template, cv2.TM_CCOEFF_NORMED)
    grad_scores = cv2.matchTemplate(
        _compute_gradient_feature(work_atlas), _compute_gradient_feature(template), cv2.TM_CCOEFF_NORMED
    )
    score_hw = (int(rgb_scores.shape[0]), int(rgb_scores.shape[1]))
    tpl_wh = (int(template.shape[1]), int(template.shape[0]))
    allowed = _compute_allowed_score_rect(score_hw, tpl_wh, atlas_spec, anchor_in_view, request.search_bounds)
    _mask_outside_rect(rgb_scores, allowed)
    _mask_outside_rect(grad_scores, allowed)

    world_w = float(opts.world_wh[0]) if opts.world_wh is not None else (atlas_bgr.shape[1] / atlas_spec.pixels_per_cell)
    world_h = float(opts.world_wh[1]) if opts.world_wh is not None else (atlas_bgr.shape[0] / atlas_spec.pixels_per_cell)
    bounds = _intersect_grid_diff_bounds(world_w, world_h, request)
    cands = (
        _score_chunk_candidates(
            (rgb_scores, grad_scores), allowed, tpl_wh,
            atlas_spec, (rel, bounds, anchor_in_view, request, opts.is_plausible_cell),
        )
        if bounds is not None
        else []
    )
    if not cands:
        return None
    cands.sort(key=lambda c: c[7], reverse=True)
    best = cands[0]
    second = cands[1] if len(cands) > 1 else None
    rank_margin = (best[7] - second[7]) if second is not None else 0.25
    if not _accept_grid_diff_candidate(best, second, rank_margin, request, len(cands)):
        return None

    kx, ky = best[0], best[1]
    fit = PerspectiveGridFit(
        float(kx * CHUNK_CELLS), float(CHUNK_CELLS), lines.x0_intercept_norm, lines.x0_slope_per_y,
        lines.x1_intercept_norm, lines.x1_slope_per_y, float(ky * CHUNK_CELLS), float((ky + 1) * CHUNK_CELLS),
        lines.y0_norm, lines.y1_norm,
    )
    resolved = fit.project(request.anchor_uv)
    if resolved is None:
        return None
    return AtlasRegistrationResult(
        col=resolved[0], row=resolved[1], score=max(best[4], best[6]),
        second_peak_margin=max(0.0, rank_margin),
        error_cells=0.35 if request.prior_cell is not None else 0.45,
        used_perspective_grid=True, mode="grid_diff",
    )


def _intersect_grid_diff_bounds(
    world_w: float,
    world_h: float,
    request: AtlasRegistrationRequest,
) -> tuple[float, float, float, float] | None:
    min_c, max_c, min_r, max_r = 0.0, world_w - 1.0, 0.0, world_h - 1.0
    if request.search_bounds is not None and request.search_bounds.is_valid:
        sb = request.search_bounds
        min_c, max_c = max(min_c, sb.min_col), min(max_c, sb.max_col)
        min_r, max_r = max(min_r, sb.min_row), min(max_r, sb.max_row)
    if request.prior_cell is not None and request.max_prior_radius_cells is not None and request.max_prior_radius_cells > 0.0:
        rad = request.max_prior_radius_cells + 1.0
        min_c, max_c = max(min_c, request.prior_cell[0] - rad), min(max_c, request.prior_cell[0] + rad)
        min_r, max_r = max(min_r, request.prior_cell[1] - rad), min(max_r, request.prior_cell[1] + rad)
    return None if (max_c < min_c or max_r < min_r) else (min_c, max_c, min_r, max_r)


def _score_chunk_candidates(
    score_maps: tuple[Frame, Frame],
    allowed: tuple[int, int, int, int],
    template_wh: tuple[int, int],
    atlas_spec: AtlasSpec,
    ctx: tuple[Any, ...],
) -> list[tuple[int, int, float, float, float, float, float, float, float]]:
    rgb_scores, grad_scores = score_maps
    rel, (min_c, max_c, min_r, max_r), anchor_in_view, request, is_plausible = ctx
    ax, ay, aw, ah = allowed
    scale = atlas_spec.pixels_per_cell * ATLAS_DOWNSAMPLE
    tw, th = template_wh
    kx_min, kx_max = int(math.ceil((min_c - rel[0]) / CHUNK_CELLS)), int(math.floor((max_c - rel[0]) / CHUNK_CELLS))
    ky_min, ky_max = int(math.ceil((min_r - rel[1]) / CHUNK_CELLS)), int(math.floor((max_r - rel[1]) / CHUNK_CELLS))
    out: list[tuple[int, int, float, float, float, float, float, float, float]] = []
    for ky in range(ky_min, ky_max + 1):
        cand_r = ky * CHUNK_CELLS + rel[1]
        if not (min_r <= cand_r <= max_r):
            continue
        for kx in range(kx_min, kx_max + 1):
            cand_c = kx * CHUNK_CELLS + rel[0]
            if not (min_c <= cand_c <= max_c):
                continue
            dist_prior = math.hypot(cand_c - request.prior_cell[0], cand_r - request.prior_cell[1]) if request.prior_cell is not None else float("nan")
            if request.prior_cell is not None and request.max_prior_radius_cells is not None and dist_prior > request.max_prior_radius_cells + 1.0:
                continue
            tx = int(round((cand_c - atlas_spec.grid_col_at_px0) * scale - anchor_in_view[0] * tw))
            ty = int(round((cand_r - atlas_spec.grid_row_at_px0) * scale - anchor_in_view[1] * th))
            x0, y0 = max(ax, tx - 2), max(ay, ty - 2)
            x1, y1 = min(ax + aw, tx + 3), min(ay + ah, ty + 3)
            if x1 <= x0 or y1 <= y0:
                continue
            rgb_m = float(np.max(rgb_scores[y0:y1, x0:x1]))
            grad_m = float(np.max(grad_scores[y0:y1, x0:x1]))
            fused = 0.55 * rgb_m + 0.45 * grad_m
            rank = fused
            if request.prior_cell is not None:
                nd = dist_prior / max(8.0, request.max_prior_radius_cells or 16.0)
                rank -= 0.06 * nd * nd
            elif request.search_bounds is not None and request.search_bounds.coarse_center is not None:
                cc = request.search_bounds.coarse_center
                rank -= 0.03 * min(1.0, math.hypot(cand_c - cc[0], cand_r - cc[1]) / 64.0)
            if is_plausible is not None and not is_plausible(int(round(cand_c)), int(round(cand_r))):
                rank -= 0.18
            out.append((kx, ky, cand_c, cand_r, rgb_m, grad_m, fused, rank, dist_prior))
    return out


def _accept_grid_diff_candidate(
    best: tuple[int, int, float, float, float, float, float, float, float],
    second: tuple[int, int, float, float, float, float, float, float, float] | None,
    rank_margin: float,
    request: AtlasRegistrationRequest,
    cand_count: int,
) -> bool:
    rgb_m, grad_m, fused, dist_prior = float(best[4]), float(best[5]), float(best[6]), float(best[8])
    if request.prior_cell is not None:
        prior_rad = float(request.max_prior_radius_cells or 16.0)
        single_close = cand_count == 1 and dist_prior <= min(prior_rad, 10.5) and (fused >= 0.22 or rgb_m >= 0.22 or grad_m >= 0.25)
        multi_clear = (fused >= 0.28 or rgb_m >= 0.30 or grad_m >= 0.30) and (
            second is None or rank_margin >= 0.025 or (dist_prior <= 6.5 and fused >= float(second[6]) - 0.03)
        )
        return bool(single_close or multi_clear)
    return bool((fused >= 0.34 or (rgb_m >= 0.35 and grad_m >= 0.28)) and (second is None or rank_margin >= 0.035))


# --------------------------------------------------------------------------------------
# 4. 固定海岸/码头地标锚点与 LandmarkLocalizer
# --------------------------------------------------------------------------------------
def extract_coast_dock_landmarks(snapshot: TerrainSnapshot) -> tuple[LandmarkAnchor, ...]:
    """从 ``TerrainSnapshot`` 提取四向固定海岸极值锚点与南码头中心锚点。"""
    land = snapshot.coast_ground != ZONE_SEA
    ys, xs = np.nonzero(land)
    if ys.size == 0:
        return ()
    min_r, max_r = int(ys.min()), int(ys.max())
    min_c, max_c = int(xs.min()), int(xs.max())
    mid_r, mid_c = 0.5 * (min_r + max_r), 0.5 * (min_c + max_c)

    anchors: list[LandmarkAnchor] = []
    quad_specs = (
        ("coast_nw", (ys <= mid_r) & (xs <= mid_c), -1.0, -1.0),
        ("coast_ne", (ys <= mid_r) & (xs >= mid_c), 1.0, -1.0),
        ("coast_sw", (ys >= mid_r) & (xs <= mid_c), -1.0, 1.0),
        ("coast_se", (ys >= mid_r) & (xs >= mid_c), 1.0, 1.0),
    )
    for name, q_mask, sx, sy in quad_specs:
        if np.any(q_mask):
            qy, qx = ys[q_mask], xs[q_mask]
            idx = int(np.argmax(sx * qx + sy * qy))
            anchors.append(LandmarkAnchor(name=name, col=float(qx[idx]), row=float(qy[idx]), weight=1.0))

    dock_ys, dock_xs = np.nonzero(snapshot.coast_geometry.dock_mask)
    if dock_ys.size > 0:
        anchors.append(
            LandmarkAnchor(
                name="south_dock",
                col=float(dock_xs.mean()),
                row=float(dock_ys.mean()),
                weight=2.0,
            )
        )
    return tuple(anchors)


class LandmarkLocalizer:
    """地标锚点定位器（要求唯一地标组合且重投影误差与置信度达标）。"""

    def __init__(
        self,
        matcher: Callable[[Frame, tuple[LandmarkAnchor, ...], tuple[float, float] | None], LandmarkObservation | None],
        *,
        max_error_cells: float = 1.0,
        min_score: float = 0.75,
    ) -> None:
        self._matcher = matcher
        self.max_error_cells = float(max_error_cells)
        self.min_score = float(min_score)

    def locate(
        self,
        frame_bgr: Frame,
        landmarks: Sequence[LandmarkAnchor],
        *,
        prior_cell: tuple[float, float] | None = None,
        snapshot: TerrainSnapshot | None = None,
    ) -> LandmarkObservation | None:
        if not landmarks or frame_bgr.size == 0:
            return None
        obs = self._matcher(frame_bgr, tuple(landmarks), prior_cell)
        if obs is None or not obs.is_unique or obs.matched_count <= 0:
            return None
        if not (math.isfinite(obs.error_cells) and 0.0 <= obs.error_cells <= self.max_error_cells):
            return None
        if not (math.isfinite(obs.score) and obs.score >= self.min_score):
            return None
        if snapshot is not None:
            r, c = int(round(obs.row)), int(round(obs.col))
            rows, cols = snapshot.shape
            if not (0 <= r < rows and 0 <= c < cols) or not bool(snapshot.walkable[r, c]):
                return None
        return obs


# --------------------------------------------------------------------------------------
# 5. 统一位置与航向同步入口（UnifiedMapPositionSync）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SyncFrameInput:
    """``UnifiedMapPositionSync.sync_from_frame`` 的聚合输入。"""

    frame_bgr: Frame
    grid_frame_bgr: Frame | None = None
    target_name: str | None = None
    prior_cell: tuple[float, float] | None = None
    max_prior_radius_cells: float | None = None
    search_bounds: MapSearchBounds | None = None
    horizontal_scale: float = 1.0


class UnifiedMapPositionSync:
    """收口 M 图铭牌/橙箭头检测、Atlas 弱纹理配准、绿线差分直解与地标兜底的统一入口。"""

    def __init__(
        self,
        atlas_bgr: Frame,
        atlas_spec: AtlasSpec,
        *,
        snapshot: TerrainSnapshot | None = None,
        world_grid: WorldGrid | None = None,
        landmark_localizer: LandmarkLocalizer | None = None,
    ) -> None:
        self.atlas_bgr = atlas_bgr
        self.atlas_spec = atlas_spec
        self.snapshot = snapshot
        self.world_grid = snapshot.grid if snapshot is not None else (world_grid or WorldGrid())
        self.landmark_localizer = landmark_localizer
        self.landmarks = extract_coast_dock_landmarks(snapshot) if snapshot is not None else ()
        self._projections: dict[tuple[int, int], MaxZoomProjection] = {}

    def _resolve_projection(self, frame_bgr: Frame, grid_frame_bgr: Frame | None) -> MaxZoomProjection:
        key = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        ref = self._projections.get(key) or build_aspect_normalized_default_projection(key, self.atlas_spec)
        if grid_frame_bgr is not None:
            cal = try_calibrate_projection_from_grid_diff(frame_bgr, grid_frame_bgr, self.atlas_spec, reference=ref)
            if cal is not None:
                self._projections[key] = cal
                return cal
        self._projections[key] = ref
        return ref

    def _is_plausible_cell(self, col: int, row: int) -> bool:
        if self.snapshot is None:
            return True
        rows, cols = self.snapshot.shape
        if not (0 <= row < rows and 0 <= col < cols):
            return False
        return not bool(self.snapshot.coast_geometry.ocean[row, col])

    def _build_success_result(
        self,
        reg: AtlasRegistrationResult,
        yaw_deg: float | None,
        discovered_name: str,
        stages: list[str],
        quadrant: str,
    ) -> MapSyncResult:
        col, row = reg.col, reg.row
        wx, wz = self.world_grid.continuous_cell_to_world(col, row)
        px = (col - self.atlas_spec.grid_col_at_px0) * self.atlas_spec.pixels_per_cell
        py = (row - self.atlas_spec.grid_row_at_px0) * self.atlas_spec.pixels_per_cell

        tier: int | None = None
        z_m: float | None = None
        if self.snapshot is not None:
            ir = max(0, min(self.snapshot.shape[0] - 1, int(round(row))))
            ic = max(0, min(self.snapshot.shape[1] - 1, int(round(col))))
            tier = int(self.snapshot.land_elevation[ir, ic])
            nav_h = float(self.snapshot.nav.height[ir, ic])
            z_m = round(nav_h, 3) if math.isfinite(nav_h) else round(tier * 0.6, 3)

        return MapSyncResult(
            succeeded=True,
            cell_xy=(round(col, 3), round(row, 3)),
            world_xy=(round(wx, 3), round(wz, 3)),
            pano_xy=(round(px, 2), round(py, 2)),
            yaw_deg=yaw_deg,
            yaw_known=yaw_deg is not None,
            confidence=round(float(reg.score), 4),
            error_cells=round(float(reg.error_cells), 3),
            source=f"atlas_{reg.mode}",
            stage_trace=tuple(stages),
            quadrant=quadrant,
            used_perspective_grid=reg.used_perspective_grid,
            elevation_tier=tier,
            z_m=z_m,
            discovered_name=discovered_name,
            message="ok",
        )

    def sync_from_frame(self, req: SyncFrameInput) -> MapSyncResult:
        """执行单帧/双帧统一位置与航向同步（铭牌检测 -> Atlas 配准 -> 绿线差分直解 -> 地标兜底）。"""
        stages: list[str] = ["frame_in"]
        quadrant = req.search_bounds.quadrant_label if req.search_bounds is not None else "Center"
        frame = req.frame_bgr
        if frame.size == 0 or frame.ndim != 3:
            return MapSyncResult(succeeded=False, stage_trace=tuple(stages), quadrant=quadrant, message="empty_frame")

        mpl = locate_map_player(
            frame,
            target_name=req.target_name,
            enable_global_fallback=True,
            horizontal_scale=req.horizontal_scale,
        )
        det = mpl.primary
        if det is None:
            return self._try_landmark_fallback(req, None, stages, quadrant)
        if mpl.state == MapPlayerLocateState.OFF_SCREEN and det.white_arrow is not None:
            stages.append("offscreen_white_arrow")
            return MapSyncResult(
                succeeded=False,
                source="offscreen_white_arrow",
                stage_trace=tuple(stages),
                quadrant=quadrant,
                discovered_name=str(det.name_text or ""),
                offscreen_dir=det.white_arrow.direction_vec,
                message="player_offscreen",
            )

        stages.append("player_detected")
        fh, fw = frame.shape[:2]
        fx, fy = det.effective_foot_pos
        anchor_uv = (fx / float(fw), fy / float(fh))
        plate_uv: tuple[float, float, float, float] | None = None
        if det.nameplate_bbox is not None:
            bx, by, bw, bh = det.nameplate_bbox
            plate_uv = (bx / float(fw), by / float(fh), (bx + bw) / float(fw), (by + bh) / float(fh))
        yaw_deg = det.orange_arrow.compass_heading_deg if det.orange_arrow is not None else None
        discovered = str(det.name_text or "")

        proj = self._resolve_projection(frame, req.grid_frame_bgr)
        reg_req = AtlasRegistrationRequest(
            anchor_uv=anchor_uv,
            nameplate_uv_box=plate_uv,
            prior_cell=req.prior_cell,
            max_prior_radius_cells=req.max_prior_radius_cells,
            search_bounds=req.search_bounds,
        )
        reg = register_frame_to_atlas(frame, self.atlas_bgr, self.atlas_spec, proj, reg_req)
        if reg is not None:
            stages.append(f"registered_{reg.mode}")
            return self._build_success_result(reg, yaw_deg, discovered, stages, quadrant)

        if req.grid_frame_bgr is not None:
            stages.append("weak_texture_grid_diff")
            grid_reg = try_resolve_from_grid_diff(
                (frame, req.grid_frame_bgr),
                self.atlas_bgr,
                self.atlas_spec,
                reg_req,
                GridDiffResolveOptions(
                    projection=proj,
                    world_wh=(self.world_grid.width, self.world_grid.height),
                    is_plausible_cell=self._is_plausible_cell,
                ),
            )
            if grid_reg is not None:
                stages.append("grid_diff_resolved")
                return self._build_success_result(grid_reg, yaw_deg, discovered, stages, quadrant)

        return self._try_landmark_fallback(req, yaw_deg, stages, quadrant)

    def _try_landmark_fallback(
        self,
        req: SyncFrameInput,
        yaw_deg: float | None,
        stages: list[str],
        quadrant: str,
    ) -> MapSyncResult:
        if self.landmark_localizer is not None and self.landmarks:
            stages.append("landmark_fallback")
            obs = self.landmark_localizer.locate(
                req.frame_bgr, self.landmarks, prior_cell=req.prior_cell, snapshot=self.snapshot
            )
            if obs is not None:
                reg = AtlasRegistrationResult(
                    col=obs.col, row=obs.row, score=obs.score,
                    second_peak_margin=0.1, error_cells=obs.error_cells,
                    used_perspective_grid=False, mode="landmark",
                )
                return self._build_success_result(reg, obs.yaw_deg if obs.yaw_deg is not None else yaw_deg, "", stages, quadrant)
        stages.append("failed")
        return MapSyncResult(
            succeeded=False,
            yaw_deg=yaw_deg,
            yaw_known=yaw_deg is not None,
            stage_trace=tuple(stages),
            quadrant=quadrant,
            message="registration_failed",
        )


__all__ = [
    "ATLAS_DOWNSAMPLE",
    "AtlasRegistrationRequest",
    "AtlasRegistrationResult",
    "AtlasSpec",
    "CHUNK_CELLS",
    "GridDiffLines",
    "GridDiffResolveOptions",
    "LOAD_GRID_TOGGLE_UV",
    "LandmarkAnchor",
    "LandmarkLocalizer",
    "LandmarkObservation",
    "MAP_CENTER_SCROLL_UV",
    "MapPanOdometry",
    "MapSearchBounds",
    "MapSyncResult",
    "MapZoomEndpoint",
    "MapZoomReading",
    "MaxZoomProjection",
    "PerspectiveGridFit",
    "SyncFrameInput",
    "UnifiedMapPositionSync",
    "build_aspect_normalized_default_projection",
    "classify_zoom_endpoint",
    "compute_pan_hold_ms",
    "estimate_zoom_fraction",
    "extract_coast_dock_landmarks",
    "is_two_frame_max_confirmed",
    "is_two_frame_min_confirmed",
    "read_map_zoom",
    "register_frame_to_atlas",
    "try_calibrate_projection_from_grid_diff",
    "try_extract_grid_diff_lines",
    "try_resolve_from_grid_diff",
]
