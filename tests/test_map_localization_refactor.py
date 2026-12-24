"""Unit tests for M-map localization refactor and unified position sync."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from maapetit.agent.navigation.game_cache import WorldGrid
from maapetit.agent.navigation.map_player_locator_fusion import (
    AtlasRegistrationRequest,
    AtlasSpec,
    GridDiffResolveOptions,
    LandmarkLocalizer,
    LandmarkObservation,
    MapPanOdometry,
    MapZoomEndpoint,
    MaxZoomProjection,
    SyncFrameInput,
    UnifiedMapPositionSync,
    ZONE_SEA,
    compute_pan_hold_ms,
    extract_coast_dock_landmarks,
    is_two_frame_max_confirmed,
    is_two_frame_min_confirmed,
    read_map_zoom,
    register_frame_to_atlas,
    try_calibrate_projection_from_grid_diff,
    try_extract_grid_diff_lines,
    try_resolve_from_grid_diff,
)
from maapetit.agent.navigation.pose_fusion import PoseEstimator2D


@dataclass
class _StubCoastGeometry:
    dock_mask: np.ndarray
    ocean: np.ndarray


@dataclass
class _StubNavHeight:
    height: np.ndarray


@dataclass
class _StubSnapshot:
    grid: WorldGrid
    shape: tuple[int, int]
    coast_ground: np.ndarray
    coast_geometry: _StubCoastGeometry
    walkable: np.ndarray
    land_elevation: np.ndarray
    nav: _StubNavHeight


def _make_stub_snapshot(rows: int = 64, cols: int = 64) -> _StubSnapshot:
    coast_ground = np.full((rows, cols), ZONE_SEA, dtype=np.uint8)
    coast_ground[12:52, 10:54] = 3
    ocean = coast_ground == ZONE_SEA
    dock_mask = np.zeros((rows, cols), dtype=bool)
    dock_mask[52:58, 28:36] = True
    walkable = ~ocean
    land_elevation = np.ones((rows, cols), dtype=np.uint8)
    height = np.full((rows, cols), 1.0, dtype=np.float32)
    return _StubSnapshot(
        grid=WorldGrid(),
        shape=(rows, cols),
        coast_ground=coast_ground,
        coast_geometry=_StubCoastGeometry(dock_mask=dock_mask, ocean=ocean),
        walkable=walkable,
        land_elevation=land_elevation,
        nav=_StubNavHeight(height=height),
    )


def test_map_zoom_reader_and_pan_odometry_quadrant_bounds() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    y_top = int(round(0.3514 * 720))
    frame[y_top : y_top + 10, 30:56] = (40, 210, 240)
    reading = read_map_zoom(frame)
    assert reading.endpoint == MapZoomEndpoint.MAX
    assert is_two_frame_max_confirmed(reading.fraction, 0.99)
    assert is_two_frame_min_confirmed(0.01, 0.04)

    odom = MapPanOdometry(208, 192)
    odom.record_pan("D", 140, is_max_zoom=False)
    odom.record_pan("S", 140, is_max_zoom=False)
    bounds = odom.build_search_bounds((0.55, 0.45), is_max_zoom=True)
    assert bounds.quadrant_label == "SE"
    assert bounds.min_col > 60.0 and bounds.min_row > 50.0
    assert 20 <= compute_pan_hold_ms(0.25, is_vertical=True, is_max_zoom=True) <= 110


def test_atlas_registration_weak_texture_gradient_and_grid_diff_resolution() -> None:
    rng = np.random.default_rng(42)
    atlas = np.full((512, 512, 3), (75, 130, 80), dtype=np.uint8)
    for _ in range(90):
        x0, y0 = int(rng.integers(16, 470)), int(rng.integers(16, 470))
        w0, h0 = int(rng.integers(14, 48)), int(rng.integers(14, 48))
        color = tuple(int(v) for v in rng.integers(40, 230, size=3))
        cv2.rectangle(atlas, (x0, y0), (x0 + w0, y0 + h0), color, -1)
    spec = AtlasSpec(pixels_per_cell=8.0)

    proj = MaxZoomProjection(640, 360, "test", atlas_px_per_screen_w=320.0, atlas_px_per_screen_h=180.0, scale_y_ratio=1.0)
    src_patch = atlas[100:280, 120:440]
    frame = cv2.resize(src_patch, (640, 360), interpolation=cv2.INTER_LINEAR)
    dark_frame = np.clip(frame.astype(np.float32) * 0.55 + 10.0, 0, 255).astype(np.uint8)

    frame_g = cv2.resize(atlas[16:496, 0:512], (640, 360), interpolation=cv2.INTER_LINEAR)
    grid_g = frame_g.copy()
    cv2.line(grid_g, (0, int(0.25 * 360)), (639, int(0.25 * 360)), (40, 240, 40), 2)
    cv2.line(grid_g, (0, int(0.52 * 360)), (639, int(0.52 * 360)), (40, 240, 40), 2)
    cv2.line(grid_g, (int(0.35 * 640), 0), (int(0.35 * 640), 359), (40, 240, 40), 2)
    cv2.line(grid_g, (int(0.55 * 640), 0), (int(0.55 * 640), 359), (40, 240, 40), 2)

    lines = try_extract_grid_diff_lines(frame_g, grid_g)
    assert lines is not None
    assert abs((lines.y1_norm - lines.y0_norm) - 0.27) < 0.02

    cal = try_calibrate_projection_from_grid_diff(frame_g, grid_g, spec)
    assert cal is not None and cal.projection_id == "grid-diff-calibrated"

    req = AtlasRegistrationRequest(anchor_uv=(0.50, 0.50))
    reg = register_frame_to_atlas(dark_frame, atlas, spec, proj, req)
    assert reg is not None
    assert abs(reg.col - 35.0) < 2.0 and abs(reg.row - 23.75) < 2.0

    grid_src = cv2.resize(atlas[0:384, 0:384], (640, 360), interpolation=cv2.INTER_LINEAR)
    grid_on = grid_src.copy()
    cv2.line(grid_on, (0, int(round(360 / 3.0))), (639, int(round(360 / 3.0))), (30, 245, 30), 2)
    cv2.line(grid_on, (0, int(round(720 / 3.0))), (639, int(round(720 / 3.0))), (30, 245, 30), 2)
    cv2.line(grid_on, (int(round(640 / 3.0)), 0), (int(round(640 / 3.0)), 359), (30, 245, 30), 2)
    cv2.line(grid_on, (int(round(1280 / 3.0)), 0), (int(round(1280 / 3.0)), 359), (30, 245, 30), 2)
    proj_48 = MaxZoomProjection(640, 360, "test-48", atlas_px_per_screen_w=384.0, atlas_px_per_screen_h=384.0, scale_y_ratio=1.0)
    grid_res = try_resolve_from_grid_diff(
        (grid_src, grid_on),
        atlas,
        spec,
        AtlasRegistrationRequest(anchor_uv=(0.50, 0.50), prior_cell=(24.0, 24.0), max_prior_radius_cells=12.0),
        GridDiffResolveOptions(projection=proj_48),
    )
    assert grid_res is not None and grid_res.used_perspective_grid
    assert abs(grid_res.col - 24.0) < 1.5 and abs(grid_res.row - 24.0) < 1.5


def test_landmark_localizer_and_unified_sync_bridge_to_pose_estimator() -> None:
    snap = _make_stub_snapshot(rows=64, cols=64)
    anchors = extract_coast_dock_landmarks(snap)
    names = {a.name for a in anchors}
    assert {"coast_nw", "coast_ne", "coast_sw", "coast_se", "south_dock"}.issubset(names)

    def _fake_matcher(_frame: np.ndarray, _lms: tuple, _prior: tuple | None) -> LandmarkObservation:
        return LandmarkObservation(col=30.0, row=30.0, layer=1, yaw_deg=90.0, error_cells=0.3, score=0.92, matched_count=3, is_unique=True)

    atlas = np.zeros((512, 512, 3), dtype=np.uint8)
    sync = UnifiedMapPositionSync(
        atlas,
        AtlasSpec(pixels_per_cell=8.0),
        snapshot=snap,
        landmark_localizer=LandmarkLocalizer(_fake_matcher),
    )
    blank_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    result = sync.sync_from_frame(SyncFrameInput(frame_bgr=blank_frame))
    assert result.succeeded is True
    assert result.source == "atlas_landmark"
    assert result.cell_xy == (30.0, 30.0)
    assert result.yaw_deg == 90.0 and result.yaw_known is True

    estimator = PoseEstimator2D()
    est = estimator.apply_sync_result(result)
    assert est is not None
    assert abs(est.x - 240.0) < 1e-3 and abs(est.y - 240.0) < 1e-3
    assert est.yaw_deg == 90.0
