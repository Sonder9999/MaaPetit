"""Core unit tests for Nav V2 navigation core, full-area fishing patrol, and perception hardening."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import cv2
import numpy as np
import pytest

from maapetit.agent.action.coastal_fishing import build_coastal_tour_snapshot
from maapetit.agent.action.inland_lake_fishing import (
    build_inland_tour_snapshot,
    compute_inland_camera_micro_step,
)
from maapetit.agent.action.minimap_goto import MinimapNavCoreBridge
from maapetit.agent.coastal.coast_patrol import CoastPatrolPlanner, CoastSweepRunner, DockDeparture
from maapetit.agent.fishing_patrol import (
    CameraStepAdjuster,
    FishingHotspotRecorder,
    FishingPatrolRunner,
    LakeCoveragePlanner,
    build_patrol_tour_snapshot,
)
from maapetit.agent.fishing_vision import TensionLevel, detect_dusk_r_channel_tension
from maapetit.agent.fishing_yolo import decode_fishing_yolo_output, letterbox_bgr
from maapetit.agent.navigation.game_cache_perception import (
    CoastGeometry,
    RichCachePerception,
    TerrainSnapshot,
)
from maapetit.agent.navigation.map_player_locator_fusion import MapSyncResult
from maapetit.agent.navigation.nav_core import (
    BlockScope,
    CellId,
    CollisionClassifier,
    Contact,
    FlowState,
    GridPoint,
    GroundFlowEstimator,
    KeyMask,
    MotionProfile,
    NavCore,
    NavGoal,
    PositionFix,
    RecoveryPolicy,
    RoutePolicy,
    SessionObstacleOverlay,
    build_nav_grid_from_terrain_snapshot,
)
from maapetit.agent.ort_ctypes import OrtCtypesSession, _Adapter


def _make_synthetic_snapshot(size: int = 40) -> TerrainSnapshot:
    """Create an in-memory TerrainSnapshot with ocean ring, beach, dock, and two inland lakes."""
    h = w = size
    coast_ground = np.full((h, w), 2, dtype=np.uint8)
    ocean = np.zeros((h, w), dtype=bool)
    dock = np.zeros((h, w), dtype=bool)
    inland_water = np.zeros((h, w), dtype=bool)
    hard = np.zeros((h, w), dtype=bool)

    # Ocean border (width 3) and beach band (width 3)
    ocean[:3, :] = ocean[-3:, :] = ocean[:, :3] = ocean[:, -3:] = True
    coast_ground[ocean] = 0
    beach_mask = np.zeros((h, w), dtype=bool)
    beach_mask[3:6, 3:-3] = beach_mask[-6:-3, 3:-3] = beach_mask[3:-3, 3:6] = beach_mask[3:-3, -6:-3] = True
    coast_ground[beach_mask] = 1

    # Dock jutting into south ocean
    dock[h - 4 : h - 1, w // 2 - 1 : w // 2 + 2] = True

    # Two separate inland lakes (one compact, one elongated)
    inland_water[10:15, 10:15] = True
    inland_water[20:25, 10:28] = True

    walkable = (~ocean) & (~inland_water) & (~hard)
    nav_height = np.zeros((h, w), dtype=np.float32)
    land_elev = np.zeros((h, w), dtype=np.int16)
    water_elev = np.zeros((h, w), dtype=np.int16)
    empty_u8 = np.zeros((h, w), dtype=np.uint8)
    empty_bool = np.zeros((h, w), dtype=bool)
    empty_f32 = np.zeros((h, w), dtype=np.float32)

    perception = RichCachePerception(
        inland_water=inland_water,
        hard_colliders=hard,
        flowers=empty_bool,
        soft_buffers=empty_bool,
        furniture_priors=empty_bool,
        soft_costs=empty_f32,
        surface1_clearance=empty_bool,
        building_perimeter=empty_bool,
    )
    coast_geo = CoastGeometry(ocean=ocean, dock_mask=dock, shallow_shoal=empty_bool)
    layers = {
        "walkable": walkable,
        "cliff": empty_bool,
        "water": ocean | inland_water,
        "road": empty_bool,
        "beach": beach_mask,
        "dock": dock,
        "flower": empty_bool,
    }
    nav = SimpleNamespace(height=nav_height, walkable=walkable, mask=empty_u8)
    grid = SimpleNamespace(meters_per_cell=0.6, cell_size=0.6, width=w, height=h)
    return TerrainSnapshot(
        grid=cast(Any, grid),
        nav=cast(Any, nav),
        layers=layers,
        coast_ground=coast_ground,
        terrain_grid=empty_u8,
        inland_water=inland_water,
        waterfall_spouts=empty_bool,
        land_elevation=land_elev,
        water_elevation=water_elev,
        road_grid=empty_u8,
        perception=perception,
        coast_geometry=coast_geo,
        walkable=walkable,
        cliff_mask=empty_bool,
        map_key=cast(Any, SimpleNamespace(prefix="test_island_v2")),
    )


@dataclass
class _FakeInputSession:
    holds: list[tuple[tuple[str, ...], float]] = field(default_factory=list)
    moves: list[tuple[float, float]] = field(default_factory=list)
    released: int = 0
    on_hold: Callable[[float], None] | None = None

    def hold(self, actions: str | list[str], seconds: float) -> None:
        acts = (actions,) if isinstance(actions, str) else tuple(actions)
        self.holds.append((acts, seconds))
        if self.on_hold is not None:
            self.on_hold(float(seconds))

    def move_relative(self, dx_widths: float, dy_heights: float) -> int:
        self.moves.append((dx_widths, dy_heights))
        return round(dx_widths * 1920)

    def release(self) -> None:
        self.released += 1


def test_nav_core_rehearsal_overlay_and_reversible_camera() -> None:
    snap = _make_synthetic_snapshot(40)
    fake_in = _FakeInputSession()
    core = NavCore.from_terrain_snapshot(snap, fake_in)

    sync_res = MapSyncResult(
        succeeded=True,
        cell_xy=(7.0, 7.0),
        yaw_deg=0.0,
        yaw_known=True,
        confidence=0.95,
        error_cells=0.2,
        source="atlas_test",
        z_m=0.0,
    )
    frame = core.apply_sync_result(sync_res)
    assert frame is not None and frame.position_valid

    plan1 = core.plan_to(NavGoal(cell=CellId(17, 7, 0), tolerance_cells=0.5), now_ms=100)
    assert len(plan1.segments) >= 1 and plan1.total_seconds > 0.0

    # Block direct corridor via SessionObstacleOverlay and verify detour replanning
    for r in range(6, 9):
        core.overlay.add_contact(
            Contact(CellId(12, r, 0), radius=0, scope=BlockScope.SWEEP, expires_at_ms=5000, evidence_id="test")
        )
    plan2 = core.plan_to(NavGoal(cell=CellId(17, 7, 0), tolerance_cells=0.5), now_ms=200)
    assert plan2.overlay_version > plan1.overlay_version
    visited_cells = {e.dst for seg in plan2.segments for e in seg.edges}
    assert CellId(12, 7, 0) not in visited_cells

    # ReversibleCamera exact integer-dx restoration
    yaw_before = core.twin.current.state.camera_yaw_deg
    receipt = core.camera.rotate_deg(45.0)
    assert receipt.net_dx != 0
    core.camera.restore(receipt)
    assert core.twin.current.state.camera_yaw_deg == pytest.approx(yaw_before, abs=1e-4)
    core.shutdown()
    assert fake_in.released >= 1


def test_nav_core_executor_and_minimap_bridge() -> None:
    snap = _make_synthetic_snapshot(40)
    clock_val = [1000]

    def _clock() -> int:
        clock_val[0] += 10
        return clock_val[0]

    def _advance(sec: float) -> None:
        clock_val[0] += int(round(sec * 1000.0))

    fake_in = _FakeInputSession(on_hold=_advance)

    core = NavCore.from_terrain_snapshot(snap, fake_in)
    core.twin.correct(
        PositionFix(
            core.grid.metadata.key,
            1000,
            GridPoint(7.0, 7.0),
            0.1,
            1.0,
            "init",
            layer=0,
            body_yaw_deg=0.0,
        )
    )
    exe = core.create_executor(clock_ms=_clock, sleep_fn=lambda _: None)
    arrival = exe.execute_goal(NavGoal(cell=CellId(12, 7, 0), tolerance_cells=1.0))
    assert arrival.error_cells <= 2.0 and len(fake_in.holds) >= 1

    bridge = MinimapNavCoreBridge(snap)
    sync_res = MapSyncResult(succeeded=True, cell_xy=(7.0, 7.0), yaw_deg=0.0, yaw_known=True, confidence=0.9)
    assert bridge.anchor_from_sync(sync_res) is not None
    v = bridge.block_stalled_cell(10, 7, now_ms=500)
    assert v >= 1
    plan = bridge.plan_to_cell(14, 7, now_ms=600)
    assert len(plan.segments) >= 1


def test_ground_flow_collision_classifier_and_recovery() -> None:
    rng = np.random.default_rng(42)
    base = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)
    shifted = np.roll(base, shift=12, axis=0)  # Ground moving down => player moving forward
    est = GroundFlowEstimator()
    sample_move = est.estimate(base, shifted)
    assert sample_move.reliable and sample_move.dy_norm > 0.01

    sample_still = est.estimate(base, base.copy())
    assert sample_still.reliable and abs(sample_still.dy_norm) < 0.005

    clf = CollisionClassifier()
    rec = RecoveryPolicy()
    obs = None
    for step in range(5):
        obs = clf.update(sample_still, (0.0, -1.0), elapsed_s=0.6 + step * 0.1)
    assert obs is not None and obs.state == FlowState.BLOCKED
    dec = rec.decide(obs, CellId(10, 10, 0), KeyMask.W, now_ms=2000)
    assert dec.should_replan and dec.request_map_fix and dec.backoff_keys == KeyMask.S
    assert dec.contact is not None


def test_dock_departure_and_coast_patrol_sweep() -> None:
    snap = _make_synthetic_snapshot(40)
    dock_cell = CellId(20, 37, 0)
    dep = DockDeparture.plan(snap, dock_cell)
    assert dep.on_dock and dep.exit_cell is not None

    planner = CoastPatrolPlanner(min_spacing_cells=6.0)
    plan = planner.plan(snap, dock_cell, clockwise=True)
    assert len(plan.sites) >= 6

    runner = CoastSweepRunner(
        navigate_to=lambda _g, _p: True,
        move_scan_fn=lambda site: site.site_id % 2 == 0,
        on_fish_detected=lambda _site: True,
    )
    res = runner.run_lap(plan)
    assert res.sites_visited == len(plan.sites)
    assert res.move_scan_hits >= 3 and res.casts_attempted == res.move_scan_hits

    tour_dict = build_coastal_tour_snapshot(snap, 20, 37)
    for key in ("tour_points", "current_index", "visited_indices", "target_xy", "heading_deg", "reanchored_seq"):
        assert key in tour_dict
    assert len(tour_dict["tour_points"]) >= 6
    assert isinstance(tour_dict["tour_points"][0], dict)
    assert {"id", "x", "y"} <= set(tour_dict["tour_points"][0].keys())


def test_inland_multi_lake_coverage_camera_micro_step_and_tour_snapshot() -> None:
    snap = _make_synthetic_snapshot(40)
    planner = LakeCoveragePlanner(coverage_target=0.85)
    stands = planner.plan(snap, CellId(8, 8, 0))
    lake_ids = {s.lake_id for s in stands}
    assert len(lake_ids) == 2  # Both parallel/separate lakes covered in one unified tour
    assert len(stands) >= 3  # Long lake requires multiple stands

    # Camera-frame micro-step under rotated camera (90 deg East)
    adj = CameraStepAdjuster()
    cmd = adj.compute_step(world_dx_cells=1.5, world_dy_cells=0.0, camera_yaw_deg=90.0)
    assert cmd is not None and cmd.keys == KeyMask.W
    cmd_helper = compute_inland_camera_micro_step(0.0, -1.5, 90.0)
    assert cmd_helper is not None and cmd_helper.keys == KeyMask.A

    # Full runner + PatrolTourSnapshot standard schema + per-lap timing breakdown
    snapshots: list[dict[str, Any]] = []
    hotspots = FishingHotspotRecorder()
    runner = FishingPatrolRunner(
        navigate_to=lambda _g, _p: True,
        scan_and_fish=lambda _g: (True, True, 0.3, 1.2),
        on_snapshot=lambda s: snapshots.append(s.to_dict()),
        hotspots=hotspots,
    )
    summary = runner.run_laps(snap, CellId(8, 8, 0), mode="inland", max_laps=1)
    assert summary.total_caught == len(stands)
    assert len(summary.laps) == 1 and summary.laps[0].scan_s > 0.0
    assert len(snapshots) == len(stands)
    for key in ("tour_points", "current_index", "visited_indices", "target_xy", "heading_deg", "reanchored_seq"):
        assert key in snapshots[0]
    assert isinstance(snapshots[0]["tour_points"][0], dict)

    inland_dict = build_inland_tour_snapshot(snap, 8, 8)
    assert len(inland_dict["tour_points"]) == len(stands)
    scaled = build_patrol_tour_snapshot(stands=stands, mode="inland").to_dict(tile_px=10.0)
    assert scaled["coord_space"] == "pano_px"
    assert scaled["tour_points"][0]["x"] == pytest.approx(inland_dict["tour_points"][0]["x"] * 10.0, abs=0.1)


def test_nav_core_real_owned_input_session_game_keys_and_zeroing() -> None:
    """Verify NavCore + RouteExecutor work end-to-end with Wave 1 OwnedInputSession and GameKeys."""
    from maapetit.agent.navigation.controller import (
        ControllerInputTransport,
        InputOwnershipRegistry,
        InputSessionOptions,
        NormalizedViewport,
        OwnedInputSession,
    )

    class _DoneJob:
        succeeded = True

        def wait(self) -> _DoneJob:
            return self

    class _FakeController:
        def __init__(self) -> None:
            self.info: dict[str, object] = {"type": "linux"}
            self.connected = True
            self.keys: list[tuple[int, bool]] = []
            self.motions: list[tuple[int, int]] = []

        def post_key_down(self, key: int) -> _DoneJob:
            self.keys.append((key, True))
            return _DoneJob()

        def post_key_up(self, key: int) -> _DoneJob:
            self.keys.append((key, False))
            return _DoneJob()

        def post_relative_move(self, dx: int, dy: int) -> _DoneJob:
            self.motions.append((dx, dy))
            return _DoneJob()

    snap = _make_synthetic_snapshot(40)
    now_ms = [1000]

    def _clock() -> int:
        return now_ms[0]

    def _sleep(sec: float) -> None:
        now_ms[0] += max(1, int(round(sec * 1000.0)))

    reg = InputOwnershipRegistry(clock_ms=_clock)
    ctrl = _FakeController()
    opts = InputSessionOptions(
        registry=reg,
        transport=ControllerInputTransport(cast(Any, ctrl)),
        viewport=NormalizedViewport(0, 0, 1280, 720, dpi=96, revision=1),
        stopped=lambda: False,
        clock_ms=_clock,
        sleep_fn=_sleep,
    )
    with OwnedInputSession(opts) as owned:
        core = NavCore.from_terrain_snapshot(snap, owned)
        core.twin.correct(
            PositionFix(
                core.grid.metadata.key,
                1000,
                GridPoint(7.0, 7.0),
                0.1,
                1.0,
                "init",
                layer=0,
                body_yaw_deg=0.0,
            )
        )
        exe = core.create_executor(clock_ms=_clock, sleep_fn=_sleep)
        arrival = exe.execute_goal(NavGoal(cell=CellId(11, 7, 0), tolerance_cells=1.0))
        assert arrival.error_cells <= 2.0
        assert len(ctrl.keys) >= 2
        core.shutdown()
        assert owned.owned_keys == 0
        assert owned.owned_buttons == 0
        assert owned.in_flight == 0
    assert reg.owned_counts() == (0, 0, 0)


def test_fishing_yolo_decoder_and_dusk_r_channel_tension() -> None:
    img = np.full((720, 1280, 3), 40, dtype=np.uint8)
    tensor, meta = letterbox_bgr(img, (960, 960))
    assert tensor.shape == (1, 3, 960, 960)

    # End-to-end (1, N, 6) output format
    e2e = np.array([[[100.0, 200.0, 260.0, 340.0, 0.88, 0.0]]], dtype=np.float32)
    boxes = decode_fishing_yolo_output(e2e, meta, class_names={0: "fish_shadow"})
    assert len(boxes) == 1 and boxes[0].label == "fish_shadow" and boxes[0].confidence > 0.8

    # Dusk/night R-channel red tension ridge detection
    dusk = np.full((720, 1280, 3), (55, 65, 95), dtype=np.uint8)
    cv2.line(dusk, (420, 220), (760, 520), (30, 60, 245), thickness=3)
    res = detect_dusk_r_channel_tension(dusk)
    assert res.detected and res.level == TensionLevel.RED_DANGER and res.support >= 62


def test_ort_dml_multi_gpu_warmup_fallback() -> None:
    """Verify OrtCtypesSession switches to secondary DML GPU on primary warmup failure/timeout."""
    sess = object.__new__(OrtCtypesSession)
    sess.backend_device = "dml:0"
    sess.execution_provider = "DmlExecutionProvider"
    sess._selection = True
    sess._dml_requested = True
    sess._device_label = "DirectML GPU 0"
    sess.model_id = "fishing_test"
    created_candidates: list[list[int]] = []
    warmup_calls: list[str] = []
    cpu_fallback_called: list[bool] = []

    def _fake_run_once(_dummy: Any, *, record: bool = False) -> Any:
        del record
        warmup_calls.append(sess.backend_device)
        if sess.backend_device == "dml:0":
            raise RuntimeError("GPU 0 warmup failure")
        return np.zeros((1,), dtype=np.float32)

    def _fake_release() -> None:
        pass

    def _fake_create(_model_bytes: bytes, dml_devices: list[int], *, use_coreml: bool = False) -> None:
        del use_coreml
        created_candidates.append(list(dml_devices))
        sess.backend_device = f"dml:{dml_devices[0]}" if dml_devices else "cpu"

    def _fake_cpu(_exc: Exception | None = None) -> None:
        cpu_fallback_called.append(True)
        sess.backend_device = "cpu"

    setattr(sess, "_run_once", _fake_run_once)
    setattr(sess, "_release_session", _fake_release)
    setattr(sess, "_create_session", _fake_create)
    setattr(sess, "_fallback_to_cpu", _fake_cpu)

    adapters = [_Adapter(0, "GPU0", "id0", False), _Adapter(1, "GPU1", "id1", False)]
    sess._warmup_dml_with_multi_gpu_fallback(b"onnx", [0, 1], adapters, (1, 3, 64, 64))

    assert warmup_calls == ["dml:0", "dml:1"]
    assert created_candidates == [[1]]
    assert sess.backend_device == "dml:1"
    assert not cpu_fallback_called
