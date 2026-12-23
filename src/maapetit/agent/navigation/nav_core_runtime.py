"""Nav V2 runtime: ReversibleCamera, PitchLock, PositionFixAdapter, RouteExecutor, NavCore."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from .nav_core_planning import RoutePreRehearsalPlanner, SessionObstacleOverlay
from .nav_core_recovery import (
    CollisionClassifier,
    FlowState,
    GroundFlowEstimator,
    RecoveryPolicy,
)
from .nav_core_twin import (
    MotionModel,
    MotionProfile,
    NavigationDigitalTwin,
    NavGrid,
    build_nav_grid_from_terrain_snapshot,
)
from .nav_core_types import (
    Arrival,
    CameraReceipt,
    CellId,
    GridPoint,
    InputMode,
    KeyMask,
    MapKey,
    MotionEvent,
    MotionEventKind,
    NavGoal,
    PositionFix,
    RoutePlan,
    RoutePolicy,
    RouteRequest,
    RouteSegment,
    SegmentKind,
    Surface,
    Suppression,
    TwinFrame,
    grid_distance,
    unit_vec,
)

if TYPE_CHECKING:
    from .game_cache_perception import TerrainSnapshot
    from .input_session import OwnedInputSession
    from .map_player_locator_fusion import MapSyncResult, SyncFrameInput, UnifiedMapPositionSync
    from .pose_fusion import PoseEstimator2D


class NavInputAdapter(Protocol):
    """Minimal subset of OwnedInputSession used by NavCore runtime."""

    def hold(self, actions: str | list[str], seconds: float) -> None: ...
    def move_relative(self, dx_widths: float, dy_heights: float) -> int: ...
    def release(self) -> None: ...


_KEY_MASK_TO_ACTIONS: tuple[tuple[KeyMask, str], ...] = (
    (KeyMask.W, "forward"),
    (KeyMask.A, "left"),
    (KeyMask.S, "backward"),
    (KeyMask.D, "right"),
    (KeyMask.SHIFT, "toggle_run"),
    (KeyMask.CTRL, "slow_walk"),
    (KeyMask.SPACE, "jump"),
)


def key_mask_to_actions(mask: KeyMask) -> list[str]:
    """Convert a KeyMask bitmask into OwnedInputSession action names."""
    return [name for bit, name in _KEY_MASK_TO_ACTIONS if mask & bit]


def _default_clock_ms() -> int:
    return int(time.monotonic() * 1000.0)


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    viewport_width: int = 1920
    viewport_height: int = 1080
    flow_poll_s: float = 0.08
    max_replans: int = 3
    settle_s: float = 0.05


@dataclass(frozen=True, slots=True)
class CameraRuntimeOptions:
    viewport_width: int = 1920
    clock_ms: Callable[[], int] = _default_clock_ms
    sleep_fn: Callable[[float], None] = time.sleep


class ReversibleCamera:
    """Executes batched horizontal camera rotations with exact integer-dx reversal receipts."""

    def __init__(
        self,
        input_session: NavInputAdapter,
        twin: NavigationDigitalTwin,
        profile: MotionProfile,
        options: CameraRuntimeOptions | None = None,
    ) -> None:
        opts = options or CameraRuntimeOptions()
        self._input = input_session
        self._twin = twin
        self._profile = profile
        self._vp_w = max(1, int(opts.viewport_width))
        self._clock_ms = opts.clock_ms
        self._sleep = opts.sleep_fn
        self._next_id = 1
        self._stack: list[CameraReceipt] = []

    @property
    def active_receipts(self) -> tuple[CameraReceipt, ...]:
        return tuple(self._stack)

    def rotate_deg(self, delta_deg: float) -> CameraReceipt:
        """Rotate camera horizontally by delta_deg in small batches and return a reversible receipt."""
        before = self._twin.current.state.camera_yaw_deg
        total_dx = round(delta_deg / self._profile.degrees_per_dx)
        batches = self._split_batches(total_dx)
        sent = self._send_batches(batches)
        receipt = CameraReceipt(
            receipt_id=self._next_id,
            before_deg=before,
            sent_dx=sent,
            profile_id=self._profile.profile_id,
            requested_deg=delta_deg,
            completed=len(sent) == len(batches),
        )
        self._next_id += 1
        if sent:
            self._stack.append(receipt)
        return receipt

    def restore(self, receipt: CameraReceipt) -> CameraReceipt:
        """Reverse a previously issued CameraReceipt by replaying negated dx batches."""
        rev_batches = tuple(-dx for dx in reversed(receipt.sent_dx))
        sent = self._send_batches(rev_batches)
        if receipt in self._stack:
            self._stack.remove(receipt)
        return CameraReceipt(
            receipt_id=self._next_id,
            before_deg=self._twin.current.state.camera_yaw_deg,
            sent_dx=sent,
            profile_id=self._profile.profile_id,
            requested_deg=-receipt.requested_deg,
            completed=len(sent) == len(rev_batches),
        )

    def restore_all(self) -> int:
        """Restore all un-reverted camera rotations in LIFO order."""
        count = 0
        while self._stack:
            self.restore(self._stack[-1])
            count += 1
        return count

    def _split_batches(self, total_dx: int) -> tuple[int, ...]:
        if total_dx == 0:
            return ()
        max_step = max(1, round(self._profile.camera_batch_deg / self._profile.degrees_per_dx))
        sign = 1 if total_dx > 0 else -1
        rem = abs(total_dx)
        out: list[int] = []
        while rem > 0:
            step = min(rem, max_step)
            out.append(sign * step)
            rem -= step
        return tuple(out)

    def _send_batches(self, batches: tuple[int, ...]) -> tuple[int, ...]:
        sent: list[int] = []
        for dx in batches:
            actual = self._input.move_relative(dx / float(self._vp_w), 0.0)
            used = actual if actual != 0 else dx
            sent.append(used)
            self._twin.apply(
                MotionEvent(
                    seq=self._twin.next_seq(),
                    mono_ms=self._clock_ms(),
                    kind=MotionEventKind.CAMERA_DX,
                    dx=used,
                    mode=InputMode.WORLD,
                    in_world=True,
                )
            )
            if self._profile.camera_batch_seconds > 0.0:
                self._sleep(self._profile.camera_batch_seconds)
        if sent and self._profile.camera_settle_seconds > 0.0:
            self._sleep(self._profile.camera_settle_seconds)
        return tuple(sent)


class PitchLock:
    """Locks vertical camera pitch to a repeatable top-down tilt for navigation and fishing."""

    def __init__(
        self,
        input_session: NavInputAdapter,
        *,
        pitch_steps: int = 4,
        dy_per_step_heights: float = 0.12,
        step_sleep_s: float = 0.02,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._input = input_session
        self._steps = max(1, pitch_steps)
        self._dy = dy_per_step_heights
        self._sleep_s = step_sleep_s
        self._sleep = sleep_fn
        self._locked = False

    @property
    def locked(self) -> bool:
        return self._locked

    def lock(self) -> bool:
        for _ in range(self._steps):
            self._input.move_relative(0.0, self._dy)
            if self._sleep_s > 0.0:
                self._sleep(self._sleep_s)
        self._locked = True
        return True

    def reset(self) -> None:
        self._locked = False


class PositionFixAdapter:
    """Bridges Wave 1 UnifiedMapPositionSync + PoseEstimator2D into Nav V2 PositionFix."""

    def __init__(
        self,
        sync: UnifiedMapPositionSync | None = None,
        pose_estimator: PoseEstimator2D | None = None,
        *,
        clock_ms: Callable[[], int] = _default_clock_ms,
    ) -> None:
        self._sync = sync
        self._pose = pose_estimator
        self._clock_ms = clock_ms

    def fix_from_sync_result(
        self,
        result: MapSyncResult,
        map_key: MapKey,
        *,
        layer: int = 0,
        now_ms: int | None = None,
    ) -> PositionFix | None:
        """Convert a Wave 1 MapSyncResult into a Nav V2 PositionFix and update PoseEstimator2D."""
        if not result.succeeded or result.cell_xy is None:
            return None
        if self._pose is not None:
            self._pose.apply_sync_result(result, allow_online_cal=True)
        col, row = float(result.cell_xy[0]), float(result.cell_xy[1])
        ts = self._clock_ms() if now_ms is None else now_ms
        return PositionFix(
            map_key=map_key,
            captured_ms=ts,
            point=GridPoint(col, row),
            error_cells=max(0.0, float(result.error_cells)),
            score=float(result.confidence),
            evidence_id=f"sync:{result.source}:{ts}",
            layer=layer,
            elevation_m=result.z_m,
            body_yaw_deg=result.yaw_deg if result.yaw_known else None,
        )

    def sync_frame_to_fix(
        self,
        req: SyncFrameInput,
        map_key: MapKey,
        *,
        layer: int = 0,
    ) -> PositionFix | None:
        """Run UnifiedMapPositionSync.sync_from_frame and convert to PositionFix."""
        if self._sync is None:
            return None
        res = self._sync.sync_from_frame(req)
        return self.fix_from_sync_result(res, map_key, layer=layer)


@dataclass(slots=True)
class _ExecDeps:
    twin: NavigationDigitalTwin
    planner: RoutePreRehearsalPlanner
    overlay: SessionObstacleOverlay
    input_session: NavInputAdapter
    camera: ReversibleCamera
    flow_estimator: GroundFlowEstimator
    classifier: CollisionClassifier
    recovery: RecoveryPolicy
    options: ExecutionOptions
    clock_ms: Callable[[], int]
    sleep_fn: Callable[[float], None]


class RouteExecutor:
    """Executes compiled RoutePlans via OwnedInputSession with optical-flow recovery."""

    def __init__(
        self,
        deps: _ExecDeps,
        *,
        capture_frame: Callable[[], np.ndarray[Any, Any] | None] | None = None,
        map_fix_fn: Callable[[], PositionFix | None] | None = None,
    ) -> None:
        self._d = deps
        self._capture = capture_frame
        self._map_fix = map_fix_fn

    def execute_goal(
        self,
        goal: NavGoal,
        policy: RoutePolicy | None = None,
    ) -> Arrival:
        """Plan and execute a route to goal, replanning up to max_replans on collision."""
        pol = policy or goal.travel_policy or RoutePolicy()
        last_fix: PositionFix | None = None
        for _ in range(self._d.options.max_replans + 1):
            req = RouteRequest(start=self._d.twin.current, goals=(goal,), policy=pol)
            plan = self._d.planner.plan(req, now_ms=self._d.clock_ms())
            ok, fix = self._run_plan(plan)
            if fix is not None:
                last_fix = fix
            if ok:
                break
        return self._build_arrival(goal, last_fix)

    def execute_plan(self, plan: RoutePlan) -> tuple[bool, PositionFix | None]:
        """Execute a pre-compiled RoutePlan once without automatic replanning."""
        return self._run_plan(plan)

    def _run_plan(self, plan: RoutePlan) -> tuple[bool, PositionFix | None]:
        anchor_indices = {a.segment_index for a in plan.anchors}
        last_fix: PositionFix | None = None
        for idx, seg in enumerate(plan.segments):
            if not self._execute_segment(seg):
                return False, last_fix
            if idx in anchor_indices and self._map_fix is not None:
                fix = self._map_fix()
                if fix is not None:
                    self._d.twin.correct(fix)
                    last_fix = fix
        return True, last_fix

    def _execute_segment(self, seg: RouteSegment) -> bool:
        if seg.kind == SegmentKind.TURN:
            self._d.camera.rotate_deg(seg.turn_deg)
            return True
        if seg.kind == SegmentKind.FACE:
            return self._execute_face(seg)
        if seg.kind in (SegmentKind.SINGLE_STEP, SegmentKind.DOUBLE_STEP):
            return self._execute_step(seg)
        return self._execute_move(seg)

    def _execute_face(self, seg: RouteSegment) -> bool:
        actions = key_mask_to_actions(seg.keys)
        if not actions:
            return True
        dur_s = max(0.04, seg.hold_ms / 1000.0)
        self._d.input_session.hold(actions, dur_s)
        self._d.twin.apply(
            MotionEvent(
                seq=self._d.twin.next_seq(),
                mono_ms=self._d.clock_ms(),
                kind=MotionEventKind.TURN_PULSE,
                keys=seg.keys,
                pulse_ms=seg.hold_ms,
                mode=InputMode.WORLD,
                in_world=True,
            )
        )
        return True

    def _execute_step(self, seg: RouteSegment) -> bool:
        edge = seg.edges[0] if seg.edges else None
        if edge is None:
            return True
        self._d.twin.apply(
            MotionEvent(
                seq=self._d.twin.next_seq(),
                mono_ms=self._d.clock_ms(),
                kind=MotionEventKind.JUMP_SEEN,
                forward_m=edge.length_m,
                mode=InputMode.WORLD,
                in_world=True,
            )
        )
        self._d.input_session.hold(["jump"], max(0.08, seg.hold_ms / 1000.0))
        self._d.twin.apply(
            MotionEvent(
                seq=self._d.twin.next_seq(),
                mono_ms=self._d.clock_ms(),
                kind=MotionEventKind.LANDED,
                landing=edge.dst,
                mode=InputMode.WORLD,
                in_world=True,
            )
        )
        return True

    def _execute_move(self, seg: RouteSegment) -> bool:
        actions = key_mask_to_actions(seg.keys)
        if not actions or seg.hold_ms <= 0.0:
            return True
        if seg.pre_turn_ms > 0.0:
            self._d.input_session.hold(actions, seg.pre_turn_ms / 1000.0)
            self._d.twin.apply(
                MotionEvent(
                    seq=self._d.twin.next_seq(),
                    mono_ms=self._d.clock_ms(),
                    kind=MotionEventKind.TURN_PULSE,
                    keys=seg.keys,
                    pulse_ms=seg.pre_turn_ms,
                    mode=InputMode.WORLD,
                    in_world=True,
                )
            )
        self._d.classifier.reset()
        t0 = self._d.clock_ms()
        self._emit_key_event(MotionEventKind.DOWN, seg.keys, t0)
        ok = self._hold_with_flow_monitor(seg, actions, t0)
        t1 = self._d.clock_ms()
        landing = seg.edges[-1].dst if seg.edges else None
        self._emit_key_event(MotionEventKind.UP, seg.keys, t1, landing=landing)
        if self._d.options.settle_s > 0.0:
            self._d.sleep_fn(self._d.options.settle_s)
        return ok

    def _hold_with_flow_monitor(
        self,
        seg: RouteSegment,
        actions: list[str],
        start_ms: int,
    ) -> bool:
        hold_s = seg.hold_ms / 1000.0
        if self._capture is None:
            self._d.input_session.hold(actions, hold_s)
            return True
        poll_s = max(0.02, self._d.options.flow_poll_s)
        rem_s = hold_s
        prev_frame = self._capture()
        expected_dir = unit_vec(seg.expected_end.body_yaw_deg)
        while rem_s > 0.0:
            step_s = min(rem_s, poll_s)
            self._d.input_session.hold(actions, step_s)
            rem_s -= step_s
            curr_frame = self._capture()
            if prev_frame is not None and curr_frame is not None:
                if not self._check_flow_step(prev_frame, curr_frame, expected_dir, start_ms, seg):
                    return False
            prev_frame = curr_frame
        return True

    def _check_flow_step(
        self,
        prev_frame: np.ndarray[Any, Any],
        curr_frame: np.ndarray[Any, Any],
        expected_dir: tuple[float, float],
        start_ms: int,
        seg: RouteSegment,
    ) -> bool:
        sample = self._d.flow_estimator.estimate(prev_frame, curr_frame)
        elapsed_s = max(0.0, (self._d.clock_ms() - start_ms) / 1000.0)
        obs = self._d.classifier.update(sample, expected_dir, elapsed_s, Suppression.NONE)
        if obs.state in (FlowState.FREE, FlowState.STARTUP, FlowState.UNRELIABLE):
            return True
        now_ms = self._d.clock_ms()
        hit = self._estimate_hit_cell()
        dec = self._d.recovery.decide(obs, hit, seg.keys, now_ms)
        if dec.contact is not None:
            self._d.overlay.add_contact(dec.contact)
        if dec.backoff_keys != KeyMask.NONE and dec.backoff_ms > 0.0:
            self._d.input_session.hold(key_mask_to_actions(dec.backoff_keys), dec.backoff_ms / 1000.0)
        if dec.request_map_fix and self._map_fix is not None:
            fix = self._map_fix()
            if fix is not None:
                self._d.twin.correct(fix)
        return not (dec.should_replan or dec.abort)

    def _emit_key_event(
        self,
        kind: MotionEventKind,
        keys: KeyMask,
        mono_ms: int,
        *,
        landing: CellId | None = None,
    ) -> None:
        self._d.twin.apply(
            MotionEvent(
                seq=self._d.twin.next_seq(),
                mono_ms=mono_ms,
                kind=kind,
                keys=keys,
                landing=landing,
                mode=InputMode.WORLD,
                in_world=True,
            )
        )

    def _estimate_hit_cell(self) -> CellId:
        s = self._d.twin.current.state
        ux, uy = unit_vec(s.body_yaw_deg)
        return CellId(round(s.col + ux), round(s.row + uy), s.layer)

    def _build_arrival(self, goal: NavGoal, last_fix: PositionFix | None) -> Arrival:
        frame = self._d.twin.current
        s = frame.state
        err = grid_distance(s.col - goal.cell.col, s.row - goal.cell.row)
        cell = self._d.twin.grid.get(CellId(round(s.col), round(s.row), s.layer))
        safe = bool(cell is not None and cell.surface in (Surface.CLEAR, Surface.BUFFER))
        return Arrival(goal=goal, pose=frame, last_fix=last_fix, error_cells=err, is_safe_stand=safe)


@dataclass(frozen=True, slots=True)
class NavCoreConfig:
    profile: MotionProfile | None = None
    sync: UnifiedMapPositionSync | None = None
    pose_estimator: PoseEstimator2D | None = None
    options: ExecutionOptions | None = None


class NavCore:
    """Unified Nav V2 navigation core consuming TerrainSnapshot, UnifiedMapPositionSync, and OwnedInputSession."""

    def __init__(
        self,
        grid: NavGrid,
        input_session: NavInputAdapter | OwnedInputSession,
        config: NavCoreConfig | None = None,
    ) -> None:
        cfg = config or NavCoreConfig()
        self.grid = grid
        self.profile = cfg.profile or MotionProfile()
        self.options = cfg.options or ExecutionOptions()
        self.twin = NavigationDigitalTwin(grid, self.profile)
        self.overlay = SessionObstacleOverlay(grid.metadata.key)
        self.planner = RoutePreRehearsalPlanner(grid, self.overlay, self.profile)
        self.camera = ReversibleCamera(
            input_session,
            self.twin,
            self.profile,
            CameraRuntimeOptions(viewport_width=self.options.viewport_width),
        )
        self.pitch_lock = PitchLock(input_session)
        self.fix_adapter = PositionFixAdapter(cfg.sync, cfg.pose_estimator)
        self.flow_estimator = GroundFlowEstimator()
        self.classifier = CollisionClassifier()
        self.recovery = RecoveryPolicy()
        self._input = input_session

    @classmethod
    def from_terrain_snapshot(
        cls,
        snapshot: TerrainSnapshot,
        input_session: NavInputAdapter | OwnedInputSession,
        config: NavCoreConfig | None = None,
    ) -> NavCore:
        """Build a NavCore directly from a Wave 1 TerrainSnapshot."""
        grid = build_nav_grid_from_terrain_snapshot(snapshot)
        return cls(grid, input_session, config=config)

    def apply_sync_result(self, result: MapSyncResult, *, layer: int = 0) -> TwinFrame | None:
        """Apply a Wave 1 MapSyncResult directly to the digital twin."""
        fix = self.fix_adapter.fix_from_sync_result(result, self.grid.metadata.key, layer=layer)
        if fix is None:
            return None
        return self.twin.correct(fix)

    def create_executor(
        self,
        *,
        capture_frame: Callable[[], np.ndarray[Any, Any] | None] | None = None,
        map_fix_fn: Callable[[], PositionFix | None] | None = None,
        clock_ms: Callable[[], int] = _default_clock_ms,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> RouteExecutor:
        deps = _ExecDeps(
            twin=self.twin,
            planner=self.planner,
            overlay=self.overlay,
            input_session=self._input,
            camera=self.camera,
            flow_estimator=self.flow_estimator,
            classifier=self.classifier,
            recovery=self.recovery,
            options=self.options,
            clock_ms=clock_ms,
            sleep_fn=sleep_fn,
        )
        return RouteExecutor(deps, capture_frame=capture_frame, map_fix_fn=map_fix_fn)

    def plan_to(
        self,
        goal: NavGoal,
        policy: RoutePolicy | None = None,
        *,
        now_ms: int | None = None,
    ) -> RoutePlan:
        req = RouteRequest(
            start=self.twin.current,
            goals=(goal,),
            policy=policy or goal.travel_policy or RoutePolicy(),
            profile_id=self.profile.profile_id,
        )
        ts = _default_clock_ms() if now_ms is None else now_ms
        return self.planner.plan(req, now_ms=ts)

    def shutdown(self) -> None:
        """Restore any active camera rotations and release all held inputs."""
        try:
            self.camera.restore_all()
        finally:
            self._input.release()
