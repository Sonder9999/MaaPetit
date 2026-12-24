"""Nav V2 route planning: SessionObstacleOverlay, TimeCostSearch, SegmentCompiler, AnchorPolicy."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import heapq
import math
import threading

from .nav_core_twin import MotionModel, MotionProfile, NavGrid
from .nav_core_types import (
    BlockScope,
    CellId,
    Contact,
    EdgeKind,
    FixReason,
    KeyMask,
    MapKey,
    NavCell,
    NavEdge,
    NavGoal,
    NavPlanError,
    ObstacleView,
    PlannedFix,
    Region,
    RoutePlan,
    RoutePolicy,
    RouteRequest,
    RouteSegment,
    SegmentKind,
    Surface,
    TracePoint,
    TravelMode,
    TwinState,
    bearing_deg,
    grid_distance,
    wrap180,
)

_CARDINAL_KEYS: dict[tuple[int, int], KeyMask] = {
    (0, -1): KeyMask.W,
    (1, 0): KeyMask.D,
    (0, 1): KeyMask.S,
    (-1, 0): KeyMask.A,
}
_DIAGONAL_KEYS: dict[tuple[int, int], KeyMask] = {
    (1, -1): KeyMask.W | KeyMask.D,
    (1, 1): KeyMask.S | KeyMask.D,
    (-1, 1): KeyMask.S | KeyMask.A,
    (-1, -1): KeyMask.W | KeyMask.A,
}
_GAIT_KEYS: dict[TravelMode, KeyMask] = {
    TravelMode.WALK: KeyMask.NONE,
    TravelMode.SPRINT: KeyMask.SHIFT,
    TravelMode.SLOW: KeyMask.CTRL,
}


@dataclass(slots=True)
class _OverlayEntry:
    contact: Contact
    cells: frozenset[CellId]


class SessionObstacleOverlay:
    """Thread-safe dynamic obstacle overlay for contacts, soft risk cells, and blocked steps."""

    def __init__(self, map_key: MapKey) -> None:
        self._map_key = map_key
        self._lock = threading.Lock()
        self._version = 0
        self._entries: list[_OverlayEntry] = []
        self._blocked_steps: dict[tuple[CellId, CellId], int] = {}

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def map_key(self) -> MapKey:
        return self._map_key

    def add_contact(self, contact: Contact) -> int:
        """Record a dynamic collision or soft risk contact and bump version."""
        cells = self._expand_disk(contact.hit, contact.radius)
        with self._lock:
            self._entries.append(_OverlayEntry(contact=contact, cells=cells))
            self._version += 1
            return self._version

    def block_step(self, start: CellId, end: CellId, expires_at_ms: int) -> int:
        """Temporarily block a specific step transition."""
        with self._lock:
            self._blocked_steps[(start, end)] = expires_at_ms
            self._version += 1
            return self._version

    def clear_expired(self, now_ms: int) -> bool:
        """Remove expired temporary contacts and blocked steps."""
        with self._lock:
            before = len(self._entries) + len(self._blocked_steps)
            self._entries = [
                e for e in self._entries
                if e.contact.scope == BlockScope.SESSION or e.contact.expires_at_ms > now_ms
            ]
            self._blocked_steps = {
                k: exp for k, exp in self._blocked_steps.items() if exp > now_ms
            }
            changed = (len(self._entries) + len(self._blocked_steps)) != before
            if changed:
                self._version += 1
            return changed

    def clear_all(self) -> int:
        with self._lock:
            self._entries.clear()
            self._blocked_steps.clear()
            self._version += 1
            return self._version

    def snapshot(self, now_ms: int) -> ObstacleView:
        """Return an immutable point-in-time ObstacleView."""
        with self._lock:
            blocked: set[CellId] = set()
            risk: dict[CellId, float] = {}
            for entry in self._entries:
                c = entry.contact
                if c.scope != BlockScope.SESSION and c.expires_at_ms <= now_ms:
                    continue
                if c.soft_seconds is not None and c.soft_seconds > 0.0:
                    for cell in entry.cells:
                        risk[cell] = max(risk.get(cell, 0.0), c.soft_seconds)
                else:
                    blocked.update(entry.cells)
            steps = frozenset(
                edge for edge, exp in self._blocked_steps.items() if exp > now_ms
            )
            return ObstacleView(
                map_key=self._map_key,
                version=self._version,
                blocked=frozenset(blocked),
                risk_seconds=risk,
                blocked_steps=steps,
            )

    @staticmethod
    def _expand_disk(center: CellId, radius: int) -> frozenset[CellId]:
        r = max(0, int(radius))
        if r == 0:
            return frozenset({center})
        out: set[CellId] = set()
        r2 = r * r
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                if dc * dc + dr * dr <= r2:
                    out.add(CellId(center.col + dc, center.row + dr, center.layer))
        return frozenset(out)


class AnchorPolicy:
    """Decides where along a compiled route to schedule map position fixes."""

    def __init__(self, profile: MotionProfile) -> None:
        self._profile = profile

    def plan_anchors(
        self,
        segments: tuple[RouteSegment, ...],
        goal_end_indices: tuple[int, ...],
        request: RouteRequest,
    ) -> tuple[PlannedFix, ...]:
        if not segments:
            return ()
        anchor_m = request.policy.anchor_distance_m or self._profile.anchor_meters
        dist_m = max(0.0, request.distance_since_fix_m)
        key_ends = {
            goal_end_indices[i]
            for i, g in enumerate(request.goals)
            if g.key_target and i < len(goal_end_indices)
        }
        anchors: list[PlannedFix] = []
        for idx, seg in enumerate(segments):
            dist_m += self._segment_distance_m(seg)
            if not seg.can_anchor_after:
                continue
            reason = self._check_reason(idx, dist_m, anchor_m, key_ends)
            if reason is not None:
                anchors.append(PlannedFix(segment_index=idx, reason=reason, uses_map=True))
                dist_m = 0.0
        return tuple(anchors)

    @staticmethod
    def _check_reason(
        idx: int,
        dist_m: float,
        anchor_m: float,
        key_ends: set[int],
    ) -> FixReason | None:
        if idx in key_ends:
            return FixReason.KEY_TARGET
        if dist_m >= anchor_m:
            return FixReason.LONG_DISTANCE
        return None

    @staticmethod
    def _segment_distance_m(seg: RouteSegment) -> float:
        return sum(e.length_m for e in seg.edges)


@dataclass(frozen=True, slots=True)
class _SearchContext:
    grid: NavGrid
    profile: MotionProfile
    overlay: ObstacleView
    policy: RoutePolicy
    speed_mps: float


class TimeCostSearch:
    """Time-optimal A* path search over NavGrid edges with obstacle overlay and turn costs."""

    def __init__(self, grid: NavGrid, profile: MotionProfile) -> None:
        self._grid = grid
        self._profile = profile

    def find_path(
        self,
        start: CellId,
        goal: NavGoal,
        overlay: ObstacleView,
        policy: RoutePolicy,
    ) -> tuple[NavEdge, ...]:
        """Find minimum-time edge sequence from start to goal (within goal.tolerance_cells)."""
        if self._is_at_goal(start, goal):
            return ()
        gait_keys = _GAIT_KEYS[policy.mode] | KeyMask.W
        speed_mps, _ = self._profile.gait(gait_keys)
        ctx = _SearchContext(self._grid, self._profile, overlay, policy, speed_mps)
        return self._run_astar(ctx, start, goal)

    def _run_astar(
        self,
        ctx: _SearchContext,
        start: CellId,
        goal: NavGoal,
    ) -> tuple[NavEdge, ...]:
        pq: list[tuple[float, int, CellId]] = [(0.0, 0, start)]
        best_g: dict[CellId, float] = {start: 0.0}
        came_from: dict[CellId, tuple[CellId, NavEdge]] = {}
        seq = 0
        while pq:
            _, _, current = heapq.heappop(pq)
            if self._is_at_goal(current, goal):
                return self._reconstruct(came_from, current)
            cur_g = best_g[current]
            prev_edge = came_from[current][1] if current in came_from else None
            for edge in ctx.grid.edges_from(current):
                nxt = edge.dst
                if not self._edge_allowed(ctx, edge, goal):
                    continue
                step_cost = self._edge_cost(ctx, edge, prev_edge)
                cand_g = cur_g + step_cost
                if cand_g + 1e-9 < best_g.get(nxt, math.inf):
                    best_g[nxt] = cand_g
                    came_from[nxt] = (current, edge)
                    seq += 1
                    h = self._heuristic(ctx, nxt, goal.cell)
                    heapq.heappush(pq, (cand_g + h, seq, nxt))
        raise NavPlanError("NO_PATH", goal.cell, f"from {start}")

    @staticmethod
    def _is_at_goal(cell: CellId, goal: NavGoal) -> bool:
        if cell.layer != goal.cell.layer:
            return False
        return grid_distance(cell.col - goal.cell.col, cell.row - goal.cell.row) <= goal.tolerance_cells

    @staticmethod
    def _is_diagonal(edge: NavEdge) -> bool:
        return abs(edge.dst.col - edge.src.col) == 1 and abs(edge.dst.row - edge.src.row) == 1

    @staticmethod
    def _edge_allowed(ctx: _SearchContext, edge: NavEdge, goal: NavGoal) -> bool:
        if not ctx.policy.allow_diagonal and TimeCostSearch._is_diagonal(edge):
            return False
        if (edge.src, edge.dst) in ctx.overlay.blocked_steps:
            return False
        nxt = edge.dst
        if nxt in ctx.policy.forbidden or nxt in ctx.overlay.blocked:
            return False
        cell = ctx.grid.get(nxt)
        if cell is None or cell.surface == Surface.BLOCKED:
            return False
        if (cell.tags & Region.PERIMETER) and not goal.allow_perimeter_stop:
            if nxt == goal.cell:
                return False
        return True

    @staticmethod
    def _edge_cost(
        ctx: _SearchContext,
        edge: NavEdge,
        prev_edge: NavEdge | None,
    ) -> float:
        base = TimeCostSearch._base_edge_time(ctx, edge)
        cell = ctx.grid.get(edge.dst)
        soft = cell.risk_seconds if cell is not None else 0.0
        risk = ctx.overlay.risk_seconds.get(edge.dst, 0.0)
        extra = ctx.policy.extra_seconds.get(edge.dst, 0.0)
        turn = TimeCostSearch._turn_cost(ctx, edge, prev_edge)
        return base + soft + risk + extra + turn

    @staticmethod
    def _base_edge_time(ctx: _SearchContext, edge: NavEdge) -> float:
        if edge.kind == EdgeKind.STEP:
            return ctx.profile.jump_duration(1, edge.delta_m > 0.0)
        t = edge.length_m / max(0.1, ctx.speed_mps)
        if TimeCostSearch._is_diagonal(edge):
            t += ctx.profile.diagonal_penalty_seconds
        return t

    @staticmethod
    def _turn_cost(
        ctx: _SearchContext,
        edge: NavEdge,
        prev_edge: NavEdge | None,
    ) -> float:
        if prev_edge is None or ctx.policy.turn_penalty_seconds <= 0.0:
            return 0.0
        d1 = (prev_edge.dst.col - prev_edge.src.col, prev_edge.dst.row - prev_edge.src.row)
        d2 = (edge.dst.col - edge.src.col, edge.dst.row - edge.src.row)
        return ctx.policy.turn_penalty_seconds if d1 != d2 else 0.0

    @staticmethod
    def _heuristic(ctx: _SearchContext, cell: CellId, target: CellId) -> float:
        dist_m = grid_distance(cell.col - target.col, cell.row - target.row) * ctx.grid.metadata.spec.meters_per_cell
        return dist_m / max(0.1, ctx.speed_mps)

    @staticmethod
    def _reconstruct(
        came_from: dict[CellId, tuple[CellId, NavEdge]],
        end: CellId,
    ) -> tuple[NavEdge, ...]:
        out: list[NavEdge] = []
        cur = end
        while cur in came_from:
            prev, edge = came_from[cur]
            out.append(edge)
            cur = prev
        out.reverse()
        return tuple(out)


class SegmentCompiler:
    """Compiles raw NavEdge sequences into executable RouteSegments with kinematics."""

    def __init__(self, grid: NavGrid, model: MotionModel) -> None:
        self._grid = grid
        self._model = model
        self._pair_counter = 0

    def compile_edges(
        self,
        start_state: TwinState,
        edges: tuple[NavEdge, ...],
        policy: RoutePolicy,
        facing_deg: float | None = None,
    ) -> tuple[tuple[RouteSegment, ...], TwinState]:
        """Group edges into straight/diagonal/stair/step segments and simulate TwinState."""
        runs = self._group_runs(edges)
        segments: list[RouteSegment] = []
        state = start_state
        for run in runs:
            seg, state = self._compile_run(state, run, policy)
            segments.append(seg)
        if facing_deg is not None:
            face_seg, state = self._compile_face(state, facing_deg)
            if face_seg is not None:
                segments.append(face_seg)
        return tuple(segments), state

    def _group_runs(self, edges: tuple[NavEdge, ...]) -> list[tuple[NavEdge, ...]]:
        if not edges:
            return []
        runs: list[list[NavEdge]] = [[edges[0]]]
        for edge in edges[1:]:
            prev = runs[-1][-1]
            if self._same_run(prev, edge):
                runs[-1].append(edge)
            else:
                runs.append([edge])
        return [tuple(r) for r in runs]

    @staticmethod
    def _same_run(a: NavEdge, b: NavEdge) -> bool:
        if a.kind == EdgeKind.STEP or b.kind == EdgeKind.STEP:
            return False
        if a.kind != b.kind:
            return False
        da = (a.dst.col - a.src.col, a.dst.row - a.src.row)
        db = (b.dst.col - b.src.col, b.dst.row - b.src.row)
        return da == db

    def _compile_run(
        self,
        state: TwinState,
        run: tuple[NavEdge, ...],
        policy: RoutePolicy,
    ) -> tuple[RouteSegment, TwinState]:
        first = run[0]
        if first.kind == EdgeKind.STEP:
            return self._compile_step(state, first)
        dcol = first.dst.col - first.src.col
        drow = first.dst.row - first.src.row
        dir_keys = _CARDINAL_KEYS.get((dcol, drow)) or _DIAGONAL_KEYS.get((dcol, drow), KeyMask.W)
        keys = dir_keys | _GAIT_KEYS[policy.mode]
        total_m = sum(e.length_m for e in run)
        speed_mps, _ = self._model.profile.gait(keys)
        heading = MotionModel.heading(keys, state.camera_yaw_deg)
        pre_turn_ms = 0.0
        if abs(wrap180(heading - state.body_yaw_deg)) > 2.0:
            pre_turn_ms = self._model.profile.pulse_ms
            state = self._model.pulse(state, heading, pre_turn_ms)
        hold_s = total_m / max(0.1, speed_mps)
        end_state = self._model.integrate(state, keys, state.body_yaw_deg, (0.0, hold_s))
        end_cell = self._grid.get(run[-1].dst)
        if end_cell is not None and end_cell.elevation_m is not None:
            end_state = replace(end_state, layer=run[-1].dst.layer, elevation_m=end_cell.elevation_m)
        kind = self._run_kind(first)
        seg = RouteSegment(
            kind=kind,
            edges=run,
            keys=keys,
            turn_deg=0.0,
            turn_pair_id=None,
            hold_ms=hold_s * 1000.0,
            expected_seconds=hold_s + pre_turn_ms / 1000.0,
            expected_drift_cells=end_state.estimated_drift_cells,
            can_anchor_after=True,
            expected_end=end_state,
            pre_turn_ms=pre_turn_ms,
            cost_seconds=hold_s + pre_turn_ms / 1000.0,
        )
        return seg, end_state

    def _compile_step(self, state: TwinState, edge: NavEdge) -> tuple[RouteSegment, TwinState]:
        dcol = edge.dst.col - edge.src.col
        drow = edge.dst.row - edge.src.row
        heading = bearing_deg(float(dcol), float(drow))
        dur = self._model.profile.jump_duration(1, edge.delta_m > 0.0)
        end_cell = self._grid.get(edge.dst)
        elev = end_cell.elevation_m if end_cell is not None and end_cell.elevation_m is not None else state.elevation_m
        end_state = replace(
            state,
            col=float(edge.dst.col),
            row=float(edge.dst.row),
            layer=edge.dst.layer,
            elevation_m=elev,
            body_yaw_deg=heading,
            estimated_drift_cells=state.estimated_drift_cells + self._model.profile.walking.jump_cells,
        )
        seg = RouteSegment(
            kind=SegmentKind.SINGLE_STEP,
            edges=(edge,),
            keys=KeyMask.SPACE,
            turn_deg=0.0,
            turn_pair_id=None,
            hold_ms=dur * 1000.0,
            expected_seconds=dur,
            expected_drift_cells=end_state.estimated_drift_cells,
            can_anchor_after=True,
            expected_end=end_state,
            cost_seconds=dur,
        )
        return seg, end_state

    def _compile_face(
        self,
        state: TwinState,
        target_deg: float,
    ) -> tuple[RouteSegment | None, TwinState]:
        delta = wrap180(target_deg - state.body_yaw_deg)
        if abs(delta) <= 2.0:
            return None, state
        keys = self._nearest_cardinal_key(target_deg - state.camera_yaw_deg)
        end_state = self._model.pulse(state, target_deg, self._model.profile.pulse_ms)
        seg = RouteSegment(
            kind=SegmentKind.FACE,
            edges=(),
            keys=keys,
            turn_deg=delta,
            turn_pair_id=None,
            hold_ms=self._model.profile.pulse_ms,
            expected_seconds=self._model.profile.pulse_ms / 1000.0,
            expected_drift_cells=end_state.estimated_drift_cells,
            can_anchor_after=True,
            expected_end=end_state,
            cost_seconds=self._model.profile.pulse_ms / 1000.0,
        )
        return seg, end_state

    @staticmethod
    def _run_kind(edge: NavEdge) -> SegmentKind:
        if edge.kind in (EdgeKind.STAIR, EdgeKind.RAMP):
            return SegmentKind.STAIR
        return SegmentKind.DIAGONAL45 if TimeCostSearch._is_diagonal(edge) else SegmentKind.AXIS

    @staticmethod
    def _nearest_cardinal_key(rel_deg: float) -> KeyMask:
        a = wrap180(rel_deg)
        if -45.0 <= a < 45.0:
            return KeyMask.W
        if 45.0 <= a < 135.0:
            return KeyMask.D
        if -135.0 <= a < -45.0:
            return KeyMask.A
        return KeyMask.S


class RoutePreRehearsalPlanner:
    """Pre-rehearses multi-goal routes on NavGrid + SessionObstacleOverlay into a RoutePlan."""

    def __init__(
        self,
        grid: NavGrid,
        overlay: SessionObstacleOverlay,
        profile: MotionProfile | None = None,
    ) -> None:
        self._grid = grid
        self._overlay = overlay
        self._profile = profile or MotionProfile()
        self._model = MotionModel(self._profile, grid.metadata.spec.meters_per_cell)
        self._search = TimeCostSearch(grid, self._profile)
        self._compiler = SegmentCompiler(grid, self._model)
        self._anchor_policy = AnchorPolicy(self._profile)

    def plan(self, request: RouteRequest, *, now_ms: int = 0) -> RoutePlan:
        """Validate request and pre-rehearse a complete RoutePlan."""
        self._validate_request(request)
        view = self._overlay.snapshot(now_ms)
        state = request.start.state
        cur_cell = CellId(round(state.col), round(state.row), state.layer)
        all_segments: list[RouteSegment] = []
        goal_ends: list[int] = []
        for goal in request.goals:
            pol = goal.travel_policy or request.policy
            edges = self._search.find_path(cur_cell, goal, view, pol)
            segs, state = self._compiler.compile_edges(state, edges, pol, goal.facing_deg)
            all_segments.extend(segs)
            goal_ends.append(max(0, len(all_segments) - 1))
            cur_cell = CellId(round(state.col), round(state.row), state.layer)
        stamped, trajectory, total_s = self._stamp_trajectory(all_segments)
        anchors = self._anchor_policy.plan_anchors(stamped, tuple(goal_ends), request)
        return RoutePlan(
            map_key=self._grid.metadata.key,
            overlay_version=view.version,
            start_seq=request.start.seq,
            profile_id=self._profile.profile_id,
            segments=stamped,
            goal_end_indices=tuple(goal_ends),
            total_seconds=total_s,
            distance_since_fix_m=request.distance_since_fix_m,
            anchors=anchors,
            trajectory=trajectory,
            calibrated=self._profile.walking.calibrated,
            cost_seconds=sum(s.cost_seconds for s in stamped),
        )

    def _validate_request(self, request: RouteRequest) -> None:
        if not request.goals:
            raise NavPlanError("EMPTY_GOALS", None, "at least one goal is required")
        start = request.start
        if not start.position_valid or not math.isfinite(start.state.col) or not math.isfinite(start.state.row):
            raise NavPlanError("INVALID_START", None, "start pose is not valid")

    @staticmethod
    def _stamp_trajectory(
        segments: list[RouteSegment],
    ) -> tuple[tuple[RouteSegment, ...], tuple[TracePoint, ...], float]:
        elapsed = 0.0
        stamped: list[RouteSegment] = []
        trace: list[TracePoint] = []
        for idx, seg in enumerate(segments):
            elapsed += seg.expected_seconds
            s_seg = replace(seg, elapsed_seconds=elapsed)
            stamped.append(s_seg)
            trace.append(TracePoint(idx, elapsed, s_seg.expected_end, s_seg.can_anchor_after))
        return tuple(stamped), tuple(trace), elapsed
