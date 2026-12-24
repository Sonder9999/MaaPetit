"""Motion kinematics, serialized NavigationDigitalTwin, and TerrainSnapshot -> NavGrid adapter."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import hashlib
import math
import threading
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .nav_core_types import (
    DIRECTIONS_MASK,
    GAIT_MASK,
    MOVEMENT_MASK,
    UNSAFE_REGIONS,
    CellId,
    EdgeKind,
    GridPoint,
    GridSpec,
    InputMode,
    KeyMask,
    MapKey,
    MapMetadata,
    MotionEvent,
    MotionEventKind,
    MotionPhase,
    NavCell,
    NavEdge,
    PositionFix,
    Region,
    Surface,
    TwinFrame,
    TwinState,
    bearing_deg,
    grid_distance,
    is_non_negative,
    unit_vec,
    wrap180,
    wrap360,
)

if TYPE_CHECKING:
    from .game_cache_perception import TerrainSnapshot

_AXES4: tuple[tuple[int, int], ...] = ((0, -1), (1, 0), (0, 1), (-1, 0))
_TURN_TOLERANCE_DEG: float = 2.0
_PULSE_MIN_MS: float = 40.0
_PULSE_MAX_MS: float = 130.0


@dataclass(frozen=True, slots=True)
class DriftBounds:
    speed_mps: float = 0.01
    timing_seconds: float = 0.001
    yaw_deg: float = 0.3
    pulse_cells: float = 0.071
    jump_cells: float = 0.05
    calibrated: bool = False


@dataclass(frozen=True, slots=True)
class MotionProfile:
    """Calibrated movement kinematics matching BetterPetitPlanet CN-0.2 profile."""

    profile_id: str = "CN-0.2"
    walk: float = 2.9924
    sprint: float = 4.339
    slow: float = 0.875
    pulse_ms: float = 70.0
    degrees_per_dx: float = 0.053618
    jump_seconds: float = 0.95
    approach_seconds: float = 0.0
    prompt_seconds: float = 0.68
    up_interval: float = 1.117
    down_interval: float = 1.017
    radius_m: float = 0.13
    stop_margin_m: float = 0.0
    anchor_meters: float = 25.0
    diagonal_penalty_seconds: float = 0.01
    camera_batch_deg: float = 0.0078125 / 0.00728537
    camera_batch_seconds: float = 0.00854
    camera_settle_seconds: float = 0.5
    walking: DriftBounds = field(default_factory=lambda: DriftBounds(0.01, 0.001, 0.3, 0.071, 0.05))
    running: DriftBounds = field(default_factory=lambda: DriftBounds(0.02, 0.001, 0.3, 0.071, 0.05))
    slow_walking: DriftBounds = field(default_factory=lambda: DriftBounds(0.01, 0.001, 0.3, 0.071, 0.05))

    def camera_seconds(self, angle_deg: float) -> float:
        if abs(angle_deg) < 1e-8:
            return 0.0
        batches = math.ceil(abs(angle_deg) / self.camera_batch_deg)
        return batches * self.camera_batch_seconds + self.camera_settle_seconds

    def jump_duration(self, count: int, up: bool) -> float:
        extra = max(self.jump_seconds, self.up_interval if up else self.down_interval) if count == 2 else 0.0
        return self.approach_seconds + self.prompt_seconds + self.jump_seconds + extra

    def gait(self, keys: KeyMask) -> tuple[float, DriftBounds]:
        gait_bits = keys & GAIT_MASK
        if gait_bits == KeyMask.SHIFT:
            return (self.sprint, self.running)
        if gait_bits == KeyMask.CTRL:
            return (self.slow, self.slow_walking)
        if gait_bits == KeyMask.NONE:
            return (self.walk, self.walking)
        raise ValueError("Conflicting gait modifiers.")

    @staticmethod
    def loss_seconds(keys: KeyMask, from_deg: float, target_deg: float) -> float:
        change = abs(wrap180(target_deg - from_deg))
        if keys & GAIT_MASK:
            if change <= _TURN_TOLERANCE_DEG:
                return 0.0
            raise RuntimeError("Uncalibrated gait turn.")
        if abs(change - 90.0) <= _TURN_TOLERANCE_DEG:
            return 0.2816
        if abs(change - 180.0) <= _TURN_TOLERANCE_DEG:
            return 0.1701
        if change > _TURN_TOLERANCE_DEG:
            raise RuntimeError("Uncalibrated direct turn.")
        if abs(wrap180(target_deg - 180.0)) <= _TURN_TOLERANCE_DEG:
            return 0.0736
        return 0.0697 if abs(wrap180(target_deg - 90.0)) <= _TURN_TOLERANCE_DEG else 0.070

    def validate(self) -> None:
        positive = (self.walk, self.sprint, self.slow, self.anchor_meters, self.jump_seconds, self.camera_batch_deg)
        if any(not math.isfinite(v) or v <= 0.0 for v in positive):
            raise ValueError("MotionProfile positive parameters must be finite and > 0.")
        if (
            not math.isfinite(self.degrees_per_dx)
            or self.degrees_per_dx == 0.0
            or not (_PULSE_MIN_MS <= self.pulse_ms <= _PULSE_MAX_MS)
            or not self.profile_id.strip()
        ):
            raise ValueError("Invalid MotionProfile calibration.")


class MotionModel:
    """Integrates cumulative movement differences independent of tick spacing."""

    def __init__(self, profile: MotionProfile, meters_per_cell: float) -> None:
        profile.validate()
        if not math.isfinite(meters_per_cell) or meters_per_cell <= 0.0:
            raise ValueError("meters_per_cell must be finite and positive.")
        self.profile = profile
        self.scale = float(meters_per_cell)

    @staticmethod
    def heading(keys: KeyMask, camera_yaw_deg: float) -> float:
        has_ns = bool(keys & KeyMask.W) and bool(keys & KeyMask.S)
        has_ew = bool(keys & KeyMask.A) and bool(keys & KeyMask.D)
        if has_ns or has_ew or not (keys & DIRECTIONS_MASK):
            raise ValueError("Invalid movement direction mask.")
        dx = 1 if (keys & KeyMask.D) else (-1 if (keys & KeyMask.A) else 0)
        dy = 1 if (keys & KeyMask.S) else (-1 if (keys & KeyMask.W) else 0)
        return wrap360(camera_yaw_deg + bearing_deg(dx, dy))

    @staticmethod
    def rotate(state: TwinState, degrees: float) -> TwinState:
        offset = state.camera_offset_from_north_deg + degrees
        return replace(state, camera_offset_from_north_deg=offset, camera_yaw_deg=wrap360(offset))

    @staticmethod
    def is_pulse_angle(change_deg: float) -> bool:
        return abs(change_deg - 45.0 * round(change_deg / 45.0)) <= _TURN_TOLERANCE_DEG

    def integrate(
        self,
        state: TwinState,
        keys: KeyMask,
        initial_body: float,
        window_s: tuple[float, float],
    ) -> TwinState:
        start_s, end_s = window_s
        if not (start_s >= 0.0 and end_s >= start_s and math.isfinite(end_s)):
            raise ValueError("Invalid integration time window.")
        speed, err = self.profile.gait(keys)
        yaw = self.heading(keys, state.camera_yaw_deg)
        loss = MotionProfile.loss_seconds(keys, initial_body, yaw)
        effective = max(0.0, end_s - loss) - max(0.0, start_s - loss)
        distance = effective * speed
        timing_err = speed * err.timing_seconds if (start_s == 0.0 and end_s > 0.0) else 0.0
        uncertainty = effective * err.speed_mps + timing_err + distance * math.sin(math.radians(err.yaw_deg))
        ux, uy = unit_vec(yaw)
        return replace(
            state,
            col=state.col + ux * distance / self.scale,
            row=state.row + uy * distance / self.scale,
            body_yaw_deg=yaw if end_s * 1000.0 >= _PULSE_MIN_MS else initial_body,
            active_keys=keys,
            speed_mps=speed if end_s > loss else 0.0,
            estimated_drift_cells=state.estimated_drift_cells + uncertainty / self.scale,
        )

    def pulse(self, state: TwinState, yaw_deg: float, pulse_ms: float) -> TwinState:
        change = abs(wrap180(yaw_deg - state.body_yaw_deg))
        if change <= _TURN_TOLERANCE_DEG:
            return state
        if not (_PULSE_MIN_MS <= pulse_ms <= _PULSE_MAX_MS) or not self.is_pulse_angle(change):
            raise RuntimeError("Unverified stationary body turn.")
        return replace(
            state,
            body_yaw_deg=wrap360(yaw_deg),
            speed_mps=0.0,
            estimated_drift_cells=state.estimated_drift_cells + self.profile.walking.pulse_cells,
        )

    def jump(
        self,
        state: TwinState,
        bearing: float,
        length_m: float,
        window_s: tuple[float, float],
    ) -> TwinState:
        start_s, end_s = window_s
        if not math.isfinite(length_m) or length_m <= 0.0 or not (0.0 <= start_s <= end_s and math.isfinite(end_s)):
            raise ValueError("Invalid jump parameters.")

        def _prog(t: float) -> float:
            raw = (t / self.profile.jump_seconds * 0.95 - 0.21) / 0.33
            return max(0.0, min(1.0, raw))

        frac = _prog(end_s) - _prog(start_s)
        ux, uy = unit_vec(bearing)
        return replace(
            state,
            col=state.col + ux * length_m * frac / self.scale,
            row=state.row + uy * length_m * frac / self.scale,
            speed_mps=0.0,
            body_yaw_deg=bearing,
            estimated_drift_cells=state.estimated_drift_cells + self.profile.walking.jump_cells * frac,
        )


def is_cell_walkable(cell: NavCell) -> bool:
    """Return True if a NavCell is physically walkable."""
    if cell.surface not in (Surface.CLEAR, Surface.BUFFER, Surface.SUPPORTED_EDGE):
        return False
    if cell.elevation_m is None or not math.isfinite(cell.elevation_m) or cell.step_seam:
        return False
    allowed_unsafe = (cell.tags & Region.CLIFF) if cell.stair_only else Region.NONE
    return (cell.tags & UNSAFE_REGIONS) == allowed_unsafe


def _compute_clearance_meters(walkable: np.ndarray[Any, Any], meters_per_cell: float) -> np.ndarray[Any, Any]:
    mask_u8 = np.asarray(walkable, dtype=np.uint8)
    if mask_u8.size == 0:
        return np.zeros_like(mask_u8, dtype=np.float32)
    dist_cells = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    return (dist_cells * float(meters_per_cell)).astype(np.float32, copy=False)


def _label_inland_water_bodies(inland_water: np.ndarray[Any, Any], waterfall_spouts: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    calm = (np.asarray(inland_water, dtype=bool) & ~np.asarray(waterfall_spouts, dtype=bool)).astype(np.uint8)
    _, labels = cv2.connectedComponents(calm, connectivity=4)
    return labels.astype(np.int32, copy=False)


def _cell_tags_from_snapshot(snapshot: TerrainSnapshot, row: int, col: int) -> Region:
    tags = Region.NONE
    cg = int(snapshot.coast_ground[row, col])
    if cg == 1:
        tags |= Region.BEACH
    elif cg == 2:
        tags |= Region.GRASS
    if bool(snapshot.coast_geometry.ocean[row, col]):
        tags |= Region.OCEAN
    if bool(snapshot.coast_geometry.dock_mask[row, col]):
        tags |= Region.DOCK
    if bool(snapshot.inland_water[row, col]):
        tags |= Region.WATER
    if bool(snapshot.waterfall_spouts[row, col]):
        tags |= Region.WATERFALL
    if bool(snapshot.cliff_mask[row, col]):
        tags |= Region.CLIFF
    if int(snapshot.road_grid[row, col]) != 0:
        tags |= Region.ROAD
    if bool(snapshot.perception.building_perimeter[row, col]):
        tags |= Region.PERIMETER
    return tags


def _cell_surface_from_snapshot(snapshot: TerrainSnapshot, row: int, col: int, tags: Region) -> tuple[Surface, float]:
    walkable = bool(snapshot.walkable[row, col])
    hard = bool(snapshot.perception.hard_colliders[row, col])
    perim = bool(snapshot.perception.building_perimeter[row, col])
    soft = float(snapshot.perception.soft_costs[row, col])
    if not walkable or hard or bool(tags & UNSAFE_REGIONS):
        return (Surface.BLOCKED, 0.0)
    if perim or soft > 0.0:
        risk = max(0.25, soft * 0.25)
        return (Surface.BUFFER, risk)
    return (Surface.CLEAR, 0.0)


def _build_cells_from_snapshot(snapshot: TerrainSnapshot) -> dict[CellId, NavCell]:
    rows, cols = snapshot.shape
    mpc = float(snapshot.grid.meters_per_cell)
    clearance_m = _compute_clearance_meters(snapshot.walkable, mpc)
    water_labels = _label_inland_water_bodies(snapshot.inland_water, snapshot.waterfall_spouts)
    cells: dict[CellId, NavCell] = {}
    for r in range(rows):
        for c in range(cols):
            tags = _cell_tags_from_snapshot(snapshot, r, c)
            surface, risk = _cell_surface_from_snapshot(snapshot, r, c, tags)
            tier = int(snapshot.land_elevation[r, c])
            elev_m = float(tier) * 0.6
            wb_id = int(water_labels[r, c])
            w_elev = float(snapshot.water_elevation[r, c]) * 0.6 if wb_id > 0 else None
            cid = CellId(c, r, tier)
            cells[cid] = NavCell(
                cell_id=cid,
                surface=surface,
                elevation_m=elev_m,
                water_surface_m=w_elev,
                clearance_m=float(clearance_m[r, c]),
                risk_seconds=risk,
                tags=tags,
                no_landing=bool(tags & Region.PERIMETER),
                supported_perimeter=bool(tags & Region.PERIMETER),
                water_body_id=wb_id if wb_id > 0 else None,
                bank_layer=tier if wb_id > 0 else None,
            )
    return cells


def _can_connect_ground(a: NavCell, b: NavCell) -> bool:
    if not (is_cell_walkable(a) and is_cell_walkable(b)):
        return False
    if a.cell_id.layer != b.cell_id.layer or a.elevation_m is None or b.elevation_m is None:
        return False
    return abs(a.elevation_m - b.elevation_m) <= 0.20


def _can_connect_step(a: NavCell, b: NavCell) -> bool:
    if not (is_cell_walkable(a) and is_cell_walkable(b)):
        return False
    if a.no_landing or b.no_landing or a.elevation_m is None or b.elevation_m is None:
        return False
    layer_diff = b.cell_id.layer - a.cell_id.layer
    if abs(layer_diff) != 1:
        return False
    delta = b.elevation_m - a.elevation_m
    return 0.55 <= abs(delta) <= 0.65 and (delta > 0.0) == (layer_diff > 0)


def _make_edge(a: NavCell, b: NavCell, kind: EdgeKind, spec: GridSpec, swept: tuple[CellId, ...] = ()) -> NavEdge:
    dx = b.cell_id.col - a.cell_id.col
    dy = b.cell_id.row - a.cell_id.row
    elev_a = a.elevation_m or 0.0
    elev_b = b.elevation_m or 0.0
    return NavEdge(
        src=a.cell_id,
        dst=b.cell_id,
        kind=kind,
        length_m=spec.meters_per_cell * grid_distance(dx, dy),
        delta_m=elev_b - elev_a,
        bearing_deg=bearing_deg(dx, dy),
        clearance_m=min(a.clearance_m, b.clearance_m),
        swept=swept,
        evidence_id=kind.value,
    )


def _build_edges_for_cell(
    a: NavCell,
    at_xy: dict[tuple[int, int], tuple[NavCell, ...]],
    spec: GridSpec,
) -> list[NavEdge]:
    out: list[NavEdge] = []
    if not is_cell_walkable(a):
        return out
    col, row = a.cell_id.col, a.cell_id.row
    for dx, dy in _AXES4:
        nbrs = at_xy.get((col + dx, row + dy), ())
        for b in nbrs:
            if _can_connect_ground(a, b):
                out.append(_make_edge(a, b, EdgeKind.GROUND, spec))
            elif _can_connect_step(a, b):
                out.append(_make_edge(a, b, EdgeKind.STEP, spec))
        side_x, side_y = -dy, dx
        diag_x, diag_y = dx + side_x, dy + side_y
        b_list = at_xy.get((col + dx, row + dy), ())
        s_list = at_xy.get((col + side_x, row + side_y), ())
        d_list = at_xy.get((col + diag_x, row + diag_y), ())
        if b_list and s_list and d_list:
            b0, s0, d0 = b_list[0], s_list[0], d_list[0]
            if (
                _can_connect_ground(a, d0)
                and _can_connect_ground(a, b0)
                and _can_connect_ground(a, s0)
                and _can_connect_ground(b0, d0)
                and _can_connect_ground(s0, d0)
            ):
                edge = _make_edge(a, d0, EdgeKind.GROUND, spec, swept=(b0.cell_id, s0.cell_id))
                out.append(replace(edge, clearance_m=min(edge.clearance_m, b0.clearance_m, s0.clearance_m), evidence_id="diagonal"))
    return out


class TerrainNavGrid:
    """Nav V2 grid provider backed directly by Wave 1 TerrainSnapshot or synthetic NavCells."""

    def __init__(
        self,
        metadata: MapMetadata,
        cells: dict[CellId, NavCell],
        extra_edges: dict[CellId, list[NavEdge]] | None = None,
    ) -> None:
        self.metadata = metadata
        self._cells: dict[CellId, NavCell] = dict(cells)
        at_xy: dict[tuple[int, int], list[NavCell]] = {}
        for cell in cells.values():
            at_xy.setdefault((cell.cell_id.col, cell.cell_id.row), []).append(cell)
        self._at: dict[tuple[int, int], tuple[NavCell, ...]] = {
            k: tuple(v) for k, v in at_xy.items()
        }
        edges: dict[CellId, list[NavEdge]] = {}
        for cid, cell in self._cells.items():
            built = _build_edges_for_cell(cell, self._at, metadata.spec)
            if extra_edges is not None and cid in extra_edges:
                built.extend(extra_edges[cid])
            if built:
                edges[cid] = built
        self._edges: dict[CellId, tuple[NavEdge, ...]] = {k: tuple(v) for k, v in edges.items()}

    @classmethod
    def from_terrain_snapshot(cls, snapshot: TerrainSnapshot, *, map_id: str = "") -> TerrainNavGrid:
        """Build a TerrainNavGrid directly from a Wave 1 TerrainSnapshot."""
        rows, cols = snapshot.shape
        spec = GridSpec(
            width=cols,
            height=rows,
            meters_per_cell=float(snapshot.grid.meters_per_cell),
            level_meters=0.6,
        )
        cells = _build_cells_from_snapshot(snapshot)
        digest_src = f"{cols}x{rows}:{int(np.count_nonzero(snapshot.walkable))}:{int(np.count_nonzero(snapshot.inland_water))}"
        rev = hashlib.sha256(digest_src.encode("ascii")).hexdigest()[:16]
        resolved_id = map_id or (snapshot.map_key.prefix if snapshot.map_key is not None else "island")
        meta = MapMetadata(key=MapKey(map_id=resolved_id, revision=rev), spec=spec)
        return cls(meta, cells)

    @property
    def cells(self) -> tuple[NavCell, ...]:
        return tuple(self._cells.values())

    def get(self, cell_id: CellId) -> NavCell | None:
        return self._cells.get(cell_id)

    def at(self, col: int, row: int) -> tuple[NavCell, ...]:
        return self._at.get((col, row), ())

    def edges_from(self, cell_id: CellId) -> tuple[NavEdge, ...]:
        return self._edges.get(cell_id, ())


@dataclass(frozen=True, slots=True)
class _TwinCursor:
    frame: TwinFrame
    since_ms: int
    initial_body: float
    in_world: bool
    jump_length_m: float = 0.0
    jump_yaw_deg: float = 0.0


class NavigationDigitalTwin:
    """Serialized MotionEvent receipt stream with retroactive PositionFix suffix replay."""

    def __init__(
        self,
        grid: TerrainNavGrid,
        profile: MotionProfile,
        initial: TwinFrame | None = None,
        *,
        capacity: int = 256,
    ) -> None:
        if initial is None:
            initial = TwinFrame(
                seq=0,
                mono_ms=0,
                state=TwinState(col=math.nan, row=math.nan, elevation_m=math.nan),
                position_valid=False,
                body_known=False,
            )
        if capacity < 1 or initial.state.active_keys != KeyMask.NONE or initial.state.speed_mps != 0.0:
            raise ValueError("Stationary baseline and positive history capacity required.")
        self._grid = grid
        self._model = MotionModel(profile, grid.metadata.spec.meters_per_cell)
        self._capacity = capacity
        self._lock = threading.RLock()
        self._history: deque[tuple[MotionEvent, _TwinCursor]] = deque()
        state = MotionModel.rotate(initial.state, 0.0)
        if not initial.position_valid:
            state = replace(state, col=math.nan, row=math.nan, elevation_m=math.nan)
        else:
            self._validate_site(GridPoint(state.col, state.row), state.layer, state.elevation_m)
        if initial.body_known and not math.isfinite(state.body_yaw_deg):
            raise ValueError("Invalid initial body yaw.")
        self._baseline = _TwinCursor(replace(initial, state=state), initial.mono_ms, state.body_yaw_deg, True)

    @property
    def grid(self) -> TerrainNavGrid:
        return self._grid

    def next_seq(self) -> int:
        with self._lock:
            return self._latest().frame.seq + 1

    @property
    def current(self) -> TwinFrame:
        with self._lock:
            return self._latest().frame

    def _latest(self) -> _TwinCursor:
        return self._history[-1][1] if self._history else self._baseline

    def _validate_site(self, point: GridPoint, layer: int, height_m: float | None) -> NavCell:
        cid = self._grid.metadata.spec.round_cell(point, layer)
        cell = self._grid.get(cid)
        if cell is None or cell.surface in (Surface.UNKNOWN, Surface.BLOCKED) or cell.elevation_m is None:
            raise RuntimeError(f"Unsupported position {cid}.")
        if height_m is not None and abs(height_m - cell.elevation_m) > 0.20:
            raise RuntimeError(f"Elevation mismatch at {cid}: {height_m} vs {cell.elevation_m}.")
        return cell

    def _integrate(self, cursor: _TwinCursor, mono_ms: int) -> _TwinCursor:
        frame = cursor.frame
        s = frame.state
        start_s = (frame.mono_ms - cursor.since_ms) / 1000.0
        end_s = (mono_ms - cursor.since_ms) / 1000.0
        if cursor.in_world and end_s > start_s and frame.position_valid:
            if cursor.jump_length_m > 0.0:
                s = self._model.jump(s, cursor.jump_yaw_deg, cursor.jump_length_m, (start_s, end_s))
            elif frame.phase == MotionPhase.MOVING and (s.active_keys & DIRECTIONS_MASK):
                s = self._model.integrate(s, s.active_keys, cursor.initial_body, (start_s, end_s))
                s = self._sync_walked_elevation(s)
        return replace(cursor, frame=replace(frame, mono_ms=mono_ms, state=s))

    def _sync_walked_elevation(self, state: TwinState) -> TwinState:
        if not (math.isfinite(state.col) and math.isfinite(state.row)):
            return state
        spec = self._grid.metadata.spec
        col = max(0, min(spec.width - 1, int(round(state.col))))
        row = max(0, min(spec.height - 1, int(round(state.row))))
        cell = self._grid.get(CellId(col, row, state.layer))
        if cell is not None and cell.elevation_m is not None and math.isfinite(cell.elevation_m):
            return replace(state, elevation_m=cell.elevation_m)
        return state

    def apply(self, event: MotionEvent) -> TwinFrame:
        with self._lock:
            cursor = self._latest()
            frame = cursor.frame
            if (
                event.seq != frame.seq + 1
                or event.mono_ms < frame.mono_ms
                or (event.overlay_version is not None and event.overlay_version != frame.overlay_version)
                or not (math.isfinite(event.forward_m) and math.isfinite(event.lateral_m))
            ):
                raise RuntimeError("Discontinuous or invalid motion receipt.")
            nxt = self._advance(cursor, event)
            if event.kind == MotionEventKind.RESET:
                self._history.clear()
                self._baseline = nxt
            else:
                self._history.append((event, nxt))
                while len(self._history) > self._capacity:
                    _, oldest = self._history.popleft()
                    self._baseline = oldest
            return nxt.frame

    def correct(self, fix: PositionFix) -> TwinFrame:
        with self._lock:
            latest = self._latest()
            if (
                fix.map_key != self._grid.metadata.key
                or fix.captured_ms < self._baseline.frame.mono_ms
                or not is_non_negative(fix.error_cells)
                or not math.isfinite(fix.score)
                or not fix.evidence_id.strip()
            ):
                raise RuntimeError("Stale or invalid position fix.")
            hist_list = list(self._history)
            cut = -1
            for idx, (ev, _) in enumerate(hist_list):
                if ev.mono_ms <= fix.captured_ms:
                    cut = idx
            cursor = self._baseline if cut < 0 else hist_list[cut][1]
            cursor = self._integrate(cursor, fix.captured_ms)
            frame = cursor.frame
            if cursor.jump_length_m > 0.0 or (not frame.position_valid and fix.layer is None):
                raise RuntimeError("Unknown landing or layer during fix.")
            layer = frame.state.layer if fix.layer is None else fix.layer
            cell = self._validate_site(fix.point, layer, fix.elevation_m)
            elev = cell.elevation_m if fix.elevation_m is None else fix.elevation_m
            body = wrap360(fix.body_yaw_deg) if fix.body_yaw_deg is not None else frame.state.body_yaw_deg
            new_state = replace(
                frame.state,
                col=fix.point.col,
                row=fix.point.row,
                layer=layer,
                elevation_m=elev if elev is not None else 0.0,
                estimated_drift_cells=fix.error_cells,
                shore_normal_deg=None,
                along_shore_cells=0.0,
                body_yaw_deg=body,
            )
            cursor = replace(
                cursor,
                frame=replace(
                    frame,
                    position_valid=True,
                    body_known=frame.body_known or (fix.body_yaw_deg is not None),
                    state=new_state,
                ),
            )
            baseline = cursor
            suffix: list[tuple[MotionEvent, _TwinCursor]] = []
            for ev, _ in hist_list[cut + 1 :]:
                cursor = self._advance(cursor, ev)
                suffix.append((ev, cursor))
            self._baseline = baseline
            self._history = deque(suffix)
            return cursor.frame

    def _advance(self, cursor: _TwinCursor, ev: MotionEvent) -> _TwinCursor:
        world = ev.in_world and ev.mode == InputMode.WORLD
        if not world:
            cursor = replace(cursor, in_world=False)
        cursor = self._integrate(cursor, ev.mono_ms)
        frame = replace(cursor.frame, seq=ev.seq)
        kind = ev.kind
        if kind in (MotionEventKind.DOWN, MotionEventKind.UP):
            return self._advance_key(cursor, frame, ev, world)
        if kind == MotionEventKind.TURN_PULSE and world:
            return self._advance_turn_pulse(cursor, frame, ev)
        if kind == MotionEventKind.CAMERA_DX and world:
            return self._advance_camera_dx(cursor, frame, ev)
        if kind == MotionEventKind.JUMP_SEEN and world:
            return self._advance_jump_seen(cursor, frame, ev)
        if kind == MotionEventKind.LANDED and world:
            return self._advance_landed(cursor, frame, ev)
        return self._advance_misc(cursor, frame, ev, world)

    def _advance_turn_pulse(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent) -> _TwinCursor:
        s = frame.state
        if (
            not frame.position_valid
            or not frame.body_known
            or not frame.north_trusted
            or cursor.jump_length_m > 0.0
            or (s.active_keys & DIRECTIONS_MASK)
            or (ev.keys & ~DIRECTIONS_MASK)
        ):
            raise RuntimeError("Turn pulse requires an anchored stationary body.")
        s = self._model.pulse(s, MotionModel.heading(ev.keys, s.camera_yaw_deg), ev.pulse_ms)
        return _TwinCursor(replace(frame, phase=MotionPhase.IDLE, state=s), ev.mono_ms, s.body_yaw_deg, True)

    def _advance_key(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent, world: bool) -> _TwinCursor:
        s = frame.state
        keys = (s.active_keys | ev.keys) if ev.kind == MotionEventKind.DOWN else (s.active_keys & ~ev.keys)
        if cursor.jump_length_m > 0.0 or not (ev.keys & MOVEMENT_MASK):
            return replace(cursor, frame=replace(frame, state=replace(s, active_keys=keys)))
        dt_ms = ev.mono_ms - cursor.since_ms
        if world and cursor.in_world and frame.phase == MotionPhase.MOVING and not (keys & DIRECTIONS_MASK):
            if _PULSE_MIN_MS <= dt_ms <= _PULSE_MAX_MS and (s.active_keys & DIRECTIONS_MASK):
                yaw = MotionModel.heading(s.active_keys, s.camera_yaw_deg)
                if abs(wrap180(yaw - cursor.initial_body)) > 1e-6:
                    s = self._model.pulse(replace(s, body_yaw_deg=cursor.initial_body), yaw, float(dt_ms))
        if world and ev.kind == MotionEventKind.UP and ev.landing is not None:
            stair = self._grid.get(ev.landing)
            if stair is not None and stair.elevation_m is not None:
                if round(s.col) == ev.landing.col and round(s.row) == ev.landing.row:
                    s = replace(s, layer=ev.landing.layer, elevation_m=stair.elevation_m)
        moving = world and bool(keys & DIRECTIONS_MASK)
        if moving:
            if not (frame.position_valid and frame.body_known and frame.north_trusted):
                raise RuntimeError("Unanchored movement.")
            self._model.profile.gait(keys)
            MotionProfile.loss_seconds(keys, s.body_yaw_deg, MotionModel.heading(keys, s.camera_yaw_deg))
        phase = MotionPhase.WAITING_FOR_PROMPT if ev.waiting_for_step_prompt else MotionPhase.MOVING
        next_frame = replace(frame, phase=phase if moving else MotionPhase.IDLE, state=replace(s, active_keys=keys, speed_mps=0.0))
        return _TwinCursor(next_frame, ev.mono_ms, next_frame.state.body_yaw_deg, world)

    def _advance_camera_dx(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent) -> _TwinCursor:
        s = frame.state
        if cursor.jump_length_m > 0.0 or (s.active_keys & DIRECTIONS_MASK):
            raise RuntimeError("Camera rotation requires a stationary body.")
        s = MotionModel.rotate(s, ev.dx * self._model.profile.degrees_per_dx)
        return replace(cursor, frame=replace(frame, state=s))

    def _advance_jump_seen(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent) -> _TwinCursor:
        s = frame.state
        if cursor.jump_length_m > 0.0 or not frame.position_valid or ev.forward_m <= 0.0:
            raise RuntimeError("Missing jump evidence.")
        jump_yaw = MotionModel.heading(s.active_keys, s.camera_yaw_deg) if (s.active_keys & DIRECTIONS_MASK) else s.body_yaw_deg
        next_frame = replace(frame, phase=MotionPhase.JUMPING, state=replace(s, speed_mps=0.0))
        return _TwinCursor(next_frame, ev.mono_ms, cursor.initial_body, True, ev.forward_m, jump_yaw)

    def _advance_landed(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent) -> _TwinCursor:
        s = frame.state
        target = ev.landing
        if cursor.jump_length_m <= 0.0 or target is None or self._grid.get(target) is None:
            raise RuntimeError("Unconfirmed landing.")
        max_err = max(2.0, min(6.0, s.estimated_drift_cells + 1.5))
        if grid_distance(s.col - target.col, s.row - target.row) > max_err:
            raise RuntimeError("Landing drift exceeded tolerance.")
        try:
            landed = self._validate_site(GridPoint(s.col, s.row), target.layer, None)
        except (RuntimeError, ValueError):
            landed = self._validate_site(GridPoint(float(target.col), float(target.row)), target.layer, None)
            s = replace(s, col=float(target.col), row=float(target.row))
        elev = landed.elevation_m if landed.elevation_m is not None else s.elevation_m
        s = replace(s, elevation_m=elev, layer=target.layer)
        return _TwinCursor(replace(frame, phase=MotionPhase.LANDING, state=s), ev.mono_ms, cursor.initial_body, True)

    def _advance_misc(self, cursor: _TwinCursor, frame: TwinFrame, ev: MotionEvent, world: bool) -> _TwinCursor:
        s = frame.state
        if ev.kind == MotionEventKind.CONTACT and world:
            drift = s.estimated_drift_cells + abs(ev.lateral_m) / self._model.scale
            phase = MotionPhase.BLOCKED if ev.lateral_m == 0.0 else MotionPhase.SLIDING
            s = replace(s, speed_mps=0.0, estimated_drift_cells=drift)
            return _TwinCursor(replace(frame, phase=phase, state=s), ev.mono_ms, cursor.initial_body, True)
        if ev.kind == MotionEventKind.SETTLED:
            if not world or s.active_keys != KeyMask.NONE or cursor.jump_length_m != 0.0:
                raise RuntimeError("Settling requires stopped state.")
            return _TwinCursor(replace(frame, phase=MotionPhase.IDLE), ev.mono_ms, s.body_yaw_deg, True)
        if ev.kind == MotionEventKind.WATERLINE and world:
            along = s.drift_along(ev.shore_normal_deg + 90.0)
            s = replace(s, shore_normal_deg=ev.shore_normal_deg, along_shore_cells=along, estimated_drift_cells=along)
            return replace(cursor, frame=replace(frame, state=s))
        if ev.kind == MotionEventKind.NORTH_RESET and world:
            s = MotionModel.rotate(s, -s.camera_offset_from_north_deg)
            return replace(cursor, frame=replace(frame, state=s))
        if ev.kind == MotionEventKind.RESET:
            s = replace(s, col=math.nan, row=math.nan, elevation_m=math.nan, active_keys=KeyMask.NONE, speed_mps=0.0)
            reset_f = replace(frame, position_valid=False, body_known=False, north_trusted=False, pitch_locked=False, phase=MotionPhase.IDLE, state=s)
            return _TwinCursor(reset_f, ev.mono_ms, s.body_yaw_deg, False)
        return replace(cursor, frame=frame)


NavGrid = TerrainNavGrid
build_nav_grid_from_terrain_snapshot = TerrainNavGrid.from_terrain_snapshot
