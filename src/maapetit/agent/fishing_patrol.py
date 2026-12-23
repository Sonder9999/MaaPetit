"""Unified multi-lake & full-area auto-fishing patrol planner, micro-step adjuster, and tour snapshot."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .coastal.coast_patrol import CoastPatrolPlan, CoastPatrolPlanner
from .navigation.nav_core_types import (
    CellId,
    KeyMask,
    NavGoal,
    RoutePolicy,
    TravelMode,
    bearing_deg,
    grid_distance,
    wrap180,
    wrap360,
)

if TYPE_CHECKING:
    from .navigation.game_cache_perception import TerrainSnapshot


@dataclass(frozen=True, slots=True)
class CastSector:
    """Fishing cast coverage fan from one shoreline stand cell."""

    stand: CellId
    facing_deg: float
    lake_id: int
    covered_water: frozenset[tuple[int, int]]
    water_center: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LakeStand:
    """Selected multi-lake patrol stand in tour order."""

    stand_id: int
    lake_id: int
    cell: CellId
    facing_deg: float
    covered_count: int
    hotspot_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class PatrolTourSnapshot:
    """Standard precompiled patrol tour snapshot consumed by the floating minimap overlay."""

    tour_points: tuple[tuple[float, float], ...]
    current_index: int
    visited_indices: tuple[int, ...]
    target_xy: tuple[float, float] | None
    heading_deg: float
    mode: str = "inland"
    lap_index: int = 1
    reanchored_seq: int = 0
    point_headings: tuple[float, ...] = ()

    def to_dict(self, *, tile_px: float | None = None) -> dict[str, Any]:
        """Serialize to standard dict schema aligned with minimap_bridge / MinimapFishingTour."""
        scale = float(tile_px) if tile_px is not None and tile_px > 0.0 else 1.0
        coord_space = "pano_px" if (tile_px is not None and tile_px > 0.0) else "world_grid"
        points: list[dict[str, Any]] = []
        for idx, pt in enumerate(self.tour_points):
            item: dict[str, Any] = {
                "id": idx + 1,
                "x": round(pt[0] * scale, 2),
                "y": round(pt[1] * scale, 2),
            }
            if idx < len(self.point_headings):
                item["view_yaw_deg"] = round(float(wrap360(self.point_headings[idx])), 2)
            points.append(item)
        target = (
            [round(self.target_xy[0] * scale, 2), round(self.target_xy[1] * scale, 2)]
            if self.target_xy is not None
            else None
        )
        return {
            "tour_points": points,
            "current_index": int(self.current_index),
            "visited_indices": [int(i) for i in self.visited_indices],
            "target_xy": target,
            "heading_deg": round(float(wrap360(self.heading_deg)), 2),
            "reanchored_seq": max(0, int(self.reanchored_seq)),
            "coord_space": coord_space,
            "mode": self.mode,
            "lap_index": int(self.lap_index),
            "total_points": len(points),
        }


@dataclass(slots=True)
class LapTimingBreakdown:
    """Per-lap timing breakdown across patrol phases."""

    lap_index: int
    travel_s: float = 0.0
    scan_s: float = 0.0
    cast_s: float = 0.0
    reel_s: float = 0.0
    recovery_s: float = 0.0
    stands_visited: int = 0
    fish_detected: int = 0
    fish_caught: int = 0

    @property
    def total_s(self) -> float:
        return self.travel_s + self.scan_s + self.cast_s + self.reel_s + self.recovery_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "lap_index": self.lap_index,
            "travel_s": round(self.travel_s, 3),
            "scan_s": round(self.scan_s, 3),
            "cast_s": round(self.cast_s, 3),
            "reel_s": round(self.reel_s, 3),
            "recovery_s": round(self.recovery_s, 3),
            "total_s": round(self.total_s, 3),
            "stands_visited": self.stands_visited,
            "fish_detected": self.fish_detected,
            "fish_caught": self.fish_caught,
        }


@dataclass(slots=True)
class FishingPatrolSummary:
    """Aggregate multi-lap fishing patrol telemetry."""

    mode: str
    laps: list[LapTimingBreakdown] = field(default_factory=list)
    aborted: bool = False

    @property
    def total_caught(self) -> int:
        return sum(lap.fish_caught for lap in self.laps)

    @property
    def total_seconds(self) -> float:
        return sum(lap.total_s for lap in self.laps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "laps": [lap.to_dict() for lap in self.laps],
            "total_caught": self.total_caught,
            "total_seconds": round(self.total_seconds, 3),
            "aborted": self.aborted,
        }


class CastSectorModel:
    """Evaluates which inland water cells fall inside a castable fan from a stand."""

    def __init__(
        self,
        *,
        min_range_cells: float = 1.5,
        max_range_cells: float = 7.5,
        half_fov_deg: float = 34.0,
    ) -> None:
        self._min_r = min_range_cells
        self._max_r = max_range_cells
        self._half_fov = half_fov_deg

    def compute_sector(
        self,
        stand: CellId,
        facing_deg: float,
        water_cells: set[tuple[int, int]],
        lake_id: int,
    ) -> CastSector:
        covered: set[tuple[int, int]] = set()
        sx, sy = 0.0, 0.0
        for wc, wr in water_cells:
            dc, dr = wc - stand.col, wr - stand.row
            dist = math.hypot(dc, dr)
            if dist < self._min_r or dist > self._max_r:
                continue
            ang = bearing_deg(float(dc), float(dr))
            if abs(wrap180(ang - facing_deg)) <= self._half_fov:
                covered.add((wc, wr))
                sx += wc
                sy += wr
        center = (sx / len(covered), sy / len(covered)) if covered else (float(stand.col), float(stand.row))
        return CastSector(stand, wrap360(facing_deg), lake_id, frozenset(covered), center)


class LakeStandGenerator:
    """Discovers all inland water bodies and generates candidate bank stands with CastSectors."""

    def __init__(
        self,
        sector_model: CastSectorModel | None = None,
        *,
        min_lake_cells: int = 12,
        stand_stride: int = 2,
    ) -> None:
        self._sector = sector_model or CastSectorModel()
        self._min_lake_cells = max(1, min_lake_cells)
        self._stride = max(1, stand_stride)

    def discover_lakes(self, snapshot: TerrainSnapshot) -> dict[int, set[tuple[int, int]]]:
        """Segment inland water mask into connected lake components."""
        mask = snapshot.inland_water.astype(np.uint8)
        n_labels, labels = cv2.connectedComponents(mask, connectivity=4)
        lakes: dict[int, set[tuple[int, int]]] = {}
        for lid in range(1, n_labels):
            ys, xs = np.where(labels == lid)
            if len(xs) >= self._min_lake_cells:
                lakes[lid] = {(int(c), int(r)) for c, r in zip(xs, ys, strict=True)}
        return lakes

    def generate_candidates(self, snapshot: TerrainSnapshot) -> tuple[dict[int, set[tuple[int, int]]], list[CastSector]]:
        """Generate candidate CastSectors around every discovered inland lake."""
        lakes = self.discover_lakes(snapshot)
        walk = snapshot.walkable
        h, w = walk.shape[:2]
        candidates: list[CastSector] = []
        for lid, water in lakes.items():
            bank_cells = self._find_bank_cells(water, walk, w, h)
            for idx, cell in enumerate(bank_cells):
                if idx % self._stride != 0:
                    continue
                facing = self._water_facing_deg(cell, water)
                sec = self._sector.compute_sector(cell, facing, water, lid)
                if sec.covered_water:
                    candidates.append(sec)
        return lakes, candidates

    @staticmethod
    def _find_bank_cells(
        water: set[tuple[int, int]],
        walk: np.ndarray[Any, Any],
        w: int,
        h: int,
    ) -> list[CellId]:
        seen: set[tuple[int, int]] = set()
        out: list[CellId] = []
        for wc, wr in water:
            for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                nc, nr = wc + dc, wr + dr
                if (nc, nr) in seen or (nc, nr) in water:
                    continue
                if 0 <= nr < h and 0 <= nc < w and bool(walk[nr, nc]):
                    seen.add((nc, nr))
                    out.append(CellId(nc, nr, 0))
        out.sort(key=lambda c: (c.row, c.col))
        return out

    @staticmethod
    def _water_facing_deg(cell: CellId, water: set[tuple[int, int]]) -> float:
        sx, sy = 0.0, 0.0
        for wc, wr in water:
            dc, dr = wc - cell.col, wr - cell.row
            d = math.hypot(dc, dr)
            if 0.5 <= d <= 8.0:
                sx += dc / d
                sy += dr / d
        return bearing_deg(sx, sy) if (abs(sx) > 1e-6 or abs(sy) > 1e-6) else 0.0


class FishingHotspotRecorder:
    """Tracks fish sightings and catches per stand cell to bias subsequent patrol laps."""

    def __init__(self, *, decay: float = 0.85) -> None:
        self._decay = max(0.1, min(1.0, decay))
        self._weights: dict[tuple[int, int], float] = {}

    def record_hit(self, cell: CellId, *, caught: bool = False) -> float:
        key = (cell.col, cell.row)
        bonus = 2.0 if caught else 1.0
        self._weights[key] = self._weights.get(key, 0.0) + bonus
        return self._weights[key]

    def decay_all(self) -> None:
        self._weights = {k: v * self._decay for k, v in self._weights.items() if v * self._decay >= 0.05}

    def weight_for(self, cell: CellId) -> float:
        return self._weights.get((cell.col, cell.row), 0.0)

    def to_dict(self) -> dict[str, float]:
        return {f"{c},{r}": round(v, 3) for (c, r), v in self._weights.items()}


class LakeCoveragePlanner:
    """Unified multi-lake set-cover planner avoiding single-lake isolation and view penalties."""

    def __init__(
        self,
        generator: LakeStandGenerator | None = None,
        *,
        coverage_target: float = 0.90,
        min_new_cells: int = 3,
    ) -> None:
        self._gen = generator or LakeStandGenerator()
        self._target = max(0.1, min(1.0, coverage_target))
        self._min_new = max(1, min_new_cells)

    def plan(
        self,
        snapshot: TerrainSnapshot,
        start_cell: CellId,
        *,
        hotspots: FishingHotspotRecorder | None = None,
    ) -> tuple[LakeStand, ...]:
        """Select a unified minimal set of stands covering all lakes and order into a short tour."""
        lakes, candidates = self._gen.generate_candidates(snapshot)
        if not lakes or not candidates:
            return ()
        all_water: set[tuple[int, int]] = set()
        for cells in lakes.values():
            all_water.update(cells)
        selected = self._greedy_cover(all_water, candidates, hotspots)
        ordered = self._order_tour(selected, start_cell)
        return tuple(
            LakeStand(
                stand_id=idx,
                lake_id=sec.lake_id,
                cell=sec.stand,
                facing_deg=sec.facing_deg,
                covered_count=len(sec.covered_water),
                hotspot_weight=hotspots.weight_for(sec.stand) if hotspots is not None else 0.0,
            )
            for idx, sec in enumerate(ordered)
        )

    def _greedy_cover(
        self,
        all_water: set[tuple[int, int]],
        candidates: list[CastSector],
        hotspots: FishingHotspotRecorder | None,
    ) -> list[CastSector]:
        uncovered = set(all_water)
        goal_covered = math.ceil(len(all_water) * self._target)
        picked: list[CastSector] = []
        pool = list(candidates)
        while pool and (len(all_water) - len(uncovered)) < goal_covered:
            best = max(pool, key=lambda s: self._score_sector(s, uncovered, hotspots))
            gain = len(best.covered_water & uncovered)
            if gain < self._min_new:
                break
            picked.append(best)
            uncovered -= best.covered_water
            pool.remove(best)
        return picked

    @staticmethod
    def _score_sector(
        sec: CastSector,
        uncovered: set[tuple[int, int]],
        hotspots: FishingHotspotRecorder | None,
    ) -> float:
        gain = float(len(sec.covered_water & uncovered))
        bonus = hotspots.weight_for(sec.stand) * 2.0 if hotspots is not None else 0.0
        return gain + bonus

    @staticmethod
    def _order_tour(sectors: list[CastSector], start: CellId) -> list[CastSector]:
        if len(sectors) <= 1:
            return list(sectors)
        rem = list(sectors)
        cur = start
        ordered: list[CastSector] = []
        while rem:
            nxt = min(rem, key=lambda s: grid_distance(s.stand.col - cur.col, s.stand.row - cur.row))
            ordered.append(nxt)
            rem.remove(nxt)
            cur = nxt.stand
        return LakeCoveragePlanner._two_opt(ordered)

    @staticmethod
    def _two_opt(route: list[CastSector]) -> list[CastSector]:
        n = len(route)
        if n < 4:
            return route
        improved = True
        while improved:
            improved = False
            for i in range(n - 2):
                for j in range(i + 2, n - 1):
                    d_old = (
                        grid_distance(route[i].stand.col - route[i + 1].stand.col, route[i].stand.row - route[i + 1].stand.row)
                        + grid_distance(route[j].stand.col - route[j + 1].stand.col, route[j].stand.row - route[j + 1].stand.row)
                    )
                    d_new = (
                        grid_distance(route[i].stand.col - route[j].stand.col, route[i].stand.row - route[j].stand.row)
                        + grid_distance(route[i + 1].stand.col - route[j + 1].stand.col, route[i + 1].stand.row - route[j + 1].stand.row)
                    )
                    if d_new + 1e-6 < d_old:
                        route[i + 1 : j + 1] = reversed(route[i + 1 : j + 1])
                        improved = True
        return route


@dataclass(frozen=True, slots=True)
class MicroStepCommand:
    """Single camera-frame micro-step adjustment avoiding RestoreView re-anchoring."""

    keys: KeyMask
    hold_ms: float
    world_dx_cells: float
    world_dy_cells: float


class CameraStepAdjuster:
    """Computes micro-step key commands in rotated camera coordinates without resetting north."""

    def __init__(
        self,
        *,
        walk_cells_per_sec: float = 2.9924,
        min_step_cells: float = 0.25,
        max_step_cells: float = 2.5,
        min_hold_ms: float = 60.0,
        max_hold_ms: float = 650.0,
    ) -> None:
        self._speed = max(0.5, walk_cells_per_sec)
        self._min_step = min_step_cells
        self._max_step = max_step_cells
        self._min_ms = min_hold_ms
        self._max_ms = max_hold_ms

    def compute_step(
        self,
        world_dx_cells: float,
        world_dy_cells: float,
        camera_yaw_deg: float,
    ) -> MicroStepCommand | None:
        """Project desired world offset onto rotated camera axes and return a discrete WASD micro-step."""
        dist = math.hypot(world_dx_cells, world_dy_cells)
        if dist < self._min_step:
            return None
        clamped = min(dist, self._max_step)
        rad = math.radians(camera_yaw_deg)
        # Camera forward is (sin(yaw), -cos(yaw)); camera right is (cos(yaw), sin(yaw))
        cam_fwd = world_dx_cells * math.sin(rad) - world_dy_cells * math.cos(rad)
        cam_right = world_dx_cells * math.cos(rad) + world_dy_cells * math.sin(rad)
        keys = self._quantize_keys(cam_fwd, cam_right)
        if keys == KeyMask.NONE:
            return None
        hold_ms = max(self._min_ms, min(self._max_ms, (clamped / self._speed) * 1000.0))
        return MicroStepCommand(keys=keys, hold_ms=hold_ms, world_dx_cells=world_dx_cells, world_dy_cells=world_dy_cells)

    @staticmethod
    def _quantize_keys(cam_fwd: float, cam_right: float) -> KeyMask:
        ang = math.degrees(math.atan2(cam_right, cam_fwd))
        keys = KeyMask.NONE
        if -67.5 <= ang <= 67.5:
            keys |= KeyMask.W
        elif ang >= 112.5 or ang <= -112.5:
            keys |= KeyMask.S
        if 22.5 <= ang <= 157.5:
            keys |= KeyMask.D
        elif -157.5 <= ang <= -22.5:
            keys |= KeyMask.A
        return keys


def build_patrol_tour_snapshot(
    *,
    stands: tuple[LakeStand, ...] = (),
    coast_plan: CoastPatrolPlan | None = None,
    current_index: int = 0,
    visited_indices: list[int] | tuple[int, ...] = (),
    mode: str = "inland",
) -> PatrolTourSnapshot:
    """Build a standard PatrolTourSnapshot from inland lake stands and/or coastal sites."""
    pts: list[tuple[float, float]] = [(float(s.cell.col), float(s.cell.row)) for s in stands]
    headings: list[float] = [float(s.facing_deg) for s in stands]
    if coast_plan is not None:
        pts.extend(coast_plan.tour_points)
        headings.extend(float(site.sea_facing_deg) for site in coast_plan.sites)
    idx = max(0, min(current_index, len(pts) - 1)) if pts else 0
    target = pts[idx] if pts else None
    heading = headings[idx] if idx < len(headings) else 0.0
    return PatrolTourSnapshot(
        tour_points=tuple(pts),
        current_index=idx,
        visited_indices=tuple(visited_indices),
        target_xy=target,
        heading_deg=heading,
        mode=mode,
        lap_index=1,
        point_headings=tuple(headings),
    )


class FishingPatrolRunner:
    """Runs multi-lap full-area fishing patrol (inland, coastal, or combined) with telemetry."""

    def __init__(
        self,
        navigate_to: Callable[[NavGoal, RoutePolicy], bool],
        *,
        scan_and_fish: Callable[[NavGoal], tuple[bool, bool, float, float]] | None = None,
        on_snapshot: Callable[[PatrolTourSnapshot], None] | None = None,
        hotspots: FishingHotspotRecorder | None = None,
        clock_s: Callable[[], float] = time.monotonic,
    ) -> None:
        self._navigate = navigate_to
        self._scan_and_fish = scan_and_fish
        self._on_snapshot = on_snapshot
        self._hotspots = hotspots or FishingHotspotRecorder()
        self._clock = clock_s
        self._lake_planner = LakeCoveragePlanner()
        self._coast_planner = CoastPatrolPlanner()

    def compile_tour(
        self,
        snapshot: TerrainSnapshot,
        start_cell: CellId,
        *,
        mode: str = "full",
    ) -> tuple[tuple[LakeStand, ...], CoastPatrolPlan | None, PatrolTourSnapshot]:
        """Precompile full patrol tour points and initial PatrolTourSnapshot."""
        stands: tuple[LakeStand, ...] = ()
        coast: CoastPatrolPlan | None = None
        if mode in ("inland", "full"):
            stands = self._lake_planner.plan(snapshot, start_cell, hotspots=self._hotspots)
        if mode in ("coast", "full"):
            coast = self._coast_planner.plan(snapshot, start_cell)
        tour_snap = build_patrol_tour_snapshot(stands=stands, coast_plan=coast, mode=mode)
        return stands, coast, tour_snap

    def run_laps(
        self,
        snapshot: TerrainSnapshot,
        start_cell: CellId,
        *,
        mode: str = "full",
        max_laps: int = 1,
        should_stop: Callable[[], bool] | None = None,
    ) -> FishingPatrolSummary:
        """Execute up to max_laps of unified patrol, emitting snapshots and per-lap timings."""
        summary = FishingPatrolSummary(mode=mode)
        cur_cell = start_cell
        for lap_idx in range(1, max(1, max_laps) + 1):
            if should_stop is not None and should_stop():
                summary.aborted = True
                break
            stands, coast, _ = self.compile_tour(snapshot, cur_cell, mode=mode)
            goals = self._build_goals(stands, coast)
            lap = self._run_single_lap(goals, lap_idx, mode, should_stop)
            summary.laps.append(lap)
            if goals:
                cur_cell = goals[-1].cell
            self._hotspots.decay_all()
        return summary

    def _run_single_lap(
        self,
        goals: list[NavGoal],
        lap_idx: int,
        mode: str,
        should_stop: Callable[[], bool] | None,
    ) -> LapTimingBreakdown:
        lap = LapTimingBreakdown(lap_index=lap_idx)
        policy = RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, keep_view_on_step=True)
        pts = tuple((float(g.cell.col), float(g.cell.row)) for g in goals)
        visited: list[int] = []
        for idx, goal in enumerate(goals):
            if should_stop is not None and should_stop():
                break
            snap = PatrolTourSnapshot(
                tour_points=pts,
                current_index=idx,
                visited_indices=tuple(visited),
                target_xy=pts[idx] if idx < len(pts) else None,
                heading_deg=goal.facing_deg or 0.0,
                mode=mode,
                lap_index=lap_idx,
            )
            self._emit_snapshot(snap)
            t0 = self._clock()
            arrived = self._navigate(goal, policy)
            lap.travel_s += max(0.0, self._clock() - t0)
            if not arrived:
                continue
            visited.append(idx)
            lap.stands_visited += 1
            self._run_stand_action(goal, lap)
        return lap

    def _run_stand_action(self, goal: NavGoal, lap: LapTimingBreakdown) -> None:
        if self._scan_and_fish is None:
            return
        detected, caught, scan_s, fish_s = self._scan_and_fish(goal)
        lap.scan_s += max(0.0, scan_s)
        lap.cast_s += max(0.0, fish_s)
        if detected:
            lap.fish_detected += 1
            self._hotspots.record_hit(goal.cell, caught=caught)
        if caught:
            lap.fish_caught += 1

    def _emit_snapshot(self, snap: PatrolTourSnapshot) -> None:
        if self._on_snapshot is not None:
            self._on_snapshot(snap)

    @staticmethod
    def _build_goals(stands: tuple[LakeStand, ...], coast: CoastPatrolPlan | None) -> list[NavGoal]:
        goals = [NavGoal(cell=s.cell, tolerance_cells=1.5, facing_deg=s.facing_deg) for s in stands]
        if coast is not None:
            goals.extend(
                NavGoal(cell=s.cell, tolerance_cells=1.5, facing_deg=s.sea_facing_deg)
                for s in coast.sites
            )
        return goals
