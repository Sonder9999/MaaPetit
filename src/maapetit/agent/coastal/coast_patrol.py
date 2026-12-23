"""Coastal patrol planning and continuous move-scan sweep runner (Nav V2 port)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..navigation.nav_core_types import (
    CellId,
    NavGoal,
    Region,
    RoutePolicy,
    TravelMode,
    bearing_deg,
    grid_distance,
)

if TYPE_CHECKING:
    from ..navigation.game_cache_perception import TerrainSnapshot


@dataclass(frozen=True, slots=True)
class CoastSite:
    """Single coastal observation / casting site along the shoreline."""

    site_id: int
    cell: CellId
    sea_facing_deg: float
    contour_index: int
    is_dock_exit: bool = False


@dataclass(frozen=True, slots=True)
class DockDeparturePlan:
    """Computed exit maneuver off the island dock onto the nearest safe beach cell."""

    on_dock: bool
    exit_cell: CellId | None
    departure_deg: float


@dataclass(frozen=True, slots=True)
class CoastPatrolPlan:
    """Compiled full-perimeter coastal patrol plan."""

    departure: DockDeparturePlan
    contour: tuple[CellId, ...]
    sites: tuple[CoastSite, ...]
    clockwise: bool = True

    @property
    def tour_points(self) -> list[tuple[float, float]]:
        return [(float(s.cell.col), float(s.cell.row)) for s in self.sites]


@dataclass(slots=True)
class CoastSweepResult:
    """Outcome summary of one coastal sweep lap."""

    sites_visited: int = 0
    move_scan_hits: int = 0
    casts_attempted: int = 0
    aborted: bool = False
    visited_indices: list[int] = field(default_factory=list)


class DockDeparture:
    """Detects whether the player starts on a dock and computes a safe beach exit cell."""

    @staticmethod
    def plan(
        snapshot: TerrainSnapshot,
        start_cell: CellId,
        *,
        search_radius: int = 24,
    ) -> DockDeparturePlan:
        dock_mask = snapshot.coast_geometry.dock_mask
        h, w = dock_mask.shape[:2]
        if not (0 <= start_cell.row < h and 0 <= start_cell.col < w):
            return DockDeparturePlan(False, None, 0.0)
        if not bool(dock_mask[start_cell.row, start_cell.col]):
            return DockDeparturePlan(False, None, 0.0)
        exit_cell = DockDeparture._find_nearest_beach(snapshot, start_cell, search_radius)
        if exit_cell is None:
            return DockDeparturePlan(True, None, 0.0)
        deg = bearing_deg(float(exit_cell.col - start_cell.col), float(exit_cell.row - start_cell.row))
        return DockDeparturePlan(True, exit_cell, deg)

    @staticmethod
    def _find_nearest_beach(
        snapshot: TerrainSnapshot,
        origin: CellId,
        radius: int,
    ) -> CellId | None:
        cg = snapshot.coast_ground
        dock = snapshot.coast_geometry.dock_mask
        walk = snapshot.walkable
        h, w = cg.shape[:2]
        best: tuple[float, CellId] | None = None
        r0, r1 = max(0, origin.row - radius), min(h, origin.row + radius + 1)
        c0, c1 = max(0, origin.col - radius), min(w, origin.col + radius + 1)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if cg[r, c] != 1 or dock[r, c] or not walk[r, c]:
                    continue
                d = grid_distance(c - origin.col, r - origin.row)
                if best is None or d < best[0]:
                    best = (d, CellId(c, r, 0))
        return best[1] if best is not None else None


class CoastContour:
    """Extracts and orders the coastal shoreline contour from a TerrainSnapshot."""

    @staticmethod
    def extract(snapshot: TerrainSnapshot, *, clockwise: bool = True) -> tuple[CellId, ...]:
        """Return shoreline walkable beach cells sorted around the island centroid."""
        shore_cells = CoastContour._find_shore_cells(snapshot)
        if not shore_cells:
            return ()
        cx = sum(c.col for c in shore_cells) / float(len(shore_cells))
        cy = sum(c.row for c in shore_cells) / float(len(shore_cells))
        shore_cells.sort(key=lambda cell: math.atan2(cell.row - cy, cell.col - cx), reverse=not clockwise)
        return tuple(shore_cells)

    @staticmethod
    def nearest_index(contour: tuple[CellId, ...], pos: CellId) -> int:
        if not contour:
            return 0
        return min(
            range(len(contour)),
            key=lambda i: grid_distance(contour[i].col - pos.col, contour[i].row - pos.row),
        )

    @staticmethod
    def sea_facing_deg(snapshot: TerrainSnapshot, cell: CellId) -> float:
        """Compute compass bearing pointing from a beach cell toward adjacent ocean."""
        ocean = snapshot.coast_geometry.ocean
        h, w = ocean.shape[:2]
        sx, sy = 0.0, 0.0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cell.row + dr, cell.col + dc
                if 0 <= nr < h and 0 <= nc < w and bool(ocean[nr, nc]):
                    inv = 1.0 / math.hypot(dc, dr)
                    sx += dc * inv
                    sy += dr * inv
        return bearing_deg(sx, sy) if (abs(sx) > 1e-6 or abs(sy) > 1e-6) else 180.0

    @staticmethod
    def _find_shore_cells(snapshot: TerrainSnapshot) -> list[CellId]:
        cg = snapshot.coast_ground
        ocean = snapshot.coast_geometry.ocean
        dock = snapshot.coast_geometry.dock_mask
        walk = snapshot.walkable
        h, w = cg.shape[:2]
        out: list[CellId] = []
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if cg[r, c] != 1 or not walk[r, c] or dock[r, c]:
                    continue
                if CoastContour._touches_ocean(ocean, r, c):
                    out.append(CellId(c, r, 0))
        return out

    @staticmethod
    def _touches_ocean(ocean: np.ndarray[Any, Any], r: int, c: int) -> bool:
        return bool(
            ocean[r - 1, c] or ocean[r + 1, c] or ocean[r, c - 1] or ocean[r, c + 1]
        )


class CoastSiteGenerator:
    """Samples spaced coastal patrol sites along an ordered CoastContour."""

    def __init__(self, *, min_spacing_cells: float = 8.0) -> None:
        self._spacing = max(2.0, min_spacing_cells)

    def generate(
        self,
        snapshot: TerrainSnapshot,
        contour: tuple[CellId, ...],
        *,
        start_index: int = 0,
    ) -> tuple[CoastSite, ...]:
        if not contour:
            return ()
        n = len(contour)
        ordered = [contour[(start_index + i) % n] for i in range(n)]
        sites: list[CoastSite] = []
        last: CellId | None = None
        for idx, cell in enumerate(ordered):
            if last is not None and grid_distance(cell.col - last.col, cell.row - last.row) < self._spacing:
                continue
            yaw = CoastContour.sea_facing_deg(snapshot, cell)
            sites.append(CoastSite(len(sites), cell, yaw, (start_index + idx) % n))
            last = cell
        return tuple(sites)


class CoastPatrolPlanner:
    """Compiles a complete dock-aware coastal sweep plan from a TerrainSnapshot."""

    def __init__(self, *, min_spacing_cells: float = 8.0) -> None:
        self._generator = CoastSiteGenerator(min_spacing_cells=min_spacing_cells)

    def plan(
        self,
        snapshot: TerrainSnapshot,
        start_cell: CellId,
        *,
        clockwise: bool = True,
    ) -> CoastPatrolPlan:
        departure = DockDeparture.plan(snapshot, start_cell)
        anchor = departure.exit_cell or start_cell
        contour = CoastContour.extract(snapshot, clockwise=clockwise)
        start_idx = CoastContour.nearest_index(contour, anchor)
        sites = self._generator.generate(snapshot, contour, start_index=start_idx)
        return CoastPatrolPlan(departure=departure, contour=contour, sites=sites, clockwise=clockwise)


class CoastSweepRunner:
    """Executes continuous coastal patrol with move-scan (checks fish shadow without breaking gait)."""

    def __init__(
        self,
        navigate_to: Callable[[NavGoal, RoutePolicy], bool],
        *,
        move_scan_fn: Callable[[CoastSite], bool] | None = None,
        on_fish_detected: Callable[[CoastSite], bool] | None = None,
        on_progress: Callable[[int, CoastSite], None] | None = None,
    ) -> None:
        self._navigate = navigate_to
        self._move_scan = move_scan_fn
        self._on_fish = on_fish_detected
        self._on_progress = on_progress

    def run_lap(
        self,
        plan: CoastPatrolPlan,
        *,
        travel_mode: TravelMode = TravelMode.WALK,
        should_stop: Callable[[], bool] | None = None,
    ) -> CoastSweepResult:
        """Traverse all coastal sites in continuous gait, stopping to cast only on fish detections."""
        result = CoastSweepResult()
        policy = RoutePolicy(allow_diagonal=True, mode=travel_mode, keep_view_on_step=True)
        if plan.departure.on_dock and plan.departure.exit_cell is not None:
            dep_goal = NavGoal(cell=plan.departure.exit_cell, tolerance_cells=1.5, facing_deg=plan.departure.departure_deg)
            if not self._navigate(dep_goal, policy):
                result.aborted = True
                return result
        for idx, site in enumerate(plan.sites):
            if should_stop is not None and should_stop():
                result.aborted = True
                break
            if self._on_progress is not None:
                self._on_progress(idx, site)
            goal = NavGoal(cell=site.cell, tolerance_cells=1.5, facing_deg=site.sea_facing_deg)
            if not self._navigate(goal, policy):
                continue
            result.sites_visited += 1
            result.visited_indices.append(idx)
            self._handle_site_scan(site, result)
        return result

    def _handle_site_scan(self, site: CoastSite, result: CoastSweepResult) -> None:
        if self._move_scan is None:
            return
        if self._move_scan(site):
            result.move_scan_hits += 1
            if self._on_fish is not None:
                result.casts_attempted += 1
                self._on_fish(site)


def coast_site_region_mask() -> Region:
    """Canonical region mask for valid coastal patrol stands."""
    return Region.BEACH | Region.RIVER_BANK
