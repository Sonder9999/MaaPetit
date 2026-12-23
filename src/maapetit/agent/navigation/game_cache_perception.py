"""双面 5cm 缓存地形感知、海岸几何提取与统一 TerrainSnapshot 融合引擎。

完整移植 BetterPetitPlanet 的 ``RichCachePerception``、``GameCacheTerrainFuser``、
``CoastGeometry`` 与 ``GameCacheSnapshotService`` 核心算法：
- 区分 NVDB ``Surface_0`` 硬碰撞与 ``Surface_1`` 软净空；
- 构建建筑屋檐 1 格禁落圈（``building_perimeter``, cost=24）与 2 格肩部（cost=5）；
- 融合 UBLK 高程/平静水池/瀑布口/铺路材质与 BTID+NVDB 回退逻辑；
- 提取深海、可涉水浅滩与码头禁入掩膜；
- 输出统一的 ``TerrainSnapshot`` 供扫描对齐、小地图双视图、寻路与钓鱼消费。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from maapetit.agent.img_types import F32Array, MaskBool, U8Array
from .game_cache import GameCacheSet, GameCacheWorld, MapKey, NavGrid, WorldGrid
from .game_cache_ublk import UblkTerrainData, separate_water_and_waterfalls

ZONE_SEA: int = 0
ZONE_BEACH: int = 1
ZONE_GRASS: int = 2

TERRAIN_CLASS_SEA: int = 0
TERRAIN_CLASS_WATER: int = 1
TERRAIN_CLASS_BEACH: int = 2
TERRAIN_CLASS_GRASS: int = 3
TERRAIN_CLASS_CLIFF: int = 5

METERS_PER_TIER: float = 0.6
SUBMERGED_WATERFALL_BED_M: float = -0.35

_DIRS4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIRS8: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


@dataclass(frozen=True, slots=True)
class PerceptionOptions:
    """``build_rich_cache_perception`` 可选输入参数。"""

    ublk: UblkTerrainData | None = None
    road_ublk: UblkTerrainData | None = None
    waterfall_spouts: MaskBool | None = None


@dataclass(slots=True)
class RichCachePerception:
    """双面 5cm NVDB + BTID + UBLK 语义感知掩膜与软代价场。"""

    inland_water: MaskBool
    hard_colliders: MaskBool
    flowers: MaskBool
    soft_buffers: MaskBool
    furniture_priors: MaskBool
    soft_costs: F32Array
    surface1_clearance: MaskBool
    building_perimeter: MaskBool

    def summarize(self) -> dict[str, int]:
        return {
            "inland_water_cells": int(np.count_nonzero(self.inland_water)),
            "hard_collider_cells": int(np.count_nonzero(self.hard_colliders)),
            "flower_cells": int(np.count_nonzero(self.flowers)),
            "soft_buffer_cells": int(np.count_nonzero(self.soft_buffers)),
            "furniture_prior_cells": int(np.count_nonzero(self.furniture_priors)),
            "surface1_clearance_cells": int(np.count_nonzero(self.surface1_clearance)),
            "building_perimeter_cells": int(np.count_nonzero(self.building_perimeter)),
        }


@dataclass(slots=True)
class CoastGeometry:
    """海岸几何：深海、码头安全禁入区与可涉水浅滩。"""

    ocean: MaskBool
    dock_mask: MaskBool
    shallow_shoal: MaskBool

    def is_shallow_shoal(self, col: int, row: int) -> bool:
        rows, cols = self.shallow_shoal.shape
        return 0 <= row < rows and 0 <= col < cols and bool(self.shallow_shoal[row, col])

    def summarize(self) -> dict[str, int]:
        return {
            "ocean_cells": int(np.count_nonzero(self.ocean)),
            "dock_mask_cells": int(np.count_nonzero(self.dock_mask)),
            "shallow_shoal_cells": int(np.count_nonzero(self.shallow_shoal)),
        }


@dataclass(slots=True)
class TerrainSnapshot:
    """统一缓存地形快照（含双面感知、海岸几何、高程与元数据），供 Wave 2 直接消费。"""

    grid: WorldGrid
    nav: NavGrid
    layers: dict[str, MaskBool]
    coast_ground: U8Array
    terrain_grid: U8Array
    inland_water: MaskBool
    waterfall_spouts: MaskBool
    land_elevation: NDArray[np.int16]
    water_elevation: NDArray[np.int16]
    road_grid: U8Array
    perception: RichCachePerception
    coast_geometry: CoastGeometry
    walkable: MaskBool
    cliff_mask: MaskBool
    ublk: UblkTerrainData | None = None
    uid: str = ""
    map_key: MapKey | None = None
    source: str = "btid_nvdb_fusion"
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.grid.height), int(self.grid.width))

    def summarize(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "uid": self.uid,
            "map_key": None if self.map_key is None else self.map_key.prefix,
            "width": int(self.grid.width),
            "height": int(self.grid.height),
            "meters_per_cell": float(self.grid.meters_per_cell),
            "ublk_enabled": self.ublk is not None,
            "walkable_cells": int(np.count_nonzero(self.walkable)),
            "cliff_cells": int(np.count_nonzero(self.cliff_mask)),
            "waterfall_spout_cells": int(np.count_nonzero(self.waterfall_spouts)),
            "road_cells": int(np.count_nonzero(self.road_grid != 0)),
            "perception": self.perception.summarize(),
            "coast": self.coast_geometry.summarize(),
        }


def _layer_mask(layers: Mapping[str, MaskBool], name: str, shape: tuple[int, int]) -> MaskBool:
    found = layers.get(name)
    if found is None:
        return np.zeros(shape, dtype=np.bool_)
    arr = np.asarray(found, dtype=np.bool_)
    return arr if arr.shape == shape else np.zeros(shape, dtype=np.bool_)


def _flood_exterior_false_mask(solid_mask: MaskBool) -> MaskBool:
    """从四周边界 4-连通漫水，返回与外边界连通的 ``~solid_mask`` 区域。"""
    rows, cols = solid_mask.shape
    padded = np.ones((rows + 2, cols + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = np.where(solid_mask, np.uint8(0), np.uint8(1))
    ff_mask = np.zeros((rows + 4, cols + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), (2,), flags=4)
    return padded[1:-1, 1:-1] == 2


def compute_coast_ground(
    nav: NavGrid,
    layers: Mapping[str, MaskBool],
) -> U8Array:
    """融合 NVDB 与 BTID 推导 ``ZoneSea(0)/ZoneBeach(1)/ZoneGrass(2)`` 海岸分类图。"""
    shape = (int(nav.height.shape[0]), int(nav.height.shape[1]))
    catching = _layer_mask(layers, "SeaCatchingArea", shape)
    raw_beach = _layer_mask(layers, "Beach", shape)
    nav_h = np.asarray(nav.height, dtype=np.float32)
    nav_cov = np.asarray(nav.coverage, dtype=np.float32)

    submerged_catching = catching & np.isfinite(nav_h) & (nav_h < -0.22)
    beach = raw_beach & (~submerged_catching)
    coast = beach | catching

    above_shore = (nav_cov >= 0.35) & np.isfinite(nav_h) & (nav_h >= -0.05)
    land_ev = np.zeros(shape, dtype=np.bool_)
    for name in ("OpenArea", "RiverBank", "Cliff", "Farmland", "Fishing"):
        land_ev |= _layer_mask(layers, name, shape)
    land_ev &= ~coast
    land = (above_shore | land_ev) & (~coast)

    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    closed = cv2.morphologyEx(land.astype(np.uint8), cv2.MORPH_CLOSE, cross) > 0
    land |= closed & (~coast)

    n_cc, labels = cv2.connectedComponents(land.astype(np.uint8), connectivity=4)
    if n_cc > 1:
        valid_labels = set(np.unique(labels[land_ev]).tolist()) - {0}
        if valid_labels:
            keep = np.isin(labels, list(valid_labels))
            land &= keep
        else:
            land[:] = False

    outer_sea = _flood_exterior_false_mask(land)
    land |= (~outer_sea) & (~coast)

    ground = np.full(shape, ZONE_SEA, dtype=np.uint8)
    ground[land] = ZONE_GRASS
    ground[beach] = ZONE_BEACH
    return ground


def expand_btid_water_to_vertex_lattice(btid_water: MaskBool, ground: U8Array) -> MaskBool:
    """将 BTID 单元格水体 2x2 扩展到 5x5/chunk 顶点晶格，仅保留草地内点。"""
    rows, cols = btid_water.shape
    expanded = np.zeros((rows, cols), dtype=np.bool_)
    if not np.any(btid_water):
        return expanded
    ys, xs = np.nonzero(btid_water)
    grass = ground == ZONE_GRASS
    for dr in (0, 1):
        ny = ys + dr
        ok_y = ny < rows
        for dc in (0, 1):
            nx = xs + dc
            ok = ok_y & (nx < cols)
            if np.any(ok):
                ry = ny[ok]
                rx = nx[ok]
                expanded[ry, rx] |= grass[ry, rx]
    return expanded


def detect_inland_water_detailed(
    ground: U8Array,
    nav: NavGrid,
    layers: Mapping[str, MaskBool],
    *,
    align_btid_to_vertex: bool = False,
) -> tuple[MaskBool, MaskBool]:
    """重建内陆水体（RiverBank 闭合洞 + Fishing + 相邻瀑布跌水床 Y<=-0.35m）。"""
    shape = (int(ground.shape[0]), int(ground.shape[1]))
    river_bank = _layer_mask(layers, "RiverBank", shape)
    open_area = _layer_mask(layers, "OpenArea", shape)
    fishing = _layer_mask(layers, "Fishing", shape)

    outside_bank = _flood_exterior_false_mask(river_bank)
    grass = ground == ZONE_GRASS
    btid_water = grass & (((~outside_bank) & (~open_area)) | fishing)
    water = expand_btid_water_to_vertex_lattice(btid_water, ground) if align_btid_to_vertex else btid_water.copy()

    nav_h = np.asarray(nav.height, dtype=np.float32)
    submerged = grass & (~water) & np.isfinite(nav_h) & (nav_h <= SUBMERGED_WATERFALL_BED_M)
    drop_beds = np.zeros(shape, dtype=np.bool_)
    if np.any(submerged):
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        water_dil = cv2.dilate(water.astype(np.uint8), cross) > 0
        n_cc, labels = cv2.connectedComponents(submerged.astype(np.uint8), connectivity=4)
        if n_cc > 1:
            touch_ids = set(np.unique(labels[submerged & water_dil]).tolist()) - {0}
            if touch_ids:
                hit = submerged & np.isin(labels, list(touch_ids))
                water |= hit
                drop_beds |= hit
    return water, drop_beds


def _apply_ublk_corner_water(
    water: MaskBool,
    ground: U8Array,
    ublk: UblkTerrainData,
) -> None:
    ublk_pools, _ = separate_water_and_waterfalls(ublk)
    w_cov = ublk.vertex_covered if ublk.water_covered is None else ublk.water_covered
    cov4 = w_cov[:-1, :-1] & w_cov[:-1, 1:] & w_cov[1:, :-1] & w_cov[1:, 1:]
    wet4 = ublk_pools[:-1, :-1] | ublk_pools[:-1, 1:] | ublk_pools[1:, :-1] | ublk_pools[1:, 1:]
    apply_mask = cov4 & (ground[:-1, :-1] == ZONE_GRASS)
    water[:-1, :-1] = np.where(apply_mask, wet4, water[:-1, :-1])


def _compute_flat_interior_mask(
    ground: U8Array,
    water: MaskBool,
    cliff: MaskBool,
    nav_height: F32Array,
) -> MaskBool:
    """5x5 有限高度跨度 <= 0.20m 且 3x3 邻域无水无崖的平坦内陆草地掩膜。"""
    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    near_hazard = cv2.dilate((water | cliff).astype(np.uint8), k3) > 0
    finite = np.isfinite(nav_height)
    h_for_max = np.where(finite, nav_height, np.float32(-1e9))
    h_for_min = np.where(finite, nav_height, np.float32(1e9))
    # 边界用极值填充，保持与 BPP 跳过越界邻域一致。
    max_5 = cv2.dilate(h_for_max, k5, borderType=cv2.BORDER_CONSTANT, borderValue=(-1e9,))
    min_5 = cv2.erode(h_for_min, k5, borderType=cv2.BORDER_CONSTANT, borderValue=(1e9,))
    has_finite = cv2.dilate(finite.astype(np.uint8), k5, borderType=cv2.BORDER_CONSTANT, borderValue=(0,)) > 0
    span_ok = has_finite & ((max_5 - min_5) <= 0.20)
    return (ground == ZONE_GRASS) & (~water) & (~near_hazard) & span_ok


def _extract_subcell_flags(nav: NavGrid, shape: tuple[int, int]) -> tuple[MaskBool, MaskBool]:
    sub = nav.subcell_collider_map
    scale = int(nav.subcell_scale)
    if sub is None or scale <= 0:
        empty = np.zeros(shape, dtype=np.bool_)
        return empty, empty.copy()
    rows, cols = shape
    if sub.shape != (rows * scale, cols * scale):
        empty = np.zeros(shape, dtype=np.bool_)
        return empty, empty.copy()
    blocks = sub.reshape(rows, scale, cols, scale)
    return np.any(blocks == 2, axis=(1, 3)), np.any(blocks == 1, axis=(1, 3))


def _apply_building_perimeter(
    hard: MaskBool,
    flowers: MaskBool,
    costs: F32Array,
) -> MaskBool:
    """对 >= 8 格连通硬碰撞建筑施加 1 格屋檐禁落圈（cost=24）与 2 格外圈肩部（cost=5）。"""
    building_perimeter = np.zeros_like(hard, dtype=np.bool_)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(hard.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return building_perimeter
    large_ids = [idx for idx in range(1, n_cc) if int(stats[idx, cv2.CC_STAT_AREA]) >= 8]
    if not large_ids:
        return building_perimeter
    buildings = np.isin(labels, large_ids).astype(np.uint8)
    ring1 = (cv2.dilate(buildings, np.ones((3, 3), dtype=np.uint8)) > 0) & (~hard)
    ring2 = (cv2.dilate(buildings, np.ones((5, 5), dtype=np.uint8)) > 0) & (~hard) & (~ring1)
    building_perimeter[ring1] = True
    costs[ring1] = np.maximum(costs[ring1], np.float32(24.0))
    outer_shoulder = ring2 & (~flowers)
    costs[outer_shoulder] = np.maximum(costs[outer_shoulder], np.float32(5.0))
    return building_perimeter


def build_rich_cache_perception(
    ground: U8Array,
    fallback_water: MaskBool,
    nav: NavGrid,
    layers: Mapping[str, MaskBool],
    options: PerceptionOptions | None = None,
) -> RichCachePerception:
    """构建双面 5cm ``RichCachePerception``，严格区分硬碰撞、软净空、花田与屋檐禁落圈。"""
    opts = PerceptionOptions() if options is None else options
    shape = (int(ground.shape[0]), int(ground.shape[1]))
    water = np.asarray(fallback_water, dtype=np.bool_).copy()
    if opts.ublk is not None:
        _apply_ublk_corner_water(water, ground, opts.ublk)

    cliff = _layer_mask(layers, "Cliff", shape)
    open_area = _layer_mask(layers, "OpenArea", shape)
    spouts = (
        np.asarray(opts.waterfall_spouts, dtype=np.bool_)
        if opts.waterfall_spouts is not None
        else np.zeros(shape, dtype=np.bool_)
    )
    active = (ground == ZONE_GRASS) & (~water) & (~cliff) & (~spouts)

    c0 = np.asarray(nav.coverage, dtype=np.float32)
    c1 = c0 if nav.surface1_coverage is None else np.asarray(nav.surface1_coverage, dtype=np.float32)
    full_hole = (~np.isfinite(nav.height)) | (c0 < 0.35)
    sub_hole, sub_margin = _extract_subcell_flags(nav, shape)
    cutout = ((c0 < 0.95) | sub_hole) & (c1 <= c0 + 0.02)
    flat_interior = _compute_flat_interior_mask(ground, water, cliff, nav.height)

    flowers = active & (nav.flags == 16) & (~full_hole)
    hard = active & (~flowers) & flat_interior & (full_hole | cutout)
    buffers = active & (nav.flags == 8) & (~hard) & (~full_hole)

    road_src = opts.road_ublk if opts.road_ublk is not None else opts.ublk
    paved = (
        road_src.cell_covered & (road_src.cell_road != 0)
        if road_src is not None
        else np.zeros(shape, dtype=np.bool_)
    )
    furniture = active & flat_interior & (~hard) & (~flowers) & (~open_area) & (~paved)

    costs = np.zeros(shape, dtype=np.float32)
    costs[buffers] = np.float32(0.15)
    costs[furniture] = np.float32(6.0)

    surface1_clearance = active & (~hard) & (~flowers) & (c0 >= 0.95) & (((c0 - c1) >= 0.06) | sub_margin)
    costs[surface1_clearance] = np.maximum(costs[surface1_clearance], np.float32(1.5))

    near_prop = (cv2.dilate((hard | furniture).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0)
    prop_ring = near_prop & (~hard) & (~flowers)
    costs[prop_ring] = np.maximum(costs[prop_ring], np.float32(1.5))

    building_perimeter = _apply_building_perimeter(hard, flowers, costs)
    return RichCachePerception(
        inland_water=water,
        hard_colliders=hard,
        flowers=flowers,
        soft_buffers=buffers,
        furniture_priors=furniture,
        soft_costs=costs,
        surface1_clearance=surface1_clearance,
        building_perimeter=building_perimeter,
    )


def extract_coast_geometry(
    terrain_grid: U8Array,
    nav: NavGrid,
    perception: RichCachePerception,
    meters_per_cell: float = METERS_PER_TIER,
) -> CoastGeometry:
    """提取深海、可涉水浅滩与码头安全禁入区（完整还原 BPP ``CoastGeometry.Extract``）。"""
    tg = np.asarray(terrain_grid, dtype=np.uint8)
    exterior_solid = (tg > 1) | perception.inland_water
    exterior_water = _flood_exterior_false_mask(exterior_solid)

    s1 = nav.surface1_coverage
    is_sea_catching = (tg == 1) & (True if s1 is None else (s1 >= 0.55))
    is_wading = (
        (tg == 0) & (s1 >= 0.55) & (nav.flags != 0)
        if s1 is not None
        else np.zeros_like(exterior_water, dtype=np.bool_)
    )
    shallow_shoal = (
        exterior_water
        & (is_sea_catching | is_wading)
        & (~perception.inland_water)
        & (~perception.hard_colliders)
        & np.isfinite(nav.height)
        & (nav.coverage >= 0.75)
        & (nav.height <= 0.02)
    )

    ocean = _flood_exterior_false_mask(exterior_solid | shallow_shoal)

    raised = (
        (exterior_water | (tg == TERRAIN_CLASS_BEACH))
        & (nav.coverage >= 0.35)
        & np.isfinite(nav.height)
        & (nav.height > 0.02)
    )
    dock_mask = np.zeros_like(exterior_water, dtype=np.bool_)
    n_cc, labels = cv2.connectedComponents(raised.astype(np.uint8), connectivity=4)
    cell_area = float(meters_per_cell) * float(meters_per_cell)
    radius = max(1, int(math.ceil(1.8 / max(1e-3, float(meters_per_cell)))))
    if n_cc > 1:
        dock_core = np.zeros_like(exterior_water, dtype=np.uint8)
        high_water = exterior_water & np.isfinite(nav.height) & (nav.height >= 0.1)
        for idx in range(1, n_cc):
            comp = labels == idx
            if int(np.count_nonzero(comp & high_water)) * cell_area >= 1.4:
                dock_core[comp] = 1
        if np.any(dock_core):
            k_dock = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
            dock_mask = cv2.dilate(dock_core, k_dock) > 0
            shallow_shoal[dock_mask] = False

    return CoastGeometry(ocean=ocean, dock_mask=dock_mask, shallow_shoal=shallow_shoal)


def _fill_height_gaps(
    level: NDArray[np.int16],
    known: MaskBool,
    ground: U8Array,
    water: MaskBool,
    max_distance: int = 10,
) -> None:
    rows, cols = level.shape
    visited = known.copy()
    ys, xs = np.nonzero(known)
    queue: deque[tuple[int, int, int, int]] = deque(
        (int(r), int(c), 0, int(level[r, c])) for r, c in zip(ys.tolist(), xs.tolist())
    )
    while queue:
        r, c, dist, tier = queue.popleft()
        if dist >= max_distance:
            continue
        for dy, dx in _DIRS4:
            ny, nx = r + dy, c + dx
            if not (0 <= ny < rows and 0 <= nx < cols) or visited[ny, nx]:
                continue
            if ground[ny, nx] != ZONE_GRASS or water[ny, nx]:
                continue
            visited[ny, nx] = True
            level[ny, nx] = tier
            queue.append((ny, nx, dist + 1, tier))


def _propagate_waterfall_drop_elevations(
    result: NDArray[np.int16],
    water: MaskBool,
    drop_beds: MaskBool,
    land_elev: NDArray[np.int16],
    ground: U8Array,
) -> None:
    rows, cols = water.shape
    resolved = np.zeros((rows, cols), dtype=np.bool_)
    queue: deque[tuple[int, int]] = deque()
    ys, xs = np.nonzero(drop_beds & water)
    for r, c in zip(ys.tolist(), xs.tolist()):
        base_elev = int(result[r, c])
        hist: dict[int, int] = {}
        for dy, dx in _DIRS4:
            ny, nx = r + dy, c + dx
            if 0 <= ny < rows and 0 <= nx < cols and ground[ny, nx] == ZONE_GRASS and not water[ny, nx]:
                lv = int(land_elev[ny, nx])
                if lv > base_elev:
                    hist[lv] = hist.get(lv, 0) + 1
        if hist:
            best_lv = min(hist, key=lambda k: (-hist[k], k))
            result[r, c] = best_lv
            resolved[r, c] = True
            queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        tier = int(result[r, c])
        for dy, dx in _DIRS4:
            ny, nx = r + dy, c + dx
            if 0 <= ny < rows and 0 <= nx < cols and drop_beds[ny, nx] and water[ny, nx] and not resolved[ny, nx]:
                result[ny, nx] = tier
                resolved[ny, nx] = True
                queue.append((ny, nx))


def _compute_water_elevations(
    water: MaskBool,
    land_elev: NDArray[np.int16],
    known: MaskBool,
    ground: U8Array,
    drop_beds: MaskBool | None = None,
) -> NDArray[np.int16]:
    rows, cols = water.shape
    result = np.zeros((rows, cols), dtype=np.int16)
    n_cc, labels = cv2.connectedComponents(water.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return result

    ring_hists: list[dict[int, int]] = [{} for _ in range(n_cc)]
    ys, xs = np.nonzero(labels > 0)
    for r, c in zip(ys.tolist(), xs.tolist()):
        lbl = int(labels[r, c])
        hist = ring_hists[lbl]
        for dy, dx in _DIRS8:
            ny, nx = r + dy, c + dx
            if 0 <= ny < rows and 0 <= nx < cols and ground[ny, nx] == ZONE_GRASS and not water[ny, nx] and known[ny, nx]:
                lv = int(land_elev[ny, nx])
                hist[lv] = hist.get(lv, 0) + 1

    mode_elev = np.zeros(n_cc, dtype=np.int16)
    for idx in range(1, n_cc):
        if ring_hists[idx]:
            mode_elev[idx] = max(ring_hists[idx], key=lambda k: ring_hists[idx][k])
    result[labels > 0] = mode_elev[labels[labels > 0]]

    if drop_beds is not None and np.any(drop_beds):
        _propagate_waterfall_drop_elevations(result, water, drop_beds, land_elev, ground)
    return result


def _fuse_with_ublk(
    ground: U8Array,
    nav: NavGrid,
    layers: Mapping[str, MaskBool],
    ublk: UblkTerrainData,
    *,
    align_btid_to_vertex: bool = False,
) -> tuple[MaskBool, MaskBool, NDArray[np.int16], NDArray[np.int16]]:
    shape = (int(ground.shape[0]), int(ground.shape[1]))
    btid_water, _ = detect_inland_water_detailed(
        ground, nav, layers, align_btid_to_vertex=align_btid_to_vertex
    )
    ublk_pools, ublk_spouts = separate_water_and_waterfalls(ublk)
    w_cov = ublk.vertex_covered if ublk.water_covered is None else ublk.water_covered
    e_cov = ublk.vertex_covered if ublk.elevation_covered is None else ublk.elevation_covered
    ublk_tier = np.clip(ublk.vertex_elevation.astype(np.int16), 0, 9)

    grass = ground == ZONE_GRASS
    inland_water = grass & ((w_cov & ublk_pools) | ((~w_cov) & btid_water))
    waterfall_spouts = grass & (~inland_water) & w_cov & ublk_spouts

    water_elev = np.zeros(shape, dtype=np.int16)
    water_elev[inland_water & e_cov] = ublk_tier[inland_water & e_cov]

    land_elev = np.zeros(shape, dtype=np.int16)
    known = np.zeros(shape, dtype=np.bool_)
    ublk_land = grass & (~inland_water) & e_cov
    land_elev[ublk_land] = ublk_tier[ublk_land]
    known[ublk_land] = True

    nav_fallback = (
        grass & (~inland_water) & (~waterfall_spouts) & (~e_cov)
        & np.isfinite(nav.height) & (nav.height >= -0.15) & (nav.coverage >= 0.35)
    )
    if np.any(nav_fallback):
        tiers = np.clip(np.floor(nav.height[nav_fallback] / METERS_PER_TIER + 0.5).astype(np.int16), 0, 9)
        land_elev[nav_fallback] = tiers
        known[nav_fallback] = True

    _fill_height_gaps(land_elev, known, ground, inland_water, max_distance=10)
    return inland_water, waterfall_spouts, land_elev, water_elev


def _fuse_without_ublk(
    ground: U8Array,
    nav: NavGrid,
    layers: Mapping[str, MaskBool],
    *,
    align_btid_to_vertex: bool = False,
) -> tuple[MaskBool, MaskBool, NDArray[np.int16], NDArray[np.int16]]:
    shape = (int(ground.shape[0]), int(ground.shape[1]))
    inland_water, drop_beds = detect_inland_water_detailed(
        ground, nav, layers, align_btid_to_vertex=align_btid_to_vertex
    )
    land_elev = np.zeros(shape, dtype=np.int16)
    valid_land = (
        (ground == ZONE_GRASS) & (~inland_water)
        & np.isfinite(nav.height) & (nav.height >= -0.15) & (nav.coverage >= 0.35)
    )
    known = valid_land.copy()
    if np.any(valid_land):
        land_elev[valid_land] = np.clip(
            np.floor(nav.height[valid_land] / METERS_PER_TIER + 0.5).astype(np.int16), 0, 9
        )
    _fill_height_gaps(land_elev, known, ground, inland_water, max_distance=10)
    water_elev = _compute_water_elevations(inland_water, land_elev, known, ground, drop_beds)
    return inland_water, drop_beds, land_elev, water_elev


def fuse_game_cache_to_snapshot(
    world: GameCacheWorld,
    *,
    ublk: UblkTerrainData | None = None,
    align_btid_to_vertex: bool = False,
) -> TerrainSnapshot:
    """将 ``GameCacheWorld`` 与可选 ``UblkTerrainData`` 融合为统一 ``TerrainSnapshot``。"""
    layer_masks: dict[str, MaskBool] = {name: layer.mask for name, layer in world.layers.items()}
    ground = compute_coast_ground(world.nav, layer_masks)
    shape = (int(world.grid.height), int(world.grid.width))
    use_ublk = ublk is not None and ublk.chunk_count > 0

    if ublk is not None and ublk.chunk_count > 0:
        inland_water, spouts, land_elev, water_elev = _fuse_with_ublk(
            ground, world.nav, layer_masks, ublk, align_btid_to_vertex=align_btid_to_vertex
        )
        road_grid = ublk.cell_road.copy()
        source = "ublk_btid_nvdb_fusion"
    else:
        inland_water, spouts, land_elev, water_elev = _fuse_without_ublk(
            ground, world.nav, layer_masks, align_btid_to_vertex=align_btid_to_vertex
        )
        road_grid = np.zeros(shape, dtype=np.uint8)
        source = "btid_nvdb_fusion"

    perception = build_rich_cache_perception(
        ground,
        inland_water,
        world.nav,
        layer_masks,
        PerceptionOptions(ublk=None, road_ublk=ublk if use_ublk else None, waterfall_spouts=spouts),
    )

    cliff_layer = _layer_mask(layer_masks, "Cliff", shape)
    catching = _layer_mask(layer_masks, "SeaCatchingArea", shape)
    terrain_grid = np.zeros(shape, dtype=np.uint8)
    terrain_grid[(ground == ZONE_SEA) & catching] = TERRAIN_CLASS_WATER
    terrain_grid[ground == ZONE_BEACH] = TERRAIN_CLASS_BEACH
    grass = ground == ZONE_GRASS
    cliff_mask = grass & (~inland_water) & (spouts | cliff_layer)
    plain_grass = grass & (~inland_water) & (~cliff_mask)
    terrain_grid[grass & inland_water] = TERRAIN_CLASS_WATER
    terrain_grid[cliff_mask] = TERRAIN_CLASS_CLIFF
    terrain_grid[plain_grass] = TERRAIN_CLASS_GRASS

    walkable = (ground == ZONE_BEACH) | (
        plain_grass & (~perception.hard_colliders) & (world.nav.coverage >= 0.35)
    )
    coast = extract_coast_geometry(
        terrain_grid, world.nav, perception, meters_per_cell=world.grid.meters_per_cell
    )

    snapshot = TerrainSnapshot(
        grid=world.grid,
        nav=world.nav,
        layers=layer_masks,
        coast_ground=ground,
        terrain_grid=terrain_grid,
        inland_water=inland_water,
        waterfall_spouts=spouts,
        land_elevation=land_elev,
        water_elevation=water_elev,
        road_grid=road_grid,
        perception=perception,
        coast_geometry=coast,
        walkable=walkable,
        cliff_mask=cliff_mask,
        ublk=ublk if use_ublk else None,
        uid=world.uid,
        map_key=world.key,
        source=source,
    )
    snapshot.stats = snapshot.summarize()
    return snapshot


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = str(path_a.resolve()).rstrip("\\/") + "\\"
    b = str(path_b.resolve()).rstrip("\\/") + "\\"
    return a.lower().startswith(b.lower()) or b.lower().startswith(a.lower())


def sync_readonly_cache_snapshot(
    cache_set: GameCacheSet,
    destination_root: Path | str,
) -> Path:
    """将游戏本地只读缓存安全拷贝为不可变快照目录，校验拷贝期间未发生写入突变。"""
    if cache_set.nav_path is None or not cache_set.nav_path.is_file():
        raise FileNotFoundError(f"缓存集 {cache_set.prefix} 缺少有效 navmesh 文件")
    src_root = cache_set.root.resolve()
    dest_root = Path(destination_root).resolve()
    if _paths_overlap(dest_root, src_root):
        raise ValueError(f"快照目标目录不能与游戏缓存目录重叠: {dest_root}")

    inputs: list[Path] = [cache_set.nav_path]
    inputs.extend(cache_set.btid_paths[k] for k in sorted(cache_set.btid_paths))
    if cache_set.ublk_path is not None and cache_set.ublk_path.is_file():
        inputs.append(cache_set.ublk_path)

    rel_paths = [p.resolve().relative_to(src_root) for p in inputs]
    before_meta = [(int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in inputs]
    digest_text = "\n".join(
        f"{rel.as_posix()}|{sz}|{mt}" for rel, (sz, mt) in zip(rel_paths, before_meta)
    )
    digest = hashlib.sha256(digest_text.encode("utf-8")).hexdigest()[:24]
    published = dest_root / digest
    if published.is_dir() and all((published / rel).is_file() for rel in rel_paths):
        return published

    dest_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".sync-", dir=dest_root))
    try:
        for src, rel in zip(inputs, rel_paths):
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for src, expected in zip(inputs, before_meta):
            stat = src.stat()
            if (int(stat.st_size), int(stat.st_mtime_ns)) != expected:
                raise OSError("拷贝过程中游戏缓存发生更新，请稍后重试。")
        if published.exists():
            shutil.rmtree(published)
        staging.rename(published)
        return published
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


__all__ = [
    "CoastGeometry",
    "METERS_PER_TIER",
    "PerceptionOptions",
    "RichCachePerception",
    "SUBMERGED_WATERFALL_BED_M",
    "TERRAIN_CLASS_BEACH",
    "TERRAIN_CLASS_CLIFF",
    "TERRAIN_CLASS_GRASS",
    "TERRAIN_CLASS_SEA",
    "TERRAIN_CLASS_WATER",
    "TerrainSnapshot",
    "ZONE_BEACH",
    "ZONE_GRASS",
    "ZONE_SEA",
    "build_rich_cache_perception",
    "compute_coast_ground",
    "detect_inland_water_detailed",
    "expand_btid_water_to_vertex_lattice",
    "extract_coast_geometry",
    "fuse_game_cache_to_snapshot",
    "sync_readonly_cache_snapshot",
]
