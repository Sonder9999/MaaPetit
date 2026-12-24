"""扫图画布与缓存 TerrainSnapshot 的双模式世界配准引擎。

完整移植 BetterPetitPlanet ``MapWorldRegistration.cs``：
- 自适应外环 Lab 海面聚类（全环离散度 > 24 时自动回落南岸纯海面环带，免疫雪地与裁切）；
- Mode 1 (``FullFourEdge``)：四边覆盖率 >= 0.75 时执行全岛轮廓 IoU + 结构边梯度配准；
- Mode 2 (``SouthCoastDockFallback``)：部分扫描或复杂改建内陆自动降级为南沙滩 + 码头核心
  （``dock_core`` + ``dock_flank_sea`` + 东西侧边一致性）锚定配准。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from maapetit.agent.img_types import F32Array, Frame, MaskBool, U8Array
from .flat_map import ChunkGrid, rectify_to_square_chunks
from .game_cache_perception import TerrainSnapshot, ZONE_BEACH, ZONE_SEA

MODE_FULL_FOUR_EDGE = "FullFourEdge"
MODE_SOUTH_COAST_DOCK_FALLBACK = "SouthCoastDockFallback"

_CHUNK = 16
_MARGIN = 8
_LAND_ALIGNMENT_MIN = 0.50
_FALLBACK_SOUTH_IOU_MIN = 0.45
_FALLBACK_VALID_LAND_IOU_MIN = 0.40
_FALLBACK_SIDE_IOU_MIN = 0.30
_SEA_GRADIENT_MAX = 0.35
_RIM_SPREAD_UNIFORM_THRESH = 24.0
_FULL_EDGE_BAND_COV_MIN = 0.75
_FULL_COVERAGE_MIN = 0.70


@dataclass(frozen=True, slots=True)
class MapWorldAlignment:
    """扫图晶格对齐到世界栅格的配准结果。"""

    aligned_grid: ChunkGrid
    meters_per_cell: float
    residual_col: int
    residual_row: int
    score: float
    iou: float
    coverage: float
    alignment_mode: str = MODE_FULL_FOUR_EDGE
    anchor_iou: float = 0.0

    def to_meta(self) -> dict[str, Any]:
        return {
            "alignment_mode": self.alignment_mode,
            "meters_per_cell": float(self.meters_per_cell),
            "residual_col": int(self.residual_col),
            "residual_row": int(self.residual_row),
            "score": round(float(self.score), 5),
            "iou": round(float(self.iou), 5),
            "coverage": round(float(self.coverage), 5),
            "anchor_iou": round(float(self.anchor_iou), 5),
            "chunks_x": int(self.aligned_grid.chunks_x),
            "chunks_y": int(self.aligned_grid.chunks_y),
        }


@dataclass(slots=True)
class _ClassifiedScan:
    valid: MaskBool
    land: MaskBool
    gradient: F32Array


@dataclass(slots=True)
class _MatchCandidate:
    left: int = 0
    top: int = 0
    score: float = -1.0
    iou: float = 0.0
    coverage: float = 0.0
    anchor_iou: float = 0.0
    west_iou: float = 0.0
    east_iou: float = 0.0
    west_seen: int = 0
    east_seen: int = 0


@dataclass(slots=True)
class _AlignmentRef:
    ground: U8Array
    land: MaskBool
    edges: MaskBool
    south_aware_edges: MaskBool
    in_south_zone: MaskBool
    anchor_solid: MaskBool
    anchor_weight: F32Array
    dock_core: MaskBool
    dock_flank_sea: MaskBool
    shallow_transition: MaskBool
    in_north_band: MaskBool
    in_south_band: MaskBool
    in_west_band: MaskBool
    in_east_band: MaskBool
    south_zone_cells: int
    total_dock_core: int
    north_band_cells: int
    south_band_cells: int
    west_band_cells: int
    east_band_cells: int


def _extend_lines(measured: tuple[float, ...], period: float, chunks: int) -> tuple[float, ...]:
    start = int(round((len(measured) - 1 - chunks) / 2.0)) - _MARGIN
    n_out = chunks + 2 * _MARGIN + 1
    last = len(measured) - 1
    out: list[float] = []
    for idx in range(n_out):
        k = start + idx
        anchor = max(0, min(last, k))
        out.append(float(measured[anchor]) + (k - anchor) * float(period))
    return tuple(out)


def _estimate_sea_cluster(lab_pixels: Frame) -> tuple[Frame, float]:
    center = np.median(lab_pixels, axis=0).astype(np.float32)
    dists = np.linalg.norm(lab_pixels - center[None, :], axis=1)
    spread75 = float(np.percentile(dists, 75))
    return center, spread75


def _refine_south_sea_cluster(
    lab_img: Frame,
    grad_img: F32Array,
    valid: MaskBool,
    rim_mask: MaskBool,
    scale: float,
) -> tuple[Frame, float] | None:
    h, w = valid.shape
    ys = np.arange(h, dtype=np.int32)[:, None]
    valid_y = np.where(valid, ys, -1)
    max_y = valid_y.max(axis=0)
    south_rim = rim_mask & (max_y[None, :] >= 0) & (ys >= (max_y[None, :] - 10))
    if int(np.count_nonzero(south_rim)) < 24:
        return None
    s_grad = grad_img[south_rim]
    s_lim = max(0.18 * scale, float(np.percentile(s_grad, 65)))
    quiet = south_rim & (grad_img <= s_lim)
    pixels = lab_img[quiet] if int(np.count_nonzero(quiet)) >= 16 else lab_img[south_rim]
    center, spread = _estimate_sea_cluster(pixels)
    if spread > _RIM_SPREAD_UNIFORM_THRESH and len(pixels) >= 32:
        b_cut = float(np.percentile(pixels[:, 2], 60))
        blue_px = pixels[pixels[:, 2] <= b_cut]
        if len(blue_px) >= 16:
            center, spread = _estimate_sea_cluster(blue_px)
    return center, spread


def _classify_scan_cells(
    square_bgr: Frame,
    square_valid: Frame,
    wide: ChunkGrid,
) -> _ClassifiedScan | None:
    w, h = wide.cells_x, wide.cells_y
    cleaned = cv2.medianBlur(square_bgr, 5)
    pixels = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_AREA)
    val_f = cv2.resize(square_valid, (w, h), interpolation=cv2.INTER_AREA)
    valid = val_f >= 192
    if int(np.count_nonzero(valid)) < 64:
        return None

    lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    inner = cv2.erode(
        valid.astype(np.uint8) * 255,
        np.ones((13, 13), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=(0,),
    ) > 0
    rim = valid & (~inner)
    if int(np.count_nonzero(rim)) < 32:
        return None

    scale = max(1.0, float(np.percentile(grad[valid], 95)))
    rim_lim = max(0.18 * scale, float(np.percentile(grad[rim], 65)))
    quiet_rim = rim & (grad <= rim_lim)
    water_px = lab[quiet_rim] if int(np.count_nonzero(quiet_rim)) >= 16 else lab[rim]
    sea_center, spread75 = _estimate_sea_cluster(water_px)
    if spread75 > _RIM_SPREAD_UNIFORM_THRESH:
        south_res = _refine_south_sea_cluster(lab, grad, valid, rim, scale)
        if south_res is not None and south_res[1] < spread75:
            sea_center, spread75 = south_res

    radius = max(14.0, min(30.0, spread75 * 1.45 + 6.0))
    grad_norm = np.where(valid, np.minimum(1.5, grad / scale), 0.0).astype(np.float32)
    lab_dist = np.linalg.norm(lab - sea_center[None, None, :], axis=2)
    land = valid & ((grad_norm > _SEA_GRADIENT_MAX) | (lab_dist > radius))
    return _ClassifiedScan(valid=valid, land=land, gradient=grad_norm)


def _extract_dock_core(ground: U8Array, dock_mask: MaskBool | None) -> tuple[MaskBool, int]:
    h, w = ground.shape
    if dock_mask is None or not np.any(dock_mask):
        return np.zeros((h, w), dtype=np.bool_), 0
    raw = dock_mask.astype(np.uint8) * 255
    for ksize in (5, 3):
        eroded = cv2.erode(
            raw, np.ones((ksize, ksize), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=(0,)
        ) > 0
        core = eroded & (ground == ZONE_SEA)
        cnt = int(np.count_nonzero(core))
        if cnt >= 4 or ksize == 3:
            return core, cnt
    return np.zeros((h, w), dtype=np.bool_), 0


def _build_dock_flank_sea(
    ground: U8Array,
    dock_mask: MaskBool | None,
    dock_core: MaskBool,
    shallow_trans: MaskBool,
) -> MaskBool:
    h, w = ground.shape
    flank = np.zeros((h, w), dtype=np.bool_)
    if dock_mask is None or not np.any(dock_core):
        return flank
    ys, xs = np.nonzero(dock_core)
    r0, r1 = max(0, int(ys.min())), min(h - 1, int(ys.max()) + 6)
    c0, c1 = max(0, int(xs.min()) - 10), min(w - 1, int(xs.max()) + 10)
    sub = (ground[r0 : r1 + 1, c0 : c1 + 1] == ZONE_SEA) & (~shallow_trans[r0 : r1 + 1, c0 : c1 + 1]) & (~dock_mask[r0 : r1 + 1, c0 : c1 + 1])
    flank[r0 : r1 + 1, c0 : c1 + 1] = sub
    return flank


def _build_alignment_ref(snapshot: TerrainSnapshot) -> _AlignmentRef:
    ground = snapshot.coast_ground
    h, w = ground.shape
    land = ground != ZONE_SEA
    k3 = np.ones((3, 3), dtype=np.uint8)

    edges = cv2.morphologyEx(land.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    for name in ("Cliff", "Farmland", "Fishing", "RiverBank"):
        layer = snapshot.layers.get(name)
        if layer is not None and layer.shape == (h, w):
            edges |= layer

    dock_mask = snapshot.coast_geometry.dock_mask
    dock_core, total_dock_core = _extract_dock_core(ground, dock_mask)
    catching = snapshot.layers.get("SeaCatchingArea")
    shallow_trans = (
        (ground == ZONE_SEA) & catching & (~dock_core)
        if catching is not None and catching.shape == (h, w)
        else np.zeros((h, w), dtype=np.bool_)
    )
    dock_flank = _build_dock_flank_sea(ground, dock_mask, dock_core, shallow_trans)

    ys, xs = np.nonzero(land)
    if ys.size > 0:
        min_r, max_r = int(ys.min()), int(ys.max())
        min_c, max_c = int(xs.min()), int(xs.max())
    else:
        min_r, max_r, min_c, max_c = 0, h - 1, 0, w - 1

    land_h = max(1, max_r - min_r + 1)
    south_start = max(0, max_r - max(28, int(round(land_h * 0.35))))
    south_end = min(h - 1, max_r + 24)

    rr = np.arange(h)[:, None]
    cc = np.arange(w)[None, :]
    in_c_span = (cc >= min_c) & (cc <= max_c)
    in_r_span = (rr >= min_r) & (rr <= max_r)
    in_north = in_c_span & (rr >= min_r) & (rr <= min(h - 1, min_r + 16))
    in_south = in_c_span & (rr >= max(0, max_r - 16)) & (rr <= max_r)
    in_west = in_r_span & (cc >= max(0, min_c - 4)) & (cc <= min(w - 1, min_c + 16))
    in_east = in_r_span & (cc >= max(0, max_c - 16)) & (cc <= min(w - 1, max_c + 4))
    in_south_zone = np.broadcast_to((rr >= south_start) & (rr <= south_end), (h, w)).copy()

    anchor_solid = land | dock_core
    beach_layer = snapshot.layers.get("Beach")
    is_beach = (ground == ZONE_BEACH) | (beach_layer if beach_layer is not None and beach_layer.shape == (h, w) else False)
    anchor_weight = np.where(in_south_zone, np.float32(1.5), np.float32(0.7))
    anchor_weight = np.where(in_south_zone & is_beach, np.float32(3.0), anchor_weight)
    anchor_weight = np.where(in_south_zone & dock_flank, np.float32(2.5), anchor_weight)
    anchor_weight = np.where(in_south_zone & dock_core, np.float32(4.0), anchor_weight)

    solid_edge = cv2.morphologyEx(anchor_solid.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    south_aware_edges = edges | solid_edge
    anchor_weight = np.where(in_south_zone & solid_edge, np.maximum(anchor_weight, np.float32(2.5)), anchor_weight)

    return _AlignmentRef(
        ground=ground,
        land=land,
        edges=edges,
        south_aware_edges=south_aware_edges,
        in_south_zone=in_south_zone,
        anchor_solid=anchor_solid,
        anchor_weight=anchor_weight,
        dock_core=dock_core,
        dock_flank_sea=dock_flank,
        shallow_transition=shallow_trans,
        in_north_band=in_north,
        in_south_band=in_south,
        in_west_band=in_west,
        in_east_band=in_east,
        south_zone_cells=int(np.count_nonzero(in_south_zone)),
        total_dock_core=total_dock_core,
        north_band_cells=int(np.count_nonzero(in_north)),
        south_band_cells=int(np.count_nonzero(in_south)),
        west_band_cells=int(np.count_nonzero(in_west)),
        east_band_cells=int(np.count_nonzero(in_east)),
    )


def _eval_full_window(
    scan: _ClassifiedScan,
    ref: _AlignmentRef,
    left: int,
    top: int,
    *,
    include_coverage: bool,
) -> _MatchCandidate | None:
    h, w = ref.ground.shape
    v = scan.valid[top : top + h, left : left + w]
    s_land = scan.land[top : top + h, left : left + w]
    g = scan.gradient[top : top + h, left : left + w]

    fraction = float(np.mean(v))
    if fraction < _FULL_COVERAGE_MIN:
        return None
    overlap = int(np.count_nonzero(ref.land & s_land))
    if overlap == 0:
        return None
    union = int(np.count_nonzero(ref.land | s_land))
    on_mask = v & ref.edges
    off_mask = v & (~ref.edges)
    if not np.any(on_mask) or not np.any(off_mask):
        return None

    iou = overlap / float(max(1, union))
    s_eval = v & ref.in_south_zone & (~ref.shallow_transition)
    s_union = float(ref.anchor_weight[s_eval & (ref.anchor_solid | s_land)].sum())
    s_over = float(ref.anchor_weight[s_eval & ref.anchor_solid & s_land].sum())
    south_iou = (s_over / s_union) if s_union > 0.0 else iou

    edge_contrast = float(g[on_mask].mean()) - float(g[off_mask].mean())
    score = iou + 0.35 * edge_contrast + (0.15 * fraction if include_coverage else 0.0)
    return _MatchCandidate(left=left, top=top, score=score, iou=iou, coverage=fraction, anchor_iou=south_iou)


def _has_full_four_edge_coverage(scan: _ClassifiedScan, ref: _AlignmentRef, left: int, top: int) -> bool:
    h, w = ref.ground.shape
    v = scan.valid[top : top + h, left : left + w]
    bands = (
        (ref.in_north_band, ref.north_band_cells),
        (ref.in_south_band, ref.south_band_cells),
        (ref.in_west_band, ref.west_band_cells),
        (ref.in_east_band, ref.east_band_cells),
    )
    return all(
        total > 0 and (int(np.count_nonzero(v & band)) / float(total)) >= _FULL_EDGE_BAND_COV_MIN
        for band, total in bands
    )


def _eval_south_window(
    scan: _ClassifiedScan,
    ref: _AlignmentRef,
    left: int,
    top: int,
    *,
    include_coverage: bool,
) -> _MatchCandidate | None:
    h, w = ref.ground.shape
    v = scan.valid[top : top + h, left : left + w]
    s_land = scan.land[top : top + h, left : left + w]
    g = scan.gradient[top : top + h, left : left + w]

    fraction = float(np.mean(v))
    south_cov = int(np.count_nonzero(v & ref.in_south_zone)) / float(max(1, ref.south_zone_cells))
    if fraction < 0.15 or south_cov < 0.35:
        return None

    val_ns = v & (~ref.shallow_transition)
    land_over = int(np.count_nonzero(val_ns & ref.land & s_land))
    if land_over == 0:
        return None
    land_union = int(np.count_nonzero(val_ns & (ref.land | s_land)))
    valid_land_iou = land_over / float(max(1, land_union))

    s_eval = val_ns & ref.in_south_zone
    sw_union = float(ref.anchor_weight[s_eval & (ref.anchor_solid | s_land)].sum())
    if sw_union <= 0.0:
        return None
    sw_over = float(ref.anchor_weight[s_eval & ref.anchor_solid & s_land].sum())
    south_iou = sw_over / sw_union

    s_sea = ~ref.anchor_solid
    sea_union = float(ref.anchor_weight[s_eval & (s_sea | (~s_land))].sum())
    sea_over = float(ref.anchor_weight[s_eval & s_sea & (~s_land)].sum())
    south_sea_iou = (sea_over / sea_union) if sea_union > 0.0 else south_iou

    ew = np.where(ref.in_south_zone, np.float32(2.2), np.float32(0.8))
    on_m = v & ref.south_aware_edges
    off_m = v & (~ref.south_aware_edges)
    on_w = float(ew[on_m].sum())
    off_w = float(ew[off_m].sum())
    edge_contrast = (
        float((g[on_m] * ew[on_m]).sum()) / on_w - float((g[off_m] * ew[off_m]).sum()) / off_w
        if on_w > 0.0 and off_w > 0.0
        else 0.0
    )

    dock_bonus = _compute_dock_bonus(v, s_land, ref)
    west_iou, west_seen, east_iou, east_seen, side_score = _compute_side_consistency(
        val_ns, s_land, ref, south_iou
    )

    score = (
        0.35 * south_iou
        + 0.25 * south_sea_iou
        + 0.15 * valid_land_iou
        + 0.12 * side_score
        + 0.75 * edge_contrast
        + dock_bonus
        + (0.16 * south_cov if include_coverage else 0.0)
    )
    return _MatchCandidate(
        left=left, top=top, score=score, iou=valid_land_iou, coverage=fraction,
        anchor_iou=south_iou, west_iou=west_iou, east_iou=east_iou,
        west_seen=west_seen, east_seen=east_seen,
    )


def _compute_dock_bonus(v: MaskBool, s_land: MaskBool, ref: _AlignmentRef) -> float:
    if ref.total_dock_core < 4:
        return 0.0
    dock_seen = int(np.count_nonzero(v & ref.dock_core))
    flank_seen = int(np.count_nonzero(v & ref.dock_flank_sea))
    if dock_seen < 4 or flank_seen < 8:
        return 0.0
    dock_recall = int(np.count_nonzero(v & ref.dock_core & s_land)) / float(dock_seen)
    dock_vis = min(1.0, dock_seen / float(ref.total_dock_core))
    flank_acc = int(np.count_nonzero(v & ref.dock_flank_sea & (~s_land))) / float(flank_seen)
    return 0.25 * dock_recall * flank_acc * float(np.sqrt(dock_vis))


def _compute_side_consistency(
    val_ns: MaskBool,
    s_land: MaskBool,
    ref: _AlignmentRef,
    fallback_iou: float,
) -> tuple[float, int, float, int, float]:
    w_m = val_ns & ref.in_west_band
    e_m = val_ns & ref.in_east_band
    w_seen, e_seen = int(np.count_nonzero(w_m)), int(np.count_nonzero(e_m))
    w_union = int(np.count_nonzero(w_m & (ref.land | s_land)))
    e_union = int(np.count_nonzero(e_m & (ref.land | s_land)))
    w_iou = (int(np.count_nonzero(w_m & ref.land & s_land)) / float(w_union)) if w_union > 0 else 1.0
    e_iou = (int(np.count_nonzero(e_m & ref.land & s_land)) / float(e_union)) if e_union > 0 else 1.0
    sides: list[float] = []
    if w_seen >= 40 and w_union >= 10:
        sides.append(w_iou)
    if e_seen >= 40 and e_union >= 10:
        sides.append(e_iou)
    side_score = (sum(sides) / len(sides)) if sides else fallback_iou
    return w_iou, w_seen, e_iou, e_seen, side_score


def _search_and_refine(
    scan: _ClassifiedScan,
    ref: _AlignmentRef,
    eval_fn: Callable[..., _MatchCandidate | None],
) -> tuple[_MatchCandidate, int, int] | None:
    max_shift = _MARGIN - 1
    best: _MatchCandidate | None = None
    for dy_c in range(-max_shift, max_shift + 1):
        for dx_c in range(-max_shift, max_shift + 1):
            cand = eval_fn(scan, ref, (_MARGIN + dx_c) * _CHUNK, (_MARGIN + dy_c) * _CHUNK, include_coverage=True)
            if cand is not None and (best is None or cand.score > best.score):
                best = cand
    if best is None or best.score < 0.0:
        return None

    refined = best
    best_ref_score = -1.0
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            cand = eval_fn(scan, ref, best.left + dx, best.top + dy, include_coverage=False)
            if cand is not None and cand.score > best_ref_score:
                best_ref_score = cand.score
                refined = cand
    return best, refined.left - best.left, refined.top - best.top


def _slice_aligned_grid(wide: ChunkGrid, measured: ChunkGrid, coarse: _MatchCandidate, snapshot: TerrainSnapshot) -> ChunkGrid:
    col = coarse.left // _CHUNK
    row = coarse.top // _CHUNK
    cx = snapshot.grid.width // _CHUNK
    cy = snapshot.grid.height // _CHUNK
    return ChunkGrid(
        x_lines=wide.x_lines[col : col + cx + 1],
        y_lines=wide.y_lines[row : row + cy + 1],
        chunk_width_px=measured.chunk_width_px,
        chunk_height_px=measured.chunk_height_px,
        chunk_size=measured.chunk_size,
    )


def _try_full_four_edge(
    scan: _ClassifiedScan,
    ref: _AlignmentRef,
    wide: ChunkGrid,
    measured_grid: ChunkGrid,
    snapshot: TerrainSnapshot,
) -> MapWorldAlignment | None:
    full_res = _search_and_refine(scan, ref, _eval_full_window)
    if full_res is None:
        return None
    coarse, dx, dy = full_res
    max_res = 3 if coarse.iou >= 0.60 else 2
    if not (
        _has_full_four_edge_coverage(scan, ref, coarse.left, coarse.top)
        and coarse.iou >= _LAND_ALIGNMENT_MIN
        and abs(dx) <= max_res
        and abs(dy) <= max_res
    ):
        return None
    aligned = _slice_aligned_grid(wide, measured_grid, coarse, snapshot)
    return MapWorldAlignment(
        aligned_grid=aligned,
        meters_per_cell=float(snapshot.grid.meters_per_cell),
        residual_col=dx,
        residual_row=dy,
        score=coarse.score,
        iou=coarse.iou,
        coverage=coarse.coverage,
        alignment_mode=MODE_FULL_FOUR_EDGE,
        anchor_iou=coarse.anchor_iou if coarse.anchor_iou > 0.0 else coarse.iou,
    )


def _try_south_fallback(
    scan: _ClassifiedScan,
    ref: _AlignmentRef,
    wide: ChunkGrid,
    measured_grid: ChunkGrid,
    snapshot: TerrainSnapshot,
) -> MapWorldAlignment | None:
    if ref.south_zone_cells < 64:
        return None
    south_res = _search_and_refine(scan, ref, _eval_south_window)
    if south_res is None:
        return None
    coarse_s, dx_s, dy_s = south_res
    west_ok = coarse_s.west_seen < 80 or coarse_s.west_iou >= _FALLBACK_SIDE_IOU_MIN
    east_ok = coarse_s.east_seen < 80 or coarse_s.east_iou >= _FALLBACK_SIDE_IOU_MIN
    if not (
        coarse_s.anchor_iou >= _FALLBACK_SOUTH_IOU_MIN
        and coarse_s.iou >= _FALLBACK_VALID_LAND_IOU_MIN
        and west_ok
        and east_ok
        and abs(dx_s) <= 3
        and abs(dy_s) <= 3
    ):
        return None
    aligned_s = _slice_aligned_grid(wide, measured_grid, coarse_s, snapshot)
    return MapWorldAlignment(
        aligned_grid=aligned_s,
        meters_per_cell=float(snapshot.grid.meters_per_cell),
        residual_col=dx_s,
        residual_row=dy_s,
        score=coarse_s.score,
        iou=coarse_s.iou,
        coverage=coarse_s.coverage,
        alignment_mode=MODE_SOUTH_COAST_DOCK_FALLBACK,
        anchor_iou=coarse_s.anchor_iou,
    )


def align_world_to_snapshot(
    bgr: Frame,
    measured_grid: ChunkGrid,
    snapshot: TerrainSnapshot,
    *,
    valid_mask: Frame | None = None,
) -> MapWorldAlignment | None:
    """将扫图 ``ChunkGrid`` 双模式配准到 ``TerrainSnapshot`` 世界栅格。"""
    w_cells, h_cells = snapshot.grid.width, snapshot.grid.height
    if (
        measured_grid.chunk_size != _CHUNK
        or measured_grid.chunks_x < 2
        or measured_grid.chunks_y < 2
        or w_cells % _CHUNK != 0
        or h_cells % _CHUNK != 0
        or measured_grid.chunk_width_px <= 0
        or measured_grid.chunk_height_px <= 0
    ):
        return None

    wide = ChunkGrid(
        x_lines=_extend_lines(measured_grid.x_lines, measured_grid.chunk_width_px, w_cells // _CHUNK),
        y_lines=_extend_lines(measured_grid.y_lines, measured_grid.chunk_height_px, h_cells // _CHUNK),
        chunk_width_px=measured_grid.chunk_width_px,
        chunk_height_px=measured_grid.chunk_height_px,
        chunk_size=_CHUNK,
    )
    square, sq_valid = rectify_to_square_chunks(bgr, wide, cell_px=4, valid_mask=valid_mask)
    scan = _classify_scan_cells(square, sq_valid, wide)
    if scan is None:
        return None
    ref = _build_alignment_ref(snapshot)
    full = _try_full_four_edge(scan, ref, wide, measured_grid, snapshot)
    return full if full is not None else _try_south_fallback(scan, ref, wide, measured_grid, snapshot)


__all__ = [
    "MODE_FULL_FOUR_EDGE",
    "MODE_SOUTH_COAST_DOCK_FALLBACK",
    "MapWorldAlignment",
    "align_world_to_snapshot",
]
