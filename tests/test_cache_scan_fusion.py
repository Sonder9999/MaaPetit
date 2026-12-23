"""地图缓存深度更新、扫图双模式融合与 M 图统一位置同步核心单元测试。"""
from __future__ import annotations

from pathlib import Path
import struct
import tempfile

import cv2
import numpy as np
import pytest

from maapetit.agent.navigation.bundle_stitcher import extract_gradient_features
from maapetit.agent.navigation.flat_map import ChunkGrid, FlatMapBundle
from maapetit.agent.navigation.game_cache import (
    BtidLayerMask,
    GameCacheSet,
    GameCacheWorld,
    MapKey,
    NavGrid,
    NavPolygon,
    WorldGrid,
    rasterize_dual_surface_navmesh,
    read_nvdb_surface_count,
)
from maapetit.agent.navigation.game_cache_map import (
    MODE_FULL_FOUR_EDGE,
    MODE_SOUTH_COAST_DOCK_FALLBACK,
    align_world_to_snapshot,
    build_fused_map_views,
    render_snapshot_cache_image,
)
from maapetit.agent.navigation.game_cache_perception import (
    PerceptionOptions,
    TerrainSnapshot,
    ZONE_BEACH,
    ZONE_GRASS,
    ZONE_SEA,
    build_rich_cache_perception,
    fuse_game_cache_to_snapshot,
    sync_readonly_cache_snapshot,
)
from maapetit.agent.navigation.game_cache_ublk import (
    WATER_INLAND,
    parse_ublk,
    separate_water_and_waterfalls,
    try_read_ublk_header,
)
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
from maapetit.agent.navigation.terrain_cost import (
    TERRAIN_BUILDING,
    TERRAIN_CLIFF_HIGH,
    TERRAIN_FLAT,
    TERRAIN_WATER_DEEP,
)
from maapetit.agent.navigation.terrain_layers import build_weighted_grid_from_terrain_snapshot


def _encode_varint(val: int) -> bytes:
    u = val & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = u & 0x7F
        u >>= 7
        if u:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_varint(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _build_ublk_bytes(
    chunks: list[tuple[int, int, bytes, bytes, bytes]],
    *,
    scene: int = 2,
    map_id: int = 10000040,
    uid: int = 800001162,
) -> bytes:
    payload = bytearray()
    for cx, cz, elev, water, road in chunks:
        coord = _pb_varint(1, cx) + _pb_varint(2, cz)
        entry = _pb_bytes(1, coord) + _pb_bytes(6, elev) + _pb_bytes(7, water) + _pb_bytes(8, road)
        payload.extend(_pb_bytes(1, entry))
    header = bytearray(40)
    header[0:4] = b"UBLK"
    struct.pack_into("<III", header, 4, map_id, scene, uid)
    struct.pack_into("<I", header, 36, len(payload))
    return bytes(header) + bytes(payload)


def _build_nvdb_dual(
    s0_quads: list[tuple[float, float, float, float, float, int]],
    s1_quads: list[tuple[float, float, float, float, float, int]],
    *,
    map_id: int = 10000040,
) -> bytes:
    def _build_surface(name: bytes, quads: list[tuple[float, float, float, float, float, int]]) -> bytes:
        verts: list[tuple[float, float, float]] = []
        polys: list[bytes] = []
        for x0, x1, z0, z1, y, flags in quads:
            base = len(verts)
            verts.extend([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)])
            p = bytearray(32)
            struct.pack_into("<HHHH", p, 0, base, base + 1, base + 2, base + 3)
            struct.pack_into("<H", p, 24, flags)
            p[27] = 0
            p[28] = 4
            polys.append(bytes(p))
        hdr = bytearray(72)
        hdr[0:4] = b"VAND"
        struct.pack_into("<i", hdr, 4, 16)
        struct.pack_into("<ii", hdr, 20, len(polys), len(verts))
        body = b"".join(struct.pack("<fff", *v) for v in verts) + b"".join(polys)
        tile = struct.pack("<I", 72 + len(body)) + bytes(hdr) + body + b"\x00" * 16
        payload = name + struct.pack("<I", 1) + tile
        size = 8 + len(name) + len(tile)
        return struct.pack("<II", size, len(name)) + payload

    out = bytearray(b"NVDB" + struct.pack("<I", map_id) + b"\x00" * 8 + struct.pack("<I", 2))
    out += _build_surface(b"Surface_0", s0_quads)
    out += _build_surface(b"Surface_1", s1_quads)
    return bytes(out)


def _make_synthetic_snapshot(rows: int = 64, cols: int = 64) -> TerrainSnapshot:
    grid = WorldGrid(gx_min=320, gz_min=128, width=cols, height=rows, meters_per_cell=0.6, origin_gx=352.0, origin_gz=160.0)
    height = np.full((rows, cols), np.nan, dtype=np.float32)
    cov = np.zeros((rows, cols), dtype=np.float32)
    s1_cov = np.zeros((rows, cols), dtype=np.float32)
    flags = np.zeros((rows, cols), dtype=np.uint16)

    # 陆地核心 [12..46, 12..52]，南沙滩 [47..50, 14..50]，南码头突出 [51..57, 30..34]
    height[12:47, 12:52] = 0.6
    cov[12:47, 12:52] = 1.0
    s1_cov[12:47, 12:52] = 1.0
    flags[12:47, 12:52] = 1

    # 沙滩与浅滩
    height[47:51, 14:50] = 0.0
    cov[47:51, 14:50] = 1.0
    s1_cov[47:51, 14:50] = 1.0
    height[51:53, 16:26] = -0.10
    cov[51:53, 16:26] = 0.90
    s1_cov[51:53, 16:26] = 0.85

    # 南码头（凸出外海的抬高平台）
    height[51:58, 30:35] = 0.25
    cov[51:58, 30:35] = 1.0
    s1_cov[51:58, 30:35] = 1.0

    # 内陆建筑硬碰撞 4x4 洞
    height[20:24, 24:28] = np.nan
    cov[20:24, 24:28] = 0.0
    s1_cov[20:24, 24:28] = 0.0

    # 花田（flag=16 可通行）
    flags[30:33, 20:24] = 16

    nav = NavGrid(height=height, flags=flags, coverage=cov, samples=1, surface1_coverage=s1_cov)

    open_m = np.zeros((rows, cols), dtype=np.bool_)
    open_m[12:47, 12:52] = True
    beach_m = np.zeros((rows, cols), dtype=np.bool_)
    beach_m[47:51, 14:50] = True
    catch_m = np.zeros((rows, cols), dtype=np.bool_)
    catch_m[51:53, 16:26] = True
    cliff_m = np.zeros((rows, cols), dtype=np.bool_)
    cliff_m[16:18, 16:40] = True

    layers = {
        "OpenArea": BtidLayerMask("OpenArea", (), open_m),
        "Beach": BtidLayerMask("Beach", (), beach_m),
        "SeaCatchingArea": BtidLayerMask("SeaCatchingArea", (), catch_m),
        "Cliff": BtidLayerMask("Cliff", (), cliff_m),
    }
    world = GameCacheWorld(grid=grid, key=MapKey(2, 10000040), uid="1001", polygons=(), nav=nav, layers=layers)
    return fuse_game_cache_to_snapshot(world)


def test_world_grid_expanded_208x192_and_infer_from_data() -> None:
    initial = WorldGrid.infer_from_data([(400, 200), (500, 271)], ())
    assert (initial.width, initial.height) == (208, 144)

    expanded = WorldGrid.infer_from_data([(400, 200), (410, 285)], ())
    assert (expanded.width, expanded.height) == (208, 192)
    assert expanded.gz_max_exclusive == 320

    # NVDB 北部扩建多边形同样触发 208x192
    poly = NavPolygon(((0.0, 0.0, 48.0), (1.0, 0.0, 48.0), (0.0, 0.0, 50.0)), flags=1)
    expanded_nv = WorldGrid.infer_from_data((), (poly,))
    assert (expanded_nv.width, expanded_nv.height) == (208, 192)


def test_dual_surface_navmesh_distinguishes_surface0_hard_and_surface1_margin() -> None:
    grid = WorldGrid(gx_min=0, gz_min=0, width=16, height=16, meters_per_cell=1.0, origin_gx=0.0, origin_gz=0.0)
    # Surface_0 覆盖 [2..12, 2..12]，Surface_1 收缩到 [3..11, 3..11]
    nvdb = _build_nvdb_dual([(2.0, 12.0, 2.0, 12.0, 0.6, 1)], [(3.0, 11.0, 3.0, 11.0, 0.6, 1)])
    assert read_nvdb_surface_count(nvdb) == 2

    polys, nav = rasterize_dual_surface_navmesh(nvdb, grid, key=(2, 10000040))
    assert len(polys) == 1
    assert nav.surface1_coverage is not None
    assert nav.subcell_collider_map is not None
    assert nav.subcell_scale == 4
    # 中心完全覆盖；外框 (2, 2) 仅 Surface_0 覆盖 -> Surface_1 软净空边距 code==1
    assert nav.coverage[8, 8] > 0.95
    assert nav.surface1_coverage[8, 8] > 0.95
    assert int(np.count_nonzero(nav.subcell_collider_map == 1)) > 0
    assert int(np.count_nonzero(nav.subcell_collider_map == 2)) > 0


def test_ublk_parser_decodes_elevation_water_road_and_separates_waterfalls() -> None:
    grid = WorldGrid(gx_min=320, gz_min=128, width=16, height=16, meters_per_cell=0.6, origin_gx=416.0, origin_gz=208.0)
    # chunk (80, 32) -> vx=[320..324], vz=[128..132]
    elev = bytearray([1] * 25)
    water = bytearray([0] * 25)
    road = bytearray([0] * 16)
    # (dz=2, dx=2) 为平静水池（周围全高程 1），(dz=4, dx=2) 为瀑布口（高程 4 紧邻 1）
    water[2 * 5 + 2] = WATER_INLAND
    elev[4 * 5 + 2] = 4
    water[4 * 5 + 2] = WATER_INLAND
    road[1 * 4 + 1] = 7

    raw = _build_ublk_bytes([(80, 32, bytes(elev), bytes(water), bytes(road))])
    hdr = try_read_ublk_header(raw)
    assert hdr is not None and hdr.uid == 800001162

    data = parse_ublk(raw, grid)
    assert data.chunk_count == 1
    assert data.water_vertex_count == 2
    assert data.road_cell_count == 1
    assert data.road_material_counts == {7: 1}

    pools, spouts = separate_water_and_waterfalls(data)
    assert int(np.count_nonzero(pools)) == 1
    assert int(np.count_nonzero(spouts)) == 1


def test_rich_cache_perception_flowers_building_perimeter_and_soft_clearance() -> None:
    rows, cols = 20, 20
    ground = np.full((rows, cols), ZONE_GRASS, dtype=np.uint8)
    fallback_water = np.zeros((rows, cols), dtype=np.bool_)
    height = np.full((rows, cols), 0.6, dtype=np.float32)
    cov = np.ones((rows, cols), dtype=np.float32)
    s1_cov = np.ones((rows, cols), dtype=np.float32)
    flags = np.ones((rows, cols), dtype=np.uint16)

    # 3x4 = 12 格建筑硬碰撞
    height[6:9, 6:10] = np.nan
    cov[6:9, 6:10] = 0.0
    s1_cov[6:9, 6:10] = 0.0
    # 花田 flag=16（即便边缘轻微缺口也保持可通行）
    flags[14, 14] = 16
    cov[14, 14] = 0.85
    s1_cov[14, 14] = 0.80
    # Surface_1 软净空边距
    s1_cov[15, 5] = 0.70

    nav = NavGrid(height=height, flags=flags, coverage=cov, samples=1, surface1_coverage=s1_cov)
    layers = {"OpenArea": np.ones((rows, cols), dtype=np.bool_)}
    perc = build_rich_cache_perception(ground, fallback_water, nav, layers, PerceptionOptions())

    assert bool(perc.hard_colliders[7, 7])
    assert bool(perc.building_perimeter[5, 7])
    assert perc.soft_costs[5, 7] >= 24.0
    assert perc.soft_costs[4, 7] >= 5.0
    assert bool(perc.flowers[14, 14]) and not bool(perc.hard_colliders[14, 14])
    assert bool(perc.surface1_clearance[15, 5]) and perc.soft_costs[15, 5] >= 1.5


def test_fuse_game_cache_to_snapshot_and_weighted_grid_replaces_visual_cliffs() -> None:
    snap = _make_synthetic_snapshot()
    assert int(np.count_nonzero(snap.coast_geometry.ocean)) > 0
    assert int(np.count_nonzero(snap.coast_geometry.dock_mask)) > 0
    assert int(np.count_nonzero(snap.coast_geometry.shallow_shoal)) > 0

    wgrid = build_weighted_grid_from_terrain_snapshot(snap, resolution_px=8)
    assert wgrid.meta["cache_backed"] is True
    assert wgrid.terrain_code[21, 25] == TERRAIN_BUILDING
    assert not np.isfinite(wgrid.cost[21, 25])
    assert wgrid.terrain_code[2, 2] == TERRAIN_WATER_DEEP
    assert wgrid.terrain_code[31, 21] == TERRAIN_FLAT
    assert np.isfinite(wgrid.cost[31, 21])
    # 屋檐禁落圈不可作为跳落点
    assert int(wgrid.jump_mask[19, 25]) == 0
    assert wgrid.cost[19, 25] >= 24.0


def test_sync_readonly_cache_snapshot_copies_atomically_and_rejects_overlap() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "game_cache"
        nav = root / "Navmesh" / "Uid_1001" / "navmesh_2_10000040_1.nav"
        btid = root / "BlockTerrainInfo" / "Uid_1001" / "2_10000040_OpenArea.bin"
        nav.parent.mkdir(parents=True)
        btid.parent.mkdir(parents=True)
        nav.write_bytes(b"NVDB_DUMMY")
        btid.write_bytes(b"BTID_DUMMY")
        cache_set = GameCacheSet(root=root, uid="1001", scene=2, map_id=10000040, nav_path=nav, btid_paths={"OpenArea": btid})

        with pytest.raises(ValueError):
            sync_readonly_cache_snapshot(cache_set, root / "sub")

        dest = Path(tmp) / "snapshots"
        snap_dir1 = sync_readonly_cache_snapshot(cache_set, dest)
        snap_dir2 = sync_readonly_cache_snapshot(cache_set, dest)
        assert snap_dir1 == snap_dir2
        assert (snap_dir1 / "Navmesh" / "Uid_1001" / "navmesh_2_10000040_1.nav").is_file()


def test_world_registration_full_four_edge_and_south_dock_fallback() -> None:
    snap = _make_synthetic_snapshot(rows=64, cols=64)
    cache_img, cache_cg = render_snapshot_cache_image(snap, cell_px=8)
    # 将海洋统一绘为深蓝以便 Lab 聚类清晰区分陆地与海面
    sea_big = np.repeat(np.repeat(snap.coast_ground == ZONE_SEA, 8, axis=0), 8, axis=1)
    dock_big = np.repeat(np.repeat(snap.coast_geometry.dock_mask, 8, axis=0), 8, axis=1)
    scan_img = cache_img.copy()
    scan_img[sea_big] = (170, 95, 35)
    scan_img[dock_big & sea_big] = (90, 130, 175)

    full_align = align_world_to_snapshot(scan_img, cache_cg, snap)
    assert full_align is not None
    assert full_align.alignment_mode == MODE_FULL_FOUR_EDGE
    assert abs(full_align.residual_col) <= 2 and abs(full_align.residual_row) <= 2

    # 遮掉北侧 1/3 有效掩膜（不足 75% 北边带覆盖），迫使自动降级为 SouthCoastDockFallback
    partial_valid = np.full(scan_img.shape[:2], 255, dtype=np.uint8)
    partial_valid[: scan_img.shape[0] // 3, :] = 0
    south_align = align_world_to_snapshot(scan_img, cache_cg, snap, valid_mask=partial_valid)
    assert south_align is not None
    assert south_align.alignment_mode == MODE_SOUTH_COAST_DOCK_FALLBACK
    assert south_align.anchor_iou >= 0.45


def test_build_fused_map_views_exposes_dual_cache_and_scan_views() -> None:
    snap = _make_synthetic_snapshot(rows=64, cols=64)
    cache_img, cache_cg = render_snapshot_cache_image(snap, cell_px=8)
    sea_big = np.repeat(np.repeat(snap.coast_ground == ZONE_SEA, 8, axis=0), 8, axis=1)
    scan_img = cache_img.copy()
    scan_img[sea_big] = (170, 95, 35)
    bundle = FlatMapBundle(scan_img, cache_cg, cell_meters=0.6)

    views = build_fused_map_views(snap, bundle, cell_px=8)
    assert views.available_views() == ("cache", "scan")
    assert views.get_view("scan").kind == "scan"
    assert views.get_view("cache").kind == "cache"
    assert views.alignment is not None

    cache_only = build_fused_map_views(snap, None, cell_px=8)
    assert cache_only.available_views() == ("cache",)
    assert cache_only.get_view("scan").kind == "cache"


def test_map_zoom_reader_and_pan_odometry_quadrant_bounds() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 在左侧滑条顶部绘出黄色滑块 -> Max 缩放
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

    # 构造 640x360 视图：每个屏幕宽度覆盖 40 格 (320px)，高度覆盖 22.5 格 (180px)
    proj = MaxZoomProjection(640, 360, "test", atlas_px_per_screen_w=320.0, atlas_px_per_screen_h=180.0, scale_y_ratio=1.0)
    src_patch = atlas[100:280, 120:440]
    frame = cv2.resize(src_patch, (640, 360), interpolation=cv2.INTER_LINEAR)
    dark_frame = np.clip(frame.astype(np.float32) * 0.55 + 10.0, 0, 255).astype(np.uint8)

    # 构造带精确 16 格绿色区域加载网格线的同视角帧对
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

    # 用真实 16 格网格线位置 (col=16, 32 -> x=1/3, 2/3; row=16, 32 -> y=1/3, 2/3) 校验绿线差分直解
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
    snap = _make_synthetic_snapshot(rows=64, cols=64)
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


def test_bundle_stitcher_gradient_feature_fallback() -> None:
    img = np.full((128, 128, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (88, 88), (222, 224, 228), -1)
    grad = extract_gradient_features(img)
    assert grad.shape == (128, 128)
    assert float(grad.max()) > 5.0
