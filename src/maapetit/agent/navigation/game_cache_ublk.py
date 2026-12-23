"""星布谷地 SceneUgcCache (UBLK) 地形缓存只读解码器。

纯二进制 + Protobuf wire 解码器，零外部 protobuf 依赖，提取：
- 5x5/chunk 共享顶点高程（Field 6）与内陆水体/瀑布口（Field 7）；
- 4x4/chunk 铺路材质 ID（Field 8）；
- 4-邻域高程跨度 >= 2 层的平静水池 vs 瀑布口/崖瀑分离。

所有文件访问均严格只读，绝不修改或锁定游戏目录。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import numpy as np
from numpy.typing import NDArray

from maapetit.agent.img_types import MaskBool, U8Array
from .game_cache import GameCacheFormatError, MapKey, WorldGrid

UBLK_MAGIC = b"UBLK"
UBLK_HEADER_BYTES = 40
WATER_NONE = 0
WATER_INLAND = 1
WATER_COASTAL_BORDER = 3

_DIRS4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True, slots=True)
class UblkHeader:
    """UBLK 40 字节二进制头元数据。"""

    map_id: int
    scene: int
    uid: int
    payload_offset: int
    payload_length: int


@dataclass(slots=True)
class UblkTerrainData:
    """对齐到标准 WorldGrid 的 UBLK 地形真值。

    - ``vertex_elevation`` / ``vertex_water`` 位于 5x5/chunk 顶点晶格
      （``r = gz_max_exclusive - vz, c = vx - gx_min``）；
    - ``cell_road`` 位于 4x4/chunk 单元格晶格
      （``r = gz_max_exclusive - 1 - gz, c = gx - gx_min``）。
    """

    header: UblkHeader
    chunk_count: int
    vertex_elevation: U8Array
    vertex_water: U8Array
    vertex_covered: MaskBool
    cell_road: U8Array
    cell_covered: MaskBool
    water_vertex_count: int
    road_cell_count: int
    road_material_counts: dict[int, int]
    elevation_covered: MaskBool | None = None
    water_covered: MaskBool | None = None

    def summarize(self) -> dict[str, Any]:
        return {
            "map_id": self.header.map_id,
            "scene": self.header.scene,
            "uid": self.header.uid,
            "chunk_count": self.chunk_count,
            "water_vertex_count": self.water_vertex_count,
            "road_cell_count": self.road_cell_count,
            "road_material_counts": dict(self.road_material_counts),
        }


@dataclass(slots=True)
class _UblkBuffers:
    """内部解析累加缓冲区，避免向内部函数传递过多数组参数。"""

    grid: WorldGrid
    vertex_elev: U8Array
    vertex_water: U8Array
    vertex_covered: MaskBool
    elevation_covered: MaskBool
    water_covered: MaskBool
    cell_road: U8Array
    cell_covered: MaskBool

    @classmethod
    def create(cls, grid: WorldGrid) -> "_UblkBuffers":
        shape = (grid.height, grid.width)
        return cls(
            grid=grid,
            vertex_elev=np.zeros(shape, dtype=np.uint8),
            vertex_water=np.zeros(shape, dtype=np.uint8),
            vertex_covered=np.zeros(shape, dtype=np.bool_),
            elevation_covered=np.zeros(shape, dtype=np.bool_),
            water_covered=np.zeros(shape, dtype=np.bool_),
            cell_road=np.zeros(shape, dtype=np.uint8),
            cell_covered=np.zeros(shape, dtype=np.bool_),
        )


def _byte_view(data: bytes | bytearray | memoryview) -> memoryview:
    view = memoryview(data)
    if view.ndim != 1 or view.itemsize != 1:
        view = view.cast("B")
    return view


def try_read_ublk_header(data: bytes | bytearray | memoryview) -> UblkHeader | None:
    """尝试从内存字节解析 UBLK 头部；不合法时返回 None。"""
    view = _byte_view(data)
    total_len = len(view)
    if total_len < UBLK_HEADER_BYTES or bytes(view[:4]) != UBLK_MAGIC:
        return None
    map_id, scene, uid = struct.unpack_from("<III", view, 4)
    payload_len = struct.unpack_from("<I", view, 36)[0]
    if payload_len > total_len - UBLK_HEADER_BYTES:
        return None
    actual_len = (
        int(payload_len)
        if payload_len > 0 and UBLK_HEADER_BYTES + payload_len <= total_len
        else total_len - UBLK_HEADER_BYTES
    )
    if actual_len <= 0:
        return None
    return UblkHeader(
        map_id=int(map_id),
        scene=int(scene),
        uid=int(uid),
        payload_offset=UBLK_HEADER_BYTES,
        payload_length=actual_len,
    )


def try_read_ublk_header_from_file(path: Path | str) -> UblkHeader | None:
    """只读读取磁盘文件前 40 字节校验 UBLK 头。"""
    file_path = Path(path)
    try:
        total_len = int(file_path.stat().st_size)
        if total_len < UBLK_HEADER_BYTES:
            return None
        with file_path.open("rb") as stream:
            raw = stream.read(UBLK_HEADER_BYTES)
    except OSError:
        return None
    if len(raw) < UBLK_HEADER_BYTES or raw[:4] != UBLK_MAGIC:
        return None
    map_id, scene, uid = struct.unpack_from("<III", raw, 4)
    payload_len = struct.unpack_from("<I", raw, 36)[0]
    if payload_len > total_len - UBLK_HEADER_BYTES:
        return None
    actual_len = (
        int(payload_len)
        if payload_len > 0 and UBLK_HEADER_BYTES + payload_len <= total_len
        else total_len - UBLK_HEADER_BYTES
    )
    if actual_len <= 0:
        return None
    return UblkHeader(
        map_id=int(map_id),
        scene=int(scene),
        uid=int(uid),
        payload_offset=UBLK_HEADER_BYTES,
        payload_length=actual_len,
    )


def find_matching_ublk_file(
    root: Path | str,
    key: MapKey,
    uid: str,
) -> Path | None:
    """在 ``<root>/SceneCache/SceneUgcCache`` 下只读查找匹配 ``(scene, map_id, uid)`` 的最新 UBLK 文件。"""
    uid_clean = str(uid or "").strip()
    if not uid_clean or not uid_clean.isdigit():
        return None
    ugc_dir = Path(root) / "SceneCache" / "SceneUgcCache"
    if not ugc_dir.is_dir():
        return None
    uid_int = int(uid_clean)
    best_path: Path | None = None
    best_mtime = -1
    try:
        candidates = list(ugc_dir.rglob("*.cache"))
    except OSError:
        return None
    for path in candidates:
        hdr = try_read_ublk_header_from_file(path)
        if hdr is None or hdr.scene != key.scene or hdr.map_id != key.map_id or hdr.uid != uid_int:
            continue
        try:
            mtime = int(path.stat().st_mtime_ns)
        except OSError:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best_path = path
    return best_path


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    end = len(buf)
    while pos < end:
        byte_val = buf[pos]
        pos += 1
        result |= (byte_val & 0x7F) << shift
        if (byte_val & 0x80) == 0:
            return int(result), pos
        shift += 7
        if shift >= 64:
            raise GameCacheFormatError("Malformed protobuf varint in UBLK.")
    raise GameCacheFormatError("Unexpected EOF while reading protobuf varint in UBLK.")


def _skip_wire_field(buf: memoryview, wire_type: int, pos: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
    elif wire_type == 1:
        pos += 8
    elif wire_type == 2:
        length, pos = _read_varint(buf, pos)
        pos += length
    elif wire_type == 5:
        pos += 4
    else:
        raise GameCacheFormatError(f"Unsupported protobuf wire type {wire_type} in UBLK.")
    if pos > len(buf):
        raise GameCacheFormatError("Truncated protobuf field in UBLK.")
    return pos


def _to_signed_i32(val: int) -> int:
    u32 = val & 0xFFFFFFFF
    return u32 - 0x100000000 if u32 >= 0x80000000 else u32


def _parse_chunk_coord(buf: memoryview) -> tuple[int, int]:
    cx = 0
    cz = 0
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            val, pos = _read_varint(buf, pos)
            if fn == 1:
                cx = _to_signed_i32(val)
            elif fn == 2:
                cz = _to_signed_i32(val)
        else:
            pos = _skip_wire_field(buf, wt, pos)
    return cx, cz


def _apply_vertex_fields(
    buffers: _UblkBuffers,
    coord: tuple[int, int],
    f6_elev: memoryview | None,
    f7_water: memoryview | None,
) -> None:
    has_elev = f6_elev is not None and len(f6_elev) == 25
    has_water = f7_water is not None and len(f7_water) == 25
    if not (has_elev or has_water):
        return
    cx, cz = coord
    grid = buffers.grid
    gz_max = grid.gz_min + grid.height
    for dz in range(5):
        row = gz_max - (cz * 4 + dz)
        if not (0 <= row < grid.height):
            continue
        for dx in range(5):
            col = (cx * 4 + dx) - grid.gx_min
            if not (0 <= col < grid.width):
                continue
            idx = dz * 5 + dx
            buffers.vertex_covered[row, col] = True
            if has_elev:
                assert f6_elev is not None
                buffers.vertex_elev[row, col] = f6_elev[idx]
                buffers.elevation_covered[row, col] = True
            if has_water:
                assert f7_water is not None
                buffers.vertex_water[row, col] = f7_water[idx]
                buffers.water_covered[row, col] = True


def _apply_road_field(
    buffers: _UblkBuffers,
    coord: tuple[int, int],
    f8_road: memoryview | None,
) -> None:
    if f8_road is None or len(f8_road) != 16:
        return
    cx, cz = coord
    grid = buffers.grid
    gz_max = grid.gz_min + grid.height
    for dz in range(4):
        row = gz_max - 1 - (cz * 4 + dz)
        if not (0 <= row < grid.height):
            continue
        for dx in range(4):
            col = (cx * 4 + dx) - grid.gx_min
            if not (0 <= col < grid.width):
                continue
            buffers.cell_covered[row, col] = True
            buffers.cell_road[row, col] = f8_road[dz * 4 + dx]


def _parse_chunk(chunk: memoryview, buffers: _UblkBuffers) -> None:
    coord: tuple[int, int] | None = None
    f6_elev: memoryview | None = None
    f7_water: memoryview | None = None
    f8_road: memoryview | None = None

    pos = 0
    end = len(chunk)
    while pos < end:
        tag, pos = _read_varint(chunk, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 2:
            length, pos = _read_varint(chunk, pos)
            if pos + length > end:
                raise GameCacheFormatError("Truncated UBLK chunk field.")
            part = chunk[pos : pos + length]
            pos += length
            if fn == 1:
                coord = _parse_chunk_coord(part)
            elif fn == 6:
                f6_elev = part
            elif fn == 7:
                f7_water = part
            elif fn == 8:
                f8_road = part
        else:
            pos = _skip_wire_field(chunk, wt, pos)

    if coord is None:
        return
    _apply_vertex_fields(buffers, coord, f6_elev, f7_water)
    _apply_road_field(buffers, coord, f8_road)


def parse_ublk(data: bytes | bytearray | memoryview, grid: WorldGrid) -> UblkTerrainData:
    """解码 UBLK 字节流并映射到 ``grid``。"""
    header = try_read_ublk_header(data)
    if header is None:
        raise GameCacheFormatError("Invalid UBLK cache header.")

    view = _byte_view(data)
    payload = view[header.payload_offset : header.payload_offset + header.payload_length]
    buffers = _UblkBuffers.create(grid)

    chunk_count = 0
    pos = 0
    end = len(payload)
    while pos < end:
        tag, pos = _read_varint(payload, pos)
        fn = tag >> 3
        wt = tag & 7
        if fn == 1 and wt == 2:
            length, pos = _read_varint(payload, pos)
            if pos + length > end:
                raise GameCacheFormatError("Truncated UBLK chunk entry.")
            _parse_chunk(payload[pos : pos + length], buffers)
            pos += length
            chunk_count += 1
        else:
            pos = _skip_wire_field(payload, wt, pos)

    water_count = int(np.count_nonzero(buffers.vertex_covered & (buffers.vertex_water == WATER_INLAND)))
    road_mask = buffers.cell_covered & (buffers.cell_road != 0)
    road_count = int(np.count_nonzero(road_mask))
    road_vals, road_cnts = np.unique(buffers.cell_road[road_mask], return_counts=True)
    road_counts = {int(v): int(c) for v, c in zip(road_vals.tolist(), road_cnts.tolist())}

    return UblkTerrainData(
        header=header,
        chunk_count=chunk_count,
        vertex_elevation=buffers.vertex_elev,
        vertex_water=buffers.vertex_water,
        vertex_covered=buffers.vertex_covered,
        cell_road=buffers.cell_road,
        cell_covered=buffers.cell_covered,
        water_vertex_count=water_count,
        road_cell_count=road_count,
        road_material_counts=road_counts,
        elevation_covered=buffers.elevation_covered,
        water_covered=buffers.water_covered,
    )


def try_parse_ublk_file(path: Path | str | None, grid: WorldGrid) -> UblkTerrainData | None:
    """只读解析磁盘 UBLK 文件；缺失或损坏时安全返回 None。"""
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        return parse_ublk(file_path.read_bytes(), grid)
    except (OSError, GameCacheFormatError, ValueError):
        return None


def separate_water_and_waterfalls(ublk: UblkTerrainData) -> tuple[MaskBool, MaskBool]:
    """将 UBLK 内陆水体分离为平静水池/河道 vs 瀑布口/崖瀑（4-邻域高程跨度 >= 2 层）。"""
    rows, cols = ublk.vertex_water.shape
    pool_water = np.zeros((rows, cols), dtype=np.bool_)
    spouts = np.zeros((rows, cols), dtype=np.bool_)
    water_cov = ublk.vertex_covered if ublk.water_covered is None else ublk.water_covered
    elev_cov = ublk.vertex_covered if ublk.elevation_covered is None else ublk.elevation_covered

    inland = water_cov & (ublk.vertex_water == WATER_INLAND)
    if not np.any(inland):
        return pool_water, spouts

    # 无高程覆盖的水体直接视为平静水池。
    no_elev = inland & (~elev_cov)
    pool_water[no_elev] = True

    with_elev = inland & elev_cov
    if not np.any(with_elev):
        return pool_water, spouts

    elev = ublk.vertex_elevation.astype(np.int16)
    min_e = elev.copy()
    max_e = elev.copy()
    for dy, dx in _DIRS4:
        r_src = slice(max(0, dy), rows + min(0, dy))
        c_src = slice(max(0, dx), cols + min(0, dx))
        r_dst = slice(max(0, -dy), rows + min(0, -dy))
        c_dst = slice(max(0, -dx), cols + min(0, -dx))
        nb_ok = elev_cov[r_src, c_src]
        nb_val = elev[r_src, c_src]
        min_e[r_dst, c_dst] = np.where(nb_ok, np.minimum(min_e[r_dst, c_dst], nb_val), min_e[r_dst, c_dst])
        max_e[r_dst, c_dst] = np.where(nb_ok, np.maximum(max_e[r_dst, c_dst], nb_val), max_e[r_dst, c_dst])

    is_spout = with_elev & ((max_e - min_e) >= 2)
    spouts[is_spout] = True
    pool_water[with_elev & (~is_spout)] = True
    return pool_water, spouts


__all__ = [
    "UBLK_HEADER_BYTES",
    "UBLK_MAGIC",
    "WATER_COASTAL_BORDER",
    "WATER_INLAND",
    "WATER_NONE",
    "UblkHeader",
    "UblkTerrainData",
    "find_matching_ublk_file",
    "parse_ublk",
    "separate_water_and_waterfalls",
    "try_parse_ublk_file",
    "try_read_ublk_header",
    "try_read_ublk_header_from_file",
]
