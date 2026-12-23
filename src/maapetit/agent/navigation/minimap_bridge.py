"""Python Agent <-> Tauri 悬浮小地图统一 UDP 推送总线、离线快照兜底与覆写热重载。

路径约定与 Rust 侧 `commands::minimap` / `commands::overlay::debug` 严格一致：
- 实时推送：经 `debug_hud.emit_minimap_state` 通过本地 loopback UDP (`127.0.0.1`) 推送，消除 12 Hz 高频写盘抖动。
- 静态快照兜底：`<root>/cache/runtime/minimap_state.json`（UDP 未就绪、阶段切换、重锚定或低频心跳时原子落盘）。
- 双视图底图导出：`<root>/cache/islands/<island_id>/pano_cache.png` 与 `pano_scan.png`（对接 Wave 1 `MapFusionViews`）。
- 用户覆写：`<root>/cache/islands/<island_id>/user_overrides.json`（按递增 `revision` 热重载）。
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any

from maapetit.agent import debug_hud
from maapetit.agent.file_io import read_json, write_json

from .island_cache import IslandCacheStore

MINIMAP_SCHEMA_VERSION: int = 1
DEFAULT_DISK_FALLBACK_INTERVAL_S: float = 2.0


def default_minimap_state_path(cache_root: Path | str | None = None) -> Path:
    """返回悬浮小地图实时状态快照路径（默认 `<repo>/cache/runtime/minimap_state.json`）。"""
    if cache_root is None:
        from maapetit.agent.runtime_paths import data_directory
        from maapetit.paths import app_root
        base = data_directory(app_root()) / "cache"
    else:
        base = Path(cache_root)
    return base / "runtime" / "minimap_state.json"


def default_minimap_nav_target_path(cache_root: Path | str | None = None) -> Path:
    """返回悬浮小地图定点寻路指令文件路径（默认 `<repo>/cache/runtime/minimap_nav_target.json`）。"""
    if cache_root is None:
        from maapetit.agent.runtime_paths import data_directory
        from maapetit.paths import app_root
        base = data_directory(app_root()) / "cache"
    else:
        base = Path(cache_root)
    return base / "runtime" / "minimap_nav_target.json"


def read_minimap_nav_target(cache_root: Path | str | None = None) -> dict[str, Any] | None:
    """读取最新的小地图点击定点目标 `{seq, island_id, x, y}`；文件不存在或格式非法时返回 None。"""
    path = default_minimap_nav_target_path(cache_root)
    if not path.is_file():
        return None
    raw = read_json(path)
    if not isinstance(raw, dict):
        return None
    try:
        x = float(raw["x"])
        y = float(raw["y"])
        seq = int(raw.get("seq", 0) or 0)
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "seq": seq,
        "island_id": str(raw.get("island_id") or "").strip(),
        "x": x,
        "y": y,
    }


def _append_pose_xyz_fields(out: dict[str, Any], getter: Any) -> dict[str, Any]:
    """向后兼容透出三维世界坐标与校准元信息：仅在存在有效数据时追加字段，不改变旧快照形态。"""
    z_val = getter("z", None)
    z_source = getter("z_source", "")
    world_xyz = getter("world_xyz", None)
    grid_cell = getter("grid_cell", None)
    world_grid_xy = getter("world_grid_xy", None)
    elevation_tier = getter("elevation_tier", None)
    calibration_mode = getter("calibration_mode", "")

    if world_xyz is not None and isinstance(world_xyz, (list, tuple)) and len(world_xyz) == 3:
        wx, wy, wz = world_xyz
        out["world_xyz"] = [
            round(float(wx), 3),
            round(float(wy), 3),
            round(float(wz), 3) if wz is not None else None,
        ]
        out["z"] = round(float(z_val), 3) if z_val is not None else (round(float(wz), 3) if wz is not None else None)
    elif z_val is not None:
        out["z"] = round(float(z_val), 3)
    if z_source and str(z_source) != "none":
        out["z_source"] = str(z_source)
    elif "world_xyz" in out:
        out["z_source"] = str(z_source or "none")
    if grid_cell is not None and isinstance(grid_cell, (list, tuple)) and len(grid_cell) == 2:
        out["grid_cell"] = [int(grid_cell[0]), int(grid_cell[1])]
    if world_grid_xy is not None and isinstance(world_grid_xy, (list, tuple)) and len(world_grid_xy) == 2:
        out["world_grid_xy"] = [int(world_grid_xy[0]), int(world_grid_xy[1])]
    if elevation_tier is not None:
        out["elevation_tier"] = int(elevation_tier)
    if calibration_mode:
        out["calibration_mode"] = str(calibration_mode)
    return out


def _serialize_pose(pose: Any | None) -> dict[str, Any] | None:
    if pose is None:
        return None
    if isinstance(pose, dict):
        x, y = pose.get("x"), pose.get("y")
        if x is None or y is None:
            return None
        out: dict[str, Any] = {
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "yaw_deg": round(float(pose.get("yaw_deg", 0.0) or 0.0), 2),
            "sigma_xy": round(float(pose.get("sigma_xy", 0.0) or 0.0), 2),
            "sigma_yaw": round(float(pose.get("sigma_yaw", 0.0) or 0.0), 2),
            "confidence": round(float(pose.get("confidence", 0.0) or 0.0), 3),
            "source": str(pose.get("source", "")),
            "yaw_known": bool(pose.get("yaw_known", True)),
        }
        return _append_pose_xyz_fields(out, pose.get)
    x = getattr(pose, "x", None)
    y = getattr(pose, "y", None)
    if x is None or y is None:
        return None
    out = {
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "yaw_deg": round(float(getattr(pose, "yaw_deg", 0.0) or 0.0), 2),
        "sigma_xy": round(float(getattr(pose, "sigma_xy", 0.0) or 0.0), 2),
        "sigma_yaw": round(float(getattr(pose, "sigma_yaw", 0.0) or 0.0), 2),
        "confidence": round(float(getattr(pose, "confidence", 0.0) or 0.0), 3),
        "source": str(getattr(pose, "source", getattr(pose, "mode", ""))),
        "yaw_known": bool(getattr(pose, "yaw_known", True)),
    }
    return _append_pose_xyz_fields(out, lambda k, d=None: getattr(pose, k, d))


def _serialize_path(current_path: Any) -> list[dict[str, Any]]:
    if current_path is None:
        return []
    wps = getattr(current_path, "waypoints", current_path)
    out: list[dict[str, Any]] = []
    for wp in wps:
        if isinstance(wp, dict):
            out.append({
                "x": round(float(wp["x"]), 2),
                "y": round(float(wp["y"]), 2),
                "jump": bool(wp.get("jump", False)),
            })
        elif hasattr(wp, "x") and hasattr(wp, "y"):
            out.append({
                "x": round(float(wp.x), 2),
                "y": round(float(wp.y), 2),
                "jump": bool(getattr(wp, "jump", False)),
            })
        elif isinstance(wp, Sequence) and len(wp) >= 2:
            out.append({"x": round(float(wp[0]), 2), "y": round(float(wp[1]), 2), "jump": False})
    return out


def _serialize_trees(trees: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in trees:
        if isinstance(t, dict):
            if t.get("removed"):
                continue
            sp = "fruit" if str(t.get("species", "plain")) == "fruit" else "plain"
            out.append({
                "id": str(t["id"]),
                "x": round(float(t["x"]), 2),
                "y": round(float(t["y"]), 2),
                "approach_x": round(float(t.get("approach_x", t["x"])), 2),
                "approach_y": round(float(t.get("approach_y", t["y"])), 2),
                "species": sp,
                "has_fruit_now": bool(t.get("has_fruit_now", sp == "fruit")),
                "state": str(t.get("state", "pending")),
            })
        else:
            if getattr(t, "removed", False):
                continue
            sp = "fruit" if str(getattr(t, "species", "plain")) == "fruit" else "plain"
            out.append({
                "id": str(t.id),
                "x": round(float(t.x), 2),
                "y": round(float(t.y), 2),
                "approach_x": round(float(getattr(t, "approach_x", t.x)), 2),
                "approach_y": round(float(getattr(t, "approach_y", t.y)), 2),
                "species": sp,
                "has_fruit_now": bool(getattr(t, "has_fruit_now", sp == "fruit")),
                "state": str(getattr(t, "state", "pending")),
            })
    return out


def _serialize_progress(progress: dict[str, Any] | None) -> dict[str, int]:
    p = progress or {}
    return {
        "done": max(0, int(p.get("done", 0) or 0)),
        "total": max(0, int(p.get("total", 0) or 0)),
        "plain_done": max(0, int(p.get("plain_done", 0) or 0)),
        "fruit_done": max(0, int(p.get("fruit_done", 0) or 0)),
        "shaken": max(0, int(p.get("shaken", 0) or 0)),
        "skipped": max(0, int(p.get("skipped", 0) or 0)),
    }


def _serialize_xy_pair(raw: Any, *, scale: float = 1.0) -> list[float] | None:
    if raw is None or not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    try:
        return [round(float(raw[0]) * scale, 2), round(float(raw[1]) * scale, 2)]
    except (TypeError, ValueError):
        return None


def _serialize_tour_point(pt: Any, idx: int, *, scale: float = 1.0) -> dict[str, Any] | None:
    if isinstance(pt, dict):
        x, y = pt.get("x"), pt.get("y")
        getter = pt.get
    elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
        x, y = pt[0], pt[1]
        getter = lambda _k, d=None: d
    else:
        x, y = getattr(pt, "x", None), getattr(pt, "y", None)
        getter = lambda k, d=None: getattr(pt, k, d)
    if x is None or y is None:
        return None
    item: dict[str, Any] = {
        "id": int(getter("id", idx + 1) or (idx + 1)),
        "x": round(float(x) * scale, 2),
        "y": round(float(y) * scale, 2),
    }
    yaw = getter("view_yaw_deg", None)
    if yaw is not None:
        item["view_yaw_deg"] = round(float(yaw), 2)
    sweep_end = _serialize_xy_pair(getter("sweep_end", None), scale=scale)
    if sweep_end is not None:
        item["sweep_end"] = sweep_end
    state = getter("state", None)
    if state is not None and str(state):
        item["state"] = str(state)
    return item


def _serialize_fishing_tour(tour: Any | None, *, tile_px: float | None = None) -> dict[str, Any] | None:
    """序列化自动钓鱼预编译巡逻路线快照；兼容世界格点自动按 tile_px 换算为全景像素，缺省时返回 None。"""
    if tour is None:
        return None
    getter = tour.get if isinstance(tour, dict) else (lambda k, d=None: getattr(tour, k, d))
    coord_space = str(getter("coord_space", "") or "")
    scale = float(tile_px) if (coord_space == "world_grid" and tile_px is not None and tile_px > 0.0) else 1.0
    raw_points = getter("tour_points", None) or ()
    points = [
        sp for idx, pt in enumerate(raw_points)
        if (sp := _serialize_tour_point(pt, idx, scale=scale)) is not None
    ]
    raw_visited = getter("visited_indices", None) or ()
    visited = sorted({int(v) for v in raw_visited if isinstance(v, (int, float)) and int(v) >= 0})
    raw_cur = getter("current_index", None)
    cur_idx = int(raw_cur) if raw_cur is not None else -1
    raw_heading = getter("heading_deg", None)
    heading_deg = round(float(raw_heading), 2) if raw_heading is not None else None
    out: dict[str, Any] = {
        "tour_points": points,
        "current_index": cur_idx,
        "visited_indices": visited,
        "target_xy": _serialize_xy_pair(getter("target_xy", None), scale=scale),
        "heading_deg": heading_deg,
        "reanchored_seq": max(0, int(getter("reanchored_seq", 0) or 0)),
    }
    raw_path = getter("tour_path", None)
    if raw_path:
        path_pts = [p for raw in raw_path if (p := _serialize_xy_pair(raw, scale=scale)) is not None]
        if path_pts:
            out["tour_path"] = path_pts
    for opt_key in ("skipped_indices", "unreachable_indices", "blacklisted_indices"):
        vals = getter(opt_key, None)
        if vals:
            out[opt_key] = sorted({int(v) for v in vals if isinstance(v, (int, float)) and int(v) >= 0})
    telemetry = getter("telemetry", None)
    if isinstance(telemetry, dict):
        out["telemetry"] = {
            "loop": max(0, int(telemetry.get("loop", 0) or 0)),
            "estimated_s": round(max(0.0, float(telemetry.get("estimated_s", 0.0) or 0.0)), 1),
            "elapsed_s": round(max(0.0, float(telemetry.get("elapsed_s", 0.0) or 0.0)), 1),
            "rate_per_hour": round(max(0.0, float(telemetry.get("rate_per_hour", 0.0) or 0.0)), 1),
        }
    return out


def extract_map_views_layers(map_views: Any | None) -> list[str]:
    """从 Wave 1 `MapFusionViews` 解析可用小地图图层清单（cache / scan / fused）。"""
    if map_views is None:
        return []
    avail_fn = getattr(map_views, "available_views", None)
    raw = list(avail_fn()) if callable(avail_fn) else list(map_views.get("views", [])) if isinstance(map_views, dict) else []
    layers: list[str] = []
    if "cache" in raw:
        layers.append("cache")
    if "scan" in raw:
        layers.append("scan")
    if "cache" in layers and "scan" in layers:
        layers.append("fused")
    return layers


def export_fused_map_layers(views: Any, island_dir: Path | str) -> dict[str, Any]:
    """将 Wave 1 `MapFusionViews` 导出的缓存层与扫描底图原子写入岛屿缓存目录供小地图切换。"""
    import cv2

    target_dir = Path(island_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    def _write_png_atomic(img: Any, filename: str) -> bool:
        if img is None or getattr(img, "size", 0) <= 0:
            return False
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return False
        dst = target_dir / filename
        tmp = target_dir / f".{filename}.tmp"
        tmp.write_bytes(buf.tobytes())
        tmp.replace(dst)
        return True

    cache_view = getattr(views, "cache_view", None)
    if cache_view is not None and getattr(cache_view, "available", False):
        if _write_png_atomic(getattr(cache_view, "image", None), "pano_cache.png"):
            exported.append("cache")

    scan_view = getattr(views, "scan_view", None)
    if scan_view is not None and getattr(scan_view, "available", False):
        if _write_png_atomic(getattr(scan_view, "image", None), "pano_scan.png"):
            exported.append("scan")

    if "cache" in exported and "scan" in exported:
        exported.append("fused")

    return {
        "available_layers": exported,
        "fusion_meta": dict(getattr(views, "fusion_meta", {}) or {}),
    }


class MinimapStatePublisher:
    """统一 UDP 推送 + 低频原子写盘兜底的小地图状态发布器；退出上下文自动发布 `active: false`。"""

    def __init__(
        self,
        state_path: Path | str | None = None,
        *,
        cache_root: Path | str | None = None,
        max_hz: float = 12.0,
        enabled: bool = True,
        clock_fn: Any = time.monotonic,
        wall_ms_fn: Any = None,
        udp_root: Path | str | None = None,
        enable_udp: bool = True,
        disk_fallback_interval_s: float = DEFAULT_DISK_FALLBACK_INTERVAL_S,
    ) -> None:
        self.state_path = (
            Path(state_path) if state_path is not None else default_minimap_state_path(cache_root)
        )
        self.enabled = bool(enabled)
        self.max_hz = float(max(0.5, min(60.0, max_hz)))
        self._min_interval = 1.0 / self.max_hz
        self._clock = clock_fn
        self._wall_ms = wall_ms_fn if callable(wall_ms_fn) else (lambda: int(time.time() * 1000))
        self._udp_root = Path(udp_root) if udp_root is not None else None
        self._enable_udp = bool(enable_udp)
        self._disk_fallback_interval_s = max(0.0, float(disk_fallback_interval_s))
        self._last_write_t: float | None = None
        self._last_disk_write_t: float | None = None
        self._last_phase: str | None = None
        self._last_active: bool | None = None
        self._last_reanchored_seq: int = 0
        self._last_payload: dict[str, Any] | None = None
        self._closed: bool = False
        self.last_transport: str = "none"

    def __enter__(self) -> MinimapStatePublisher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def publish(
        self,
        *,
        active: bool = True,
        task_name: str = "",
        phase: str = "",
        status_text: str = "",
        island_id: str = "",
        planet_name: str = "",
        pano_w: int = 0,
        pano_h: int = 0,
        tile_px: float = 10.0,
        pose: Any | None = None,
        current_path: Any = (),
        remaining_route_ids: Sequence[str] = (),
        current_target_id: str | None = None,
        target_xy: Sequence[float] | None = None,
        progress: dict[str, Any] | None = None,
        trees: Sequence[Any] = (),
        overrides_revision: int = 0,
        fishing_tour: Any | None = None,
        map_views: Any | None = None,
        available_layers: Sequence[str] | None = None,
        reanchored_seq: int | None = None,
        force: bool = False,
    ) -> bool:
        """按 `max_hz` 限频通过统一 UDP 通道推送，并在离线/阶段变化/低频心跳时落盘兜底。"""
        if not self.enabled:
            return False
        now = float(self._clock())
        ser_tour = _serialize_fishing_tour(fishing_tour, tile_px=tile_px)
        eff_reanchor = (
            max(0, int(reanchored_seq))
            if reanchored_seq is not None
            else (int(ser_tour["reanchored_seq"]) if ser_tour is not None else self._last_reanchored_seq)
        )
        reanchored = eff_reanchor > self._last_reanchored_seq
        state_changed = (phase != self._last_phase) or (bool(active) != self._last_active) or reanchored
        if (
            not force
            and not state_changed
            and self._last_write_t is not None
            and (now - self._last_write_t) < self._min_interval
        ):
            return False

        ser_target = _serialize_xy_pair(target_xy)
        layers = (
            [str(layer) for layer in available_layers]
            if available_layers is not None
            else extract_map_views_layers(map_views)
        )
        payload: dict[str, Any] = {
            "schema_version": MINIMAP_SCHEMA_VERSION,
            "updated_at_ms": int(self._wall_ms()),
            "active": bool(active),
            "task_name": str(task_name),
            "phase": str(phase),
            "status_text": str(status_text),
            "island_id": str(island_id),
            "planet_name": str(planet_name),
            "pano_w": max(0, int(pano_w)),
            "pano_h": max(0, int(pano_h)),
            "tile_px": round(float(tile_px), 2),
            "pose": _serialize_pose(pose),
            "current_path": _serialize_path(current_path),
            "remaining_route_ids": [str(rid) for rid in remaining_route_ids],
            "current_target_id": str(current_target_id) if current_target_id else None,
            "target_xy": ser_target,
            "progress": _serialize_progress(progress),
            "trees": _serialize_trees(trees),
            "overrides_revision": max(0, int(overrides_revision)),
        }
        if ser_tour is not None:
            payload["fishing_tour"] = ser_tour
        if layers:
            payload["available_layers"] = layers
        if eff_reanchor > 0:
            payload["reanchored_seq"] = eff_reanchor

        udp_sent = (
            debug_hud.emit_minimap_state(payload, root=self._udp_root)
            if self._enable_udp
            else False
        )
        disk_due = (
            self._last_disk_write_t is None
            or (now - self._last_disk_write_t) >= self._disk_fallback_interval_s
        )
        wrote_disk = False
        if (not udp_sent) or force or state_changed or disk_due:
            write_json(self.state_path, payload)
            self._last_disk_write_t = now
            wrote_disk = True

        self.last_transport = (
            "udp+disk" if (udp_sent and wrote_disk) else ("udp" if udp_sent else "disk")
        )
        self._last_write_t = now
        self._last_phase = str(phase)
        self._last_active = bool(active)
        self._last_reanchored_seq = eff_reanchor
        self._last_payload = payload
        self._closed = not bool(active)
        return True

    def close(self, *, phase: str = "idle", status_text: str = "") -> bool:
        """任务结束或异常退出时推送并原子写出 `active: false`，保留岛屿摘要便于编辑态预览。"""
        if not self.enabled:
            return False
        if self._closed and self._last_payload is not None and not self._last_payload.get("active", True):
            return False
        base = dict(self._last_payload) if self._last_payload is not None else {
            "schema_version": MINIMAP_SCHEMA_VERSION,
            "task_name": "",
            "island_id": "",
            "planet_name": "",
            "pano_w": 0,
            "pano_h": 0,
            "tile_px": 10.0,
            "pose": None,
            "current_path": [],
            "remaining_route_ids": [],
            "current_target_id": None,
            "progress": _serialize_progress(None),
            "trees": [],
            "overrides_revision": 0,
        }
        base["updated_at_ms"] = int(self._wall_ms())
        base["active"] = False
        base["phase"] = str(phase)
        if status_text:
            base["status_text"] = str(status_text)
        base["current_path"] = []
        base["current_target_id"] = None
        base["target_xy"] = None
        base.pop("fishing_tour", None)
        if self._enable_udp:
            debug_hud.emit_minimap_state(base, root=self._udp_root)
        write_json(self.state_path, base)
        now = float(self._clock())
        self._last_write_t = now
        self._last_disk_write_t = now
        self._last_phase = str(phase)
        self._last_active = False
        self._last_payload = base
        self._closed = True
        return True


def poll_overrides_if_changed(
    cache_store: IslandCacheStore,
    island_id: str,
    last_revision: int,
) -> tuple[bool, dict[str, Any] | None, int]:
    """检测 Rust/悬浮窗编辑态原子递增的 `revision`，变化时返回最新 `user_overrides`。"""
    cid = str(island_id or "").strip()
    prev = int(last_revision)
    if not cid:
        return (False, None, prev)
    overrides = cache_store.load_overrides(cid)
    rev = int(overrides.get("revision", 0) or 0)
    if rev != prev:
        return (True, overrides, rev)
    return (False, None, rev)


__all__ = [
    "DEFAULT_DISK_FALLBACK_INTERVAL_S",
    "MINIMAP_SCHEMA_VERSION",
    "MinimapStatePublisher",
    "default_minimap_nav_target_path",
    "default_minimap_state_path",
    "export_fused_map_layers",
    "extract_map_views_layers",
    "poll_overrides_if_changed",
    "read_minimap_nav_target",
]
