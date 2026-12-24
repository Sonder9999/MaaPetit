"""Local PR Review diagnostic runner (dev/review-release only; not for upstream PRs)."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np

from .bundle_stitcher import extract_gradient_features
from .flat_map import ChunkGrid, FlatMapBundle
from .game_cache_map import (
    build_fused_map_views,
    load_terrain_snapshot_from_cache,
    render_snapshot_cache_image,
)
from .map_player_locator_fusion import extract_coast_dock_landmarks


def _imread_unicode(path: Path) -> np.ndarray[Any, Any] | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite_unicode(path: Path, img: np.ndarray[Any, Any]) -> bool:
    try:
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def _encode_png_data_url(bgr: np.ndarray[Any, Any], max_dim: int = 1200) -> str:
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _find_latest_island_pano(data_dir: Path | None) -> tuple[Path | None, dict[str, Any]]:
    candidates: list[Path] = []
    search_roots = []
    if data_dir is not None:
        search_roots.append(data_dir / "cache" / "islands")
        search_roots.append(data_dir / "island_cache")
        search_roots.append(data_dir)
    search_roots.append(Path.cwd() / "cache" / "islands")
    search_roots.append(Path.cwd() / "data" / "island_cache")
    for root in search_roots:
        if root.is_dir():
            for pat in ("pano_rect.png", "pano.png", "panorama.png"):
                candidates.extend(root.rglob(pat))
    if not candidates:
        return None, {}
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    meta: dict[str, Any] = {}
    for meta_name in ("meta.json", "island.json", "manifest.json", "calibration.json"):
        mp = latest.parent / meta_name
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
    return latest, meta


def _find_latest_locate_result(data_dir: Path | None) -> dict[str, Any] | None:
    msg_dirs = []
    if data_dir is not None:
        msg_dirs.append(data_dir / "debug" / "messages")
    msg_dirs.append(Path.cwd() / "debug" / "messages")
    log_files: list[Path] = []
    for d in msg_dirs:
        if d.is_dir():
            log_files.extend(d.glob("*.log"))
    if not log_files:
        return None
    log_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    cell_re = re.compile(r"单格=\((\d+),\s*(\d+)\)")
    yaw_re = re.compile(r"朝向=([0-9.\-]+)")
    conf_re = re.compile(r"置信度=([0-9.]+)")
    world_re = re.compile(r"世界坐标\(x,y,z\)=\(([^)]+)\)")
    for lf in log_files[:5]:
        try:
            lines = lf.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        for line in reversed(lines):
            if "[map_player_locate]" in line and "定位成功" in line:
                m_cell = cell_re.search(line)
                if not m_cell:
                    continue
                col, row = int(m_cell.group(1)), int(m_cell.group(2))
                m_yaw = yaw_re.search(line)
                m_conf = conf_re.search(line)
                m_world = world_re.search(line)
                return {
                    "col": col,
                    "row": row,
                    "yaw_deg": float(m_yaw.group(1)) if m_yaw else None,
                    "confidence": float(m_conf.group(1)) if m_conf else None,
                    "world_xyz": m_world.group(1) if m_world else None,
                    "log_file": lf.name,
                }
    return None


def _snapshot_metrics(snap: Any, cache_set: Any) -> dict[str, Any]:
    rows, cols = snap.shape
    return {
        "grid_shape": f"{cols}x{rows}",
        "cols": int(cols),
        "rows": int(rows),
        "ublk_enabled": bool(
            getattr(snap, "ublk_enabled", False)
            or getattr(snap, "has_ublk", False)
            or getattr(snap, "ublk", None) is not None
            or int(np.count_nonzero(getattr(snap, "road_mask", np.zeros(1)))) > 0
            or int(np.count_nonzero(getattr(snap, "inland_water_mask", np.zeros(1)))) > 0
        ),
        "uid": str(getattr(cache_set, "uid", "")),
        "scene": int(getattr(cache_set, "scene", 0)),
        "walkable_cells": int(np.count_nonzero(snap.walkable)),
        "cliff_cells": int(np.count_nonzero(snap.cliff_mask)) if hasattr(snap, "cliff_mask") else 0,
        "waterfall_spout_cells": int(np.count_nonzero(snap.waterfall_spout_mask)) if hasattr(snap, "waterfall_spout_mask") else 0,
        "road_cells": int(np.count_nonzero(snap.road_mask)) if hasattr(snap, "road_mask") else 0,
        "inland_water_cells": int(np.count_nonzero(snap.inland_water_mask)) if hasattr(snap, "inland_water_mask") else 0,
        "hard_collider_cells": int(np.count_nonzero(snap.hard_collider_mask)) if hasattr(snap, "hard_collider_mask") else 0,
        "flower_cells": int(np.count_nonzero(snap.flower_mask)) if hasattr(snap, "flower_mask") else 0,
        "surface1_clearance_cells": int(np.count_nonzero(snap.surface1_clearance_mask)) if hasattr(snap, "surface1_clearance_mask") else 0,
        "building_perimeter_cells": int(np.count_nonzero(snap.building_perimeter_mask)) if hasattr(snap, "building_perimeter_mask") else 0,
        "shallow_shoal_cells": int(np.count_nonzero(snap.coast_geometry.shallow_shoal)),
        "dock_mask_cells": int(np.count_nonzero(snap.coast_geometry.dock_mask)),
    }


def _save_out(out_dir: Path, name: str, img: np.ndarray[Any, Any] | None, payload: dict[str, Any]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    if img is not None:
        _imwrite_unicode(out_dir / f"{name}.png", img)
    (out_dir / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out_dir / f"{name}.png")


def run_probe(mode: str, out_dir: Path, data_dir: Path | None) -> dict[str, Any]:
    if mode == "cache_read":
        snap, cache_set = load_terrain_snapshot_from_cache()
        img, _cg = render_snapshot_cache_image(snap, cell_px=6)
        metrics = _snapshot_metrics(snap, cache_set)
        landmarks = extract_coast_dock_landmarks(snap)
        metrics["landmarks"] = [
            {"name": lm.name, "col": round(lm.col, 1), "row": round(lm.row, 1)} for lm in landmarks
        ]
        out_path = _save_out(out_dir, "review_cache_read", img, metrics)
        return {
            "ok": True,
            "mode": mode,
            "summary": f"缓存读取成功：{metrics['grid_shape']} (UBLK={metrics['ublk_enabled']})，可行走 {metrics['walkable_cells']} 格，地标 {len(landmarks)} 个",
            "metrics": metrics,
            "imageDataUrl": _encode_png_data_url(img),
            "outputPath": out_path,
        }

    if mode == "cache_scan_fusion":
        snap, _cache_set = load_terrain_snapshot_from_cache()
        pano_path, meta = _find_latest_island_pano(data_dir)
        scan_bundle = None
        if pano_path is not None:
            pano_bgr = _imread_unicode(pano_path)
            if pano_bgr is not None:
                h, w = pano_bgr.shape[:2]
                rows, cols = snap.shape
                n_chunks_x = max(1, int(round(cols / 16.0)))
                n_chunks_y = max(1, int(round(rows / 16.0)))
                chunk_w = float(w) / float(n_chunks_x)
                chunk_h = float(h) / float(n_chunks_y)
                cg = ChunkGrid(
                    x_lines=tuple(float(i) * chunk_w for i in range(n_chunks_x + 1)),
                    y_lines=tuple(float(i) * chunk_h for i in range(n_chunks_y + 1)),
                    chunk_width_px=chunk_w,
                    chunk_height_px=chunk_h,
                    chunk_size=16,
                )
                scan_bundle = FlatMapBundle(pano_bgr, cg, cell_meters=0.6)
        views = build_fused_map_views(snap, scan_bundle, cell_px=6)
        cache_img = views.get_view("cache").image
        scan_img = views.get_view("scan").image
        if scan_bundle is not None:
            resized_cache = cv2.resize(cache_img, (scan_img.shape[1], scan_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            blended = cv2.addWeighted(scan_img, 0.65, resized_cache, 0.35, 0.0)
        else:
            blended = cache_img
        align = views.alignment
        metrics = {
            "available_views": list(views.available_views()),
            "scan_pano_found": str(pano_path) if pano_path else None,
            "alignment_mode": getattr(align, "alignment_mode", None),
            "anchor_iou": round(float(getattr(align, "anchor_iou", 0.0)), 4) if align else None,
            "residual_col": int(getattr(align, "residual_col", 0)) if align else None,
            "residual_row": int(getattr(align, "residual_row", 0)) if align else None,
            "fusion_meta": views.fusion_meta,
            "grid_shape": f"{snap.shape[1]}x{snap.shape[0]}",
        }
        out_path = _save_out(out_dir, "review_cache_scan_fusion", blended, metrics)
        return {
            "ok": True,
            "mode": mode,
            "summary": (
                f"融合完成：视图 {views.available_views()}，配准模式={metrics['alignment_mode'] or '已加载扫图'}"
                + (f"，IoU={metrics['anchor_iou']}" if metrics["anchor_iou"] is not None else "")
            ),
            "metrics": metrics,
            "imageDataUrl": _encode_png_data_url(blended),
            "secondaryImageDataUrl": _encode_png_data_url(cache_img) if scan_bundle is not None else "",
            "outputPath": out_path,
        }

    if mode == "map_scan":
        pano_path, meta = _find_latest_island_pano(data_dir)
        if pano_path is not None:
            src_img = _imread_unicode(pano_path)
            source_label = str(pano_path)
        else:
            snap, _ = load_terrain_snapshot_from_cache()
            src_img, _ = render_snapshot_cache_image(snap, cell_px=6)
            source_label = "fallback:cache_preview (未找到历史扫图 pano_rect.png)"
        if src_img is None:
            return {"ok": False, "mode": mode, "summary": "无法读取扫图图像", "metrics": {}}
        grad = extract_gradient_features(src_img)
        grad_norm = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        grad_vis = cv2.applyColorMap(grad_norm, cv2.COLORMAP_TURBO)
        metrics = {
            "source": source_label,
            "image_size": f"{src_img.shape[1]}x{src_img.shape[0]}",
            "gradient_mean": round(float(grad.mean()), 3),
            "gradient_max": round(float(grad.max()), 3),
            "gradient_p95": round(float(np.percentile(grad, 95)), 3),
            "meta_keys": sorted(meta.keys())[:12],
        }
        out_path = _save_out(out_dir, "review_map_scan_grad", grad_vis, metrics)
        return {
            "ok": True,
            "mode": mode,
            "summary": f"扫图 Sobel 梯度特征检查完成：{metrics['image_size']}，梯度均值={metrics['gradient_mean']}，P95={metrics['gradient_p95']}",
            "metrics": metrics,
            "imageDataUrl": _encode_png_data_url(src_img),
            "secondaryImageDataUrl": _encode_png_data_url(grad_vis),
            "outputPath": out_path,
        }

    if mode == "map_localization":
        snap, cache_set = load_terrain_snapshot_from_cache()
        img, _cg = render_snapshot_cache_image(snap, cell_px=6)
        landmarks = extract_coast_dock_landmarks(snap)
        vis = img.copy()
        for lm in landmarks:
            px, py = int(round(lm.col * 6)), int(round(lm.row * 6))
            cv2.circle(vis, (px, py), 8, (0, 255, 255), 2)
            cv2.putText(vis, lm.name, (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

        last_loc = _find_latest_locate_result(data_dir)
        if last_loc is not None:
            ppx = int(round(last_loc["col"] * 6))
            ppy = int(round(last_loc["row"] * 6))
            cv2.circle(vis, (ppx, ppy), 16, (0, 0, 255), 3)
            cv2.circle(vis, (ppx, ppy), 5, (255, 255, 255), -1)
            if last_loc.get("yaw_deg") is not None:
                rad = math.radians(float(last_loc["yaw_deg"]))
                ex = int(round(ppx + math.sin(rad) * 32))
                ey = int(round(ppy - math.cos(rad) * 32))
                cv2.arrowedLine(vis, (ppx, ppy), (ex, ey), (0, 80, 255), 3, tipLength=0.35)
            label = f"PLAYER ({last_loc['col']},{last_loc['row']})"
            cv2.putText(vis, label, (max(8, ppx - 70), max(24, ppy - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, label, (max(8, ppx - 70), max(24, ppy - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 120, 255), 2, cv2.LINE_AA)

        metrics = {
            "grid_shape": f"{snap.shape[1]}x{snap.shape[0]}",
            "latest_live_locate": last_loc,
            "landmark_count": len(landmarks),
            "landmarks": [
                {"name": lm.name, "col": round(lm.col, 1), "row": round(lm.row, 1)}
                for lm in landmarks
            ],
            "uid": str(getattr(cache_set, "uid", "")),
        }
        out_path = _save_out(out_dir, "review_map_localization", vis, metrics)
        loc_text = (
            f"最新实机定位：格点=({last_loc['col']}, {last_loc['row']})，朝向={last_loc['yaw_deg']}°，置信度={last_loc['confidence']}"
            if last_loc
            else "尚未检测到实机定位记录，仅显示地标锚点"
        )
        return {
            "ok": True,
            "mode": mode,
            "summary": f"{loc_text}（地标 {len(landmarks)} 个）",
            "metrics": metrics,
            "imageDataUrl": _encode_png_data_url(vis),
            "outputPath": out_path,
        }

    return {"ok": False, "mode": mode, "summary": f"未知 Review 模式: {mode}", "metrics": {}}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "cache_read"
    data_dir = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
    out_dir = (data_dir / "review_outputs") if data_dir else (Path.cwd() / "review_outputs")
    try:
        res = run_probe(mode, out_dir, data_dir)
    except Exception as exc:
        res = {"ok": False, "mode": mode, "summary": f"执行失败: {exc}", "metrics": {}}
    sys.stdout.write(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
