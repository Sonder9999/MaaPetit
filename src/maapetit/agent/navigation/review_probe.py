"""Local PR Review diagnostic runner (dev/review-release only; not for upstream PRs)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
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
        cv2.imwrite(str(out_dir / f"{name}.png"), img)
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
        snap, cache_set = load_terrain_snapshot_from_cache()
        pano_path, meta = _find_latest_island_pano(data_dir)
        scan_bundle = None
        if pano_path is not None:
            pano_bgr = cv2.imread(str(pano_path))
            if pano_bgr is not None:
                h, w = pano_bgr.shape[:2]
                rows, cols = snap.shape
                tile_px = float(meta.get("tile_px") or max(w / max(cols / 16.0, 1.0), 16.0))
                cg = ChunkGrid(origin_x=0.0, origin_y=0.0, step_x=tile_px, step_y=tile_px)
                scan_bundle = FlatMapBundle(pano_bgr, cg, cell_meters=0.6)
        views = build_fused_map_views(snap, scan_bundle, cell_px=6)
        cache_img = views.get_view("cache").image
        scan_img = views.get_view("scan").image
        if scan_bundle is not None and cache_img.shape[:2] != scan_img.shape[:2]:
            resized_cache = cv2.resize(cache_img, (scan_img.shape[1], scan_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            blended = cv2.addWeighted(scan_img, 0.62, resized_cache, 0.38, 0.0)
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
                f"融合完成：视图 {views.available_views()}，配准模式={metrics['alignment_mode'] or '仅缓存'}"
                + (f"，IoU={metrics['anchor_iou']}" if metrics["anchor_iou"] is not None else "（尚未发现历史扫图，已渲染缓存视图）")
            ),
            "metrics": metrics,
            "imageDataUrl": _encode_png_data_url(blended),
            "secondaryImageDataUrl": _encode_png_data_url(cache_img) if scan_bundle is not None else "",
            "outputPath": out_path,
        }

    if mode == "map_scan":
        pano_path, meta = _find_latest_island_pano(data_dir)
        if pano_path is not None:
            src_img = cv2.imread(str(pano_path))
            source_label = str(pano_path)
        else:
            snap, _ = load_terrain_snapshot_from_cache()
            src_img, _ = render_snapshot_cache_image(snap, cell_px=6)
            source_label = "fallback:cache_preview (未找到历史扫图 pano.png)"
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
            cv2.circle(vis, (px, py), 10, (0, 255, 255), 2)
            cv2.circle(vis, (px, py), 3, (0, 0, 255), -1)
            cv2.putText(vis, lm.name, (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, lm.name, (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
        metrics = {
            "grid_shape": f"{snap.shape[1]}x{snap.shape[0]}",
            "landmark_count": len(landmarks),
            "landmarks": [
                {"name": lm.name, "col": round(lm.col, 1), "row": round(lm.row, 1)}
                for lm in landmarks
            ],
            "uid": str(getattr(cache_set, "uid", "")),
        }
        out_path = _save_out(out_dir, "review_map_localization", vis, metrics)
        return {
            "ok": True,
            "mode": mode,
            "summary": f"定位地标锚点检验完成：自动提取 {len(landmarks)} 个海岸/码头固定锚点（{', '.join(lm.name for lm in landmarks)}）",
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
