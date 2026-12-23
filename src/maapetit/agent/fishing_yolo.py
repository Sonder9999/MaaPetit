"""High-precision fishing YOLO preprocessing and output decoding compatibility layer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FishingYoloBox:
    """Single decoded detection in original frame pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str = ""

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Letterbox scale and padding metadata for mapping model coords back to frame pixels."""

    scale: float
    pad_x: float
    pad_y: float
    input_w: int
    input_h: int
    src_w: int
    src_h: int


class _OrtRunner(Protocol):
    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]: ...
    def get_inputs(self) -> list[object]: ...


def letterbox_bgr(
    bgr: np.ndarray[Any, Any],
    input_size: tuple[int, int] = (640, 640),
    *,
    pad_value: int = 114,
) -> tuple[np.ndarray[Any, Any], LetterboxTransform]:
    """Resize BGR image with aspect-preserving letterbox into NCHW float32 RGB [0, 1]."""
    src_h, src_w = bgr.shape[:2]
    in_w, in_h = int(input_size[0]), int(input_size[1])
    scale = min(in_w / float(max(1, src_w)), in_h / float(max(1, src_h)))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = 0.5 * (in_w - new_w)
    pad_y = 0.5 * (in_h - new_h)
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )
    if canvas.shape[0] != in_h or canvas.shape[1] != in_w:
        canvas = cv2.resize(canvas, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
    meta = LetterboxTransform(scale, pad_x, pad_y, in_w, in_h, src_w, src_h)
    return tensor, meta


def decode_fishing_yolo_output(
    raw: np.ndarray[Any, Any],
    meta: LetterboxTransform,
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    class_names: dict[int, str] | None = None,
) -> list[FishingYoloBox]:
    """Decode end-to-end (1, N, 6) or head (1, 4+C, N)/(1, N, 4+C) YOLO outputs."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []
    if arr.shape[1] == 6 and arr.shape[0] <= 1000:
        return _decode_end_to_end(arr, meta, conf_threshold, class_names)
    rows = arr.T if arr.shape[0] < arr.shape[1] else arr
    if rows.shape[1] < 5:
        return []
    return _decode_anchor_free(rows, meta, conf_threshold, iou_threshold, class_names)


def _decode_end_to_end(
    rows: np.ndarray[Any, Any],
    meta: LetterboxTransform,
    conf_threshold: float,
    class_names: dict[int, str] | None,
) -> list[FishingYoloBox]:
    names = class_names or {}
    out: list[FishingYoloBox] = []
    for row in rows:
        conf = float(row[4])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = _unletterbox_xyxy(row[:4], meta)
        cid = int(round(float(row[5])))
        out.append(FishingYoloBox(x1, y1, x2, y2, conf, cid, names.get(cid, str(cid))))
    out.sort(key=lambda b: b.confidence, reverse=True)
    return out


def _decode_anchor_free(
    rows: np.ndarray[Any, Any],
    meta: LetterboxTransform,
    conf_threshold: float,
    iou_threshold: float,
    class_names: dict[int, str] | None,
) -> list[FishingYoloBox]:
    scores = rows[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(rows)), cls_ids]
    keep_mask = confs >= conf_threshold
    if not np.any(keep_mask):
        return []
    sel_rows = rows[keep_mask]
    sel_confs = confs[keep_mask]
    sel_cls = cls_ids[keep_mask]
    boxes_xyxy = _cxcywh_to_xyxy(sel_rows[:, :4], meta)
    keep_idx = _nms(boxes_xyxy, sel_confs, iou_threshold)
    names = class_names or {}
    return [
        FishingYoloBox(
            float(boxes_xyxy[i, 0]),
            float(boxes_xyxy[i, 1]),
            float(boxes_xyxy[i, 2]),
            float(boxes_xyxy[i, 3]),
            float(sel_confs[i]),
            int(sel_cls[i]),
            names.get(int(sel_cls[i]), str(int(sel_cls[i]))),
        )
        for i in keep_idx
    ]


def _cxcywh_to_xyxy(cxcywh: np.ndarray[Any, Any], meta: LetterboxTransform) -> np.ndarray[Any, Any]:
    cx, cy, w, h = cxcywh[:, 0], cxcywh[:, 1], cxcywh[:, 2], cxcywh[:, 3]
    x1 = np.clip((cx - 0.5 * w - meta.pad_x) / meta.scale, 0.0, float(meta.src_w))
    y1 = np.clip((cy - 0.5 * h - meta.pad_y) / meta.scale, 0.0, float(meta.src_h))
    x2 = np.clip((cx + 0.5 * w - meta.pad_x) / meta.scale, 0.0, float(meta.src_w))
    y2 = np.clip((cy + 0.5 * h - meta.pad_y) / meta.scale, 0.0, float(meta.src_h))
    return np.stack([x1, y1, x2, y2], axis=1)


def _unletterbox_xyxy(xyxy: np.ndarray[Any, Any], meta: LetterboxTransform) -> tuple[float, float, float, float]:
    x1 = max(0.0, min(float(meta.src_w), (float(xyxy[0]) - meta.pad_x) / meta.scale))
    y1 = max(0.0, min(float(meta.src_h), (float(xyxy[1]) - meta.pad_y) / meta.scale))
    x2 = max(0.0, min(float(meta.src_w), (float(xyxy[2]) - meta.pad_x) / meta.scale))
    y2 = max(0.0, min(float(meta.src_h), (float(xyxy[3]) - meta.pad_y) / meta.scale))
    return x1, y1, x2, y2


def _nms(boxes: np.ndarray[Any, Any], scores: np.ndarray[Any, Any], iou_threshold: float) -> list[int]:
    order = np.argsort(scores)[::-1].tolist()
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if not order:
            break
        rem = np.asarray(order, dtype=np.int64)
        xx1 = np.maximum(boxes[i, 0], boxes[rem, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rem, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rem, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rem, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        area_r = np.maximum(0.0, boxes[rem, 2] - boxes[rem, 0]) * np.maximum(0.0, boxes[rem, 3] - boxes[rem, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = [order[k] for k in range(len(order)) if float(iou[k]) <= iou_threshold]
    return keep


def resolve_input_size(session: _OrtRunner, default: tuple[int, int] = (640, 640)) -> tuple[int, int]:
    """Inspect ONNX session input shape to support 640/800/960/1280 high-precision fishing models."""
    inputs = session.get_inputs()
    if not inputs:
        return default
    shape = getattr(inputs[0], "shape", None)
    if not shape or len(shape) < 4:
        return default
    h, w = shape[2], shape[3]
    if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
        return (w, h)
    return default
