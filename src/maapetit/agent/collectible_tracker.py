"""Non-blocking collectible popup & interact-row item name OCR tracker.

Ported from BetterPetitPlanet's `CollectibleOcrTracker.cs` and
`ItemNameRecognitionService.cs`, adapted to MaaPetit's `Runtime.ocr`,
OpenCV pipeline, and externalized JSON typo correction dictionary.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from maapetit.agent.daily.runtime import RESOURCE
from maapetit.agent.img_types import Frame
from maapetit.paths import app_root

if TYPE_CHECKING:
    from maapetit.agent.daily.runtime import OCRHit


class _OcrRuntime(Protocol):
    def ocr(
        self,
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...


DEFAULT_CORRECTIONS_FILENAME = "pickup_ocr_corrections.json"
DEFAULT_MATERIAL_PRICES_PATH = RESOURCE / "data" / "material_prices.json"
DEFAULT_CORRECTIONS_PATH = RESOURCE / "data" / DEFAULT_CORRECTIONS_FILENAME

# Quantity suffix: e.g. "x2", "X 3", "×2", "*4", "＊10"
_QTY_SUFFIX_RE = re.compile(r"^(.*?)\s*[xX×*＊]\s*(\d{1,4})\s*$")
# Leading interact verbs stripped when extracting item name from Source A prompt pills.
_ACTION_PREFIX_RE = re.compile(r"^(?:拾取|采摘|采集|收获|获得|打开)\s*[·•:：\-]?\s*")
_GENERIC_ACTION_LABELS = frozenset({"拾取", "采摘", "采集", "收获", "获得", "打开", "交谈", "查看", "坐下"})
_STRIP_PUNCT_RE = re.compile(r"^[\s·•:：,，。.!！?？\[\]【】()（）\-_~～]+|[\s·•:：,，。.!！?？\[\]【】()（）\-_~～]+$")
_HAS_LETTER_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]")


def parse_item_name_and_qty(raw: str | None) -> tuple[str, int]:
    """Parse an OCR string such as `'步甲虫 x2'` or `'木头×3'` into `(name, qty)`."""
    text = str(raw or "").strip()
    if not text:
        return ("", 1)

    qty = 1
    match = _QTY_SUFFIX_RE.match(text)
    if match:
        candidate_name = match.group(1).strip()
        try:
            parsed_qty = int(match.group(2))
            if parsed_qty >= 1:
                qty = parsed_qty
                text = candidate_name
        except ValueError:
            pass

    text = "".join(text.split())
    text = _STRIP_PUNCT_RE.sub("", text)
    return (text, qty)


def _hamming_distance_eq1(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            diffs += 1
            if diffs > 1:
                return False
    return diffs == 1


class CollectibleOcrCorrectionMap:
    """Externalized character and exact-string OCR typo normalizer with optional lexicon match."""

    def __init__(
        self,
        char_replacements: Mapping[str, str] | None = None,
        exact_replacements: Mapping[str, str] | None = None,
        known_names: Iterable[str] = (),
    ) -> None:
        self._char_map: dict[str, str] = {
            k: v
            for k, v in (char_replacements or {}).items()
            if isinstance(k, str) and isinstance(v, str) and len(k) == 1 and len(v) == 1
        }
        self._exact_map: dict[str, str] = {
            k.strip(): v.strip()
            for k, v in (exact_replacements or {}).items()
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
        }
        self._known_set: frozenset[str] = frozenset(
            name.strip() for name in known_names if isinstance(name, str) and name.strip()
        )
        by_len: dict[int, list[str]] = {}
        for name in self._known_set:
            by_len.setdefault(len(name), []).append(name)
        self._known_by_len = by_len

    @property
    def char_replacements(self) -> Mapping[str, str]:
        return self._char_map

    @property
    def exact_replacements(self) -> Mapping[str, str]:
        return self._exact_map

    def normalize(self, raw: str | None) -> str:
        name, _ = self.normalize_with_qty(raw)
        return name

    def normalize_with_qty(self, raw: str | None) -> tuple[str, int]:
        name, qty = parse_item_name_and_qty(raw)
        if not name:
            return ("", 1)

        if self._char_map:
            name = "".join(self._char_map.get(ch, ch) for ch in name)
        if name in self._exact_map:
            name = self._exact_map[name]

        if self._known_set and name not in self._known_set and len(name) >= 3:
            candidates = [
                known
                for known in self._known_by_len.get(len(name), ())
                if _hamming_distance_eq1(name, known)
            ]
            if len(candidates) == 1:
                name = candidates[0]

        return (name, qty)

    @classmethod
    def load_from_files(
        cls,
        file_paths: Sequence[Path | str | None],
        *,
        known_names: Iterable[str] = (),
    ) -> CollectibleOcrCorrectionMap:
        chars: dict[str, str] = {}
        exacts: dict[str, str] = {}
        for item in file_paths:
            if not item:
                continue
            path = Path(item)
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            char_obj = raw.get("charReplacements")
            if isinstance(char_obj, dict):
                for k, v in char_obj.items():
                    if isinstance(k, str) and isinstance(v, str) and len(k) == 1 and len(v) == 1:
                        chars[k] = v
            exact_obj = raw.get("exactReplacements")
            if isinstance(exact_obj, dict):
                for k, v in exact_obj.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        exacts[k.strip()] = v.strip()
        return cls(chars, exacts, known_names=known_names)


EMPTY_CORRECTION_MAP = CollectibleOcrCorrectionMap()


def load_known_item_names(path: Path | None = None) -> tuple[str, ...]:
    """Load canonical encyclopedia item names from `resource/data/material_prices.json`."""
    target = path if path is not None else DEFAULT_MATERIAL_PRICES_PATH
    if not target.is_file():
        return ()
    try:
        doc = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ()
    items = doc.get("items") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        return ()
    names: list[str] = []
    for entry in items:
        if isinstance(entry, dict):
            name = str(entry.get("name") or "").strip()
            if name:
                names.append(name)
    return tuple(names)


class CollectibleOcrNormalizer:
    """Hot-reloading loader for `resource/data/pickup_ocr_corrections.json` + user override."""

    def __init__(
        self,
        *,
        asset_path: Path | None = None,
        user_path: Path | None = None,
        material_prices_path: Path | None = None,
    ) -> None:
        self._asset_path = asset_path if asset_path is not None else DEFAULT_CORRECTIONS_PATH
        self._user_path = (
            user_path
            if user_path is not None
            else app_root() / "config" / DEFAULT_CORRECTIONS_FILENAME
        )
        self._material_prices_path = (
            material_prices_path if material_prices_path is not None else DEFAULT_MATERIAL_PRICES_PATH
        )
        self._lock = threading.Lock()
        self._cached_map: CollectibleOcrCorrectionMap = EMPTY_CORRECTION_MAP
        self._cached_sig: tuple[float, float] | None = None
        self._known_names: tuple[str, ...] | None = None

    @staticmethod
    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime if path.is_file() else -1.0
        except OSError:
            return -1.0

    def get_current_map(self) -> CollectibleOcrCorrectionMap:
        sig = (self._mtime(self._asset_path), self._mtime(self._user_path))
        with self._lock:
            if self._cached_sig != sig:
                if self._known_names is None:
                    self._known_names = load_known_item_names(self._material_prices_path)
                self._cached_map = CollectibleOcrCorrectionMap.load_from_files(
                    (self._asset_path, self._user_path),
                    known_names=self._known_names,
                )
                self._cached_sig = sig
            return self._cached_map

    def normalize(self, raw: str | None) -> str:
        return self.get_current_map().normalize(raw)

    def normalize_with_qty(self, raw: str | None) -> tuple[str, int]:
        return self.get_current_map().normalize_with_qty(raw)


_DEFAULT_NORMALIZER = CollectibleOcrNormalizer()


@dataclass(frozen=True)
class NormalizedRect:
    x1: float
    y1: float
    x2: float
    y2: float

    def to_pixel_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        x = max(0, min(width - 1, int(round(self.x1 * width))))
        y = max(0, min(height - 1, int(round(self.y1 * height))))
        x_end = max(x + 1, min(width, int(round(self.x2 * width))))
        y_end = max(y + 1, min(height, int(round(self.y2 * height))))
        return (x, y, x_end - x, y_end - y)


@dataclass(frozen=True)
class CollectiblePopupSlotResult:
    slot_index: int
    has_popup: bool
    dark_ratio: float
    bright_text_pixels: int
    text_rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class CollectiblePopupResult:
    has_popup: bool
    dark_ratio: float
    bright_text_pixels: int
    text_rect: tuple[int, int, int, int]
    slots: tuple[CollectiblePopupSlotResult, ...] = ()


class CollectiblePopupDetector:
    """Left-side stacked 2-row collectible acquisition popup detector.

    Uses normalized coordinates calibrated to 1280x720 (and 1920x1080) with
    16:9 / 16:10 aspect-ratio compatibility.
    """

    SLOT_ROIS: tuple[NormalizedRect, ...] = (
        NormalizedRect(0.015, 0.535, 0.190, 0.605),
        NormalizedRect(0.015, 0.605, 0.190, 0.675),
    )
    POPUP_ROI = NormalizedRect(0.015, 0.535, 0.190, 0.675)
    ANALYSIS_SIZE = (336, 75)
    TEXT_BAND_TOP = 24
    TEXT_BAND_HEIGHT = 34
    MIN_DARK_RATIO = 0.35

    @classmethod
    def slot_pixel_rect(
        cls,
        slot_index: int,
        width: int,
        height: int,
        *,
        vertical_scale: float = 1.0,
    ) -> tuple[int, int, int, int]:
        roi = cls.SLOT_ROIS[slot_index] if 0 <= slot_index < len(cls.SLOT_ROIS) else cls.POPUP_ROI
        if abs(vertical_scale - 1.0) < 1e-4:
            return roi.to_pixel_rect(width, height)
        # Preserve left-center anchor when a 16:10 frame is normalized vertically into 1280x720.
        v = max(0.5, min(1.5, float(vertical_scale)))
        cy = 0.5 * (roi.y1 + roi.y2)
        half_h = 0.5 * (roi.y2 - roi.y1) * v
        adjusted = NormalizedRect(
            roi.x1,
            max(0.0, cy - half_h),
            roi.x2,
            min(1.0, cy + half_h),
        )
        return adjusted.to_pixel_rect(width, height)

    @classmethod
    def detect(
        cls,
        frame: Frame | None,
        *,
        vertical_scale: float = 1.0,
    ) -> CollectiblePopupResult:
        if frame is None or frame.ndim != 3 or frame.size == 0:
            return CollectiblePopupResult(False, 0.0, 0, (0, 0, 0, 0), ())
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if width < 320 or height < 180:
            return CollectiblePopupResult(False, 0.0, 0, (0, 0, 0, 0), ())

        slots: list[CollectiblePopupSlotResult] = []
        max_dark = 0.0
        total_ink = 0
        primary_rect = (0, 0, 0, 0)

        for idx in range(len(cls.SLOT_ROIS)):
            slot = cls._detect_slot(frame, idx, width, height, vertical_scale=vertical_scale)
            slots.append(slot)
            if slot.dark_ratio > max_dark:
                max_dark = slot.dark_ratio
            if slot.has_popup:
                total_ink += slot.bright_text_pixels
                if primary_rect[2] <= 0:
                    primary_rect = slot.text_rect

        return CollectiblePopupResult(
            has_popup=primary_rect[2] > 0,
            dark_ratio=round(max_dark, 3),
            bright_text_pixels=total_ink,
            text_rect=primary_rect,
            slots=tuple(slots),
        )

    @classmethod
    def _detect_slot(
        cls,
        frame: Frame,
        slot_index: int,
        width: int,
        height: int,
        *,
        vertical_scale: float = 1.0,
    ) -> CollectiblePopupSlotResult:
        rx, ry, rw, rh = cls.slot_pixel_rect(
            slot_index,
            width,
            height,
            vertical_scale=vertical_scale,
        )
        patch = frame[ry : ry + rh, rx : rx + rw]
        if patch.size == 0:
            return CollectiblePopupSlotResult(slot_index, False, 0.0, 0, (0, 0, 0, 0))

        aw, ah = cls.ANALYSIS_SIZE
        normalized = cv2.resize(patch, (aw, ah), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
        dark_mask = (gray <= 145)
        dark_ratio = float(dark_mask.mean())

        hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
        bright = cv2.inRange(hsv, np.array((0, 0, 185), dtype=np.uint8), np.array((180, 100, 255), dtype=np.uint8))
        text_band = bright[cls.TEXT_BAND_TOP : cls.TEXT_BAND_TOP + cls.TEXT_BAND_HEIGHT, :]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
        joined = cv2.morphologyEx(text_band, cv2.MORPH_CLOSE, kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(joined)

        best_ink = 0
        best_box: tuple[int, int, int, int] | None = None
        for i in range(1, count):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if (
                bx > 105
                or by < 2
                or by > 10
                or (by + bh) > 33
                or bw < 34
                or bw > 245
                or bh < 18
                or bh > 29
            ):
                continue
            ink = int(cv2.countNonZero(text_band[by : by + bh, bx : bx + bw]))
            fill = ink / float(bw * bh)
            if ink < 285 or ink <= best_ink or fill < 0.18 or fill > 0.80:
                continue
            best_ink = ink
            best_box = (bx, by, bw, bh)

        if dark_ratio < cls.MIN_DARK_RATIO or best_box is None:
            return CollectiblePopupSlotResult(slot_index, False, round(dark_ratio, 3), best_ink, (0, 0, 0, 0))

        bx, by, bw, bh = best_box
        tx1 = max(0.0, min(1.0, (bx - 3) / float(aw)))
        ty1 = max(0.0, min(1.0, (cls.TEXT_BAND_TOP + by - 3) / float(ah)))
        tx2 = max(0.0, min(1.0, (bx + bw + 3) / float(aw)))
        ty2 = max(0.0, min(1.0, (cls.TEXT_BAND_TOP + by + bh + 3) / float(ah)))
        cx, cy, cw, ch = NormalizedRect(tx1, ty1, tx2, ty2).to_pixel_rect(rw, rh)
        return CollectiblePopupSlotResult(
            slot_index=slot_index,
            has_popup=True,
            dark_ratio=round(dark_ratio, 3),
            bright_text_pixels=best_ink,
            text_rect=(rx + cx, ry + cy, cw, ch),
        )


@dataclass(frozen=True)
class CollectibleEntry:
    name: str
    qty: int
    observed_at_ms: int
    source: str = "other"


@dataclass
class _SlotState:
    is_counted: bool = False
    counted_name: str | None = None
    last_seen: int | None = None
    last_read: int | None = None
    absence_observed: bool = False
    appearance: int = 0
    recognizing: bool = False
    candidate: str | None = None
    last_text_x: int | None = None
    last_text_y: int | None = None

    def reset(self) -> None:
        self.is_counted = False
        self.counted_name = None
        self.last_seen = None
        self.last_read = None
        self.absence_observed = False
        self.appearance += 1
        self.candidate = None
        self.last_text_x = None
        self.last_text_y = None


def _default_runtime_ocr_text(
    runtime: _OcrRuntime,
    frame: Frame,
    rect: tuple[int, int, int, int],
) -> str | None:
    hits = runtime.ocr(roi=rect, frame=frame)
    texts = [h.text.strip() for h in hits if h.text.strip()]
    if not texts:
        return None
    return "".join(texts)


class CollectibleOcrTracker:
    """Non-blocking asynchronous collectible OCR tracker with Slot 1 -> Slot 0 handover."""

    RECOGNITION_INTERVAL_MS = 150
    POPUP_GAP_MS = 150
    MAX_SETTLED_DELTA_X = 6
    MAX_SETTLED_DELTA_Y = 4

    def __init__(
        self,
        *,
        runtime: _OcrRuntime | None = None,
        recognize_fn: Callable[[Frame, tuple[int, int, int, int]], str | None] | None = None,
        correction_map: CollectibleOcrCorrectionMap | None = None,
        normalizer: CollectibleOcrNormalizer | None = None,
        require_double_read: bool = True,
    ) -> None:
        self._runtime = runtime
        self._recognize_fn = recognize_fn
        self._custom_corrections = correction_map
        self._normalizer = normalizer if normalizer is not None else _DEFAULT_NORMALIZER
        self._require_double_read = bool(require_double_read)
        self._gate = threading.Lock()
        self._entries: list[CollectibleEntry] = []
        self._unique_names: set[str] = set()
        self._slot_states: dict[int, _SlotState] = {}
        self._in_flight: list[Future[None]] = []
        self._had_both_slots_visible = False
        self._last_recognized_name = ""
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="maapetit-collectible-ocr")

    @property
    def total_count(self) -> int:
        with self._gate:
            return sum(e.qty for e in self._entries)

    @property
    def entry_count(self) -> int:
        with self._gate:
            return len(self._entries)

    @property
    def unique_count(self) -> int:
        with self._gate:
            return len(self._unique_names)

    @property
    def last_recognized_name(self) -> str:
        with self._gate:
            return self._last_recognized_name

    @property
    def entries(self) -> tuple[CollectibleEntry, ...]:
        with self._gate:
            return tuple(self._entries)

    def reset(self) -> None:
        with self._gate:
            self._entries.clear()
            self._unique_names.clear()
            for state in self._slot_states.values():
                state.reset()
            self._had_both_slots_visible = False
            self._last_recognized_name = ""

    def wait_pending(self, timeout: float | None = 5.0) -> None:
        with self._gate:
            snapshot = list(self._in_flight)
        for fut in snapshot:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def close(self) -> None:
        with self._gate:
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _get_or_create_slot_locked(self, slot_index: int) -> _SlotState:
        state = self._slot_states.get(slot_index)
        if state is None:
            state = _SlotState()
            self._slot_states[slot_index] = state
        return state

    def _handle_slot_promotion(
        self,
        slots: Sequence[CollectiblePopupSlotResult],
        now_ms: int,
    ) -> None:
        has0 = False
        has1 = False
        for slot in slots:
            if slot.slot_index == 0:
                has0 = slot.has_popup
            elif slot.slot_index == 1:
                has1 = slot.has_popup

        with self._gate:
            if not has0 and not has1:
                self._had_both_slots_visible = False
                return
            if has0 and has1:
                self._had_both_slots_visible = True
                return
            if self._had_both_slots_visible and has0 and not has1:
                slot0 = self._get_or_create_slot_locked(0)
                slot1 = self._get_or_create_slot_locked(1)

                slot0.is_counted = slot1.is_counted
                slot0.counted_name = slot1.counted_name
                slot0.candidate = slot1.candidate
                slot0.last_read = None
                slot0.last_text_x = None
                slot0.last_text_y = None
                slot0.absence_observed = False
                slot0.last_seen = now_ms
                slot0.appearance += 1

                slot1.reset()
                self._had_both_slots_visible = False

    def observe_non_blocking(
        self,
        frame: Frame | None,
        popup: CollectiblePopupResult,
        now_ms: int,
        *,
        source: str = "other",
        vertical_scale: float = 1.0,
        on_collected: Callable[[CollectibleEntry], None] | None = None,
    ) -> None:
        if frame is None or frame.ndim != 3 or frame.size == 0:
            return
        if popup.slots:
            self._handle_slot_promotion(popup.slots, now_ms)
            for slot in popup.slots:
                self._observe_slot_non_blocking(
                    frame,
                    slot,
                    now_ms,
                    source=source,
                    vertical_scale=vertical_scale,
                    on_collected=on_collected,
                )
            return

        single = CollectiblePopupSlotResult(
            slot_index=0,
            has_popup=popup.has_popup,
            dark_ratio=popup.dark_ratio,
            bright_text_pixels=popup.bright_text_pixels,
            text_rect=popup.text_rect,
        )
        self._observe_slot_non_blocking(
            frame,
            single,
            now_ms,
            source=source,
            vertical_scale=vertical_scale,
            on_collected=on_collected,
        )

    def _observe_slot_non_blocking(
        self,
        frame: Frame,
        slot: CollectiblePopupSlotResult,
        now_ms: int,
        *,
        source: str,
        vertical_scale: float,
        on_collected: Callable[[CollectibleEntry], None] | None,
    ) -> None:
        height, width = int(frame.shape[0]), int(frame.shape[1])
        tx, ty, tw, th = slot.text_rect

        with self._gate:
            if self._closed:
                return
            state = self._get_or_create_slot_locked(slot.slot_index)

            if not slot.has_popup:
                state.absence_observed = True
                state.last_text_x = None
                state.last_text_y = None
                return

            if state.last_seen is None or (
                state.absence_observed and (now_ms - state.last_seen) > self.POPUP_GAP_MS
            ):
                state.appearance += 1
                state.is_counted = False
                state.counted_name = None
                state.last_read = None
                state.candidate = None
                state.last_text_x = None
                state.last_text_y = None

            state.last_seen = now_ms
            state.absence_observed = False

            is_moving = (
                (state.last_text_x is not None and abs(tx - state.last_text_x) > self.MAX_SETTLED_DELTA_X)
                or (state.last_text_y is not None and abs(ty - state.last_text_y) > self.MAX_SETTLED_DELTA_Y)
            )
            state.last_text_x = tx
            state.last_text_y = ty

            slot_left = CollectiblePopupDetector.slot_pixel_rect(
                slot.slot_index,
                width,
                height,
                vertical_scale=vertical_scale,
            )[0]
            if (
                state.is_counted
                or is_moving
                or state.recognizing
                or (state.last_read is not None and (now_ms - state.last_read) < self.RECOGNITION_INTERVAL_MS)
                or tw <= 0
                or th <= 0
                or tx <= slot_left
            ):
                return

            # Copy only the minimal frame region needed for OCR to avoid mutating or retaining full frames.
            frame_copy = frame.copy()
            state.last_read = now_ms
            state.recognizing = True
            appearance = state.appearance

        fut_holder: list[Future[None]] = []

        def _worker() -> None:
            try:
                raw: str | None = None
                if self._recognize_fn is not None:
                    raw = self._recognize_fn(frame_copy, (tx, ty, tw, th))
                elif self._runtime is not None:
                    raw = _default_runtime_ocr_text(self._runtime, frame_copy, (tx, ty, tw, th))
                if not raw:
                    return

                if self._custom_corrections is not None:
                    name, qty = self._custom_corrections.normalize_with_qty(raw)
                else:
                    name, qty = self._normalizer.normalize_with_qty(raw)

                if not name or not _HAS_LETTER_RE.search(name):
                    return

                confirmed: CollectibleEntry | None = None
                with self._gate:
                    if self._closed or appearance != state.appearance or state.is_counted:
                        return
                    if self._require_double_read and state.candidate != name:
                        state.candidate = name
                        return
                    state.is_counted = True
                    state.counted_name = name
                    confirmed = CollectibleEntry(
                        name=name,
                        qty=qty,
                        observed_at_ms=now_ms,
                        source=source,
                    )
                    self._entries.append(confirmed)
                    self._unique_names.add(name)
                    self._last_recognized_name = name

                if confirmed is not None and on_collected is not None:
                    on_collected(confirmed)
            except Exception:
                pass
            finally:
                with self._gate:
                    state.recognizing = False
                    if fut_holder:
                        try:
                            self._in_flight.remove(fut_holder[0])
                        except ValueError:
                            pass

        try:
            fut = self._executor.submit(_worker)
            fut_holder.append(fut)
            with self._gate:
                self._in_flight.append(fut)
        except RuntimeError:
            with self._gate:
                state.recognizing = False


class AsyncPickupNameRecognizer:
    """Single-slot non-blocking interact-row item name recognizer (Source A).

    Mirrors BetterPetitPlanet's `ItemNameRecognitionService.cs`: uses an atomic
    busy gate so slow OCR calls never pile up or degrade `AssistPickup` latency.
    """

    # Default interact pill ROI in 1280x720 normalized coordinates.
    INTERACT_PILL_ROI = (870, 340, 230, 190)

    def __init__(
        self,
        *,
        runtime: _OcrRuntime | None = None,
        recognize_fn: Callable[[Frame, tuple[int, int, int, int]], str | None] | None = None,
        correction_map: CollectibleOcrCorrectionMap | None = None,
        normalizer: CollectibleOcrNormalizer | None = None,
    ) -> None:
        self._runtime = runtime
        self._recognize_fn = recognize_fn
        self._custom_corrections = correction_map
        self._normalizer = normalizer if normalizer is not None else _DEFAULT_NORMALIZER
        self._busy_lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="maapetit-pickup-name")
        self._last_future: Future[None] | None = None

    @staticmethod
    def extract_item_from_interact_label(label: str | None) -> str:
        text = "".join(str(label or "").split())
        if not text or text in _GENERIC_ACTION_LABELS:
            return ""
        stripped = _ACTION_PREFIX_RE.sub("", text).strip()
        stripped = _STRIP_PUNCT_RE.sub("", stripped)
        if not stripped or stripped in _GENERIC_ACTION_LABELS:
            return ""
        return stripped

    def _normalize(self, raw: str | None) -> tuple[str, int]:
        extracted = self.extract_item_from_interact_label(raw)
        if not extracted:
            return ("", 1)
        if self._custom_corrections is not None:
            return self._custom_corrections.normalize_with_qty(extracted)
        return self._normalizer.normalize_with_qty(extracted)

    def try_record_hit(
        self,
        frame: Frame | None,
        *,
        hit_kind: str,
        hit_label: str,
        on_recognized: Callable[[str, int], None],
    ) -> bool:
        """Record an interact-row pickup hit without blocking the caller."""
        # Fast path: OCR hit already carries the label text.
        if hit_kind == "ocr":
            name, qty = self._normalize(hit_label)
            if name and _HAS_LETTER_RE.search(name):
                try:
                    on_recognized(name, qty)
                except Exception:
                    pass
                return True
            return False

        # Template hit (`拾取`): asynchronously crop & OCR interact area on a single slot.
        if frame is None or frame.ndim != 3 or frame.size == 0:
            return False
        with self._busy_lock:
            if self._closed or self._busy:
                return False
            self._busy = True

        frame_copy = frame.copy()
        rx, ry, rw, rh = self.INTERACT_PILL_ROI
        h, w = int(frame_copy.shape[0]), int(frame_copy.shape[1])
        roi = (
            min(rx, max(0, w - 1)),
            min(ry, max(0, h - 1)),
            min(rw, max(1, w - rx)),
            min(rh, max(1, h - ry)),
        )

        def _worker() -> None:
            try:
                raw: str | None = None
                if self._recognize_fn is not None:
                    raw = self._recognize_fn(frame_copy, roi)
                elif self._runtime is not None:
                    raw = _default_runtime_ocr_text(self._runtime, frame_copy, roi)
                name, qty = self._normalize(raw)
                if name and _HAS_LETTER_RE.search(name):
                    on_recognized(name, qty)
            except Exception:
                pass
            finally:
                with self._busy_lock:
                    self._busy = False

        try:
            self._last_future = self._executor.submit(_worker)
            return True
        except RuntimeError:
            with self._busy_lock:
                self._busy = False
            return False

    def wait_pending(self, timeout: float | None = 5.0) -> None:
        fut = self._last_future
        if fut is not None:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def close(self) -> None:
        with self._busy_lock:
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
