"""Focused offline unit tests for pickup & collectible item name OCR tracking and ledger."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from maapetit.agent.collectible_tracker import (
    AsyncPickupNameRecognizer,
    CollectibleEntry,
    CollectibleOcrCorrectionMap,
    CollectibleOcrNormalizer,
    CollectibleOcrTracker,
    CollectiblePopupDetector,
    CollectiblePopupResult,
    CollectiblePopupSlotResult,
    parse_item_name_and_qty,
)
from maapetit.agent.pickup_stats import (
    PickupStatsRecorder,
    clear_pickup_stats,
    read_pickup_stats,
    record_pickup_item,
    stats_path,
)

_TZ8 = timezone(timedelta(hours=8))


def _make_popup_frame(
    slots: tuple[int, ...] = (0,),
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Create a synthetic 1280x720 BGR frame with realistic dark toast + bright text strokes."""
    frame = np.full((height, width, 3), 210, dtype=np.uint8)
    for slot_idx in slots:
        rx, ry, rw, rh = CollectiblePopupDetector.slot_pixel_rect(slot_idx, width, height)
        # Draw dark semi-opaque toast background across the slot ROI.
        frame[ry : ry + rh, rx : rx + rw] = (42, 46, 52)
        # Draw white text-like horizontal & vertical strokes inside the expected text band.
        band_y = ry + int(round((CollectiblePopupDetector.TEXT_BAND_TOP + 6) / 75.0 * rh))
        band_h = max(14, int(round(22 / 75.0 * rh)))
        x0 = rx + int(round(40 / 336.0 * rw))
        x1 = rx + int(round(190 / 336.0 * rw))
        # Draw several crisp white bars simulating Chinese glyphs (fill ~ 0.40).
        for cx in range(x0, x1, 10):
            cv2.rectangle(frame, (cx, band_y), (min(x1, cx + 4), band_y + band_h), (248, 248, 248), -1)
        cv2.line(frame, (x0, band_y + band_h // 2), (x1, band_y + band_h // 2), (250, 250, 250), 2)
    return frame


def test_parse_item_name_and_qty_variants() -> None:
    assert parse_item_name_and_qty("步甲虫 x2") == ("步甲虫", 2)
    assert parse_item_name_and_qty("木头×3") == ("木头", 3)
    assert parse_item_name_and_qty("星光矿石 *4") == ("星光矿石", 4)
    assert parse_item_name_and_qty("  野果＊12 ") == ("野果", 12)
    assert parse_item_name_and_qty("·野花·") == ("野花", 1)
    assert parse_item_name_and_qty("   ") == ("", 1)


def test_correction_map_external_json_and_missing_file_fallback(tmp_path: Path) -> None:
    asset_json = tmp_path / "pickup_ocr_corrections.json"
    asset_json.write_text(
        json.dumps(
            {
                "charReplacements": {"朩": "木"},
                "exactReplacements": {"步印虫": "步甲虫"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    user_json = tmp_path / "user_override.json"
    user_json.write_text(
        json.dumps(
            {
                "charReplacements": {},
                "exactReplacements": {"石子儿": "鹅卵石"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loaded = CollectibleOcrCorrectionMap.load_from_files(
        [asset_json, tmp_path / "does_not_exist.json", user_json],
        known_names=("星光原木", "步甲虫"),
    )
    assert loaded.normalize("朩头") == "木头"
    assert loaded.normalize_with_qty("步印虫 ×2") == ("步甲虫", 2)
    assert loaded.normalize("石子儿") == "鹅卵石"
    # Single-char fuzzy match against encyclopedia lexicon for len >= 3.
    assert loaded.normalize("星光原术") == "星光原木"

    # Missing/corrupted file degrades gracefully without raising.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    fallback = CollectibleOcrCorrectionMap.load_from_files([tmp_path / "missing.json", bad_json])
    assert fallback.normalize_with_qty("野果 x3") == ("野果", 3)


def test_normalizer_hot_reloads_when_override_changes(tmp_path: Path) -> None:
    asset_json = tmp_path / "asset.json"
    user_json = tmp_path / "user.json"
    prices_json = tmp_path / "prices.json"
    asset_json.write_text(
        json.dumps({"charReplacements": {"朩": "木"}, "exactReplacements": {}}, ensure_ascii=False),
        encoding="utf-8",
    )
    prices_json.write_text(json.dumps({"items": []}, ensure_ascii=False), encoding="utf-8")

    normalizer = CollectibleOcrNormalizer(
        asset_path=asset_json,
        user_path=user_json,
        material_prices_path=prices_json,
    )
    assert normalizer.normalize("步印虫") == "步印虫"

    user_json.write_text(
        json.dumps({"charReplacements": {}, "exactReplacements": {"步印虫": "步甲虫"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert normalizer.normalize("步印虫") == "步甲虫"


def test_popup_detector_single_and_stacked_two_rows() -> None:
    empty_frame = np.full((720, 1280, 3), 220, dtype=np.uint8)
    empty_res = CollectiblePopupDetector.detect(empty_frame)
    assert not empty_res.has_popup

    single_frame = _make_popup_frame(slots=(0,))
    single_res = CollectiblePopupDetector.detect(single_frame)
    assert single_res.has_popup
    assert len(single_res.slots) == 2
    assert single_res.slots[0].has_popup is True
    assert single_res.slots[1].has_popup is False
    assert single_res.slots[0].text_rect[2] > 0

    stacked_frame = _make_popup_frame(slots=(0, 1))
    stacked_res = CollectiblePopupDetector.detect(stacked_frame)
    assert stacked_res.has_popup
    assert stacked_res.slots[0].has_popup is True
    assert stacked_res.slots[1].has_popup is True


def test_tracker_double_read_confirmation_and_single_count() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Use a slot text_rect strictly to the right of slot_left (~19px).
    slot0 = CollectiblePopupSlotResult(0, True, 0.72, 600, (60, 400, 120, 24))
    slot1 = CollectiblePopupSlotResult(1, False, 0.10, 0, (0, 0, 0, 0))
    popup = CollectiblePopupResult(True, 0.72, 600, slot0.text_rect, (slot0, slot1))

    collected: list[CollectibleEntry] = []
    tracker = CollectibleOcrTracker(
        recognize_fn=lambda _f, _r: "木头 x2",
        correction_map=CollectibleOcrCorrectionMap(),
        require_double_read=True,
    )
    try:
        # First observation records candidate only (not yet confirmed).
        tracker.observe_non_blocking(frame, popup, 1000, source="pickup", on_collected=collected.append)
        tracker.wait_pending()
        assert tracker.entry_count == 0

        # Second observation after RECOGNITION_INTERVAL_MS confirms the item.
        tracker.observe_non_blocking(frame, popup, 1200, source="pickup", on_collected=collected.append)
        tracker.wait_pending()
        assert tracker.entry_count == 1
        assert tracker.total_count == 2
        assert collected[0].name == "木头"
        assert collected[0].qty == 2
        assert collected[0].source == "pickup"

        # Third observation while the same popup stays visible must NOT double-count.
        tracker.observe_non_blocking(frame, popup, 1450, source="pickup", on_collected=collected.append)
        tracker.wait_pending()
        assert tracker.entry_count == 1
    finally:
        tracker.close()


def test_tracker_stacked_two_rows_and_slot1_to_slot0_promotion_handover() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rect0 = (60, 400, 120, 24)
    rect1 = (60, 452, 120, 24)
    both = CollectiblePopupResult(
        True,
        0.75,
        1200,
        rect0,
        (
            CollectiblePopupSlotResult(0, True, 0.75, 600, rect0),
            CollectiblePopupSlotResult(1, True, 0.75, 600, rect1),
        ),
    )
    promoted_only_slot0 = CollectiblePopupResult(
        True,
        0.75,
        600,
        rect0,
        (
            CollectiblePopupSlotResult(0, True, 0.75, 600, rect0),
            CollectiblePopupSlotResult(1, False, 0.10, 0, (0, 0, 0, 0)),
        ),
    )

    def _ocr(_f: np.ndarray, rect: tuple[int, int, int, int]) -> str:
        # While both slots are visible, slot0 is "野果" and slot1 is "鹅卵石".
        return "野果" if rect[1] < 430 else "鹅卵石"

    collected: list[CollectibleEntry] = []
    tracker = CollectibleOcrTracker(
        recognize_fn=_ocr,
        correction_map=CollectibleOcrCorrectionMap(),
        require_double_read=False,
    )
    try:
        tracker.observe_non_blocking(frame, both, 1000, source="pickup", on_collected=collected.append)
        tracker.wait_pending()
        assert sorted(e.name for e in collected) == ["野果", "鹅卵石"]
        assert tracker.entry_count == 2

        # Slot 0 disappears and Slot 1 ("鹅卵石") shifts up into Slot 0.
        # Because Slot 1 was already counted, promotion handover prevents recounting it in Slot 0.
        tracker.observe_non_blocking(
            frame,
            promoted_only_slot0,
            1250,
            source="pickup",
            on_collected=collected.append,
        )
        tracker.wait_pending()
        assert tracker.entry_count == 2
    finally:
        tracker.close()


def test_tracker_genuine_reacquisition_after_gap() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rect0 = (60, 400, 120, 24)
    visible = CollectiblePopupResult(
        True,
        0.75,
        600,
        rect0,
        (
            CollectiblePopupSlotResult(0, True, 0.75, 600, rect0),
            CollectiblePopupSlotResult(1, False, 0.1, 0, (0, 0, 0, 0)),
        ),
    )
    absent = CollectiblePopupResult(
        False,
        0.1,
        0,
        (0, 0, 0, 0),
        (
            CollectiblePopupSlotResult(0, False, 0.1, 0, (0, 0, 0, 0)),
            CollectiblePopupSlotResult(1, False, 0.1, 0, (0, 0, 0, 0)),
        ),
    )

    tracker = CollectibleOcrTracker(
        recognize_fn=lambda _f, _r: "贝壳",
        correction_map=CollectibleOcrCorrectionMap(),
        require_double_read=False,
    )
    try:
        tracker.observe_non_blocking(frame, visible, 1000, source="pickup")
        tracker.wait_pending()
        assert tracker.entry_count == 1

        # Popup disappears, then reappears after POPUP_GAP_MS -> counted as a new acquisition.
        tracker.observe_non_blocking(frame, absent, 1050, source="pickup")
        tracker.observe_non_blocking(frame, visible, 1300, source="pickup")
        tracker.wait_pending()
        assert tracker.entry_count == 2
        assert tracker.total_count == 2
    finally:
        tracker.close()


def test_async_pickup_name_recognizer_fast_path_and_template_async_path() -> None:
    recorded: list[tuple[str, int]] = []
    cmap = CollectibleOcrCorrectionMap(
        char_replacements={"朩": "木"},
        exact_replacements={"步印虫": "步甲虫"},
    )
    recognizer = AsyncPickupNameRecognizer(
        recognize_fn=lambda _f, _r: "拾取 步印虫 x2",
        correction_map=cmap,
    )
    try:
        # Fast path: OCR hit with prefix & typo correction.
        ok = recognizer.try_record_hit(
            None,
            hit_kind="ocr",
            hit_label="采摘 朩头",
            on_recognized=lambda name, qty: recorded.append((name, qty)),
        )
        assert ok is True
        assert recorded == [("木头", 1)]

        # Generic action label alone should be ignored.
        ignored = recognizer.try_record_hit(
            None,
            hit_kind="ocr",
            hit_label="拾取",
            on_recognized=lambda name, qty: recorded.append((name, qty)),
        )
        assert ignored is False
        assert len(recorded) == 1

        # Template hit runs asynchronously without blocking.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        submitted = recognizer.try_record_hit(
            frame,
            hit_kind="template",
            hit_label="拾取",
            on_recognized=lambda name, qty: recorded.append((name, qty)),
        )
        assert submitted is True
        recognizer.wait_pending()
        assert recorded == [("木头", 1), ("步甲虫", 2)]
    finally:
        recognizer.close()


def test_pickup_stats_0600_cross_day_multi_account_and_clear(tmp_path: Path) -> None:
    # 05:55 belongs to previous game day (2026-04-19); 06:05 belongs to 2026-04-20.
    before_reset = datetime(2026, 4, 20, 5, 55, 0, tzinfo=_TZ8)
    after_reset = datetime(2026, 4, 20, 6, 5, 0, tzinfo=_TZ8)

    record_pickup_item(
        "木头",
        qty=2,
        source="pickup",
        root=tmp_path,
        account_key="CN:10001",
        now=before_reset,
    )
    record_pickup_item(
        "步甲虫",
        qty=1,
        source="bug",
        root=tmp_path,
        account_key="CN:10001",
        now=after_reset,
    )
    record_pickup_item(
        "野果",
        qty=3,
        source="catch",
        root=tmp_path,
        account_key="default",
        now=after_reset,
    )

    acc_ledger = read_pickup_stats(root=tmp_path, account_key="CN:10001")
    assert acc_ledger["account_key"] == "CN:10001"
    assert acc_ledger["totals"]["active_days"] == 2
    assert acc_ledger["totals"]["total_items"] == 3
    assert acc_ledger["totals"]["unique_items"] == 2
    assert acc_ledger["totals"]["by_source"]["pickup"] == 2
    assert acc_ledger["totals"]["by_source"]["bug"] == 1
    assert set(acc_ledger["days"].keys()) == {"2026-04-19", "2026-04-20"}

    # Verify account isolation: default account is completely separate.
    default_ledger = read_pickup_stats(root=tmp_path, account_key="default")
    assert default_ledger["totals"]["total_items"] == 3
    assert list(default_ledger["totals"]["items"].keys()) == ["野果"]
    assert stats_path(tmp_path, "CN:10001").is_file()
    assert stats_path(tmp_path, "default").is_file()

    # Recorder helper binds account key and writes cleanly.
    recorder = PickupStatsRecorder(root=tmp_path, account_key="CN:10001")
    recorder.record("木头", qty=1, source="pickup", now=after_reset)
    updated = read_pickup_stats(root=tmp_path, account_key="CN:10001")
    assert updated["totals"]["items"]["木头"]["count"] == 3

    # Clearing CN:10001 does not touch default.
    cleared = clear_pickup_stats(root=tmp_path, account_key="CN:10001")
    assert cleared["totals"]["total_items"] == 0
    assert cleared["days"] == {}
    assert read_pickup_stats(root=tmp_path, account_key="default")["totals"]["total_items"] == 3
