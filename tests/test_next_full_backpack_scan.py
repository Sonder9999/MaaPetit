"""Core unit tests for full 6-tab backpack scan, phase detection, scrollbar tracking,
5-tier quality / creature star rating, and external icon dataset zero-click matching."""

from __future__ import annotations

import json
from pathlib import Path

from typing import Any, cast

import cv2
import numpy as np
import pytest

from maapetit.agent.img_types import Frame
from maapetit.agent.next.l1.runtime_adapter import RuntimeOps
from maapetit.agent.next.l2 import (
    BAG_TABS,
    STAR_NONE,
    STAR_ONE,
    STAR_THREE,
    STAR_THREE_SHINY,
    STAR_TWO,
    BagVision,
    ItemMatcher,
    LivingItems,
    classify_quality,
    detect_row_phase,
    extract_icon_feature,
    load_external_tab_templates,
    match_external_icon,
    read_scrollbar,
    read_star_rating,
)
from maapetit.agent.next.l2 import backpack, item_pictures
from maapetit.agent.next.l3 import BagMacros
from maapetit.agent.next.l4 import bag_scan, scan_report
from maapetit.agent.next.l4.bag_scan import BagPlan, bag_scan_task
from tests.test_next_bag import ITEMS, SESSION, Bag, Reader, draw_cell, icon, name


def _build_external_dataset(root: Path, entries: list[tuple[str, int, int, list[int], bool, Frame]]) -> Path:
    ds_dir = root / "recognition_dataset"
    comp_dir = ds_dir / "composites_128"
    mask_dir = ds_dir / "occlusion_masks"
    comp_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    yy, xx = np.mgrid[:128, :128] - 64
    rad2 = xx * xx + yy * yy
    core = ((rad2 <= 54 * 54) & ~((xx > 10) & (yy > 20))).astype(np.uint8) * 255
    ring = ((rad2 <= 58 * 58) & (rad2 >= 48 * 48) & ~((xx > 10) & (yy > 10))).astype(np.uint8) * 255
    cv2.imencode(".png", core)[1].tofile(mask_dir / "mask_core_safe_128.png")
    cv2.imencode(".png", ring)[1].tofile(mask_dir / "mask_quality_ring_128.png")

    templates = []
    for idx, (label, quality_zero_based, _seed, bag_types, ambiguous, cell_img) in enumerate(entries):
        rel = f"composites_128/tpl_{idx}.png"
        inner = cell_img[3:61, 3:61]
        big = cv2.resize(inner, (128, 128), interpolation=cv2.INTER_LINEAR)
        cv2.imencode(".png", big)[1].tofile(ds_dir / rel)
        names = [label, f"{label}变体"] if ambiguous else [label]
        templates.append({
            "quality": quality_zero_based,
            "primary_zh": label,
            "item_names_zh": names,
            "bag_types": bag_types,
            "categories": [],
            "is_ambiguous_multi_item": ambiguous,
            "composite_rel": rel,
        })

    manifest = {
        "total_templates": len(templates),
        "masks": {
            "core_safe": "occlusion_masks/mask_core_safe_128.png",
            "quality_ring": "occlusion_masks/mask_quality_ring_128.png",
        },
        "templates": templates,
    }
    (ds_dir / "dataset_index.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return root


def _draw_creature_slot(seed: int, stars: int, shiny: bool = False) -> Frame:
    slot = draw_cell(seed, count=1).copy()
    h, w = slot.shape[:2]
    for i in range(stars):
        cx = round(w * (0.16 + i * 0.16))
        cy = round(h * 0.82)
        cv2.circle(slot, (cx, cy), round(h * 0.065), (20, 215, 250), -1)
    if shiny:
        cv2.rectangle(slot, (round(w * 0.72), round(h * 0.08)), (round(w * 0.92), round(h * 0.28)), (240, 245, 70), -1)
    return slot


def test_bag_plan_supports_all_six_tabs_and_preserves_legacy_order():
    keys = [tab.key for tab in BAG_TABS]
    assert set(keys) == {"furniture", "clothing", "consumables", "planting", "creatures", "other"}
    plan = BagPlan.parse({"session": SESSION, "tabs": list(reversed(keys))})
    assert [tab.key for tab in plan.tabs] == keys
    by_key = {tab.key: tab for tab in BAG_TABS}
    assert by_key["creatures"].stacks is False and by_key["creatures"].has_stars is True
    assert by_key["clothing"].stacks is False and by_key["furniture"].stacks is True
    assert by_key["consumables"].stacks is True and by_key["planting"].stacks is True and by_key["other"].stacks is True


@pytest.mark.parametrize("view", [(1920, 1080), (1920, 1200)])
def test_detect_row_phase_tracks_curved_grid_across_aspect_ratios(view):
    game = Bag({"家具": [(seed, 1) for seed in range(60)]}, page="bag", view=view)
    game.tab = "家具"
    game.y = 24.0
    picture = cv2.resize(game.capture(), game.size, interpolation=cv2.INTER_AREA)
    rows = detect_row_phase(picture)
    assert len(rows) >= 7
    for y in rows:
        nearest = round((y + game.y - 101) / backpack.ROW_PITCH)
        assert abs(101 + nearest * backpack.ROW_PITCH - game.y - y) <= 3.0


def test_read_scrollbar_detects_thumb_positions_and_arrow_fallback():
    base = np.full((720, 1280, 3), backpack.PANEL, np.uint8)
    # No thumb, no arrows -> at_top and at_bottom both True
    state_empty = read_scrollbar(base)
    assert not state_empty.has_scrollbar and state_empty.at_top and state_empty.at_bottom

    # Bottom arrow only -> at_top=True, at_bottom=False
    with_down = base.copy()
    with_down[700:708, 919:928] = (120, 146, 158)
    state_top_arrow = read_scrollbar(with_down)
    assert not state_top_arrow.has_scrollbar and state_top_arrow.at_top and not state_top_arrow.at_bottom

    # Visible thumb near middle of gutter
    with_thumb = base.copy()
    with_thumb[260:380, 1187:1191] = (140, 155, 165)
    state_mid = read_scrollbar(with_thumb)
    assert state_mid.has_scrollbar and not state_mid.at_top and not state_mid.at_bottom
    assert state_mid.thumb_center is not None and 0.3 <= state_mid.thumb_center <= 0.65

    # Visible thumb at bottom of gutter
    with_bottom = base.copy()
    with_bottom[540:622, 1187:1191] = (140, 155, 165)
    state_bot = read_scrollbar(with_bottom)
    assert state_bot.has_scrollbar and state_bot.at_bottom and not state_bot.at_top


def test_classify_quality_recognizes_all_five_tiers():
    yy, xx = np.mgrid[:72, :72] - 36
    ring_mask = (xx * xx + yy * yy <= 34 * 34) & (xx * xx + yy * yy >= 28 * 28)
    # Tiers 1..4 via reference RGB values (stored in BGR)
    expected_bgr = {
        1: (198, 202, 203),
        2: (186, 180, 131),
        3: (165, 132, 159),
        4: (60, 166, 211),
    }
    for tier, bgr in expected_bgr.items():
        img = np.zeros((72, 72, 3), np.uint8)
        img[ring_mask] = bgr
        assert classify_quality(img, ring_mask) == tier

    # Tier 5 (Prismatic): multi-hue vivid ring
    prism = np.zeros((72, 72, 3), np.uint8)
    angles = (np.degrees(np.arctan2(yy, xx)) + 180.0) / 2.0
    hsv = np.zeros((72, 72, 3), np.uint8)
    hsv[:, :, 0] = np.clip(angles, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 200
    hsv[:, :, 2] = 230
    prism_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    prism[ring_mask] = prism_bgr[ring_mask]
    assert classify_quality(prism, ring_mask) == item_pictures.SHIMMER


def test_read_star_rating_detects_none_to_three_shiny():
    assert read_star_rating(_draw_creature_slot(1, 0)) == STAR_NONE
    assert read_star_rating(_draw_creature_slot(1, 1)) == STAR_ONE
    assert read_star_rating(_draw_creature_slot(1, 2)) == STAR_TWO
    assert read_star_rating(_draw_creature_slot(1, 3)) == STAR_THREE
    assert read_star_rating(_draw_creature_slot(1, 3, shiny=True)) == STAR_THREE_SHINY


def test_external_dataset_zero_click_match_and_guards(tmp_path):
    cell_a = draw_cell(11, count=1)
    cell_b = draw_cell(12, count=1)
    cell_seed = draw_cell(13, count=1)
    cell_amb = draw_cell(14, count=1)
    assets = _build_external_dataset(
        tmp_path,
        [
            ("清甜苹果", 11 % 5, 11, [18], False, cell_a),
            ("星光药水", 12 % 5, 12, [18], False, cell_b),
            ("甜瓜种子", 13 % 5, 13, [27], False, cell_seed),
            ("通用道具", 14 % 5, 14, [18], True, cell_amb),
        ],
    )
    ds_cons = load_external_tab_templates("consumables", assets)
    assert len(ds_cons.names) == 3
    m_a = match_external_icon(cell_a, ds_cons)
    assert m_a is not None and m_a.sure and m_a.name == "清甜苹果" and m_a.score > 0.90

    # Planting seed packet must require detail card verification (sure=False)
    ds_plant = load_external_tab_templates("planting", assets)
    m_seed = match_external_icon(cell_seed, ds_plant)
    assert m_seed is not None and m_seed.name == "甜瓜种子" and not m_seed.sure

    # Graceful empty fallback when external assets directory does not exist
    missing = load_external_tab_templates("consumables", tmp_path / "does_not_exist")
    assert missing.empty
    assert match_external_icon(cell_a, missing) is None


def test_icon_feature_self_similarity_and_cross_discrimination():
    f1 = extract_icon_feature(draw_cell(21))
    f2 = extract_icon_feature(draw_cell(22))
    assert f1.score(f1) > 0.99
    assert f1.score(f2) < 0.85


def test_badge_parser_supports_99_plus_and_three_digit_stacks():
    cell = draw_cell(3, count=35)
    assert BagVision._parse_badge("99+") == 99
    assert BagVision._parse_badge("128") == 128
    assert BagVision._parse_badge("999") == 999
    assert BagVision._parse_badge("1") is None
    assert BagVision(cast(Any, Reader(("99+", 0.98), ("99+", 0.98)))).count(cell) == 99


def test_full_scan_creatures_and_planting_with_external_dataset_and_card_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(bag_scan, "report_path", lambda: tmp_path / "bag-scan.json")
    monkeypatch.setattr(bag_scan, "pictures_path", lambda tab: tmp_path / "pictures" / f"{tab}.npz")
    monkeypatch.setattr(bag_scan, "opened_path", lambda tab: tmp_path / "opened" / f"{tab}.npz")
    monkeypatch.setattr(scan_report, "write_message", lambda *_: None)
    monkeypatch.setattr(bag_scan, "certain_account_key", lambda: "CN:500000001")

    fish_known = draw_cell(31, count=1)
    fish_other = draw_cell(32, count=1)
    assets = _build_external_dataset(
        tmp_path / "assets",
        [
            ("星斑鲫鱼", 31 % 5, 31, [7], False, fish_known),
            ("月影鲈鱼", 32 % 5, 32, [7], False, fish_other),
        ],
    )
    ds_creatures = load_external_tab_templates("creatures", assets)
    game = Bag({"生物": [(31, 1), (33, 1)], "种植及材料": [(34, 5)]})
    game.card_says = lambda seed: ({33: ("神秘河虾", "生物"), 34: ("松木原木", "材料")}.get(seed, (name(seed), "其他")))

    macros = BagMacros(BagVision(RuntimeOps(game)), ITEMS, {"creatures": ds_creatures})
    ok = bag_scan_task(macros, {"session": SESSION, "tabs": ["creatures", "planting"]})
    assert ok is True
    report = json.loads((tmp_path / "bag-scan.json").read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"

    # Creatures: seed 31 matched zero-click via external dataset; seed 33 fell back to card OCR
    creatures = report["results"]["creatures"]
    assert creatures["cells"] == 2 and creatures["unknown"] == 0
    assert [it["name"] for it in creatures["items"]] == ["星斑鲫鱼", "神秘河虾"]
    assert all("quality" in it and "star" in it for it in creatures["items"])
    assert game.opened == [name(34), name(33)]

    # Planting: seed 34 fell back to card OCR and kept quality metadata
    planting = report["results"]["planting"]
    assert planting["cells"] == 1 and planting["unknown"] == 0
    assert planting["items"][0]["name"] == "松木原木"
    assert planting["items"][0]["quality"] == (34 % 5 + 1)
    assert "star" not in planting["items"][0]
