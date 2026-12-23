"""L2 pictures of 家具 and 服饰: cut out of the collection album and kept on this computer.

The backpack shows no names, so its items are told by their pictures (``item_matching``). Every
item has its icon in the program (``cooking_resources.living_items``). The album scan, which reads
every name anyway, also keeps the picture above each collected item's name (``save_pictures``): the
game's own, cut out here. They stay in ``cache/album-pictures`` and are never sent anywhere.

A picture is kept without its background, on the 64x64 grid of a backpack cell, so it can be laid
on the disc colour of the cell it is compared with (``ItemPicture.on``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import cv2
import numpy as np
from numpy.typing import NDArray

from maapetit.agent.img_types import Frame
from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

Mask = NDArray[np.bool_]

CELL = 64  # one backpack cell, its disc's centre in the middle
FORMAT = 1  # of the kept files; files of another format are not used

# The disc behind an item, by quality 1 to 5 (white, blue, purple, gold, shimmering), BGR. The
# last one runs through pale colours all the time: its value here only stands for them, the real
# colour is always taken from the picture (``shimmer``).
DISC_COLOURS = np.array(((196, 202, 203), (186, 184, 137), (162, 128, 155), (66, 167, 205), (225, 190, 194)), np.float32)
QUALITIES = range(1, len(DISC_COLOURS) + 1)
SHIMMER = 5
DISC_DELTA = 12  # the four still colours were never further off than 3; the fifth is 20 or more away

# An item in the album: ``ALBUM_ABOVE`` px above the middle of its name and 20 below, 180 wide.
ALBUM_ABOVE, ALBUM_BELOW, ALBUM_HALF = 140, 20, 90
ALBUM_SCALE, ALBUM_CENTRE_Y = 0.45, 47.0  # onto the cell
ALBUM_BADGE = (slice(8, 38), slice(126, 160))  # the 新 badge
ALBUM_RIM = (slice(84, 122), slice(15, 166))  # the lower part of the disc, tinted by quality
ALBUM_NAME = 126  # the name starts here
PAPER = (228, 244, 244)
CREAM = (212, 232, 234)
# The disc runs from the first colour to the second towards its lower rim, by quality.
ALBUM_DISCS = {
    1: (CREAM, (203, 213, 214)),
    2: (CREAM, (190, 196, 166)),
    3: (CREAM, (180, 163, 183)),
    4: (CREAM, (116, 190, 215)),
}
ITEM_DELTA = 14   # further from every background colour than this is the item
MIN_SPECK = 10    # smaller spots are not
MIN_SHIMMER = 60  # pixels that show the shimmering disc
ICON_SIZE = 53    # an icon, on the cell

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
# The part of a cell compared: its disc without the number (lower right) and the marks (upper left).
COMPARED = ((_far < 28 ** 2) & ~((_x > 4) & (_y > 12) & (_far > 17 ** 2)) & ~((_x < -10) & (_y < -10) & (_far > 19 ** 2)))
RIM = (_far < 28 ** 2) & (_far > 25.5 ** 2) & ~((_x > 4) & (_y > 6))


@dataclass(frozen=True, eq=False)
class ItemPicture:
    """One item on a cell, without its background."""

    paint: Frame  # (64, 64, 3) float32, already weighted by ``cover``
    cover: Frame  # (64, 64) float32, 0 background to 1 item
    clear: Mask  # (64, 64), False where the picture cannot tell item from background
    quality: int | None = None  # None when the picture does not show it

    def on(self, colour: Frame) -> Frame:
        """The item on a disc of ``colour``."""
        return self.paint + colour * (1 - self.cover)[:, :, None]


# ── cutting ─────────────────────────────────────────────────────────────
def album_crop(image: Frame, x: int, y: int) -> Frame:
    """The item above the name centred at (x, y) of a joined album list, its missing edge filled."""
    top, left = y - ALBUM_ABOVE, x - ALBUM_HALF
    crop = image[max(0, top):y + ALBUM_BELOW, max(0, left):x + ALBUM_HALF]
    above, before = max(0, -top), max(0, -left)
    return cv2.copyMakeBorder(crop, above, ALBUM_ABOVE + ALBUM_BELOW - above - crop.shape[0],
                              before, 2 * ALBUM_HALF - before - crop.shape[1], cv2.BORDER_CONSTANT, value=PAPER)


def _off_line(pixels: Frame, start: Sequence[float] | Frame, end: Sequence[float] | Frame) -> tuple[Frame, Frame]:
    """How far each pixel is from the colours between ``start`` and ``end`` (one colour, or one for
    every pixel), and how near ``end`` it is."""
    a = np.asarray(start, np.float32)
    way = np.asarray(end, np.float32) - a
    along = np.clip(((pixels - a) * way).sum(axis=-1) / np.maximum((way * way).sum(axis=-1), 1e-6), 0, 1)
    return np.abs(pixels - (a + along[..., None] * way)).max(axis=2), along


def shimmer(pixels: Frame, where: Mask) -> tuple[Frame, Mask] | None:
    """The shimmering disc under an item: its colour all over ``pixels``, and which pixels of
    ``where`` show it. None when too few do.

    At any moment its colour runs evenly from one side to the other, so a plane through the pale
    pixels is the disc, and what does not lie on it belongs to the item."""
    height, width = pixels.shape[:2]
    down, right = np.mgrid[:height, :width].astype(np.float32)
    place = np.stack([np.ones_like(down), right / width - 0.5, down / height - 0.5], axis=-1)
    pale = where & (pixels.min(axis=2) > 165) & (pixels.max(axis=2) > 218)
    shown = pale
    plane = np.zeros((3, 3), np.float32)
    for reach in (24, 14, 9, 7, 7):
        if np.count_nonzero(shown) < MIN_SHIMMER:
            return None
        plane = np.linalg.lstsq(place[shown], pixels[shown], rcond=None)[0]
        shown = pale & (np.abs(pixels - place @ plane).max(axis=2) < reach)
    if np.count_nonzero(shown) < MIN_SHIMMER:
        return None
    return np.clip(place @ plane, 0, 255).astype(np.float32), shown


def cell_disc(cell: Frame) -> tuple[int, Frame]:
    """The quality the disc of a backpack cell shows, and its colour (one, or one for every pixel)."""
    pixels = cell.astype(np.float32)
    rim = np.median(pixels[RIM], axis=0)
    off = np.abs(DISC_COLOURS[:SHIMMER - 1] - rim).max(axis=1)
    if off.min() <= DISC_DELTA:
        quality = int(off.argmin()) + 1
        return quality, DISC_COLOURS[quality - 1]
    found = shimmer(pixels, RIM)
    return SHIMMER, DISC_COLOURS[SHIMMER - 1] if found is None else found[0]


def album_disc(crop: Frame) -> tuple[int, Frame, Frame]:
    """The quality the album's disc shows, and the two colours it runs between."""
    rim = crop[ALBUM_RIM].astype(np.float32)
    votes: dict[int, int] = {}
    still = _off_line(rim, PAPER, CREAM)[0] < 7
    for quality, (start, end) in ALBUM_DISCS.items():
        off, along = _off_line(rim, start, end)
        still |= off < 7
        votes[quality] = int(np.count_nonzero((off < 7) & (along > 0.3)))  # they all start from the same cream
    best = max(votes, key=lambda quality: votes[quality])
    where = np.zeros(crop.shape[:2], bool)
    where[ALBUM_RIM] = ~still
    found = shimmer(crop.astype(np.float32), where)
    if found is not None and np.count_nonzero(found[1]) > votes[best]:
        return SHIMMER, found[0], found[0]
    start, end = (np.asarray(colour, np.float32) for colour in ALBUM_DISCS[best])
    return best, start, end


def album_picture(crop: Frame) -> ItemPicture:
    """Cut the item out of an ``album_crop``."""
    pixels = crop.astype(np.float32)
    quality, start, end = album_disc(crop)
    off = _off_line(pixels, PAPER, start)[0]
    if quality != SHIMMER:
        off = np.minimum(off, _off_line(pixels, start, end)[0])
    item = (off > ITEM_DELTA).astype(np.uint8)
    item[ALBUM_NAME:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(item)
    for index in range(1, count):
        if stats[index, 4] < MIN_SPECK:
            item[labels == index] = 0
    # A hole in the item is background seen through it, or a part as pale as the disc.
    filled = np.zeros_like(item)
    outlines = cv2.findContours(item, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(filled, outlines, -1, (1.0,), -1)
    unsure = (filled > 0) & (item == 0)
    unsure[ALBUM_BADGE] = True
    shown = ((item > 0) | unsure).astype(np.float32)

    half = CELL // 2
    onto = np.array([[ALBUM_SCALE, 0, half - ALBUM_HALF * ALBUM_SCALE],
                     [0, ALBUM_SCALE, half - ALBUM_CENTRE_Y * ALBUM_SCALE]], np.float32)

    def warp(layer: Frame) -> Frame:
        smooth = cv2.GaussianBlur(layer, (0, 0), 0.75)
        return cv2.warpAffine(smooth, onto, (CELL, CELL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    clear = np.asarray(warp(unsure.astype(np.float32)) < 0.25, bool)
    return ItemPicture(warp(pixels * shown[:, :, None]), warp(shown), clear, quality)


def icon_picture(icon: Frame) -> ItemPicture | None:
    """An icon with transparency, laid on a cell."""
    if icon.ndim != 3 or icon.shape[2] != 4 or icon.dtype != np.uint8:
        return None
    small = cv2.resize(icon, (ICON_SIZE, ICON_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    start = (CELL - ICON_SIZE) // 2
    inside = slice(start, start + ICON_SIZE)
    paint, cover = np.zeros((CELL, CELL, 3), np.float32), np.zeros((CELL, CELL), np.float32)
    cover[inside, inside] = small[:, :, 3] / 255
    paint[inside, inside] = small[:, :, :3] * cover[inside, inside][:, :, None]
    return ItemPicture(paint, cover, np.ones((CELL, CELL), bool))


def cell_picture(cell: Frame) -> ItemPicture:
    """The item of a backpack cell. Its number and marks belong to that one moment: not ``clear``."""
    pixels = cell.astype(np.float32)
    quality, colour = cell_disc(cell)
    item = (np.abs(pixels - colour).max(axis=2) > ITEM_DELTA).astype(np.float32)
    return ItemPicture(pixels * item[:, :, None], item, COMPARED.copy(), quality)


# ── keeping ─────────────────────────────────────────────────────────────
UNUSABLE = (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile)


def save_pictures(path: Path, pictures: Mapping[str, ItemPicture], collected: int) -> None:
    """Replace the file of one album tab, which says it has ``collected`` items."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(pictures.values())
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez_compressed(
                file, format=np.array(FORMAT), collected=np.array(collected),
                names=np.array(list(pictures), dtype=np.str_),
                quality=np.array([value.quality or 0 for value in values], np.uint8),
                paint=np.array([np.clip(value.paint, 0, 255) for value in values]).astype(np.uint8),
                cover=np.array([np.clip(value.cover * 255, 0, 255) for value in values]).astype(np.uint8),
                clear=np.array([value.clear for value in values], bool),
            )
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def pictures_for(path: Path) -> int | None:
    """How many items the album tab had when its pictures were kept; None without a usable file."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return int(data["collected"]) if int(data["format"]) == FORMAT else None
    except UNUSABLE:
        return None


def load_pictures(path: Path) -> dict[str, ItemPicture]:
    """What ``save_pictures`` kept; empty when there is no such file or it cannot be used."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != FORMAT:
                return {}
            names, quality = data["names"], data["quality"]
            paint, cover, clear = data["paint"], data["cover"], data["clear"]
            return {str(name): ItemPicture(paint[i].astype(np.float32), cover[i].astype(np.float32) / 255, clear[i],
                                           int(quality[i]) or None) for i, name in enumerate(names)}
    except UNUSABLE:
        return {}


# ── quality ring, star rating, and external icon dataset (BPP port) ─────
QUALITY_NAMES: Mapping[int, str] = {1: "white", 2: "green", 3: "purple", 4: "gold", 5: "prismatic"}
STAR_NONE, STAR_ONE, STAR_TWO, STAR_THREE, STAR_THREE_SHINY = 0, 1, 2, 3, 4
ICON_FEATURE_SIDE = 72
_RING_REFS_RGB = np.array(((203.0, 202.0, 198.0), (131.0, 180.0, 186.0), (159.0, 132.0, 165.0), (211.0, 166.0, 60.0)))
_RING_MAX_DIST = 58.0

_fy, _fx = np.mgrid[:ICON_FEATURE_SIDE, :ICON_FEATURE_SIDE] - ICON_FEATURE_SIDE // 2
_FRAD2 = _fx * _fx + _fy * _fy
_DEFAULT_CORE_MASK: Mask = (_FRAD2 <= 36 * 36) & ~((_fx > 6) & (_fy > 12))
_CENTER_MASK: Mask = _FRAD2 <= 22 * 22

_TAB_BAG_TYPES: Mapping[str, frozenset[int]] = {
    "consumables": frozenset({18, 19, 37, 44, 60, 81, 204, 300, 852, 853}),
    "planting": frozenset({1, 2, 3, 8, 15, 22, 27, 32, 69, 72, 73, 74, 75, 76, 77}),
    "creatures": frozenset({7, 26, 50, 63, 66}),
    "clothing": frozenset({20, 501}),
    "furniture": frozenset({9, 29, 31, 35, 500, 800}),
    "other": frozenset({10, 41, 59, 80, 82, 83, 84, 101, 320}),
}
_TAB_CAT_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "consumables": ("食物", "菜谱", "特饮", "烟花", "礼包", "肥", "漂流星", "宝箱", "扩容券"),
    "creatures": ("河鱼", "海鱼", "螃蟹", "蝴蝶", "甲虫", "飞蛾", "龙虾", "虾", "贝壳", "蜻蜓", "蜜蜂",
                  "海星", "蜗牛", "海胆", "赶海生物", "沙滩生物", "蚂蚁", "螳螂", "蜥蜴", "沙蚕", "珊瑚"),
    "planting": ("花株", "种子", "果苗", "果实", "生长苗", "枯萎苗", "材料", "Diy素材", "矿产", "木材", "蘑菇", "食材"),
    "clothing": ("服装", "鞋", "帽", "头饰", "外套", "裙", "裤", "袜", "手套", "衬衫", "卫衣", "毛衣", "饰品", "眼镜", "头盔"),
    "furniture": ("家具", "盆栽", "椅", "桌", "柜", "灯", "床", "地板", "墙面", "地毯", "装饰", "建筑", "创想卡", "图纸"),
    "other": ("抽奖券",),
}


def classify_quality(cell: Frame, ring_mask: Mask | None = None) -> int:
    """Classify the 5-tier quality ring (1=White, 2=Green, 3=Purple, 4=Gold, 5=Prismatic).

    Uses the explicit ``ring_mask`` when supplied (at ``ICON_FEATURE_SIDE``), otherwise falls back
    to ``cell_disc`` on a standard 64x64 cell.
    """
    if ring_mask is None:
        std = cell if cell.shape[:2] == (CELL, CELL) else cv2.resize(cell, (CELL, CELL), interpolation=cv2.INTER_AREA)
        return cell_disc(std)[0]
    side = ICON_FEATURE_SIDE
    icon = cell if cell.shape[:2] == (side, side) else cv2.resize(cell, (side, side), interpolation=cv2.INTER_AREA)
    mask = ring_mask if ring_mask.shape == (side, side) else (
        cv2.resize(ring_mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0
    )
    count = int(np.count_nonzero(mask))
    if count < 40:
        return cell_disc(cell)[0] if cell.shape[:2] == (CELL, CELL) else 1
    bgr = icon[mask]
    hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)[mask]
    vivid = (hsv[:, 1] >= 65) & (hsv[:, 2] >= 110)
    if int(np.count_nonzero(vivid)) > count * 0.35:
        buckets = np.bincount(np.clip(hsv[vivid, 0] // 15, 0, 11), minlength=12)
        if int(np.count_nonzero(buckets > count * 0.06)) >= 4:
            return SHIMMER
    rgb_mean = np.array([bgr[:, 2].mean(), bgr[:, 1].mean(), bgr[:, 0].mean()], np.float64)
    dists = np.linalg.norm(_RING_REFS_RGB - rgb_mean, axis=1)
    best = int(np.argmin(dists))
    if float(dists[best]) <= _RING_MAX_DIST:
        return best + 1
    return cell_disc(cell)[0] if cell.shape[:2] == (CELL, CELL) else 1


def read_star_rating(slot: Frame) -> int:
    """Read creature star rating (0=none, 1..3=stars, 4=3-star shiny) from a slot crop."""
    h, w = slot.shape[:2]
    if h < 16 or w < 16:
        return STAR_NONE
    hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
    stars_roi = hsv[round(0.68 * h):round(0.98 * h), round(0.04 * w):round(0.69 * w)]
    gold_mask = cv2.inRange(stars_roi, np.array((15, 130, 195), np.uint8), np.array((35, 255, 255), np.uint8))
    contours = cv2.findContours(gold_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    marks = [
        box for box in (cv2.boundingRect(c) for c in contours)
        if 0.07 * h <= box[3] <= 0.21 * h and 0.65 * box[3] <= box[2] <= 1.5 * box[3]
    ]
    if not 1 <= len(marks) <= 3:
        return STAR_NONE
    ys = [box[1] for box in marks]
    if max(ys) - min(ys) > 0.05 * h:
        return STAR_NONE
    if len(marks) == 3:
        shine_roi = hsv[round(0.04 * h):round(0.35 * h), round(0.67 * w):round(0.97 * w)]
        cyan = cv2.inRange(shine_roi, np.array((80, 95, 210), np.uint8), np.array((105, 255, 255), np.uint8))
        if int(np.count_nonzero(cyan)) > shine_roi.shape[0] * shine_roi.shape[1] * 0.05:
            return STAR_THREE_SHINY
    return len(marks)


def _unit_lab_vector(pixels: Frame) -> Frame:
    if len(pixels) == 0:
        return np.array([1.0], np.float32)
    centered = pixels.astype(np.float32) - pixels.mean(axis=0, keepdims=True)
    vec = np.empty(centered.size + 1, np.float32)
    vec[:-1] = centered.ravel()
    vec[-1] = 1.0 if float(np.max(np.abs(centered))) == 0.0 else 0.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


@dataclass(frozen=True, eq=False)
class IconFeature:
    """72x72 multi-channel descriptor matching BetterPetitPlanet's ``IconPreprocessor``."""

    lab: Frame
    histogram: Frame
    center: Frame
    quality: int

    def score(self, other: "IconFeature") -> float:
        lab_dot = float(np.dot(self.lab, other.lab)) if self.lab.shape == other.lab.shape else 0.0
        hist_dot = float(np.dot(self.histogram, other.histogram))
        ctr_dot = float(np.dot(self.center, other.center)) if self.center.shape == other.center.shape else 0.0
        return float(np.clip(0.55 * lab_dot + 0.25 * hist_dot + 0.20 * ctr_dot, -1.0, 1.0))


def extract_icon_feature(
    slot: Frame,
    *,
    normalized: bool = False,
    core_mask: Mask | None = None,
    ring_mask: Mask | None = None,
) -> IconFeature:
    """Extract normalized Lab + HSV-histogram + center Lab features from a slot or template."""
    use_external = core_mask is not None and core_mask.shape == (ICON_FEATURE_SIDE, ICON_FEATURE_SIDE)
    if normalized:
        crop = slot
    else:
        h, w = slot.shape[:2]
        inset = 0.04 if use_external else 0.0814
        x0, y0 = round(w * inset), round(h * inset)
        crop = slot[y0:max(y0 + 1, h - y0), x0:max(x0 + 1, w - x0)]
    icon = cv2.resize(crop, (ICON_FEATURE_SIDE, ICON_FEATURE_SIDE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
    quality = classify_quality(icon, ring_mask)
    included = core_mask if use_external else _DEFAULT_CORE_MASK
    masked = np.where(included[:, :, None], icon, 0)
    inc_hsv = hsv[included]
    bins = ((inc_hsv[:, 0].astype(np.int32) // 10) * 8 + (inc_hsv[:, 1].astype(np.int32) // 32)) * 4 + (
        inc_hsv[:, 2].astype(np.int32) // 64
    )
    hist = np.bincount(np.clip(bins, 0, 575), minlength=576).astype(np.float32)
    hist = hist - hist.mean()
    h_norm = float(np.linalg.norm(hist))
    if h_norm > 0.0:
        hist /= h_norm
    smooth_lab = cv2.cvtColor(cv2.GaussianBlur(masked, (3, 3), 0.85), cv2.COLOR_BGR2Lab)
    return IconFeature(
        lab=_unit_lab_vector(smooth_lab[included]),
        histogram=hist,
        center=_unit_lab_vector(smooth_lab[included & _CENTER_MASK]),
        quality=quality,
    )


def default_backpack_assets_dir() -> Path:
    """External backpack assets directory (env override or user data cache)."""
    override = os.environ.get("MAAPETIT_BACKPACK_ASSETS_DIR", "").strip()
    if override:
        return Path(override)
    return data_directory(app_root()) / "cache" / "backpack-assets"


def _map_dataset_tabs(bag_types: Sequence[int], categories: Sequence[str]) -> list[str]:
    tabs: list[str] = []
    for bt in bag_types:
        for key, codes in _TAB_BAG_TYPES.items():
            if bt in codes and key not in tabs:
                tabs.append(key)
    if tabs:
        return tabs
    for cat in categories:
        for key, keywords in _TAB_CAT_KEYWORDS.items():
            if any(word in cat for word in keywords) and key not in tabs:
                tabs.append(key)
    return tabs


def _pick_dataset_name(tab: str, names: Sequence[str], primary: str) -> str:
    if len(names) == 1:
        return names[0]
    if tab == "furniture":
        non_card = next((n for n in names if not n.startswith("创想卡")), None)
        if non_card is not None:
            return non_card
    if tab == "consumables":
        card = next((n for n in names if n.startswith("创想卡")), None)
        if card is not None:
            return card
        non_recipe = next((n for n in names if not n.startswith("菜谱")), None)
        if non_recipe is not None:
            return non_recipe
    return primary.strip() or names[0]


def _load_mask_72(dataset_dir: Path, rel_path: str | None) -> Mask | None:
    if rel_path is None or not rel_path:
        return None
    path = dataset_dir / Path(*rel_path.replace("\\", "/").split("/"))
    if not path.is_file():
        return None
    try:
        raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    except OSError:
        return None
    if getattr(raw, "size", 0) == 0:
        return None
    resized = cv2.resize(raw, (ICON_FEATURE_SIDE, ICON_FEATURE_SIDE), interpolation=cv2.INTER_NEAREST)
    return np.asarray(resized >= 128, dtype=np.bool_)


@dataclass(frozen=True, eq=False)
class ExternalTabTemplates:
    """Pre-extracted external icon templates for one backpack tab (empty when dataset absent)."""

    tab_key: str
    names: tuple[str, ...]
    qualities: Frame  # int8, 1..5 or 0 for unknown
    ambiguous: Mask
    lab_matrix: Frame
    hist_matrix: Frame
    center_matrix: Frame
    core_mask: Mask | None
    ring_mask: Mask | None

    @property
    def empty(self) -> bool:
        return len(self.names) == 0


_EMPTY_F32 = np.empty((0, 1), np.float32)


def empty_external_templates(tab_key: str) -> ExternalTabTemplates:
    return ExternalTabTemplates(
        tab_key=tab_key,
        names=(),
        qualities=np.empty(0, np.int8),
        ambiguous=np.empty(0, np.bool_),
        lab_matrix=_EMPTY_F32,
        hist_matrix=_EMPTY_F32,
        center_matrix=_EMPTY_F32,
        core_mask=None,
        ring_mask=None,
    )


def _decode_template_row(
    row: Mapping[str, object], tab_key: str, dataset_dir: Path
) -> tuple[str, int, Path, bool] | None:
    rel = row.get("composite_rel")
    if not isinstance(rel, str) or not rel.strip():
        return None
    raw_names = row.get("item_names_zh")
    names = [
        n.strip() for n in (raw_names if isinstance(raw_names, list) else [])
        if isinstance(n, str) and n.strip() and "测试" not in n and "占位" not in n
    ]
    primary = str(row.get("primary_zh") or "").strip()
    if not names and primary:
        names = [primary]
    if not names:
        return None
    raw_bag_types = row.get("bag_types")
    raw_cats = row.get("categories")
    bag_types = [int(v) for v in raw_bag_types if isinstance(v, int)] if isinstance(raw_bag_types, list) else []
    cats = [str(v) for v in raw_cats if isinstance(v, str)] if isinstance(raw_cats, list) else []
    tabs = _map_dataset_tabs(bag_types, cats)
    if tab_key not in tabs:
        return None
    path = dataset_dir / Path(*rel.replace("\\", "/").split("/"))
    if not path.is_file():
        return None
    q_raw = row.get("quality")
    quality = int(q_raw) + 1 if isinstance(q_raw, int) and 0 <= q_raw <= 4 else 0
    ambiguous = bool(row.get("is_ambiguous_multi_item")) and len(names) > 1 and len(tabs) == 1
    return _pick_dataset_name(tab_key, names, primary), quality, path, ambiguous


@lru_cache(maxsize=12)
def _load_external_tab_cached(dataset_dir: Path, tab_key: str, _mtime_ns: int) -> ExternalTabTemplates:
    index_path = dataset_dir / "dataset_index.json"
    try:
        manifest = json.loads(index_path.read_bytes())
    except (OSError, ValueError):
        return empty_external_templates(tab_key)
    masks = manifest.get("masks") if isinstance(manifest, dict) else None
    core_mask = _load_mask_72(dataset_dir, masks.get("core_safe") if isinstance(masks, dict) else None)
    ring_mask = _load_mask_72(dataset_dir, masks.get("quality_ring") if isinstance(masks, dict) else None)
    rows = manifest.get("templates") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return empty_external_templates(tab_key)
    names, quals, ambs, labs, hists, ctrs = [], [], [], [], [], []
    for row in rows:
        parsed = _decode_template_row(row, tab_key, dataset_dir) if isinstance(row, dict) else None
        if parsed is None:
            continue
        name, quality, img_path, amb = parsed
        try:
            mat = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            continue
        if getattr(mat, "size", 0) == 0:
            continue
        feat = extract_icon_feature(mat, normalized=True, core_mask=core_mask, ring_mask=ring_mask)
        names.append(name)
        quals.append(quality)
        ambs.append(amb)
        labs.append(feat.lab)
        hists.append(feat.histogram)
        ctrs.append(feat.center)
    if not names:
        return empty_external_templates(tab_key)
    return ExternalTabTemplates(
        tab_key=tab_key,
        names=tuple(names),
        qualities=np.array(quals, np.int8),
        ambiguous=np.array(ambs, np.bool_),
        lab_matrix=np.stack(labs, axis=0),
        hist_matrix=np.stack(hists, axis=0),
        center_matrix=np.stack(ctrs, axis=0),
        core_mask=core_mask,
        ring_mask=ring_mask,
    )


def load_external_tab_templates(tab_key: str, assets_dir: Path | None = None) -> ExternalTabTemplates:
    """Load external ``recognition_dataset`` templates for ``tab_key``; returns empty when absent."""
    root = assets_dir if assets_dir is not None else default_backpack_assets_dir()
    dataset_dir = root / "recognition_dataset"
    index_path = dataset_dir / "dataset_index.json"
    try:
        mtime = index_path.stat().st_mtime_ns
    except OSError:
        return empty_external_templates(tab_key)
    return _load_external_tab_cached(dataset_dir.resolve(), tab_key, mtime)
