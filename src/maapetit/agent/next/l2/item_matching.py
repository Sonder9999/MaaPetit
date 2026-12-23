"""L2 matching of backpack cells with 家具 and 服饰.

The backpack shows no names, only a picture on a disc whose colour is the item's quality. It is
compared with the items' icons from ``cooking_resources.living_items``: of every item when the icon
pack is installed, otherwise of those the client has downloaded. Pictures taken in the game
(``item_pictures``) come on top of them: what the album scan kept, and cells of the backpack whose
name was read on their card before. All are used side by side: the game's own picture is closer for
many items, the icon for others, such as clothing that was dyed since.

Two items can look nearly the same, and then the place in the list decides: the backpack's default
order runs through the items the way ``LivingItems`` lists them. ``ItemMatcher.look`` compares one
cell, ``ItemMatcher.name`` then names a whole list at once. When the list turns out to be in
another order (the button at its foot changes it), every cell is judged on its own.

A picture can also be missing for just the item a cell shows, and there for one that looks nearly the
same. ``LivingItems.alike`` knows these pairs, so the cell is not taken for the other one.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from types import MappingProxyType

import cv2
import numpy as np

from maapetit.agent.img_types import Frame

from .cooking_resources import LivingItems
from .item_pictures import (
    CELL,
    COMPARED,
    DISC_COLOURS,
    SHIMMER,
    ExternalTabTemplates,
    ItemPicture,
    cell_disc,
    extract_icon_feature,
    icon_picture,
)

REACH = 4            # how far an item may stand from its picture's place, in pixels: hats stand 4 lower
MIN_COMPARED = 600   # pixels
COARSE = 16
COARSE_SHIFTS = tuple((dx, dy) for dx in (-3, 0, 3) for dy in (-3, 0, 3))
SHORTLIST = 24
TAKEN_BONUS = 0.05   # a picture taken in the game shows the item at nearly the same angle
ALIKE_SLACK = 0.04   # items look a little more alike in the game than their icons do

# A cell judged on its own.
MIN_SCORE, MIN_MARGIN = 0.70, 0.10
# A cell judged by its place in the list. ``OPEN`` is what leaving a cell without a name is worth.
OPEN, MIN_GAIN, MIN_PLACED = 0.55, 0.10, 0.50
# Without the icon pack a cell may show an item no picture is here for, so only a close likeness counts.
MIN_UNPACKED = 0.85
# Characters OCR takes for each other in item names, beyond those ``normalize_zh_ocr`` knows.
MISREAD = str.maketrans("国膨吡帯鬢", "围嘭嘭带鬓")
# The list is in the default order when at most one in ``STRAY`` of the cells that are certain on
# their own stands outside it, and there are enough of them to tell.
MIN_ORDERED, STRAY = 8, 20
_PLANTING_DETAIL_SUFFIXES = ("种子", "花苞", "花苗")
_EXT_FALLBACK_SCORE = 0.85
_EXT_SINGLE_MIN = 0.96
_CARD_VALID_EXTRA = frozenset("·「」《》（）()-：:")


def _score_external_subset(
    dataset: ExternalTabTemplates,
    cell_feat: tuple[Frame, Frame, Frame],
    indices: Frame,
) -> tuple[int, float, float] | None:
    if len(indices) == 0:
        return None
    lab, hist, ctr = cell_feat
    scores = np.clip(
        0.55 * (dataset.lab_matrix[indices] @ lab)
        + 0.25 * (dataset.hist_matrix[indices] @ hist)
        + 0.20 * (dataset.center_matrix[indices] @ ctr),
        -1.0,
        1.0,
    )
    order = np.argsort(-scores)
    top_idx = int(indices[int(order[0])])
    top_score = float(scores[int(order[0])])
    top_name = dataset.names[top_idx]
    second_score = 0.0
    for pos in order[1:]:
        cand_idx = int(indices[int(pos)])
        if dataset.names[cand_idx] != top_name:
            second_score = float(scores[int(pos)])
            break
    return top_idx, top_score, second_score


def match_external_icon(cell: Frame, dataset: ExternalTabTemplates) -> Match | None:
    """Zero-click match of ``cell`` against an external BPP-format icon dataset."""
    if dataset.empty:
        return None
    feat = extract_icon_feature(cell, normalized=False, core_mask=dataset.core_mask, ring_mask=dataset.ring_mask)
    vecs = (feat.lab, feat.histogram, feat.center)
    all_idx = np.arange(len(dataset.names))
    q_idx = np.flatnonzero((dataset.qualities == feat.quality) | (dataset.qualities == 0))
    best = _score_external_subset(dataset, vecs, q_idx)
    if best is None or best[1] < _EXT_FALLBACK_SCORE:
        unfiltered = _score_external_subset(dataset, vecs, all_idx)
        if unfiltered is not None and (best is None or unfiltered[1] > best[1]):
            best = unfiltered
    if best is None:
        return None
    top_idx, score, second = best
    name = dataset.names[top_idx]
    margin = score - second
    amb = bool(dataset.ambiguous[top_idx])
    t_high = 0.98 if amb else 0.82
    m_safe = 0.09 if amb else 0.06
    if len(dataset.names) == 1:
        t_high = max(_EXT_SINGLE_MIN, t_high)
    needs_detail = dataset.tab_key == "planting" and name.endswith(_PLANTING_DETAIL_SUFFIXES)
    sure = not needs_detail and score >= t_high and margin >= m_safe
    return Match(name, score, margin, sure)


def _clean_free_card_name(texts: Sequence[str]) -> str | None:
    for text in texts:
        cleaned = text.strip(" ·•.。:：")
        if 2 <= len(cleaned) <= 40 and any(ch.isalpha() for ch in cleaned) and all(
            ch.isalnum() or ch in _CARD_VALID_EXTRA for ch in cleaned
        ):
            return cleaned
    return None


@dataclass(frozen=True)
class Look:
    """How much one cell looks like the items it was compared with."""

    scores: Mapping[int, float] = field(default_factory=dict)  # by the item's place in ``LivingItems``
    other: float = -1.0  # the best of the album's pictures that belong to no known item


@dataclass(frozen=True)
class Match:
    """The item a cell shows, as far as that can be told."""

    name: str
    score: float
    margin: float  # to the next possibility
    sure: bool


@dataclass(frozen=True, eq=False)
class _Entry:
    picture: ItemPicture
    place: int | None  # in ``LivingItems``; None for an album name it does not have
    quality: int       # 0 when unknown
    taken: bool        # in the game; otherwise it is the icon


def _ends(name: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """``name`` without the character at either end, and that character."""
    return (name[1:], name[:1]), (name[:-1], name[-1:])


def one_edit(one: str, other: str) -> bool:
    """Whether two different names differ in one character: another one, one more or one less."""
    if len(one) > len(other):
        one, other = other, one
    if one == other or len(other) - len(one) > 1:
        return False
    start = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), len(one))
    return one[start + (len(one) == len(other)):] == other[start + 1:]


def likeness(wide: Frame, picture: ItemPicture, disc: Frame) -> float:
    """How alike a cell and an item on ``disc`` are (-1 to 1), at the place that fits best.

    ``wide`` is the cell with ``REACH`` more pixels on every side."""
    where = picture.clear & COMPARED
    if np.count_nonzero(where) < MIN_COMPARED:
        return -1.0
    mask = np.repeat(where[:, :, None], 3, axis=2).astype(np.float32)
    found = cv2.matchTemplate(wide, picture.on(disc).astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=mask)
    found[~np.isfinite(found) | (found > 1.01)] = -1.0  # nothing but one colour under the mask
    return float(found.max())


class ItemMatcher:
    """Names the cells of one backpack tab, or says that it cannot.

    ``items`` are all the tab can hold; ``album`` the pictures the album scan kept, by the name read
    there; ``cells`` pictures of backpack cells, by the item's name (``cell_picture``). ``stacks``:
    the tab shows an item once, with a number, instead of once per piece."""

    def __init__(self, items: LivingItems, album: Mapping[str, ItemPicture],
                 cells: Mapping[str, ItemPicture] = MappingProxyType({}), *, stacks: bool,
                 dataset: ExternalTabTemplates | None = None):
        self._has_catalog = bool(items.names)
        if not items.names and (album or cells):
            known_names = tuple(dict.fromkeys((*album, *cells)))
            known_q = np.array([(album.get(n) or cells[n]).quality or 0 for n in known_names], np.uint8)
            items = LivingItems(known_names, known_q, (None,) * len(known_names), complete=False)
        self._items = items
        self._dataset = dataset
        self._stacks = stacks
        self._min_score = MIN_SCORE if items.complete else MIN_UNPACKED
        self._min_placed = MIN_PLACED if items.complete else MIN_UNPACKED
        self._places = {name: place for place, name in enumerate(items.names)}
        entries = [_Entry(picture, place, int(items.quality[place]), False)
                   for place, icon in enumerate(items.icons()) if icon is not None
                   and (picture := icon_picture(icon)) is not None]
        entries += [_Entry(picture, self._place_of(name, picture.quality, album), picture.quality or 0, True)
                    for name, picture in album.items()]
        entries += [_Entry(picture, self._places[name], picture.quality or 0, True)
                    for name, picture in cells.items() if name in self._places]
        self._entries = entries
        # The items with a picture of each kind: the icon, and one taken in the game.
        self._pictured = {kind: {entry.place for entry in entries if entry.taken is kind} for kind in (False, True)}
        self._quality = np.array([entry.quality for entry in entries], np.int64)
        self._paint = np.array([self._shrink(entry.picture.paint) for entry in entries], np.float32)
        self._cover = np.array([self._shrink(entry.picture.cover) for entry in entries], np.float32)
        self._weight = self._shrink(COMPARED.astype(np.float32)).ravel()
        self._coarse: dict[int, tuple[Frame, Frame]] = {}

    def match_external(self, cell: Frame) -> Match | None:
        """Zero-click match using the optional external recognition dataset."""
        if self._dataset is None or self._dataset.empty:
            return None
        return match_external_icon(cell, self._dataset)

    def _place_of(self, name: str, quality: int | None, album: Mapping[str, ItemPicture]) -> int | None:
        """The item an album name means: itself, without a stray letter at one end, or the only one
        of that quality that is one character away and was not read by its own name."""
        if name in self._places:
            return self._places[name]
        for bare, stray in _ends(name):
            if bare in self._places and re.fullmatch(r"[0-9A-Za-z]", stray):
                return self._places[bare]
        near = [place for other, place in self._places.items()
                if min(len(name), len(other)) >= 3 and quality in (None, int(self._items.quality[place]))
                and other not in album and one_edit(name, other)]
        return near[0] if len(near) == 1 else None

    def named_on_card(self, cell: Frame, texts: Sequence[str]) -> str | None:
        """The item the texts of a card name, when it has the quality ``cell`` shows. The name must be
        read in full, but for a stray letter at one end and characters OCR takes for each other:
        any other difference can be another item, new to the game."""
        if not self._has_catalog:
            return self._named_without_catalog(texts)
        quality = cell_disc(cell)[0]
        for text in texts:
            for read in (text, *(bare for bare, stray in _ends(text) if re.fullmatch(r"[0-9A-Za-z]", stray))):
                near = [name for name, place in self._places.items() if name.translate(MISREAD) == read.translate(MISREAD)
                        and int(self._items.quality[place]) == quality]
                if read in near or len(near) == 1:
                    return read if read in near else near[0]
        return None

    def _named_without_catalog(self, texts: Sequence[str]) -> str | None:
        if self._dataset is not None and not self._dataset.empty:
            known = set(self._dataset.names)
            for text in texts:
                cleaned = text.strip(" ·•.。:：")
                if cleaned in known:
                    return cleaned
        return _clean_free_card_name(texts)

    # ── one cell ────────────────────────────────────────────────────────
    @staticmethod
    def _shrink(layer: Frame) -> Frame:
        return cv2.resize(layer, (COARSE, COARSE), interpolation=cv2.INTER_AREA)

    def _unit(self, pictures: Frame) -> Frame:
        """Coarse pictures (n, 16, 16, 3) as unit vectors, each channel around its own mean."""
        flat = pictures.reshape(len(pictures), COARSE * COARSE, 3) - 0.0
        weight = self._weight[None, :, None]
        flat = (flat - (flat * weight).sum(axis=1, keepdims=True) / self._weight.sum()) * np.sqrt(weight)
        flat = flat.reshape(len(pictures), COARSE * COARSE * 3)
        return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)

    def _on_disc(self, quality: int, colour: Frame) -> tuple[Frame, Frame]:
        """The pictures of items that can have ``quality``, small, on a disc of ``colour``."""
        rows = np.flatnonzero((self._quality == quality) | (self._quality == 0))
        return rows, self._unit(self._paint[rows] + colour * (1 - self._cover[rows])[..., None])

    def _shortlist(self, cell: Frame, quality: int, colour: Frame) -> list[_Entry]:
        """The pictures worth a close look, for items that can have ``quality``."""
        if not self._entries:
            return []
        if quality == SHIMMER:  # no two moments have the same colour
            rows, units = self._on_disc(quality, self._shrink(colour) if colour.ndim == 3 else colour)
        else:
            if quality not in self._coarse:
                self._coarse[quality] = self._on_disc(quality, DISC_COLOURS[quality - 1])
            rows, units = self._coarse[quality]
        if not len(rows):
            return []
        seen = np.array([self._shrink(np.roll(cell, (dy, dx), axis=(0, 1))) for dx, dy in COARSE_SHIFTS])
        scores = (units @ self._unit(seen).T).max(axis=1)
        return [self._entries[int(rows[i])] for i in np.argsort(-scores)[:SHORTLIST]]

    def look(self, cell: Frame) -> Look:
        """Compare ``cell`` (64x64, the disc in the middle) with the items of its quality."""
        quality, colour = cell_disc(cell)
        wide = cv2.copyMakeBorder(cell.astype(np.float32), REACH, REACH, REACH, REACH, cv2.BORDER_REPLICATE)
        disc = np.broadcast_to(colour, (CELL, CELL, 3))
        best: dict[bool, dict[int, float]] = {False: {}, True: {}}
        other = -1.0
        for entry in self._shortlist(cell.astype(np.float32), quality, colour):
            score = likeness(wide, entry.picture, disc)
            if entry.place is None:
                other = max(other, score + TAKEN_BONUS)
            else:
                best[entry.taken][entry.place] = max(best[entry.taken].get(entry.place, -1.0), score)
        scores: dict[int, float] = {}
        for taken, found in best.items():
            bonus = TAKEN_BONUS if taken else 0.0
            for place, score in found.items():
                scores[place] = max(scores.get(place, -1.0), score + bonus)
                # What a look-alike without such a picture would score: the same, when this item's
                # picture fits no better than it would fit the other one.
                for twin, alike in self._items.alike.get(place, ()):
                    if twin not in self._pictured[taken]:
                        guess = min(score, 2 * (alike + ALIKE_SLACK) - score) + bonus
                        scores[twin] = max(scores.get(twin, -1.0), guess)
        return Look(scores, other)

    # ── the whole list ──────────────────────────────────────────────────
    def name(self, looks: Sequence[Look]) -> list[Match | None]:
        """What the cells of the list, from its top, show; None for one that looks like nothing."""
        alone = [self._alone(look) for look in looks]
        if not self._in_order([match for match in alone if match is not None and match.sure]):
            return alone
        return self._by_order(looks, alone)

    def _alone(self, look: Look) -> Match | None:
        ranked = sorted(look.scores.items(), key=lambda pair: -pair[1])
        if not ranked:
            return None
        place, score = ranked[0]
        margin = score - max(look.other, ranked[1][1] if len(ranked) > 1 else 0.0)
        return Match(self._items.names[place], score, margin,
                     score >= self._min_score and margin >= MIN_MARGIN and self._seen(place))

    def _seen(self, place: int) -> bool:
        """Whether there is any picture of the item: without one it is only as good as a guess."""
        return any(place in pictured for pictured in self._pictured.values())

    def _in_order(self, certain: Sequence[Match]) -> bool:
        """Whether the cells that are certain on their own stand in the default order."""
        tails: list[int] = []  # of the longest runs that go down the list, by their length
        for match in certain:
            place = self._places[match.name]
            at = (bisect_left if self._stacks else bisect_right)(tails, place)
            tails[at:at + 1] = [place]
        return len(certain) >= MIN_ORDERED and len(certain) - len(tails) <= len(certain) // STRAY

    def _by_order(self, looks: Sequence[Look], alone: Sequence[Match | None]) -> list[Match | None]:
        """Name the cells so that the items go down the list and fit best altogether.

        A cell is certain when any other way to name the list, with something else in that cell or
        nothing, is worse by ``MIN_GAIN``."""
        count, places = len(looks), len(self._items.names)
        scores = np.full((count, places), -np.inf)
        for row, look in zip(scores, looks):
            row[list(look.scores)] = list(look.scores.values())
        worth = scores - np.array([max(OPEN, look.other) for look in looks])[:, None]
        # before[c][p]: the best the cells above c can do with the items above place p; after[c][p]:
        # cells from c on, items from p on. A name used once per list moves the next cell on by one.
        before, after = np.zeros((count + 1, places + 1)), np.zeros((count + 1, places + 1))
        used, left = (slice(0, places), slice(1, places + 1)) if self._stacks else (slice(1, places + 1), slice(0, places))
        for cell in range(count):
            named = np.maximum.accumulate(before[cell][used] + worth[cell])
            before[cell + 1][1:] = np.maximum(before[cell][1:], named)
        for cell in range(count - 1, -1, -1):
            named = np.maximum.accumulate((after[cell + 1][left] + worth[cell])[::-1])[::-1]
            after[cell][:places] = np.maximum(after[cell + 1][:places], named)
        result: list[Match | None] = []
        for cell, own in enumerate(alone):
            if own is None:
                result.append(None)
                continue
            total = before[cell][used] + worth[cell] + after[cell + 1][left]
            place = int(total.argmax())
            best = float(total[place])
            total[place] = -np.inf
            # Without this cell, the ones above and below it may still share an item when names repeat.
            skipped = float((before[cell] + after[cell + 1] if self._stacks
                             else before[cell][used] + after[cell + 1][left]).max())
            gain = best - max(float(total.max()), skipped)
            name, score = self._items.names[place], float(scores[cell, place])
            sure = (gain >= MIN_GAIN and score >= self._min_placed and (name == own.name or not own.sure)
                    and self._seen(place))
            result.append(Match(name, score, gain, sure))
        return result
