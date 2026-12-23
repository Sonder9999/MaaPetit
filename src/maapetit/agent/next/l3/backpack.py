"""L3 macros for the backpack: open it, read one tab from top to bottom, and look up on their cards
the names no picture could settle."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.next.l2 import (
    BAG_TABS,
    BagList,
    BagTab,
    BagVision,
    DetectionFailed,
    ExternalTabTemplates,
    ItemMatcher,
    ItemPicture,
    LivingItems,
    Match,
    Observation,
    cell_picture,
    same_place,
)

from .cooking import MacroFailed

__all__ = ["BAG_TABS", "BagItem", "BagMacros", "BagReading", "BagTab"]

MAX_MOVES = 120
END_REPEATS = 3   # moves in a row that change nothing: the end of the list
REST_REPEATS = 2  # the same, when the rows also stand as they do at an end
READ_STEP = 20    # cells between two progress notes
CARD_ZOOMS = (2.0, 3.0, 4.0)  # tried in turn until the card shows a known name
MAX_UNREAD = 4    # cards in a row without a name: the card is not where it is expected
_EMPTY_ITEMS = LivingItems((), np.empty(0, np.uint8), (), complete=False)


@dataclass(frozen=True)
class BagItem:
    name: str
    count: int | None  # None when the number was not certain
    quality: int | None = None  # 1..5 (white/green/purple/gold/prismatic)
    star: int = 0  # 0=none, 1..3=stars, 4=3-star shiny


@dataclass
class _CardReadJob:
    tab: BagTab
    observation: Observation
    listed: BagList
    unsure: Mapping[tuple[int, int], Frame]
    matcher: ItemMatcher
    note: Callable[[str], None]
    left: dict[tuple[int, int], Frame] = field(init=False)
    names: dict[tuple[int, int], str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.left = dict(self.unsure)


@dataclass
class BagReading:
    """One tab, read. Cells whose item stayed uncertain are only counted."""

    cells: int
    items: list[BagItem] = field(default_factory=list)
    unknown: int = 0
    opened: dict[str, ItemPicture] = field(default_factory=dict)  # cells whose names were read on their cards


class BagMacros:
    """L3 for the backpack. Holds only an L2 vision, item tables, and optional external templates."""

    def __init__(
        self,
        bag: BagVision,
        items: Mapping[str, LivingItems],
        datasets: Mapping[str, ExternalTabTemplates] = MappingProxyType({}),
    ):
        self._bag = bag
        self._items = items
        self._datasets = datasets

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._bag.stopped

    def log(self, text: str) -> None:
        self._bag.log(text)

    def account_key(self) -> str | None:
        """The account the game shows (``BagVision.account_key``)."""
        return self._bag.account_key()

    def _match_cells(
        self, cells: Mapping[tuple[int, int], Frame], matcher: ItemMatcher
    ) -> tuple[dict[tuple[int, int], Match | None], dict[tuple[int, int], str]]:
        looks = []
        for cell in cells.values():
            self._bag.check()
            looks.append(matcher.look(cell))
        matches: dict[tuple[int, int], Match | None] = dict(zip(cells, matcher.name(looks)))
        names: dict[tuple[int, int], str] = {}
        for place, cell in cells.items():
            match = matches[place]
            if match is not None and match.sure:
                names[place] = match.name
                continue
            ext = matcher.match_external(cell)
            if ext is not None and ext.sure:
                matches[place] = ext
                names[place] = ext.name
        return matches, names

    # ── macros ──────────────────────────────────────────────────────────
    def read_tab(self, tab: BagTab, album: Mapping[str, ItemPicture], opened: Mapping[str, ItemPicture],
                 note: Callable[[str], None]) -> BagReading:
        """Open ``tab``, go through its whole list, then name and count every cell. The ones no
        picture settles are selected, and their names read on their cards.

        ``album``: the pictures the album scan kept, by name. ``opened``: those of cells whose cards
        were read in earlier scans. Neither is needed."""
        bag = self._bag
        items = self._items.get(tab.key, _EMPTY_ITEMS)
        dataset = self._datasets.get(tab.key)
        try:
            observation = bag.open_tab(tab, bag.open())
            top = self._walk(tab, observation, note, None)
            listed = BagList()
            listed.add(bag.rows(top))
            end = self._walk(tab, top, note, listed)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        cells = listed.cells()
        matcher = ItemMatcher(items, album, opened, stacks=tab.stacks, dataset=dataset)
        matches, names = self._match_cells(cells, matcher)
        reading = BagReading(len(cells))
        unsure = {place: cell for place, cell in cells.items() if place not in names}
        if unsure:
            if not items.complete and (dataset is None or dataset.empty) and len(unsure) > READ_STEP:
                note(f"{tab.title} · 有 {len(unsure)} 格要点开读名字，先下载图标资源包会快很多")
            cards = self._read_cards(_CardReadJob(tab, end, listed, unsure, matcher, note))
            reading.opened = {name: cell_picture(cells[place]) for place, name in cards.items()}
            names |= cards
        for index, (place, cell) in enumerate(cells.items(), start=1):
            bag.check()
            if place in names:
                # Without stacks every piece has a cell of its own, and no number.
                count = bag.count(cell, listed.views(place)) if tab.stacks else 1
                quality = bag.quality(cell)
                star = bag.star_rating(cell) if tab.has_stars else 0
                reading.items.append(BagItem(names[place], count, quality, star))
            if index % READ_STEP == 0:
                note(f"{tab.title} · 正在读数量 {index}/{len(cells)}")
        bag.check()
        left = [(index, place) for index, place in enumerate(cells, start=1) if place not in names]
        reading.unknown = len(left)
        if left:
            guesses = [f"{index}: " + (f"{match.name} {match.score:.2f} {match.margin:.2f}" if match else "-")
                       for index, match in ((index, matches[place]) for index, place in left)]
            bag.keep_cells("背包里没认准的格子", [cells[place] for _, place in left],
                           {"tab": tab.key, "cells": len(cells), "guesses": guesses})
        return reading

    def _read_one_card(self, centre: tuple[int, int], cell: Frame, matcher: ItemMatcher) -> tuple[str | None, tuple[str, ...]]:
        texts: tuple[str, ...] = ()
        for zoom in CARD_ZOOMS:
            texts = self._bag.read_card(centre, cell, zoom)
            name = matcher.named_on_card(cell, texts)
            if name is not None or not texts:
                return name, texts
        return None, texts

    def _read_page_cards(
        self, job: _CardReadJob, page, start: int, state: list[int]
    ) -> None:
        left, names = job.left, job.names
        for index, row in reversed(list(enumerate(page, start=start))):
            for column, centre in row.centres.items():
                cell = left.pop((index, column), None)
                if cell is None:
                    continue
                state[0] += 1
                job.note(f"{job.tab.title} · 点开读名字 {state[0]}/{len(job.unsure)}")
                name, texts = self._read_one_card(centre, cell, job.matcher)
                if name is None:
                    self._bag.log(f"{job.tab.title}第 {index + 1} 行第 {column + 1} 格点开后没读到认识的名字：{'、'.join(texts) or '没有文字'}")
                    state[1] += 1
                    if state[1] == MAX_UNREAD:
                        raise DetectionFailed("点开物品后读不到名字。")
                    continue
                state[1] = 0
                names[index, column] = name

    def _read_cards(self, job: _CardReadJob) -> dict[tuple[int, int], str]:
        """Go back up the list from its end and read the names of the ``unsure`` cells on their cards.

        What goes wrong here costs only names: the list has been read, and a cell without a name
        is reported as one."""
        bag, observation = self._bag, job.observation
        state = [0, 0]  # [tried, unread]
        still, before = 0, -1
        try:
            for _ in range(MAX_MOVES):
                page = bag.rows(observation)
                if not page or not bag.shows(observation, job.tab):
                    raise DetectionFailed(f"背包已经不在「{job.tab.title}」。")
                start = job.listed.find_above(page)
                self._read_page_cards(job, page, start, state)
                if not job.left or start == 0:
                    break
                still = still + 1 if start == before else 0
                if still == END_REPEATS:
                    raise DetectionFailed("背包翻不动了。")
                before = start
                bag.scroll(observation, upward=True, other_way=still == 1)
                observation = bag.settle()
        except DetectionFailed as error:
            job.note(f"{job.tab.title} · 没有点开全部认不准的格子：{error}")
        return job.names

    def _walk(self, tab: BagTab, observation: Observation, note: Callable[[str], None],
              cells: BagList | None) -> Observation:
        """Move the list to its top, or with ``cells`` to its end, adding every page.

        An end is three moves in a row that change nothing, or two when the rows stand as they do
        at an end. The second one goes the other way about it (the wheel instead of a drag), in
        case the first way does not work here."""
        bag = self._bag
        way = "回到顶部" if cells is None else "下翻"
        latest, rows = observation, bag.rows(observation)
        still = 0
        for step in range(MAX_MOVES):
            other_way = still == 1
            bag.scroll(latest, upward=cells is None, other_way=other_way)
            latest = bag.settle()
            page = bag.rows(latest)
            if same_place(rows, page):
                still += 1
                if still == END_REPEATS or still == REST_REPEATS and bag.at_rest(latest, page, top=cells is None):
                    return latest
                continue
            if not bag.shows(latest, tab):
                raise MacroFailed(f"背包已经不在「{tab.title}」，请不要操作游戏，重新扫描。")
            if other_way:
                bag.prefer_other_way()
            still = 0
            if cells is not None:
                self._add(cells, page)
            rows = page
            if step % 3 == 0:
                note(f"{tab.title} · {way} {step + 1}")
        raise MacroFailed(f"背包的「{tab.title}」翻不到头。")

    def _add(self, cells: BagList, page) -> None:
        try:
            cells.add(page)
        except DetectionFailed:
            cells.add(self._bag.rows(self._bag.settle()))  # caught in the middle of a movement
