"""扫描背包: which 家具 and 服饰 are in the backpack and how many, for the client to show.

Plan: see whose backpack it is → open it → for each tab asked for → top to bottom → name the cells by their
pictures and their order → select the ones that could be two items and read their names on the
card → read the numbers. Selecting an item changes nothing in the game.
Nothing is guessed: a cell whose name could not be read either is only counted as not recognised,
and its picture is kept with the diagnostics. The pictures of the selected cells are kept too
(``cache/bag-pictures``), so the next scan knows them. They, the icon pack and what 同步万象收藏 kept
all make for fewer cells to select; the scan runs without any of them.

The result goes to ``cache/bag-scan.json`` (``scan_report``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from maapetit.agent.cuisine_record import certain_account_key
from maapetit.agent.message_log import write_message
from maapetit.agent.next.l3 import (
    ALBUM_SECTIONS,
    BAG_TABS,
    BagMacros,
    BagReading,
    BagTab,
    MacroFailed,
    load_pictures,
    save_pictures,
)

from .album_scan import pictures_path
from .scan_report import ScanReport, cache_path, run_scan

LABEL = "背包扫描"


def report_path() -> Path:
    """Where the client looks (``read_bag_scan`` in ``account_state.rs``)."""
    return cache_path("bag-scan.json")


@dataclass(frozen=True)
class BagPlan:
    """What to read. Raises ``ValueError`` from ``parse`` when the parameters make no sense."""

    session: str
    tabs: tuple[BagTab, ...]

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> "BagPlan":
        session = str(params.get("session", ""))
        if not re.fullmatch(r"[a-f0-9]{32}", session):
            raise ValueError("背包扫描缺少有效的会话编号。")
        wanted = params.get("tabs")
        tabs = tuple(tab for tab in BAG_TABS if isinstance(wanted, list) and tab.key in wanted)
        if not tabs:
            raise ValueError("请至少选择一个背包分类。")
        return cls(session, tabs)


def opened_path(tab: str) -> Path:
    """The pictures kept of the cells of a tab whose names were read on their cards."""
    return cache_path("bag-pictures", f"{tab}.npz")


_LEGACY_TABS = frozenset({"furniture", "clothing"})
_ALBUM_SECTION_MAP = {"furniture": "furniture", "clothing": "clothing", "creatures": "creature", "planting": "plant"}


def _format_item(tab: BagTab, item) -> dict[str, Any]:
    if tab.key in _LEGACY_TABS:
        return {"name": item.name, "count": item.count}
    entry: dict[str, Any] = {"name": item.name, "count": item.count, "quality": item.quality}
    if tab.has_stars:
        entry["star"] = item.star
    return entry


class BagReport(ScanReport):
    """What the backpack scan reports: the ``account`` it belongs to, and per tab how many cells, how
    many not recognised, and the items in the order of the list. ``count`` is null when the number
    was not certain."""

    def __init__(self, plan: BagPlan, path: Path | None = None):
        super().__init__(LABEL, plan.session, path or report_path())
        self.account: str | None = None
        self._results: dict[str, dict[str, Any]] = {}

    def found(self) -> dict[str, Any]:
        return {"account": self.account, "results": self._results}

    def read(self, tab: BagTab, reading: BagReading, text: str) -> None:
        self._results[tab.key] = {
            "cells": reading.cells, "unknown": reading.unknown,
            "items": [_format_item(tab, item) for item in reading.items],
        }
        self.publish(text, required=True)


def album_pictures(tab: BagTab):
    """What the album scan kept of the section matching ``tab``, or empty when none applies."""
    section_key = _ALBUM_SECTION_MAP.get(tab.key)
    section = next((s for s in ALBUM_SECTIONS if s.key == section_key), None) if section_key is not None else None
    if section is None:
        return {}
    return {name: picture for part in section.tabs for name, picture in load_pictures(pictures_path(part.key)).items()}


def bag_account(macros: BagMacros) -> str:
    """Whose backpack the scan reads, settled before it starts: the counts go there whatever the client
    has open when they are saved. The UID the game shows, else the account the client treats as current.

    A UID that is not the current account's has to read the same twice: one digit read wrong must not
    start a backpack of its own."""
    current = certain_account_key()
    shown = macros.account_key()
    if shown is not None and shown != current and macros.account_key() != shown:
        shown = None
    account = shown or current
    if account is None:
        raise MacroFailed("不知道现在登录的是哪个账号：没有读到游戏右下角的 UID，本机又存有几个账号的记录。"
                          "请回到主界面，让 UID 露出来，再扫描一次。")
    return account


def scan_bag(macros: BagMacros, plan: BagPlan, report: BagReport) -> None:
    """Run the plan, one tab after the other. Raises ``MacroFailed``; what was read before stays reported."""
    report.account = bag_account(macros)
    for tab in plan.tabs:
        report.note(f"开始扫描背包的「{tab.title}」")
        opened = load_pictures(opened_path(tab.key))
        reading = macros.read_tab(tab, album_pictures(tab), opened, report.note)
        if reading.opened:
            opened |= reading.opened
            try:
                save_pictures(opened_path(tab.key), opened, len(opened))
            except OSError as error:  # the counts are what was asked for
                write_message(f"{LABEL} · {tab.title}点开过的格子没有存下来：{error}", None)
        report.read(tab, reading, _summary(tab, reading))


def _summary(tab: BagTab, reading: BagReading) -> str:
    text = f"{tab.title} · 共 {reading.cells} 格，认出 {len(reading.items)} 格"
    if reading.unknown:
        text += f"，{reading.unknown} 格没认准"
    unread = sum(item.count is None for item in reading.items)
    return text + (f"，{unread} 格的数量没看清" if unread else "")


def bag_scan_task(macros: BagMacros, params: Mapping[str, Any]) -> bool:
    """The task ``maapetit.next.bag_scan`` (registered in ``next.wiring``)."""
    try:
        plan = BagPlan.parse(params)
    except ValueError as error:
        macros.log(f"{LABEL}未开始：{error}")
        return False
    report = BagReport(plan)

    def scan() -> str:
        scan_bag(macros, plan, report)
        return "背包扫描完成。"

    return run_scan(macros, report, scan)


__all__ = ["BagPlan", "BagReport", "bag_scan_task", "report_path", "scan_bag"]
