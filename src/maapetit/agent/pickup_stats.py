"""Local 06:00-game-day pickup and collectible acquisition statistics ledger.

Aligned with `fishing_stats.py`:
- Game-day partitioned at 06:00 local server time (`daily.clock.server_day_key`).
- Multi-account isolation (`default.json` and `CN/<uid>.json`).
- Cross-process OS file locking (`msvcrt.locking` on Windows / `fcntl.flock` on POSIX)
  plus atomic JSON writes (`file_io.write_json`) so the desktop backend can safely read
  live progress while resident assist is running.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
from typing import Any

from maapetit.agent.daily.clock import server_day_key, server_now
from maapetit.agent.file_io import read_json, write_json
from maapetit.agent.fishing_stats import normalize_account_key
from maapetit.paths import app_root

ROOT = app_root()
SCHEMA_VERSION = 1
MAX_DAYS = 400
MAX_EVENTS_PER_DAY = 500
VALID_SOURCES: tuple[str, ...] = ("pickup", "catch", "bug", "other")


def normalize_source(source: str | None) -> str:
    raw = str(source or "").strip().lower()
    return raw if raw in VALID_SOURCES else "other"


def stats_dir(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else ROOT
    return base / "config" / "pickup_stats"


def stats_path(root: Path | None = None, account_key: str = "default") -> Path:
    base = stats_dir(root)
    normalized = normalize_account_key(account_key)
    if normalized.startswith("CN:"):
        return base / "CN" / f"{normalized[3:]}.json"
    return base / "default.json"


@contextmanager
def _stats_lock(root: Path | None = None):
    lock_path = stats_dir(root) / "store.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _empty_source_counts() -> dict[str, int]:
    return {src: 0 for src in VALID_SOURCES}


def _empty_totals() -> dict[str, Any]:
    return {
        "first_recorded_at": None,
        "active_days": 0,
        "total_items": 0,
        "unique_items": 0,
        "by_source": _empty_source_counts(),
        "items": {},
    }


def _blank_ledger(account_key: str = "default") -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "pickup_stats",
        "account_key": normalize_account_key(account_key),
        "updated_at": None,
        "totals": _empty_totals(),
        "days": {},
    }


def _coerce_qty(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 1
    if isinstance(value, (int, float, str)):
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1
    return 1


def _sanitize_events(events: object) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for raw in events:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "").strip()[:40]
        if not name:
            continue
        qty = _coerce_qty(raw.get("qty"))
        source = normalize_source(str(raw.get("source") or "other"))
        stamp = str(raw.get("time") or "").strip()[:40]
        if not stamp:
            continue
        cleaned.append(
            {
                "name": name,
                "qty": qty,
                "source": source,
                "time": stamp,
            }
        )
    if len(cleaned) > MAX_EVENTS_PER_DAY:
        cleaned = cleaned[-MAX_EVENTS_PER_DAY:]
    return cleaned


def _recompute_day(day_doc: Mapping[str, Any]) -> dict[str, Any]:
    events = _sanitize_events(day_doc.get("events"))
    items: dict[str, dict[str, Any]] = {}
    by_source = _empty_source_counts()
    total_items = 0

    for ev in events:
        name = str(ev["name"])
        qty = int(ev["qty"])
        source = str(ev["source"])
        stamp = str(ev["time"])
        total_items += qty
        by_source[source] = by_source.get(source, 0) + qty

        rec: dict[str, Any] | None = items.get(name)
        if rec is None:
            new_sources: dict[str, int] = {}
            rec = {
                "count": 0,
                "last_acquired_at": None,
                "sources": new_sources,
            }
            items[name] = rec
        rec["count"] = int(rec["count"]) + qty
        sources_map = rec["sources"]
        if isinstance(sources_map, dict):
            sources_map[source] = int(sources_map.get(source, 0)) + qty
        prev_time = rec["last_acquired_at"]
        if not isinstance(prev_time, str) or stamp > prev_time:
            rec["last_acquired_at"] = stamp

    return {
        "summary": {
            "total_items": total_items,
            "unique_items": len(items),
            "by_source": by_source,
        },
        "items": items,
        "events": events,
    }


def _recompute_totals(days: Mapping[str, Any]) -> dict[str, Any]:
    totals = _empty_totals()
    by_source = _empty_source_counts()
    items: dict[str, dict[str, Any]] = {}
    first_at: str | None = None
    active_days = 0
    total_items = 0

    for day_key in sorted(days.keys()):
        day_doc = days.get(day_key)
        if not isinstance(day_doc, Mapping):
            continue
        events = day_doc.get("events")
        if not isinstance(events, list) or not events:
            continue
        active_days += 1
        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            name = str(ev.get("name") or "").strip()
            if not name:
                continue
            qty = _coerce_qty(ev.get("qty"))
            source = normalize_source(str(ev.get("source") or "other"))
            stamp = str(ev.get("time") or "").strip()
            if stamp and (first_at is None or stamp < first_at):
                first_at = stamp
            total_items += qty
            by_source[source] = by_source.get(source, 0) + qty

            rec: dict[str, Any] | None = items.get(name)
            if rec is None:
                new_sources: dict[str, int] = {}
                rec = {
                    "count": 0,
                    "last_acquired_at": None,
                    "sources": new_sources,
                }
                items[name] = rec
            rec["count"] = int(rec["count"]) + qty
            sources_map = rec["sources"]
            if isinstance(sources_map, dict):
                sources_map[source] = int(sources_map.get(source, 0)) + qty
            prev_time = rec["last_acquired_at"]
            if stamp and (not isinstance(prev_time, str) or stamp > prev_time):
                rec["last_acquired_at"] = stamp

    totals["first_recorded_at"] = first_at
    totals["active_days"] = active_days
    totals["total_items"] = total_items
    totals["unique_items"] = len(items)
    totals["by_source"] = by_source
    totals["items"] = items
    return totals


def record_pickup_item(
    name: str,
    *,
    qty: int = 1,
    source: str = "pickup",
    account_key: str = "default",
    now: datetime | None = None,
    root: Path | None = None,
) -> bool:
    """Atomically append one pickup/acquisition event and recompute day & lifetime totals."""
    if os.environ.get("PI_MAAPETIT_PICKUP_STATS") == "0":
        return False

    clean_name = str(name or "").strip()[:40]
    if not clean_name:
        return False
    safe_qty = max(1, int(qty or 1))
    norm_source = normalize_source(source)
    norm_account = normalize_account_key(account_key)

    dt = now if now is not None else server_now()
    if dt.tzinfo is None:
        dt = dt.astimezone()
    day_key = server_day_key(dt)
    now_iso = dt.isoformat(timespec="seconds")

    path = stats_path(root, norm_account)
    with _stats_lock(root):
        doc = read_json(path, default=None)
        if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
            doc = _blank_ledger(norm_account)
        doc["account_key"] = norm_account
        days = doc.get("days")
        if not isinstance(days, dict):
            days = {}
            doc["days"] = days
        day_doc = days.get(day_key)
        if not isinstance(day_doc, dict):
            day_doc = {"summary": {}, "items": {}, "events": []}
        events = list(day_doc.get("events") or [])
        events.append(
            {
                "name": clean_name,
                "qty": safe_qty,
                "source": norm_source,
                "time": now_iso,
            }
        )
        days[day_key] = _recompute_day({"events": events})
        if len(days) > MAX_DAYS:
            for old_day in sorted(days.keys())[:-MAX_DAYS]:
                del days[old_day]
        doc["totals"] = _recompute_totals(days)
        doc["updated_at"] = now_iso
        write_json(path, doc)
    return True


def read_pickup_stats(
    *,
    account_key: str = "default",
    root: Path | None = None,
) -> dict[str, Any]:
    """Read the persisted pickup statistics ledger for one account."""
    norm_account = normalize_account_key(account_key)
    path = stats_path(root, norm_account)
    doc = read_json(path, default=None)
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        return _blank_ledger(norm_account)
    return doc


def clear_pickup_stats(
    *,
    account_key: str = "default",
    root: Path | None = None,
) -> dict[str, Any]:
    """Atomically reset the pickup statistics ledger for one account."""
    norm_account = normalize_account_key(account_key)
    path = stats_path(root, norm_account)
    blank = _blank_ledger(norm_account)
    with _stats_lock(root):
        write_json(path, blank)
    return blank


class PickupStatsRecorder:
    """Session-scoped best-effort pickup stats writer that never raises into the assist loop."""

    def __init__(
        self,
        *,
        account_key: str = "default",
        root: Path | None = None,
    ) -> None:
        self._account_key = normalize_account_key(account_key)
        self._root = root

    @property
    def account_key(self) -> str:
        return self._account_key

    def bind_account_key(self, account_key: str | None) -> bool:
        normalized = normalize_account_key(account_key)
        if not normalized.startswith("CN:"):
            return False
        self._account_key = normalized
        return True

    def record(
        self,
        name: str,
        *,
        qty: int = 1,
        source: str = "pickup",
        now: datetime | None = None,
    ) -> bool:
        try:
            return record_pickup_item(
                name,
                qty=qty,
                source=source,
                account_key=self._account_key,
                now=now,
                root=self._root,
            )
        except Exception:
            return False
