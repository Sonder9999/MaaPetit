"""Low-overhead local UDP live telemetry emitter for the MaaPetit Debug Overlay HUD.

Design principles:
- Zero overhead when the Debug Overlay is disabled: checks the existence/mtime of
  `debug/debug_hud_endpoint.json` lazily (at most once per second). When absent,
  every public helper returns immediately without allocating sockets or encoding JSON.
- Fire-and-forget non-blocking loopback UDP (`127.0.0.1`): `sendto` takes <0.05 ms,
  never blocks 20 Hz fishing reel loops, never touches disk during hot paths, and
  silently swallows all socket/serialization errors so debugging can never disrupt
  automation.
- Structured session state + real-time detail log streaming: keeps a merged
  per-action state snapshot so callers can update individual sub-sections
  (`patrol`, `fish_shadow`, `bite`, `reel`) with one-line hooks while preserving
  other live fields.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import socket
from threading import Lock
import time
from typing import Any

from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

SCHEMA_VERSION = 1
ENDPOINT_FILENAME = "debug_hud_endpoint.json"
_ENDPOINT_RECHECK_S = 1.0
_DEFAULT_MIN_INTERVAL_S = 0.07
_MAX_UDP_BYTES = 7500
_MAX_BUS_UDP_BYTES = 60000
MAX_LOG_MESSAGE_CHARS = 1200

_LOCK = Lock()
_SOCK: socket.socket | None = None
_ENDPOINT_CACHE: tuple[str, int] | None = None
_ENDPOINT_MTIME_NS: int | None = None
_ENDPOINT_CHECKED_AT: float = 0.0
_SEQ = 0
_LAST_HARVEST_US = 0


def endpoint_path(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else data_directory(app_root())
    return base / "debug" / ENDPOINT_FILENAME


def _reset_endpoint_cache() -> None:
    """Reset cached endpoint state (primarily for unit tests)."""
    global _ENDPOINT_CACHE, _ENDPOINT_MTIME_NS, _ENDPOINT_CHECKED_AT
    with _LOCK:
        _ENDPOINT_CACHE = None
        _ENDPOINT_MTIME_NS = None
        _ENDPOINT_CHECKED_AT = 0.0


def _resolve_endpoint(root: Path | None = None) -> tuple[str, int] | None:
    global _ENDPOINT_CACHE, _ENDPOINT_MTIME_NS, _ENDPOINT_CHECKED_AT

    now = time.monotonic()
    with _LOCK:
        if root is None and (now - _ENDPOINT_CHECKED_AT) < _ENDPOINT_RECHECK_S:
            return _ENDPOINT_CACHE

    path = endpoint_path(root)
    try:
        st = path.stat()
    except OSError:
        with _LOCK:
            if root is None:
                _ENDPOINT_CACHE = None
                _ENDPOINT_MTIME_NS = None
                _ENDPOINT_CHECKED_AT = now
        return None

    with _LOCK:
        if root is None and _ENDPOINT_MTIME_NS == st.st_mtime_ns and _ENDPOINT_CACHE is not None:
            _ENDPOINT_CHECKED_AT = now
            return _ENDPOINT_CACHE

    resolved: tuple[str, int] | None = None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            host = str(raw.get("host") or "127.0.0.1").strip()
            port = int(raw.get("port") or 0)
            if host in ("127.0.0.1", "::1", "localhost") and 1 <= port <= 65535:
                resolved = ("127.0.0.1" if host == "localhost" else host, port)
    except Exception:
        resolved = None

    with _LOCK:
        if root is None:
            _ENDPOINT_CACHE = resolved
            _ENDPOINT_MTIME_NS = st.st_mtime_ns if resolved is not None else None
            _ENDPOINT_CHECKED_AT = now
    return resolved


def is_active(root: Path | None = None) -> bool:
    """Return True when the local Debug Overlay UDP receiver is active."""
    return _resolve_endpoint(root) is not None


def _get_socket() -> socket.socket | None:
    global _SOCK
    with _LOCK:
        if _SOCK is not None:
            return _SOCK
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            _SOCK = sock
            return _SOCK
        except OSError:
            return None


def _next_seq() -> int:
    global _SEQ
    with _LOCK:
        _SEQ += 1
        return _SEQ


def _send_packet(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
    max_bytes: int = _MAX_UDP_BYTES,
) -> bool:
    target = _resolve_endpoint(root)
    if target is None:
        return False
    sock = _get_socket()
    if sock is None:
        return False
    try:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > max_bytes:
            # Truncate message/detail gracefully rather than failing sendto.
            trimmed = dict(payload)
            if isinstance(trimmed.get("message"), str):
                trimmed["message"] = trimmed["message"][:500]
            if isinstance(trimmed.get("detail"), str):
                trimmed["detail"] = trimmed["detail"][:300]
            trimmed.pop("extra", None)
            raw = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(raw) > max_bytes:
                return False
        sock.sendto(raw, target)
        return True
    except OSError:
        return False
    except Exception:
        return False


def emit_harvest(scene: str, *, root: Path | None = None, **fields: Any) -> dict[str, Any]:
    """Return the exact wire snapshot for one idempotent retry, without account identifiers."""
    global _LAST_HARVEST_US
    with _LOCK:
        # Multiple toast rows can arrive in a single clock tick.
        at = max(time.time_ns() // 1000, _LAST_HARVEST_US + 1)
        _LAST_HARVEST_US = at
    packet = {"kind": "harvest", "scene": scene, "at": at, **fields}
    _send_packet(packet, root=root)
    return packet


def resend_harvest(packet: dict[str, Any], *, root: Path | None = None) -> None:
    # Preserve at so receivers that saw the original discard this duplicate.
    _send_packet(packet, root=root)


def _clean_value(value: Any, depth: int = 0) -> Any:
    if depth > 4:
        return str(value)[:120]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return round(value, 3)
    if isinstance(value, str):
        return value[:240]
    if isinstance(value, dict):
        return {
            str(k)[:48]: _clean_value(v, depth + 1)
            for k, v in list(value.items())[:20]
            if v is not None
        }
    if isinstance(value, (list, tuple)):
        return [_clean_value(v, depth + 1) for v in list(value)[:16]]
    return str(value)[:120]


class _DebugSession:
    def __init__(self, action: str, node: str, *, root: Path | None = None) -> None:
        self.action = str(action or "")
        self.node = str(node or action or "")
        self.root = root
        self.task_id: int | None = None
        self.started = time.monotonic()
        self.running = True
        self.outcome: str | None = None
        self.category = "general"
        self.mode: str | None = None
        self.phase = "starting"
        self.phase_label = "启动中"
        self.detail = ""
        self.timer: dict[str, Any] | None = None
        self.fishing: dict[str, Any] = {}
        self.beachcombing: dict[str, Any] = {}
        self.extra: dict[str, Any] = {}
        self._last_sent_at: float = 0.0
        self._last_sig: tuple[Any, ...] | None = None

    def snapshot(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "kind": "state",
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "seq": _next_seq(),
            "pid": os.getpid(),
            "action": self.action,
            "instance": os.environ.get("MAAPETIT_DEBUG_INSTANCE"),
            "task_id": self.task_id,
            "elapsed_ms": round((time.monotonic() - self.started) * 1000),
            "node": self.node,
            "running": self.running,
            "outcome": self.outcome,
            "category": self.category,
            "mode": self.mode,
            "phase": self.phase,
            "phase_label": self.phase_label,
            "detail": self.detail,
        }
        if self.timer is not None:
            payload["timer"] = dict(self.timer)
        if self.fishing:
            payload["fishing"] = _clean_value(self.fishing)
        if self.beachcombing:
            payload["beachcombing"] = _clean_value(self.beachcombing)
        if self.extra:
            payload["extra"] = _clean_value(self.extra)
        return payload

    def emit(self, *, force: bool = False, min_interval_s: float = _DEFAULT_MIN_INTERVAL_S) -> bool:
        if not is_active(self.root):
            return False
        now = time.monotonic()
        reel = self.fishing.get("reel") if isinstance(self.fishing.get("reel"), dict) else None
        shadow = self.fishing.get("fish_shadow") if isinstance(self.fishing.get("fish_shadow"), dict) else None
        patrol = self.fishing.get("patrol") if isinstance(self.fishing.get("patrol"), dict) else None
        bc_target = self.beachcombing.get("target") if isinstance(self.beachcombing.get("target"), dict) else None
        bc_patrol = self.beachcombing.get("patrol") if isinstance(self.beachcombing.get("patrol"), dict) else None
        sig = (
            self.running,
            self.outcome,
            self.phase,
            self.phase_label,
            self.detail,
            reel.get("line_state") if reel else None,
            reel.get("lmb_down") if reel else None,
            reel.get("red_pauses") if reel else None,
            reel.get("line_locked") if reel else None,
            shadow.get("state") if shadow else None,
            patrol.get("stall_streak") if patrol else None,
            patrol.get("recovery") if patrol else None,
            self.beachcombing.get("catches"),
            self.beachcombing.get("attempts"),
            bc_target.get("kind") if bc_target else None,
            bc_target.get("claw_warning") if bc_target else None,
            bc_patrol.get("ocean_side") if bc_patrol else None,
            bc_patrol.get("recovery") if bc_patrol else None,
        )
        changed_critical = sig != self._last_sig
        if not force and not changed_critical and (now - self._last_sent_at) < min_interval_s:
            return False
        self._last_sent_at = now
        self._last_sig = sig
        return _send_packet(self.snapshot(), root=self.root)


_CURRENT_SESSION: ContextVar[_DebugSession | None] = ContextVar("maapetit_debug_hud_session", default=None)


@contextmanager
def debug_hud_scope(action: str, node: str = "", *, root: Path | None = None, task_id: int | None = None):
    """Attach a live debug HUD session to the current action execution."""
    session = _DebugSession(action, node or action, root=root)
    session.task_id = task_id
    token = _CURRENT_SESSION.set(session)
    try:
        session.emit(force=True)
        yield session
    finally:
        if session.running:
            session.running = False
            if session.outcome is None:
                session.outcome = "finished"
        session.emit(force=True)
        _CURRENT_SESSION.reset(token)


def finish_scope(outcome: str, detail: str | None = None) -> None:
    session = _CURRENT_SESSION.get()
    if session is None:
        return
    session.running = False
    session.outcome = str(outcome or "finished")
    if detail:
        session.detail = str(detail)[:240]
    session.emit(force=True)


def update_fishing(
    *,
    mode: str | None = None,
    phase: str | None = None,
    phase_label: str | None = None,
    detail: str | None = None,
    cast_no: int | None = None,
    catches: int | None = None,
    timer_label: str | None = None,
    elapsed_s: float | None = None,
    timeout_s: float | None = None,
    clear_timer: bool = False,
    patrol: dict[str, Any] | None = None,
    fish_shadow: dict[str, Any] | None = None,
    bite: dict[str, Any] | None = None,
    reel: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    force: bool = False,
) -> None:
    """Merge fishing-specific telemetry into the active session and emit if active."""
    session = _CURRENT_SESSION.get()
    if session is None or not is_active(session.root):
        return
    try:
        session.category = "fishing"
        if mode is not None:
            session.mode = str(mode)
        if phase is not None:
            session.phase = str(phase)
        if phase_label is not None:
            session.phase_label = str(phase_label)
        if detail is not None:
            session.detail = str(detail)[:240]
        if cast_no is not None:
            session.fishing["cast_no"] = max(0, int(cast_no))
        if catches is not None:
            session.fishing["catches"] = max(0, int(catches))
        if clear_timer:
            session.timer = None
        elif elapsed_s is not None or timeout_s is not None or timer_label is not None:
            session.timer = {
                "label": str(timer_label or session.phase_label)[:48],
                "elapsed_s": round(max(0.0, float(elapsed_s or 0.0)), 2),
                "timeout_s": round(max(0.0, float(timeout_s or 0.0)), 2) if timeout_s is not None else None,
            }
        for sub_key, sub_val in (
            ("patrol", patrol),
            ("fish_shadow", fish_shadow),
            ("bite", bite),
            ("reel", reel),
        ):
            if sub_val is None:
                continue
            bucket = session.fishing.setdefault(sub_key, {})
            if isinstance(bucket, dict):
                for k, v in sub_val.items():
                    if v is None:
                        bucket.pop(k, None)
                    else:
                        bucket[k] = _clean_value(v)
        if extra:
            session.extra.update(_clean_value(extra))
        session.emit(force=force)
    except Exception:
        pass


def update_beachcombing(
    *,
    mode: str | None = "beachcombing",
    phase: str | None = None,
    phase_label: str | None = None,
    detail: str | None = None,
    catches: int | None = None,
    max_catches: int | None = None,
    attempts: int | None = None,
    unconfirmed: int | None = None,
    timer_label: str | None = None,
    elapsed_s: float | None = None,
    timeout_s: float | None = None,
    clear_timer: bool = False,
    patrol: dict[str, Any] | None = None,
    target: dict[str, Any] | None = None,
    clamp: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    force: bool = False,
) -> None:
    """Merge beachcombing-specific telemetry into the active session and emit if active."""
    session = _CURRENT_SESSION.get()
    if session is None or not is_active(session.root):
        return
    try:
        session.category = "beachcombing"
        if mode is not None:
            session.mode = str(mode)
        if phase is not None:
            session.phase = str(phase)
        if phase_label is not None:
            session.phase_label = str(phase_label)
        if detail is not None:
            session.detail = str(detail)[:240]
        if catches is not None:
            session.beachcombing["catches"] = max(0, int(catches))
        if max_catches is not None:
            session.beachcombing["max_catches"] = max(0, int(max_catches))
        if attempts is not None:
            session.beachcombing["attempts"] = max(0, int(attempts))
        if unconfirmed is not None:
            session.beachcombing["unconfirmed"] = max(0, int(unconfirmed))
        if clear_timer:
            session.timer = None
        elif elapsed_s is not None or timeout_s is not None or timer_label is not None:
            session.timer = {
                "label": str(timer_label or session.phase_label)[:48],
                "elapsed_s": round(max(0.0, float(elapsed_s or 0.0)), 2),
                "timeout_s": round(max(0.0, float(timeout_s or 0.0)), 2) if timeout_s is not None else None,
            }
        for sub_key, sub_val in (
            ("patrol", patrol),
            ("target", target),
            ("clamp", clamp),
        ):
            if sub_val is None:
                continue
            bucket = session.beachcombing.setdefault(sub_key, {})
            if isinstance(bucket, dict):
                for k, v in sub_val.items():
                    if v is None:
                        bucket.pop(k, None)
                    else:
                        bucket[k] = _clean_value(v)
        if extra:
            session.extra.update(_clean_value(extra))
        session.emit(force=force)
    except Exception:
        pass


def emit_log(
    text: str,
    *,
    action: str | None = None,
    detail: bool = False,
    level: str = "agent",
    task_id: int | None = None,
    root: Path | None = None,
) -> bool:
    """Forward a runtime log line (including `detail=True` messages) to the Debug Overlay."""
    session = _CURRENT_SESSION.get()
    eff_root = root if root is not None else (session.root if session is not None else None)
    if not is_active(eff_root):
        return False
    try:
        clean = str(text or "").strip()
        if not clean:
            return False
        payload = {
            "v": SCHEMA_VERSION,
            "kind": "log",
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "seq": _next_seq(),
            "pid": os.getpid(),
            "action": str(action or (session.action if session is not None else "") or ""),
            "instance": os.environ.get("MAAPETIT_DEBUG_INSTANCE"),
            "task_id": task_id if task_id is not None else (session.task_id if session else None),
            "node": session.node if session else "",
            "truncated": len(clean) > MAX_LOG_MESSAGE_CHARS,
            "level": str(level or ("detail" if detail else "agent")),
            "detail": bool(detail),
            "message": clean[:MAX_LOG_MESSAGE_CHARS],
        }
        return _send_packet(payload, root=eff_root)
    except Exception:
        return False


@dataclass(frozen=True, slots=True)
class VisionFramePayload:
    """In-game vision overlay frame aligned 1:1 with frontend VisionOverlayFrame."""

    source_w: int = 1920
    source_h: int = 1080
    ttl_ms: int = 2000
    clear: bool = False
    headline: str = ""
    status: str = ""
    boxes: tuple[dict[str, Any], ...] | list[dict[str, Any]] = field(default_factory=tuple)
    waypoint: dict[str, Any] | None = None
    backpack_slots: tuple[dict[str, Any], ...] | list[dict[str, Any]] = field(default_factory=tuple)
    backpack_summary: str = ""


def _sanitize_box(box: Mapping[str, Any], *, scale_w: float = 1.0, scale_h: float = 1.0) -> dict[str, Any] | None:
    try:
        x = float(box["x"])
        y = float(box["y"])
        w = float(box["w"])
        h = float(box["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (w > 0.0 and h > 0.0):
        return None
    if box.get("normalized"):
        x *= scale_w
        y *= scale_h
        w *= scale_w
        h *= scale_h
    out: dict[str, Any] = {
        "x": round(x, 2),
        "y": round(y, 2),
        "w": round(w, 2),
        "h": round(h, 2),
    }
    if box.get("category") is not None:
        out["category"] = str(box["category"])[:32]
    if box.get("label") is not None:
        out["label"] = str(box["label"])[:64]
    if box.get("color") is not None:
        out["color"] = str(box["color"])[:16]
    if box.get("score") is not None:
        out["score"] = round(float(box["score"]), 3)
    if box.get("dashed"):
        out["dashed"] = True
    return out


def _sanitize_backpack_slot(
    slot: Mapping[str, Any],
    *,
    scale_w: float = 1.0,
    scale_h: float = 1.0,
) -> dict[str, Any] | None:
    base = _sanitize_box(slot, scale_w=scale_w, scale_h=scale_h)
    if base is None:
        return None
    idx_val = slot.get("index", slot.get("slot_index"))
    if idx_val is not None:
        base["index"] = int(idx_val)
    name_val = slot.get("name", slot.get("label"))
    if name_val is not None:
        base["name"] = str(name_val)[:64]
    if slot.get("state") is not None:
        base["state"] = str(slot["state"])[:24]
    conf_val = slot.get("confidence", slot.get("score"))
    if conf_val is not None:
        base["confidence"] = round(float(conf_val), 3)
    return base


def _sanitize_waypoint(wp: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if wp is None:
        return None
    try:
        tx = float(wp["target_x"])
        ty = float(wp["target_y"])
    except (KeyError, TypeError, ValueError):
        return None
    out: dict[str, Any] = {"target_x": round(tx, 2), "target_y": round(ty, 2)}
    if wp.get("origin_x") is not None and wp.get("origin_y") is not None:
        out["origin_x"] = round(float(wp["origin_x"]), 2)
        out["origin_y"] = round(float(wp["origin_y"]), 2)
    if wp.get("label") is not None:
        out["label"] = str(wp["label"])[:64]
    if wp.get("distance") is not None:
        out["distance"] = round(float(wp["distance"]), 2)
    if wp.get("collision_warning"):
        out["collision_warning"] = True
    if wp.get("warning_text") is not None:
        out["warning_text"] = str(wp["warning_text"])[:64]
    return out


def emit_minimap_state(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> bool:
    """Push a minimap snapshot packet over the unified loopback UDP bus."""
    if not is_active(root):
        return False
    envelope: dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "kind": "minimap",
        "seq": _next_seq(),
        "pid": os.getpid(),
        "payload": payload,
    }
    if _send_packet(envelope, root=root, max_bytes=_MAX_BUS_UDP_BYTES):
        return True
    # Graceful fallback for very large islands: drop static tree list over UDP
    # (the overlay already loads static trees from objects.json) and retry once.
    if isinstance(payload.get("trees"), list) and len(payload["trees"]) > 64:
        compact = dict(payload)
        compact["trees"] = []
        compact["trees_omitted"] = True
        envelope["payload"] = compact
        return _send_packet(envelope, root=root, max_bytes=_MAX_BUS_UDP_BYTES)
    return False


def emit_vision_frame(
    frame: VisionFramePayload | Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> bool:
    """Push a real-time in-game vision overlay frame over the unified loopback UDP bus."""
    session = _CURRENT_SESSION.get()
    eff_root = root if root is not None else (session.root if session is not None else None)
    if not is_active(eff_root):
        return False
    if frame is None:
        spec = VisionFramePayload(clear=True)
    elif isinstance(frame, VisionFramePayload):
        spec = frame
    else:
        spec = VisionFramePayload(
            source_w=max(1, int(frame.get("source_w", 1920) or 1920)),
            source_h=max(1, int(frame.get("source_h", 1080) or 1080)),
            ttl_ms=max(200, int(frame.get("ttl_ms", 2000) or 2000)),
            clear=bool(frame.get("clear", False)),
            headline=str(frame.get("headline") or "")[:96],
            status=str(frame.get("status") or "")[:160],
            boxes=list(frame.get("boxes") or ()),
            waypoint=frame.get("waypoint") if isinstance(frame.get("waypoint"), Mapping) else None,
            backpack_slots=list(frame.get("backpack_slots") or ()),
            backpack_summary=str(frame.get("backpack_summary") or "")[:96],
        )
    sw = max(1, int(spec.source_w))
    sh = max(1, int(spec.source_h))
    clean_boxes = [
        b for item in list(spec.boxes)[:64]
        if isinstance(item, Mapping) and (b := _sanitize_box(item, scale_w=float(sw), scale_h=float(sh))) is not None
    ]
    clean_slots = [
        s for item in list(spec.backpack_slots)[:64]
        if isinstance(item, Mapping) and (s := _sanitize_backpack_slot(item, scale_w=float(sw), scale_h=float(sh))) is not None
    ]
    packet: dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "kind": "vision",
        "seq": _next_seq(),
        "pid": os.getpid(),
        "ts_ms": int(time.time() * 1000),
        "source_w": sw,
        "source_h": sh,
        "ttl_ms": max(200, int(spec.ttl_ms)),
        "clear": bool(spec.clear),
        "headline": str(spec.headline)[:96],
        "status": str(spec.status)[:160],
        "boxes": clean_boxes,
        "waypoint": _sanitize_waypoint(spec.waypoint),
        "backpack_slots": clean_slots,
        "backpack_summary": str(spec.backpack_summary)[:96],
    }
    return _send_packet(packet, root=eff_root, max_bytes=_MAX_BUS_UDP_BYTES)


def clear_vision_frame(*, root: Path | None = None) -> bool:
    """Clear all active boxes/arrows/slots on the vision overlay."""
    return emit_vision_frame(VisionFramePayload(clear=True), root=root)
