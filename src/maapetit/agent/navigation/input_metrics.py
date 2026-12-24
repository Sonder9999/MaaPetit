"""Viewport metrics, capture coordinate clamping, and camera motion pacing."""
from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, replace
import math
import numbers
import os
import random
from typing import TypedDict

DEFAULT_CAPTURE_BOUNDS = (1279, 719)
HUMANIZE_ENV_VAR = "MAAPETIT_HUMANIZE_MOUSE"
DEFAULT_MOUSE_MOTION_SPEED = "instant"


@dataclass(frozen=True)
class Uv:
    """Normalized viewport coordinate in [0.0, 1.0]."""

    x: float
    y: float


@dataclass(frozen=True)
class UvRect:
    """Normalized viewport rectangle with exclusive right/bottom edges."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class ScreenBounds:
    """Physical screen rectangle `(left, top, right, bottom)` with exclusive right/bottom."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def inset(self, margin_px: int) -> ScreenBounds:
        pad = max(0, int(margin_px))
        if pad > 0 and self.width > pad * 2 + 16 and self.height > pad * 2 + 16:
            return ScreenBounds(
                self.left + pad,
                self.top + pad,
                self.right - pad,
                self.bottom - pad,
            )
        return self

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


@dataclass(frozen=True)
class NormalizedViewport:
    """Physical client viewport metadata for normalized-to-screen coordinate mapping."""

    screen_x: int
    screen_y: int
    width: int
    height: int
    dpi: int = 96
    revision: int = 0

    @property
    def is_valid(self) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and self.dpi > 0
            and self.revision >= 0
        )

    def to_screen(self, point: Uv) -> tuple[int, int]:
        if not self.is_valid or not math.isfinite(point.x) or not math.isfinite(point.y):
            raise ValueError("Invalid viewport or normalized coordinate.")
        px = max(0, min(self.width - 1, round(point.x * self.width)))
        py = max(0, min(self.height - 1, round(point.y * self.height)))
        return (self.screen_x + px, self.screen_y + py)

    def try_client_rect(self, roi: UvRect) -> tuple[int, int, int, int] | None:
        if not self.is_valid or not _valid_uv_rect(roi):
            return None
        left = math.floor(max(0.0, min(1.0, roi.left)) * self.width)
        top = math.floor(max(0.0, min(1.0, roi.top)) * self.height)
        right = math.ceil(max(0.0, min(1.0, roi.right)) * self.width)
        bottom = math.ceil(max(0.0, min(1.0, roi.bottom)) * self.height)
        if left >= right or top >= bottom:
            return None
        return (left, top, right, bottom)

    def matches_cursor(
        self,
        target: Uv,
        actual: tuple[int, int],
        tolerance: float = 0.003,
    ) -> bool:
        if not self.is_valid or not math.isfinite(tolerance) or tolerance < 0.0:
            return False
        if not (0.0 <= target.x <= 1.0 and 0.0 <= target.y <= 1.0):
            return False
        expected_x, expected_y = self.to_screen(target)
        local_x = actual[0] - self.screen_x
        local_y = actual[1] - self.screen_y
        if not (0 <= local_x < self.width and 0 <= local_y < self.height):
            return False
        return (
            abs(actual[0] - expected_x) <= self.width * tolerance
            and abs(actual[1] - expected_y) <= self.height * tolerance
        )


def _valid_uv_rect(roi: UvRect) -> bool:
    coords = (roi.left, roi.top, roi.right, roi.bottom)
    return all(math.isfinite(c) for c in coords) and roi.left < roi.right and roi.top < roi.bottom


@dataclass(frozen=True)
class ScreenMetricProfile:
    """Resolution-adapted camera and cursor metric profile."""

    profile_id: str
    base_width: int
    base_height: int
    base_dpi: int
    dx_per_width_per_deg: float
    step_dx_per_width: float
    step_dy_per_height: float
    yaw_sign: int = 1
    yaw_interval_ms: float = 8.0
    pitch_interval_ms: float = 23.0
    cursor_tolerance: float = 0.003
    click_hold_ms: float = 55.0

    @classmethod
    def cn_2k(cls) -> ScreenMetricProfile:
        return cls(
            profile_id="CN-0.2",
            base_width=2560,
            base_height=1440,
            base_dpi=144,
            dx_per_width_per_deg=0.00728537,
            step_dx_per_width=0.0078125,
            step_dy_per_height=0.018,
        )

    @classmethod
    def for_viewport(cls, viewport: NormalizedViewport) -> ScreenMetricProfile:
        base = cls.cn_2k()
        if not viewport.is_valid:
            return base
        if (
            viewport.width == base.base_width
            and viewport.height == base.base_height
            and viewport.dpi == base.base_dpi
        ):
            return base
        raw_dx_per_deg = base.dx_per_width_per_deg * base.base_width
        raw_step_dx = base.step_dx_per_width * base.base_width
        raw_step_dy = base.step_dy_per_height * base.base_height
        return replace(
            base,
            profile_id=f"CN-0.2-{viewport.width}x{viewport.height}",
            base_width=viewport.width,
            base_height=viewport.height,
            base_dpi=viewport.dpi,
            dx_per_width_per_deg=raw_dx_per_deg / viewport.width,
            step_dx_per_width=raw_step_dx / viewport.width,
            step_dy_per_height=raw_step_dy / viewport.height,
        )

    def requires_recalibration(
        self,
        viewport: NormalizedViewport,
        observed: ScreenMetricProfile,
    ) -> bool:
        return (
            not viewport.is_valid
            or viewport.width != self.base_width
            or viewport.height != self.base_height
            or viewport.dpi != self.base_dpi
            or self != observed
        )


def positive_int_dim(value: object) -> int | None:
    if type(value) is int:
        return value if value > 0 else None
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        iv = int(value)
        return iv if iv > 0 else None
    return None


def bounds_from_size(size: object) -> tuple[int, int] | None:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        return None
    fw = positive_int_dim(size[0])
    fh = positive_int_dim(size[1])
    if fw is None or fh is None:
        return None
    return (max(1, fw) - 1, max(1, fh) - 1)


def resolve_capture_bounds(
    controller: object,
    frame_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Return inclusive `(max_x, max_y)` bounds in the controller's capture coordinate space."""
    bounds = bounds_from_size(frame_size)
    if bounds is not None:
        return bounds

    try:
        ctrl_size = getattr(controller, "frame_size", None)
    except Exception:
        ctrl_size = None
    bounds = bounds_from_size(ctrl_size)
    if bounds is not None:
        return bounds

    try:
        cached = getattr(controller, "cached_image", None)
    except Exception:
        cached = None
    shape = getattr(cached, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 2:
        fh = positive_int_dim(shape[0])
        fw = positive_int_dim(shape[1])
        if fw is not None and fh is not None:
            return (max(1, fw) - 1, max(1, fh) - 1)

    return DEFAULT_CAPTURE_BOUNDS


def clamp_point(x: int, y: int, bounds: tuple[int, int]) -> tuple[int, int]:
    max_x, max_y = bounds
    return (max(0, min(max_x, int(x))), max(0, min(max_y, int(y))))


class MotionProfile(TypedDict):
    min_dist: float
    max_steps: int
    step_span: float
    interval: float
    jitter: float
    pixel_jitter: int


MOUSE_MOTION_PRESETS: dict[str, MotionProfile | None] = {
    "instant": None,
    "brisk": {
        "min_dist": 9.0,
        "max_steps": 10,
        "step_span": 24.0,
        "interval": 0.006,
        "jitter": 0.003,
        "pixel_jitter": 1,
    },
    "natural": {
        "min_dist": 9.0,
        "max_steps": 16,
        "step_span": 16.0,
        "interval": 0.009,
        "jitter": 0.004,
        "pixel_jitter": 1,
    },
    "relaxed": {
        "min_dist": 7.0,
        "max_steps": 22,
        "step_span": 11.0,
        "interval": 0.013,
        "jitter": 0.006,
        "pixel_jitter": 1,
    },
}

_ENV_SPEED_ALIASES = {"0": "instant", "1": "natural"}


def ease_in_out(u: float) -> float:
    """Smoothstep: zero velocity at both ends."""
    return u * u * (3.0 - 2.0 * u)


def resolve_motion_profile(
    explicit: bool | str | None,
    session: object | None,
) -> MotionProfile | None:
    """Resolve active named speed to its step-profile (or None for instant)."""
    if isinstance(explicit, bool):
        speed = "natural" if explicit else "instant"
    elif isinstance(explicit, str):
        speed = explicit.strip().lower()
    else:
        raw = os.environ.get(HUMANIZE_ENV_VAR)
        env_speed = (
            _ENV_SPEED_ALIASES.get(raw, raw.strip().lower() if raw else None)
            if raw is not None
            else None
        )
        if env_speed is not None:
            speed = env_speed
        elif session is not None:
            speed = str(getattr(session, "mouse_motion_speed", DEFAULT_MOUSE_MOTION_SPEED))
        else:
            speed = DEFAULT_MOUSE_MOTION_SPEED
    return MOUSE_MOTION_PRESETS.get(speed, MOUSE_MOTION_PRESETS[DEFAULT_MOUSE_MOTION_SPEED])


def humanized_motion_steps(
    dx: int,
    dy: int,
    profile: MotionProfile,
) -> Generator[tuple[int, int, float]]:
    """Split one relative-move delta into an eased burst whose sum reconciles to `(dx, dy)`."""
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < profile["min_dist"]:
        yield dx, dy, 0.0
        return
    steps = max(3, min(profile["max_steps"], round(dist / profile["step_span"])))
    pixel_jitter = profile["pixel_jitter"]
    interval, jitter = profile["interval"], profile["jitter"]
    sent_x = sent_y = 0
    for i in range(1, steps + 1):
        if i == steps:
            step_dx = dx - sent_x
            step_dy = dy - sent_y
        else:
            frac = ease_in_out(i / steps)
            step_dx = round(dx * frac) - sent_x
            step_dy = round(dy * frac) - sent_y
            if pixel_jitter and abs(step_dx) >= 2:
                step_dx += random.choice((-pixel_jitter, 0, 0, pixel_jitter))
            if pixel_jitter and abs(step_dy) >= 2:
                step_dy += random.choice((-pixel_jitter, 0, 0, pixel_jitter))
        sent_x += step_dx
        sent_y += step_dy
        delay = max(0.0, interval + random.uniform(-jitter, jitter)) if i < steps else 0.0
        yield int(step_dx), int(step_dy), delay
