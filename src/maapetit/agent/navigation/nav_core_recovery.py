"""Ground optical-flow collision detection and recovery policy for Nav V2."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import cv2
import numpy as np

from .nav_core_types import BlockScope, CellId, Contact, KeyMask, MotionPhase, Suppression

_RIGHT_ROI: tuple[float, float, float, float] = (0.57031, 0.32639, 0.79297, 0.66667)
_LEFT_ROI: tuple[float, float, float, float] = (0.20703, 0.32639, 0.42969, 0.66667)
_GRID_COLS = 4
_GRID_ROWS = 2


class FlowState(str, Enum):
    UNRELIABLE = "unreliable"
    STARTUP = "startup"
    FREE = "free"
    SLIDING = "sliding"
    BLOCKED = "blocked"
    STUCK = "stuck"


@dataclass(frozen=True, slots=True)
class GroundFlowSample:
    dx_norm: float
    dy_norm: float
    valid_blocks: int
    mean_response: float
    reliable: bool


@dataclass(frozen=True, slots=True)
class CollisionObservation:
    state: FlowState
    forward_flow: float
    lateral_flow: float
    cum_lateral: float
    low_flow_streak: int
    slide_streak: int


@dataclass(frozen=True, slots=True)
class RecoveryDecision:
    should_replan: bool
    request_map_fix: bool
    backoff_keys: KeyMask
    backoff_ms: float
    contact: Contact | None
    abort: bool = False
    reason: str = ""


class GroundFlowEstimator:
    """16-block Hanning-windowed phase-correlation optical flow estimator on static ground ROIs."""

    def __init__(
        self,
        *,
        min_valid_blocks: int = 8,
        min_texture_stddev: float = 6.0,
        min_phase_response: float = 0.15,
    ) -> None:
        self._min_valid_blocks = min_valid_blocks
        self._min_texture_stddev = min_texture_stddev
        self._min_phase_response = min_phase_response
        self._window_cache: dict[tuple[int, int], np.ndarray[Any, Any]] = {}

    def estimate(self, prev_bgr: np.ndarray[Any, Any], curr_bgr: np.ndarray[Any, Any]) -> GroundFlowSample:
        """Compute normalized ground displacement (dx_norm, dy_norm) between two BGR frames."""
        if prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim < 2:
            return GroundFlowSample(0.0, 0.0, 0, 0.0, False)
        prev_g = self._to_gray_f32(prev_bgr)
        curr_g = self._to_gray_f32(curr_bgr)
        h, w = prev_g.shape
        boxes = self._build_blocks(w, h)
        dxs: list[float] = []
        dys: list[float] = []
        responses: list[float] = []
        for x0, y0, x1, y1 in boxes:
            res = self._correlate_block(prev_g[y0:y1, x0:x1], curr_g[y0:y1, x0:x1])
            if res is None:
                continue
            dx, dy, resp = res
            dxs.append(dx / float(w))
            dys.append(dy / float(h))
            responses.append(resp)
        valid = len(dxs)
        if valid < self._min_valid_blocks:
            mean_r = float(np.mean(responses)) if responses else 0.0
            return GroundFlowSample(0.0, 0.0, valid, mean_r, False)
        return GroundFlowSample(
            dx_norm=float(np.median(dxs)),
            dy_norm=float(np.median(dys)),
            valid_blocks=valid,
            mean_response=float(np.mean(responses)),
            reliable=True,
        )

    def _correlate_block(
        self,
        a: np.ndarray[Any, Any],
        b: np.ndarray[Any, Any],
    ) -> tuple[float, float, float] | None:
        bh, bw = a.shape
        if bh < 16 or bw < 16:
            return None
        if float(np.std(a)) < self._min_texture_stddev or float(np.std(b)) < self._min_texture_stddev:
            return None
        win = self._get_window(bw, bh)
        (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
        if not math.isfinite(sx) or not math.isfinite(sy) or resp < self._min_phase_response:
            return None
        if bw % 2 == 1:
            sx -= 0.5
        if bh % 2 == 1:
            sy -= 0.5
        return float(sx), float(sy), float(resp)

    def _get_window(self, bw: int, bh: int) -> np.ndarray[Any, Any]:
        key = (bw, bh)
        win = self._window_cache.get(key)
        if win is None:
            win = cv2.createHanningWindow((bw, bh), cv2.CV_32F)
            self._window_cache[key] = win
        return win

    @staticmethod
    def _to_gray_f32(img: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return gray.astype(np.float32, copy=False)

    @staticmethod
    def _build_blocks(w: int, h: int) -> list[tuple[int, int, int, int]]:
        boxes: list[tuple[int, int, int, int]] = []
        for rx0, ry0, rx1, ry1 in (_RIGHT_ROI, _LEFT_ROI):
            x0, x1 = int(round(rx0 * w)), int(round(rx1 * w))
            y0, y1 = int(round(ry0 * h)), int(round(ry1 * h))
            cw = max(1, (x1 - x0) // _GRID_COLS)
            ch = max(1, (y1 - y0) // _GRID_ROWS)
            for r in range(_GRID_ROWS):
                for c in range(_GRID_COLS):
                    bx0 = x0 + c * cw
                    by0 = y0 + r * ch
                    boxes.append((bx0, by0, min(x1, bx0 + cw), min(y1, by0 + ch)))
        return boxes


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    startup_grace_s: float = 0.40
    low_forward_ratio: float = 0.20
    min_cruise_fwd: float = 0.015
    min_slide_lat: float = 0.012
    max_free_lat: float = 0.010
    min_low_flow: int = 4
    min_slide: int = 3
    stuck_threshold: int = 8
    max_cum_slide: float = 0.09


class CollisionClassifier:
    """Classifies ground optical flow into FREE / SLIDING / BLOCKED / STUCK without mutating yaw."""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self._cfg = config or ClassifierConfig()
        self._cruise_fwd = self._cfg.min_cruise_fwd
        self._low_streak = 0
        self._slide_streak = 0
        self._cum_lat = 0.0

    def reset(self) -> None:
        self._cruise_fwd = self._cfg.min_cruise_fwd
        self._low_streak = 0
        self._slide_streak = 0
        self._cum_lat = 0.0

    def update(
        self,
        sample: GroundFlowSample,
        expected_dir_xy: tuple[float, float],
        elapsed_s: float,
        suppression: Suppression = Suppression.NONE,
    ) -> CollisionObservation:
        """Update classifier state from one GroundFlowSample."""
        if suppression != Suppression.NONE or not sample.reliable:
            return self._obs(FlowState.UNRELIABLE, 0.0, 0.0)
        if elapsed_s < self._cfg.startup_grace_s:
            return self._obs(FlowState.STARTUP, 0.0, 0.0)
        fwd, lat = self._project_flow(sample, expected_dir_xy)
        return self._classify_step(fwd, lat)

    def _classify_step(self, fwd: float, lat: float) -> CollisionObservation:
        threshold = max(self._cfg.min_cruise_fwd * self._cfg.low_forward_ratio, self._cruise_fwd * self._cfg.low_forward_ratio)
        if fwd < threshold:
            self._low_streak += 1
        else:
            self._low_streak = 0
            self._cruise_fwd = 0.8 * self._cruise_fwd + 0.2 * fwd
        if abs(lat) >= self._cfg.min_slide_lat:
            self._slide_streak += 1
            self._cum_lat += abs(lat)
        elif abs(lat) <= self._cfg.max_free_lat:
            self._slide_streak = 0
        state = self._resolve_state()
        return self._obs(state, fwd, lat)

    def _resolve_state(self) -> FlowState:
        if self._low_streak >= self._cfg.stuck_threshold:
            return FlowState.STUCK
        if self._low_streak >= self._cfg.min_low_flow:
            return FlowState.BLOCKED
        if self._slide_streak >= self._cfg.min_slide or self._cum_lat >= self._cfg.max_cum_slide:
            return FlowState.SLIDING
        return FlowState.FREE

    def _obs(self, state: FlowState, fwd: float, lat: float) -> CollisionObservation:
        return CollisionObservation(
            state=state,
            forward_flow=fwd,
            lateral_flow=lat,
            cum_lateral=self._cum_lat,
            low_flow_streak=self._low_streak,
            slide_streak=self._slide_streak,
        )

    @staticmethod
    def _project_flow(
        sample: GroundFlowSample,
        expected_dir_xy: tuple[float, float],
    ) -> tuple[float, float]:
        ux, uy = expected_dir_xy
        norm = math.hypot(ux, uy)
        if norm < 1e-8:
            return 0.0, 0.0
        ux, uy = ux / norm, uy / norm
        # Moving forward shifts ground texture opposite to motion vector
        fx, fy = -sample.dx_norm, -sample.dy_norm
        fwd = fx * ux + fy * uy
        lat = -fx * uy + fy * ux
        return fwd, lat


class RecoveryPolicy:
    """Translates collision observations into obstacle contacts, backoff keys, and replanning."""

    def __init__(
        self,
        *,
        max_consecutive_recoveries: int = 3,
        temp_block_ttl_ms: int = 30_000,
        backoff_ms: float = 280.0,
    ) -> None:
        self._max_recoveries = max_consecutive_recoveries
        self._ttl_ms = temp_block_ttl_ms
        self._backoff_ms = backoff_ms
        self._count = 0

    def reset(self) -> None:
        self._count = 0

    def decide(
        self,
        obs: CollisionObservation,
        hit_cell: CellId,
        active_keys: KeyMask,
        now_ms: int,
    ) -> RecoveryDecision:
        if obs.state in (FlowState.FREE, FlowState.STARTUP, FlowState.UNRELIABLE):
            return RecoveryDecision(False, False, KeyMask.NONE, 0.0, None)
        self._count += 1
        if self._count > self._max_recoveries:
            return RecoveryDecision(False, True, KeyMask.NONE, 0.0, None, abort=True, reason="max_recoveries_exceeded")
        is_slide = obs.state == FlowState.SLIDING
        contact = Contact(
            hit=hit_cell,
            radius=0 if is_slide else 1,
            scope=BlockScope.SWEEP,
            expires_at_ms=now_ms + self._ttl_ms,
            evidence_id=f"flow:{obs.state.value}:{now_ms}",
            soft_seconds=2.5 if is_slide else None,
        )
        return RecoveryDecision(
            should_replan=True,
            request_map_fix=obs.state in (FlowState.BLOCKED, FlowState.STUCK),
            backoff_keys=self._opposite_keys(active_keys),
            backoff_ms=self._backoff_ms if not is_slide else 140.0,
            contact=contact,
            reason=obs.state.value,
        )

    @staticmethod
    def _opposite_keys(keys: KeyMask) -> KeyMask:
        out = KeyMask.NONE
        if keys & KeyMask.W:
            out |= KeyMask.S
        if keys & KeyMask.S:
            out |= KeyMask.W
        if keys & KeyMask.A:
            out |= KeyMask.D
        if keys & KeyMask.D:
            out |= KeyMask.A
        return out


def phase_for_flow_state(state: FlowState) -> MotionPhase:
    if state == FlowState.SLIDING:
        return MotionPhase.SLIDING
    if state in (FlowState.BLOCKED, FlowState.STUCK):
        return MotionPhase.BLOCKED
    return MotionPhase.MOVING
