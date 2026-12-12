"""Pure audio-vision dual-channel fusion and per-round fallback arbitration.

Completely decoupled from Windows COM/WASAPI and OpenCV so it can be unit-tested
offline on both Linux CI and Windows with mock PCM chunks and simulated vision
events.

Arbitration policy per LISTEN bar:
1. High-confidence audio priority: when audio packets are fresh, bar energy is
   above the silence floor, detected audio cues meet confidence thresholds, and
   timing/ordering is consistent, use the audio notes and timestamps directly
   (preserving consecutive identical keys such as ``W-W-W`` and late-bar beats).
2. Per-round real-time vision fallback: if a single bar is silent (e.g. user
   muted the game), stalled/dropped, or below confidence threshold, immediately
   fall back to the vision-parsed notes for THAT bar only without degrading
   subsequent bars.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
import threading
from typing import Protocol

import numpy as np

from maapetit.agent.rhythm_audio_capture import AudioFrameChunk

VALID_RHYTHM_KEYS: frozenset[str] = frozenset({"A", "W", "D"})


class NoteLike(Protocol):
    """Minimal note interface shared with ``rhythm_vision.RhythmNote``."""

    @property
    def offset(self) -> float: ...

    @property
    def key(self) -> str: ...

    @property
    def kind(self) -> str: ...


@dataclass(frozen=True)
class FusedNote:
    """Arbitrated note scheduled for PLAY bar execution."""

    offset: float  # seconds after LISTEN bar start
    key: str  # "A" | "W" | "D"
    kind: str  # "AUDIO" | "POSE" | "RETRIG"


@dataclass(frozen=True)
class AudioCue:
    """Single audio-channel cue detected during a rhythm session."""

    timestamp: float  # monotonic seconds
    key: str  # "A" | "W" | "D"
    confidence: float  # 0.0 .. 1.0
    kind: str = "AUDIO"


@dataclass(frozen=True)
class AudioBarHealth:
    """Audio stream health summary over one LISTEN bar."""

    packet_count: int
    non_silent_packets: int
    rms: float
    last_packet_ts: float | None
    stalled: bool


@dataclass(frozen=True)
class FusionConfig:
    """Thresholds for per-round audio-vision arbitration."""

    min_audio_confidence: float = 0.55
    min_note_confidence: float = 0.48
    min_bar_rms: float = 1e-4
    max_stall_sec: float = 1.2
    start_skip_ratio: float = 0.050
    start_skip_max_sec: float = 0.11
    end_margin_ratio: float = 0.025
    end_margin_max_sec: float = 0.05
    # Deduplicate sub-45ms acoustic bounce while preserving rapid 170 BPM 16th-note
    # repeats (~88ms) and 8th-note repeats (~176ms) such as W-W-W.
    min_same_key_dedup_sec: float = 0.045
    max_notes_per_bar: int = 8


@dataclass(frozen=True)
class RoundFusionDecision:
    """Result of arbitrating one completed LISTEN bar."""

    notes: tuple[FusedNote, ...]
    source: str  # "audio" | "vision_fallback" | "vision_only"
    audio_confidence: float
    audio_rms: float
    reason: str


class AudioCueDetectorProtocol(Protocol):
    """Optional audio cue detector fed with normalized mono float32 chunks."""

    def reset(self) -> None: ...

    def push(self, chunk: AudioFrameChunk) -> Sequence[AudioCue]: ...


class AudioRoundBuffer:
    """Thread-safe ring buffer collecting audio frame stats and cues for fusion."""

    def __init__(
        self,
        *,
        cue_detector: AudioCueDetectorProtocol | None = None,
        max_history_sec: float = 12.0,
    ) -> None:
        self._cue_detector = cue_detector
        self._max_history_sec = max(2.0, float(max_history_sec))
        self._lock = threading.Lock()
        self._frame_stats: deque[tuple[float, float, bool]] = deque()
        self._cues: deque[AudioCue] = deque()
        self._last_packet_ts: float | None = None

    def reset(self) -> None:
        with self._lock:
            self._frame_stats.clear()
            self._cues.clear()
            self._last_packet_ts = None
        if self._cue_detector is not None:
            self._cue_detector.reset()

    def push_frame(self, chunk: AudioFrameChunk) -> None:
        """Record one normalized audio chunk and run optional cue detector."""
        if chunk.samples.size > 0 and not chunk.silent:
            rms = float(np.sqrt(np.mean(np.square(chunk.samples, dtype=np.float32))))
        else:
            rms = 0.0

        produced_cues: Sequence[AudioCue] = ()
        if self._cue_detector is not None:
            produced_cues = self._cue_detector.push(chunk)

        cutoff = chunk.timestamp - self._max_history_sec
        with self._lock:
            self._last_packet_ts = chunk.timestamp
            self._frame_stats.append((chunk.timestamp, rms, chunk.silent))
            while self._frame_stats and self._frame_stats[0][0] < cutoff:
                self._frame_stats.popleft()
            for cue in produced_cues:
                self._cues.append(cue)
            while self._cues and self._cues[0].timestamp < cutoff:
                self._cues.popleft()

    def push_cue(self, cue: AudioCue) -> None:
        """Directly inject an external audio cue (e.g. from an external detector or tests)."""
        cutoff = cue.timestamp - self._max_history_sec
        with self._lock:
            self._cues.append(cue)
            while self._cues and self._cues[0].timestamp < cutoff:
                self._cues.popleft()

    def snapshot_bar(
        self,
        t_listen: float,
        t_play: float,
        *,
        max_stall_sec: float = 1.2,
    ) -> tuple[list[AudioCue], AudioBarHealth]:
        """Extract cues and stream health metrics for ``[t_listen, t_play]``."""
        with self._lock:
            cues = [
                c
                for c in self._cues
                if t_listen <= c.timestamp <= t_play
            ]
            bar_frames = [
                (ts, rms, silent)
                for (ts, rms, silent) in self._frame_stats
                if t_listen <= ts <= t_play
            ]
            last_ts = self._last_packet_ts

        packet_count = len(bar_frames)
        non_silent = sum(1 for (_, rms, silent) in bar_frames if not silent and rms > 0.0)
        if packet_count > 0:
            mean_sq = sum(rms * rms for (_, rms, _) in bar_frames) / packet_count
            bar_rms = math.sqrt(mean_sq)
        else:
            bar_rms = 0.0

        stalled = (
            last_ts is None
            or packet_count == 0
            or (t_play - last_ts) > max_stall_sec
        )
        health = AudioBarHealth(
            packet_count=packet_count,
            non_silent_packets=non_silent,
            rms=bar_rms,
            last_packet_ts=last_ts,
            stalled=stalled,
        )
        return cues, health


class RhythmAudioVisionFuser:
    """Stateless-per-round audio-vision arbitrator with rolling diagnostics."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self._config = config or FusionConfig()
        self._audio_rounds = 0
        self._vision_fallback_rounds = 0
        self._vision_only_rounds = 0

    @property
    def config(self) -> FusionConfig:
        return self._config

    @property
    def audio_rounds(self) -> int:
        return self._audio_rounds

    @property
    def vision_fallback_rounds(self) -> int:
        return self._vision_fallback_rounds

    @property
    def vision_only_rounds(self) -> int:
        return self._vision_only_rounds

    def fuse_round(
        self,
        *,
        t_listen: float,
        t_play: float,
        vision_notes: Sequence[NoteLike],
        audio_active: bool,
        audio_cues: Sequence[AudioCue] = (),
        audio_health: AudioBarHealth | None = None,
    ) -> RoundFusionDecision:
        """Arbitrate one LISTEN bar between audio cues and vision-parsed notes."""
        vision_tuple = tuple(
            FusedNote(offset=float(n.offset), key=str(n.key), kind=str(n.kind))
            for n in vision_notes
        )
        bar_rms = audio_health.rms if audio_health is not None else 0.0

        if not audio_active:
            self._vision_only_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_only",
                audio_confidence=0.0,
                audio_rms=bar_rms,
                reason="audio_disabled",
            )

        cfg = self._config
        if audio_health is None or audio_health.stalled:
            self._vision_fallback_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_fallback",
                audio_confidence=0.0,
                audio_rms=bar_rms,
                reason="audio_stalled_or_dropped",
            )

        if audio_health.non_silent_packets == 0 or audio_health.rms < cfg.min_bar_rms:
            self._vision_fallback_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_fallback",
                audio_confidence=0.0,
                audio_rms=bar_rms,
                reason="audio_bar_silent",
            )

        bar_dur = max(0.8, float(t_play - t_listen))
        start_skip = min(cfg.start_skip_max_sec, bar_dur * cfg.start_skip_ratio)
        end_margin = min(cfg.end_margin_max_sec, bar_dur * cfg.end_margin_ratio)

        valid_cues = [
            cue
            for cue in audio_cues
            if cue.key in VALID_RHYTHM_KEYS
            and (t_listen + start_skip) <= cue.timestamp <= (t_play - end_margin)
        ]
        valid_cues.sort(key=lambda c: c.timestamp)

        # Deduplicate ultra-close acoustic bounce while keeping genuine same-key repeats (W-W-W).
        deduped: list[AudioCue] = []
        for cue in valid_cues:
            if (
                deduped
                and deduped[-1].key == cue.key
                and (cue.timestamp - deduped[-1].timestamp) < cfg.min_same_key_dedup_sec
            ):
                if cue.confidence > deduped[-1].confidence:
                    deduped[-1] = cue
                continue
            deduped.append(cue)

        if not deduped:
            self._vision_fallback_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_fallback",
                audio_confidence=0.0,
                audio_rms=bar_rms,
                reason="audio_no_cues",
            )

        if len(deduped) > cfg.max_notes_per_bar:
            self._vision_fallback_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_fallback",
                audio_confidence=0.0,
                audio_rms=bar_rms,
                reason="audio_cue_burst_overflow",
            )

        confidences = [float(c.confidence) for c in deduped]
        avg_conf = sum(confidences) / len(confidences)
        min_conf = min(confidences)

        if avg_conf < cfg.min_audio_confidence or min_conf < cfg.min_note_confidence:
            self._vision_fallback_rounds += 1
            return RoundFusionDecision(
                notes=vision_tuple,
                source="vision_fallback",
                audio_confidence=avg_conf,
                audio_rms=bar_rms,
                reason="audio_low_confidence",
            )

        audio_notes = tuple(
            FusedNote(
                offset=cue.timestamp - t_listen,
                key=cue.key,
                kind=cue.kind or "AUDIO",
            )
            for cue in deduped
        )
        self._audio_rounds += 1
        return RoundFusionDecision(
            notes=audio_notes,
            source="audio",
            audio_confidence=avg_conf,
            audio_rms=bar_rms,
            reason="audio_high_confidence",
        )
