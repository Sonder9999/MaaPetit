"""Cooperative shutdown coordinator for input ownership zeroing and diagnostics."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time as wall_time
import uuid

from .input_lease import InputOwnershipRegistry


@dataclass(frozen=True)
class ShutdownParticipant:
    """A subsystem that must stop admitting input and quiesce before shutdown completes."""

    name: str
    request_stop: Callable[[int], None]
    wait_complete: Callable[[int], None]


@dataclass(frozen=True)
class ShutdownParticipantResult:
    name: str
    completed: bool
    failure: str | None = None


@dataclass(frozen=True)
class ShutdownReport:
    run_id: str
    reason: str
    deadline_ms: int
    captured_ms: int
    phase: str
    participants: tuple[ShutdownParticipantResult, ...]
    owned_keys: int
    owned_buttons: int
    in_flight: int
    errors: tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        return (
            self.owned_keys == 0
            and self.owned_buttons == 0
            and self.in_flight == 0
            and not self.errors
            and all(item.completed and item.failure is None for item in self.participants)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "reason": self.reason,
            "deadline_ms": self.deadline_ms,
            "captured_ms": self.captured_ms,
            "phase": self.phase,
            "is_clean": self.is_clean,
            "owned_keys": self.owned_keys,
            "owned_buttons": self.owned_buttons,
            "in_flight": self.in_flight,
            "participants": [asdict(item) for item in self.participants],
            "errors": list(self.errors),
        }


class ShutdownReportWriter:
    """Atomic diagnostic JSON report writer with bounded file retention."""

    _MAX_RETAINED = 10

    def __init__(self, directory: Path, *, write_only_on_issue: bool = True) -> None:
        self._directory = Path(directory)
        self._write_only_on_issue = bool(write_only_on_issue)

    def write(self, report: ShutdownReport) -> Path | None:
        if self._write_only_on_issue and report.is_clean:
            return None
        self._directory.mkdir(parents=True, exist_ok=True)
        dest = self._directory / f"input-shutdown-{report.run_id}.json"
        tmp = self._directory / f".input-shutdown-{report.run_id}-{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=True),
                encoding="utf-8",
            )
            tmp.replace(dest)
            self._prune_old(dest)
            return dest
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _prune_old(self, protected: Path) -> None:
        files = sorted(
            self._directory.glob("input-shutdown-*.json"),
            key=lambda p: p.stat().st_mtime_ns if p.exists() else 0,
            reverse=True,
        )
        for stale in files[self._MAX_RETAINED :]:
            if stale != protected:
                try:
                    stale.unlink()
                except OSError:
                    pass


def _default_clock_ms() -> int:
    return int(wall_time.monotonic() * 1000.0)


class InputShutdownCoordinator:
    """Coordinates admission freeze, input release, participant quiescing, and verification."""

    def __init__(
        self,
        registry: InputOwnershipRegistry,
        participants: Sequence[ShutdownParticipant] = (),
        *,
        report_writer: ShutdownReportWriter | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._registry = registry
        self._participants = tuple(participants)
        self._writer = report_writer
        self._clock_ms = clock_ms or _default_clock_ms
        self._run_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._report: ShutdownReport | None = None

    @property
    def published_report(self) -> ShutdownReport | None:
        with self._lock:
            return self._report

    def shutdown(self, reason: str, *, budget_ms: int = 2000) -> ShutdownReport:
        with self._lock:
            if self._report is not None:
                return self._report
            now_ms = int(self._clock_ms())
            deadline_ms = now_ms + max(50, int(budget_ms))
            errors: list[str] = []

            self._registry.freeze_admission(deadline_ms)
            self._request_participant_stops(deadline_ms, errors)
            self._release_registry_inputs(deadline_ms, errors)
            results = self._wait_participants(deadline_ms)
            self._release_registry_inputs(deadline_ms, errors)

            owned_keys, owned_buttons, in_flight = self._registry.owned_counts()
            if owned_keys != 0 or owned_buttons != 0 or in_flight != 0:
                errors.append(
                    f"Residual input state after shutdown: keys={owned_keys}, "
                    f"buttons={owned_buttons}, in_flight={in_flight}"
                )

            report = ShutdownReport(
                run_id=self._run_id,
                reason=reason,
                deadline_ms=deadline_ms,
                captured_ms=int(self._clock_ms()),
                phase="completed",
                participants=tuple(results),
                owned_keys=owned_keys,
                owned_buttons=owned_buttons,
                in_flight=in_flight,
                errors=tuple(errors),
            )
            self._persist_report(report)
            self._report = report
            return report

    def _request_participant_stops(self, deadline_ms: int, errors: list[str]) -> None:
        for participant in self._participants:
            try:
                participant.request_stop(deadline_ms)
            except Exception as exc:
                errors.append(f"{participant.name} request_stop: {type(exc).__name__}: {exc}")

    def _wait_participants(self, deadline_ms: int) -> list[ShutdownParticipantResult]:
        results: list[ShutdownParticipantResult] = []
        for participant in self._participants:
            try:
                participant.wait_complete(deadline_ms)
                results.append(ShutdownParticipantResult(participant.name, True))
            except Exception as exc:
                results.append(
                    ShutdownParticipantResult(
                        participant.name,
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
        return results

    def _release_registry_inputs(self, deadline_ms: int, errors: list[str]) -> None:
        try:
            self._registry.release_all(deadline_ms=deadline_ms)
        except Exception as exc:
            errors.append(f"Input release: {type(exc).__name__}: {exc}")

    def _persist_report(self, report: ShutdownReport) -> None:
        if self._writer is None:
            return
        try:
            self._writer.write(report)
        except Exception:
            pass
