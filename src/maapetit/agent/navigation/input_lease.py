"""Thread-safe input ownership ledger, lease contracts, and zeroing invariants."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
import itertools
import threading
import time as wall_time
from typing import Literal, TypeVar

from .models import NavigationError

DeviceKind = Literal["keyboard", "mouse"]
_T = TypeVar("_T")

_MAX_RECEIPTS = 4096
_DEFAULT_RELEASE_DEADLINE_MS = 2000
_MAX_DEADLINE_MS = 1 << 62


class InputLeaseStatus(StrEnum):
    HELD = "held"
    DOWN_SUBMITTED = "down_submitted"
    UP_SUBMITTED = "up_submitted"
    DISCHARGED_BY_PRIOR_RECEIPT = "discharged_by_prior_receipt"
    DEFERRED_HELD = "deferred_held"
    DEFERRED_UNKNOWN = "deferred_unknown"
    FAILED = "failed"
    RETRY_WAITING = "retry_waiting"
    EXHAUSTED_UNRESOLVED = "exhausted_unresolved"
    DEADLINE_EXCEEDED_UNRESOLVED = "deadline_exceeded_unresolved"
    TARGET_GONE_UNRESOLVED = "target_gone_unresolved"
    STALE_LEASE = "stale_lease"
    ADMISSION_CLOSED = "admission_closed"
    HOOK_UNAVAILABLE = "hook_unavailable"


class InputPhysicalState(StrEnum):
    UNKNOWN = "unknown"
    NO_DOWN_SEEN = "no_down_seen"
    HELD = "held"
    RELEASED = "released"


@dataclass(frozen=True)
class InputPhysicalObservation:
    epoch: int
    available: bool
    state: InputPhysicalState


@dataclass(frozen=True)
class InputRoute:
    kind: str
    window_hwnd: int | None = None


@dataclass(frozen=True)
class InputCommand:
    code: int
    is_down: bool
    device: DeviceKind = "keyboard"
    lease_id: int = 0
    extended: bool = False


@dataclass(frozen=True)
class InputLeaseReceipt:
    lease_id: int
    owner_id: int
    status: InputLeaseStatus
    sequence: int
    monotonic_ms: int
    attempts: int = 0
    error_code: int = 0

    @property
    def completed(self) -> bool:
        return self.status in (
            InputLeaseStatus.UP_SUBMITTED,
            InputLeaseStatus.DISCHARGED_BY_PRIOR_RECEIPT,
        )


@dataclass(frozen=True)
class InputSubmission:
    submitted_count: int
    error_code: int = 0
    deferred: bool = False
    receipts: tuple[InputLeaseReceipt, ...] = ()


@dataclass(frozen=True)
class OwnedInputSnapshot:
    owner_id: int
    owner_name: str
    code: int
    device: DeviceKind
    lease_id: int
    status: InputLeaseStatus
    attempts: int
    route: InputRoute
    down_sequence: int
    release_deferred: bool = False
    last_error: int = 0


@dataclass(frozen=True)
class InputInFlight:
    lease_id: int
    owner_id: int
    command: InputCommand
    route: InputRoute
    started_ms: int
    sequence: int


@dataclass(frozen=True)
class InputRegistrySnapshot:
    closing: bool
    deadline_ms: int
    leases: tuple[OwnedInputSnapshot, ...]
    in_flight: tuple[InputInFlight, ...]
    completed_receipts: tuple[InputLeaseReceipt, ...]
    acknowledged_count: int = 0

    def owner_counts(self, owner_id: int | None = None) -> tuple[int, int, int]:
        """Return `(owned_keys, owned_buttons, in_flight)` for one owner or globally."""
        leases = (
            self.leases
            if owner_id is None
            else tuple(item for item in self.leases if item.owner_id == owner_id)
        )
        in_flight = (
            self.in_flight
            if owner_id is None
            else tuple(item for item in self.in_flight if item.owner_id == owner_id)
        )
        owned_keys = sum(1 for item in leases if item.device == "keyboard")
        owned_buttons = sum(1 for item in leases if item.device == "mouse")
        return (owned_keys, owned_buttons, len(in_flight))


class InputBusyError(NavigationError):
    """Raised when an exclusive input session cannot be acquired."""


class InputAdmissionClosedError(NavigationError):
    """Raised when attempting new input after admission has been closed."""


class InputReleaseFault(NavigationError):
    """Raised when an owned input session fails its exit zeroing invariant."""


class InputOwner:
    """Unique owner identity with monotonic admission closure."""

    _ids = itertools.count(1)

    def __init__(self, name: str) -> None:
        self.id: int = next(self._ids)
        self.name: str = name
        self._closing = False

    @property
    def is_closing(self) -> bool:
        return self._closing

    def close_admission(self) -> None:
        self._closing = True

    def __repr__(self) -> str:
        return f"InputOwner({self.name!r}#{self.id})"


CommandSender = Callable[[InputCommand], tuple[bool, int]]
PhysicalObserver = Callable[[InputCommand, int], InputPhysicalObservation | None]


@dataclass
class _HeldLease:
    owner: InputOwner
    command: InputCommand
    sender: CommandSender
    route: InputRoute
    epoch: int = 0
    attempts: int = 0
    max_attempts: int = 3
    interval_ms: int = 10
    deadline_ms: int = _MAX_DEADLINE_MS
    next_attempt_ms: int = 0
    last_error: int = 0
    down_sequence: int = 0
    retired_consumer: bool = False
    status: InputLeaseStatus = InputLeaseStatus.HELD

    @property
    def deferred(self) -> bool:
        return self.status in (
            InputLeaseStatus.DEFERRED_HELD,
            InputLeaseStatus.DEFERRED_UNKNOWN,
        )

    def to_snapshot(self) -> OwnedInputSnapshot:
        return OwnedInputSnapshot(
            owner_id=self.owner.id,
            owner_name=self.owner.name,
            code=self.command.code,
            device=self.command.device,
            lease_id=self.command.lease_id,
            status=self.status,
            attempts=self.attempts,
            route=self.route,
            down_sequence=self.down_sequence,
            release_deferred=self.deferred,
            last_error=self.last_error,
        )


def _default_clock_ms() -> int:
    return int(wall_time.monotonic() * 1000.0)


def _same_input(command: InputCommand, lease: _HeldLease) -> bool:
    return (
        command.device == lease.command.device
        and command.code == lease.command.code
        and command.extended == lease.command.extended
    )


class InputOwnershipRegistry:
    """Single transaction ledger tracking owned keys, mouse buttons, and in-flight ops."""

    def __init__(self, clock_ms: Callable[[], int] | None = None) -> None:
        self._clock_ms = clock_ms or _default_clock_ms
        self._lock = threading.RLock()
        self._exclusive: InputOwner | None = None
        self._held: list[_HeldLease] = []
        self._in_flight: list[InputInFlight] = []
        self._completed: dict[int, InputLeaseReceipt] = {}
        self._policies: dict[int, tuple[int, int]] = {}
        self._lease_counter = itertools.count(1)
        self._sequence = 0
        self._closing = False
        self._deadline_ms = _MAX_DEADLINE_MS
        self._acknowledged_count = 0

    @property
    def is_closing(self) -> bool:
        with self._lock:
            return self._closing

    def now_ms(self) -> int:
        return int(self._clock_ms())

    def acquire_exclusive(self, owner: InputOwner) -> None:
        with self._lock:
            if (
                self._closing
                or self._exclusive is not None
                or self._held
                or self._in_flight
            ):
                raise InputBusyError("Input ownership registry is busy or closing.")
            self._exclusive = owner

    def end_exclusive(self, owner: InputOwner) -> None:
        with self._lock:
            owned_keys, owned_buttons, in_flight = self.owned_counts(owner)
            pending_receipts = any(
                receipt.owner_id == owner.id for receipt in self._completed.values()
            )
            if (
                self._exclusive is not owner
                or owned_keys != 0
                or owned_buttons != 0
                or in_flight != 0
                or pending_receipts
            ):
                raise InputReleaseFault(
                    f"Release fault for {owner}: keys={owned_keys}, "
                    f"buttons={owned_buttons}, in_flight={in_flight}."
                )
            self.retire_owner(owner)
            self._exclusive = None

    def configure_release_policy(
        self,
        owner: InputOwner,
        attempts: int,
        interval_ms: int,
    ) -> None:
        if attempts < 1 or interval_ms < 1:
            raise ValueError("Release policy attempts and interval_ms must be >= 1.")
        with self._lock:
            self._policies[owner.id] = (int(attempts), int(interval_ms))

    def freeze_admission(self, deadline_ms: int) -> None:
        with self._lock:
            if deadline_ms < self._deadline_ms:
                self._deadline_ms = deadline_ms
            self._closing = True

    def retire_owner(self, owner: InputOwner) -> None:
        owner.close_admission()
        with self._lock:
            for lease in self._held:
                if lease.owner is owner:
                    lease.retired_consumer = True
            for lease_id in [
                lid for lid, rec in self._completed.items() if rec.owner_id == owner.id
            ]:
                self._completed.pop(lease_id, None)
                self._acknowledged_count += 1
            self._policies.pop(owner.id, None)

    def acknowledge_receipt(self, owner: InputOwner, lease_id: int) -> None:
        with self._lock:
            receipt = self._completed.get(lease_id)
            if receipt is not None and receipt.owner_id == owner.id:
                self._completed.pop(lease_id, None)
                self._acknowledged_count += 1

    def capture_snapshot(self) -> InputRegistrySnapshot:
        with self._lock:
            return InputRegistrySnapshot(
                closing=self._closing,
                deadline_ms=self._deadline_ms,
                leases=tuple(item.to_snapshot() for item in self._held),
                in_flight=tuple(self._in_flight),
                completed_receipts=tuple(self._completed.values()),
                acknowledged_count=self._acknowledged_count,
            )

    def owned_counts(self, owner: InputOwner | None = None) -> tuple[int, int, int]:
        owner_id = owner.id if owner is not None else None
        return self.capture_snapshot().owner_counts(owner_id)

    def is_held(
        self,
        code: int,
        *,
        device: DeviceKind = "keyboard",
        owner: InputOwner | None = None,
    ) -> bool:
        with self._lock:
            return any(
                item.command.device == device
                and item.command.code == code
                and (owner is None or item.owner is owner)
                for item in self._held
            )

    def submit_transient(
        self,
        owner: InputOwner,
        route: InputRoute,
        action: Callable[[], _T],
    ) -> _T:
        with self._lock:
            if self._closing or owner.is_closing:
                raise InputAdmissionClosedError("Input admission is closed.")
            if self._exclusive is not None and self._exclusive is not owner:
                raise InputBusyError("Input ownership belongs to another exclusive session.")
            entry = InputInFlight(
                lease_id=0,
                owner_id=owner.id,
                command=InputCommand(code=0, is_down=False, device="mouse"),
                route=route,
                started_ms=self.now_ms(),
                sequence=self._next_seq(),
            )
            self._in_flight.append(entry)
            try:
                return action()
            finally:
                self._in_flight.remove(entry)

    def submit_down(
        self,
        owner: InputOwner,
        command: InputCommand,
        sender: CommandSender,
        route: InputRoute | None = None,
        observer: PhysicalObserver | None = None,
    ) -> InputSubmission:
        with self._lock:
            blocked = self._check_down_admission(owner, command, observer)
            if blocked is not None:
                return self._rejected_submission(owner, command.lease_id, blocked)
            return self._execute_down(owner, command, sender, route, observer)

    def submit_up(
        self,
        owner: InputOwner,
        command: InputCommand,
        deadline_ms: int = _MAX_DEADLINE_MS,
        observer: PhysicalObserver | None = None,
    ) -> InputSubmission:
        with self._lock:
            if command.lease_id != 0 and command.lease_id in self._completed:
                prior = self._completed[command.lease_id]
                if prior.owner_id == owner.id:
                    discharged = replace(prior, status=InputLeaseStatus.DISCHARGED_BY_PRIOR_RECEIPT)
                    return InputSubmission(submitted_count=1, receipts=(discharged,))
            lease = self._find_owned_lease(owner, command)
            if lease is None:
                if command.lease_id != 0:
                    return self._rejected_submission(
                        owner, command.lease_id, InputLeaseStatus.STALE_LEASE
                    )
                receipt = InputLeaseReceipt(
                    lease_id=0,
                    owner_id=owner.id,
                    status=InputLeaseStatus.DISCHARGED_BY_PRIOR_RECEIPT,
                    sequence=self._next_seq(),
                    monotonic_ms=self.now_ms(),
                )
                return InputSubmission(submitted_count=1, receipts=(receipt,))
            return self._execute_up(owner, lease, deadline_ms, observer)

    def release_owned(
        self,
        owner: InputOwner,
        *,
        deadline_ms: int = _MAX_DEADLINE_MS,
        observer: PhysicalObserver | None = None,
    ) -> int:
        return self._release_matching(owner, deadline_ms=deadline_ms, observer=observer)

    def release_all(
        self,
        *,
        deadline_ms: int = _MAX_DEADLINE_MS,
        observer: PhysicalObserver | None = None,
    ) -> int:
        return self._release_matching(None, deadline_ms=deadline_ms, observer=observer)

    def _release_matching(
        self,
        owner: InputOwner | None,
        *,
        deadline_ms: int,
        observer: PhysicalObserver | None,
    ) -> int:
        with self._lock:
            targets = [
                lease
                for lease in reversed(self._held)
                if owner is None or lease.owner is owner
            ]
            released = 0
            for lease in targets:
                up_cmd = replace(lease.command, is_down=False)
                sub = self.submit_up(
                    lease.owner,
                    up_cmd,
                    deadline_ms=deadline_ms,
                    observer=observer,
                )
                if sub.submitted_count == 1:
                    released += 1
            return released

    def _check_down_admission(
        self,
        owner: InputOwner,
        command: InputCommand,
        observer: PhysicalObserver | None,
    ) -> InputLeaseStatus | None:
        if any(_same_input(command, existing) for existing in self._held):
            return InputLeaseStatus.STALE_LEASE
        if (
            self._closing
            or owner.is_closing
            or (self._exclusive is not None and self._exclusive is not owner)
            or len(self._completed) + len(self._held) >= _MAX_RECEIPTS
        ):
            return InputLeaseStatus.ADMISSION_CLOSED
        if observer is not None:
            obs = observer(command, 0)
            if obs is not None and not obs.available:
                return InputLeaseStatus.HOOK_UNAVAILABLE
            if obs is not None and obs.state not in (
                InputPhysicalState.RELEASED,
                InputPhysicalState.NO_DOWN_SEEN,
            ):
                return InputLeaseStatus.DEFERRED_HELD
        return None

    def _execute_down(
        self,
        owner: InputOwner,
        command: InputCommand,
        sender: CommandSender,
        route: InputRoute | None,
        observer: PhysicalObserver | None,
    ) -> InputSubmission:
        lease_id = next(self._lease_counter)
        leased_cmd = replace(command, is_down=True, lease_id=lease_id)
        obs = observer(leased_cmd, 0) if observer is not None else None
        active_route = route or InputRoute("unspecified")
        attempts, interval_ms = self._policies.get(owner.id, (3, 10))
        lease = _HeldLease(
            owner=owner,
            command=leased_cmd,
            sender=sender,
            route=active_route,
            epoch=obs.epoch if obs is not None else 0,
            max_attempts=attempts,
            interval_ms=interval_ms,
        )
        flight = InputInFlight(
            lease_id=lease_id,
            owner_id=owner.id,
            command=leased_cmd,
            route=active_route,
            started_ms=self.now_ms(),
            sequence=self._next_seq(),
        )
        self._in_flight.append(flight)
        try:
            ok, err = _safe_send(sender, leased_cmd)
        finally:
            self._in_flight.remove(flight)
        now = self.now_ms()
        seq = self._next_seq()
        if ok:
            lease.down_sequence = seq
            lease.status = (
                InputLeaseStatus.DEADLINE_EXCEEDED_UNRESOLVED
                if self._closing and now >= self._deadline_ms
                else InputLeaseStatus.HELD
            )
            self._held.append(lease)
            receipt = InputLeaseReceipt(
                lease_id=lease_id,
                owner_id=owner.id,
                status=InputLeaseStatus.DOWN_SUBMITTED,
                sequence=seq,
                monotonic_ms=now,
            )
            return InputSubmission(submitted_count=1, receipts=(receipt,))
        status = (
            InputLeaseStatus.ADMISSION_CLOSED
            if self._closing
            else InputLeaseStatus.FAILED
        )
        receipt = InputLeaseReceipt(
            lease_id=lease_id,
            owner_id=owner.id,
            status=status,
            sequence=seq,
            monotonic_ms=now,
            error_code=err,
        )
        return InputSubmission(submitted_count=0, error_code=err or 170, receipts=(receipt,))

    def _execute_up(
        self,
        owner: InputOwner,
        lease: _HeldLease,
        deadline_ms: int,
        observer: PhysicalObserver | None,
    ) -> InputSubmission:
        blocked = self._check_up_preconditions(lease, deadline_ms, observer)
        if blocked is not None:
            lease.status = blocked
            deferred = blocked in (
                InputLeaseStatus.DEFERRED_HELD,
                InputLeaseStatus.DEFERRED_UNKNOWN,
            )
            return self._rejected_submission(
                owner, lease.command.lease_id, blocked, deferred=deferred
            )
        up_cmd = replace(lease.command, is_down=False)
        lease.attempts += 1
        lease.next_attempt_ms = self.now_ms() + lease.interval_ms
        flight = InputInFlight(
            lease_id=lease.command.lease_id,
            owner_id=owner.id,
            command=up_cmd,
            route=lease.route,
            started_ms=self.now_ms(),
            sequence=self._next_seq(),
        )
        self._in_flight.append(flight)
        try:
            ok, err = _safe_send(lease.sender, up_cmd)
        finally:
            self._in_flight.remove(flight)
        return self._finish_up(owner, lease, ok, err)

    def _check_up_preconditions(
        self,
        lease: _HeldLease,
        deadline_ms: int,
        observer: PhysicalObserver | None,
    ) -> InputLeaseStatus | None:
        now = self.now_ms()
        if lease.deadline_ms == _MAX_DEADLINE_MS:
            lease.deadline_ms = now + _DEFAULT_RELEASE_DEADLINE_MS
        effective_deadline = min(lease.deadline_ms, deadline_ms, self._deadline_ms)
        if now >= effective_deadline:
            return InputLeaseStatus.DEADLINE_EXCEEDED_UNRESOLVED
        if lease.attempts >= lease.max_attempts:
            return InputLeaseStatus.EXHAUSTED_UNRESOLVED
        if now < lease.next_attempt_ms:
            return InputLeaseStatus.RETRY_WAITING
        if observer is not None:
            obs = observer(replace(lease.command, is_down=False), lease.epoch)
            if obs is not None and (not obs.available or obs.state == InputPhysicalState.UNKNOWN):
                return InputLeaseStatus.DEFERRED_UNKNOWN
            if obs is not None and obs.state == InputPhysicalState.HELD:
                return InputLeaseStatus.DEFERRED_HELD
        return None

    def _finish_up(
        self,
        owner: InputOwner,
        lease: _HeldLease,
        ok: bool,
        err: int,
    ) -> InputSubmission:
        now = self.now_ms()
        seq = self._next_seq()
        if ok:
            self._held.remove(lease)
            receipt = InputLeaseReceipt(
                lease_id=lease.command.lease_id,
                owner_id=owner.id,
                status=InputLeaseStatus.UP_SUBMITTED,
                sequence=seq,
                monotonic_ms=now,
                attempts=lease.attempts,
            )
            if lease.retired_consumer:
                self._acknowledged_count += 1
            else:
                self._completed[lease.command.lease_id] = receipt
            return InputSubmission(submitted_count=1, receipts=(receipt,))
        status = (
            InputLeaseStatus.TARGET_GONE_UNRESOLVED
            if err == 1400
            else (
                InputLeaseStatus.EXHAUSTED_UNRESOLVED
                if lease.attempts >= lease.max_attempts
                else InputLeaseStatus.FAILED
            )
        )
        lease.status = status
        lease.last_error = err
        receipt = InputLeaseReceipt(
            lease_id=lease.command.lease_id,
            owner_id=owner.id,
            status=status,
            sequence=seq,
            monotonic_ms=now,
            attempts=lease.attempts,
            error_code=err,
        )
        return InputSubmission(submitted_count=0, error_code=err or 170, receipts=(receipt,))

    def _find_owned_lease(
        self,
        owner: InputOwner,
        command: InputCommand,
    ) -> _HeldLease | None:
        for lease in self._held:
            if lease.owner is not owner:
                continue
            if command.lease_id != 0:
                if lease.command.lease_id == command.lease_id:
                    return lease
            elif _same_input(command, lease):
                return lease
        return None

    def _rejected_submission(
        self,
        owner: InputOwner,
        lease_id: int,
        status: InputLeaseStatus,
        *,
        deferred: bool = False,
    ) -> InputSubmission:
        receipt = InputLeaseReceipt(
            lease_id=lease_id,
            owner_id=owner.id,
            status=status,
            sequence=self._next_seq(),
            monotonic_ms=self.now_ms(),
        )
        return InputSubmission(
            submitted_count=0,
            error_code=0 if deferred else 170,
            deferred=deferred,
            receipts=(receipt,),
        )

    def _next_seq(self) -> int:
        self._sequence += 1
        return self._sequence


def _safe_send(sender: CommandSender, command: InputCommand) -> tuple[bool, int]:
    try:
        return sender(command)
    except Exception:
        return (False, 31)
