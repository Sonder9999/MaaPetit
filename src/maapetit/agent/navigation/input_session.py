"""Owned input session with exclusive leases, focus-loss release, and exit zeroing."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
import math
import threading
import time as wall_time
import uuid

from maapetit.agent.game_keys import Binding, GameKeys
from maapetit.agent.task_control import TaskStopped, active_session

from .input_lease import (
    InputAdmissionClosedError,
    InputCommand,
    InputLeaseStatus,
    InputOwner,
    InputOwnershipRegistry,
    InputRegistrySnapshot,
    InputReleaseFault,
    InputRoute,
)
from .input_metrics import NormalizedViewport, ScreenMetricProfile, Uv
from .input_transport import InputTransport
from .models import NavigationError


@dataclass(frozen=True)
class InputGuardCheck:
    allowed: bool
    reason: str | None = None
    viewport: NormalizedViewport | None = None


@dataclass(frozen=True)
class InputSessionOptions:
    """Configuration and dependencies for an exclusive OwnedInputSession."""

    registry: InputOwnershipRegistry
    transport: InputTransport
    viewport: NormalizedViewport = field(
        default_factory=lambda: NormalizedViewport(0, 0, 1280, 720, dpi=96, revision=0)
    )
    profile: ScreenMetricProfile | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    window_hwnd: int | None = None
    bindings: GameKeys = field(default_factory=GameKeys)
    stopped: Callable[[], bool] = field(default_factory=lambda: (lambda: False))
    focus_check: Callable[[], bool] | None = None
    guard: Callable[[NormalizedViewport], InputGuardCheck] | None = None
    clock_ms: Callable[[], int] | None = None
    sleep_fn: Callable[[float], None] | None = None
    release_attempts: int = 5
    release_interval_ms: int = 10
    default_release_budget_ms: int = 2000
    focus_resume_stable_ms: int = 150


@dataclass(frozen=True)
class _ActiveLease:
    lease_id: int
    command: InputCommand


_RETRYABLE_STATUSES = frozenset(
    {
        InputLeaseStatus.HELD,
        InputLeaseStatus.FAILED,
        InputLeaseStatus.RETRY_WAITING,
        InputLeaseStatus.DEFERRED_HELD,
        InputLeaseStatus.DEFERRED_UNKNOWN,
    }
)


class OwnedKeyLease:
    """Context manager for one acquired group of keyboard/mouse leases."""

    def __init__(self, session: OwnedInputSession, leases: tuple[_ActiveLease, ...]) -> None:
        self._session = session
        self._leases = leases
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._session._release_lease_group(self._leases)

    def __enter__(self) -> OwnedKeyLease:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.release()


def _default_clock_ms() -> int:
    return int(wall_time.monotonic() * 1000.0)


class OwnedInputSession:
    """Exclusive input session enforcing exit zeroing: keys==0, buttons==0, in_flight==0."""

    def __init__(self, options: InputSessionOptions) -> None:
        if not options.viewport.is_valid:
            raise ValueError("InputSessionOptions.viewport must be valid.")
        self._options = options
        self._viewport = options.viewport
        self._profile = options.profile or ScreenMetricProfile.for_viewport(options.viewport)
        self._clock_ms = options.clock_ms or options.registry.now_ms or _default_clock_ms
        self._sleep = options.sleep_fn or wall_time.sleep
        self._owner = InputOwner(f"NavSession:{options.run_id[:12]}")
        self._kb_route = InputRoute("nav-keyboard", options.window_hwnd)
        self._mouse_route = InputRoute("nav-mouse", options.window_hwnd)
        self._gate = threading.RLock()
        self._leases: list[_ActiveLease] = []
        self._closed = False
        self._focus_paused = False
        self._stop_deadline_ms: int | None = None
        self.release_fault = False
        self.stop_reason: str | None = None

        options.registry.acquire_exclusive(self._owner)
        options.registry.configure_release_policy(
            self._owner,
            max(1, options.release_attempts),
            max(1, options.release_interval_ms),
        )
        session = active_session()
        if session is not None:
            session.register(self)

    @property
    def run_id(self) -> str:
        return self._options.run_id

    @property
    def owner(self) -> InputOwner:
        return self._owner

    @property
    def viewport(self) -> NormalizedViewport:
        return self._viewport

    @property
    def profile(self) -> ScreenMetricProfile:
        return self._profile

    @property
    def is_stopped(self) -> bool:
        return self._owner.is_closing or self._options.registry.is_closing or bool(self._options.stopped())

    @property
    def is_paused_for_focus(self) -> bool:
        check = self._options.focus_check
        return self._focus_paused or (check is not None and not check())

    @property
    def snapshot(self) -> InputRegistrySnapshot:
        return self._options.registry.capture_snapshot()

    @property
    def owned_keys(self) -> int:
        return self._options.registry.owned_counts(self._owner)[0]

    @property
    def owned_buttons(self) -> int:
        return self._options.registry.owned_counts(self._owner)[1]

    @property
    def in_flight(self) -> int:
        return self._options.registry.owned_counts(self._owner)[2]

    def __enter__(self) -> OwnedInputSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del tb
        self.close(raise_on_fault=exc_type is None)

    def release(self) -> None:
        """Release all currently held inputs without closing the session (ForegroundSession hook)."""
        with self._gate:
            if self._leases:
                self._release_leases_locked(tuple(self._leases))

    def request_stop(self, reason: str | None = None, *, deadline_ms: int | None = None) -> None:
        if reason is not None and self.stop_reason is None:
            self.stop_reason = reason
        if deadline_ms is not None:
            if self._stop_deadline_ms is None or deadline_ms < self._stop_deadline_ms:
                self._stop_deadline_ms = deadline_ms
        self._owner.close_admission()
        self.release()

    def close(self, *, raise_on_fault: bool = True) -> bool:
        """Close admission, release all held inputs, verify zeroing invariant, and end exclusive lock."""
        with self._gate:
            if self._closed:
                return not self.release_fault
            self._closed = True
            self._owner.close_admission()
            deadline = self._compute_cleanup_deadline()
            self._drain_all_locked(deadline)
            self._acknowledge_all_locked()
            clean = self._verify_and_end_exclusive_locked()
        if not clean and raise_on_fault:
            raise InputReleaseFault(
                f"OwnedInputSession exit zeroing failed: keys={self.owned_keys}, "
                f"buttons={self.owned_buttons}, in_flight={self.in_flight}."
            )
        return clean

    def wait_for_focus(self) -> None:
        check = self._options.focus_check
        if check is None or (check() and not self._focus_paused):
            return
        self._focus_paused = True
        self.release()
        stable_since: int | None = None
        required_ms = max(0, self._options.focus_resume_stable_ms)
        while True:
            self._check_stopped()
            if check():
                now = int(self._clock_ms())
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= required_ms:
                    self._focus_paused = False
                    return
            else:
                stable_since = None
            self._sleep(0.025)

    def pressed(self, actions: str | Iterable[str] | Iterable[InputCommand]) -> OwnedKeyLease:
        commands = self._resolve_commands(actions, is_down=True)
        if not commands:
            raise ValueError("No valid input actions or commands specified.")
        self.wait_for_focus()
        with self._gate:
            self._ensure_admitted()
            acquired: list[_ActiveLease] = []
            try:
                for cmd in commands:
                    acquired.append(self._submit_down_locked(cmd))
            except BaseException:
                self._release_leases_locked(tuple(acquired))
                raise
            self._leases.extend(acquired)
            return OwnedKeyLease(self, tuple(acquired))

    def hold(self, actions: str | Iterable[str] | Iterable[InputCommand], seconds: float) -> None:
        if seconds < 0.0:
            raise ValueError("Hold duration must be non-negative.")
        self.wait_for_focus()
        with self.pressed(actions) as lease:
            if seconds > 0.0:
                self._wait_hold_duration(lease, seconds)
            self._ensure_admitted()

    def click(self, target: Uv, *, button: int = 0) -> None:
        self.wait_for_focus()
        with self._gate:
            self._ensure_admitted()
            self._position_and_verify_cursor(target)
            cmd = InputCommand(code=button, is_down=True, device="mouse")
            lease = self._submit_down_locked(cmd)
            self._leases.append(lease)
            try:
                hold_s = max(0.0, self._profile.click_hold_ms / 1000.0)
                if hold_s > 0.0:
                    self._sleep(hold_s)
                self._check_stopped()
            finally:
                self._release_leases_locked((lease,))

    def scroll(self, target: Uv, detents: int, *, spacing: float = 0.025) -> None:
        if detents == 0:
            return
        if spacing < 0.0:
            raise ValueError("Scroll spacing must be non-negative.")
        self.wait_for_focus()
        with self._gate:
            self._ensure_admitted()
            self._position_and_verify_cursor(target)
            step = 1 if detents > 0 else -1
            count = abs(detents)
            for idx in range(count):
                self._ensure_admitted()
                ok, err = self._options.registry.submit_transient(
                    self._owner,
                    self._mouse_route,
                    lambda s=step: self._options.transport.send_motion(0, 0, s),
                )
                if not ok:
                    raise NavigationError(f"Scroll submission failed (error={err}).")
                if idx + 1 < count and spacing > 0.0:
                    self._sleep(spacing)

    def move_relative(self, dx_widths: float, dy_heights: float) -> int:
        if not math.isfinite(dx_widths) or not math.isfinite(dy_heights):
            raise ValueError("Relative motion deltas must be finite.")
        dx = round(dx_widths * self._viewport.width)
        dy = round(dy_heights * self._viewport.height)
        if dx == 0 and dy == 0:
            return 0
        self.wait_for_focus()
        with self._gate:
            self._ensure_admitted()
            ok, _err = self._options.registry.submit_transient(
                self._owner,
                self._mouse_route,
                lambda: self._options.transport.send_motion(dx, dy, 0),
            )
            if not ok:
                return 0
            return dx if abs(dx) >= abs(dy) else dy

    def _wait_hold_duration(self, lease: OwnedKeyLease, seconds: float) -> None:
        end_ms = int(self._clock_ms()) + math.ceil(seconds * 1000.0)
        check = self._options.focus_check
        while True:
            self._check_stopped()
            rem_ms = end_ms - int(self._clock_ms())
            if rem_ms <= 0:
                return
            if check is not None and not check():
                lease.release()
                self.wait_for_focus()
                return
            self._sleep(min(0.04, rem_ms / 1000.0))

    def _submit_down_locked(self, command: InputCommand) -> _ActiveLease:
        transport = self._options.transport
        sender = transport.send_button if command.device == "mouse" else transport.send_key
        route = self._mouse_route if command.device == "mouse" else self._kb_route
        sub = self._options.registry.submit_down(
            self._owner,
            command,
            sender,
            route=route,
            observer=transport.observe,
        )
        if sub.submitted_count == 1 and sub.receipts:
            receipt = sub.receipts[0]
            if receipt.status == InputLeaseStatus.DOWN_SUBMITTED:
                return _ActiveLease(
                    lease_id=receipt.lease_id,
                    command=replace(command, lease_id=receipt.lease_id),
                )
        status = sub.receipts[-1].status if sub.receipts else InputLeaseStatus.FAILED
        raise NavigationError(f"Input down failed: {status} (error={sub.error_code}).")

    def _release_lease_group(self, group: tuple[_ActiveLease, ...]) -> None:
        with self._gate:
            self._release_leases_locked(group)

    def _release_leases_locked(
        self,
        group: tuple[_ActiveLease, ...],
        *,
        deadline_ms: int | None = None,
    ) -> None:
        if not group:
            return
        deadline = deadline_ms if deadline_ms is not None else self._compute_cleanup_deadline()
        for lease in reversed(group):
            self._release_single_with_retries(lease, deadline)

    def _release_single_with_retries(self, lease: _ActiveLease, deadline_ms: int) -> None:
        registry = self._options.registry
        max_loops = max(1, self._options.release_attempts) + 2
        for _ in range(max_loops):
            up_cmd = replace(lease.command, is_down=False, lease_id=lease.lease_id)
            sub = registry.submit_up(
                self._owner,
                up_cmd,
                deadline_ms=deadline_ms,
                observer=self._options.transport.observe,
            )
            if sub.receipts and sub.receipts[0].completed:
                registry.acknowledge_receipt(self._owner, lease.lease_id)
                self._remove_local_lease(lease.lease_id)
                return
            if int(self._clock_ms()) >= deadline_ms or not self._is_lease_retryable(lease.lease_id):
                break
            wait_ms = min(
                max(1, self._options.release_interval_ms),
                max(1, deadline_ms - int(self._clock_ms())),
            )
            self._sleep(wait_ms / 1000.0)
        self.release_fault = True

    def _is_lease_retryable(self, lease_id: int) -> bool:
        for snap in self._options.registry.capture_snapshot().leases:
            if snap.lease_id == lease_id and snap.owner_id == self._owner.id:
                return snap.status in _RETRYABLE_STATUSES
        return False

    def _remove_local_lease(self, lease_id: int) -> None:
        self._leases = [item for item in self._leases if item.lease_id != lease_id]

    def _drain_all_locked(self, deadline_ms: int) -> None:
        if self._leases:
            self._release_leases_locked(tuple(self._leases), deadline_ms=deadline_ms)
        remaining = tuple(
            _ActiveLease(
                lease_id=item.lease_id,
                command=InputCommand(
                    code=item.code,
                    is_down=False,
                    device=item.device,
                    lease_id=item.lease_id,
                ),
            )
            for item in self._options.registry.capture_snapshot().leases
            if item.owner_id == self._owner.id
        )
        if remaining:
            self._release_leases_locked(remaining, deadline_ms=deadline_ms)

    def _acknowledge_all_locked(self) -> None:
        registry = self._options.registry
        for receipt in registry.capture_snapshot().completed_receipts:
            if receipt.owner_id == self._owner.id:
                registry.acknowledge_receipt(self._owner, receipt.lease_id)

    def _verify_and_end_exclusive_locked(self) -> bool:
        owned_keys, owned_buttons, in_flight = self._options.registry.owned_counts(self._owner)
        if owned_keys != 0 or owned_buttons != 0 or in_flight != 0:
            self.release_fault = True
            return False
        try:
            self._options.registry.end_exclusive(self._owner)
            return not self.release_fault
        except InputReleaseFault:
            self.release_fault = True
            return False

    def _position_and_verify_cursor(self, target: Uv) -> None:
        sx, sy = self._viewport.to_screen(target)
        if not self._options.transport.position_cursor(sx, sy):
            raise NavigationError("CursorPositionFailed")
        actual = self._options.transport.read_cursor()
        if actual is not None and not self._viewport.matches_cursor(
            target, actual, self._profile.cursor_tolerance
        ):
            raise NavigationError(
                f"CursorMismatch: expected=({sx},{sy}), actual=({actual[0]},{actual[1]})"
            )

    def _check_stopped(self) -> None:
        if self._options.stopped():
            self.request_stop("TaskStopped")
            raise TaskStopped("任务已停止。")

    def _ensure_admitted(self) -> None:
        if self.release_fault:
            raise InputReleaseFault("OwnedInputSession is in ReleaseFault state.")
        self._check_stopped()
        if self._owner.is_closing or self._options.registry.is_closing:
            raise InputAdmissionClosedError("Input admission is closed.")
        guard = self._options.guard
        if guard is None:
            return
        check = guard(self._viewport)
        if not check.allowed:
            self.request_stop(check.reason or "GuardRejected")
            raise TaskStopped(self.stop_reason or "GuardRejected")
        if check.viewport is not None and check.viewport != self._viewport:
            self.request_stop("ViewportChanged")
            raise TaskStopped("ViewportChanged")

    def _compute_cleanup_deadline(self) -> int:
        local = int(self._clock_ms()) + max(50, self._options.default_release_budget_ms)
        if self._stop_deadline_ms is not None and self._stop_deadline_ms < local:
            return self._stop_deadline_ms
        return local

    def _resolve_commands(
        self,
        actions: str | Iterable[str] | Iterable[InputCommand],
        *,
        is_down: bool,
    ) -> list[InputCommand]:
        items = [actions] if isinstance(actions, str) else list(actions)
        commands: list[InputCommand] = []
        for item in items:
            if isinstance(item, InputCommand):
                commands.append(replace(item, is_down=is_down))
            else:
                binding: Binding = self._options.bindings.get(item)
                device = "mouse" if binding.kind == "mouse" else "keyboard"
                commands.append(InputCommand(code=binding.code, is_down=is_down, device=device))
        return commands
