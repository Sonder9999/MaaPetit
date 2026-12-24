"""Thin public facade for MaaPetit input control, ownership leases, and viewport metrics."""
from __future__ import annotations

from collections.abc import Callable
import os
import sys
import time as wall_time
from typing import TypeVar, cast

from maapetit.agent.game_keys import GameKeys
from maapetit.agent.task_control import task_time as time

from .input_lease import (
    InputAdmissionClosedError,
    InputBusyError,
    InputCommand,
    InputInFlight,
    InputLeaseReceipt,
    InputLeaseStatus,
    InputOwner,
    InputOwnershipRegistry,
    InputPhysicalObservation,
    InputPhysicalState,
    InputRegistrySnapshot,
    InputReleaseFault,
    InputRoute,
    InputSubmission,
    OwnedInputSnapshot,
)
from .input_metrics import (
    DEFAULT_CAPTURE_BOUNDS as _DEFAULT_CAPTURE_BOUNDS,
    DEFAULT_MOUSE_MOTION_SPEED as _DEFAULT_MOUSE_MOTION_SPEED,
    MOUSE_MOTION_PRESETS as _MOUSE_MOTION_PRESETS,
    MotionProfile as _MotionProfile,
    NormalizedViewport,
    ScreenBounds,
    ScreenMetricProfile,
    Uv,
    UvRect,
    bounds_from_size as _bounds_from_size,
    ease_in_out as _ease_in_out,
    humanized_motion_steps as _humanized_motion_steps,
    positive_int_dim as _positive_int_dim,
    resolve_capture_bounds as _resolve_capture_bounds,
    resolve_motion_profile as _resolve_motion_profile,
)
from .input_session import (
    InputGuardCheck,
    InputSessionOptions,
    OwnedInputSession,
    OwnedKeyLease,
)
from .input_shutdown import (
    InputShutdownCoordinator,
    ShutdownParticipant,
    ShutdownParticipantResult,
    ShutdownReport,
    ShutdownReportWriter,
)
from .input_transport import (
    MAX_CAMERA_PIXELS,
    ControllerInputTransport,
    ControllerProtocol,
    ForegroundInput,
    InputTransport,
    LinuxForegroundInput,
    _copies_desktop,
    _JobLike,
    _parse_win32_controller_info,
    desktop_captured_window,
    is_linux_controller_info,
    is_macos_controller_info,
    is_win32_controller_info,
    scroll_controller,
    swipe_controller,
)
from .input_win32 import (
    _WM_LBUTTONUP,
    InputPayload,
    MouseEvent,
    MouseInput,
    Win32ForegroundInput,
    send_mouse,
)
from .models import GameWindowClosed, NavigationError

_ControllerT = TypeVar("_ControllerT")


def adapt_controller(controller: _ControllerT) -> _ControllerT:
    """Keep native adaptation at the boundary; ADB/custom controllers pass through."""
    if sys.platform == "darwin":
        from maapetit.agent.mac.controller import MacController

        if isinstance(controller, MacController):
            return controller
        info = getattr(controller, "info", None)
        if is_macos_controller_info(info):
            return cast(_ControllerT, MacController(controller))
    return controller


def create_foreground_input(
    controller: ControllerProtocol,
    stopped: Callable[[], bool],
    ready: Callable[[], bool] = lambda: True,
    bindings: GameKeys | None = None,
) -> ForegroundInput:
    controller = adapt_controller(controller)
    from maapetit.agent.mac.controller import MacController

    if isinstance(controller, MacController):
        from maapetit.agent.mac.input import MacForegroundInput

        return MacForegroundInput(controller, stopped, ready, bindings)
    return ForegroundInput(controller, stopped, ready, bindings)


def _send_relative_move_once(
    controller: ControllerProtocol,
    adapter: ForegroundInput,
    dx: int,
    dy: int,
) -> bool:
    """Send one physical relative-move delta, confining the OS cursor only for this single call."""
    if dx == 0 and dy == 0:
        return True
    with adapter._confined_cursor_to_game(dx=dx, dy=dy):
        adapter.check_continuous_focus()
        if controller.post_relative_move(dx, dy).wait().succeeded:
            return True
        if not adapter.poll_input_focus():
            return False
        return adapter._relative_move_fallback(dx, dy)


def _run_humanized_camera(
    controller: ControllerProtocol,
    adapter: ForegroundInput,
    session: object | None,
    delta: tuple[int, int],
    profile: _MotionProfile,
) -> bool:
    generation = getattr(session, "generation", None) if session is not None else None
    for step_dx, step_dy, delay_s in _humanized_motion_steps(delta[0], delta[1], profile):
        if session is not None:
            adapter.check()
            if getattr(session, "generation", None) != generation:
                return False
        if not adapter.poll_input_focus():
            return False
        if not _send_relative_move_once(controller, adapter, step_dx, step_dy):
            return False
        if delay_s > 0:
            time.sleep(delay_s)
    return True


def relative_camera(
    controller: ControllerProtocol,
    dx: int,
    dy: int,
    *,
    humanize: bool | str | None = None,
) -> bool:
    """Prefer native Maa relative motion; bounded fallback for older Seize builds."""
    if (
        type(dx) is not int
        or type(dy) is not int
        or abs(dx) > MAX_CAMERA_PIXELS
        or abs(dy) > 300
    ):
        return False
    controller = adapt_controller(controller)
    from maapetit.agent.task_control import active_session

    session = active_session()
    stopped = session.stopped if session is not None else getattr(controller, "stopped", lambda: False)
    adapter = create_foreground_input(controller, stopped)
    if session is not None:
        adapter.check()
    if not adapter.poll_input_focus():
        return False
    profile = _resolve_motion_profile(humanize, session)
    if profile is None:
        return _send_relative_move_once(controller, adapter, dx, dy)
    return _run_humanized_camera(controller, adapter, session, (dx, dy), profile)


__all__ = [
    "ControllerInputTransport",
    "ControllerProtocol",
    "ForegroundInput",
    "GameWindowClosed",
    "InputAdmissionClosedError",
    "InputBusyError",
    "InputCommand",
    "InputGuardCheck",
    "InputInFlight",
    "InputLeaseReceipt",
    "InputLeaseStatus",
    "InputOwner",
    "InputOwnershipRegistry",
    "InputPayload",
    "InputPhysicalObservation",
    "InputPhysicalState",
    "InputRegistrySnapshot",
    "InputReleaseFault",
    "InputRoute",
    "InputSessionOptions",
    "InputShutdownCoordinator",
    "InputSubmission",
    "InputTransport",
    "LinuxForegroundInput",
    "MAX_CAMERA_PIXELS",
    "MouseEvent",
    "MouseInput",
    "NavigationError",
    "NormalizedViewport",
    "OwnedInputSession",
    "OwnedInputSnapshot",
    "OwnedKeyLease",
    "ScreenBounds",
    "ScreenMetricProfile",
    "ShutdownParticipant",
    "ShutdownParticipantResult",
    "ShutdownReport",
    "ShutdownReportWriter",
    "Uv",
    "UvRect",
    "Win32ForegroundInput",
    "_DEFAULT_CAPTURE_BOUNDS",
    "_DEFAULT_MOUSE_MOTION_SPEED",
    "_JobLike",
    "_MOUSE_MOTION_PRESETS",
    "_MotionProfile",
    "_WM_LBUTTONUP",
    "_bounds_from_size",
    "_copies_desktop",
    "_ease_in_out",
    "_humanized_motion_steps",
    "_parse_win32_controller_info",
    "_positive_int_dim",
    "_resolve_capture_bounds",
    "_resolve_motion_profile",
    "adapt_controller",
    "create_foreground_input",
    "desktop_captured_window",
    "is_linux_controller_info",
    "is_macos_controller_info",
    "is_win32_controller_info",
    "os",
    "relative_camera",
    "scroll_controller",
    "send_mouse",
    "swipe_controller",
    "time",
    "wall_time",
]
