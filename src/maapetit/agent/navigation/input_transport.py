"""Input transport protocols, cross-platform controller detection, and base/Linux backends."""
from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import os
import sys
import time as wall_time
from typing import Protocol, override

from maapetit.agent import video_annotations
from maapetit.agent.game_keys import Binding, GameKeys
from maapetit.agent.task_control import task_time as time

from .input_lease import (
    InputCommand,
    InputPhysicalObservation,
    InputPhysicalState,
)
from .input_metrics import clamp_point, resolve_capture_bounds
from .models import GameWindowClosed, NavigationError

MAX_CAMERA_PIXELS = 8192
_MAX_WAIT_SECONDS = 8
_MAX_MOVEMENT_SECONDS = 30


class _JobLike(Protocol):
    @property
    def succeeded(self) -> bool: ...
    def wait(self) -> _JobLike: ...


class ControllerProtocol(Protocol):
    @property
    def info(self) -> object: ...
    @property
    def connected(self) -> bool: ...
    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_click_key(self, key: int) -> _JobLike: ...
    def post_key_down(self, key: int) -> _JobLike: ...
    def post_key_up(self, key: int) -> _JobLike: ...
    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_touch_up(self, contact: int = 0) -> _JobLike: ...
    def post_swipe(  # noqa: PLR0913 - MaaFramework controller signature
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: int,
        contact: int = 0,
        pressure: int = 1,
    ) -> _JobLike: ...
    def post_scroll(self, dx: int, dy: int) -> _JobLike: ...
    def post_relative_move(self, dx: int, dy: int) -> _JobLike: ...


class InputTransport(Protocol):
    """Low-level transport contract used by OwnedInputSession and offline fakes."""

    def send_key(self, command: InputCommand) -> tuple[bool, int]: ...
    def send_button(self, command: InputCommand) -> tuple[bool, int]: ...
    def send_motion(self, dx: int, dy: int, detents: int = 0) -> tuple[bool, int]: ...
    def position_cursor(self, screen_x: int, screen_y: int) -> bool: ...
    def read_cursor(self) -> tuple[int, int] | None: ...
    def observe(self, command: InputCommand, epoch: int) -> InputPhysicalObservation | None: ...


class ControllerInputTransport:
    """Adapts a MaaFramework ControllerProtocol (or fake controller) to InputTransport."""

    def __init__(
        self,
        controller: ControllerProtocol,
        *,
        center_xy: tuple[int, int] = (640, 360),
    ) -> None:
        self._controller = controller
        self._center_xy = center_xy
        self._cursor: tuple[int, int] = center_xy

    def send_key(self, command: InputCommand) -> tuple[bool, int]:
        try:
            job = (
                self._controller.post_key_down(command.code)
                if command.is_down
                else self._controller.post_key_up(command.code)
            )
            ok = bool(job.wait().succeeded)
            return (ok, 0 if ok else 31)
        except (OSError, RuntimeError, ValueError):
            return (False, 31)

    def send_button(self, command: InputCommand) -> tuple[bool, int]:
        try:
            if command.is_down:
                cx, cy = self._cursor
                job = self._controller.post_touch_down(cx, cy, command.code)
            else:
                job = self._controller.post_touch_up(command.code)
            ok = bool(job.wait().succeeded)
            return (ok, 0 if ok else 31)
        except (OSError, RuntimeError, ValueError):
            return (False, 31)

    def send_motion(self, dx: int, dy: int, detents: int = 0) -> tuple[bool, int]:
        try:
            if detents != 0:
                job = self._controller.post_scroll(0, int(detents) * 120)
            else:
                job = self._controller.post_relative_move(int(dx), int(dy))
            ok = bool(job.wait().succeeded)
            return (ok, 0 if ok else 31)
        except (OSError, RuntimeError, ValueError):
            return (False, 31)

    def position_cursor(self, screen_x: int, screen_y: int) -> bool:
        try:
            ok = bool(self._controller.post_touch_move(int(screen_x), int(screen_y)).wait().succeeded)
            if ok:
                self._cursor = (int(screen_x), int(screen_y))
            return ok
        except (OSError, RuntimeError, ValueError):
            return False

    def read_cursor(self) -> tuple[int, int] | None:
        return self._cursor

    def observe(self, command: InputCommand, epoch: int) -> InputPhysicalObservation | None:
        del command
        return InputPhysicalObservation(
            epoch=epoch,
            available=True,
            state=InputPhysicalState.NO_DOWN_SEEN,
        )


def _parse_win32_controller_info(info: object) -> tuple[int, int] | None:
    """Parse `(hwnd, screencap_method)` from a valid Win32 or HDR CustomController `info` dict."""
    if not isinstance(info, dict):
        return None
    hwnd = info.get("hwnd")
    if type(hwnd) is not int or not 0 < hwnd < 2 ** (ctypes.sizeof(ctypes.c_void_p) * 8):
        return None
    if info.get("type") not in ("win32", "custom"):
        return None
    capture_method = info.get("screencap_method", 0)
    return (hwnd, capture_method if type(capture_method) is int else 0)


def is_win32_controller_info(info: object) -> bool:
    """Return True if `controller.info` points to a valid Win32 window."""
    return _parse_win32_controller_info(info) is not None


def _copies_desktop(capture_method: int) -> bool:
    """Whether a Win32 screenshot method copies the desktop."""
    from maa.define import MaaWin32ScreencapMethodEnum

    return bool(
        capture_method
        & int(MaaWin32ScreencapMethodEnum.Foreground | MaaWin32ScreencapMethodEnum.DXGI_DesktopDup)
    )


def desktop_captured_window(info: object) -> int | None:
    """The game window's handle when its screenshots also show windows in front of it."""
    parsed = _parse_win32_controller_info(info)
    return parsed[0] if parsed is not None and _copies_desktop(parsed[1]) else None


def is_macos_controller_info(info: object) -> bool:
    """Return True if `controller.info` points to a valid macOS window."""
    if not isinstance(info, dict):
        return False
    window_id = info.get("window_id")
    if type(window_id) is not int or window_id <= 0:
        return False
    return info.get("type") in ("macos", "custom")


def is_linux_controller_info(info: object) -> bool:
    """Return True if `controller.info` describes a Maa Linux/WlRoots controller."""
    if not isinstance(info, dict):
        return False
    return str(info.get("type") or "").lower() in ("linux", "wlroots")


def _active_os_name() -> str:
    facade = sys.modules.get("maapetit.agent.navigation.controller")
    facade_os = getattr(facade, "os", os) if facade is not None else os
    return str(getattr(facade_os, "name", os.name))


class ForegroundInput:
    """Bounded Maa key pulses. Stop/focus loss always releases held keys."""

    platform_mode: str
    supports_background_window_messages: bool
    capture_requires_foreground: bool

    def __new__(cls, *args: object, **kwargs: object):
        if cls is ForegroundInput:
            if _active_os_name() == "nt":
                from .input_win32 import Win32ForegroundInput

                return super().__new__(Win32ForegroundInput)
            return super().__new__(LinuxForegroundInput)
        return super().__new__(cls)

    def __init__(
        self,
        controller: ControllerProtocol,
        stopped: Callable[[], bool],
        ready: Callable[[], bool] = lambda: True,
        bindings: GameKeys | None = None,
    ) -> None:
        self.controller = controller
        self.stopped: Callable[[], bool] = stopped
        self.ready: Callable[[], bool] = ready
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self._bg_left_held = False
        self._bg_left_lparam = 0
        self.bindings = bindings or GameKeys()

    def _register_active_session(self) -> None:
        from maapetit.agent.task_control import active_session

        session = active_session()
        if session is not None:
            session.register(self)

    def check_continuous_focus(self) -> None:
        from maapetit.agent.task_control import active_session

        session = active_session()
        if session is not None:
            session.check_continuous_focus(self)

    def poll_input_focus(self) -> bool:
        """Latch loss during a gesture without interrupting its mandatory release."""
        if self.foreground():
            return True
        from maapetit.agent.task_control import active_session

        session = active_session()
        if session is not None:
            session.note_focus_loss()
        return False

    def window_alive(self) -> bool:
        raise NotImplementedError

    def minimized(self) -> bool:
        raise NotImplementedError

    def foreground(self) -> bool:
        raise NotImplementedError

    def activate(self) -> bool:
        return bool(self.controller.post_key_up(18).wait().succeeded)

    def foreground_window_info(self) -> dict[str, object]:
        raise NotImplementedError

    def check(self) -> None:
        raise NotImplementedError

    def capturable(self) -> bool:
        raise NotImplementedError

    def pulse_key_brief_focus(self, key: int) -> bool:
        raise NotImplementedError

    def click_window_key(self, key: int, pause=None, seconds: float = 0.05) -> bool:
        raise NotImplementedError

    def click_window_pos(  # noqa: PLR0913 - legacy public interface
        self,
        x: float,
        y: float,
        pause=None,
        seconds: float = 0.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    def scroll_window_pos(  # noqa: PLR0913 - legacy public interface
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    @property
    def generation(self) -> int:
        from maapetit.agent.task_control import active_session

        session = active_session()
        return session.generation if session is not None else 0

    def bg_left_down(self) -> bool:
        raise NotImplementedError

    def bg_left_up(self) -> bool:
        raise NotImplementedError

    @contextmanager
    def restore_cursor(self) -> Generator[None]:
        """Preserve and restore OS cursor position around a foreground click when supported."""
        yield

    def release(self) -> None:
        for key in list(self.held):
            self.release_key(key)
        for button in list(self.buttons):
            self.release_mouse(button)
        self.bg_left_up()

    def release_key(self, key: int, *, strict: bool = False) -> None:
        raise NotImplementedError

    def release_mouse(self, button: int) -> None:
        raise NotImplementedError

    def force_release_mouse(self, button: int = 0) -> None:
        raise NotImplementedError

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        """Pulse a scene button without moving the cursor or releasing movement."""
        if button not in (0, 1, 2, 3, 4) or not 0.01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        self.check()
        if button in self.buttons:
            raise NavigationError("该鼠标按键正在按住，不能重复点击。")
        try:
            self.mouse_down(button)
            self.wait(seconds, restore=False)
            self.check()
            return True
        finally:
            self.release_mouse(button)

    def force_key_up(self, key: int) -> None:
        raise NotImplementedError

    def force_mouse_up(self, button: int) -> None:
        raise NotImplementedError

    def hold(self, key: str, seconds: float) -> None:
        """Press any registered game action, for route-authored key steps."""
        movement = key in ("forward", "backward", "left", "right")
        limit = _MAX_MOVEMENT_SECONDS if movement else _MAX_WAIT_SECONDS
        if not 0 <= seconds <= limit:
            raise NavigationError("动作等待时间超出限制。")
        binding = self.bindings.get(key)
        self._down(binding)
        try:
            kind = (
                video_annotations.Input.HOLD_MOUSE
                if binding.kind == "mouse"
                else video_annotations.Input.HOLD
            )
            video_annotations.publish_input(kind, binding.code)
            while seconds > _MAX_WAIT_SECONDS:
                self.wait(_MAX_WAIT_SECONDS)
                seconds -= _MAX_WAIT_SECONDS
            self.wait(seconds)
        finally:
            if binding.kind == "mouse":
                self.release_mouse(binding.code)
            else:
                self.release_key(binding.code)

    @contextmanager
    def pressed(self, action: str) -> Generator[None, None, None]:
        """Release only the input acquired here, even if a stop interrupts the press."""
        binding = self.bindings.get(action)
        if binding.code in (self.buttons if binding.kind == "mouse" else self.held):
            self.check()
            yield
            return
        try:
            self._down(binding)
            yield
        finally:
            if binding.kind == "mouse":
                self.release_mouse(binding.code)
            else:
                self.release_key(binding.code)

    @contextmanager
    def pressed_many(self, actions: Iterable[str]) -> Generator[None, None, None]:
        """Press several game actions together and safely release only newly acquired inputs."""
        bindings = [self.bindings.get(action) for action in actions]
        acquired: list[Binding] = []
        try:
            for binding in bindings:
                if self._already_held(binding):
                    self.check()
                    continue
                acquired.append(binding)
                self._press_binding(binding)
            yield
        finally:
            for binding in reversed(acquired):
                self._release_binding(binding)

    def _already_held(self, binding: Binding) -> bool:
        return binding.code in (self.buttons if binding.kind == "mouse" else self.held)

    def _press_binding(self, binding: Binding) -> None:
        if binding.kind == "mouse":
            self.mouse_down(binding.code)
        else:
            self._down(binding)

    def _release_binding(self, binding: Binding) -> None:
        if binding.kind == "mouse":
            self.release_mouse(binding.code)
        else:
            self.release_key(binding.code)

    def _down(self, binding: Binding) -> None:
        self.check()
        if binding.kind == "key" and binding.code in self.held:
            return
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                return
            self.mouse_down(binding.code)
            return
        self.held.add(binding.code)
        if not self.controller.post_key_down(binding.code).wait().succeeded:
            raise NavigationError("宏按键输入失败。")

    def _up(self, binding: Binding) -> None:
        self.check()
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                self.mouse_up(binding.code)
        elif binding.code in self.held:
            if not self.controller.post_key_up(binding.code).wait().succeeded:
                raise NavigationError("按键释放失败。")
            self.held.discard(binding.code)

    def mouse_down(
        self,
        button: int = 0,
        *,
        verify_position: Callable[[], None] | None = None,
    ) -> None:
        raise NotImplementedError

    def mouse_up(self, button: int = 0) -> None:
        if button not in self.buttons:
            raise NavigationError("鼠标按键尚未按下。")
        self.check()
        if not self.controller.post_touch_up(button).wait().succeeded:
            raise NavigationError("鼠标动作释放失败。")
        self.buttons.discard(button)

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        if not 0 <= seconds <= _MAX_WAIT_SECONDS:
            raise NavigationError("动作等待时间超出限制。")
        keys, buttons = set(self.held), set(self.buttons)
        generation = self.generation
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.check()
            if restore and self.generation != generation:
                generation = self.generation
                for key in keys:
                    self._down(Binding("key", key))
                for button in buttons:
                    self.mouse_down(button)
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _relative_move_fallback(self, dx: int, dy: int) -> bool:
        del dx, dy
        return False

    @contextmanager
    def _confined_cursor_to_game(
        self,
        *,
        dx: int = 0,
        dy: int = 0,
        margin_px: int = 4,
    ) -> Generator[None]:
        del dx, dy, margin_px
        yield


class LinuxForegroundInput(ForegroundInput):
    """Linux/Wayland backend: tracks liveness via `controller.connected`, no Win32 handles."""

    hwnd: None = None
    user32: None = None
    kernel32: None = None

    def __init__(
        self,
        controller: ControllerProtocol,
        stopped: Callable[[], bool],
        ready: Callable[[], bool] = lambda: True,
        bindings: GameKeys | None = None,
    ) -> None:
        super().__init__(controller, stopped, ready=ready, bindings=bindings)
        try:
            info = controller.info
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            info = {}
        if not is_linux_controller_info(info):
            raise NavigationError("前台导航仅支持 Windows 游戏窗口或 Linux 控制器。")
        self.platform_mode = "linux"
        self.supports_background_window_messages = False
        self.capture_requires_foreground = False
        self._register_active_session()

    def window_alive(self) -> bool:
        try:
            return bool(self.controller.connected)
        except (OSError, RuntimeError, ValueError):
            return False

    def minimized(self) -> bool:
        return False

    def foreground(self) -> bool:
        return self.window_alive()

    def foreground_window_info(self) -> dict[str, object]:
        return {"platform": "linux", "connected": self.window_alive()}

    def check(self) -> None:
        if self.stopped():
            raise NavigationError("已停止导航。")
        from maapetit.agent.task_control import active_session

        session = active_session()
        if session is not None:
            session.wait(self, require_foreground=True)
        elif not self.foreground():
            self.release()
            raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")

    def capturable(self) -> bool:
        return self.window_alive()

    def pulse_key_brief_focus(self, key: int) -> bool:
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("按键参数无效。")
        if self.stopped() or not self.capturable():
            return False
        return bool(self.controller.post_click_key(key).wait().succeeded)

    def click_window_key(self, key: int, pause=None, seconds: float = 0.05) -> bool:
        if type(key) is not int or not 0 < key < 256 or not 0.01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.capturable():
            return False
        if not self.controller.post_key_down(key).wait().succeeded:
            raise NavigationError("宏按键输入失败。")
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            try:
                self.controller.post_key_up(key).wait()
            except (OSError, RuntimeError, ValueError):
                pass

    @override
    def click_window_pos(
        self,
        x: float,
        y: float,
        pause=None,
        seconds: float = 0.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        del with_cursor_pos, ref_size
        if not 0.01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        alt = 18 if hold_alt else None
        try:
            if alt is not None and not self.controller.post_key_down(alt).wait().succeeded:
                return False
            if not self.controller.post_click(round(x), round(y)).wait().succeeded:
                return False
            pressed = bool(pause(seconds)) if pause is not None else _sleep_until_stop(seconds, self.stopped)
            return pressed and not self.stopped()
        finally:
            if alt is not None:
                try:
                    self.controller.post_key_up(alt).wait()
                except (OSError, RuntimeError, ValueError):
                    pass

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        if self.stopped() or not self.capturable():
            return False
        return swipe_controller(
            self.controller,
            begin,
            end,
            duration_ms=duration_ms,
            end_hold_ms=end_hold_ms,
            frame_size=ref_size,
            stopped=self.stopped,
            ready=self.capturable,
        )

    @override
    def scroll_window_pos(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        if self.stopped() or not self.capturable():
            return False
        return scroll_controller(
            self.controller,
            x,
            y,
            dx,
            dy,
            steps=steps,
            step_interval=step_interval,
            frame_size=ref_size,
            stopped=self.stopped,
            ready=self.capturable,
        )

    def bg_left_down(self) -> bool:
        return False

    def bg_left_up(self) -> bool:
        return True

    def release_key(self, key: int, *, strict: bool = False) -> None:
        if key not in self.held:
            return
        if not strict:
            try:
                self.force_key_up(key)
            finally:
                self.held.discard(key)
            return
        last_error: Exception | None = None
        for _ in range(2):
            try:
                if bool(self.controller.post_key_up(key).wait().succeeded):
                    self.held.discard(key)
                    return
            except (OSError, RuntimeError, ValueError) as exc:
                last_error = exc
        raise NavigationError(f"Linux 按键释放失败 (vk={key})。") from last_error

    def release_mouse(self, button: int) -> None:
        if button not in self.buttons:
            return
        try:
            self.force_mouse_up(button)
        finally:
            self.buttons.discard(button)

    def force_release_mouse(self, button: int = 0) -> None:
        self.force_mouse_up(button)

    def force_key_up(self, key: int) -> None:
        try:
            self.controller.post_key_up(key).wait()
        except (OSError, RuntimeError, ValueError):
            pass

    def force_mouse_up(self, button: int) -> None:
        try:
            self.controller.post_touch_up(button).wait()
        except (OSError, RuntimeError, ValueError):
            pass

    def mouse_down(
        self,
        button: int = 0,
        *,
        verify_position: Callable[[], None] | None = None,
    ) -> None:
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        if button in (3, 4):
            raise NavigationError("Linux 输入不支持鼠标侧键。")
        self.check()
        if verify_position is not None:
            verify_position()
        self.buttons.add(button)
        if not self.controller.post_touch_down(640, 360, button).wait().succeeded:
            raise NavigationError("鼠标动作输入失败。")


def _sleep_until_stop(seconds: float, stopped: Callable[[], bool]) -> bool:
    wall_time.sleep(seconds)
    return not stopped()


@dataclass(frozen=True)
class _SwipeRuntime:
    controller: ControllerProtocol
    contact: int
    is_stopped: Callable[[], bool]
    is_ready: Callable[[], bool]
    now: Callable[[], float]
    sleep: Callable[[float], object]

    def active(self) -> bool:
        return not self.is_stopped() and bool(self.is_ready())

    def pause(self, seconds: float) -> bool:
        return self.sleep(seconds) is not False and self.active()


def _prime_swipe_start(
    rt: _SwipeRuntime,
    begin: tuple[int, int],
    end: tuple[int, int],
) -> tuple[int, int] | None:
    sx1, sy1 = begin
    sx2, sy2 = end
    dist = ((sx2 - sx1) ** 2 + (sy2 - sy1) ** 2) ** 0.5
    if dist < 40.0:
        return begin
    prime_frac = min(14.0, dist * 0.10) / dist
    px = int(round(sx1 + (sx2 - sx1) * prime_frac))
    py = int(round(sy1 + (sy2 - sy1) * prime_frac))
    if not rt.controller.post_touch_move(px, py, rt.contact).wait().succeeded:
        return None
    if not rt.pause(0.014):
        return None
    return (px, py)


def _run_eased_drag(
    rt: _SwipeRuntime,
    start: tuple[int, int],
    end: tuple[int, int],
    duration_s: float,
) -> bool:
    start_x, start_y = start
    sx2, sy2 = end
    step_interval = 0.014
    t0 = rt.now()
    last_pt = start
    while rt.active():
        elapsed = rt.now() - t0
        if elapsed <= 0.0:
            if rt.sleep(min(step_interval, duration_s)) is False:
                return False
            continue
        u = min(1.0, elapsed / duration_s)
        ratio = 1.0 - (1.0 - u) ** 3
        nx = round(start_x + (sx2 - start_x) * ratio)
        ny = round(start_y + (sy2 - start_y) * ratio)
        if (nx, ny) != last_pt or u >= 1.0:
            if not rt.controller.post_touch_move(nx, ny, rt.contact).wait().succeeded:
                return False
            last_pt = (nx, ny)
        if u >= 1.0:
            break
        remaining = duration_s - (rt.now() - t0)
        if remaining > 0.0 and rt.sleep(min(step_interval, remaining)) is False:
            return False
    if not rt.active():
        return False
    if last_pt != end:
        return bool(rt.controller.post_touch_move(sx2, sy2, rt.contact).wait().succeeded)
    return True


def _hold_swipe_end(rt: _SwipeRuntime, hold_ms: int) -> bool:
    hold_deadline = rt.now() + (hold_ms / 1000.0)
    while rt.active():
        remaining = hold_deadline - rt.now()
        if remaining <= 0.0:
            return True
        if rt.sleep(min(0.025, remaining)) is False:
            return False
    return False


def _release_swipe_contact(
    rt: _SwipeRuntime,
    release_fallback: Callable[[], object] | None,
) -> None:
    still_ready = bool(rt.is_ready())
    released = False
    if still_ready:
        try:
            released = bool(rt.controller.post_touch_up(rt.contact).wait().succeeded)
        except (OSError, RuntimeError, ValueError):
            released = False
    if not released and release_fallback is not None:
        release_fallback()
    elif not released and not still_ready:
        try:
            rt.controller.post_touch_up(rt.contact).wait()
        except (OSError, RuntimeError, ValueError):
            pass


def swipe_controller(  # noqa: PLR0913 - legacy public interface
    controller: ControllerProtocol,
    begin: tuple[int, int],
    end: tuple[int, int],
    *,
    duration_ms: int = 160,
    end_hold_ms: int = 0,
    contact: int = 0,
    frame_size: tuple[int, int] | None = None,
    stopped: Callable[[], bool] | None = None,
    ready: Callable[[], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], object] | None = None,
    release_fallback: Callable[[], object] | None = None,
) -> bool:
    """Perform a foreground swipe; when `end_hold_ms > 0`, use ease-out drag + hold."""
    rt = _SwipeRuntime(
        controller=controller,
        contact=contact,
        is_stopped=stopped or (lambda: False),
        is_ready=ready or (lambda: True),
        now=now_fn or wall_time.monotonic,
        sleep=sleep_fn or wall_time.sleep,
    )
    if not rt.active():
        return False

    bounds = resolve_capture_bounds(controller, frame_size)
    p1 = clamp_point(begin[0], begin[1], bounds)
    p2 = clamp_point(end[0], end[1], bounds)
    dur_ms = max(80, min(1500, int(duration_ms or 160)))
    hold_ms = max(0, min(1000, int(end_hold_ms or 0)))

    if hold_ms <= 0:
        return bool(
            controller.post_swipe(p1[0], p1[1], p2[0], p2[1], max(100, dur_ms), contact=contact)
            .wait()
            .succeeded
        )
    if not controller.post_touch_move(p1[0], p1[1], contact).wait().succeeded or not rt.pause(0.015):
        return False

    try:
        if not controller.post_touch_down(p1[0], p1[1], contact).wait().succeeded or not rt.pause(0.015):
            return False
        start_pt = _prime_swipe_start(rt, p1, p2)
        return (
            start_pt is not None
            and _run_eased_drag(rt, start_pt, p2, dur_ms / 1000.0)
            and _hold_swipe_end(rt, hold_ms)
            and rt.active()
        )
    finally:
        _release_swipe_contact(rt, release_fallback)


def scroll_controller(  # noqa: PLR0913 - legacy public interface
    controller: ControllerProtocol,
    x: int,
    y: int,
    dx: int = 0,
    dy: int = -120,
    *,
    steps: int = 1,
    step_interval: float = 0.025,
    frame_size: tuple[int, int] | None = None,
    stopped: Callable[[], bool] | None = None,
    ready: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], object] | None = None,
) -> bool:
    """Hover `(x, y)` inside the target scroll viewport and send foreground mouse-wheel ticks."""
    is_stopped = stopped or (lambda: False)
    is_ready = ready or (lambda: True)
    slp = sleep_fn or wall_time.sleep
    if is_stopped() or not is_ready():
        return False

    sx, sy = clamp_point(x, y, resolve_capture_bounds(controller, frame_size))
    if not controller.post_touch_move(sx, sy).wait().succeeded or slp(0.03) is False:
        return False

    repeat = max(1, min(12, int(steps or 1)))
    gap = max(0.0, min(0.2, float(step_interval)))
    for idx in range(repeat):
        if is_stopped() or not is_ready() or not controller.post_scroll(int(dx), int(dy)).wait().succeeded:
            return False
        if idx + 1 < repeat and gap > 0.0 and slp(gap) is False:
            return False
    return not is_stopped() and bool(is_ready())
