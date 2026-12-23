"""Win32 foreground/background input backend with cursor bounds and safe cleanup."""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import logging
import re
import sys
import time as wall_time
from typing import override

from maapetit.agent.game_keys import GameKeys
from maapetit.agent.task_control import task_time as time

from .input_transport import (
    ControllerProtocol,
    ForegroundInput,
    _copies_desktop,
    _parse_win32_controller_info,
)
from .models import GameWindowClosed, NavigationError

_WM_ACTIVATE = 0x0006
_WM_SETFOCUS = 0x0007
_WA_ACTIVE = 1
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSEHWHEEL = 0x020E
_MK_LBUTTON = 0x0001
_SMTO_NORMAL = 0x0000
_ERROR_TIMEOUT = 1460
_WINDOW_SEND_TIMEOUT_MS = 2000
_MONITOR_DEFAULTTONEAREST = 2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_LOGGER = logging.getLogger(__name__)


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class MouseEvent(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra", ctypes.c_size_t),
    ]


class InputPayload(ctypes.Union):
    # Windows x64 INPUT's largest member is MOUSEINPUT (32 bytes).
    _fields_ = [("mouse", MouseEvent), ("alignment", ctypes.c_byte * 32)]


class MouseInput(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("payload", InputPayload)]


def send_mouse(user32, flags: int, *, dx: int = 0, dy: int = 0, data: int = 0) -> bool:
    event = MouseInput(
        type=0,
        payload=InputPayload(
            mouse=MouseEvent(dx=dx, dy=dy, mouseData=data, dwFlags=flags)
        ),
    )
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(MouseInput), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    return bool(user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) == 1)


def _dispatch_send_mouse(user32, flags: int, **kwargs: int) -> bool:
    facade = sys.modules.get("maapetit.agent.navigation.controller")
    fn = getattr(facade, "send_mouse", send_mouse) if facade is not None else send_mouse
    return bool(fn(user32, flags, **kwargs))


def _configure_kernel32(kernel32: ctypes.WinDLL) -> None:
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL


def _configure_user32_window_apis(user32: ctypes.WinDLL) -> None:
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int


def _configure_user32_input_apis(user32: ctypes.WinDLL) -> None:
    user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    user32.MapVirtualKeyW.restype = wintypes.UINT
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.SendMessageTimeoutW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    user32.SendMessageTimeoutW.restype = ctypes.c_size_t
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ScreenToClient.restype = wintypes.BOOL
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = wintypes.BOOL
    user32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    user32.ClipCursor.restype = wintypes.BOOL
    user32.GetClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    user32.GetClipCursor.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    try:
        user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
    except Exception:
        pass


def _validate_game_hwnd(user32: ctypes.WinDLL, hwnd: int) -> None:
    if not user32.IsWindow(hwnd):
        raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
    class_name = ctypes.create_unicode_buffer(257)
    if (
        not user32.GetClassNameW(hwnd, class_name, len(class_name))
        or class_name.value not in {"UnityWndClass", "UnrealWindow"}
    ):
        raise NavigationError("当前连接的窗口不是游戏客户端，请重新连接星布谷地。")
    length = user32.GetWindowTextLengthW(hwnd)
    if not 0 < length <= 256:
        raise NavigationError("无法确认连接窗口的标题，导航已停止。")
    title = ctypes.create_unicode_buffer(length + 1)
    if (
        not user32.GetWindowTextW(hwnd, title, len(title))
        or not re.fullmatch(r"\s*(Petit\s*Planet|星布谷地)\s*", title.value)
    ):
        raise NavigationError("当前连接的窗口不是星布谷地，导航已停止，请检查连接对象。")


def _pack_lparam(x: int, y: int) -> int:
    return ((y & 0xFFFF) << 16) | (x & 0xFFFF)


class Win32ForegroundInput(ForegroundInput):
    """Win32 backend bound to a validated game HWND, `user32`, and `kernel32`."""

    hwnd: int
    user32: ctypes.WinDLL
    kernel32: ctypes.WinDLL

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
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
            raise NavigationError("无法读取当前连接的游戏窗口，请重新连接后再试。") from error
        self.platform_mode = "win32"
        self.supports_background_window_messages = True
        parsed = _parse_win32_controller_info(info)
        if parsed is None:
            raise NavigationError("当前连接没有有效的 Windows 游戏窗口，导航已停止。")
        hwnd, capture_method = parsed
        self.hwnd = hwnd
        self.capture_requires_foreground = _copies_desktop(capture_method)
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _configure_kernel32(self.kernel32)
        _configure_user32_window_apis(self.user32)
        _configure_user32_input_apis(self.user32)
        _validate_game_hwnd(self.user32, self.hwnd)
        self._register_active_session()

    def window_alive(self) -> bool:
        return bool(self.user32.IsWindow(self.hwnd))

    def activate(self) -> bool:
        return bool(self.controller.post_key_up(18).wait().succeeded)

    def minimized(self) -> bool:
        return bool(self.user32.IsIconic(self.hwnd))

    def foreground(self) -> bool:
        return bool(
            self.user32.IsWindow(self.hwnd) and self.user32.GetForegroundWindow() == self.hwnd
        )

    def _process_basename(self, pid: int) -> str | None:
        if not pid:
            return None
        try:
            handle = self.kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        except Exception:
            return None
        if not handle:
            return None
        try:
            buf = ctypes.create_unicode_buffer(2048)
            size = wintypes.DWORD(len(buf))
            if self.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                raw = str(buf.value).strip()
                if raw:
                    return raw.replace("/", "\\").rsplit("\\", 1)[-1] or None
            return None
        except Exception:
            return None
        finally:
            try:
                self.kernel32.CloseHandle(handle)
            except Exception:
                pass

    def foreground_window_info(self) -> dict[str, object]:
        expected_hwnd = self.hwnd
        try:
            minimized = bool(self.user32.IsIconic(expected_hwnd))
        except Exception:
            minimized = False
        info: dict[str, object] = {
            "expected_hwnd": expected_hwnd,
            "expected_minimized": minimized,
            "fg_hwnd": None,
            "fg_class": None,
            "fg_pid": None,
            "fg_process": None,
        }
        try:
            fg_hwnd = int(self.user32.GetForegroundWindow() or 0)
        except Exception:
            return info
        if not fg_hwnd:
            return info
        info["fg_hwnd"] = fg_hwnd
        self._populate_fg_class_and_process(fg_hwnd, info)
        return info

    def _populate_fg_class_and_process(self, fg_hwnd: int, info: dict[str, object]) -> None:
        try:
            class_buf = ctypes.create_unicode_buffer(257)
            if self.user32.GetClassNameW(fg_hwnd, class_buf, len(class_buf)):
                class_name = class_buf.value.strip()
                if class_name:
                    info["fg_class"] = class_name[:128]
        except Exception:
            pass
        try:
            pid = wintypes.DWORD(0)
            self.user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
            fg_pid = int(pid.value)
        except Exception:
            fg_pid = 0
        if fg_pid > 0:
            info["fg_pid"] = fg_pid
            info["fg_process"] = self._process_basename(fg_pid)

    @contextmanager
    def restore_cursor(self) -> Generator[None]:
        saved_pos: tuple[int, int] | None = None
        try:
            pt = wintypes.POINT()
            if self.user32.GetCursorPos(ctypes.byref(pt)):
                saved_pos = (int(pt.x), int(pt.y))
        except Exception:
            saved_pos = None
        try:
            yield
        finally:
            if saved_pos is not None:
                try:
                    self.user32.SetCursorPos(saved_pos[0], saved_pos[1])
                except Exception:
                    pass

    def check(self) -> None:
        if self.stopped():
            raise NavigationError("已停止导航。")
        from maapetit.agent.task_control import active_session

        session = active_session()
        if session is not None:
            session.wait(self, require_foreground=True)
        elif not self.foreground():
            self.release()
            while not self.foreground():
                if self.stopped():
                    raise NavigationError("任务已停止。")
                if not self.user32.IsWindow(self.hwnd):
                    raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
                time.sleep(0.05)

    def capturable(self) -> bool:
        return bool(
            self.user32.IsWindow(self.hwnd)
            and not self.user32.IsIconic(self.hwnd)
            and (not self.capture_requires_foreground or self.foreground())
        )

    @contextmanager
    def _per_monitor_dpi(self) -> Generator[None]:
        prev = None
        try:
            prev = self.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            prev = None
        try:
            yield
        finally:
            if prev:
                try:
                    self.user32.SetThreadDpiAwarenessContext(prev)
                except Exception:
                    pass

    def _client_and_monitor_rects(
        self,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]] | None:
        rc = wintypes.RECT()
        if not self.user32.IsWindow(self.hwnd) or not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
            return None
        cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
        origin = wintypes.POINT(0, 0)
        if cw <= 0 or ch <= 0 or not self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
            return None
        hmon = self.user32.MonitorFromWindow(self.hwnd, _MONITOR_DEFAULTTONEAREST)
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not hmon or not self.user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        c_left, c_top = int(origin.x), int(origin.y)
        mon = (
            int(mi.rcMonitor.left),
            int(mi.rcMonitor.top),
            int(mi.rcMonitor.right),
            int(mi.rcMonitor.bottom),
        )
        work = (
            int(mi.rcWork.left),
            int(mi.rcWork.top),
            int(mi.rcWork.right),
            int(mi.rcWork.bottom),
        )
        return ((c_left, c_top, c_left + cw, c_top + ch), mon, work)

    def _clickable_screen_bounds(
        self,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Compute physical screen bounds inside client area and away from taskbar/offscreen edges."""
        with self._per_monitor_dpi():
            rects = self._client_and_monitor_rects()
            if rects is None:
                return None
            (c_left, c_top, c_right, c_bottom), mon, work = rects
            left = max(c_left, mon[0])
            top = max(c_top, mon[1])
            right = min(c_right, mon[2])
            bottom = min(c_bottom, mon[3])
            if left >= right or top >= bottom:
                return None
            if not check_work_area or self._is_fullscreen_foreground((c_left, c_top, c_right, c_bottom), mon):
                return (left, top, right, bottom)
            return _clip_to_work_area((left, top, right, bottom), mon, work, margin_px)

    def _is_fullscreen_foreground(
        self,
        client: tuple[int, int, int, int],
        mon: tuple[int, int, int, int],
    ) -> bool:
        c_left, c_top, c_right, c_bottom = client
        mon_w = mon[2] - mon[0]
        mon_h = mon[3] - mon[1]
        is_oversized = (c_bottom - c_top) > mon_h + 2 or (c_right - c_left) > mon_w + 2
        return (
            not is_oversized
            and c_left <= mon[0]
            and c_top <= mon[1]
            and c_right >= mon[2]
            and c_bottom >= mon[3]
            and self.poll_input_focus()
        )

    def _screen_point_clickable(
        self,
        screen_x: int,
        screen_y: int,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> bool:
        bounds = self._clickable_screen_bounds(
            margin_px=margin_px,
            check_work_area=check_work_area,
        )
        if bounds is None:
            return False
        left, top, right, bottom = bounds
        return left <= screen_x < right and top <= screen_y < bottom

    def _safe_cursor_bounds(self, *, margin_px: int = 4) -> tuple[int, int, int, int] | None:
        bounds = self._clickable_screen_bounds(margin_px=margin_px, check_work_area=True)
        self.check_continuous_focus()
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        inset = max(0, int(margin_px))
        if inset > 0 and (right - left) > inset * 2 + 16 and (bottom - top) > inset * 2 + 16:
            return (left + inset, top + inset, right - inset, bottom - inset)
        return (left, top, right, bottom)

    def _has_cursor_apis(self) -> bool:
        return all(
            hasattr(self.user32, attr)
            for attr in ("GetCursorPos", "SetCursorPos", "GetClientRect", "MonitorFromWindow")
        )

    def _ensure_cursor_in_bounds(
        self,
        bounds: tuple[int, int, int, int] | None = None,
        *,
        margin_px: int = 4,
        predicted_delta: tuple[int, int] = (0, 0),
    ) -> bool:
        if not self._has_cursor_apis():
            return True
        target = bounds if bounds is not None else self._safe_cursor_bounds(margin_px=margin_px)
        if target is None:
            return False
        left, top, right, bottom = target
        pt = wintypes.POINT()
        with self._per_monitor_dpi():
            if not self.user32.GetCursorPos(ctypes.byref(pt)):
                return True
            cx, cy = int(pt.x), int(pt.y)
            dx, dy = int(predicted_delta[0]), int(predicted_delta[1])
            if left <= cx < right and top <= cy < bottom and left <= (cx + dx) < right and top <= (cy + dy) < bottom:
                return True
            return bool(self.user32.SetCursorPos((left + right) // 2, (top + bottom) // 2))

    @contextmanager
    def _confined_cursor_to_game(
        self,
        *,
        dx: int = 0,
        dy: int = 0,
        margin_px: int = 4,
    ) -> Generator[None]:
        if not (
            self._has_cursor_apis()
            and hasattr(self.user32, "ClipCursor")
            and hasattr(self.user32, "GetClipCursor")
        ):
            yield
            return
        bounds = self._safe_cursor_bounds(margin_px=margin_px)
        if bounds is None:
            yield
            return
        prev_clip, has_prev, clipped = self._engage_cursor_clip(bounds, dx, dy)
        try:
            yield
        finally:
            try:
                if not clipped and self.poll_input_focus():
                    self._ensure_cursor_in_bounds(bounds)
            finally:
                if clipped:
                    self._restore_cursor_clip(prev_clip, has_prev)

    def _engage_cursor_clip(
        self,
        bounds: tuple[int, int, int, int],
        dx: int,
        dy: int,
    ) -> tuple[wintypes.RECT, bool, bool]:
        left, top, right, bottom = bounds
        prev_clip = wintypes.RECT()
        has_prev = False
        clipped = False
        try:
            with self._per_monitor_dpi():
                has_prev = bool(self.user32.GetClipCursor(ctypes.byref(prev_clip)))
                already_confined = (
                    has_prev
                    and left <= int(prev_clip.left) <= int(prev_clip.right) <= right
                    and top <= int(prev_clip.top) <= int(prev_clip.bottom) <= bottom
                )
                if not already_confined:
                    self._ensure_cursor_in_bounds(bounds)
                    clip_rect = wintypes.RECT(left, top, right, bottom)
                    clipped = bool(self.user32.ClipCursor(ctypes.byref(clip_rect)))
                    if not clipped and (dx != 0 or dy != 0):
                        self._ensure_cursor_in_bounds(bounds, predicted_delta=(dx, dy))
        except Exception:
            clipped = False
        return (prev_clip, has_prev, clipped)

    def _restore_cursor_clip(self, prev_clip: wintypes.RECT, has_prev: bool) -> None:
        try:
            with self._per_monitor_dpi():
                self.user32.ClipCursor(ctypes.byref(prev_clip) if has_prev else None)
        except Exception:
            pass

    @contextmanager
    def _borrowed_cursor(
        self,
        screen_x: int,
        screen_y: int,
        *,
        enabled: bool = True,
        lease_ms: int = 450,
    ):
        from maapetit.agent.mouse_guard import guarded_borrowed_cursor

        clip_rect = (
            self._clickable_screen_bounds(margin_px=2, check_work_area=True)
            if enabled
            else None
        )
        with guarded_borrowed_cursor(
            screen_x,
            screen_y,
            enabled=enabled,
            clickable_check=lambda sx, sy: self._screen_point_clickable(
                sx, sy, margin_px=2, check_work_area=True
            ),
            per_monitor_dpi=self._per_monitor_dpi,
            stopped=self.stopped,
            ready=self.capturable,
            lease_ms=lease_ms,
            clip_rect=clip_rect,
        ) as lease:
            yield lease

    def _send_window_message(  # noqa: PLR0913 - internal Win32 helper
        self,
        msg: int,
        wparam: int,
        lparam: int,
        error_label: str,
        *,
        allow_post_fallback: bool = False,
        ignore_stop: bool = False,
    ) -> bool:
        if not self.hwnd or not self.user32.IsWindow(self.hwnd):
            return False
        if not ignore_stop and self.stopped():
            return False
        result = ctypes.c_size_t(0)
        ctypes.set_last_error(0)
        ok = self.user32.SendMessageTimeoutW(
            self.hwnd,
            msg,
            wparam,
            lparam,
            _SMTO_NORMAL,
            _WINDOW_SEND_TIMEOUT_MS,
            ctypes.byref(result),
        )
        if ok:
            return True
        return self._handle_send_message_failure(
            msg, wparam, lparam, error_label, allow_post_fallback
        )

    def _handle_send_message_failure(  # noqa: PLR0913 - mirrors _send_window_message args
        self,
        msg: int,
        wparam: int,
        lparam: int,
        error_label: str,
        allow_post_fallback: bool,
    ) -> bool:
        err = ctypes.get_last_error()
        if allow_post_fallback and err in (0, _ERROR_TIMEOUT) and self.user32.IsWindow(self.hwnd):
            ctypes.set_last_error(0)
            if self.user32.PostMessageW(self.hwnd, msg, wparam, lparam):
                return True
            err = ctypes.get_last_error() or err
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or err in (0, _ERROR_TIMEOUT):
            return False
        raise NavigationError(f"无法向游戏窗口发送{error_label}（错误 {err}）。")

    def _wake_background_window(self, pause=None) -> bool:
        if not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if not self.foreground():
            if not self._send_window_message(
                _WM_ACTIVATE, _WA_ACTIVE, 0, "后台激活通知", allow_post_fallback=True
            ):
                return False
            self._send_window_message(_WM_SETFOCUS, 0, 0, "后台焦点通知", allow_post_fallback=True)
            if pause is not None:
                pause(0.015)
            else:
                wall_time.sleep(0.015)
        return not self.stopped()

    def _window_point_coords(
        self,
        x: float,
        y: float,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        check_work_area: bool = True,
    ) -> tuple[int, int, int, int, int] | None:
        ref_w, ref_h = ref_size
        if (
            type(x) not in (int, float)
            or type(y) not in (int, float)
            or not (x == x and y == y)
            or ref_w <= 0
            or ref_h <= 0
            or not self.user32.IsWindow(self.hwnd)
        ):
            return None
        with self._per_monitor_dpi():
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return None
            width, height = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if width <= 0 or height <= 0:
                return None
            cx = max(0, min(width - 1, round(float(x) * width / ref_w)))
            cy = max(0, min(height - 1, round(float(y) * height / ref_h)))
            pt = wintypes.POINT(cx, cy)
            if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
                return None
            sx, sy = int(pt.x), int(pt.y)
            if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=check_work_area):
                return None
            return (_pack_lparam(cx, cy), sx, sy, cx, cy)

    def _activate_window(self, target_hwnd: int) -> bool:
        if (
            not target_hwnd
            or not self.user32.IsWindow(target_hwnd)
            or not self.user32.IsWindowVisible(target_hwnd)
        ):
            return False
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        if self.user32.SetForegroundWindow(target_hwnd):
            if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
                return True
        self._attach_and_focus(target_hwnd)
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        self.user32.keybd_event(18, 0, 0x0002, 0)
        self.user32.BringWindowToTop(target_hwnd)
        self.user32.SetForegroundWindow(target_hwnd)
        return int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd)

    def _attach_and_focus(self, target_hwnd: int) -> None:
        cur_tid = int(self.kernel32.GetCurrentThreadId())
        fg_hwnd = int(self.user32.GetForegroundWindow() or 0)
        fg_tid = int(self.user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(self.user32.GetWindowThreadProcessId(target_hwnd, None))
        attached: list[int] = []
        try:
            for tid in dict.fromkeys((fg_tid, target_tid)):
                if tid and tid != cur_tid and self.user32.AttachThreadInput(cur_tid, tid, True):
                    attached.append(tid)
            if self.user32.IsIconic(target_hwnd):
                self.user32.ShowWindow(target_hwnd, 9)
            self.user32.BringWindowToTop(target_hwnd)
            self.user32.SetForegroundWindow(target_hwnd)
        finally:
            for tid in reversed(attached):
                self.user32.AttachThreadInput(cur_tid, tid, False)

    def pulse_key_brief_focus(self, key: int) -> bool:
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)
        from maapetit.agent.mouse_guard import yield_for_user_idle

        if not yield_for_user_idle(
            stopped=self.stopped,
            ready=self.capturable,
            game_foreground=self.foreground,
        ):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)
        return self._brief_focus_and_pulse(key)

    def _brief_focus_and_pulse(self, key: int) -> bool:
        prev_hwnd = int(self.user32.GetForegroundWindow() or 0)
        succeeded = False
        try:
            if not self._activate_window(self.hwnd):
                self.controller.post_key_up(18).wait()
            if self._wait_foreground_until(wall_time.monotonic() + 0.32):
                wall_time.sleep(0.15)
                if self.foreground() and not self.stopped():
                    succeeded = bool(self.controller.post_click_key(key).wait().succeeded)
                    wall_time.sleep(0.10)
        finally:
            if prev_hwnd and prev_hwnd != self.hwnd:
                self._restore_previous_window(prev_hwnd)
        return succeeded

    def _wait_foreground_until(self, deadline: float) -> bool:
        while not self.foreground() and wall_time.monotonic() < deadline:
            if self.stopped():
                return False
            wall_time.sleep(0.015)
        return self.foreground() and not self.stopped()

    def _restore_previous_window(self, prev_hwnd: int) -> None:
        for _ in range(3):
            if self._activate_window(prev_hwnd):
                return
            wall_time.sleep(0.03)

    def input_character(self, char: str) -> bool:
        if len(char) != 1 or not char.isascii() or not char.isalnum():
            return False
        if self.stopped() or not self.foreground():
            return False
        return bool(self.user32.PostMessageW(self.hwnd, 0x0102, ord(char), 1))

    def click_window_key(self, key: int, pause=None, seconds: float = 0.05) -> bool:
        if type(key) is not int or not 0 < key < 256 or not 0.01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if not self.foreground():
            self.user32.PostMessageW(self.hwnd, _WM_ACTIVATE, _WA_ACTIVE, 0)
            self.user32.PostMessageW(self.hwnd, _WM_SETFOCUS, 0, 0)
        scan = self.user32.MapVirtualKeyW(key, 4)
        extended = (scan >> 8) in (0xE0, 0xE1)
        flags = 1 | ((scan & 0xFF) << 16) | (int(extended) << 24)
        down, up = (0x0104, 0x0105) if key in (18, 164, 165) else (0x0100, 0x0101)
        if not self.user32.PostMessageW(self.hwnd, down, key, flags):
            raise NavigationError(f"无法向游戏窗口发送后台按键（错误 {ctypes.get_last_error()}）。")
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            if self.user32.IsWindow(self.hwnd):
                self.user32.PostMessageW(self.hwnd, up, key, flags | 0xC0000000)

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
        if not 0.01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=bool(with_cursor_pos))
        if coords is None or not self._wake_background_window(pause):
            return False
        lparam, screen_x, screen_y, _, _ = coords
        with self._borrowed_cursor(screen_x, screen_y, enabled=with_cursor_pos, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            return self._perform_bg_click(lparam, cursor_ok, pause, seconds, with_cursor_pos, hold_alt)

    def _perform_bg_click(  # noqa: PLR0913 - internal split of click_window_pos
        self,
        lparam: int,
        cursor_ok,
        pause,
        seconds: float,
        with_cursor_pos: bool,
        hold_alt: bool,
    ) -> bool:
        alt_up_lp = self._maybe_post_alt_down(hold_alt)
        try:
            if with_cursor_pos:
                wall_time.sleep(0.002)
            if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
                return False
            wall_time.sleep(0.06 if with_cursor_pos else 0.01)
            if with_cursor_pos:
                cursor_ok.renew(350)
            if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lparam, "后台鼠标点击"):
                return False
            pressed = self._hold_and_release_bg_lmb(lparam, pause, seconds, with_cursor_pos)
            if with_cursor_pos:
                wall_time.sleep(0.025)
                return pressed and not self.stopped()
            return pressed
        finally:
            if alt_up_lp is not None and self.user32.IsWindow(self.hwnd):
                self.user32.PostMessageW(self.hwnd, 0x0105, 18, alt_up_lp)

    def _maybe_post_alt_down(self, hold_alt: bool) -> int | None:
        if not hold_alt:
            return None
        alt_scan = int(self.user32.MapVirtualKeyW(18, 4))
        alt_down_lp = 1 | ((alt_scan & 0xFF) << 16) | (1 << 29)
        self.user32.PostMessageW(self.hwnd, 0x0104, 18, alt_down_lp)
        wall_time.sleep(0.045)
        return alt_down_lp | 0xC0000000

    def _hold_and_release_bg_lmb(
        self,
        lparam: int,
        pause,
        seconds: float,
        with_cursor_pos: bool,
    ) -> bool:
        try:
            if with_cursor_pos or pause is None:
                wall_time.sleep(seconds)
                return not self.stopped()
            return bool(pause(seconds))
        finally:
            self._send_window_message(
                _WM_LBUTTONUP, 0, lparam, "后台鼠标点击释放", allow_post_fallback=True, ignore_stop=True
            )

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
        c0 = self._window_point_coords(begin[0], begin[1], ref_size=ref_size, check_work_area=True)
        c1 = self._window_point_coords(end[0], end[1], ref_size=ref_size, check_work_area=True)
        if c0 is None or c1 is None or not self._wake_background_window():
            return False
        duration_s = max(0.08, min(1.5, float(duration_ms or 160) / 1000.0))
        hold_s = max(0.0, min(1.0, float(end_hold_ms or 0) / 1000.0))
        with self._borrowed_cursor(c0[1], c0[2], enabled=True, lease_ms=500) as cursor_lease:
            if not cursor_lease:
                return False
            return self._execute_bg_swipe(c0, c1, cursor_lease, duration_s, hold_s)

    def _execute_bg_swipe(  # noqa: PLR0913 - internal split of swipe_window_pos
        self,
        c0: tuple[int, int, int, int, int],
        c1: tuple[int, int, int, int, int],
        cursor_lease,
        duration_s: float,
        hold_s: float,
    ) -> bool:
        lp0, sx0, sy0, cx0, cy0 = c0
        lp1, sx1, sy1, cx1, cy1 = c1
        wall_time.sleep(0.002)
        if not self._send_window_message(_WM_MOUSEMOVE, 0, lp0, "后台拖动起点", allow_post_fallback=True):
            return False
        wall_time.sleep(0.02)
        if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lp0, "后台拖动按下"):
            return False
        last_lp = [lp0]
        try:
            wall_time.sleep(0.015)
            start = self._prime_bg_drag(c0, c1, cursor_lease, hold_s > 0.0, last_lp)
            if start is None:
                return False
            if not self._run_bg_drag_loop(start, (cx1, cy1, sx1, sy1), cursor_lease, duration_s, hold_s > 0.0, last_lp):
                return False
            if last_lp[0] != lp1 and not self._move_bg_cursor(cx1, cy1, sx1, sy1, cursor_lease, last_lp):
                return False
            return self._finish_bg_drag_hold(cursor_lease, hold_s)
        finally:
            self._send_window_message(
                _WM_LBUTTONUP, 0, last_lp[0], "后台拖动释放", allow_post_fallback=True, ignore_stop=True
            )
            wall_time.sleep(0.02)

    def _move_bg_cursor(  # noqa: PLR0913 - internal coordinate move helper
        self,
        cx: int,
        cy: int,
        sx: int,
        sy: int,
        cursor_lease,
        last_lp: list[int],
    ) -> bool:
        if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=True):
            return False
        last_lp[0] = _pack_lparam(cx, cy)
        cursor_lease.renew(400)
        with self._per_monitor_dpi():
            self.user32.SetCursorPos(sx, sy)
        return self._send_window_message(
            _WM_MOUSEMOVE, _MK_LBUTTON, last_lp[0], "后台拖动轨迹", allow_post_fallback=True
        )

    def _prime_bg_drag(  # noqa: PLR0913 - internal swipe helper
        self,
        c0: tuple[int, int, int, int, int],
        c1: tuple[int, int, int, int, int],
        cursor_lease,
        use_eased: bool,
        last_lp: list[int],
    ) -> tuple[int, int, int, int] | None:
        _, sx0, sy0, cx0, cy0 = c0
        _, sx1, sy1, cx1, cy1 = c1
        dist_px = ((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) ** 0.5
        if not use_eased or dist_px < 40.0:
            return (cx0, cy0, sx0, sy0)
        prime_frac = min(14.0, dist_px * 0.10) / dist_px
        pcx = int(round(cx0 + (cx1 - cx0) * prime_frac))
        pcy = int(round(cy0 + (cy1 - cy0) * prime_frac))
        psx = int(round(sx0 + (sx1 - sx0) * prime_frac))
        psy = int(round(sy0 + (sy1 - sy0) * prime_frac))
        if not self._move_bg_cursor(pcx, pcy, psx, psy, cursor_lease, last_lp):
            return None
        wall_time.sleep(0.014)
        return (pcx, pcy, psx, psy)

    def _run_bg_drag_loop(  # noqa: PLR0913 - internal swipe loop
        self,
        start: tuple[int, int, int, int],
        end: tuple[int, int, int, int],
        cursor_lease,
        duration_s: float,
        use_eased: bool,
        last_lp: list[int],
    ) -> bool:
        scx, scy, ssx, ssy = start
        ecx, ecy, esx, esy = end
        t0 = wall_time.monotonic()
        last_c = (scx, scy)
        while not self.stopped() and self.capturable():
            elapsed = wall_time.monotonic() - t0
            if elapsed <= 0.0:
                wall_time.sleep(min(0.014, duration_s))
                continue
            u = min(1.0, elapsed / duration_s)
            ratio = (1.0 - (1.0 - u) ** 3) if use_eased else u
            cx = round(scx + (ecx - scx) * ratio)
            cy = round(scy + (ecy - scy) * ratio)
            sx = round(ssx + (esx - ssx) * ratio)
            sy = round(ssy + (esy - ssy) * ratio)
            if (cx, cy) != last_c or u >= 1.0:
                if not self._move_bg_cursor(cx, cy, sx, sy, cursor_lease, last_lp):
                    return False
                last_c = (cx, cy)
            if u >= 1.0:
                return True
            remaining = duration_s - (wall_time.monotonic() - t0)
            if remaining > 0.0:
                wall_time.sleep(min(0.014, remaining))
        return False

    def _finish_bg_drag_hold(self, cursor_lease, hold_s: float) -> bool:
        if hold_s <= 0.0:
            wall_time.sleep(0.03)
            return not self.stopped()
        hold_deadline = wall_time.monotonic() + hold_s
        while not self.stopped() and self.capturable():
            cursor_lease.renew(400)
            remaining = hold_deadline - wall_time.monotonic()
            if remaining <= 0.0:
                return not self.stopped()
            wall_time.sleep(min(0.025, remaining))
        return False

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
        coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
        if coords is None or not self._wake_background_window():
            return False
        lparam, screen_x, screen_y, _, _ = coords
        screen_lparam = _pack_lparam(screen_x, screen_y)
        repeat = max(1, min(12, int(steps or 1)))
        gap = max(0.0, min(0.2, float(step_interval)))
        with self._borrowed_cursor(screen_x, screen_y, enabled=True, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            return self._send_bg_scroll_ticks(lparam, screen_lparam, cursor_ok, (dx, dy), (repeat, gap))

    def _send_bg_scroll_ticks(  # noqa: PLR0913 - internal split of scroll_window_pos
        self,
        lparam: int,
        screen_lparam: int,
        cursor_ok,
        deltas: tuple[int, int],
        pacing: tuple[int, float],
    ) -> bool:
        dx, dy = deltas
        repeat, gap = pacing
        wall_time.sleep(0.002)
        if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
            return False
        wall_time.sleep(0.04)
        for idx in range(repeat):
            if self.stopped() or not self.capturable():
                return False
            cursor_ok.renew(350)
            if not self._post_scroll_delta(dx, dy, screen_lparam):
                return False
            if idx + 1 < repeat and gap > 0.0:
                wall_time.sleep(gap)
        wall_time.sleep(0.03)
        return not self.stopped()

    def _post_scroll_delta(self, dx: int, dy: int, screen_lparam: int) -> bool:
        if dy:
            delta_y = max(-32768, min(32767, round(dy)))
            if not self._send_window_message(_WM_MOUSEWHEEL, (delta_y & 0xFFFF) << 16, screen_lparam, "后台滚轮消息"):
                return False
        if dx:
            delta_x = max(-32768, min(32767, round(dx)))
            if not self._send_window_message(_WM_MOUSEHWHEEL, (delta_x & 0xFFFF) << 16, screen_lparam, "后台横向滚轮消息"):
                return False
        return True

    def bg_left_down(self) -> bool:
        if self.stopped() or not self.capturable():
            return False
        if self._bg_left_held:
            return True
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return False
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return False
        lparam = _pack_lparam(width // 2, height // 2)
        posted = bool(
            self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, 0, lparam)
            and self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, _MK_LBUTTON, lparam)
        )
        if posted:
            self._bg_left_held = True
            self._bg_left_lparam = lparam
        return posted

    def _post_bg_left_up(self, lparam: int) -> bool:
        if not self.user32.IsWindow(self.hwnd):
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if not posted:
            posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if posted:
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        _LOGGER.warning(
            "Background PostMessageW WM_LBUTTONUP failed (hwnd=%s, lparam=0x%x); keeping held state for retry.",
            self.hwnd,
            lparam,
        )
        return False

    def bg_left_up(self) -> bool:
        if not self._bg_left_held:
            return True
        return self._post_bg_left_up(self._bg_left_lparam)

    def release_key(self, key: int, *, strict: bool = False) -> None:
        del strict
        if key not in self.held:
            return
        try:
            if self.poll_input_focus():
                try:
                    released = self.controller.post_key_up(key).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_key_up(key)
            else:
                self.force_key_up(key)
        finally:
            self.held.discard(key)

    def release_mouse(self, button: int) -> None:
        if button not in self.buttons:
            return
        try:
            if self.poll_input_focus():
                try:
                    released = self.controller.post_touch_up(button).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_mouse_up(button)
            else:
                self.force_release_mouse(button)
        finally:
            self.buttons.discard(button)

    def force_release_mouse(self, button: int = 0) -> None:
        self.force_mouse_up(button)
        if button == 0 and self.user32.IsWindow(self.hwnd):
            lparam = self._bg_left_lparam
            if not lparam:
                rect = wintypes.RECT()
                if self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
                    cx = max(1, (rect.right - rect.left) // 2)
                    cy = max(1, (rect.bottom - rect.top) // 2)
                    lparam = _pack_lparam(cx, cy)
            self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam)

    def force_key_up(self, key: int) -> None:
        extended = key in {33, 34, 35, 36, 37, 38, 39, 40, 45, 46, 163, 165}
        self.user32.keybd_event(key, 0, 0x0002 | (0x0001 if extended else 0), 0)

    def force_mouse_up(self, button: int) -> None:
        self.user32.mouse_event(
            {0: 0x0004, 1: 0x0010, 2: 0x0040, 3: 0x0100, 4: 0x0100}[button],
            0,
            0,
            button - 2 if button >= 3 else 0,
            0,
        )

    def mouse_down(
        self,
        button: int = 0,
        *,
        verify_position: Callable[[], None] | None = None,
    ) -> None:
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        self.check()
        if not self._ensure_cursor_in_bounds():
            raise NavigationError("游戏窗口当前无安全可点击区域，已取消鼠标按下以防误触外部窗口。")
        if verify_position is not None:
            verify_position()
        self.check_continuous_focus()
        self.buttons.add(button)
        flags = {0: 0x0002, 1: 0x0008, 2: 0x0020, 3: 0x0080, 4: 0x0080}[button]
        if not _dispatch_send_mouse(self.user32, flags, data=button - 2 if button >= 3 else 0):
            self.buttons.discard(button)
            raise NavigationError("鼠标动作输入失败。")

    def wheel_tick(self, delta: int) -> bool:
        return self.poll_input_focus() and _dispatch_send_mouse(self.user32, 0x0800, data=delta)

    def _relative_move_fallback(self, dx: int, dy: int) -> bool:
        return _dispatch_send_mouse(self.user32, 0x0001, dx=dx, dy=dy)


def _clip_to_work_area(
    bounds: tuple[int, int, int, int],
    mon: tuple[int, int, int, int],
    work: tuple[int, int, int, int],
    margin_px: int,
) -> tuple[int, int, int, int] | None:
    left, top, right, bottom = bounds
    pad = max(0, int(margin_px))
    s_left = work[0] + pad if work[0] > mon[0] else work[0]
    s_top = work[1] + pad if work[1] > mon[1] else work[1]
    s_right = work[2] - pad if work[2] < mon[2] else work[2]
    s_bottom = work[3] - pad if work[3] < mon[3] else work[3]
    left = max(left, s_left)
    top = max(top, s_top)
    right = min(right, s_right)
    bottom = min(bottom, s_bottom)
    if left >= right or top >= bottom:
        return None
    return (left, top, right, bottom)
