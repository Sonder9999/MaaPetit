"""Offline unit tests for input ownership leases, shutdown zeroing, and viewport metrics."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest

from maapetit.agent import task_control
from maapetit.agent.navigation.controller import (
    ControllerInputTransport,
    InputAdmissionClosedError,
    InputBusyError,
    InputCommand,
    InputGuardCheck,
    InputOwnershipRegistry,
    InputPhysicalObservation,
    InputPhysicalState,
    InputReleaseFault,
    InputSessionOptions,
    InputShutdownCoordinator,
    NormalizedViewport,
    OwnedInputSession,
    ScreenMetricProfile,
    ShutdownParticipant,
    ShutdownReportWriter,
    Uv,
    UvRect,
)
from maapetit.agent.task_control import TaskStopped


class _DoneJob:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self) -> _DoneJob:
        return self


class _FakeController:
    def __init__(self) -> None:
        self.info: dict[str, object] = {"type": "linux"}
        self.connected = True
        self.events: list[tuple[object, ...]] = []
        self.fail_up_attempts = 0
        self.fail_motion = False

    def post_key_down(self, key: int) -> _DoneJob:
        self.events.append(("key_down", key))
        return _DoneJob(True)

    def post_key_up(self, key: int) -> _DoneJob:
        if self.fail_up_attempts > 0:
            self.fail_up_attempts -= 1
            self.events.append(("key_up_fail", key))
            return _DoneJob(False)
        self.events.append(("key_up", key))
        return _DoneJob(True)

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("touch_down", x, y, contact))
        return _DoneJob(True)

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("touch_move", x, y, contact))
        return _DoneJob(True)

    def post_touch_up(self, contact: int = 0) -> _DoneJob:
        if self.fail_up_attempts > 0:
            self.fail_up_attempts -= 1
            self.events.append(("touch_up_fail", contact))
            return _DoneJob(False)
        self.events.append(("touch_up", contact))
        return _DoneJob(True)

    def post_scroll(self, dx: int, dy: int) -> _DoneJob:
        self.events.append(("scroll", dx, dy))
        return _DoneJob(not self.fail_motion)

    def post_relative_move(self, dx: int, dy: int) -> _DoneJob:
        self.events.append(("relative_move", dx, dy))
        return _DoneJob(not self.fail_motion)

    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("click", x, y, contact))
        return _DoneJob(True)

    def post_click_key(self, key: int) -> _DoneJob:
        self.events.append(("click_key", key))
        return _DoneJob(True)

    def post_swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration: int, contact: int = 0, pressure: int = 1
    ) -> _DoneJob:
        del pressure
        self.events.append(("swipe", x1, y1, x2, y2, duration, contact))
        return _DoneJob(True)


class _FakeClock:
    def __init__(self, start_ms: int = 1000) -> None:
        self.ms = start_ms
        self.on_sleep = None

    def now_ms(self) -> int:
        return self.ms

    def sleep(self, seconds: float) -> None:
        self.ms += max(1, round(seconds * 1000))
        if self.on_sleep is not None:
            self.on_sleep()


def _make_session(
    *,
    registry: InputOwnershipRegistry | None = None,
    controller: _FakeController | None = None,
    clock: _FakeClock | None = None,
    stopped=None,
    focus_check=None,
    guard=None,
    release_attempts: int = 3,
) -> tuple[OwnedInputSession, InputOwnershipRegistry, _FakeController, _FakeClock]:
    clk = clock or _FakeClock()
    reg = registry or InputOwnershipRegistry(clock_ms=clk.now_ms)
    ctrl = controller or _FakeController()
    transport = ControllerInputTransport(ctrl)
    opts = InputSessionOptions(
        registry=reg,
        transport=transport,
        viewport=NormalizedViewport(0, 0, 1280, 720, dpi=96, revision=1),
        stopped=stopped or (lambda: False),
        focus_check=focus_check,
        guard=guard,
        clock_ms=reg.now_ms,
        sleep_fn=clk.sleep,
        release_attempts=release_attempts,
        release_interval_ms=5,
        focus_resume_stable_ms=100,
    )
    return OwnedInputSession(opts), reg, ctrl, clk


def test_exclusive_session_blocks_concurrent_owner_and_allows_reuse_after_exit() -> None:
    clock = _FakeClock()
    registry = InputOwnershipRegistry(clock_ms=clock.now_ms)
    session1, _, _, _ = _make_session(registry=registry, clock=clock)

    with session1:
        with pytest.raises(InputBusyError):
            _make_session(registry=registry, clock=clock)

    assert registry.owned_counts() == (0, 0, 0)
    session2, _, _, _ = _make_session(registry=registry, clock=clock)
    with session2:
        assert session2.owned_keys == 0
    assert registry.owned_counts() == (0, 0, 0)


def test_pressed_releases_keys_and_mouse_in_reverse_order_with_zero_invariant() -> None:
    session, registry, ctrl, _ = _make_session()
    with session:
        with session.pressed(
            [
                InputCommand(code=87, is_down=True, device="keyboard"),
                InputCommand(code=16, is_down=True, device="keyboard"),
                InputCommand(code=1, is_down=True, device="mouse"),
            ]
        ):
            assert session.owned_keys == 2
            assert session.owned_buttons == 1
            assert session.in_flight == 0
        assert session.owned_keys == 0
        assert session.owned_buttons == 0
        assert session.in_flight == 0

    assert registry.owned_counts() == (0, 0, 0)
    assert ctrl.events == [
        ("key_down", 87),
        ("key_down", 16),
        ("touch_down", 640, 360, 1),
        ("touch_up", 1),
        ("key_up", 16),
        ("key_up", 87),
    ]


def test_uncaught_exception_forces_full_zeroing_without_swallowing_error() -> None:
    session, registry, ctrl, _ = _make_session()

    with pytest.raises(RuntimeError, match="boom"):
        with session:
            # Acquire without inner context manager so session.__exit__ must drain it.
            session.pressed(
                [
                    InputCommand(code=87, is_down=True, device="keyboard"),
                    InputCommand(code=1, is_down=True, device="mouse"),
                ]
            )
            assert session.owned_keys == 1
            assert session.owned_buttons == 1
            raise RuntimeError("boom")

    assert session.owned_keys == 0
    assert session.owned_buttons == 0
    assert session.in_flight == 0
    assert registry.owned_counts() == (0, 0, 0)
    assert ("touch_up", 1) in ctrl.events
    assert ("key_up", 87) in ctrl.events


def test_task_stopped_propagates_and_guarantees_zero_residual_inputs() -> None:
    clock = _FakeClock(start_ms=1000)
    stop_flag = {"stopped": False}

    def _on_sleep() -> None:
        if clock.ms >= 1060:
            stop_flag["stopped"] = True

    clock.on_sleep = _on_sleep
    session, registry, ctrl, _ = _make_session(
        clock=clock,
        stopped=lambda: stop_flag["stopped"],
    )

    with pytest.raises(TaskStopped):
        with session:
            session.hold([InputCommand(code=87, is_down=True, device="keyboard")], 0.5)

    assert session.is_stopped
    assert session.owned_keys == 0
    assert session.owned_buttons == 0
    assert session.in_flight == 0
    assert registry.owned_counts() == (0, 0, 0)
    assert ctrl.events == [("key_down", 87), ("key_up", 87)]


def test_focus_loss_mid_hold_releases_immediately_and_resumes_after_stability() -> None:
    clock = _FakeClock(start_ms=1000)
    focus = {"fg": True}

    def _on_sleep() -> None:
        if 1040 <= clock.ms < 1100:
            focus["fg"] = False
        elif clock.ms >= 1100:
            focus["fg"] = True

    clock.on_sleep = _on_sleep
    session, registry, ctrl, _ = _make_session(
        clock=clock,
        focus_check=lambda: focus["fg"],
    )

    with session:
        session.hold([InputCommand(code=87, is_down=True, device="keyboard")], 0.25)
        assert session.owned_keys == 0
        assert not session.is_paused_for_focus
        # Admission stays open after focus recovery so follow-up input still works.
        with session.pressed([InputCommand(code=68, is_down=True, device="keyboard")]):
            assert session.owned_keys == 1

    assert registry.owned_counts() == (0, 0, 0)
    assert ctrl.events == [("key_down", 87), ("key_up", 87), ("key_down", 68), ("key_up", 68)]


def test_release_retries_succeed_on_transient_failure_and_raise_fault_on_exhaustion() -> None:
    ctrl_ok = _FakeController()
    ctrl_ok.fail_up_attempts = 2
    session_ok, registry_ok, _, _ = _make_session(controller=ctrl_ok, release_attempts=4)
    with session_ok:
        with session_ok.pressed([InputCommand(code=87, is_down=True, device="keyboard")]):
            pass
    assert not session_ok.release_fault
    assert registry_ok.owned_counts() == (0, 0, 0)

    ctrl_bad = _FakeController()
    ctrl_bad.fail_up_attempts = 10
    session_bad, _, _, _ = _make_session(controller=ctrl_bad, release_attempts=2)
    with pytest.raises(InputReleaseFault):
        with session_bad:
            session_bad.pressed([InputCommand(code=87, is_down=True, device="keyboard")])
    assert session_bad.release_fault


def test_shutdown_coordinator_freezes_drains_and_writes_report_only_on_issue(tmp_path: Path) -> None:
    clock = _FakeClock(start_ms=5000)
    registry = InputOwnershipRegistry(clock_ms=clock.now_ms)
    ctrl = _FakeController()
    transport = ControllerInputTransport(ctrl)
    session, _, _, _ = _make_session(registry=registry, controller=ctrl, clock=clock)

    session.pressed([InputCommand(code=87, is_down=True, device="keyboard")])
    assert registry.owned_counts() == (1, 0, 0)

    writer = ShutdownReportWriter(tmp_path, write_only_on_issue=True)
    stopped_called: list[int] = []
    participant = ShutdownParticipant(
        name="nav-worker",
        request_stop=lambda dl: stopped_called.append(dl),
        wait_complete=lambda _dl: None,
    )
    coordinator = InputShutdownCoordinator(
        registry,
        participants=(participant,),
        report_writer=writer,
        clock_ms=clock.now_ms,
    )

    report = coordinator.shutdown("user_stop", budget_ms=1000)
    assert report.is_clean
    assert (report.owned_keys, report.owned_buttons, report.in_flight) == (0, 0, 0)
    assert len(stopped_called) == 1
    assert list(tmp_path.glob("input-shutdown-*.json")) == []
    # Admission is now frozen: subsequent transient ops fail cleanly.
    with pytest.raises(InputAdmissionClosedError):
        registry.submit_transient(session.owner, session._mouse_route, lambda: transport.send_motion(1, 0))

    # Now verify non-clean shutdown writes diagnostic JSON report.
    bad_ctrl = _FakeController()
    bad_ctrl.fail_up_attempts = 10
    bad_reg = InputOwnershipRegistry(clock_ms=clock.now_ms)
    bad_session, _, _, _ = _make_session(registry=bad_reg, controller=bad_ctrl, clock=clock, release_attempts=1)
    bad_session.pressed([InputCommand(code=65, is_down=True, device="keyboard")])
    bad_coord = InputShutdownCoordinator(bad_reg, report_writer=writer, clock_ms=clock.now_ms)
    bad_report = bad_coord.shutdown("fault_test", budget_ms=500)
    assert not bad_report.is_clean
    assert bad_report.owned_keys == 1
    reports = list(tmp_path.glob("input-shutdown-*.json"))
    assert len(reports) == 1


def test_viewport_and_metric_profile_adapt_raw_counts_across_aspect_ratios() -> None:
    vp_2k = NormalizedViewport(100, 40, 2560, 1440, dpi=144, revision=1)
    assert vp_2k.is_valid
    assert vp_2k.to_screen(Uv(0.5, 0.5)) == (1380, 760)
    assert vp_2k.matches_cursor(Uv(0.5, 0.5), (1382, 761), tolerance=0.003)
    assert not vp_2k.matches_cursor(Uv(0.5, 0.5), (1500, 760), tolerance=0.003)
    assert vp_2k.try_client_rect(UvRect(0.25, 0.5, 0.75, 1.0)) == (640, 720, 1920, 1440)

    vp_ultrawide = NormalizedViewport(0, 0, 3440, 1440, dpi=96, revision=2)
    base = ScreenMetricProfile.cn_2k()
    adapted = ScreenMetricProfile.for_viewport(vp_ultrawide)
    assert adapted.base_width == 3440
    assert adapted.dx_per_width_per_deg * adapted.base_width == pytest.approx(
        base.dx_per_width_per_deg * base.base_width
    )
    assert adapted.requires_recalibration(vp_2k, base)


def test_click_scroll_and_relative_move_track_in_flight_and_guard_viewport() -> None:
    session, registry, ctrl, _ = _make_session(
        guard=lambda vp: InputGuardCheck(allowed=True, viewport=vp)
    )
    with session:
        session.click(Uv(0.5, 0.5), button=0)
        session.scroll(Uv(0.5, 0.5), detents=-2, spacing=0.0)
        moved = session.move_relative(0.1, 0.0)
        assert moved == 128
        assert session.in_flight == 0
        assert session.owned_buttons == 0

    assert registry.owned_counts() == (0, 0, 0)
    assert ("touch_move", 640, 360, 0) in ctrl.events
    assert ("touch_down", 640, 360, 0) in ctrl.events
    assert ("touch_up", 0) in ctrl.events
    assert ("scroll", 0, -120) in ctrl.events
    assert ("relative_move", 128, 0) in ctrl.events


def test_foreground_session_input_registry_drains_on_release_inputs() -> None:
    context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, post_stop=lambda: None),
        get_node_data=lambda _name: {},
    )
    fg_session = task_control.ForegroundSession(context)
    ctrl = _FakeController()
    session, _, _, _ = _make_session(registry=fg_session.input_registry, controller=ctrl)
    fg_session.register(session)

    session.pressed([InputCommand(code=87, is_down=True, device="keyboard")])
    assert fg_session.input_registry.owned_counts() == (1, 0, 0)

    fg_session.release_inputs()
    assert fg_session.input_registry.owned_counts() == (0, 0, 0)
    assert ("key_up", 87) in ctrl.events
    session.close()
