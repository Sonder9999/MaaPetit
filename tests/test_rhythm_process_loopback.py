"""Offline unit tests for WASAPI process-loopback capture and audio-vision fusion."""
from __future__ import annotations

import ctypes
import threading
import time
import unittest

import numpy as np

from maapetit.agent import rhythm_audio_capture as rac
from maapetit.agent import rhythm_audio_fusion as raf
from maapetit.agent import rhythm_vision as rv
from maapetit.agent.task_control import TaskStopped


class _FakeWasapiBackend:
    """In-memory mock WASAPI backend for deterministic offline tests."""

    def __init__(
        self,
        *,
        fail_process: bool = False,
        fail_system: bool = False,
        emit_chunks: int = 3,
        block_until_stop: bool = False,
    ) -> None:
        self.fail_process = fail_process
        self.fail_system = fail_system
        self.emit_chunks = emit_chunks
        self.block_until_stop = block_until_stop
        self.process_calls: list[int] = []
        self.system_calls = 0
        self.loop_exited = threading.Event()

    def open_process_loopback(
        self,
        target_pid: int,
        target_sample_rate: int,
    ) -> tuple[int, rac.AudioFormatInfo]:
        self.process_calls.append(target_pid)
        if self.fail_process:
            raise OSError("mock ActivateAudioInterfaceAsync failure")
        return 1001, rac.AudioFormatInfo(target_sample_rate, 1, 32, 4, True)

    def open_system_loopback(self) -> tuple[int, rac.AudioFormatInfo]:
        self.system_calls += 1
        if self.fail_system:
            raise OSError("mock default render endpoint unavailable")
        return 2002, rac.AudioFormatInfo(48000, 2, 32, 8, True)

    def run_capture_loop(
        self,
        audio_client_ptr: int,
        fmt: rac.AudioFormatInfo,
        target_sample_rate: int,
        stop_event: threading.Event,
        on_started,
        on_frame,
        now_fn,
    ) -> None:
        del audio_client_ptr, fmt
        on_started()
        try:
            for _ in range(self.emit_chunks):
                if stop_event.is_set():
                    break
                on_frame(
                    rac.AudioFrameChunk(
                        samples=np.full(480, 0.2, dtype=np.float32),
                        sample_rate=target_sample_rate,
                        timestamp=now_fn(),
                        silent=False,
                    )
                )
            if self.block_until_stop:
                stop_event.wait(timeout=5.0)
        finally:
            self.loop_exited.set()


class TestWasapiStructAbi(unittest.TestCase):
    def test_activation_params_and_propvariant_64bit_layout(self) -> None:
        # AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS: 8 bytes (TargetProcessId@0, ProcessLoopbackMode@4)
        self.assertEqual(ctypes.sizeof(rac.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS), 8)
        self.assertEqual(rac.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS.TargetProcessId.offset, 0)
        self.assertEqual(rac.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS.ProcessLoopbackMode.offset, 4)

        # AUDIOCLIENT_ACTIVATION_PARAMS: 12 bytes (ActivationType@0, ProcessLoopbackParams@4)
        self.assertEqual(ctypes.sizeof(rac.AUDIOCLIENT_ACTIVATION_PARAMS), 12)
        self.assertEqual(rac.AUDIOCLIENT_ACTIVATION_PARAMS.ActivationType.offset, 0)
        self.assertEqual(rac.AUDIOCLIENT_ACTIVATION_PARAMS.ProcessLoopbackParams.offset, 4)

        # BLOB_PROPVARIANT: vt@0, cbSize@8, pBlobData@16, total 24 bytes on 64-bit pointer ABI
        self.assertEqual(rac.BLOB_PROPVARIANT.vt.offset, 0)
        self.assertEqual(rac.BLOB_PROPVARIANT.cbSize.offset, 8)
        self.assertEqual(rac.BLOB_PROPVARIANT.pBlobData.offset, 16)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(rac.BLOB_PROPVARIANT), 24)

        params, prop = rac.build_process_loopback_activation(4242)
        self.assertEqual(params.ActivationType, rac.AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK)
        self.assertEqual(params.ProcessLoopbackParams.TargetProcessId, 4242)
        self.assertEqual(
            params.ProcessLoopbackParams.ProcessLoopbackMode,
            rac.PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
        )
        self.assertEqual(prop.vt, rac.VT_BLOB)
        self.assertEqual(prop.cbSize, 12)
        self.assertEqual(prop.pBlobData, ctypes.addressof(params))

    def test_wave_format_decode_and_linear_resample(self) -> None:
        self.assertEqual(ctypes.sizeof(rac.WAVEFORMATEX), 18)
        self.assertEqual(ctypes.sizeof(rac.WAVEFORMATEXTENSIBLE), 40)

        # Stereo float32 -> mono average
        stereo_f32 = np.array([[0.5, -0.1], [0.2, 0.6]], dtype="<f4").tobytes()
        fmt_f32 = rac.AudioFormatInfo(44100, 2, 32, 8, True)
        mono_f32 = rac.decode_pcm_to_mono_float32(stereo_f32, fmt_f32)
        np.testing.assert_allclose(mono_f32, np.array([0.2, 0.4], dtype=np.float32), atol=1e-6)

        # Mono PCM16 -> normalized float32
        pcm16 = np.array([16384, -16384], dtype="<i2").tobytes()
        fmt_i16 = rac.AudioFormatInfo(48000, 1, 16, 2, False)
        mono_i16 = rac.decode_pcm_to_mono_float32(pcm16, fmt_i16)
        np.testing.assert_allclose(mono_i16, np.array([0.5, -0.5], dtype=np.float32), atol=1e-4)

        # Resample 44.1kHz -> 48kHz preserves length ratio and bounds
        ramp = np.linspace(-1.0, 1.0, num=441, dtype=np.float32)
        resampled = rac.resample_mono_linear(ramp, 44100, 48000)
        self.assertEqual(resampled.size, 480)
        self.assertAlmostEqual(float(resampled[0]), -1.0, places=5)
        self.assertAlmostEqual(float(resampled[-1]), 1.0, places=5)


class TestWasapiFallbackAndLifecycle(unittest.TestCase):
    def test_process_loopback_failure_falls_back_to_system_loopback(self) -> None:
        logs: list[str] = []
        frames: list[rac.AudioFrameChunk] = []
        backend = _FakeWasapiBackend(fail_process=True, fail_system=False, emit_chunks=2)
        cap = rac.ProcessLoopbackAudioCapture(
            requested_mode=rac.AudioCaptureMode.AUTO,
            target_pid=9527,
            on_frame=frames.append,
            log_fn=logs.append,
            platform_name="win32",
            backend=backend,
        )
        active = cap.start(timeout=2.0)
        try:
            self.assertEqual(active, rac.AudioCaptureMode.SYSTEM_LOOPBACK)
            self.assertEqual(cap.bound_pid, 0)
            self.assertEqual(backend.process_calls, [9527])
            self.assertEqual(backend.system_calls, 1)
            self.assertTrue(any("降级" in m for m in logs))
        finally:
            cap.stop()

    def test_all_audio_backends_failed_falls_back_to_vision_only(self) -> None:
        backend = _FakeWasapiBackend(fail_process=True, fail_system=True)
        cap = rac.ProcessLoopbackAudioCapture(
            requested_mode=rac.AudioCaptureMode.AUTO,
            target_pid=1234,
            platform_name="win32",
            backend=backend,
        )
        active = cap.start(timeout=2.0)
        cap.stop()
        self.assertEqual(active, rac.AudioCaptureMode.VISION_ONLY)
        self.assertEqual(backend.process_calls, [1234])
        self.assertEqual(backend.system_calls, 1)

    def test_non_windows_platform_safely_degrades_to_vision_only(self) -> None:
        logs: list[str] = []
        cap = rac.ProcessLoopbackAudioCapture(
            requested_mode=rac.AudioCaptureMode.AUTO,
            target_pid=1234,
            log_fn=logs.append,
            platform_name="linux",
        )
        active = cap.start(timeout=1.0)
        cap.stop()
        self.assertEqual(active, rac.AudioCaptureMode.VISION_ONLY)
        self.assertFalse(cap.running)
        self.assertTrue(any("linux" in m for m in logs))

    def test_capture_thread_stops_promptly_on_stop_signal(self) -> None:
        backend = _FakeWasapiBackend(block_until_stop=True)
        cap = rac.ProcessLoopbackAudioCapture(
            requested_mode=rac.AudioCaptureMode.PROCESS_LOOPBACK,
            target_pid=7777,
            platform_name="win32",
            backend=backend,
        )
        active = cap.start(timeout=2.0)
        self.assertEqual(active, rac.AudioCaptureMode.PROCESS_LOOPBACK)
        t0 = time.monotonic()
        cap.stop(join_timeout=1.0)
        elapsed = time.monotonic() - t0
        self.assertTrue(backend.loop_exited.is_set())
        self.assertLess(elapsed, 0.5)
        self.assertFalse(cap.running)


class TestAudioVisionFusion(unittest.TestCase):
    def test_high_confidence_audio_priority_and_consecutive_same_key_fidelity(self) -> None:
        fuser = raf.RhythmAudioVisionFuser()
        t_listen = 10.0
        t_play = 12.0
        # Vision missed the 2nd W in rapid W-W-W burst, while audio captured all three cleanly.
        vision_notes = [
            rv.RhythmNote(offset=0.40, key="W", kind="POSE"),
            rv.RhythmNote(offset=0.96, key="W", kind="RETRIG"),
        ]
        audio_cues = [
            raf.AudioCue(timestamp=10.38, key="W", confidence=0.88),
            raf.AudioCue(timestamp=10.66, key="W", confidence=0.84),
            raf.AudioCue(timestamp=10.94, key="W", confidence=0.91),
        ]
        health = raf.AudioBarHealth(
            packet_count=40,
            non_silent_packets=35,
            rms=0.05,
            last_packet_ts=11.98,
            stalled=False,
        )
        decision = fuser.fuse_round(
            t_listen=t_listen,
            t_play=t_play,
            vision_notes=vision_notes,
            audio_active=True,
            audio_cues=audio_cues,
            audio_health=health,
        )
        self.assertEqual(decision.source, "audio")
        self.assertEqual([n.key for n in decision.notes], ["W", "W", "W"])
        self.assertAlmostEqual(decision.notes[0].offset, 0.38, places=3)
        self.assertAlmostEqual(decision.notes[1].offset, 0.66, places=3)
        self.assertAlmostEqual(decision.notes[2].offset, 0.94, places=3)

    def test_per_round_silent_and_low_confidence_fallback_without_sticking(self) -> None:
        fuser = raf.RhythmAudioVisionFuser()
        vision_r1 = [rv.RhythmNote(offset=0.50, key="A", kind="POSE")]
        vision_r2 = [rv.RhythmNote(offset=0.45, key="D", kind="POSE")]
        vision_r3 = [rv.RhythmNote(offset=0.40, key="W", kind="POSE")]

        # Round 1: muted game audio -> immediate vision fallback
        d1 = fuser.fuse_round(
            t_listen=10.0,
            t_play=12.0,
            vision_notes=vision_r1,
            audio_active=True,
            audio_cues=[],
            audio_health=raf.AudioBarHealth(30, 0, 0.0, 11.99, False),
        )
        self.assertEqual(d1.source, "vision_fallback")
        self.assertEqual(d1.reason, "audio_bar_silent")
        self.assertEqual([n.key for n in d1.notes], ["A"])

        # Round 2: low audio confidence -> immediate vision fallback
        d2 = fuser.fuse_round(
            t_listen=14.0,
            t_play=16.0,
            vision_notes=vision_r2,
            audio_active=True,
            audio_cues=[raf.AudioCue(timestamp=14.44, key="W", confidence=0.32)],
            audio_health=raf.AudioBarHealth(30, 25, 0.04, 15.99, False),
        )
        self.assertEqual(d2.source, "vision_fallback")
        self.assertEqual(d2.reason, "audio_low_confidence")
        self.assertEqual([n.key for n in d2.notes], ["D"])

        # Round 3: audio recovers -> immediately returns to high-confidence audio priority
        d3 = fuser.fuse_round(
            t_listen=18.0,
            t_play=20.0,
            vision_notes=vision_r3,
            audio_active=True,
            audio_cues=[
                raf.AudioCue(timestamp=18.40, key="W", confidence=0.86),
                raf.AudioCue(timestamp=18.68, key="W", confidence=0.89),
            ],
            audio_health=raf.AudioBarHealth(30, 28, 0.06, 19.98, False),
        )
        self.assertEqual(d3.source, "audio")
        self.assertEqual([n.key for n in d3.notes], ["W", "W"])
        self.assertEqual(fuser.audio_rounds, 1)
        self.assertEqual(fuser.vision_fallback_rounds, 2)

    def test_audio_round_buffer_aggregates_rms_and_cues_per_bar(self) -> None:
        buf = raf.AudioRoundBuffer()
        buf.push_frame(
            rac.AudioFrameChunk(
                samples=np.full(480, 0.1, dtype=np.float32),
                sample_rate=48000,
                timestamp=10.5,
                silent=False,
            )
        )
        buf.push_cue(raf.AudioCue(timestamp=10.6, key="D", confidence=0.82))
        cues, health = buf.snapshot_bar(10.0, 12.0, max_stall_sec=2.0)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].key, "D")
        self.assertFalse(health.stalled)
        self.assertEqual(health.non_silent_packets, 1)
        self.assertAlmostEqual(health.rms, 0.1, places=4)


class TestRhythmSessionFusionIntegration(unittest.TestCase):
    def test_session_uses_audio_and_propagates_task_stopped_while_stopping_capture(self) -> None:
        clock = [100.0]
        stop_called = threading.Event()

        class FakeCapture:
            @property
            def active_mode(self) -> rac.AudioCaptureMode:
                return rac.AudioCaptureMode.PROCESS_LOOPBACK

            def start(self, *, timeout: float = 5.0) -> rac.AudioCaptureMode:
                del timeout
                return rac.AudioCaptureMode.PROCESS_LOOPBACK

            def stop(self, *, join_timeout: float = 2.0) -> None:
                del join_timeout
                stop_called.set()

        class FakeJob:
            succeeded = True

            def wait(self):
                return self

        class FakeController:
            def post_key_down(self, _vk: int):
                return FakeJob()

            def post_key_up(self, _vk: int):
                return FakeJob()

        class FakeAdapter:
            capture_requires_foreground = False

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

        class FakeVision:
            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, _frame):
                return np.zeros((198, 158, 3), dtype=np.uint8)

            def classify_host_crop_detail(self, _crop):
                return ("IDLE", 0.9, 0.3)

        calls = [0]

        def capture_raising_task_stopped():
            calls[0] += 1
            clock[0] += 0.02
            if calls[0] >= 3:
                raise TaskStopped("user cancelled task")
            return {"phase": "LISTEN"}

        buf = raf.AudioRoundBuffer()
        with self.assertRaises(TaskStopped):
            rv.run_rhythm_session(
                FakeAdapter(),  # type: ignore[arg-type]
                FakeController(),
                FakeVision(),  # type: ignore[arg-type]
                capture_frame=capture_raising_task_stopped,
                sleep_fn=lambda _s: True,
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                initial_phase="LISTEN",
                initial_ts=100.0,
                audio_capture=FakeCapture(),
                audio_buffer=buf,
            )
        # Audio capture MUST be deterministically stopped even when TaskStopped unwinds the stack.
        self.assertTrue(stop_called.is_set())


if __name__ == "__main__":
    unittest.main()
