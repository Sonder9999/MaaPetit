"""Zero-dependency ctypes Windows WASAPI process-level & system loopback audio capture.

Supports:
1. Process-level loopback on Windows 10 build 20348+ / Windows 11 via
   ``ActivateAudioInterfaceAsync`` + ``VAD\\Process_Loopback``
   (``AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`` with
   ``PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE``).
2. Automatic fallback to system default render endpoint loopback when the OS
   build is older than 20348, no target PID is available, or process-loopback
   activation fails.
3. Safe degradation to ``VISION_ONLY`` on non-Windows platforms (including Linux
   CI) or when audio initialization fails.

All COM calls execute on a dedicated MTA capture thread. Stopping the capture
signals the native wait event so shutdown completes promptly without blocking
``TaskStopped``.
"""
from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from enum import Enum
import logging
import os
import sys
import threading
import time as wall_time
from typing import Protocol, cast
import uuid

import numpy as np

from maapetit.agent.img_types import F32Array

_LOG = logging.getLogger(__name__)

# Windows WASAPI / COM constants
VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
MIN_PROCESS_LOOPBACK_BUILD = 20348

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2

AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0

VT_BLOB = 65
WAVE_FORMAT_PCM = 1
WAVE_FORMAT_IEEE_FLOAT = 3
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

COINIT_MULTITHREADED = 0x0
CLSCTX_ALL = 0x17
E_RENDER = 0
E_CONSOLE = 0

S_OK = 0
S_FALSE = 1
E_NOINTERFACE = -2147467262  # 0x80004002 as signed 32-bit HRESULT
RPC_E_CHANGED_MODE = -2147417850  # 0x80010106 as signed 32-bit HRESULT

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102

DEFAULT_TARGET_SAMPLE_RATE = 48000


class AudioCaptureMode(str, Enum):
    """Requested or active audio capture mode."""

    AUTO = "auto"
    PROCESS_LOOPBACK = "process"
    SYSTEM_LOOPBACK = "system"
    VISION_ONLY = "vision"


@dataclass(frozen=True)
class AudioFormatInfo:
    """Decoded WASAPI stream format descriptor."""

    sample_rate: int
    channels: int
    bits_per_sample: int
    block_align: int
    is_float: bool

    def describe(self) -> str:
        codec = "Float32" if self.is_float else f"PCM{self.bits_per_sample}"
        return f"{self.sample_rate}Hz {self.channels}ch {codec}"


@dataclass(frozen=True)
class AudioFrameChunk:
    """Normalized mono float32 audio chunk with monotonic timestamp."""

    samples: F32Array
    sample_rate: int
    timestamp: float
    silent: bool = False


class GUID(ctypes.Structure):
    """Windows COM GUID structure (16 bytes)."""

    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_string(cls, text: str) -> GUID:
        parsed = uuid.UUID(text)
        data4 = (ctypes.c_ubyte * 8)(*parsed.bytes[8:])
        return cls(
            Data1=parsed.time_low,
            Data2=parsed.time_mid,
            Data3=parsed.time_hi_version,
            Data4=data4,
        )

    def to_uuid(self) -> uuid.UUID:
        raw = bytes(
            [
                (self.Data1 >> 24) & 0xFF,
                (self.Data1 >> 16) & 0xFF,
                (self.Data1 >> 8) & 0xFF,
                self.Data1 & 0xFF,
                (self.Data2 >> 8) & 0xFF,
                self.Data2 & 0xFF,
                (self.Data3 >> 8) & 0xFF,
                self.Data3 & 0xFF,
                *bytes(self.Data4),
            ]
        )
        return uuid.UUID(bytes=raw)

    def matches(self, other: GUID) -> bool:
        return bool(
            int(self.Data1) == int(other.Data1)
            and int(self.Data2) == int(other.Data2)
            and int(self.Data3) == int(other.Data3)
            and bytes(self.Data4) == bytes(other.Data4)
        )


class AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(ctypes.Structure):
    """Windows AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS (8 bytes)."""

    _fields_ = [
        ("TargetProcessId", ctypes.c_uint32),
        ("ProcessLoopbackMode", ctypes.c_uint32),
    ]


class AUDIOCLIENT_ACTIVATION_PARAMS(ctypes.Structure):
    """Windows AUDIOCLIENT_ACTIVATION_PARAMS (12 bytes)."""

    _fields_ = [
        ("ActivationType", ctypes.c_uint32),
        ("ProcessLoopbackParams", AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS),
    ]


class BLOB_PROPVARIANT(ctypes.Structure):
    """64-bit Windows PROPVARIANT specialized for VT_BLOB (24 bytes).

    Layout on 64-bit Windows:
      - offset 0:  vt (UINT16 = 65 / VT_BLOB)
      - offset 2:  wReserved1 (UINT16)
      - offset 4:  wReserved2 (UINT16)
      - offset 6:  wReserved3 (UINT16)
      - offset 8:  cbSize (UINT32)
      - offset 12: padding (UINT32)
      - offset 16: pBlobData (void*, 8 bytes on 64-bit)
    """

    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("wReserved2", ctypes.c_uint16),
        ("wReserved3", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("pBlobData", ctypes.c_void_p),
    ]


class WAVEFORMATEX(ctypes.Structure):
    """Packed Windows WAVEFORMATEX header (18 bytes)."""

    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    """Packed Windows WAVEFORMATEXTENSIBLE header (40 bytes)."""

    _pack_ = 1
    _fields_ = [
        ("Format", WAVEFORMATEX),
        ("wValidBitsPerSample", ctypes.c_uint16),
        ("dwChannelMask", ctypes.c_uint32),
        ("SubFormat", GUID),
    ]


# Well-known COM GUIDs
IID_IUNKNOWN = GUID.from_string("00000000-0000-0000-C000-000000000046")
IID_IAGILE_OBJECT = GUID.from_string("94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90")
IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER = GUID.from_string(
    "41D949AB-9862-444A-80F6-C261334DA5EB"
)
CLSID_MMDEVICE_ENUMERATOR = GUID.from_string("BCDE0395-E52F-467C-8E3D-C4579291692E")
IID_IMMDEVICE_ENUMERATOR = GUID.from_string("A95664D2-9614-4F35-A746-DE8DB63617E6")
IID_IAUDIO_CLIENT = GUID.from_string("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
IID_IAUDIO_CAPTURE_CLIENT = GUID.from_string("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = GUID.from_string("00000003-0000-0010-8000-00AA00389B71")
KSDATAFORMAT_SUBTYPE_PCM = GUID.from_string("00000001-0000-0010-8000-00AA00389B71")


def build_process_loopback_activation(
    target_pid: int,
) -> tuple[AUDIOCLIENT_ACTIVATION_PARAMS, BLOB_PROPVARIANT]:
    """Build activation parameters and VT_BLOB PROPVARIANT for process loopback."""
    params = AUDIOCLIENT_ACTIVATION_PARAMS(
        ActivationType=AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        ProcessLoopbackParams=AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(
            TargetProcessId=int(target_pid) & 0xFFFFFFFF,
            ProcessLoopbackMode=PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
        ),
    )
    prop = BLOB_PROPVARIANT(
        vt=VT_BLOB,
        wReserved1=0,
        wReserved2=0,
        wReserved3=0,
        cbSize=ctypes.sizeof(AUDIOCLIENT_ACTIVATION_PARAMS),
        _pad=0,
        pBlobData=ctypes.addressof(params),
    )
    return params, prop


def build_wave_format_ex(info: AudioFormatInfo) -> WAVEFORMATEX:
    """Build a WAVEFORMATEX structure from an ``AudioFormatInfo`` descriptor."""
    return WAVEFORMATEX(
        wFormatTag=WAVE_FORMAT_IEEE_FLOAT if info.is_float else WAVE_FORMAT_PCM,
        nChannels=info.channels,
        nSamplesPerSec=info.sample_rate,
        nAvgBytesPerSec=info.sample_rate * info.block_align,
        nBlockAlign=info.block_align,
        wBitsPerSample=info.bits_per_sample,
        cbSize=0,
    )


def parse_wave_format(ptr: int) -> AudioFormatInfo:
    """Parse a WAVEFORMATEX / WAVEFORMATEXTENSIBLE pointer returned by WASAPI."""
    wfx = WAVEFORMATEX.from_address(ptr)
    if wfx.wFormatTag == WAVE_FORMAT_IEEE_FLOAT:
        is_float = True
    elif wfx.wFormatTag == WAVE_FORMAT_PCM:
        is_float = False
    elif wfx.wFormatTag == WAVE_FORMAT_EXTENSIBLE and wfx.cbSize >= 22:
        ext = WAVEFORMATEXTENSIBLE.from_address(ptr)
        if ext.SubFormat.matches(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT):
            is_float = True
        elif ext.SubFormat.matches(KSDATAFORMAT_SUBTYPE_PCM):
            is_float = False
        else:
            raise NotImplementedError(f"Unsupported WASAPI SubFormat: {ext.SubFormat.to_uuid()}")
    else:
        raise NotImplementedError(f"Unsupported WASAPI FormatTag: {wfx.wFormatTag}")

    valid_bits = (
        (is_float and wfx.wBitsPerSample == 32)
        or (not is_float and wfx.wBitsPerSample in (16, 24, 32))
    )
    if wfx.nChannels < 1 or wfx.nSamplesPerSec < 8000 or not valid_bits:
        raise NotImplementedError(
            f"Unsupported WASAPI format: {wfx.nSamplesPerSec}Hz "
            f"{wfx.nChannels}ch {wfx.wBitsPerSample}bit"
        )

    return AudioFormatInfo(
        sample_rate=int(wfx.nSamplesPerSec),
        channels=int(wfx.nChannels),
        bits_per_sample=int(wfx.wBitsPerSample),
        block_align=int(wfx.nBlockAlign),
        is_float=is_float,
    )


def decode_pcm_to_mono_float32(raw: bytes, fmt: AudioFormatInfo) -> F32Array:
    """Decode interleaved IEEE Float32 or PCM16/24/32 bytes into mono float32."""
    if not raw or fmt.block_align <= 0 or fmt.channels <= 0:
        return np.empty(0, dtype=np.float32)

    frame_count = len(raw) // fmt.block_align
    if frame_count <= 0:
        return np.empty(0, dtype=np.float32)

    usable = raw[: frame_count * fmt.block_align]
    if fmt.is_float:
        samples = np.frombuffer(usable, dtype="<f4").reshape(frame_count, fmt.channels)
        mono = samples.mean(axis=1, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)

    if fmt.bits_per_sample == 16:
        samples_i16 = np.frombuffer(usable, dtype="<i2").reshape(frame_count, fmt.channels)
        mono = (samples_i16.astype(np.float32) / 32768.0).mean(axis=1, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)

    if fmt.bits_per_sample == 24:
        b = np.frombuffer(usable, dtype=np.uint8).reshape(frame_count, fmt.channels, 3)
        raw_i32 = (
            b[:, :, 0].astype(np.int32)
            | (b[:, :, 1].astype(np.int32) << 8)
            | (b[:, :, 2].astype(np.int32) << 16)
        )
        # Sign-extend 24-bit signed integer to 32-bit
        signed_i32 = np.where((raw_i32 & 0x800000) != 0, raw_i32 - 0x1000000, raw_i32)
        mono = (signed_i32.astype(np.float32) / 8388608.0).mean(axis=1, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)

    if fmt.bits_per_sample == 32:
        samples_i32 = np.frombuffer(usable, dtype="<i4").reshape(frame_count, fmt.channels)
        mono = (samples_i32.astype(np.float32) / 2147483648.0).mean(axis=1, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)

    return np.zeros(frame_count, dtype=np.float32)


def resample_mono_linear(
    samples: F32Array,
    src_rate: int,
    dst_rate: int,
) -> F32Array:
    """Resample mono float32 audio via linear interpolation (zero scipy dependency)."""
    if samples.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return np.ascontiguousarray(samples, dtype=np.float32)
    dst_len = max(1, int(round(samples.size * (dst_rate / src_rate))))
    if samples.size == 1:
        return np.full(dst_len, float(samples[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=True, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=True, dtype=np.float64)
    out = np.interp(x_new, x_old, samples.astype(np.float64, copy=False))
    return np.ascontiguousarray(out, dtype=np.float32)


def get_windows_build_number() -> int:
    """Return the Windows OS build number, or 0 on non-Windows platforms."""
    if sys.platform != "win32":
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return 0


def supports_process_loopback() -> bool:
    """Return True if the host OS supports Windows 10 20348+ process loopback."""
    return sys.platform == "win32" and get_windows_build_number() >= MIN_PROCESS_LOOPBACK_BUILD


def resolve_pid_from_hwnd(hwnd: int | None) -> int:
    """Resolve the owning process ID from a Win32 HWND, or 0 if unavailable."""
    if sys.platform != "win32" or hwnd is None or hwnd <= 0:
        return 0
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        pid = ctypes.c_uint32(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _hresult_failed(hr: int) -> bool:
    return int(hr) < 0


def _check_hr(hr: int, context: str) -> None:
    if _hresult_failed(hr):
        raise OSError(f"{context} failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")


def _com_vtable_fn(
    obj_ptr: int,
    slot: int,
    restype: object,
    *argtypes: object,
) -> Callable[..., int]:
    """Bind a COM interface vtable method at ``slot`` returning an integer code."""
    vtable_ptr = ctypes.c_void_p.from_address(obj_ptr).value
    if not vtable_ptr:
        raise RuntimeError("Null COM vtable pointer")
    fn_addr = ctypes.c_void_p.from_address(
        vtable_ptr + slot * ctypes.sizeof(ctypes.c_void_p)
    ).value
    if not fn_addr:
        raise RuntimeError(f"Null COM vtable slot {slot}")
    functype = getattr(ctypes, "WINFUNCTYPE")
    proto = functype(restype, ctypes.c_void_p, *argtypes)
    return cast(Callable[..., int], proto(fn_addr))


def _com_release(obj_ptr: int | None) -> None:
    if not obj_ptr:
        return
    try:
        release_fn = _com_vtable_fn(obj_ptr, 2, ctypes.c_uint32)
        release_fn(obj_ptr)
    except Exception:
        pass


class _CompletionHandlerCOM:
    """Minimal pure-ctypes COM object implementing IActivateAudioInterfaceCompletionHandler + IAgileObject."""

    def __init__(self) -> None:
        self._refcount = 1
        self.event = threading.Event()
        self.audio_client_ptr: int = 0
        self.error: Exception | None = None

        functype = getattr(ctypes, "WINFUNCTYPE")
        qi_type = functype(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)
        )
        addref_type = functype(ctypes.c_uint32, ctypes.c_void_p)
        release_type = functype(ctypes.c_uint32, ctypes.c_void_p)
        completed_type = functype(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)

        self._qi_cb = qi_type(self._query_interface)
        self._addref_cb = addref_type(self._add_ref)
        self._release_cb = release_type(self._release)
        self._completed_cb = completed_type(self._activate_completed)

        class _VTable(ctypes.Structure):
            _fields_ = [
                ("QueryInterface", qi_type),
                ("AddRef", addref_type),
                ("Release", release_type),
                ("ActivateCompleted", completed_type),
            ]

        class _ComObj(ctypes.Structure):
            _fields_ = [("lpVtbl", ctypes.POINTER(_VTable))]

        self._vtable = _VTable(
            QueryInterface=self._qi_cb,
            AddRef=self._addref_cb,
            Release=self._release_cb,
            ActivateCompleted=self._completed_cb,
        )
        self._obj = _ComObj(lpVtbl=ctypes.pointer(self._vtable))
        self.ptr = ctypes.addressof(self._obj)

    def _query_interface(
        self,
        _this: int,
        riid_ptr: ctypes._Pointer[GUID],
        ppv_ptr: ctypes._Pointer[ctypes.c_void_p],
    ) -> int:
        if not riid_ptr or not ppv_ptr:
            return E_NOINTERFACE
        riid = riid_ptr.contents
        if (
            riid.matches(IID_IUNKNOWN)
            or riid.matches(IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER)
            or riid.matches(IID_IAGILE_OBJECT)
        ):
            self._refcount += 1
            ppv_ptr[0] = self.ptr
            return S_OK
        ppv_ptr[0] = None
        return E_NOINTERFACE

    def _add_ref(self, _this: int) -> int:
        self._refcount += 1
        return self._refcount

    def _release(self, _this: int) -> int:
        self._refcount = max(0, self._refcount - 1)
        return self._refcount

    def _activate_completed(self, _this: int, activate_op_ptr: int) -> int:
        try:
            if not activate_op_ptr:
                self.error = RuntimeError("ActivateCompleted received null async operation")
                return S_OK
            get_result = _com_vtable_fn(
                activate_op_ptr,
                3,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_long),
                ctypes.POINTER(ctypes.c_void_p),
            )
            activate_hr = ctypes.c_long(0)
            activated_unk = ctypes.c_void_p(0)
            hr = int(
                get_result(
                    activate_op_ptr,
                    ctypes.byref(activate_hr),
                    ctypes.byref(activated_unk),
                )  # type: ignore[arg-type]
            )
            if _hresult_failed(hr):
                self.error = OSError(f"GetActivateResult failed: 0x{hr & 0xFFFFFFFF:08X}")
            elif _hresult_failed(activate_hr.value):
                self.error = OSError(
                    f"Process loopback activation failed: 0x{activate_hr.value & 0xFFFFFFFF:08X}"
                )
            elif not activated_unk.value:
                self.error = RuntimeError("Process loopback returned null IAudioClient")
            else:
                self.audio_client_ptr = int(activated_unk.value)
        except Exception as exc:
            self.error = exc
        finally:
            self.event.set()
        return S_OK


class _WasapiClientBackend(Protocol):
    """Abstract WASAPI capture backend for dependency injection and offline testing."""

    def open_process_loopback(
        self,
        target_pid: int,
        target_sample_rate: int,
    ) -> tuple[int, AudioFormatInfo]: ...

    def open_system_loopback(self) -> tuple[int, AudioFormatInfo]: ...

    def run_capture_loop(
        self,
        audio_client_ptr: int,
        fmt: AudioFormatInfo,
        target_sample_rate: int,
        stop_event: threading.Event,
        on_started: Callable[[], None],
        on_frame: Callable[[AudioFrameChunk], None],
        now_fn: Callable[[], float],
    ) -> None: ...


class _Win32WasapiBackend:
    """Native Windows ctypes WASAPI backend (zero third-party dependencies)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32 WASAPI backend is only available on Windows")
        self._ole32 = ctypes.WinDLL("ole32", use_last_error=True)
        self._mmdevapi = ctypes.WinDLL("mmdevapi", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        self._mmdevapi.ActivateAudioInterfaceAsync.argtypes = [
            ctypes.c_wchar_p,
            ctypes.POINTER(GUID),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._mmdevapi.ActivateAudioInterfaceAsync.restype = ctypes.c_long

        self._ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._ole32.CoInitializeEx.restype = ctypes.c_long
        self._ole32.CoUninitialize.argtypes = []
        self._ole32.CoUninitialize.restype = None
        self._ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        self._ole32.CoTaskMemFree.restype = None
        self._ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(GUID),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._ole32.CoCreateInstance.restype = ctypes.c_long

        self._kernel32.CreateEventW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_wchar_p,
        ]
        self._kernel32.CreateEventW.restype = ctypes.c_void_p
        self._kernel32.SetEvent.argtypes = [ctypes.c_void_p]
        self._kernel32.SetEvent.restype = ctypes.c_int
        self._kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._kernel32.CloseHandle.restype = ctypes.c_int
        self._kernel32.WaitForMultipleObjects.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        self._kernel32.WaitForMultipleObjects.restype = ctypes.c_uint32

    def co_initialize_mta(self) -> bool:
        hr = int(self._ole32.CoInitializeEx(None, COINIT_MULTITHREADED))
        if hr in (S_OK, S_FALSE):
            return True
        if hr == RPC_E_CHANGED_MODE:
            return False
        _check_hr(hr, "CoInitializeEx")
        return False

    def co_uninitialize(self) -> None:
        self._ole32.CoUninitialize()

    def open_process_loopback(
        self,
        target_pid: int,
        target_sample_rate: int,
    ) -> tuple[int, AudioFormatInfo]:
        if not supports_process_loopback():
            raise OSError(
                f"Process loopback requires Windows build >= {MIN_PROCESS_LOOPBACK_BUILD} "
                f"(current: {get_windows_build_number()})"
            )
        if target_pid <= 0:
            raise ValueError("Target PID must be positive for process loopback")

        params, prop = build_process_loopback_activation(target_pid)
        handler = _CompletionHandlerCOM()
        async_op = ctypes.c_void_p(0)
        iid = IID_IAUDIO_CLIENT

        hr = int(
            self._mmdevapi.ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                ctypes.byref(iid),
                ctypes.byref(prop),
                handler.ptr,
                ctypes.byref(async_op),
            )
        )
        _check_hr(hr, "ActivateAudioInterfaceAsync")
        try:
            if not handler.event.wait(timeout=4.0):
                raise TimeoutError("ActivateAudioInterfaceAsync timed out waiting for completion")
            if handler.error is not None:
                raise handler.error
            client_ptr = handler.audio_client_ptr
            if not client_ptr:
                raise RuntimeError("ActivateAudioInterfaceAsync returned null client")
        finally:
            # Keep params/prop alive until activation completes.
            _ = params
            _com_release(async_op.value)

        candidates = (
            AudioFormatInfo(target_sample_rate, 1, 32, 4, True),
            AudioFormatInfo(48000, 2, 32, 8, True),
            AudioFormatInfo(44100, 2, 32, 8, True),
        )
        init_fn = _com_vtable_fn(
            client_ptr,
            3,
            ctypes.c_long,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.POINTER(GUID),
        )
        empty_guid = GUID()
        flags = (
            AUDCLNT_STREAMFLAGS_LOOPBACK
            | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
        )
        last_hr = 0
        for candidate in candidates:
            wfx = build_wave_format_ex(candidate)
            init_hr = int(
                init_fn(
                    client_ptr,
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    0,
                    0,
                    ctypes.byref(wfx),
                    ctypes.byref(empty_guid),
                )  # type: ignore[arg-type]
            )
            if not _hresult_failed(init_hr):
                return client_ptr, candidate
            last_hr = init_hr

        _com_release(client_ptr)
        raise OSError(
            f"Process loopback IAudioClient::Initialize failed: 0x{last_hr & 0xFFFFFFFF:08X}"
        )

    def open_system_loopback(self) -> tuple[int, AudioFormatInfo]:
        enum_ptr = ctypes.c_void_p(0)
        clsid = CLSID_MMDEVICE_ENUMERATOR
        iid_enum = IID_IMMDEVICE_ENUMERATOR
        hr = int(
            self._ole32.CoCreateInstance(
                ctypes.byref(clsid),
                None,
                CLSCTX_ALL,
                ctypes.byref(iid_enum),
                ctypes.byref(enum_ptr),
            )
        )
        _check_hr(hr, "CoCreateInstance(MMDeviceEnumerator)")
        device_ptr = ctypes.c_void_p(0)
        client_ptr = ctypes.c_void_p(0)
        try:
            get_default = _com_vtable_fn(
                int(enum_ptr.value or 0),
                4,
                ctypes.c_long,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            )
            hr = int(
                get_default(enum_ptr.value, E_RENDER, E_CONSOLE, ctypes.byref(device_ptr))  # type: ignore[arg-type]
            )
            _check_hr(hr, "IMMDeviceEnumerator::GetDefaultAudioEndpoint")

            activate_fn = _com_vtable_fn(
                int(device_ptr.value or 0),
                3,
                ctypes.c_long,
                ctypes.POINTER(GUID),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            iid_client = IID_IAUDIO_CLIENT
            hr = int(
                activate_fn(
                    device_ptr.value,
                    ctypes.byref(iid_client),
                    CLSCTX_ALL,
                    None,
                    ctypes.byref(client_ptr),
                )  # type: ignore[arg-type]
            )
            _check_hr(hr, "IMMDevice::Activate(IAudioClient)")
            client_addr = int(client_ptr.value or 0)

            get_mix = _com_vtable_fn(
                client_addr,
                8,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p),
            )
            mix_ptr = ctypes.c_void_p(0)
            hr = int(get_mix(client_addr, ctypes.byref(mix_ptr)))  # type: ignore[arg-type]
            _check_hr(hr, "IAudioClient::GetMixFormat")
            try:
                fmt = parse_wave_format(int(mix_ptr.value or 0))
                init_fn = _com_vtable_fn(
                    client_addr,
                    3,
                    ctypes.c_long,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_void_p,
                    ctypes.POINTER(GUID),
                )
                empty_guid = GUID()
                flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                hr = int(
                    init_fn(
                        client_addr,
                        AUDCLNT_SHAREMODE_SHARED,
                        flags,
                        0,
                        0,
                        mix_ptr.value,
                        ctypes.byref(empty_guid),
                    )  # type: ignore[arg-type]
                )
                _check_hr(hr, "System loopback IAudioClient::Initialize")
            finally:
                if mix_ptr.value:
                    self._ole32.CoTaskMemFree(mix_ptr.value)

            result_ptr = client_addr
            client_ptr = ctypes.c_void_p(0)
            return result_ptr, fmt
        finally:
            _com_release(client_ptr.value)
            _com_release(device_ptr.value)
            _com_release(enum_ptr.value)

    def run_capture_loop(
        self,
        audio_client_ptr: int,
        fmt: AudioFormatInfo,
        target_sample_rate: int,
        stop_event: threading.Event,
        on_started: Callable[[], None],
        on_frame: Callable[[AudioFrameChunk], None],
        now_fn: Callable[[], float],
    ) -> None:
        sample_event: int | None = None
        cancel_event: int | None = None
        capture_client_ptr = ctypes.c_void_p(0)

        try:
            sample_event = int(self._kernel32.CreateEventW(None, 0, 0, None) or 0)
            cancel_event = int(self._kernel32.CreateEventW(None, 1, 0, None) or 0)
            if not sample_event or not cancel_event:
                raise OSError("CreateEventW failed for WASAPI capture")

            set_event_fn = _com_vtable_fn(
                audio_client_ptr, 13, ctypes.c_long, ctypes.c_void_p
            )
            _check_hr(
                int(set_event_fn(audio_client_ptr, ctypes.c_void_p(sample_event))),  # type: ignore[arg-type]
                "IAudioClient::SetEventHandle",
            )

            get_service_fn = _com_vtable_fn(
                audio_client_ptr,
                14,
                ctypes.c_long,
                ctypes.POINTER(GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )
            iid_capture = IID_IAUDIO_CAPTURE_CLIENT
            _check_hr(
                int(
                    get_service_fn(
                        audio_client_ptr,
                        ctypes.byref(iid_capture),
                        ctypes.byref(capture_client_ptr),
                    )  # type: ignore[arg-type]
                ),
                "IAudioClient::GetService(IAudioCaptureClient)",
            )
            cap_addr = int(capture_client_ptr.value or 0)

            start_fn = _com_vtable_fn(audio_client_ptr, 10, ctypes.c_long)
            _check_hr(int(start_fn(audio_client_ptr)), "IAudioClient::Start")  # type: ignore[arg-type]

            on_started()

            get_next_packet = _com_vtable_fn(
                cap_addr, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32)
            )
            get_buffer = _com_vtable_fn(
                cap_addr,
                3,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            )
            release_buffer = _com_vtable_fn(cap_addr, 4, ctypes.c_long, ctypes.c_uint32)

            handles = (ctypes.c_void_p * 2)(
                ctypes.c_void_p(sample_event),
                ctypes.c_void_p(cancel_event),
            )
            last_packet_t = now_fn()

            while not stop_event.is_set():
                wait_res = int(self._kernel32.WaitForMultipleObjects(2, handles, 0, 20))
                if stop_event.is_set() or wait_res == WAIT_OBJECT_0 + 1:
                    break

                read_any = False
                while not stop_event.is_set():
                    packet_frames = ctypes.c_uint32(0)
                    hr_next = int(get_next_packet(cap_addr, ctypes.byref(packet_frames)))  # type: ignore[arg-type]
                    _check_hr(hr_next, "IAudioCaptureClient::GetNextPacketSize")
                    if packet_frames.value == 0:
                        break

                    data_ptr = ctypes.c_void_p(0)
                    num_frames = ctypes.c_uint32(0)
                    flags = ctypes.c_uint32(0)
                    dev_pos = ctypes.c_uint64(0)
                    qpc_pos = ctypes.c_uint64(0)
                    hr_get = int(
                        get_buffer(
                            cap_addr,
                            ctypes.byref(data_ptr),
                            ctypes.byref(num_frames),
                            ctypes.byref(flags),
                            ctypes.byref(dev_pos),
                            ctypes.byref(qpc_pos),
                        )  # type: ignore[arg-type]
                    )
                    _check_hr(hr_get, "IAudioCaptureClient::GetBuffer")
                    try:
                        n_frames = int(num_frames.value)
                        if n_frames > 0:
                            read_any = True
                            now_t = now_fn()
                            last_packet_t = now_t
                            is_silent = bool(
                                (flags.value & AUDCLNT_BUFFERFLAGS_SILENT) != 0
                                or not data_ptr.value
                            )
                            if is_silent:
                                mono = np.zeros(n_frames, dtype=np.float32)
                            else:
                                byte_count = n_frames * fmt.block_align
                                raw_bytes = ctypes.string_at(data_ptr.value, byte_count)
                                mono = decode_pcm_to_mono_float32(raw_bytes, fmt)
                            resampled = resample_mono_linear(
                                mono, fmt.sample_rate, target_sample_rate
                            )
                            if resampled.size > 0:
                                on_frame(
                                    AudioFrameChunk(
                                        samples=resampled,
                                        sample_rate=target_sample_rate,
                                        timestamp=now_t,
                                        silent=is_silent,
                                    )
                                )
                    finally:
                        release_buffer(cap_addr, num_frames.value)

                if not read_any and not stop_event.is_set():
                    now_t = now_fn()
                    idle_sec = now_t - last_packet_t
                    if idle_sec >= 0.025:
                        silence_frames = max(
                            1, min(int(idle_sec * target_sample_rate), target_sample_rate // 10)
                        )
                        last_packet_t = now_t
                        on_frame(
                            AudioFrameChunk(
                                samples=np.zeros(silence_frames, dtype=np.float32),
                                sample_rate=target_sample_rate,
                                timestamp=now_t,
                                silent=True,
                            )
                        )
        finally:
            try:
                stop_fn = _com_vtable_fn(audio_client_ptr, 11, ctypes.c_long)
                stop_fn(audio_client_ptr)
            except Exception:
                pass
            _com_release(capture_client_ptr.value)
            _com_release(audio_client_ptr)
            if sample_event:
                self._kernel32.CloseHandle(ctypes.c_void_p(sample_event))
            if cancel_event:
                self._kernel32.CloseHandle(ctypes.c_void_p(cancel_event))


class ProcessLoopbackAudioCapture:
    """WASAPI process-level loopback capture with system-loopback and vision-only fallback."""

    def __init__(
        self,
        *,
        requested_mode: AudioCaptureMode = AudioCaptureMode.AUTO,
        target_pid: int = 0,
        target_sample_rate: int = DEFAULT_TARGET_SAMPLE_RATE,
        on_frame: Callable[[AudioFrameChunk], None] | None = None,
        log_fn: Callable[[str], None] | None = None,
        now_fn: Callable[[], float] = wall_time.monotonic,
        platform_name: str | None = None,
        backend: _WasapiClientBackend | None = None,
    ) -> None:
        self._requested_mode = requested_mode
        self._requested_pid = max(0, int(target_pid))
        self._target_sample_rate = max(8000, int(target_sample_rate))
        self._on_frame = on_frame
        self._log_fn = log_fn
        self._now_fn = now_fn
        self._platform = platform_name if platform_name is not None else sys.platform
        self._backend = backend

        self._active_mode: AudioCaptureMode = AudioCaptureMode.VISION_ONLY
        self._bound_pid: int = 0
        self._format_desc: str = "uninitialized"
        self._last_error: str | None = None

        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False

    @property
    def active_mode(self) -> AudioCaptureMode:
        return self._active_mode

    @property
    def bound_pid(self) -> int:
        return self._bound_pid

    @property
    def format_description(self) -> str:
        return self._format_desc

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def running(self) -> bool:
        return self._running

    def _emit_log(self, msg: str) -> None:
        _LOG.info("%s", msg)
        if self._log_fn is not None:
            self._log_fn(msg)

    def start(self, *, timeout: float = 5.0) -> AudioCaptureMode:
        """Start audio capture thread and return the active capture mode.

        Never raises on unsupported platforms or activation failures; smoothly
        degrades from process loopback -> system loopback -> vision-only.
        """
        with self._lock:
            if self._running:
                return self._active_mode
            if self._requested_mode == AudioCaptureMode.VISION_ONLY:
                self._active_mode = AudioCaptureMode.VISION_ONLY
                self._format_desc = "vision-only (requested)"
                return self._active_mode
            if self._platform != "win32" and self._backend is None:
                self._active_mode = AudioCaptureMode.VISION_ONLY
                self._format_desc = f"vision-only (non-Windows platform: {self._platform})"
                self._emit_log(
                    f"音频回环仅支持 Windows（当前平台 {self._platform}），自动回退纯视觉路径。"
                )
                return self._active_mode

            self._stop_event.clear()
            self._started_event.clear()
            self._last_error = None

            self._thread = threading.Thread(
                target=self._thread_entry,
                name="MaaPetit.RhythmAudioCapture",
                daemon=True,
            )
            self._thread.start()

        if not self._started_event.wait(timeout=max(0.2, timeout)):
            self._last_error = "WASAPI audio capture startup timed out"
            self._emit_log("WASAPI 音频采集初始化超时，自动回退纯视觉路径。")
            self.stop()
            self._active_mode = AudioCaptureMode.VISION_ONLY
            return self._active_mode

        return self._active_mode

    def stop(self, *, join_timeout: float = 2.0) -> None:
        """Signal capture thread to exit and wait up to ``join_timeout`` seconds."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.05, join_timeout))
        with self._lock:
            self._thread = None
            self._running = False

    def _dispatch_frame(self, chunk: AudioFrameChunk) -> None:
        if self._stop_event.is_set():
            return
        cb = self._on_frame
        if cb is not None:
            cb(chunk)

    def _thread_entry(self) -> None:
        backend = self._backend
        co_inited = False
        win32_backend: _Win32WasapiBackend | None = None

        try:
            if backend is None:
                win32_backend = _Win32WasapiBackend()
                co_inited = win32_backend.co_initialize_mta()
                backend = win32_backend

            client_ptr = 0
            fmt: AudioFormatInfo | None = None
            want_process = self._requested_mode in (
                AudioCaptureMode.AUTO,
                AudioCaptureMode.PROCESS_LOOPBACK,
            )

            if want_process and self._requested_pid > 0:
                try:
                    client_ptr, fmt = backend.open_process_loopback(
                        self._requested_pid, self._target_sample_rate
                    )
                    self._active_mode = AudioCaptureMode.PROCESS_LOOPBACK
                    self._bound_pid = self._requested_pid
                    self._format_desc = (
                        f"ProcessLoopback(PID={self._requested_pid}) {fmt.describe()}"
                    )
                    self._emit_log(f"进程级 WASAPI 音频回环已激活：{self._format_desc}")
                except Exception as exc:
                    self._last_error = str(exc)
                    self._emit_log(
                        f"进程级 WASAPI 回环不可用（{exc}），自动降级为系统默认输出回环。"
                    )
                    client_ptr = 0
                    fmt = None
            elif want_process and self._requested_pid <= 0:
                self._emit_log("未获取到目标游戏 PID，自动降级为系统默认输出回环。")

            if fmt is None:
                try:
                    client_ptr, fmt = backend.open_system_loopback()
                    self._active_mode = AudioCaptureMode.SYSTEM_LOOPBACK
                    self._bound_pid = 0
                    self._format_desc = f"SystemLoopback {fmt.describe()}"
                    self._emit_log(f"系统默认输出回环已激活：{self._format_desc}")
                except Exception as exc:
                    self._last_error = str(exc)
                    self._active_mode = AudioCaptureMode.VISION_ONLY
                    self._bound_pid = 0
                    self._format_desc = "vision-only (audio init failed)"
                    self._emit_log(f"系统回环采集启动失败（{exc}），自动回退纯视觉路径。")
                    self._started_event.set()
                    return

            def _mark_started() -> None:
                self._running = True
                self._started_event.set()

            backend.run_capture_loop(
                client_ptr,
                fmt,
                self._target_sample_rate,
                self._stop_event,
                _mark_started,
                self._dispatch_frame,
                self._now_fn,
            )
        except Exception as exc:
            self._last_error = str(exc)
            if not self._started_event.is_set():
                self._active_mode = AudioCaptureMode.VISION_ONLY
                self._format_desc = "vision-only (capture error)"
                self._emit_log(f"WASAPI 音频采集异常（{exc}），自动回退纯视觉路径。")
                self._started_event.set()
            elif not self._stop_event.is_set():
                self._emit_log(f"WASAPI 音频采集运行中断（{exc}），后续轮次将由视觉兜底。")
        finally:
            self._running = False
            if not self._started_event.is_set():
                self._started_event.set()
            if win32_backend is not None and co_inited:
                try:
                    win32_backend.co_uninitialize()
                except Exception:
                    pass
