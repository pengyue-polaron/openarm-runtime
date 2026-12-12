"""Native Linux V4L2 ioctl/mmap camera reader with kernel timestamps and watchdog."""

from __future__ import annotations

import errno
import fcntl
import heapq
import logging
import mmap
import os
import select
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Verified against <linux/videodev2.h> on both x86_64 and aarch64 (LP64 Linux).
_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_V4L2_MEMORY_MMAP = 1
_V4L2_FIELD_NONE = 1

_VIDIOC_ENUM_FMT = 0xC0405602
_VIDIOC_G_FMT = 0xC0D05604
_VIDIOC_S_FMT = 0xC0D05605
_VIDIOC_REQBUFS = 0xC0145608
_VIDIOC_QUERYBUF = 0xC0585609
_VIDIOC_QBUF = 0xC058560F
_VIDIOC_DQBUF = 0xC0585611
_VIDIOC_STREAMON = 0x40045612
_VIDIOC_STREAMOFF = 0x40045613
_VIDIOC_G_PARM = 0xC0CC5615
_VIDIOC_S_PARM = 0xC0CC5616
_VIDIOC_G_CTRL = 0xC008561B
_VIDIOC_S_CTRL = 0xC008561C

_V4L2_CID_EXPOSURE_AUTO = 0x009A0901
_V4L2_CID_EXPOSURE_ABSOLUTE = 0x009A0902
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903

_V4L2_BUF_FLAG_ERROR = 0x00000040
_V4L2_BUF_FLAG_TIMESTAMP_MASK = 0x0000E000
_V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC = 0x00002000

_DEFAULT_MMAP_BUFFERS = 4
_DEFAULT_RING_SIZE = 16
_DEFAULT_STALL_TIMEOUT_S = 2.0
_DEFAULT_STARTUP_STALL_TIMEOUT_S = 3.5
_DEFAULT_MAX_RECONNECTS = 6
_RECONNECT_BACKOFF_S = 0.35
_OPEN_RETRY_ATTEMPTS = 3
_OPEN_RETRY_DELAY_S = 0.15
_TRANSIENT_OPEN_ERRNOS = frozenset({errno.EIO, errno.EBUSY, errno.EAGAIN, errno.ETIMEDOUT})


@dataclass(frozen=True)
class V4L2Frame:
    """One captured frame with monotonic kernel timestamp and capture sequence."""

    source_sequence: int
    monotonic_ns: int
    image: np.ndarray
    kernel_sequence: int = 0
    kernel_timestamp: bool = False


@dataclass(frozen=True)
class V4L2StreamStats:
    """Live reliability and timestamp telemetry for one V4L2 stream."""

    role: str
    device: str
    pixel_format: str
    frames_captured: int
    kernel_drops: int
    stalls: int
    reconnects: int
    kernel_timestamp_frames: int
    userspace_fallback_frames: int
    effective_fps: float
    last_kernel_sequence: int | None
    last_error: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "device": self.device,
            "pixel_format": self.pixel_format,
            "frames_captured": self.frames_captured,
            "kernel_drops": self.kernel_drops,
            "stalls": self.stalls,
            "reconnects": self.reconnects,
            "kernel_timestamp_frames": self.kernel_timestamp_frames,
            "userspace_fallback_frames": self.userspace_fallback_frames,
            "kernel_timestamps": self.kernel_timestamp_frames > 0,
            "effective_fps": round(self.effective_fps, 2),
            "last_kernel_sequence": self.last_kernel_sequence,
            "last_error": self.last_error,
        }


@dataclass(frozen=True)
class DiscoveredRealSenseStream:
    """One discovered RealSense V4L2 RGB or Depth node."""

    serial: str
    product: str
    kind: str  # "rgb" or "depth"
    pixel_format: str  # "YUYV" or "Z16 "
    video_index: int
    device: Path
    usb_port: str


def enum_v4l2_formats(device: Path) -> tuple[str, ...]:
    """Return supported V4L2 fourcc format codes on a video device without streaming."""

    fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    formats: list[str] = []
    try:
        for index in range(32):
            descriptor = bytearray(64)
            struct.pack_into("II", descriptor, 0, index, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, _VIDIOC_ENUM_FMT, descriptor, True)
            except OSError as exc:
                if exc.errno == errno.EINVAL:
                    break
                raise
            formats.append(descriptor[44:48].decode("ascii", errors="replace"))
        return tuple(formats)
    finally:
        os.close(fd)


def supports_pixel_format(device: Path, pixel_format: str) -> bool:
    """Return True if ``device`` advertises ``pixel_format`` (4-char fourcc, e.g. 'YUYV')."""

    return pixel_format in enum_v4l2_formats(device)


def discover_realsense_streams(
    *,
    only_serial: str | None = None,
    by_path: Path = Path("/dev/v4l/by-path"),
    sys_video: Path = Path("/sys/class/video4linux"),
) -> tuple[DiscoveredRealSenseStream, ...]:
    """Discover all connected Intel RealSense V4L2 RGB (YUYV) and Depth (Z16 ) streams."""

    if not by_path.is_dir():
        return ()

    discovered: list[DiscoveredRealSenseStream] = []
    seen_keys: set[tuple[str, str]] = set()
    for link in sorted(by_path.iterdir()):
        if "-video-index" not in link.name:
            continue
        try:
            resolved = link.resolve(strict=True)
            sys_dev = (sys_video / resolved.name / "device").resolve(strict=True)
            usb_dev = sys_dev.parent
            vendor = (usb_dev / "idVendor").read_text().strip().lower()
            if vendor != "8086":
                continue
            serial = (usb_dev / "serial").read_text().strip()
            if only_serial is not None and serial != only_serial:
                continue
            product = (usb_dev / "product").read_text().strip()
            usb_port = usb_dev.name
            video_index = int(link.name.rsplit("-video-index", 1)[1])
            formats = enum_v4l2_formats(resolved)
        except (OSError, ValueError):
            continue

        if "Z16 " in formats and (serial, "depth") not in seen_keys:
            seen_keys.add((serial, "depth"))
            discovered.append(
                DiscoveredRealSenseStream(
                    serial=serial,
                    product=product,
                    kind="depth",
                    pixel_format="Z16 ",
                    video_index=video_index,
                    device=resolved,
                    usb_port=usb_port,
                )
            )
        elif "YUYV" in formats and (serial, "rgb") not in seen_keys:
            seen_keys.add((serial, "rgb"))
            discovered.append(
                DiscoveredRealSenseStream(
                    serial=serial,
                    product=product,
                    kind="rgb",
                    pixel_format="YUYV",
                    video_index=video_index,
                    device=resolved,
                    usb_port=usb_port,
                )
            )
    return tuple(discovered)


class _MonotonicFrame(Protocol):
    monotonic_ns: int


def find_min_span_match[FrameT: _MonotonicFrame](
    candidates_by_role: Mapping[str, Sequence[FrameT]],
) -> tuple[int, dict[str, FrameT]] | None:
    """Return ``(span_ns, selection)`` minimizing ``max_ts - min_ts`` across K sorted buffers.

    Uses the optimal O(N log K) K-way min-heap sliding-window algorithm. Each role's
    sequence must be sorted in ascending ``monotonic_ns`` order. Ties favor the freshest
    window (highest ``max_ts``).
    """

    if not candidates_by_role:
        return None
    roles = tuple(candidates_by_role)
    lists = [candidates_by_role[role] for role in roles]
    if any(not frames for frames in lists):
        return None

    heap: list[tuple[int, int, int]] = []
    current_indices = [0] * len(roles)
    current_max = int(lists[0][0].monotonic_ns)
    for r_idx, frames in enumerate(lists):
        ts = int(frames[0].monotonic_ns)
        heap.append((ts, r_idx, 0))
        if ts > current_max:
            current_max = ts
    heapq.heapify(heap)

    best_span: int | None = None
    best_max = current_max
    best_indices: tuple[int, ...] = tuple(current_indices)

    while True:
        cur_min, r_idx, idx = heapq.heappop(heap)
        span = current_max - cur_min
        if best_span is None or span < best_span or (span == best_span and current_max > best_max):
            best_span = span
            best_max = current_max
            best_indices = tuple(current_indices)
        next_idx = idx + 1
        if next_idx >= len(lists[r_idx]):
            break
        current_indices[r_idx] = next_idx
        next_ts = int(lists[r_idx][next_idx].monotonic_ns)
        if next_ts > current_max:
            current_max = next_ts
        heapq.heappush(heap, (next_ts, r_idx, next_idx))

    assert best_span is not None
    return best_span, {roles[i]: lists[i][best_indices[i]] for i in range(len(roles))}


def _fourcc_int(fourcc: str) -> int:
    raw = fourcc.encode("ascii")
    if len(raw) != 4:
        raise ValueError(f"fourcc must be 4 ASCII bytes, got {fourcc!r}")
    return int.from_bytes(raw, "little")


def _extract_packed_rows(
    raw: memoryview | bytes,
    *,
    width: int,
    height: int,
    bytesperline: int,
) -> np.ndarray:
    row_bytes = width * 2
    if bytesperline == row_bytes:
        return np.frombuffer(raw, dtype=np.uint8, count=height * row_bytes).reshape(
            (height, row_bytes)
        )
    strided = np.frombuffer(raw, dtype=np.uint8, count=height * bytesperline).reshape(
        (height, bytesperline)
    )
    return np.ascontiguousarray(strided[:, :row_bytes])


def _decode_yuyv_to_rgb(
    raw: memoryview | bytes,
    width: int,
    height: int,
    cv2_mod: Any,
    *,
    bytesperline: int | None = None,
) -> np.ndarray:
    stride = width * 2 if bytesperline is None else bytesperline
    packed = _extract_packed_rows(raw, width=width, height=height, bytesperline=stride)
    yuyv = packed.reshape((height, width, 2))
    if cv2_mod is not None:
        return cv2_mod.cvtColor(yuyv, cv2_mod.COLOR_YUV2RGB_YUYV)
    # Vectorized BT.601 fallback when OpenCV is unavailable.
    pairs = yuyv.reshape((height, width // 2, 4)).astype(np.float32)
    y0 = pairs[..., 0]
    u = pairs[..., 1] - 128.0
    y1 = pairs[..., 2]
    v = pairs[..., 3] - 128.0
    y = np.empty((height, width), dtype=np.float32)
    y[:, 0::2] = y0
    y[:, 1::2] = y1
    u_full = np.repeat(u, 2, axis=1)
    v_full = np.repeat(v, 2, axis=1)
    r = np.clip(y + 1.402 * v_full, 0.0, 255.0)
    g = np.clip(y - 0.344136 * u_full - 0.714136 * v_full, 0.0, 255.0)
    b = np.clip(y + 1.772 * u_full, 0.0, 255.0)
    return np.stack((r, g, b), axis=-1).astype(np.uint8)


def _decode_z16(
    raw: memoryview | bytes,
    width: int,
    height: int,
    *,
    bytesperline: int | None = None,
) -> np.ndarray:
    stride = width * 2 if bytesperline is None else bytesperline
    packed = _extract_packed_rows(raw, width=width, height=height, bytesperline=stride)
    return packed.view("<u2").reshape((height, width)).copy()


def _set_ctrl(fd: int, ctrl_id: int, value: int) -> None:
    buf = bytearray(struct.pack("Ii", ctrl_id, int(value)))
    fcntl.ioctl(fd, _VIDIOC_S_CTRL, buf, True)


def _get_ctrl(fd: int, ctrl_id: int) -> int:
    buf = bytearray(struct.pack("Ii", ctrl_id, 0))
    fcntl.ioctl(fd, _VIDIOC_G_CTRL, buf, True)
    return int(struct.unpack("Ii", buf)[1])


class NativeV4L2Stream:
    """Background V4L2 mmap capture thread with kernel timestamps, ring buffer, and watchdog."""

    def __init__(
        self,
        *,
        role: str,
        device_resolver: Callable[[], Path],
        width: int,
        height: int,
        fps: int,
        pixel_format: str = "YUYV",
        exposure_mode: str = "device",
        exposure_absolute: int | None = None,
        buffer_count: int = _DEFAULT_MMAP_BUFFERS,
        ring_size: int = _DEFAULT_RING_SIZE,
        stall_timeout_s: float = _DEFAULT_STALL_TIMEOUT_S,
        startup_stall_timeout_s: float = _DEFAULT_STARTUP_STALL_TIMEOUT_S,
        max_reconnects: int = _DEFAULT_MAX_RECONNECTS,
        auto_start: bool = True,
    ) -> None:
        if pixel_format not in {"YUYV", "Z16 "}:
            raise ValueError(f"unsupported native V4L2 pixel_format: {pixel_format!r}")
        self._role = role
        self._device_resolver = device_resolver
        self._width = width
        self._height = height
        self._fps = fps
        self._pixel_format = pixel_format
        self._exposure_mode = exposure_mode
        self._exposure_absolute = exposure_absolute
        self._buffer_count = max(2, int(buffer_count))
        self._stall_timeout_s = max(0.1, float(stall_timeout_s))
        self._startup_stall_timeout_s = max(self._stall_timeout_s, float(startup_stall_timeout_s))
        self._max_reconnects = max(0, int(max_reconnects))
        self._bytesperline = width * 2

        try:
            import cv2  # type: ignore[import-not-found]

            self._cv2: Any = cv2
        except ModuleNotFoundError:
            self._cv2 = None

        self._lifecycle_lock = threading.Lock()
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._ring: deque[V4L2Frame] = deque(maxlen=max(2, int(ring_size)))
        self._latest: V4L2Frame | None = None
        self._last_delivered_sequence = 0
        self._error: RuntimeError | None = None

        # Wakeup pipe lets close() interrupt select() in < 1 ms.
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)

        # Telemetry state (guarded by self._condition)
        self._frames_captured = 0
        self._kernel_drops = 0
        self._stalls = 0
        self._reconnects = 0
        self._kernel_ts_frames = 0
        self._userspace_ts_frames = 0
        self._last_kernel_seq: int | None = None
        self._last_monotonic_ns = 0
        self._recent_ts_ns: deque[int] = deque(maxlen=60)
        self._last_error_text: str | None = None

        # Prepare V4L2 format/buffers synchronously; optionally defer STREAMON
        # so multi-stream cameras (notably D405 shared-ISP RGB+Depth) can negotiate
        # all sibling formats before any endpoint enters STREAMON.
        self._device_path: Path = self._device_resolver()
        self._fd: int | None = None
        self._mmaps: list[mmap.mmap] = []
        self._streaming = False
        self._thread: threading.Thread | None = None
        try:
            self._prepare_device_with_retries()
            if auto_start:
                self.start()
        except BaseException:
            self._close_device()
            self._close_wakeup_pipe()
            raise

    def start(self) -> None:
        """Issue VIDIOC_STREAMON and launch the background reader thread."""

        with self._lifecycle_lock:
            if self._stop.is_set():
                raise RuntimeError(f"{self._role} native V4L2 reader is already closed")
            if self._streaming and self._thread is not None:
                return
            if self._fd is None:
                self._prepare_device_with_retries()
            assert self._fd is not None
            try:
                self._streamon_with_retries(self._fd)
                self._streaming = True
                thread = threading.Thread(
                    target=self._read_loop,
                    name=f"openarm-v4l2-{self._role}",
                    daemon=True,
                )
                thread.start()
                self._thread = thread
            except BaseException:
                self._close_device()
                raise

    @property
    def role(self) -> str:
        return self._role

    @property
    def device(self) -> Path:
        return self._device_path

    def capture(self, *, timeout_s: float) -> V4L2Frame:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise self._error
                if self._stop.is_set():
                    raise RuntimeError(f"{self._role} camera reader is closed")
                if (
                    self._latest is not None
                    and self._latest.source_sequence > self._last_delivered_sequence
                ):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{self._role} camera {self._device_path} produced no frame within "
                        f"{timeout_s:.2f}s; check the shared USB hub, cable, and power"
                    )
                self._condition.wait(remaining)
            assert self._latest is not None
            sample = self._latest
            self._last_delivered_sequence = sample.source_sequence
            return sample

    def wait_next(self, *, after_sequence: int, timeout_s: float) -> V4L2Frame:
        """Wait until at least one frame has ``source_sequence > after_sequence``."""

        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise self._error
                if self._stop.is_set():
                    raise RuntimeError(f"{self._role} camera reader is closed")
                if self._latest is not None and self._latest.source_sequence > after_sequence:
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{self._role} camera {self._device_path} produced no new frame within "
                        f"{timeout_s:.2f}s"
                    )
                self._condition.wait(remaining)

    def latest(self) -> V4L2Frame | None:
        with self._condition:
            if self._error is not None:
                raise self._error
            if self._stop.is_set():
                raise RuntimeError(f"{self._role} camera reader is closed")
            return self._latest

    def closest(
        self,
        target_monotonic_ns: int,
        *,
        after_sequence: int = -1,
        max_skew_ns: int | None = None,
    ) -> V4L2Frame | None:
        """Return the buffered frame closest to ``target_monotonic_ns`` with seq > after_sequence."""

        with self._condition:
            if self._error is not None:
                raise self._error
            if self._stop.is_set():
                raise RuntimeError(f"{self._role} camera reader is closed")
            candidates = [f for f in self._ring if f.source_sequence > after_sequence]
            if not candidates:
                return None
            best = min(candidates, key=lambda f: abs(f.monotonic_ns - target_monotonic_ns))
            if (
                max_skew_ns is not None
                and abs(best.monotonic_ns - target_monotonic_ns) > max_skew_ns
            ):
                return None
            return best

    def history(self) -> tuple[V4L2Frame, ...]:
        with self._condition:
            if self._error is not None:
                raise self._error
            if self._stop.is_set():
                raise RuntimeError(f"{self._role} camera reader is closed")
            return tuple(self._ring)

    def stats(self) -> V4L2StreamStats:
        with self._condition:
            fps = 0.0
            if len(self._recent_ts_ns) >= 2:
                span_ns = self._recent_ts_ns[-1] - self._recent_ts_ns[0]
                if span_ns > 0:
                    fps = (len(self._recent_ts_ns) - 1) * 1_000_000_000 / span_ns
            return V4L2StreamStats(
                role=self._role,
                device=str(self._device_path),
                pixel_format=self._pixel_format.strip(),
                frames_captured=self._frames_captured,
                kernel_drops=self._kernel_drops,
                stalls=self._stalls,
                reconnects=self._reconnects,
                kernel_timestamp_frames=self._kernel_ts_frames,
                userspace_fallback_frames=self._userspace_ts_frames,
                effective_fps=fps,
                last_kernel_sequence=self._last_kernel_seq,
                last_error=self._last_error_text,
            )

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._stop.is_set():
                return
            self._stop.set()
            thread = self._thread
            self._signal_wakeup()
        with self._condition:
            self._condition.notify_all()
        if thread is not None:
            thread.join(timeout=max(2.0, self._startup_stall_timeout_s + 1.0))
            if thread.is_alive():
                raise RuntimeError(f"{self._role} native V4L2 reader did not stop")
        else:
            # Reader thread was never started; close prepared FDs synchronously.
            self._close_device()
        self._close_wakeup_pipe()

    def _signal_wakeup(self) -> None:
        if self._wake_w >= 0:
            with suppress(OSError):
                os.write(self._wake_w, b"x")

    def _close_wakeup_pipe(self) -> None:
        r_fd, self._wake_r = self._wake_r, -1
        w_fd, self._wake_w = self._wake_w, -1
        if r_fd >= 0:
            with suppress(OSError):
                os.close(r_fd)
        if w_fd >= 0:
            with suppress(OSError):
                os.close(w_fd)

    def _streamon_with_retries(self, fd: int) -> None:
        last_exc: OSError | None = None
        for attempt in range(1, _OPEN_RETRY_ATTEMPTS + 1):
            try:
                fcntl.ioctl(fd, _VIDIOC_STREAMON, struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE))
                return
            except OSError as exc:
                last_exc = exc
                if exc.errno not in _TRANSIENT_OPEN_ERRNOS or attempt >= _OPEN_RETRY_ATTEMPTS:
                    raise
                if self._stop.wait(_OPEN_RETRY_DELAY_S * attempt):
                    raise RuntimeError(f"{self._role} cancelled during STREAMON") from exc
        assert last_exc is not None
        raise last_exc

    def _prepare_device_with_retries(self) -> None:
        last_exc: OSError | None = None
        for attempt in range(1, _OPEN_RETRY_ATTEMPTS + 1):
            try:
                self._prepare_device_once()
                return
            except OSError as exc:
                last_exc = exc
                if exc.errno not in _TRANSIENT_OPEN_ERRNOS:
                    raise
                if attempt >= _OPEN_RETRY_ATTEMPTS:
                    break
                logger.warning(
                    "[v4l2-open] %s (%s) transient %s on attempt %d/%d; retrying",
                    self._role,
                    self._device_path,
                    exc,
                    attempt,
                    _OPEN_RETRY_ATTEMPTS,
                )
                if self._stop.wait(_OPEN_RETRY_DELAY_S * attempt):
                    raise RuntimeError(f"{self._role} cancelled during open") from exc
        assert last_exc is not None
        raise RuntimeError(
            f"{self._role} failed to open {self._device_path} after {_OPEN_RETRY_ATTEMPTS} "
            f"attempts: {last_exc}"
        ) from last_exc

    def _open_and_start_device(self) -> None:
        self._prepare_device_with_retries()
        assert self._fd is not None
        try:
            self._streamon_with_retries(self._fd)
            self._streaming = True
        except BaseException:
            self._close_device()
            raise

    def _prepare_device_once(self) -> None:
        device = self._device_resolver()
        self._device_path = device
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        mmaps: list[mmap.mmap] = []
        bytesperline = self._width * 2
        try:
            # 1. Negotiate format (VIDIOC_S_FMT); check G_FMT first so shared-ISP
            # cameras (e.g. D405) can reopen one stream while its sibling is active.
            want_pf = _fourcc_int(self._pixel_format)
            gfmt = bytearray(208)
            struct.pack_into("<I", gfmt, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            need_s_fmt = True
            with suppress(OSError):
                fcntl.ioctl(fd, _VIDIOC_G_FMT, gfmt, True)
                cur_w, cur_h, cur_pf, _cur_field, cur_bpl = struct.unpack_from("<IIIII", gfmt, 8)
                if (cur_w, cur_h, cur_pf) == (self._width, self._height, want_pf):
                    bytesperline = max(cur_bpl, self._width * 2)
                    need_s_fmt = False
            if need_s_fmt:
                fmt = bytearray(208)
                struct.pack_into(
                    "<I4xIIII",
                    fmt,
                    0,
                    _V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    self._width,
                    self._height,
                    want_pf,
                    _V4L2_FIELD_NONE,
                )
                fcntl.ioctl(fd, _VIDIOC_S_FMT, fmt, True)
                actual_w, actual_h, actual_pf, _field, actual_bpl = struct.unpack_from(
                    "<IIIII", fmt, 8
                )
                if (actual_w, actual_h, actual_pf) != (self._width, self._height, want_pf):
                    actual_fourcc = actual_pf.to_bytes(4, "little").decode(
                        "ascii", errors="replace"
                    )
                    raise RuntimeError(
                        f"{self._role} V4L2 format is ({actual_w}, {actual_h}, {actual_fourcc!r}), "
                        f"expected ({self._width}, {self._height}, {self._pixel_format!r})"
                    )
                bytesperline = max(actual_bpl, self._width * 2)

            # 2. Configure framerate (VIDIOC_S_PARM); check G_PARM first.
            gparm = bytearray(204)
            struct.pack_into("<I", gparm, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            need_s_parm = True
            with suppress(OSError):
                fcntl.ioctl(fd, _VIDIOC_G_PARM, gparm, True)
                g_num, g_den = struct.unpack_from("<II", gparm, 12)
                if g_num > 0 and round(g_den / g_num) == self._fps:
                    need_s_parm = False
            if need_s_parm:
                parm = bytearray(204)
                struct.pack_into("<I", parm, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<II", parm, 12, 1, self._fps)
                fcntl.ioctl(fd, _VIDIOC_S_PARM, parm, True)
                num, den = struct.unpack_from("<II", parm, 12)
                actual_fps = round(den / num) if num > 0 else 0
                if actual_fps != self._fps:
                    raise RuntimeError(
                        f"{self._role} V4L2 fps is {actual_fps} ({den}/{num}), expected {self._fps}"
                    )

            # 3. Configure exposure controls (RGB YUYV streams)
            if self._pixel_format == "YUYV":
                self._configure_exposure(fd)

            # 4. Request kernel MMAP buffers (VIDIOC_REQBUFS)
            req = bytearray(
                struct.pack(
                    "<III8x", self._buffer_count, _V4L2_BUF_TYPE_VIDEO_CAPTURE, _V4L2_MEMORY_MMAP
                )
            )
            fcntl.ioctl(fd, _VIDIOC_REQBUFS, req, True)
            granted = struct.unpack_from("<I", req, 0)[0]
            if granted < 2:
                raise RuntimeError(f"{self._role} V4L2 granted only {granted} mmap buffer(s)")

            # 5. Query, mmap, and queue every buffer
            min_buf_bytes = self._height * bytesperline
            for idx in range(granted):
                qbuf = bytearray(88)
                struct.pack_into("<II", qbuf, 0, idx, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", qbuf, 60, _V4L2_MEMORY_MMAP)
                fcntl.ioctl(fd, _VIDIOC_QUERYBUF, qbuf, True)
                offset = struct.unpack_from("<I", qbuf, 64)[0]
                length = struct.unpack_from("<I", qbuf, 72)[0]
                if length < min_buf_bytes:
                    raise RuntimeError(
                        f"{self._role} V4L2 buffer length {length} < required {min_buf_bytes}"
                    )
                buf_map = mmap.mmap(
                    fd,
                    length,
                    mmap.MAP_SHARED,
                    mmap.PROT_READ | mmap.PROT_WRITE,
                    offset=offset,
                )
                mmaps.append(buf_map)
                fcntl.ioctl(fd, _VIDIOC_QBUF, qbuf, True)
        except BaseException:
            for buf_map in mmaps:
                with suppress(OSError, BufferError):
                    buf_map.close()
            os.close(fd)
            raise
        self._fd = fd
        self._mmaps = mmaps
        self._bytesperline = bytesperline
        self._streaming = False

    def _configure_exposure(self, fd: int) -> None:
        # Disable auto-exposure-priority to prevent silent 30->15fps drops in dim light.
        with suppress(OSError):
            _set_ctrl(fd, _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)
        if self._exposure_mode != "manual":
            return
        if self._exposure_absolute is None:
            raise RuntimeError(f"{self._role} manual exposure requires exposure_absolute")
        try:
            _set_ctrl(fd, _V4L2_CID_EXPOSURE_AUTO, 1)
            _set_ctrl(fd, _V4L2_CID_EXPOSURE_ABSOLUTE, self._exposure_absolute)
            actual_mode = _get_ctrl(fd, _V4L2_CID_EXPOSURE_AUTO)
            actual_exposure = _get_ctrl(fd, _V4L2_CID_EXPOSURE_ABSOLUTE)
        except OSError as exc:
            raise RuntimeError(f"{self._role} could not configure manual exposure: {exc}") from exc
        if (actual_mode, actual_exposure) != (1, self._exposure_absolute):
            raise RuntimeError(
                f"{self._role} manual exposure is {(actual_mode, actual_exposure)}, "
                f"expected {(1, self._exposure_absolute)}"
            )

    def _close_device(self) -> None:
        fd, self._fd = self._fd, None
        mmaps, self._mmaps = self._mmaps, []
        was_streaming, self._streaming = self._streaming, False
        try:
            if fd is not None and was_streaming:
                with suppress(OSError):
                    fcntl.ioctl(
                        fd, _VIDIOC_STREAMOFF, struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                    )
            for buf_map in mmaps:
                with suppress(OSError, BufferError):
                    buf_map.close()
        finally:
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)

    def _read_loop(self) -> None:
        source_sequence = 0
        consecutive_failures = 0
        awaiting_first_frame = True
        last_valid_m = time.monotonic()
        try:
            while not self._stop.is_set():
                fd = self._fd
                if fd is None:
                    consecutive_failures += 1
                    if not self._attempt_reconnect(consecutive_failures):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                wait_limit = (
                    self._startup_stall_timeout_s if awaiting_first_frame else self._stall_timeout_s
                )
                remaining_wait = wait_limit - (time.monotonic() - last_valid_m)
                if remaining_wait <= 0:
                    with self._condition:
                        self._stalls += 1
                    consecutive_failures += 1
                    if not self._handle_stream_fault(
                        f"no valid frame within {wait_limit:.2f}s (USB stall)",
                        consecutive_failures,
                    ):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                watch_fds = [fd, self._wake_r] if self._wake_r >= 0 else [fd]
                try:
                    ready, _, _ = select.select(watch_fds, [], [], remaining_wait)
                except (OSError, ValueError) as exc:
                    if self._stop.is_set():
                        return
                    consecutive_failures += 1
                    if not self._handle_stream_fault(f"select failed: {exc}", consecutive_failures):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                if self._stop.is_set():
                    return
                if not ready or fd not in ready:
                    continue

                dqbuf = bytearray(88)
                struct.pack_into("<I", dqbuf, 4, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", dqbuf, 60, _V4L2_MEMORY_MMAP)
                try:
                    fcntl.ioctl(fd, _VIDIOC_DQBUF, dqbuf, True)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    if self._stop.is_set():
                        return
                    if exc.errno in (errno.EAGAIN, errno.EINTR):
                        continue
                    consecutive_failures += 1
                    if not self._handle_stream_fault(
                        f"VIDIOC_DQBUF failed: {exc}", consecutive_failures
                    ):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                now_ns = time.monotonic_ns()
                buf_index, _btype, bytesused, flags = struct.unpack_from("<IIII", dqbuf, 0)
                tv_sec, tv_usec = struct.unpack_from("<qq", dqbuf, 24)
                kernel_seq = struct.unpack_from("<I", dqbuf, 56)[0]

                expected_bytes = self._height * self._bytesperline
                has_buf_error = bool(flags & _V4L2_BUF_FLAG_ERROR)
                frame_ok = (
                    not has_buf_error
                    and bytesused >= expected_bytes
                    and 0 <= buf_index < len(self._mmaps)
                    and len(self._mmaps[buf_index]) >= expected_bytes
                )
                image: np.ndarray | None = None
                decode_exc: Exception | None = None
                if frame_ok:
                    raw_view = memoryview(self._mmaps[buf_index])[:expected_bytes]
                    try:
                        if self._pixel_format == "YUYV":
                            image = _decode_yuyv_to_rgb(
                                raw_view,
                                self._width,
                                self._height,
                                self._cv2,
                                bytesperline=self._bytesperline,
                            )
                        else:
                            image = _decode_z16(
                                raw_view,
                                self._width,
                                self._height,
                                bytesperline=self._bytesperline,
                            )
                    except Exception as exc:
                        decode_exc = exc
                    finally:
                        raw_view.release()

                # Always re-queue the MMAP buffer immediately so the kernel never starves.
                qbuf = bytearray(88)
                struct.pack_into("<II", qbuf, 0, buf_index, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", qbuf, 60, _V4L2_MEMORY_MMAP)
                try:
                    fcntl.ioctl(fd, _VIDIOC_QBUF, qbuf, True)
                except OSError as exc:
                    if self._stop.is_set():
                        return
                    consecutive_failures += 1
                    if not self._handle_stream_fault(
                        f"VIDIOC_QBUF failed: {exc}", consecutive_failures
                    ):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                if decode_exc is not None:
                    consecutive_failures += 1
                    if not self._handle_stream_fault(
                        f"frame decode failed: {decode_exc}", consecutive_failures
                    ):
                        return
                    awaiting_first_frame = True
                    last_valid_m = time.monotonic()
                    continue

                if image is None:
                    continue

                # Extract kernel CLOCK_MONOTONIC timestamp when flagged and sane.
                use_kernel_ts = (
                    flags & _V4L2_BUF_FLAG_TIMESTAMP_MASK
                ) == _V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC
                captured_ns = now_ns
                used_kernel = False
                if use_kernel_ts and (tv_sec > 0 or tv_usec > 0):
                    k_ns = tv_sec * 1_000_000_000 + tv_usec * 1_000
                    delta_ns = now_ns - k_ns
                    if -50_000_000 <= delta_ns <= 2_000_000_000:
                        captured_ns = min(k_ns, now_ns)
                        used_kernel = True

                # Guarantee strictly increasing monotonic timestamps for downstream validators.
                if captured_ns <= self._last_monotonic_ns:
                    captured_ns = self._last_monotonic_ns + 1
                self._last_monotonic_ns = captured_ns

                consecutive_failures = 0
                awaiting_first_frame = False
                last_valid_m = time.monotonic()
                source_sequence += 1
                sample = V4L2Frame(
                    source_sequence=source_sequence,
                    monotonic_ns=captured_ns,
                    image=image,
                    kernel_sequence=kernel_seq,
                    kernel_timestamp=used_kernel,
                )

                with self._condition:
                    if self._last_kernel_seq is not None and kernel_seq > self._last_kernel_seq + 1:
                        self._kernel_drops += kernel_seq - self._last_kernel_seq - 1
                    self._last_kernel_seq = kernel_seq
                    self._frames_captured += 1
                    if used_kernel:
                        self._kernel_ts_frames += 1
                    else:
                        self._userspace_ts_frames += 1
                    self._recent_ts_ns.append(captured_ns)
                    self._last_error_text = None
                    self._latest = sample
                    self._ring.append(sample)
                    self._condition.notify_all()
        except BaseException as exc:
            if not self._stop.is_set():
                err = RuntimeError(f"{self._role} V4L2 reader thread crashed: {exc}")
                err.__cause__ = exc
                self._fail(err)
        finally:
            self._close_device()

    def _handle_stream_fault(self, reason: str, failures: int) -> bool:
        self._close_device()
        with self._condition:
            self._last_error_text = reason
            self._last_kernel_seq = None
        if failures > self._max_reconnects:
            self._fail(
                RuntimeError(
                    f"{self._role} camera {self._device_path} failed after {self._max_reconnects} "
                    f"reconnect attempts ({reason}); check USB hub, cable, and power"
                )
            )
            return False
        logger.warning(
            "[v4l2-watchdog] %s (%s): %s; attempting soft-reopen (%d/%d)",
            self._role,
            self._device_path,
            reason,
            failures,
            self._max_reconnects,
        )
        return self._attempt_reconnect(failures)

    def _attempt_reconnect(self, attempt: int) -> bool:
        if attempt > self._max_reconnects:
            self._fail(
                RuntimeError(
                    f"{self._role} camera failed after {self._max_reconnects} reconnect attempts"
                )
            )
            return False
        backoff = min(1.5, _RECONNECT_BACKOFF_S * max(1, attempt))
        if self._stop.wait(backoff):
            return False
        try:
            self._open_and_start_device()
        except Exception as exc:
            with self._condition:
                self._last_error_text = f"reopen failed: {exc}"
            if attempt >= self._max_reconnects:
                self._fail(
                    RuntimeError(
                        f"{self._role} camera failed to reopen after {self._max_reconnects} "
                        f"attempts: {exc}"
                    )
                )
                return False
            return True
        with self._condition:
            self._reconnects += 1
            self._last_error_text = None
        logger.info("[v4l2-watchdog] %s recovered on %s", self._role, self._device_path)
        return True

    def _fail(self, error: RuntimeError) -> None:
        with self._condition:
            self._error = error
            self._last_error_text = str(error)
            self._condition.notify_all()
