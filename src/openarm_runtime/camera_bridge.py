"""Config-driven live camera ownership for OpenArm collection."""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .cameras import CameraFrameMetadata, CameraSetValidator
from .collection.schema import CameraSample, validate_camera_image
from .configuration import CameraConfig, SystemConfig
from .v4l2_native import NativeV4L2Stream, supports_pixel_format


@dataclass(frozen=True)
class CameraCapture:
    source_sequence: int
    monotonic_ns: int
    image: Any

    def __post_init__(self) -> None:
        for label, value in (
            ("source_sequence", self.source_sequence),
            ("monotonic_ns", self.monotonic_ns),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"camera capture {label} must be a non-negative integer")
        if self.image is None:
            raise ValueError("camera capture image is missing")


class CameraDeviceReader(Protocol):
    def capture(self, *, timeout_s: float) -> CameraCapture: ...

    def latest(self) -> CameraCapture | None: ...

    def close(self) -> None: ...


class CameraBackend(Protocol):
    def open(self, stream: CameraConfig) -> CameraDeviceReader: ...


@dataclass(frozen=True)
class CameraHealthStream:
    device_id: str
    first_sequence: int
    last_sequence: int
    shape: tuple[int, int, int]
    configured_fps: int


@dataclass(frozen=True)
class CameraHealthReport:
    sample_count: int
    elapsed_s: float
    effective_fps: float
    max_pair_skew_ms: float
    streams: dict[str, CameraHealthStream]


def _external_drift(readers, period_ns):
    """Project external phase offsets until the fastest clock gains one frame.

    Use the rolling kernel timestamp rates only for choosing the first bundle.
    A sparse or drop-contaminated rate window falls back to current timestamps.
    """
    periods = {}
    for role, reader in readers:
        if not role.startswith("agent"):
            continue
        stats = getattr(reader, "stats", None)
        if not callable(stats):
            return {}
        fps = getattr(stats(), "effective_fps", None)
        if not isinstance(fps, (int, float)) or not fps > 0:
            return {}
        periods[role] = 1e9 / fps
        if abs(periods[role] - period_ns) > 0.005 * period_ns:
            return {}
    if not periods:
        return {}
    fastest = min(periods.values())
    difference = max(periods.values()) - fastest
    if difference < period_ns * 0.0001:  # avoid projecting sub-100 ppm jitter
        return {}
    return {r: round((p - fastest) * period_ns / difference) for r, p in periods.items()}


class V4L2CameraSet:
    """Open each configured V4L2 stream once and return role-keyed RGB frames."""

    def __init__(self, config: SystemConfig, *, backend: CameraBackend | None = None) -> None:
        if not isinstance(config, SystemConfig):
            raise TypeError("V4L2CameraSet requires SystemConfig")
        if not config.cameras.collection_ready:
            raise ValueError("required camera identities are not commissioned")
        self._streams = tuple(stream for stream in config.cameras.streams if stream.enabled)
        unsupported = [stream.role for stream in self._streams if stream.driver != "v4l2"]
        if unsupported:
            raise ValueError(f"enabled camera roles require unsupported drivers: {unsupported}")
        self._startup_timeout_s = config.cameras.startup_timeout_s
        self._max_age_ns = int(config.cameras.max_age_s * 1_000_000_000)
        self._max_pair_skew_ns = int(config.cameras.max_pair_skew_s * 1_000_000_000)
        self._backend = backend or _NativeV4L2Backend()
        self._state_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._readers: dict[str, CameraDeviceReader] = {}
        self._epochs: dict[str, str] = {}
        self._last_synced_seq: dict[str, int] = {}
        self._executor: ThreadPoolExecutor | None = None

    def __enter__(self) -> V4L2CameraSet:
        if self._readers:
            raise RuntimeError("camera set is already open")
        try:
            for stream in self._streams:
                # Both wrist D405s use bulk endpoints on the same downstream hub.
                # Stagger startup only. Preserve camera clocks and all sequence gaps.
                if (
                    isinstance(self._backend, _NativeV4L2Backend)
                    and stream.role == "wrist_right"
                    and "wrist_left" in self._readers
                ):
                    time.sleep(0.4 / stream.fps)
                self._readers[stream.role] = self._backend.open(stream)
                self._epochs[stream.role] = uuid.uuid4().hex
            deadline = time.monotonic() + self._startup_timeout_s
            for stream in self._streams:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("camera set startup timed out")
                capture = self._readers[stream.role].capture(timeout_s=remaining)
                validate_camera_image(capture.image, stream)
            self._executor = ThreadPoolExecutor(
                max_workers=len(self._streams),
                thread_name_prefix="openarm-camera-set",
            )
        except BaseException:
            with suppress(RuntimeError):
                self._close()
            raise
        return self

    def capture(self, *, timeout_s: float) -> dict[str, CameraSample]:
        if len(self._readers) != len(self._streams) or self._executor is None:
            raise RuntimeError("camera set is not open")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("camera capture timeout must be finite and positive")
        deadline = time.monotonic() + timeout_s
        with self._capture_lock:
            if self._supports_ring_sync():
                captures = self._capture_ring_synchronized(deadline=deadline)
            else:
                captures = self._capture_roles(
                    tuple(stream.role for stream in self._streams),
                    deadline=deadline,
                )
                while True:
                    latest_ns = max(capture.monotonic_ns for capture in captures.values())
                    lagging_roles = tuple(
                        role
                        for role, capture in captures.items()
                        if latest_ns - capture.monotonic_ns > self._max_pair_skew_ns
                    )
                    if not lagging_roles:
                        break
                    captures.update(self._capture_roles(lagging_roles, deadline=deadline))
                for role, capture in captures.items():
                    self._last_synced_seq[role] = capture.source_sequence

        return self._wrap_samples(captures)

    def sync_snapshot(
        self,
        *,
        after: Mapping[str, int] | None = None,
        max_skew_ns: int | None = None,
    ) -> dict[str, CameraSample] | None:
        """Select a recent synchronized frame set without replaying old ring history."""

        with self._state_lock:
            if len(self._readers) != len(self._streams) or self._executor is None:
                raise RuntimeError("camera set is not open")
        limit_skew_ns = self._max_pair_skew_ns if max_skew_ns is None else max_skew_ns
        min_seq = {
            stream.role: (-1 if after is None else int(after.get(stream.role, -1)))
            for stream in self._streams
        }
        # The configured 50 ms is a rejection ceiling, not a matching target.
        # Allow two milliseconds for drift around a single native frame period.
        period = round(1e9 / min(stream.fps for stream in self._streams))
        matched = self._match_from_rings(
            after=min_seq, max_skew_ns=min(limit_skew_ns, period + 2_000_000)
        )
        if matched is None:
            return None
        return self._wrap_samples(matched)

    def stream_stats(self) -> dict[str, dict[str, Any]]:
        """Return per-camera V4L2 telemetry (kernel timestamps, drops, stalls, reconnects)."""

        with self._state_lock:
            readers_snapshot = tuple(self._readers.items())
        report: dict[str, dict[str, Any]] = {}
        for role, reader in readers_snapshot:
            stats_fn = getattr(reader, "stats", None)
            if callable(stats_fn):
                stats = stats_fn()
                report[role] = stats.as_dict() if hasattr(stats, "as_dict") else dict(stats)
        return report

    def _supports_ring_sync(self) -> bool:
        with self._state_lock:
            readers = tuple(self._readers.values())
        return bool(readers) and all(
            callable(getattr(reader, "history", None))
            and callable(getattr(reader, "wait_next", None))
            for reader in readers
        )

    def _match_from_rings(
        self,
        *,
        after: Mapping[str, int],
        max_skew_ns: int,
    ) -> dict[str, CameraCapture] | None:
        with self._state_lock:
            readers_snapshot = tuple(self._readers.items())
        if len(readers_snapshot) != len(self._streams):
            return None

        # Reserve time for IPC, command lookup and validation before the 250 ms deadline.
        min_fresh_ns = time.monotonic_ns() - min(self._max_age_ns, 150_000_000)

        candidates_by_role: dict[str, list[CameraCapture]] = {}
        for role, reader in readers_snapshot:
            history_fn = getattr(reader, "history", None)
            history = history_fn() if callable(history_fn) else (reader.latest(),)
            frames = [
                f
                for f in history
                if f is not None
                and f.source_sequence > after[role]
                and f.monotonic_ns >= min_fresh_ns
            ]
            if not frames:
                return None
            candidates_by_role[role] = frames

        period = round(1e9 / min(s.fps for s in self._streams))
        first = {role: frames[0] for role, frames in candidates_by_role.items()}
        oldest = min(f.monotonic_ns for f in first.values())
        newest = min(frames[-1].monotonic_ns for frames in candidates_by_role.values())
        now = time.monotonic_ns()
        live = all(n > 0 for n in after.values()) and now - oldest <= 3 * period
        if live:
            # Even if one kernel counter jumped, the next unread frames on the
            # other six streams remain valid. Never fast-forward the entire set.
            span = max(f.monotonic_ns for f in first.values()) - oldest
            if span <= max_skew_ns:
                return first

        if live or (
            all(len(v) >= 2 for v in candidates_by_role.values())
            and all(n < 0 for n in after.values())
        ):
            # Find the minimum covering interval. For each possible lower
            # bound the first eligible frame of each role minimizes its end.
            # On reacquisition prefer a fresh match. For a live reader search
            # one period ahead and break ties in favour of continuity.
            floor = oldest if live else max(newest - period, now - 3 * period)
            ceiling = min(newest, oldest + period + 2_000_000) if live else newest
            starts = sorted(
                {
                    f.monotonic_ns
                    for frames in candidates_by_role.values()
                    for f in frames
                    if floor <= f.monotonic_ns <= ceiling
                },
                reverse=not live,
            )
            best = None
            best_score = None
            drift = {} if live else _external_drift(readers_snapshot, period)
            for start in starts:
                selection = {
                    role: next(f for f in frames if f.monotonic_ns >= start)
                    for role, frames in candidates_by_role.items()
                }
                span = max(f.monotonic_ns for f in selection.values()) - start
                if span > max_skew_ns:
                    continue
                # A tight initial bundle may already be diverging. Minimize
                # the worst current/projected spread without retiming frames.
                projected = [selection[r].monotonic_ns + offset for r, offset in drift.items()]
                worst = max(span, max(projected) - min(projected)) if projected else span
                # A wrist slip must not pull an otherwise aligned external
                # camera ahead. Only skip a frame if needed to meet the bound.
                skips = (
                    sum(
                        frame.source_sequence - first[r].source_sequence
                        for r, frame in selection.items()
                        if r.startswith("agent")
                    )
                    if live
                    else 0
                )
                score = (skips, worst, span)
                if best_score is None or score < best_score:
                    best, best_score = selection, score
            if best:
                return best
            if live:
                # The slowest camera may not have delivered the next frame yet.
                return None

        # Walk backwards only when a camera is too far ahead of the slowest.
        # The first feasible tuple maximizes the oldest timestamp.
        while candidates_by_role:
            selected = {role: frames[-1] for role, frames in candidates_by_role.items()}
            limit = min(f.monotonic_ns for f in selected.values()) + max_skew_ns
            ahead = [role for role, f in selected.items() if f.monotonic_ns > limit]
            if not ahead:
                return selected
            for role in ahead:
                candidates_by_role[role].pop()
                if not candidates_by_role[role]:
                    return None
        return None

    def _capture_ring_synchronized(self, *, deadline: float) -> dict[str, CameraCapture]:
        assert self._executor is not None
        roles = tuple(stream.role for stream in self._streams)
        after = {role: self._last_synced_seq.get(role, 0) for role in roles}
        while True:
            matched = self._match_from_rings(after=after, max_skew_ns=self._max_pair_skew_ns)
            if matched is not None:
                for role, frame in matched.items():
                    self._last_synced_seq[role] = frame.source_sequence
                return matched
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("camera set synchronization timed out")
            pending_roles: list[str] = []
            latest_map: dict[str, CameraCapture] = {}
            for role in roles:
                latest = self._readers[role].latest()
                if latest is None or latest.source_sequence <= after[role]:
                    pending_roles.append(role)
                else:
                    latest_map[role] = latest
            if not pending_roles and latest_map:
                slowest_role = min(latest_map, key=lambda r: latest_map[r].monotonic_ns)
                wait_after = latest_map[slowest_role].source_sequence
                self._readers[slowest_role].wait_next(  # type: ignore[attr-defined]
                    after_sequence=wait_after,
                    timeout_s=remaining,
                )
            else:
                futures = {
                    role: self._executor.submit(
                        self._readers[role].wait_next,  # type: ignore[attr-defined]
                        after_sequence=after[role],
                        timeout_s=remaining,
                    )
                    for role in pending_roles
                }
                try:
                    for future in futures.values():
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError("camera set synchronization timed out")
                        future.result(timeout=rem)
                except BaseException:
                    for future in futures.values():
                        future.cancel()
                    raise

    def _wrap_samples(self, captures: Mapping[str, CameraCapture]) -> dict[str, CameraSample]:
        stream_by_role = {stream.role: stream for stream in self._streams}
        return {
            role: CameraSample(
                CameraFrameMetadata(
                    role=role,
                    device_id=str(stream_by_role[role].device_id),
                    stream_epoch=self._epochs[role],
                    source_sequence=capture.source_sequence,
                    monotonic_ns=capture.monotonic_ns,
                ),
                capture.image,
            )
            for role, capture in captures.items()
        }

    def latest(self) -> dict[str, CameraSample]:
        """Snapshot the newest frames without advancing collection delivery state."""

        with self._state_lock:
            if len(self._readers) != len(self._streams) or self._executor is None:
                raise RuntimeError("camera set is not open")
            readers_snapshot = tuple(self._readers.items())
            epochs_snapshot = dict(self._epochs)
        captures = {role: reader.latest() for role, reader in readers_snapshot}
        if any(capture is None for capture in captures.values()):
            return {}
        stream_by_role = {stream.role: stream for stream in self._streams}
        return {
            role: CameraSample(
                CameraFrameMetadata(
                    role=role,
                    device_id=str(stream_by_role[role].device_id),
                    stream_epoch=epochs_snapshot[role],
                    source_sequence=capture.source_sequence,
                    monotonic_ns=capture.monotonic_ns,
                ),
                capture.image,
            )
            for role, candidate in captures.items()
            if (capture := candidate) is not None
        }

    def _capture_roles(
        self,
        roles: tuple[str, ...],
        *,
        deadline: float,
    ) -> dict[str, CameraCapture]:
        assert self._executor is not None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("camera set synchronization timed out")
        futures: dict[str, Future[CameraCapture]] = {
            role: self._executor.submit(
                self._readers[role].capture,
                timeout_s=remaining,
            )
            for role in roles
        }
        captures: dict[str, CameraCapture] = {}
        try:
            for role, future in futures.items():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("camera set synchronization timed out")
                captures[role] = future.result(timeout=remaining)
        except BaseException:
            for future in futures.values():
                future.cancel()
            raise
        return captures

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._close()

    def _close(self) -> None:
        errors: list[BaseException] = []
        with self._state_lock:
            executor, self._executor = self._executor, None
            readers_to_close = list(reversed(tuple(self._readers.values())))
            self._readers.clear()
            self._epochs.clear()
            self._last_synced_seq.clear()
        for reader in readers_to_close:
            try:
                reader.close()
            except BaseException as error:
                errors.append(error)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if errors:
            raise RuntimeError(f"failed to stop {len(errors)} camera stream(s)") from errors[0]


def check_v4l2_cameras(
    config: SystemConfig,
    *,
    sample_count: int,
    timeout_s: float,
    backend: CameraBackend | None = None,
) -> CameraHealthReport:
    """Open the configured cameras once and validate a finite live sample window."""

    with V4L2CameraSet(config, backend=backend) as cameras:
        return check_camera_source(
            config,
            cameras,
            sample_count=sample_count,
            timeout_s=timeout_s,
        )


def check_camera_source(
    config: SystemConfig,
    source: Any,
    *,
    sample_count: int,
    timeout_s: float,
) -> CameraHealthReport:
    """Validate a finite sample window from an already-owned camera source."""

    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("camera sample_count must be a positive integer")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("camera timeout must be finite and positive")

    stream_by_role = {stream.role: stream for stream in config.cameras.streams if stream.enabled}
    validator = CameraSetValidator(config.cameras)
    first_sequences: dict[str, int] = {}
    last_sequences: dict[str, int] = {}
    shapes: dict[str, tuple[int, int, int]] = {}
    max_pair_skew_ns = 0

    started_ns = time.monotonic_ns()
    for _ in range(sample_count):
        samples = source.capture(timeout_s=timeout_s)
        metadata = {role: sample.metadata for role, sample in samples.items()}
        validator.validate(metadata, now_ns=time.monotonic_ns())
        timestamps = [frame.monotonic_ns for frame in metadata.values()]
        max_pair_skew_ns = max(max_pair_skew_ns, max(timestamps) - min(timestamps))
        for role, sample in samples.items():
            stream = stream_by_role[role]
            validate_camera_image(sample.image, stream)
            first_sequences.setdefault(role, sample.metadata.source_sequence)
            last_sequences[role] = sample.metadata.source_sequence
            shapes[role] = tuple(sample.image.shape)
    elapsed_s = (time.monotonic_ns() - started_ns) / 1_000_000_000

    return CameraHealthReport(
        sample_count=sample_count,
        elapsed_s=elapsed_s,
        effective_fps=sample_count / elapsed_s,
        max_pair_skew_ms=max_pair_skew_ns / 1_000_000,
        streams={
            role: CameraHealthStream(
                device_id=str(stream.device_id),
                first_sequence=first_sequences[role],
                last_sequence=last_sequences[role],
                shape=shapes[role],
                configured_fps=stream.fps,
            )
            for role, stream in stream_by_role.items()
        },
    )


class _OpenCvReader:
    def __init__(self, capture: Any, cv2: Any, *, role: str, device: Path) -> None:
        self._capture = capture
        self._cv2 = cv2
        self._role = role
        self._device = device
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest: CameraCapture | None = None
        self._last_delivered_sequence = 0
        self._error: RuntimeError | None = None
        self._thread = threading.Thread(
            target=self._read_frames,
            name=f"openarm-{role}-camera",
            daemon=True,
        )
        self._thread.start()

    def capture(self, *, timeout_s: float) -> CameraCapture:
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
                        f"{self._role} camera {self._device} produced no frame within "
                        f"{timeout_s:.2f}s; check the shared USB hub, cable, and power"
                    )
                self._condition.wait(remaining)
            assert self._latest is not None
            sample = self._latest
            self._last_delivered_sequence = sample.source_sequence
            return sample

    def latest(self) -> CameraCapture | None:
        with self._condition:
            if self._error is not None:
                raise self._error
            if self._stop.is_set():
                raise RuntimeError(f"{self._role} camera reader is closed")
            return self._latest

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._capture.release()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            raise RuntimeError(f"{self._role} camera reader did not stop")

    def _read_frames(self) -> None:
        sequence = 0
        while not self._stop.is_set():
            try:
                ok, image = self._capture.read()
            except Exception as exc:  # pragma: no cover - native backend failure
                error = RuntimeError(
                    f"{self._role} camera {self._device} read failed; "
                    "check the shared USB hub, cable, and power"
                )
                error.__cause__ = exc
                self._fail(error)
                return
            captured_ns = time.monotonic_ns()
            if not ok or image is None:
                if not self._stop.is_set():
                    self._fail(
                        RuntimeError(
                            f"{self._role} camera {self._device} disappeared or stopped "
                            "delivering frames; check the shared USB hub, cable, and power"
                        )
                    )
                return
            try:
                image = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2RGB)
            except Exception as exc:  # pragma: no cover - native backend failure
                error = RuntimeError(f"{self._role} camera color conversion failed")
                error.__cause__ = exc
                self._fail(error)
                return
            sequence += 1
            sample = CameraCapture(sequence, captured_ns, image)
            with self._condition:
                self._latest = sample
                self._condition.notify_all()

    def _fail(self, error: RuntimeError) -> None:
        with self._condition:
            self._error = error
            self._condition.notify_all()


class _NativeV4L2Backend:
    """Default Linux V4L2 ioctl/mmap backend with kernel timestamps and watchdog."""

    def open(self, stream: CameraConfig) -> CameraDeviceReader:
        # Extra driver buffers absorb transient dequeue stalls. Frame matching
        # still enforces the original freshness and skew bounds.
        options = {"buffer_count": 16} if stream.role in ("wrist_left", "wrist_right") else {}
        return NativeV4L2Stream(
            **options,
            role=stream.role,
            device_resolver=lambda s=stream: _resolve_v4l2_device(s),
            width=stream.width,
            height=stream.height,
            fps=stream.fps,
            pixel_format="YUYV",
            **stream.control_settings,
        )


class _OpenCvBackend:
    def open(self, stream: CameraConfig) -> CameraDeviceReader:
        if (
            stream.gain is not None
            or stream.white_balance_mode != "device"
            or stream.power_line_frequency is not None
        ):
            raise RuntimeError(
                f"{stream.role} OpenCV backend cannot lock gain, white balance or power-line "
                "frequency. Use native V4L2."
            )
        try:
            import cv2
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("V4L2 collection requires 'openarm-runtime[camera]'") from exc

        device = _resolve_v4l2_device(stream)
        capture = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open {stream.role} V4L2 device {device}")
        try:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, stream.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, stream.height)
            capture.set(cv2.CAP_PROP_FPS, stream.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if stream.exposure_mode == "auto":
                if (
                    not capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                    or round(capture.get(cv2.CAP_PROP_AUTO_EXPOSURE)) != 3
                ):
                    raise RuntimeError(f"{stream.role} could not enter auto exposure mode")
            elif stream.exposure_mode == "manual":
                if not capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1):
                    raise RuntimeError(f"{stream.role} could not enter manual exposure mode")
                if not capture.set(cv2.CAP_PROP_EXPOSURE, stream.exposure_absolute):
                    raise RuntimeError(f"{stream.role} could not set manual exposure")
                actual_exposure = round(capture.get(cv2.CAP_PROP_EXPOSURE))
                actual_mode = round(capture.get(cv2.CAP_PROP_AUTO_EXPOSURE))
                if (actual_mode, actual_exposure) != (1, stream.exposure_absolute):
                    raise RuntimeError(
                        f"{stream.role} manual exposure is {(actual_mode, actual_exposure)}, "
                        f"expected {(1, stream.exposure_absolute)}"
                    )
            actual = (
                round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                round(capture.get(cv2.CAP_PROP_FPS)),
            )
            expected = (stream.width, stream.height, stream.fps)
            if actual != expected:
                raise RuntimeError(f"{stream.role} V4L2 mode is {actual}, expected {expected}")
            return _OpenCvReader(capture, cv2, role=stream.role, device=device)
        except BaseException:
            capture.release()
            raise


def _resolve_v4l2_device(
    stream: CameraConfig,
    *,
    by_path: Path = Path("/dev/v4l/by-path"),
    dev_root: Path = Path("/dev"),
    sys_video: Path = Path("/sys/class/video4linux"),
) -> Path:
    if stream.device_id is None or stream.video_index is None:
        raise ValueError(f"{stream.role} V4L2 identity is incomplete")
    if not by_path.is_dir():
        raise RuntimeError("V4L2 by-path directory is unavailable")
    suffix = f"-video-index{stream.video_index}"
    matches: list[Path] = []
    seen_resolved: set[Path] = set()
    for link in by_path.iterdir():
        if not link.name.endswith(suffix):
            continue
        resolved = link.resolve(strict=True)
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        if resolved.parent != dev_root or not resolved.name.startswith("video"):
            raise RuntimeError(
                f"{stream.role} V4L2 identity resolves outside /dev/video*: {resolved}"
            )
        serial_path = (sys_video / resolved.name / "device").resolve(strict=True).parent / "serial"
        try:
            serial = serial_path.read_text().strip()
        except FileNotFoundError:
            continue
        if serial != stream.device_id:
            continue
        if _supports_yuyv(resolved):
            matches.append(resolved)
    if len(matches) != 1:
        raise RuntimeError(
            f"{stream.role} expected one YUYV V4L2 device for serial "
            f"{stream.device_id} at index {stream.video_index}, found {len(matches)}"
        )
    return matches[0]


def _supports_yuyv(device: Path) -> bool:
    """Query formats without starting a stream; UVC interface indices can collide."""
    return supports_pixel_format(device, "YUYV")
