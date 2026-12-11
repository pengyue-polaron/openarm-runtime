"""Read-only MJPEG presentation for the persistent camera owner."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Protocol

from embodied_ops.runtime import CameraFrame, CameraPreviewHttpServer

from .configuration import SystemConfig


class CameraSnapshotSource(Protocol):
    def latest(self) -> dict[str, Any]: ...


@dataclass
class _StreamState:
    last_source_sequence: int = -1
    source_monotonic_ns: int | None = None
    jpeg: bytes | None = None
    encoded_sequence: int = -1
    encode_times: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    error: str | None = None


class CameraPreviewServer:
    """Serve low-rate previews without opening or advancing camera readers.

    Implements ``embodied_ops.runtime.CameraReader`` and delegates HTTP/MJPEG/snapshot/healthz
    serving to ``embodied_ops.runtime.CameraPreviewHttpServer``.
    """

    def __init__(
        self,
        config: SystemConfig,
        source: CameraSnapshotSource,
        *,
        encoder: Callable[[Any, int], bytes] | None = None,
    ) -> None:
        if not isinstance(config, SystemConfig):
            raise TypeError("CameraPreviewServer requires SystemConfig")
        self._config = config.camera_preview
        self._source = source
        self._encoder = encoder or _encode_rgb_jpeg
        self._streams = {
            stream.role: _StreamState() for stream in config.cameras.streams if stream.enabled
        }
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._http: CameraPreviewHttpServer | None = None
        self._encoder_thread: threading.Thread | None = None

    def __enter__(self) -> CameraPreviewServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def camera_roles(self) -> tuple[str, ...]:
        return tuple(self._streams.keys())

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        with self._lock:
            state = self._streams.get(role)
            if state is None or state.jpeg is None or state.source_monotonic_ns is None:
                return None
            return CameraFrame(
                role=role,
                jpeg_bytes=state.jpeg,
                seq=max(0, state.last_source_sequence),
                monotonic_s=state.source_monotonic_ns / 1_000_000_000.0,
            )

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._http is not None:
                raise RuntimeError("camera preview is already running")
            if self._encoder_thread is not None and self._encoder_thread.is_alive():
                raise RuntimeError("previous camera preview encoder thread is still running")
            self._stop.clear()
            http_server = CameraPreviewHttpServer(
                self,
                host=self._config.bind,
                port=self._config.port,
                max_age_s=self._config.max_age_s,
                mjpeg_fps=self._config.fps,
                unknown_snapshot_status=int(HTTPStatus.SERVICE_UNAVAILABLE),
                server_version="OpenArmCameraPreview/1",
                health_provider=self.health,
            )
            encoder_thread = threading.Thread(
                target=self._encode_loop,
                name="openarm-camera-preview-encoder",
                daemon=True,
            )
            try:
                http_server.start()
                encoder_thread.start()
            except BaseException:
                self._stop.set()
                try:
                    http_server.close(timeout_s=2.0)
                finally:
                    if encoder_thread.is_alive():
                        encoder_thread.join(timeout=2.0)
                    self._http = None
                    self._encoder_thread = encoder_thread if encoder_thread.is_alive() else None
                raise
            self._http = http_server
            self._encoder_thread = encoder_thread

    @property
    def bound_port(self) -> int:
        if self._http is None:
            raise RuntimeError("camera preview is not running")
        return self._http.bound_port

    def close(self) -> None:
        with self._lifecycle_lock:
            http_server = self._http
            encoder_thread = self._encoder_thread
            if http_server is None and (encoder_thread is None or not encoder_thread.is_alive()):
                return
            self._stop.set()
            http_err: BaseException | None = None
            try:
                if http_server is not None:
                    http_server.close(timeout_s=2.0)
            except BaseException as exc:
                http_err = exc
            finally:
                if encoder_thread is not None and encoder_thread.ident is not None:
                    encoder_thread.join(timeout=2.0)
                enc_alive = encoder_thread is not None and encoder_thread.is_alive()
                if http_err is None:
                    self._http = None
                if not enc_alive:
                    self._encoder_thread = None
            if http_err is not None:
                raise http_err
            if enc_alive and encoder_thread is not None:
                raise RuntimeError(f"camera preview threads did not stop: {[encoder_thread.name]}")

    def health(self) -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        now = time.monotonic()
        stats_fn = getattr(self._source, "stream_stats", None)
        capture_stats = stats_fn() if callable(stats_fn) else {}
        with self._lock:
            streams = {
                role: {
                    **_stream_health(
                        state,
                        now_ns=now_ns,
                        now=now,
                        max_age_s=self._config.max_age_s,
                    ),
                    **(
                        {"capture": capture_stats[role]}
                        if isinstance(capture_stats, dict) and role in capture_stats
                        else {}
                    ),
                }
                for role, state in self._streams.items()
            }
        return {
            "ok": all(
                stream["ready"] and stream["fresh"] and stream["error"] is None
                for stream in streams.values()
            ),
            "streams": streams,
        }

    def _encode_loop(self) -> None:
        interval_s = 1.0 / self._config.fps
        while not self._stop.is_set():
            started = time.monotonic()
            updated = False
            try:
                samples = self._source.latest()
                for role, sample in samples.items():
                    state = self._streams.get(role)
                    if state is None:
                        continue
                    sequence = sample.metadata.source_sequence
                    if sequence == state.last_source_sequence:
                        continue
                    jpeg = self._encoder(sample.image, self._config.jpeg_quality)
                    if not isinstance(jpeg, bytes) or not jpeg:
                        raise RuntimeError("JPEG encoder returned empty bytes")
                    now = time.monotonic()
                    with self._lock:
                        state.last_source_sequence = sequence
                        state.source_monotonic_ns = sample.metadata.monotonic_ns
                        state.jpeg = jpeg
                        state.encoded_sequence += 1
                        state.encode_times.append(now)
                        state.error = None
                    updated = True
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    for state in self._streams.values():
                        state.error = message
                updated = True
            if updated and self._http is not None:
                self._http.notify_frame()
            self._stop.wait(max(0.001, interval_s - (time.monotonic() - started)))


def _stream_health(
    state: _StreamState,
    *,
    now_ns: int,
    now: float,
    max_age_s: float,
) -> dict[str, Any]:
    age_s = (
        None
        if state.source_monotonic_ns is None
        else max(0.0, (now_ns - state.source_monotonic_ns) / 1_000_000_000)
    )
    times = tuple(state.encode_times)
    preview_fps = 0.0
    if len(times) >= 2 and times[-1] > times[0]:
        preview_fps = (len(times) - 1) / (times[-1] - times[0])
    return {
        "ready": state.jpeg is not None,
        "fresh": age_s is not None and age_s <= max_age_s,
        "preview_fps": round(preview_fps, 2),
        "age_s": None if age_s is None else round(age_s, 3),
        "error": state.error,
    }


def _encode_rgb_jpeg(image: Any, quality: int) -> bytes:
    try:
        import cv2
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("camera preview requires 'openarm-runtime[camera]'") from exc
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("OpenCV JPEG encoder returned failure")
    return encoded.tobytes()
