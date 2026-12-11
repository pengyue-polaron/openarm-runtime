"""Read-only MJPEG presentation for the persistent camera owner."""

from __future__ import annotations

from collections.abc import Callable
from http import HTTPStatus
from typing import Any, Protocol

from embodied_ops.runtime import (
    CameraFrame,
    PreviewErrorUpdate,
    PreviewFrameUpdate,
    PreviewUpdate,
    ThreadedCameraPreviewServer,
)

from .configuration import SystemConfig


class CameraSnapshotSource(Protocol):
    def latest(self) -> dict[str, Any]: ...


class CameraPreviewServer:
    """Serve low-rate previews without opening or advancing camera readers.

    Delegates thread lifecycle, stream freshness tracking, and HTTP/MJPEG/snapshot/healthz
    serving to ``embodied_ops.runtime.ThreadedCameraPreviewServer``.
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
        self._roles = tuple(stream.role for stream in config.cameras.streams if stream.enabled)
        self._server = ThreadedCameraPreviewServer(
            roles=self._roles,
            host=self._config.bind,
            port=self._config.port,
            fps=self._config.fps,
            max_age_s=self._config.max_age_s,
            poll_streams=self._poll_streams,
            unknown_snapshot_status=int(HTTPStatus.SERVICE_UNAVAILABLE),
            server_version="OpenArmCameraPreview/1",
            thread_name="openarm-camera-preview-encoder",
            post_health=self._attach_capture_stats,
        )

    def __enter__(self) -> CameraPreviewServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def camera_roles(self) -> tuple[str, ...]:
        return self._server.camera_roles()

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        return self._server.latest_jpeg(role)

    def start(self) -> None:
        self._server.start()

    @property
    def bound_port(self) -> int:
        return self._server.bound_port

    def close(self) -> None:
        self._server.close()

    def health(self) -> dict[str, Any]:
        return self._server.health()

    def _attach_capture_stats(self, payload: dict[str, Any]) -> dict[str, Any]:
        stats_fn = getattr(self._source, "stream_stats", None)
        stats = stats_fn() if callable(stats_fn) else {}
        if isinstance(stats, dict):
            streams = payload.get("streams")
            if isinstance(streams, dict):
                for role, entry in streams.items():
                    if role in stats and isinstance(entry, dict):
                        entry["capture"] = stats[role]
        return payload

    def _poll_streams(self, last_seqs: dict[str, int]) -> list[PreviewUpdate]:
        samples = self._source.latest()
        updates: list[PreviewUpdate] = []
        for role, sample in samples.items():
            if role not in last_seqs:
                continue
            sequence = sample.metadata.source_sequence
            if sequence == last_seqs[role]:
                continue
            try:
                jpeg = self._encoder(sample.image, self._config.jpeg_quality)
                if not isinstance(jpeg, bytes) or not jpeg:
                    raise RuntimeError("JPEG encoder returned empty bytes")
            except Exception as exc:
                updates.append(
                    PreviewErrorUpdate(
                        role=role,
                        error=f"{type(exc).__name__}: {exc}",
                        source_seq=sequence,
                    )
                )
                continue
            updates.append(
                PreviewFrameUpdate(
                    role=role,
                    source_seq=sequence,
                    source_monotonic_s=sample.metadata.monotonic_ns / 1_000_000_000.0,
                    jpeg=jpeg,
                )
            )
        return updates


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
