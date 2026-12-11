"""Multi-camera N x RGB-D synchronized streaming recorder and live benchmark.

Built on ``NativeV4L2Stream`` (kernel CLOCK_MONOTONIC timestamps, per-stream
ring buffers, and stall-recovery watchdog) with bounded async writer queues so
long multi-camera RGB-D sessions keep constant RAM usage.
"""

from __future__ import annotations

import errno
import json
import queue
import shutil
import subprocess
import threading
import time
import zlib
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .v4l2_native import (
    DiscoveredRealSenseStream,
    NativeV4L2Stream,
    V4L2Frame,
    discover_realsense_streams,
    find_min_span_match,
)

_DEFAULT_WRITER_QUEUE_DEPTH = 32
_DEPTH_CHUNK_FRAMES = 60


@dataclass(frozen=True)
class SyncBatchReport:
    """Summary of a synchronized multi-camera RGB-D benchmark or recording."""

    duration_s: float
    synced_frames: int
    effective_fps: float
    stream_count: int
    p50_skew_ms: float
    p95_skew_ms: float
    p99_skew_ms: float
    max_skew_ms: float
    writer_drops: dict[str, int]
    streams: dict[str, dict[str, Any]]
    output_dir: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 3),
            "synced_frames": self.synced_frames,
            "effective_fps": round(self.effective_fps, 2),
            "stream_count": self.stream_count,
            "p50_skew_ms": round(self.p50_skew_ms, 3),
            "p95_skew_ms": round(self.p95_skew_ms, 3),
            "p99_skew_ms": round(self.p99_skew_ms, 3),
            "max_skew_ms": round(self.max_skew_ms, 3),
            "writer_drops": self.writer_drops,
            "streams": self.streams,
            "output_dir": self.output_dir,
        }


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round((pct / 100.0) * (len(sorted_values) - 1))))
    return float(sorted_values[idx])


def _probe_nvenc_usable(ffmpeg_bin: str) -> bool:
    """Verify h264_nvenc actually initializes on this GPU without requiring lavfi."""

    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                "256x256",
                "-r",
                "30",
                "-i",
                "/dev/zero",
                "-frames:v",
                "2",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _detect_ffmpeg_encoder() -> tuple[str, list[str]] | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    if "h264_nvenc" in out and _probe_nvenc_usable(ffmpeg):
        return ffmpeg, ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ll", "-b:v", "6M"]
    if "libx264" in out:
        return ffmpeg, ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
    return ffmpeg, ["-c:v", "mpeg4", "-q:v", "4"]


def _enqueue_sentinel(
    q: queue.Queue[Any], thread: threading.Thread, *, timeout_s: float = 5.0
) -> None:
    """Send None sentinel without deadlocking if the worker thread already died."""

    deadline = time.monotonic() + timeout_s
    while thread.is_alive() and time.monotonic() < deadline:
        try:
            q.put(None, timeout=0.1)
            return
        except queue.Full:
            continue


class _BoundedRgbWriter:
    """Async bounded-queue RGB video writer (FFmpeg pipe or OpenCV VideoWriter)."""

    def __init__(
        self,
        role: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        fps: int,
        queue_depth: int = _DEFAULT_WRITER_QUEUE_DEPTH,
    ) -> None:
        self._role = role
        self._output_path = output_path
        self._width = width
        self._height = height
        self._fps = fps
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=queue_depth)
        self.dropped = 0
        self.written = 0
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"openarm-rgb-writer-{role}",
            daemon=True,
        )
        self._thread.start()

    def is_full(self) -> bool:
        return self._queue.full()

    def check_health(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"RGB writer {self._role} failed") from self._error

    def push(self, image: np.ndarray) -> bool:
        self.check_health()
        try:
            self._queue.put_nowait(image)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def close(self) -> None:
        _enqueue_sentinel(self._queue, self._thread, timeout_s=5.0)
        self._thread.join(timeout=30.0)
        if self._error is not None:
            raise RuntimeError(f"RGB writer {self._role} failed") from self._error

    def _run(self) -> None:
        encoder = _detect_ffmpeg_encoder()
        if encoder is not None:
            self._run_ffmpeg(encoder[0], encoder[1])
            return
        self._run_opencv()

    def _run_ffmpeg(self, ffmpeg_bin: str, codec_args: list[str]) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            cv2 = None
        in_pix_fmt = "yuv420p" if cv2 is not None else "rgb24"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            f"{self._width}x{self._height}",
            "-r",
            str(self._fps),
            "-i",
            "/dev/stdin",
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            str(self._output_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                if cv2 is not None:
                    payload = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420).tobytes()
                else:
                    payload = np.ascontiguousarray(frame).tobytes()
                proc.stdin.write(payload)
                self.written += 1
        except BaseException as exc:
            self._error = exc
        finally:
            with suppress(OSError):
                proc.stdin.close()
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=5)
                if self._error is None:
                    self._error = RuntimeError(f"ffmpeg timed out closing {self._role}")
            if rc != 0 and self._error is None:
                self._error = RuntimeError(f"ffmpeg exited with code {rc} for {self._role}")

    def _run_opencv(self) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            self._error = RuntimeError("RGB recording requires either ffmpeg or OpenCV")
            self._error.__cause__ = exc
            return
        writer = cv2.VideoWriter(
            str(self._output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(self._fps),
            (self._width, self._height),
        )
        if not writer.isOpened():
            self._error = RuntimeError(f"OpenCV VideoWriter failed to open {self._output_path}")
            return
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                self.written += 1
        except BaseException as exc:
            self._error = exc
        finally:
            writer.release()


class _BoundedDepthWriter:
    """Async bounded-queue lossless 16-bit Depth chunk writer (zstd or fast zlib)."""

    def __init__(
        self,
        role: str,
        output_dir: Path,
        *,
        queue_depth: int = _DEFAULT_WRITER_QUEUE_DEPTH,
        chunk_frames: int = _DEPTH_CHUNK_FRAMES,
    ) -> None:
        self._role = role
        self._output_dir = output_dir
        if self._output_dir.exists() and any(self._output_dir.iterdir()):
            raise ValueError(f"depth output directory is not empty: {self._output_dir}")
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._chunk_frames = max(1, chunk_frames)
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=queue_depth)
        self.dropped = 0
        self.written = 0
        self.chunks_written = 0
        self._error: BaseException | None = None
        try:
            import zstandard as zstd  # type: ignore[import-not-found]

            self._compressor: Any = zstd.ZstdCompressor(level=1)
            self._ext = ".z16.zst"
        except ModuleNotFoundError:
            self._compressor = None
            self._ext = ".z16.zlib"
        self._thread = threading.Thread(
            target=self._run,
            name=f"openarm-depth-writer-{role}",
            daemon=True,
        )
        self._thread.start()

    def is_full(self) -> bool:
        return self._queue.full()

    def check_health(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Depth writer {self._role} failed") from self._error

    def push(self, depth_u16: np.ndarray) -> bool:
        self.check_health()
        try:
            self._queue.put_nowait(depth_u16)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def close(self) -> None:
        _enqueue_sentinel(self._queue, self._thread, timeout_s=5.0)
        self._thread.join(timeout=30.0)
        if self._error is not None:
            raise RuntimeError(f"Depth writer {self._role} failed") from self._error

    def _flush_chunk(self, frames: list[bytes]) -> None:
        if not frames:
            return
        raw = b"".join(frames)
        if self._compressor is not None:
            compressed = self._compressor.compress(raw)
        else:
            compressed = zlib.compress(raw, level=1)
        path = self._output_dir / f"chunk_{self.chunks_written:05d}{self._ext}"
        path.write_bytes(compressed)
        self.chunks_written += 1

    def _run(self) -> None:
        buf: list[bytes] = []
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                buf.append(np.ascontiguousarray(frame, dtype="<u2").tobytes())
                self.written += 1
                if len(buf) >= self._chunk_frames:
                    self._flush_chunk(buf)
                    buf.clear()
            self._flush_chunk(buf)
        except BaseException as exc:
            self._error = exc


def run_multicam_rgbd_session(
    *,
    duration_s: float = 15.0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    include_depth: bool = True,
    max_skew_ms: float = 50.0,
    output_dir: Path | None = None,
    exposure_mode: str = "device",
    exposure_absolute: int | None = None,
    serials: Sequence[str] | None = None,
) -> SyncBatchReport:
    """Open all discovered RealSense RGB(+Depth) streams, sync via ring buffers, and record/bench."""

    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("width, height, and fps must be positive")
    if max_skew_ms < 0:
        raise ValueError("max_skew_ms must be non-negative")

    discovered = discover_realsense_streams()
    if serials:
        wanted = set(serials)
        discovered = tuple(item for item in discovered if item.serial in wanted)
    if not include_depth:
        discovered = tuple(item for item in discovered if item.kind == "rgb")
    if not discovered:
        raise RuntimeError("no Intel RealSense V4L2 streams found")

    streams: dict[str, NativeV4L2Stream] = {}
    stream_meta: dict[str, DiscoveredRealSenseStream] = {}
    writers: dict[str, _BoundedRgbWriter | _BoundedDepthWriter] = {}
    ts_file = None
    cleanup_errors: list[BaseException] = []

    def _resolve_discovered(item: DiscoveredRealSenseStream) -> Path:
        for candidate in discover_realsense_streams():
            if candidate.serial == item.serial and candidate.kind == item.kind:
                return candidate.device
        raise OSError(
            errno.ENODEV,
            f"RealSense {item.serial} ({item.kind}) is currently absent from /dev/v4l/by-path",
        )

    try:
        # Phase 1: Negotiate V4L2 format + MMAP buffers on every endpoint BEFORE STREAMON.
        # RealSense D405 shares one ISP across Depth (Z16) and RGB (YUYV) and rejects
        # VIDIOC_S_FMT on the sibling endpoint once either stream enters STREAMON.
        for item in discovered:
            role = f"{item.serial}_{item.kind}"
            stream_meta[role] = item
            streams[role] = NativeV4L2Stream(
                role=role,
                device_resolver=lambda it=item: _resolve_discovered(it),
                width=width,
                height=height,
                fps=fps,
                pixel_format=item.pixel_format,
                exposure_mode=exposure_mode if item.kind == "rgb" else "device",
                exposure_absolute=exposure_absolute if item.kind == "rgb" else None,
                auto_start=False,
            )

        # Phase 2: Issue STREAMON and launch reader threads with a tiny stagger.
        for stream in streams.values():
            stream.start()
            time.sleep(0.03)

        # Wait for every stream to fill at least 2 frames into its ring buffer so Frame 0
        # locks onto the true global minimum-skew phase instead of a startup stagger offset.
        warmup_deadline = time.monotonic() + 5.0
        for stream in streams.values():
            while len(stream.history()) < 2:
                remaining = warmup_deadline - time.monotonic()
                if remaining <= 0:
                    stream.capture(timeout_s=1.0)
                    break
                time.sleep(0.005)

        if output_dir is not None:
            output_dir = output_dir.expanduser().resolve()
            if output_dir.exists() and any(output_dir.iterdir()):
                raise ValueError(f"recording output directory is not empty: {output_dir}")
            output_dir.mkdir(parents=True, exist_ok=True)
            for role, item in stream_meta.items():
                if item.kind == "rgb":
                    writers[role] = _BoundedRgbWriter(
                        role,
                        output_dir / f"{role}.mp4",
                        width=width,
                        height=height,
                        fps=fps,
                    )
                else:
                    writers[role] = _BoundedDepthWriter(
                        role,
                        output_dir / f"{role}_depth",
                    )
            ts_file = (output_dir / "timestamps.jsonl").open("w", encoding="utf-8")

        max_skew_ns = int(max_skew_ms * 1_000_000)
        period_ns = round(1_000_000_000 / fps)
        after_seq = dict.fromkeys(streams, 0)
        skews_ms: list[float] = []
        synced_frames = 0
        batch_drops = 0

        t_start = time.monotonic()
        t_end = t_start + duration_s
        next_tick = time.monotonic_ns()
        phase_wait_started: float | None = None

        while time.monotonic() < t_end:
            candidates: dict[str, list[V4L2Frame]] = {}
            ready = True
            for role, stream in streams.items():
                frames = [f for f in stream.history() if f.source_sequence > after_seq[role]]
                if not frames:
                    ready = False
                    break
                candidates[role] = frames

            if not ready:
                time.sleep(0.002)
                continue

            match = find_min_span_match(candidates)
            if match is None:
                time.sleep(0.002)
                continue

            skew_ns, matched = match
            if skew_ns > period_ns:
                now_m = time.monotonic()
                if phase_wait_started is None:
                    phase_wait_started = now_m
                if now_m - phase_wait_started < (1.2 / fps):
                    time.sleep(0.002)
                    continue
            phase_wait_started = None

            if skew_ns > max_skew_ns:
                time.sleep(0.002)
                continue

            # Atomic backpressure: check all writers before committing the batch so
            # video/depth frame indices and timestamps.jsonl stay 100% 1:1 aligned.
            if writers:
                for writer in writers.values():
                    writer.check_health()
                if any(writer.is_full() for writer in writers.values()):
                    batch_drops += 1
                    for role, frame in matched.items():
                        after_seq[role] = frame.source_sequence
                        if writers[role].is_full():
                            writers[role].dropped += 1
                    continue

            ts_values = [frame.monotonic_ns for frame in matched.values()]
            anchor_ns = (min(ts_values) + max(ts_values)) // 2
            skew_ms = skew_ns / 1_000_000.0
            skews_ms.append(skew_ms)
            synced_frames += 1

            for role, frame in matched.items():
                after_seq[role] = frame.source_sequence
                writer = writers.get(role)
                if writer is not None:
                    writer.push(frame.image)

            if ts_file is not None:
                record = {
                    "frame_index": synced_frames - 1,
                    "anchor_monotonic_ns": anchor_ns,
                    "skew_ms": round(skew_ms, 3),
                    "streams": {
                        role: {
                            "monotonic_ns": frame.monotonic_ns,
                            "seq": frame.source_sequence,
                            "kernel_seq": frame.kernel_sequence,
                            "kernel_ts": frame.kernel_timestamp,
                        }
                        for role, frame in matched.items()
                    },
                }
                ts_file.write(json.dumps(record, separators=(",", ":")) + "\n")

            now_ns = time.monotonic_ns()
            next_tick += period_ns
            if now_ns > next_tick:
                next_tick = now_ns
            rem_ns = next_tick - now_ns
            if rem_ns > 0:
                time.sleep(rem_ns / 1_000_000_000)

        elapsed_s = max(1e-6, time.monotonic() - t_start)
        sorted_skews = sorted(skews_ms)
        stream_stats = {
            role: {
                **stream.stats().as_dict(),
                "product": stream_meta[role].product,
                "usb_port": stream_meta[role].usb_port,
            }
            for role, stream in streams.items()
        }
    finally:
        if ts_file is not None:
            with suppress(OSError):
                ts_file.close()
        for writer in writers.values():
            try:
                writer.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        for stream in streams.values():
            try:
                stream.close()
            except BaseException as exc:
                cleanup_errors.append(exc)

    if cleanup_errors:
        raise cleanup_errors[0]

    writer_drops = {role: w.dropped for role, w in writers.items()}
    if batch_drops:
        writer_drops["_dropped_batches"] = batch_drops
    report = SyncBatchReport(
        duration_s=elapsed_s,
        synced_frames=synced_frames,
        effective_fps=synced_frames / elapsed_s,
        stream_count=len(streams),
        p50_skew_ms=_percentile(sorted_skews, 50.0),
        p95_skew_ms=_percentile(sorted_skews, 95.0),
        p99_skew_ms=_percentile(sorted_skews, 99.0),
        max_skew_ms=max(sorted_skews) if sorted_skews else 0.0,
        writer_drops=writer_drops,
        streams=stream_stats,
        output_dir=str(output_dir) if output_dir is not None else None,
    )
    if output_dir is not None:
        (output_dir / "summary.json").write_text(
            json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report
