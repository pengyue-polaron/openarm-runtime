"""Fast, non-blocking raw episode recorder for OpenArm two-stage collection.

Live teleoperation appends validated sensor samples and high-quality JPEG camera
frames into a compact 3-file recording directory:

    <data_root>/recordings/<experiment>/<bag_id>/
        episode.json    # canonical manifest matching embodied_ops.export_queue
        samples.jsonl   # per-frame joint/action/FT/scale + frame offsets
        frames.bin      # sequential JPEG frame blobs (zero inode explosion)

Operator ``Save`` flushes and atomically finalizes ``episode.json`` in <20 ms so
the operator can immediately begin the next episode while ``IdleExportWorker``
converts queued recordings to canonical LeRobot v3.0 offline.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from embodied_ops import atomic_write_json, validate_experiment_name
from embodied_ops.export_queue import MANIFEST_NAME, recordings_root, sync_path

from .configuration import CollectionConfig
from .schema import ValidatedSample, normalize_task

RAW_CAPTURE_CONTRACT = "openarm_raw_recording_v1"
SAMPLES_FILENAME = "samples.jsonl"
FRAMES_FILENAME = "frames.bin"
DEFAULT_JPEG_QUALITY = 95


def _encode_rgb_jpeg(image: Any, quality: int = DEFAULT_JPEG_QUALITY) -> tuple[bytes, int, int]:
    import numpy as np

    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB HxWx3 image, got shape {arr.shape}")
    try:
        import cv2
    except ModuleNotFoundError:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
        return buf.getvalue(), *arr.shape[:2]

    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed for RGB frame")
    return encoded.tobytes(), *arr.shape[:2]


def _decode_rgb_jpeg(payload: bytes) -> Any:
    try:
        import cv2
        import numpy as np

        buf = np.frombuffer(payload, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("cv2.imdecode failed for raw frame")
        return bgr[..., ::-1].copy()
    except ModuleNotFoundError:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(payload)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)


class RawEpisodeRecorder:
    """Write one OpenArm episode to an immutable raw take for background export."""

    def __init__(
        self,
        *,
        config: CollectionConfig,
        experiment: str,
        task: str,
        bag_id: str | None = None,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        preserve_on_error: bool = False,
        automatic_export: bool = True,
    ) -> None:
        self.config = config
        self.experiment = validate_experiment_name(experiment)
        self.task = normalize_task(task)
        self.bag_id = bag_id or uuid4().hex
        self.jpeg_quality = int(jpeg_quality)
        self._preserve_on_error = preserve_on_error
        self._automatic_export = automatic_export
        self.data_root = config.dataset_root.parent
        self.recording_dir = recordings_root(self.data_root) / self.experiment / self.bag_id
        self._samples_fp: Any = None
        self._frames_fp: Any = None
        self._frames_offset = 0
        self._sampled_frames = 0
        self._start_ns = 0
        self._episode_health: dict[str, Any] | None = None
        self._committed = False
        self._discarded = False

    def __enter__(self) -> RawEpisodeRecorder:
        self.recording_dir.mkdir(parents=True, exist_ok=False)
        self._start_ns = time.time_ns()
        self._write_manifest(status="recording", disposition="pending", end_ns=None)
        self._samples_fp = (self.recording_dir / SAMPLES_FILENAME).open(
            "w", encoding="utf-8", buffering=65536
        )
        self._frames_fp = (self.recording_dir / FRAMES_FILENAME).open("wb", buffering=262144)
        return self

    def add_sample(
        self,
        sample: ValidatedSample,
        *,
        monotonic_ns: int | None = None,
        timing: Mapping[str, Any] | None = None,
    ) -> None:
        if self._samples_fp is None or self._frames_fp is None:
            raise RuntimeError("raw episode recorder has not started")
        image_index: dict[str, list[int]] = {}
        for key, img in sample.images.items():
            blob, h, w = _encode_rgb_jpeg(img, quality=self.jpeg_quality)
            offset = self._frames_offset
            length = len(blob)
            self._frames_fp.write(blob)
            self._frames_offset += length
            image_index[key] = [offset, length, h, w]

        row: dict[str, Any] = {
            "t_ns": monotonic_ns if monotonic_ns is not None else time.monotonic_ns(),
            "state": list(sample.state),
            "action": list(sample.action),
            "images": image_index,
        }
        if timing is not None:
            row["timing"] = timing
        if sample.ft_wrench is not None and sample.ft_time_delta_s is not None:
            row["ft_wrench"] = list(sample.ft_wrench)
            row["ft_time_delta_s"] = float(sample.ft_time_delta_s)
        if (
            sample.scale_weight_g is not None
            and sample.scale_time_delta_s is not None
            and sample.scale_stable is not None
            and sample.scale_tared is not None
            and sample.scale_net is not None
        ):
            row["scale_weight_g"] = float(sample.scale_weight_g)
            row["scale_time_delta_s"] = float(sample.scale_time_delta_s)
            row["scale_stable"] = bool(sample.scale_stable)
            row["scale_tared"] = bool(sample.scale_tared)
            row["scale_net"] = bool(sample.scale_net)

        self._samples_fp.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self._sampled_frames += 1

    def set_episode_health(self, health: Mapping[str, Any]) -> None:
        self._episode_health = json.loads(json.dumps(dict(health), allow_nan=False))

    def _close_streams(self, *, fsync: bool) -> None:
        for fp in (self._samples_fp, self._frames_fp):
            if fp is not None:
                fp.flush()
                if fsync:
                    os.fsync(fp.fileno())
                fp.close()
        self._samples_fp = None
        self._frames_fp = None

    def _write_manifest(
        self,
        *,
        status: str,
        disposition: str,
        end_ns: int | None,
    ) -> None:
        try:
            config_rel = str(
                self.config.path.resolve().relative_to(self.config.repo_root.resolve())
            )
        except ValueError:
            config_rel = str(self.config.path)
        payload: dict[str, Any] = {
            "bag_id": self.bag_id,
            "capture_contract": RAW_CAPTURE_CONTRACT,
            "experiment": self.experiment,
            "task": self.task,
            "status": status,
            "disposition": disposition,
            "automatic_export": self._automatic_export
            and status == "finalized"
            and disposition == "save",
            "start_ns": self._start_ns,
            "end_ns": end_ns,
            "sampled_frames": self._sampled_frames,
            "config_path": config_rel,
            "collection_config_sha256": self.config.config_sha256,
            "system_config_sha256": self.config.system_config_sha256,
            "camera_roles": list(self.config.record_camera_roles),
            "fps": int(self.config.fps),
        }
        if self._episode_health is not None:
            payload["episode_health"] = self._episode_health
        manifest_path = self.recording_dir / MANIFEST_NAME
        atomic_write_json(manifest_path, payload)
        sync_path(manifest_path)
        sync_path(self.recording_dir)

    def commit(self) -> Path:
        if self._committed:
            raise RuntimeError("raw episode was already committed")
        if self._discarded:
            raise RuntimeError("cannot commit a discarded raw episode")
        if self._sampled_frames <= 0:
            raise ValueError("an episode must contain at least one frame")
        self._close_streams(fsync=True)
        end_ns = max(time.time_ns(), self._start_ns + 1)
        self._write_manifest(status="finalized", disposition="save", end_ns=end_ns)
        self._committed = True
        return self.recording_dir

    def discard(self) -> None:
        if self._committed or self._discarded:
            return
        self._close_streams(fsync=False)
        self._discarded = True
        shutil.rmtree(self.recording_dir, ignore_errors=True)

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._committed or self._discarded:
            return
        if exc_type is not None and self._preserve_on_error and self._sampled_frames:
            # Retain validated frames for inspection without queuing a partial episode.
            self._close_streams(fsync=True)
            self._write_manifest(status="incomplete", disposition="review", end_ns=time.time_ns())
            if exc is not None:
                exc.add_note(f"Incomplete raw recording retained at {self.recording_dir}")
            return
        self.discard()


def iter_raw_samples(recording_dir: Path) -> Iterator[ValidatedSample]:
    """Stream ``ValidatedSample`` objects from a finalized raw recording directory."""
    samples_path = Path(recording_dir) / SAMPLES_FILENAME
    frames_path = Path(recording_dir) / FRAMES_FILENAME
    with (
        samples_path.open("r", encoding="utf-8") as samples_fp,
        frames_path.open("rb") as frames_fp,
    ):
        for line in samples_fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            images: dict[str, Any] = {}
            for key, span in row["images"].items():
                offset, length, _h, _w = span
                frames_fp.seek(int(offset))
                blob = frames_fp.read(int(length))
                if len(blob) != int(length):
                    raise ValueError(f"truncated raw frame blob in {frames_path} at {offset}")
                images[key] = _decode_rgb_jpeg(blob)
            yield ValidatedSample(
                state=tuple(float(v) for v in row["state"]),
                action=tuple(float(v) for v in row["action"]),
                images=images,
                ft_wrench=tuple(float(v) for v in row["ft_wrench"]) if "ft_wrench" in row else None,
                ft_time_delta_s=float(row["ft_time_delta_s"]) if "ft_time_delta_s" in row else None,
                scale_weight_g=float(row["scale_weight_g"]) if "scale_weight_g" in row else None,
                scale_time_delta_s=float(row["scale_time_delta_s"])
                if "scale_time_delta_s" in row
                else None,
                scale_stable=bool(row["scale_stable"]) if "scale_stable" in row else None,
                scale_tared=bool(row["scale_tared"]) if "scale_tared" in row else None,
                scale_net=bool(row["scale_net"]) if "scale_net" in row else None,
            )


__all__ = [
    "DEFAULT_JPEG_QUALITY",
    "FRAMES_FILENAME",
    "RAW_CAPTURE_CONTRACT",
    "SAMPLES_FILENAME",
    "RawEpisodeRecorder",
    "iter_raw_samples",
]
