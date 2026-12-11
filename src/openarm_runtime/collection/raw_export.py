"""Offline, reproducible raw-recording-to-LeRobot v3 exporter for OpenArm."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from embodied_ops import LeadingStillnessTrimmer
from embodied_ops.export_queue import (
    MANIFEST_NAME,
    collection_export_lock,
    lock_recording,
)

from .configuration import CollectionConfig
from .dataset import (
    EXPORTED_RECORDINGS_PATH,
    DatasetBackendFactory,
    DirectLeRobotEpisode,
    LeRobotBackendFactory,
    identity_from_config,
    provenance_from_config,
)
from .raw_recording import RAW_CAPTURE_CONTRACT, iter_raw_samples
from .schema import ValidatedSample, normalize_task


@dataclass(frozen=True)
class RawExportResult:
    sampled_frames: int
    stored_frames: int
    trimmed_frames: int
    root: Path | None


def _committed_recording_entry(dataset_root: Path, bag_id: str) -> dict | None:
    rec_path = dataset_root / EXPORTED_RECORDINGS_PATH
    if not rec_path.is_file():
        return None
    for line in rec_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("bag_id") == bag_id:
            return entry
    return None


def _validate_manifest_against_config(manifest: dict, config: CollectionConfig) -> None:
    recorded_fps = manifest.get("fps")
    if isinstance(recorded_fps, int) and recorded_fps != config.fps:
        raise ValueError(
            f"collection FPS changed since recording ({recorded_fps} != {config.fps}); "
            "restore matching profile before exporting"
        )
    recorded_roles = manifest.get("camera_roles")
    if isinstance(recorded_roles, list) and tuple(recorded_roles) != tuple(config.record_camera_roles):
        raise ValueError(
            f"camera roles changed since recording ({recorded_roles} != {list(config.record_camera_roles)}); "
            "restore matching profile before exporting"
        )
    recorded_col_sha = manifest.get("collection_config_sha256")
    if isinstance(recorded_col_sha, str) and recorded_col_sha != config.config_sha256:
        raise ValueError(
            "collection config changed since recording; restore matching profile before exporting"
        )
    recorded_sys_sha = manifest.get("system_config_sha256")
    if isinstance(recorded_sys_sha, str) and recorded_sys_sha != config.system_config_sha256:
        raise ValueError(
            "system config changed since recording; restore matching profile before exporting"
        )


def export_raw_recording(
    recording_dir: Path,
    *,
    config: CollectionConfig,
    backend_factory: DatasetBackendFactory | None = None,
) -> RawExportResult:
    """Convert one finalized OpenArm raw take into a canonical LeRobot v3 episode."""
    recording_dir = Path(recording_dir).resolve(strict=True)
    manifest = json.loads((recording_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("capture_contract") != RAW_CAPTURE_CONTRACT
        or manifest.get("bag_id") != recording_dir.name
        or manifest.get("experiment") != recording_dir.parent.name
        or manifest.get("status") != "finalized"
        or manifest.get("disposition") != "save"
    ):
        raise ValueError(f"not a finalized saved OpenArm raw recording: {recording_dir}")

    _validate_manifest_against_config(manifest, config)

    bag_id = str(manifest["bag_id"])
    experiment = str(manifest["experiment"])
    task = normalize_task(str(manifest["task"]))
    data_root = config.dataset_root.parent
    identity = identity_from_config(config, experiment)
    provenance = provenance_from_config(config)
    factory = backend_factory or LeRobotBackendFactory(config.image_writer_threads)

    with collection_export_lock(data_root, wait_s=0.0):
        with lock_recording(data_root, bag_id, exclusive=False):
            committed = _committed_recording_entry(identity.target_root, bag_id)
            if committed is not None:
                # Reconcile an interrupted job that already committed atomically before writing result.json.
                sampled = int(manifest.get("sampled_frames") or 0)
                stored = int(committed.get("stored_frames") or sampled or 1)
                return RawExportResult(
                    sampled_frames=sampled,
                    stored_frames=stored,
                    trimmed_frames=max(0, sampled - stored),
                    root=identity.target_root,
                )

            trimmer = LeadingStillnessTrimmer[ValidatedSample](config.leading_stillness)
            sampled = 0
            stored = 0

            sink = DirectLeRobotEpisode(
                identity=identity,
                task=task,
                provenance=provenance,
                backend_factory=factory,
            )
            with sink:
                for sample in iter_raw_samples(recording_dir):
                    sampled += 1
                    for ready in trimmer.push(sample, sample.action):
                        sink.add_frame(ready.lerobot_frame(task=task))
                        stored += 1
                if stored == 0:
                    sink.discard()
                    return RawExportResult(
                        sampled_frames=sampled,
                        stored_frames=0,
                        trimmed_frames=trimmer.result.trimmed_frames,
                        root=None,
                    )
                health = manifest.get("episode_health")
                if isinstance(health, dict):
                    sink.set_episode_health(
                        {
                            **health,
                            "sampled_frames": sampled,
                            "stored_frames": stored,
                            "source_recording_id": bag_id,
                        }
                    )
                sink.set_source_recording_id(bag_id)
                committed_root = sink.commit()

            return RawExportResult(
                sampled_frames=sampled,
                stored_frames=stored,
                trimmed_frames=trimmer.result.trimmed_frames,
                root=committed_root,
            )


__all__ = [
    "RawExportResult",
    "export_raw_recording",
]
