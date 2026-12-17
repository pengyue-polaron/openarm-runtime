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
    write_dataset_provenance,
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
    if isinstance(recorded_roles, list) and tuple(recorded_roles) != tuple(
        config.record_camera_roles
    ):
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
    if manifest.get("recording_mode") == "long_take":
        raise ValueError("Use scripts/slice_recording.py to export selected long-take segments")

    bag_id = str(manifest["bag_id"])
    experiment = str(manifest["experiment"])
    task = normalize_task(str(manifest["task"]))
    data_root = config.dataset_root.parent
    identity = identity_from_config(config, experiment)
    provenance = provenance_from_config(config)
    factory = backend_factory or LeRobotBackendFactory(config.image_writer_threads)

    with (
        collection_export_lock(data_root, wait_s=0.0),
        lock_recording(data_root, bag_id, exclusive=False),
    ):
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
    "export_selected_segments",
]


SEGMENT_CONTRACT = "openarm_segment_v1"
SEGMENT_LOG = "meta/exported_segments.jsonl"


def _verify_videos(root, config, expected):
    import av
    import pyarrow.dataset as ds

    info = json.loads((root / "meta/info.json").read_text())
    rows = ds.dataset(root / "meta/episodes", format="parquet").to_table().to_pylist()
    counts = {}
    for role in config.record_camera_roles:
        key = "observation.images." + role
        prefix = f"videos/{key}/"
        files = {}
        for row in sorted(rows, key=lambda r: r["episode_index"]):
            path = root / info["video_path"].format(
                video_key=key,
                chunk_index=row[prefix + "chunk_index"],
                file_index=row[prefix + "file_index"],
            )
            start = files.get(path, 0)
            end = start + row["length"]
            if any(
                abs(row[prefix + field] * config.fps - i) > 0.05
                for field, i in (("from_timestamp", start), ("to_timestamp", end))
            ):
                raise ValueError(f"Video boundaries disagree with samples: {role}")
            files[path] = end
        total = 0
        for path, length in files.items():
            n = 0
            with av.open(str(path)) as video:
                for frame in video.decode(video=0):
                    if (
                        frame.time is None
                        or abs(frame.time * config.fps - n) > 0.05
                        or [frame.height, frame.width, 3] != info["features"][key]["shape"]
                    ):
                        raise ValueError(f"Bad video frame {role} {n}")
                    n += 1
            if n != length:
                raise ValueError(f"{role} decoded {n}, expected {length}")
            total += n
        if total != expected:
            raise ValueError(f"Incomplete {role} video")
        counts[role] = total
    return counts


def _append_batch(take, config, destination, prompt, items, progress, gaps):
    from dataclasses import replace
    from hashlib import sha256

    from embodied_ops.artifacts import OutputDirectoryTransaction
    from embodied_ops.datasets import copy_dataset_snapshot

    from .dataset import _lerobot_dataset_type, inspect_direct_dataset
    from .raw_index import iter_rows

    identity = identity_from_config(config, destination)
    root = identity.target_root
    provenance = provenance_from_config(config)
    previous = inspect_direct_dataset(
        identity, expected_task=prompt, expected_provenance=provenance
    )
    ledger = root / SEGMENT_LOG
    entries = (
        [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    )
    known = {e["export_id"] for e in entries}
    pending = []
    for item in items:
        a, b = item["start_frame"], item["end_frame"]
        key = json.dumps(
            [take.name, a, b, prompt, SEGMENT_CONTRACT, identity.repo_id], ensure_ascii=False
        )
        uid = sha256(key.encode()).hexdigest()
        if uid in known:
            continue
        if any(
            e["bag_id"] == take.name
            and (e["id"] == item["id"] or max(a, e["start_frame"]) < min(b, e["end_frame"]))
            for e in entries
        ):
            raise ValueError("Overlaps an exported segment. Use a new dataset revision.")
        pending.append(
            {
                **item,
                "export_id": uid,
                "bag_id": take.name,
                "contract": SEGMENT_CONTRACT,
                "episode_index": previous.total_episodes + len(pending),
                "discontinuities": [i for i in gaps if a < i < b],
            }
        )
    result = {
        "path": str(root),
        "exported": len(pending),
        "skipped": len(items) - len(pending),
        "frames": sum(i["end_frame"] - i["start_frame"] for i in pending),
    }
    if not pending:
        return result
    dataset_type = _lerobot_dataset_type()
    from lerobot.configs import RGBEncoderConfig

    with OutputDirectoryTransaction(
        root, overwrite=bool(previous.total_episodes), precreate_staging=False
    ) as tx:
        stage = tx.path
        args = {
            "repo_id": identity.repo_id,
            "root": stage,
            "image_writer_threads": min(6, config.image_writer_threads),
            "rgb_encoder": RGBEncoderConfig(vcodec="h264", preset="veryfast", crf=17, g=15),
            "encoder_threads": 2,
        }
        if previous.total_episodes:
            copy_dataset_snapshot(root, stage)
            dataset = dataset_type.resume(**args)
        else:
            dataset = dataset_type.create(
                **args,
                robot_type="openarm",
                fps=config.fps,
                features=identity.contract.features(),
                use_videos=True,
            )
        try:
            for j, item in enumerate(pending, 1):
                a, b = item["start_frame"], item["end_frame"]
                progress(f"Encoding {destination} · {j}/{len(pending)} · [{a}, {b})")
                for i, sample in enumerate(iter_raw_samples(take, a, b), 1):
                    dataset.add_frame(sample.lerobot_frame(task=prompt))
                    if i % 16 == 0:
                        # LeRobot 0.6 has an unbounded PNG queue. Cap RGB backlog at ~103 MB.
                        dataset.writer.image_writer.wait_until_done()
                dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.finalize()
        # Publish canonical OpenArm provenance in the same transaction as the deduplication log.
        write_dataset_provenance(
            stage,
            json.loads((stage / "meta/info.json").read_text()),
            identity=identity,
            task=prompt,
            provenance=provenance,
        )
        with (
            (stage / SEGMENT_LOG).open("a") as log,
            (stage / "meta/source_timing.jsonl").open("a") as timing,
        ):
            for item in pending:
                log.write(json.dumps(item) + "\n")
                for i, row in enumerate(iter_rows(take, item["start_frame"], item["end_frame"])):
                    timing.write(
                        json.dumps(
                            {
                                "episode_index": item["episode_index"],
                                "frame_index": i,
                                "t_ns": row["t_ns"],
                                "timing": row.get("timing"),
                            }
                        )
                        + "\n"
                    )
        state = inspect_direct_dataset(
            replace(identity, target_root=stage),
            expected_task=prompt,
            expected_provenance=provenance,
        )
        if (
            state.total_episodes != previous.total_episodes + len(pending)
            or state.total_frames != previous.total_frames + result["frames"]
        ):
            raise ValueError("LeRobot episode/frame count mismatch")
        progress(f"Verifying {state.total_frames} frames per camera")
        result["verified"] = _verify_videos(stage, config, state.total_frames)
        tx.commit()
    return result


def export_selected_segments(
    recording_dir,
    segments,
    *,
    config,
    destination=None,
    allow_gaps=False,
    progress=lambda msg: None,
):
    """Publish one transaction per prompt. Always keep the original source recording."""
    from hashlib import sha256

    from .segmenter import manifest, signals, validate_segments

    take = Path(recording_dir).resolve(strict=True)
    data_root = config.dataset_root.parent
    with collection_export_lock(data_root, wait_s=0), lock_recording(data_root, take.name):
        m = manifest(take)
        if (
            m["capture_contract"] != RAW_CAPTURE_CONTRACT
            or m["experiment"] != take.parent.name
            or (m["status"], m["disposition"])
            not in (("finalized", "save"), ("recovered", "review"))
        ):
            raise ValueError("Expected a saved or recovered take")
        _validate_manifest_against_config(m, config)
        selected = validate_segments(segments, m["sampled_frames"])
        if not selected:
            raise ValueError("No selected segments")
        gaps = signals(take)["gaps"]
        groups = {}
        for item in selected:
            if not item["reviewed"] or item["label"] != "success":
                raise ValueError("Review and label every selected segment as success")
            if not allow_gaps and any(item["start_frame"] < i < item["end_frame"] for i in gaps):
                raise ValueError("Segment crosses a discontinuity")
            groups.setdefault(item["task_prompt"], []).append(item)
        results = []
        for prompt, items in groups.items():
            target = destination or m["experiment"]
            if prompt != m["task"]:
                target += "-" + sha256(prompt.encode()).hexdigest()[:12]
            results.append(_append_batch(take, config, target, prompt, items, progress, gaps))
        return {
            "exported": sum(r["exported"] for r in results),
            "skipped": sum(r["skipped"] for r in results),
            "datasets": results,
        }
