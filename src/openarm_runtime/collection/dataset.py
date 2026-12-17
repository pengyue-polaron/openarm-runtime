"""Atomic, directly recorded LeRobot v3 episode transactions for OpenArm."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from embodied_ops import atomic_write_text
from embodied_ops.datasets import (
    AtomicLeRobotEpisode,
    validate_no_transaction_leftovers,
)
from embodied_ops.datasets import (
    EpisodeDatasetBackend as DatasetBackend,
)
from embodied_ops.datasets import (
    non_negative_json_int as _non_negative_int,
)
from embodied_ops.datasets import (
    read_json_object as read_json,
)
from embodied_ops.datasets import (
    validate_real_dataset_tree as _validate_real_dataset_tree,
)

from .dependencies import collection_dependency_error, require_collection_python
from .schema import DATASET_SCHEMA, DatasetContract, canonical_dataset_contract, normalize_task

PROVENANCE_PATH = Path("meta/openarm.json")
SYNC_HEALTH_PATH = Path("meta/sync_health.jsonl")
EXPORTED_RECORDINGS_PATH = Path("meta/exported_recordings.jsonl")
LEROBOT_VERSION = "v3.0"
GENERATED_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_RESERVED_PROVENANCE_FIELDS = {
    "dataset_schema",
    "repo_id",
    "experiment",
    "task",
    "total_episodes",
    "total_frames",
}
_REPRODUCIBILITY_FIELDS = {
    "collection_schema_version",
    "collection_config_sha256",
    "system_config_sha256",
    "robot_id",
    "topology_id",
    "position_unit",
    "fps",
    "image_storage",
    "feature_names",
    "camera_roles",
    "teleoperation_provider",
    "teleoperation_state_protocol_version",
}


class DatasetBackendFactory(Protocol):
    def create(self, identity: DirectDatasetIdentity, root: Path) -> DatasetBackend: ...

    def resume(self, identity: DirectDatasetIdentity, root: Path) -> DatasetBackend: ...


@dataclass(frozen=True)
class DirectDatasetIdentity:
    target_root: Path
    repo_id: str
    fps: int
    contract: DatasetContract
    experiment: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_root", self.target_root.expanduser().absolute())
        if _REPO_ID.fullmatch(self.repo_id) is None:
            raise ValueError("repo_id must be a portable namespaced identifier")
        if isinstance(self.fps, bool) or not isinstance(self.fps, int) or self.fps <= 0:
            raise ValueError("dataset fps must be a positive integer")
        from embodied_ops import validate_experiment_name

        validate_experiment_name(self.experiment)


@dataclass(frozen=True)
class DirectDatasetState:
    total_episodes: int
    total_frames: int
    task: str | None


@dataclass(frozen=True)
class LeRobotBackendFactory:
    """Resolve the optional LeRobot boundary and create dataset backends."""

    image_writer_threads: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.image_writer_threads, bool)
            or not isinstance(self.image_writer_threads, int)
            or self.image_writer_threads <= 0
        ):
            raise ValueError("image_writer_threads must be a positive integer")

    def verify_dependency(self) -> None:
        _lerobot_dataset_type()

    def create(self, identity: DirectDatasetIdentity, root: Path) -> DatasetBackend:
        dataset_type = _lerobot_dataset_type()
        return dataset_type.create(
            repo_id=identity.repo_id,
            root=root,
            fps=identity.fps,
            robot_type="openarm",
            features=identity.contract.features(),
            use_videos=True,
            image_writer_threads=self.image_writer_threads,
        )

    def resume(self, identity: DirectDatasetIdentity, root: Path) -> DatasetBackend:
        dataset_type = _lerobot_dataset_type()
        return dataset_type.resume(
            repo_id=identity.repo_id,
            root=root,
            image_writer_threads=self.image_writer_threads,
        )


def _lerobot_dataset_type() -> type:
    os.environ["SVT_LOG_FILE"] = os.devnull
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
    require_collection_python()
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise collection_dependency_error() from exc
    return LeRobotDataset


def write_dataset_provenance(
    staging: Path,
    info: dict[str, Any],
    *,
    identity: DirectDatasetIdentity,
    task: str,
    provenance: Mapping[str, Any],
) -> int:
    """Publish the same dataset identity for single episodes and segment batches."""
    total_episodes = _non_negative_int(info, "total_episodes")
    total_frames = _non_negative_int(info, "total_frames")
    payload = {
        **provenance,
        "dataset_schema": DATASET_SCHEMA,
        "repo_id": identity.repo_id,
        "experiment": identity.experiment,
        "task": task,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
    }
    atomic_write_text(
        staging / PROVENANCE_PATH,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )
    return total_episodes


class DirectLeRobotEpisode:
    """Append one episode through a hidden sibling snapshot and atomic rename."""

    def __init__(
        self,
        *,
        identity: DirectDatasetIdentity,
        task: str,
        provenance: Mapping[str, Any],
        backend_factory: DatasetBackendFactory,
        inspector: Callable[..., DirectDatasetState] | None = None,
    ) -> None:
        self.identity = identity
        self.task = normalize_task(task)
        if not isinstance(provenance, Mapping) or not all(
            isinstance(key, str) for key in provenance
        ):
            raise ValueError("collection provenance must be a text-keyed mapping")
        reserved = _RESERVED_PROVENANCE_FIELDS & set(provenance)
        if reserved:
            raise ValueError(f"collection provenance contains reserved fields: {sorted(reserved)}")
        missing = _REPRODUCIBILITY_FIELDS - set(provenance)
        if missing:
            raise ValueError(f"collection provenance is missing fields: {sorted(missing)}")
        try:
            snapshot = json.loads(json.dumps(dict(provenance), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("collection provenance must contain finite JSON values") from exc
        self.provenance = snapshot
        self._factory = backend_factory
        self._inspector = inspector or inspect_direct_dataset
        self._episode_health: dict[str, Any] | None = None
        self._source_recording_id: str | None = None
        self._tx = AtomicLeRobotEpisode(
            target_root=self.identity.target_root,
            prepare_existing=self._prepare_existing,
            create_backend=lambda staging: self._factory.create(self.identity, staging),
            resume_backend=lambda staging: self._factory.resume(self.identity, staging),
            on_before_commit=self._write_metadata,
            validate_staged=lambda staging: self._inspector(
                replace(self.identity, target_root=staging),
                expected_task=self.task,
                expected_provenance=self.provenance,
            ),
            parallel_encoding=len(self.identity.contract.cameras) > 1,
        )

    def _prepare_existing(self) -> int:
        state = self._inspector(
            self.identity,
            expected_task=self.task,
            expected_provenance=self.provenance,
        )
        if state.total_episodes > 0:
            prov_path = self.identity.target_root / PROVENANCE_PATH
            if not prov_path.is_file():
                legacy_prov = self.identity.target_root / "meta/vlai_l1.json"
                if legacy_prov.is_file():
                    prov_path = legacy_prov
            previous = read_json(prov_path)
            changed = sorted(
                key for key, value in self.provenance.items() if previous.get(key) != value
            )
            if changed:
                raise ValueError(
                    "collection provenance changed; use a new experiment "
                    f"identity (fields={changed})"
                )
        return state.total_episodes

    def _write_metadata(self, staging: Path, info: dict[str, Any]) -> None:
        total_episodes = write_dataset_provenance(
            staging, info, identity=self.identity, task=self.task, provenance=self.provenance
        )
        if self._episode_health is not None:
            health_path = staging / SYNC_HEALTH_PATH
            health_entry = {
                **self._episode_health,
                "episode_index": total_episodes - 1,
            }
            existing_lines = (
                health_path.read_text(encoding="utf-8") if health_path.is_file() else ""
            )
            atomic_write_text(
                health_path,
                existing_lines + json.dumps(health_entry, sort_keys=True) + "\n",
            )
        if self._source_recording_id is not None:
            rec_path = staging / EXPORTED_RECORDINGS_PATH
            rec_entry = {
                "bag_id": self._source_recording_id,
                "episode_index": total_episodes - 1,
            }
            existing_recs = rec_path.read_text(encoding="utf-8") if rec_path.is_file() else ""
            atomic_write_text(
                rec_path,
                existing_recs + json.dumps(rec_entry, sort_keys=True) + "\n",
            )

    def __enter__(self) -> DirectLeRobotEpisode:
        self._tx.__enter__()
        return self

    def add_frame(self, frame: dict[str, Any]) -> None:
        self._tx.add_frame(frame)

    def set_episode_health(self, health: Mapping[str, Any]) -> None:
        """Attach per-episode sync/capture telemetry persisted on commit."""

        self._episode_health = json.loads(json.dumps(dict(health), allow_nan=False))

    def set_source_recording_id(self, recording_id: str) -> None:
        """Record the immutable raw recording ID atomically inside the dataset commit."""

        if not isinstance(recording_id, str) or not recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        self._source_recording_id = recording_id.strip()

    def commit(self) -> Path:
        return self._tx.commit()

    def discard(self) -> None:
        self._tx.discard()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._tx.__exit__(exc_type, exc, traceback)


def inspect_direct_dataset(
    identity: DirectDatasetIdentity,
    *,
    expected_task: str | None = None,
    expected_provenance: Mapping[str, Any] | None = None,
) -> DirectDatasetState:
    """Validate canonical metadata and all referenced LeRobot payloads."""

    validate_no_transaction_leftovers(identity.target_root)
    if not identity.target_root.exists():
        return DirectDatasetState(0, 0, None)
    if not identity.target_root.is_dir() or identity.target_root.is_symlink():
        raise ValueError(f"dataset target is not a real directory: {identity.target_root}")
    _validate_real_dataset_tree(identity.target_root)
    info = read_json(identity.target_root / "meta/info.json")
    prov_path = identity.target_root / PROVENANCE_PATH
    if not prov_path.is_file():
        legacy_prov = identity.target_root / "meta/vlai_l1.json"
        if legacy_prov.is_file():
            prov_path = legacy_prov
    provenance = read_json(prov_path)
    if info.get("codebase_version") != LEROBOT_VERSION:
        raise ValueError("canonical dataset must use LeRobot v3.0")
    if info.get("robot_type") not in {"openarm", "vlai_l1"}:
        raise ValueError("canonical dataset robot_type must be 'openarm' (or legacy 'vlai_l1')")
    if info.get("fps") != identity.fps:
        raise ValueError("canonical dataset FPS differs from collection config")
    _validate_features(info.get("features"), identity.contract)
    if provenance.get("dataset_schema") not in {DATASET_SCHEMA, "vlai_l1_lerobot_dataset_v3_v5"}:
        raise ValueError("canonical provenance dataset_schema does not match")
    for key, value in (("repo_id", identity.repo_id), ("experiment", identity.experiment)):
        if provenance.get(key) != value:
            raise ValueError(f"canonical provenance {key} does not match")
    if expected_provenance is not None:
        changed = sorted(
            key for key, value in expected_provenance.items() if provenance.get(key) != value
        )
        if changed:
            raise ValueError(f"canonical provenance differs from tracked config: {changed}")
    task = normalize_task(provenance.get("task"))
    if expected_task is not None and task != expected_task:
        raise ValueError("canonical dataset task differs from the requested task")
    total_episodes = _non_negative_int(info, "total_episodes")
    total_frames = _non_negative_int(info, "total_frames")
    if total_episodes == 0 or total_frames == 0:
        raise ValueError("a published canonical dataset must not be empty")
    if provenance.get("total_episodes") != total_episodes:
        raise ValueError("provenance episode count differs from LeRobot metadata")
    if provenance.get("total_frames") != total_frames:
        raise ValueError("provenance frame count differs from LeRobot metadata")

    from .integrity import validate_v3_payloads

    validate_v3_payloads(
        identity.target_root,
        info=info,
        total_episodes=total_episodes,
        total_frames=total_frames,
        expected_task=task,
    )
    return DirectDatasetState(total_episodes, total_frames, task)


def identity_from_config(config: Any, experiment: str) -> DirectDatasetIdentity:
    """Build the sole canonical dataset identity from a loaded CollectionConfig."""

    from .configuration import CollectionConfig

    if not isinstance(config, CollectionConfig):
        raise TypeError("identity_from_config requires CollectionConfig")
    return DirectDatasetIdentity(
        target_root=config.dataset_root_for(experiment),
        repo_id=config.repo_id_for(experiment),
        fps=config.fps,
        contract=canonical_dataset_contract(config),
        experiment=experiment,
    )


def provenance_from_config(config: Any) -> dict[str, Any]:
    """Build reproducibility metadata directly from the two loaded tracked configs."""

    from .configuration import CollectionConfig

    if not isinstance(config, CollectionConfig):
        raise TypeError("provenance_from_config requires CollectionConfig")
    return {
        "collection_schema_version": config.schema_version,
        "collection_config_sha256": config.config_sha256,
        "system_config_sha256": config.system_config_sha256,
        "robot_id": config.system.robot_id,
        "topology_id": config.system.topology_id,
        "position_unit": config.system.position_unit,
        "fps": config.fps,
        "image_storage": "video",
        "feature_names": list(config.feature_names),
        "camera_roles": list(config.record_camera_roles),
        "teleoperation_provider": config.system.teleoperation.provider,
        "teleoperation_state_protocol_version": (
            config.system.teleoperation.state_protocol_version
        ),
    }


def _validate_features(value: Any, contract: DatasetContract) -> None:
    if not isinstance(value, dict):
        raise ValueError("canonical info.features must be an object")
    expected = {**contract.features(), **GENERATED_FEATURES}
    if set(value) != set(expected):
        raise ValueError("canonical feature keys differ from the L1 dataset contract")
    for key, feature in expected.items():
        actual = value.get(key)
        if not isinstance(actual, dict):
            raise ValueError(f"canonical feature {key!r} is malformed")
        for field in ("dtype", "shape", "names"):
            wanted = feature.get(field)
            if isinstance(wanted, tuple):
                wanted = list(wanted)
            if actual.get(field) != wanted:
                raise ValueError(f"canonical feature {key!r}.{field} differs")
