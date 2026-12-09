"""Pure task/pose contracts; importing or validating never opens hardware."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .configuration import _is_loader_validated
from .contracts import feature_names_for_sides

FEATURES = feature_names_for_sides(("right",))
COORDINATE_KIND = "x_air_sdk_joint_degrees_unverified_physical_zero"
POSE_KIND = "vlai_task_start_pose_v1"


def validate_task_id(value):
    if type(value) is not str or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) is None:
        raise ValueError("task id must be a normalized safe identifier")
    return value


def contained_path(root, value, *, must_exist=True):
    if type(value) is not str or not value or "\\" in value:
        raise ValueError("repository-contained relative path required")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or str(relative) != value
        or any(p in (".", "..") for p in relative.parts)
    ):
        raise ValueError("repository-contained relative path required")
    root = Path(root).resolve()
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError("path escapes repository")
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("symlink is not an immutable task input")
    if must_exist and not path.is_file():
        raise ValueError(f"task input does not exist: {value}")
    return path


def canonical_pose_path(config, task_id):
    validate_task_id(task_id)
    return contained_path(
        config.path.parents[2], f"data/start_poses/{task_id}.json", must_exist=False
    )


def config_sha256(config):
    if not _is_loader_validated(config):
        raise ValueError("loader-validated system configuration required")
    return hashlib.sha256(config.path.read_bytes()).hexdigest()


def validate_joint_pose(config, values):
    if type(values) is not dict or tuple(values) != FEATURES:
        raise ValueError("pose requires exact named eight-joint order")
    limits = config.teleoperation.joint_safety.for_side("right")
    minimum = (*limits.min_deg, -math.degrees(config.follower_feedback.right[-1].position_max_rad))
    maximum = (*limits.max_deg, math.degrees(config.follower_feedback.right[-1].position_max_rad))
    for index, name in enumerate(FEATURES):
        value = values[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("pose coordinates must be finite degrees")
        if not minimum[index] <= value <= maximum[index]:
            raise ValueError(f"pose outside tracked bound: {name}")


def validate_stationarity(record):
    if (
        type(record.get("receiver_sequence")) is not int
        or record["receiver_sequence"] < 0
        or type(record.get("source_monotonic_ns")) is not int
        or record["source_monotonic_ns"] <= 0
    ):
        raise ValueError("pose lacks recorded stationary provenance")
    _validate_stationary_window(record)


def _validate_stationary_window(record):
    if (
        type(record.get("stationary_window_ns")) is not int
        or not 200_000_000 <= record["stationary_window_ns"] <= 10_000_000_000
        or type(record.get("stationary_samples")) is not int
        or record["stationary_samples"] < 3
    ):
        raise ValueError("pose lacks a complete recorded stationary window")
    for name, limit in (("max_span_deg", 0.05), ("max_drift_deg_s", 0.1)):
        value = record.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= limit:
            raise ValueError("pose failed recorded stationary limits")


def validate_pose_record(config, task_id, record):
    if (
        type(record) is not dict
        or record.get("kind") != POSE_KIND
        or record.get("schema_version") != 1
    ):
        raise ValueError("canonical task start pose required")
    if record.get("task_id") != task_id:
        raise ValueError("start pose task does not match manifest")
    if record.get("position_unit") != "degree" or record.get("coordinate_kind") != COORDINATE_KIND:
        raise ValueError("start pose unit/coordinate frame mismatch")
    if record.get("feature_names") != list(FEATURES):
        raise ValueError("start pose feature order mismatch")
    validate_joint_pose(config, record.get("follower_deg"))
    if record.get("validation_config_sha256") != config_sha256(config):
        raise ValueError("start pose configuration hash mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("mode") not in (
        "captured",
        "historical_import",
        "dataset_import",
    ):
        raise ValueError("start pose provenance required")
    if provenance["mode"] == "dataset_import":
        _validate_stationary_window(record)
        if (
            record.get("source") != "lerobot_dataset"
            or type(record.get("dataset_time_ns")) is not int
            or record["dataset_time_ns"] < 0
            or not all(
                isinstance(provenance.get(key), str) and provenance[key]
                for key in ("dataset_repo", "source_path")
            )
            or re.fullmatch(r"[0-9a-f]{40}", str(provenance.get("dataset_revision"))) is None
            or any(
                type(provenance.get(key)) is not int or provenance[key] < 0
                for key in ("episode_index", "first_frame_index", "last_frame_index")
            )
            or provenance["last_frame_index"] - provenance["first_frame_index"] + 1
            != record["stationary_samples"]
        ):
            raise ValueError("pose lacks recorded dataset provenance")
    else:
        validate_stationarity(record)
    for name in ("source_sha256", "writer_source_sha256"):
        if re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(name, ""))) is None:
            raise ValueError("start pose source hash required")
    return record


@dataclass(frozen=True)
class TaskDefinition:
    id: str
    prompt: str
    distance_cm: float | None
    start_pose: Path
    expected_checkpoint: dict
    inference_spec: Path
    automatic_policy: Path
    settings: dict
    pose: dict | None
    root: Path
    target_mass_g: float | None = None
    unified_features: Path | None = None
    parking_pose: Path | None = None
    target_force_n: float | None = None

    @property
    def features_directory(self):
        return (
            self.unified_features.parent
            if self.unified_features is not None
            else self.root / "configs/inference/unified"
        )

    @property
    def target_metadata(self):
        if self.target_force_n is not None:
            return {"target_force_n": self.target_force_n}
        if self.target_mass_g is not None:
            return {"target_mass_g": self.target_mass_g}
        if self.distance_cm is None and self.target_mass_g is None:
            return {}
        return {"distance_cm": self.distance_cm}

    @classmethod
    def load(cls, config, path, *, require_start_pose=True):
        return load_task(config, path, require_start_pose=require_start_pose)


def load_task(config, manifest_path, *, require_start_pose=True):
    config_sha256(config)
    root = config.path.parents[2].resolve()
    path = Path(manifest_path)
    if path.is_absolute():
        try:
            path = path.relative_to(root)
        except ValueError as error:
            raise ValueError("task manifest must be inside repository") from error
    path = contained_path(root, path.as_posix())
    document = json.loads(path.read_text())
    fields = {
        "kind",
        "id",
        "prompt",
        "distance_cm",
        "start_pose",
        "expected_checkpoint",
        "inference_spec",
        "automatic_policy",
        "settings",
    }
    language_fields = fields - {"distance_cm"}
    unified_language_fields = language_fields | {"unified_features"}
    mass_fields = unified_language_fields | {"target_mass_g"}
    force_fields = (fields - {"distance_cm"}) | {"target_force_n", "unified_features"}
    if (
        type(document) is not dict
        or set(document)
        not in (
            fields,
            language_fields,
            unified_language_fields,
            mass_fields,
            force_fields,
            fields | {"parking_pose"},
            language_fields | {"parking_pose"},
            unified_language_fields | {"parking_pose"},
            mass_fields | {"parking_pose"},
            force_fields | {"parking_pose"},
        )
        or document["kind"] != "vlai_task_v1"
    ):
        raise ValueError("exact task manifest fields required")
    task_id = validate_task_id(document["id"])
    prompt = document["prompt"]
    if type(prompt) is not str or not prompt or prompt != prompt.strip():
        raise ValueError("normalized task prompt required")
    distance = document.get("distance_cm")
    mass = document.get("target_mass_g")
    force = document.get("target_force_n")
    language_only = not {"distance_cm", "target_mass_g", "target_force_n"} & document.keys()
    value = force if force is not None else mass if mass is not None else distance
    if not language_only and (
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
    ):
        raise ValueError("positive task distance, mass or force required")
    features = None
    if mass is not None:
        if mass not in (50, 100, 200) or prompt != f"从250g沙子中倒{mass:g}g":
            raise ValueError("pouring requires a trained mass 50/100/200 g and its full prompt")
        features = contained_path(root, document["unified_features"])
    if force is not None:
        if (
            force not in (3, 6, 9)
            or prompt != f"Push the spring to a contact force of {force:g} N."
        ):
            raise ValueError("contact force requires a trained 3/6/9 N target and matching prompt")
        features = contained_path(root, document["unified_features"])
    checkpoint = document["expected_checkpoint"]
    if (
        type(checkpoint) is not dict
        or set(checkpoint) != {"kind", "path", "deployment_sha256"}
        or checkpoint["kind"] not in ("pi0", "unified")
    ):
        raise ValueError("explicit pi0 or unified checkpoint identity required")
    if language_only:
        unified = checkpoint["kind"] == "unified"
        if unified != ("unified_features" in document):
            raise ValueError("language-only Unified requires an explicit feature configuration")
        if unified:
            features = contained_path(root, document["unified_features"])
    if mass is not None and checkpoint["kind"] != "unified":
        raise ValueError("pouring requires the Unified checkpoint")
    if force is not None and checkpoint["kind"] != "unified":
        raise ValueError("contact force requires the Unified checkpoint")
    if (
        type(checkpoint["path"]) is not str
        or not checkpoint["path"].strip()
        or checkpoint["path"] != checkpoint["path"].strip()
    ):
        raise ValueError("checkpoint provenance path required")
    if (
        type(checkpoint["deployment_sha256"]) is not str
        or re.fullmatch(r"[0-9a-f]{64}", checkpoint["deployment_sha256"]) is None
    ):
        raise ValueError("checkpoint deployment sha256 required")
    settings = document["settings"]
    names = {"observation_max_age_s", "producer_timeout_s"}
    optional = {
        "policy_observation_max_age_s",
        "arrival_tolerance_deg",
        "gripper_arrival_tolerance_deg",
        "arrival_timeout_s",
        "arrival_mode",
        "arrival_settle_seconds",
        "arrival_settle_speed_deg_s",
        "arrival_settle_span_deg",
    }
    if type(settings) is not dict or not names <= set(settings) <= names | optional:
        raise ValueError("exact task settings required")
    for name, value in settings.items():
        if name == "policy_observation_max_age_s" and value is None:
            continue
        if name == "arrival_mode":
            if value not in ("position", "settled"):
                raise ValueError("arrival_mode must be position or settled")
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"positive finite task setting required: {name}")
    if settings.get("arrival_mode") == "settled":
        dwell = settings.get("arrival_settle_seconds", 0.5)
        if dwell <= config.teleoperation.state_timeout_s:
            raise ValueError("arrival settling must exceed feedback timeout")
        if settings.get("arrival_timeout_s", dwell + 1) <= dwell:
            raise ValueError("arrival timeout must exceed settling duration")
    start = contained_path(root, document["start_pose"], must_exist=False)
    if start != canonical_pose_path(config, task_id):
        raise ValueError("start pose must use canonical per-task path")
    inference = contained_path(root, document["inference_spec"])
    automatic = contained_path(root, document["automatic_policy"])
    parking = (
        contained_path(root, document["parking_pose"], must_exist=False)
        if "parking_pose" in document
        else None
    )
    pose = None
    if start.exists():
        if not start.is_file():
            raise ValueError("start pose must be a regular file")
        pose = validate_pose_record(config, task_id, json.loads(start.read_text()))
    elif require_start_pose:
        raise ValueError(f"start pose not recorded for task {task_id}")
    return TaskDefinition(
        task_id,
        prompt,
        distance,
        start,
        checkpoint,
        inference,
        automatic,
        settings,
        pose,
        root,
        mass,
        features,
        parking,
        force,
    )
