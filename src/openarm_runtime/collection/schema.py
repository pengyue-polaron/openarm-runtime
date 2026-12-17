"""Canonical OpenArm LeRobot v3 sample and feature contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from embodied_ops import require_fresh_sample, require_pair_skew

from ..cameras import CameraFrameMetadata, CameraSetValidator
from ..configuration import CameraConfig
from ..contracts import NamedJointVector, validate_named_values
from .configuration import CollectionConfig
from .dependencies import collection_dependency_error, require_collection_python
from .ft import FTSample
from .scale import ScaleSample

STATE_KEY = "observation.state"
ACTION_KEY = "action"
IMAGE_PREFIX = "observation.images."
FT_WRENCH_KEY = "observation.ft_wrench"
FT_TIME_DELTA_KEY = "observation.ft_time_delta_s"
FT_AXIS_NAMES = ("fx_n", "fy_n", "fz_n", "mx_nm", "my_nm", "mz_nm")
SCALE_WEIGHT_KEY = "observation.scale_weight_g"
SCALE_TIME_DELTA_KEY = "observation.scale_time_delta_s"
SCALE_STABLE_KEY = "observation.scale_stable"
SCALE_TARED_KEY = "observation.scale_tared"
SCALE_NET_KEY = "observation.scale_net"
WRIST_LEFT_IMAGE_KEY = f"{IMAGE_PREFIX}wrist_left"
WRIST_RIGHT_IMAGE_KEY = f"{IMAGE_PREFIX}wrist_right"
DATASET_SCHEMA = "openarm_lerobot_dataset_v3_v5"


class CollectionContractError(ValueError):
    """One collection sample violates the canonical L1 dataset contract."""


@dataclass(frozen=True)
class CameraSpec:
    role: str
    height: int
    width: int

    @property
    def feature_key(self) -> str:
        return f"{IMAGE_PREFIX}{self.role}"

    def feature(self) -> dict[str, Any]:
        return {
            "dtype": "video",
            "shape": (self.height, self.width, 3),
            "names": ["height", "width", "channel"],
        }


@dataclass(frozen=True)
class DatasetContract:
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    cameras: tuple[CameraSpec, ...]
    include_ft: bool = True
    include_scale: bool = True

    def features(self) -> dict[str, dict[str, Any]]:
        features: dict[str, dict[str, Any]] = {
            STATE_KEY: _vector_feature(self.state_names),
            ACTION_KEY: _vector_feature(self.action_names),
        }
        if self.include_ft:
            features[FT_WRENCH_KEY] = _vector_feature(FT_AXIS_NAMES)
            features[FT_TIME_DELTA_KEY] = _vector_feature(("ft_minus_robot_s",))
        if self.include_scale:
            features[SCALE_WEIGHT_KEY] = _vector_feature(("weight_g",))
            features[SCALE_TIME_DELTA_KEY] = _vector_feature(("scale_minus_robot_s",))
            features[SCALE_STABLE_KEY] = _vector_feature(("status_is_ST",))
            features[SCALE_TARED_KEY] = _vector_feature(("mode_is_TR",))
            features[SCALE_NET_KEY] = _vector_feature(("mode_is_NT",))
        features.update({camera.feature_key: camera.feature() for camera in self.cameras})
        return features


@dataclass(frozen=True)
class CameraSample:
    metadata: CameraFrameMetadata
    image: Any


@dataclass(frozen=True)
class CollectionSample:
    observation: NamedJointVector
    action: NamedJointVector
    cameras: Mapping[str, CameraSample]
    ft: FTSample | None = None
    scale: ScaleSample | None = None

    def __post_init__(self) -> None:
        try:
            observation = NamedJointVector(
                self.observation.values,
                self.observation.metadata,
                self.observation.feature_names,
            )
            action = NamedJointVector(
                self.action.values,
                self.action.metadata,
                self.action.feature_names,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise CollectionContractError("joint samples are malformed") from exc
        if not isinstance(self.cameras, Mapping) or not all(
            isinstance(role, str) for role in self.cameras
        ):
            raise CollectionContractError("cameras must be a role-keyed mapping")
        snapshot: dict[str, CameraSample] = {}
        for role, sample in self.cameras.items():
            if not isinstance(sample, CameraSample):
                raise CollectionContractError(f"{role} camera sample has the wrong type")
            if sample.image is None:
                raise CollectionContractError(f"{role} camera sample has no image")
            try:
                metadata = CameraFrameMetadata(
                    sample.metadata.role,
                    sample.metadata.device_id,
                    sample.metadata.stream_epoch,
                    sample.metadata.source_sequence,
                    sample.metadata.monotonic_ns,
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise CollectionContractError(f"{role} camera metadata is malformed") from exc
            snapshot[role] = CameraSample(metadata, sample.image)
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "cameras", MappingProxyType(snapshot))
        if self.ft is not None and not isinstance(self.ft, FTSample):
            raise CollectionContractError("FT sample has the wrong type")
        if self.scale is not None and not isinstance(self.scale, ScaleSample):
            raise CollectionContractError("scale sample has the wrong type")


@dataclass(frozen=True)
class ValidatedSample:
    state: tuple[float, ...]
    action: tuple[float, ...]
    images: Mapping[str, Any]
    ft_wrench: tuple[float, float, float, float, float, float] | None = None
    ft_time_delta_s: float | None = None
    scale_weight_g: float | None = None
    scale_time_delta_s: float | None = None
    scale_stable: bool | None = None
    scale_tared: bool | None = None
    scale_net: bool | None = None

    def lerobot_frame(self, *, task: str) -> dict[str, Any]:
        """Materialize NumPy vectors only at the optional LeRobot boundary."""

        normalized_task = normalize_task(task)
        require_collection_python()
        try:
            import numpy as np
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise collection_dependency_error() from exc
        frame: dict[str, Any] = {
            STATE_KEY: np.asarray(self.state, dtype=np.float32),
            ACTION_KEY: np.asarray(self.action, dtype=np.float32),
        }
        if self.ft_wrench is not None and self.ft_time_delta_s is not None:
            frame[FT_WRENCH_KEY] = np.asarray(self.ft_wrench, dtype=np.float32)
            frame[FT_TIME_DELTA_KEY] = np.asarray((self.ft_time_delta_s,), dtype=np.float32)
        if (
            self.scale_weight_g is not None
            and self.scale_time_delta_s is not None
            and self.scale_stable is not None
            and self.scale_tared is not None
            and self.scale_net is not None
        ):
            frame[SCALE_WEIGHT_KEY] = np.asarray((self.scale_weight_g,), dtype=np.float32)
            frame[SCALE_TIME_DELTA_KEY] = np.asarray((self.scale_time_delta_s,), dtype=np.float32)
            frame[SCALE_STABLE_KEY] = np.asarray((float(self.scale_stable),), dtype=np.float32)
            frame[SCALE_TARED_KEY] = np.asarray((float(self.scale_tared),), dtype=np.float32)
            frame[SCALE_NET_KEY] = np.asarray((float(self.scale_net),), dtype=np.float32)
        frame.update(dict(self.images))
        frame["task"] = normalized_task
        return frame


class SampleAssembler:
    """Stateful freshness, synchronization, and jump validation for one episode."""

    def __init__(self, config: CollectionConfig) -> None:
        if not isinstance(config, CollectionConfig):
            raise TypeError("SampleAssembler requires CollectionConfig")
        self._config = config
        self._camera_validator = CameraSetValidator(
            config.system.cameras,
            roles=config.record_camera_roles,
        )
        self._last_observation_sequence: int | None = None
        self._last_action_sequence: int | None = None
        self._last_ft_sequence: int | None = None
        self._last_scale_sequence: int | None = None

    def validate(self, sample: CollectionSample, *, now_ns: int) -> ValidatedSample:
        if not isinstance(sample, CollectionSample):
            raise CollectionContractError("sample must be a CollectionSample")
        if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
            raise CollectionContractError("now_ns must be a non-negative integer")

        observation = _timed(sample.observation)
        action = _timed(sample.action)
        now_s = now_ns / 1_000_000_000
        require_fresh_sample(
            observation,
            label="follower observation",
            now_s=now_s,
            max_age_s=self._config.max_sample_age_s,
        )
        require_fresh_sample(
            action,
            label="leader action",
            now_s=now_s,
            max_age_s=self._config.max_sample_age_s,
        )
        require_pair_skew(
            observation,
            action,
            left_label="follower observation",
            right_label="leader action",
            max_skew_s=self._config.max_state_action_skew_s,
        )
        _require_increasing_sequence(
            observation.seq,
            previous=self._last_observation_sequence,
            label="follower observation",
        )
        _require_increasing_sequence(
            action.seq,
            previous=self._last_action_sequence,
            label="leader action",
        )

        expected_features = self._config.feature_names
        if sample.observation.feature_names != expected_features:
            raise CollectionContractError("follower observation feature contract differs")
        if sample.action.feature_names != expected_features:
            raise CollectionContractError("leader action feature contract differs")
        state_values = validate_named_values(
            sample.observation.values,
            feature_names=expected_features,
        )
        action_values = validate_named_values(
            sample.action.values,
            feature_names=expected_features,
        )
        state = tuple(state_values[name] for name in expected_features)
        candidate_action = tuple(action_values[name] for name in expected_features)
        ft_wrench: tuple[float, float, float, float, float, float] | None = None
        ft_time_delta_s: float | None = None
        next_ft_sequence: int | None = None
        if self._config.record_ft:
            ft = sample.ft
            if ft is None:
                raise CollectionContractError("FT sample is missing")
            if (
                not isinstance(ft.values, tuple)
                or len(ft.values) != 6
                or not all(
                    type(value) in (float, int) and math.isfinite(value) for value in ft.values
                )
            ):
                raise CollectionContractError("FT wrench must contain six finite values")
            if type(ft.monotonic_ns) is not int or ft.monotonic_ns < 0 or ft.monotonic_ns > now_ns:
                raise CollectionContractError("FT timestamp is invalid or in the future")
            if type(ft.sequence) is not int or ft.sequence < 1:
                raise CollectionContractError("FT sequence must be a positive integer")
            if now_ns - ft.monotonic_ns > self._config.max_sample_age_s * 1_000_000_000:
                raise CollectionContractError("FT sample is stale")
            ft_delta_ns = ft.monotonic_ns - sample.observation.metadata.monotonic_ns
            if abs(ft_delta_ns) > self._config.max_ft_skew_s * 1_000_000_000:
                raise CollectionContractError("FT/robot sample skew exceeds tracked limit")
            _require_increasing_sequence(
                ft.sequence,
                previous=self._last_ft_sequence,
                label="FT sample",
            )
            ft_wrench = tuple(ft.values)
            ft_time_delta_s = ft_delta_ns / 1_000_000_000
            next_ft_sequence = ft.sequence

        scale_weight_g: float | None = None
        scale_time_delta_s: float | None = None
        scale_stable: bool | None = None
        scale_tared: bool | None = None
        scale_net: bool | None = None
        next_scale_sequence: int | None = None
        if self._config.record_scale:
            scale = sample.scale
            if scale is None:
                raise CollectionContractError("scale sample is missing")
            if type(scale.weight_g) not in (float, int) or not math.isfinite(scale.weight_g):
                raise CollectionContractError("scale weight must be finite")
            if (
                type(scale.stable) is not bool
                or type(scale.tared) is not bool
                or type(scale.net) is not bool
                or (scale.tared and scale.net)
            ):
                raise CollectionContractError("scale status must be explicit")
            if (
                type(scale.monotonic_ns) is not int
                or scale.monotonic_ns < 0
                or scale.monotonic_ns > sample.observation.metadata.monotonic_ns
            ):
                raise CollectionContractError("scale timestamp must precede robot state")
            if type(scale.sequence) is not int or scale.sequence < 1:
                raise CollectionContractError("scale sequence must be a positive integer")
            if now_ns - scale.monotonic_ns > self._config.max_scale_age_s * 1_000_000_000:
                raise CollectionContractError("scale sample is stale")
            scale_delta_ns = scale.monotonic_ns - sample.observation.metadata.monotonic_ns
            if abs(scale_delta_ns) > self._config.max_scale_skew_s * 1_000_000_000:
                raise CollectionContractError("scale/robot sample skew exceeds tracked limit")
            if self._last_scale_sequence is not None and scale.sequence < self._last_scale_sequence:
                raise CollectionContractError("scale sample sequence went backward")
            scale_weight_g = float(scale.weight_g)
            scale_time_delta_s = scale_delta_ns / 1_000_000_000
            scale_stable = scale.stable
            scale_tared = scale.tared
            scale_net = scale.net
            next_scale_sequence = scale.sequence

        images: dict[str, Any] = {}
        stream_by_role = {stream.role: stream for stream in self._config.recording_camera_streams}
        recorded_roles = self._config.record_camera_roles
        if tuple(sample.cameras) != recorded_roles:
            raise CollectionContractError("sample must contain recorded camera roles in order")
        for role in recorded_roles:
            stream = stream_by_role[role]
            validate_camera_image(sample.cameras[role].image, stream)
            images[f"{IMAGE_PREFIX}{role}"] = _crop_camera_image(
                sample.cameras[role].image,
                stream,
            )
        metadata = {role: camera.metadata for role, camera in sample.cameras.items()}
        self._camera_validator.validate(metadata, now_ns=now_ns)
        max_robot_camera_skew_ns = int(self._config.max_robot_camera_skew_s * 1_000_000_000)
        state_times = [ts for _, _, ts, _ in sample.observation.metadata.side_packets] or [
            sample.observation.metadata.monotonic_ns
        ]
        camera, actual_skew_ns = max(
            (
                (
                    camera,
                    max(abs(camera.monotonic_ns - t) for t in state_times),
                )
                for camera in metadata.values()
            ),
            key=lambda item: item[1],
        )
        if actual_skew_ns > max_robot_camera_skew_ns:
            raise CollectionContractError(
                f"robot/{camera.role} sample skew {actual_skew_ns / 1_000_000:.3f} ms "
                f"exceeds {self._config.max_robot_camera_skew_s * 1000:.3f} ms"
            )

        self._last_observation_sequence = observation.seq
        self._last_action_sequence = action.seq
        if next_ft_sequence is not None:
            self._last_ft_sequence = next_ft_sequence
        if next_scale_sequence is not None:
            self._last_scale_sequence = next_scale_sequence
        return ValidatedSample(
            state,
            candidate_action,
            MappingProxyType(images),
            ft_wrench,
            ft_time_delta_s,
            scale_weight_g,
            scale_time_delta_s,
            scale_stable,
            scale_tared,
            scale_net,
        )


@dataclass(frozen=True)
class _TimedSample:
    seq: int
    monotonic_s: float


def canonical_dataset_contract(config: CollectionConfig) -> DatasetContract:
    if not isinstance(config, CollectionConfig):
        raise TypeError("canonical_dataset_contract requires CollectionConfig")
    cameras = tuple(
        CameraSpec(
            stream.role,
            stream.height if stream.crop is None else stream.crop.height,
            stream.width if stream.crop is None else stream.crop.width,
        )
        for stream in config.recording_camera_streams
    )
    return DatasetContract(
        config.feature_names,
        config.feature_names,
        cameras,
        include_ft=config.record_ft,
        include_scale=config.record_scale,
    )


def normalize_task(value: str) -> str:
    if not isinstance(value, str):
        raise CollectionContractError("task must be text")
    task = value.strip()
    if not task or "\n" in task or "\r" in task:
        raise CollectionContractError("task must be one non-empty normalized line")
    return task


def _vector_feature(names: tuple[str, ...]) -> dict[str, Any]:
    if not names or len(names) != len(set(names)):
        raise CollectionContractError("vector feature names must be non-empty and unique")
    return {"dtype": "float32", "shape": (len(names),), "names": list(names)}


def _timed(vector: NamedJointVector) -> _TimedSample:
    if not isinstance(vector, NamedJointVector):
        raise CollectionContractError("joint sample must be a NamedJointVector")
    return _TimedSample(
        seq=vector.metadata.source_sequence,
        monotonic_s=vector.metadata.monotonic_ns / 1_000_000_000,
    )


def _require_increasing_sequence(value: int, *, previous: int | None, label: str) -> None:
    if previous is not None and value <= previous:
        raise CollectionContractError(f"{label} sequence did not increase")


def validate_camera_image(image: Any, config: CameraConfig) -> None:
    """Require one configured RGB image without importing an image library."""

    expected_array_shape = (config.height, config.width, 3)
    shape = getattr(image, "shape", None)
    if shape is not None:
        if tuple(shape) != expected_array_shape:
            raise CollectionContractError(
                f"{config.role} image shape must be {expected_array_shape}, got {tuple(shape)}"
            )
        if str(getattr(image, "dtype", "")) != "uint8":
            raise CollectionContractError(f"{config.role} image array dtype must be uint8")
        return
    size = getattr(image, "size", None)
    if (
        isinstance(size, tuple)
        and size == (config.width, config.height)
        and getattr(image, "mode", None) == "RGB"
    ):
        return
    raise CollectionContractError(
        f"{config.role} image must be an HxWx3 uint8 array or matching RGB PIL image"
    )


def _crop_camera_image(image: Any, config: CameraConfig) -> Any:
    roi = config.crop
    if roi is None:
        return image
    shape = getattr(image, "shape", None)
    if shape is not None:
        cropped = image[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]
        return cropped.copy()
    crop = getattr(image, "crop", None)
    if callable(crop):
        return crop((roi.x, roi.y, roi.x + roi.width, roi.y + roi.height))
    raise CollectionContractError(f"{config.role} image cannot apply its configured crop")
