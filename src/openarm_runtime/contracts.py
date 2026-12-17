"""Public robot state and feature contracts shared across OpenArm modules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from .configuration import MOTOR_NAMES, SIDES, SystemConfig

FEATURE_NAMES = tuple(f"{side}_{motor}.pos" for side in SIDES for motor in MOTOR_NAMES)


class ContractError(ValueError):
    """A robot state observation violates the static feature contract."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str
    unit: str


@dataclass(frozen=True)
class RobotDescription:
    robot_id: str
    topology_id: str
    provider: str
    observation_features: tuple[FeatureSpec, ...]
    action_features: tuple[FeatureSpec, ...]
    teleoperation_ready: bool
    teleoperation_blockers: tuple[str, ...]
    camera_roles: tuple[str, ...]
    collection_ready: bool


@dataclass(frozen=True)
class SampleMetadata:
    source_sequence: int
    monotonic_ns: int
    # (side, original sequence, timestamp, cumulative missing packets)
    side_packets: tuple[tuple[str, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_sequence, bool)
            or not isinstance(self.source_sequence, int)
            or self.source_sequence < 0
        ):
            raise ContractError("source_sequence must be a non-negative integer")
        if (
            isinstance(self.monotonic_ns, bool)
            or not isinstance(self.monotonic_ns, int)
            or self.monotonic_ns < 0
        ):
            raise ContractError("monotonic_ns must be a non-negative integer")


@dataclass(frozen=True)
class NamedJointVector:
    values: Mapping[str, float]
    metadata: SampleMetadata
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, SampleMetadata):
            raise ContractError("joint vector metadata must be SampleMetadata")
        feature_names = _validate_feature_names(self.feature_names)
        normalized = validate_named_values(self.values, feature_names=feature_names)
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "values", MappingProxyType(normalized))


def feature_names_for_sides(sides: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(sides)
    if not normalized or any(side not in SIDES for side in normalized):
        raise ContractError(f"sides must be a non-empty subset of {SIDES}")
    if len(set(normalized)) != len(normalized):
        raise ContractError("sides must not contain duplicates")
    return tuple(f"{side}_{motor}.pos" for side in normalized for motor in MOTOR_NAMES)


def _validate_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    names = tuple(feature_names)
    if not names or any(not isinstance(name, str) or name not in FEATURE_NAMES for name in names):
        raise ContractError("feature_names must be a non-empty subset of FEATURE_NAMES")
    if len(set(names)) != len(names):
        raise ContractError("feature_names must not contain duplicates")
    return names


def validate_named_values(
    values: Mapping[str, float],
    *,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> dict[str, float]:
    expected = _validate_feature_names(feature_names)
    if not isinstance(values, Mapping):
        raise ContractError("joint values must be a mapping")
    keys = set(values)
    expected_set = set(expected)
    if keys != expected_set:
        missing = sorted(expected_set - keys)
        extra = sorted(keys - expected_set)
        raise ContractError(f"joint vector keys mismatch: missing={missing}, extra={extra}")
    normalized: dict[str, float] = {}
    for name in expected:
        raw = values[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise ContractError(f"joint value {name!r} must be a finite number")
        normalized[name] = float(raw)
    return normalized


def robot_description(config: SystemConfig) -> RobotDescription:
    features = tuple(FeatureSpec(name, "float64", config.position_unit) for name in FEATURE_NAMES)
    return RobotDescription(
        robot_id=config.robot_id,
        topology_id=config.topology_id,
        provider=config.teleoperation.provider,
        observation_features=features,
        action_features=features,
        teleoperation_ready=not config.teleoperation.blockers,
        teleoperation_blockers=config.teleoperation.blockers,
        camera_roles=tuple(stream.role for stream in config.cameras.streams),
        collection_ready=not config.teleoperation.blockers and config.cameras.collection_ready,
    )
