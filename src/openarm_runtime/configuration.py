"""Hardware-free loader and validator for the tracked OpenArm system config."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

MOTOR_NAMES = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "joint_7",
    "gripper",
)
SIDES = ("left", "right")
ROLES = ("leader", "follower")
REQUIRED_CAMERA_ROLES = ("wrist_left", "wrist_right", "agent")
OPTIONAL_CAMERA_ROLES = ("agent_2", "agent_3", "agent_4", "agent_5")
CAMERA_ROLES = (*REQUIRED_CAMERA_ROLES, *OPTIONAL_CAMERA_ROLES)
CAMERA_DRIVERS = ("v4l2", "unassigned")
_MAX_CONFIG_BYTES = 1_048_576


class ConfigError(ValueError):
    """Tracked configuration is incomplete, ambiguous, or invalid."""


@dataclass(frozen=True)
class CanEndpointConfig:
    endpoint_id: str
    interface: str
    parentdev: str
    side: str
    role: str


@dataclass(frozen=True)
class CanConfig:
    fd: bool
    nominal_bitrate: int
    data_bitrate: int
    restart_ms: int
    tx_queue_length: int
    endpoints: tuple[CanEndpointConfig, ...]


@dataclass(frozen=True)
class ImageRoi:
    x: int
    y: int
    width: int
    height: int

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def validate(self, *, image_width: int, image_height: int, label: str) -> None:
        if self.x < 0 or self.y < 0:
            raise ConfigError(f"{label} x/y must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ConfigError(f"{label} width/height must be positive")
        if self.x + self.width > image_width or self.y + self.height > image_height:
            raise ConfigError(
                f"{label} {self.xywh} exceeds source image {image_width}x{image_height}"
            )


@dataclass(frozen=True)
class CameraConfig:
    role: str
    required_for_collection: bool
    enabled: bool
    width: int
    height: int
    fps: int
    driver: str
    device_id: str | None
    video_index: int | None = None
    crop: ImageRoi | None = None
    exposure_mode: str = "device"
    exposure_absolute: int | None = None
    gain: int | None = None
    white_balance_mode: str = "device"
    white_balance_temperature: int | None = None
    power_line_frequency: int | None = None

    @property
    def control_settings(self) -> dict[str, Any]:
        """Configured camera controls in TOML units, including power-line frequency in Hz."""
        return {
            "exposure_mode": self.exposure_mode,
            "exposure_absolute": self.exposure_absolute,
            "gain": self.gain,
            "white_balance_mode": self.white_balance_mode,
            "white_balance_temperature": self.white_balance_temperature,
            "power_line_frequency": self.power_line_frequency,
        }

    def __post_init__(self) -> None:
        if self.role not in CAMERA_ROLES:
            raise ConfigError(f"unknown camera role: {self.role!r}")
        if not isinstance(self.required_for_collection, bool):
            raise ConfigError(f"camera {self.role} required_for_collection must be a boolean")
        if not isinstance(self.enabled, bool):
            raise ConfigError(f"camera {self.role} enabled must be a boolean")
        for label, value in (("width", self.width), ("height", self.height), ("fps", self.fps)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigError(f"camera {self.role} {label} must be a positive integer")
        if self.driver not in CAMERA_DRIVERS:
            raise ConfigError(f"camera {self.role} has unknown driver: {self.driver!r}")
        if self.device_id is not None and (
            not isinstance(self.device_id, str)
            or not self.device_id
            or self.device_id != self.device_id.strip()
        ):
            raise ConfigError(f"camera {self.role} device_id must be normalized text")
        if self.enabled and not self.device_id:
            raise ConfigError(f"camera {self.role} requires a device_id when enabled")
        if self.enabled and self.driver == "unassigned":
            raise ConfigError(f"camera {self.role} requires an assigned driver when enabled")
        if not self.enabled and self.device_id is not None:
            raise ConfigError(f"camera {self.role} device_id must be absent while disabled")
        if self.video_index is not None and (
            isinstance(self.video_index, bool)
            or not isinstance(self.video_index, int)
            or self.video_index < 0
        ):
            raise ConfigError(f"camera {self.role} video_index must be a non-negative integer")
        if self.enabled and self.driver == "v4l2" and self.video_index is None:
            raise ConfigError(f"camera {self.role} requires a video_index for v4l2")
        if self.driver != "v4l2" and self.video_index is not None:
            raise ConfigError(f"camera {self.role} video_index is only valid for v4l2")
        for name, mode, key, value in (
            ("exposure", self.exposure_mode, "exposure_absolute", self.exposure_absolute),
            (
                "white_balance",
                self.white_balance_mode,
                "white_balance_temperature",
                self.white_balance_temperature,
            ),
        ):
            if mode not in ("device", "auto", "manual"):
                raise ConfigError(f"camera {self.role} {name}_mode must be device, auto or manual")
            if mode != "device" and (self.driver != "v4l2" or not self.enabled):
                raise ConfigError(f"camera {self.role} {mode} {name} requires enabled v4l2")
            if mode == "manual":
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ConfigError(f"camera {self.role} {key} must be a positive integer")
            elif value is not None:
                raise ConfigError(f"camera {self.role} {key} requires manual mode")
        if self.gain is not None:
            if self.exposure_mode != "manual":
                raise ConfigError(f"camera {self.role} gain requires manual exposure")
            if isinstance(self.gain, bool) or not isinstance(self.gain, int) or self.gain < 0:
                raise ConfigError(f"camera {self.role} gain must be a non-negative integer")
        if self.power_line_frequency is not None:
            hz = self.power_line_frequency
            if self.driver != "v4l2" or not self.enabled:
                raise ConfigError(f"camera {self.role} power_line_frequency requires enabled v4l2")
            if isinstance(hz, bool) or not isinstance(hz, int) or hz not in (0, 50, 60):
                raise ConfigError(f"camera {self.role} power_line_frequency must be 0, 50 or 60 Hz")
        if self.crop is not None:
            if not isinstance(self.crop, ImageRoi):
                raise ConfigError(f"camera {self.role} crop must be an ImageRoi")
            self.crop.validate(
                image_width=self.width,
                image_height=self.height,
                label=f"camera {self.role} crop",
            )
            if self.role == "agent" and self.crop.width != self.crop.height:
                raise ConfigError(
                    f"camera agent crop must be square, got {self.crop.width}x{self.crop.height}"
                )


@dataclass(frozen=True)
class CamerasConfig:
    max_age_s: float
    max_pair_skew_s: float
    startup_timeout_s: float
    streams: tuple[CameraConfig, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("max_age_s", self.max_age_s),
            ("max_pair_skew_s", self.max_pair_skew_s),
            ("startup_timeout_s", self.startup_timeout_s),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigError(f"camera {label} must be finite and positive")
        if self.max_pair_skew_s > self.max_age_s:
            raise ConfigError("camera max_pair_skew_s must not exceed max_age_s")
        roles = tuple(stream.role for stream in self.streams)
        if len(roles) != len(set(roles)) or not set(REQUIRED_CAMERA_ROLES).issubset(roles):
            raise ConfigError("camera streams must define both wrists and agent exactly once")
        if not any(stream.required_for_collection for stream in self.streams):
            raise ConfigError("at least one camera must be required for collection")
        device_ids = [stream.device_id for stream in self.streams if stream.enabled]
        if len(device_ids) != len(set(device_ids)):
            raise ConfigError("enabled camera streams must have unique device identities")

    @property
    def collection_ready(self) -> bool:
        return all(stream.enabled for stream in self.streams if stream.required_for_collection)


@dataclass(frozen=True)
class FTSensorConfig:
    port: Path
    baudrate: int
    data_bits: int
    parity: str
    stop_bits: int
    startup_timeout_s: float
    enabled: bool = True


@dataclass(frozen=True)
class ScaleConfig:
    port: Path
    baudrate: int
    data_bits: int
    parity: str
    stop_bits: int
    startup_timeout_s: float
    enabled: bool = True


@dataclass(frozen=True)
class TeleoperationConfig:
    provider: str
    state_protocol_version: int
    state_socket_path: Path
    max_side_skew_s: float
    rt_priority: int
    startup_timeout_s: float
    shutdown_timeout_s: float
    commissioned: bool

    @property
    def blockers(self) -> tuple[str, ...]:
        return () if self.commissioned else ("teleoperation_uncommissioned",)


@dataclass(frozen=True)
class OperatorPanelConfig:
    bind: str
    port: int


@dataclass(frozen=True)
class CameraPreviewConfig:
    bind: str
    port: int
    fps: int
    jpeg_quality: int
    max_age_s: float
    bridge_socket_path: Path
    startup_timeout_s: float
    shutdown_timeout_s: float


@dataclass(frozen=True)
class SystemConfig:
    path: Path
    schema_version: int
    robot_id: str
    topology_id: str
    position_unit: str
    can: CanConfig
    cameras: CamerasConfig
    ft_sensor: FTSensorConfig
    scale: ScaleConfig
    teleoperation: TeleoperationConfig
    operator_panel: OperatorPanelConfig
    camera_preview: CameraPreviewConfig


def load_system_config(path: Path) -> SystemConfig:
    """Load and validate the tracked OpenArm system TOML file."""

    resolved = Path(os.path.abspath(os.fspath(path)))
    try:
        content = _read_local_regular_file(resolved)
        raw = tomllib.loads(content.decode("utf-8"))
    except ConfigError:
        raise
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot load system config {resolved}: {exc}") from exc

    root = _mapping(raw, "root")
    _exact_keys(
        root,
        {
            "schema_version",
            "robot_id",
            "topology_id",
            "position_unit",
            "can",
            "cameras",
            "ft_sensor",
            "scale",
            "teleoperation",
            "operator_panel",
            "camera_preview",
        },
        "root",
    )

    schema_version = _integer(root["schema_version"], "schema_version", minimum=1)
    if schema_version != 5:
        raise ConfigError(f"unsupported schema_version: {schema_version}")
    robot_id = _text(root["robot_id"], "robot_id")
    topology_id = _text(root["topology_id"], "topology_id")
    position_unit = _text(root["position_unit"], "position_unit")
    if position_unit != "degree":
        raise ConfigError("position_unit must remain degree")

    can = _parse_can(root["can"])
    cameras = _parse_cameras(root["cameras"])
    ft_sensor = _parse_ft_sensor(root["ft_sensor"])
    scale = _parse_scale(root["scale"])
    teleoperation = _parse_teleoperation(root["teleoperation"])
    operator_panel = _parse_operator_panel(root["operator_panel"])
    camera_preview = _parse_camera_preview(root["camera_preview"])
    if camera_preview.port == operator_panel.port:
        raise ConfigError("camera_preview.port must differ from operator_panel.port")

    return SystemConfig(
        path=resolved,
        schema_version=schema_version,
        robot_id=robot_id,
        topology_id=topology_id,
        position_unit=position_unit,
        can=can,
        cameras=cameras,
        ft_sensor=ft_sensor,
        scale=scale,
        teleoperation=teleoperation,
        operator_panel=operator_panel,
        camera_preview=camera_preview,
    )


def _read_local_regular_file(
    path: Path, *, label: str = "system config", max_bytes: int = _MAX_CONFIG_BYTES
) -> bytes:
    """Read one bounded regular file."""

    if not path.is_absolute() or type(max_bytes) is not int or max_bytes <= 0:
        raise ConfigError("local file requires an absolute path and positive byte limit")
    if not path.is_file():
        raise ConfigError(f"{label} is not a regular file: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ConfigError(f"{label} exceeds {max_bytes} bytes: {path}")
    content = path.read_bytes()
    if len(content) > max_bytes:
        raise ConfigError(f"{label} exceeds {max_bytes} bytes: {path}")
    return content


def _parse_can(value: Any) -> CanConfig:
    raw = _mapping(value, "can")
    _exact_keys(
        raw,
        {"fd", "nominal_bitrate", "data_bitrate", "restart_ms", "tx_queue_length", "endpoints"},
        "can",
    )
    fd = _boolean(raw["fd"], "can.fd")
    nominal = _integer(raw["nominal_bitrate"], "can.nominal_bitrate", minimum=1)
    data = _integer(raw["data_bitrate"], "can.data_bitrate", minimum=1)
    restart_ms = _integer(raw["restart_ms"], "can.restart_ms", minimum=1)
    tx_queue = _integer(raw["tx_queue_length"], "can.tx_queue_length", minimum=1)
    if not fd or nominal != 1_000_000 or data != 5_000_000:
        raise ConfigError("OpenArm L1 requires CAN FD at 1M / 5M bitrates")

    entries = _list(raw["endpoints"], "can.endpoints")
    if len(entries) != 4:
        raise ConfigError("can.endpoints must define exactly four interfaces")
    endpoints: list[CanEndpointConfig] = []
    seen_ids: set[str] = set()
    seen_ifaces: set[str] = set()
    seen_parents: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for index, item in enumerate(entries):
        label = f"can.endpoints[{index}]"
        table = _mapping(item, label)
        _exact_keys(table, {"id", "interface", "parentdev", "side", "role"}, label)
        ep = CanEndpointConfig(
            endpoint_id=_text(table["id"], f"{label}.id"),
            interface=_text(table["interface"], f"{label}.interface"),
            parentdev=_text(table["parentdev"], f"{label}.parentdev"),
            side=_choice(table["side"], SIDES, f"{label}.side"),
            role=_choice(table["role"], ROLES, f"{label}.role"),
        )
        if ep.endpoint_id in seen_ids:
            raise ConfigError(f"duplicate CAN endpoint id: {ep.endpoint_id}")
        if ep.interface in seen_ifaces:
            raise ConfigError(f"duplicate CAN interface: {ep.interface}")
        if ep.parentdev in seen_parents:
            raise ConfigError(f"duplicate CAN parentdev: {ep.parentdev}")
        pair = (ep.side, ep.role)
        if pair in seen_pairs:
            raise ConfigError(f"duplicate CAN side/role pair: {pair}")
        seen_ids.add(ep.endpoint_id)
        seen_ifaces.add(ep.interface)
        seen_parents.add(ep.parentdev)
        seen_pairs.add(pair)
        endpoints.append(ep)
    if seen_ifaces != {"can0", "can1", "can2", "can3"}:
        raise ConfigError("can.endpoints must cover exactly can0-can3")
    return CanConfig(fd, nominal, data, restart_ms, tx_queue, tuple(endpoints))


def _parse_cameras(value: Any) -> CamerasConfig:
    raw = _mapping(value, "cameras")
    _allowed_keys(
        raw,
        {"max_age_s", "max_pair_skew_s", "startup_timeout_s", *REQUIRED_CAMERA_ROLES},
        set(OPTIONAL_CAMERA_ROLES),
        "cameras",
    )
    max_age = _positive_number(raw["max_age_s"], "cameras.max_age_s")
    max_skew = _positive_number(raw["max_pair_skew_s"], "cameras.max_pair_skew_s")
    startup_timeout = _positive_number(raw["startup_timeout_s"], "cameras.startup_timeout_s")
    streams: list[CameraConfig] = []
    for role in CAMERA_ROLES:
        if role not in raw:
            continue
        label = f"cameras.{role}"
        table = _mapping(raw[role], label)
        _allowed_keys(
            table,
            {
                "required_for_collection",
                "enabled",
                "width",
                "height",
                "fps",
                "driver",
                "crop_enabled",
            },
            {
                "device_id",
                "video_index",
                "crop_x",
                "crop_y",
                "crop_width",
                "crop_height",
                "exposure_mode",
                "exposure_absolute",
                "gain",
                "white_balance_mode",
                "white_balance_temperature",
                "power_line_frequency",
            },
            label,
        )
        enabled = _boolean(table["enabled"], f"{label}.enabled")
        crop_enabled = _boolean(table["crop_enabled"], f"{label}.crop_enabled")
        crop_keys = {"crop_x", "crop_y", "crop_width", "crop_height"}
        present_crop_keys = crop_keys & set(table)
        if crop_enabled and present_crop_keys != crop_keys:
            missing = sorted(crop_keys - present_crop_keys)
            raise ConfigError(f"{label} is missing crop keys: {missing}")
        if not crop_enabled and present_crop_keys:
            raise ConfigError(f"{label} crop coordinates require crop_enabled = true")
        device = table.get("device_id")
        if enabled and device is None:
            raise ConfigError(f"{label}.device_id is required when enabled")
        if not enabled and device is not None:
            raise ConfigError(f"{label}.device_id must be absent while disabled")
        streams.append(
            CameraConfig(
                role=role,
                required_for_collection=_boolean(
                    table["required_for_collection"], f"{label}.required_for_collection"
                ),
                enabled=enabled,
                width=_integer(table["width"], f"{label}.width", minimum=1),
                height=_integer(table["height"], f"{label}.height", minimum=1),
                fps=_integer(table["fps"], f"{label}.fps", minimum=1),
                driver=_choice(table["driver"], CAMERA_DRIVERS, f"{label}.driver"),
                device_id=None if device is None else _text(device, f"{label}.device_id"),
                video_index=(
                    None
                    if "video_index" not in table
                    else _integer(table["video_index"], f"{label}.video_index", minimum=0)
                ),
                exposure_mode=table.get("exposure_mode", "device"),
                exposure_absolute=table.get("exposure_absolute"),
                gain=table.get("gain"),
                white_balance_mode=table.get("white_balance_mode", "device"),
                white_balance_temperature=table.get("white_balance_temperature"),
                power_line_frequency=table.get("power_line_frequency"),
                crop=(
                    None
                    if not crop_enabled
                    else ImageRoi(
                        x=_integer(table["crop_x"], f"{label}.crop_x", minimum=0),
                        y=_integer(table["crop_y"], f"{label}.crop_y", minimum=0),
                        width=_integer(table["crop_width"], f"{label}.crop_width", minimum=1),
                        height=_integer(table["crop_height"], f"{label}.crop_height", minimum=1),
                    )
                ),
            )
        )
    return CamerasConfig(max_age, max_skew, startup_timeout, tuple(streams))


def _parse_ft_sensor(value: Any) -> FTSensorConfig:
    raw = _mapping(value, "ft_sensor")
    _allowed_keys(
        raw,
        {"port", "baudrate", "data_bits", "parity", "stop_bits", "startup_timeout_s"},
        {"enabled"},
        "ft_sensor",
    )
    enabled = _boolean(raw["enabled"], "ft_sensor.enabled") if "enabled" in raw else True
    port = Path(_text(raw["port"], "ft_sensor.port"))
    if port.parent != Path("/dev/serial/by-id") or port.name in ("", ".", ".."):
        raise ConfigError("ft_sensor.port must be a stable /dev/serial/by-id path")
    baudrate = _integer(raw["baudrate"], "ft_sensor.baudrate", minimum=1)
    data_bits = _integer(raw["data_bits"], "ft_sensor.data_bits", minimum=1)
    parity = _text(raw["parity"], "ft_sensor.parity")
    stop_bits = _integer(raw["stop_bits"], "ft_sensor.stop_bits", minimum=1)
    if (data_bits, parity, stop_bits) != (8, "none", 1):
        raise ConfigError("ft_sensor currently supports only 8N1")
    timeout = _positive_number(raw["startup_timeout_s"], "ft_sensor.startup_timeout_s")
    return FTSensorConfig(port, baudrate, data_bits, parity, stop_bits, timeout, enabled=enabled)


def _parse_scale(value: Any) -> ScaleConfig:
    raw = _mapping(value, "scale")
    _allowed_keys(
        raw,
        {"port", "baudrate", "data_bits", "parity", "stop_bits", "startup_timeout_s"},
        {"enabled"},
        "scale",
    )
    enabled = _boolean(raw["enabled"], "scale.enabled") if "enabled" in raw else True
    port = Path(_text(raw["port"], "scale.port"))
    if port.parent != Path("/dev") or not port.name.startswith("vlai-"):
        raise ConfigError("scale.port must be a tracked /dev/vlai-* udev path")
    baudrate = _integer(raw["baudrate"], "scale.baudrate", minimum=1)
    data_bits = _integer(raw["data_bits"], "scale.data_bits", minimum=1)
    parity = _text(raw["parity"], "scale.parity")
    stop_bits = _integer(raw["stop_bits"], "scale.stop_bits", minimum=1)
    if (data_bits, parity, stop_bits) != (8, "none", 1):
        raise ConfigError("scale currently supports only 8N1")
    timeout = _positive_number(raw["startup_timeout_s"], "scale.startup_timeout_s")
    return ScaleConfig(port, baudrate, data_bits, parity, stop_bits, timeout, enabled=enabled)


def _parse_teleoperation(value: Any) -> TeleoperationConfig:
    raw = _mapping(value, "teleoperation")
    _exact_keys(
        raw,
        {
            "provider",
            "state_protocol_version",
            "state_socket_path",
            "max_side_skew_s",
            "rt_priority",
            "startup_timeout_s",
            "shutdown_timeout_s",
            "commissioned",
        },
        "teleoperation",
    )
    state_socket_path = Path(_text(raw["state_socket_path"], "teleoperation.state_socket_path"))
    if not state_socket_path.is_absolute():
        raise ConfigError("teleoperation.state_socket_path must be absolute")
    state_protocol_version = _integer(
        raw["state_protocol_version"], "teleoperation.state_protocol_version", minimum=1
    )
    if state_protocol_version != 1:
        raise ConfigError("unsupported teleoperation.state_protocol_version")
    return TeleoperationConfig(
        provider=_choice(raw["provider"], ("openarm_oss",), "teleoperation.provider"),
        state_protocol_version=state_protocol_version,
        state_socket_path=state_socket_path,
        max_side_skew_s=_positive_number(raw["max_side_skew_s"], "teleoperation.max_side_skew_s"),
        rt_priority=_integer(
            raw["rt_priority"], "teleoperation.rt_priority", minimum=1, maximum=99
        ),
        startup_timeout_s=_positive_number(
            raw["startup_timeout_s"], "teleoperation.startup_timeout_s"
        ),
        shutdown_timeout_s=_positive_number(
            raw["shutdown_timeout_s"], "teleoperation.shutdown_timeout_s"
        ),
        commissioned=_boolean(raw["commissioned"], "teleoperation.commissioned"),
    )


def _parse_operator_panel(value: Any) -> OperatorPanelConfig:
    raw = _mapping(value, "operator_panel")
    _exact_keys(raw, {"bind", "port"}, "operator_panel")
    return OperatorPanelConfig(
        _text(raw["bind"], "operator_panel.bind"),
        _integer(raw["port"], "operator_panel.port", minimum=1, maximum=65_535),
    )


def _parse_camera_preview(value: Any) -> CameraPreviewConfig:
    raw = _mapping(value, "camera_preview")
    _exact_keys(
        raw,
        {
            "bind",
            "port",
            "fps",
            "jpeg_quality",
            "max_age_s",
            "bridge_socket_path",
            "startup_timeout_s",
            "shutdown_timeout_s",
        },
        "camera_preview",
    )
    bridge_socket_path = Path(_text(raw["bridge_socket_path"], "camera_preview.bridge_socket_path"))
    if not bridge_socket_path.is_absolute():
        raise ConfigError("camera_preview.bridge_socket_path must be absolute")
    return CameraPreviewConfig(
        bind=_text(raw["bind"], "camera_preview.bind"),
        port=_integer(raw["port"], "camera_preview.port", minimum=1, maximum=65_535),
        fps=_integer(raw["fps"], "camera_preview.fps", minimum=1, maximum=60),
        jpeg_quality=_integer(
            raw["jpeg_quality"], "camera_preview.jpeg_quality", minimum=1, maximum=100
        ),
        max_age_s=_positive_number(raw["max_age_s"], "camera_preview.max_age_s"),
        bridge_socket_path=bridge_socket_path,
        startup_timeout_s=_positive_number(
            raw["startup_timeout_s"], "camera_preview.startup_timeout_s"
        ),
        shutdown_timeout_s=_positive_number(
            raw["shutdown_timeout_s"], "camera_preview.shutdown_timeout_s"
        ),
    )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{label} must be a table")
    return value


def _list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} must be an array")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    _allowed_keys(value, expected, set(), label)


def _allowed_keys(
    value: Mapping[str, Any], required: set[str], optional: set[str], label: str
) -> None:
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing:
        raise ConfigError(f"{label} is missing keys: {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{label} has unknown keys: {sorted(unknown)}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError(f"{label} must be non-empty text without surrounding whitespace")
    return value


def _choice(value: Any, choices: tuple[str, ...], label: str) -> str:
    result = _text(value, label)
    if result not in choices:
        raise ConfigError(f"{label} must be one of {choices}")
    return result


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} must be a boolean")
    return value


def _integer(value: Any, label: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ConfigError(f"{label} out of range: {value}")
    return value


def _positive_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigError(f"{label} must be a finite positive number")
    return float(value)
