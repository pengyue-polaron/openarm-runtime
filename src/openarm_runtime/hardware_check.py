"""Passive inventory for the selected OpenArm collection hardware."""

from __future__ import annotations

import subprocess
from pathlib import Path

from embodied_ops import CheckResult, finish_checks

from .collection.configuration import CollectionConfig
from .teleoperation.lifecycle import _read_can_health, _require_can_identity

HardwareCheck = CheckResult


def inspect_hardware(config: CollectionConfig) -> tuple[HardwareCheck, ...]:
    """Inspect configured devices without opening CAN or camera streams."""

    checks: list[HardwareCheck] = []
    selected_sides = set(config.teleoperation_sides)
    for endpoint in config.system.can.endpoints:
        if endpoint.side not in selected_sides:
            continue
        try:
            parent = _require_can_identity(config.system, endpoint.interface)
            health = _read_can_health(endpoint.interface)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            checks.append(
                HardwareCheck(
                    f"{endpoint.side}_{endpoint.role}_can",
                    "FAIL",
                    str(exc),
                )
            )
            continue
        bus_active = health.state == "ERROR-ACTIVE"
        if bus_active and health.txerr < 16 and health.rxerr < 16:
            level = "PASS"
        elif bus_active and health.txerr < 96 and health.rxerr < 96:
            level = "WARN"
        else:
            level = "FAIL"
        checks.append(
            HardwareCheck(
                f"{endpoint.side}_{endpoint.role}_can",
                level,
                f"{endpoint.interface} parent={parent} state={health.state} "
                f"txerr={health.txerr} rxerr={health.rxerr}",
            )
        )

    by_id = Path("/dev/v4l/by-id")
    entries = tuple(by_id.glob("*")) if by_id.is_dir() else ()
    for stream in config.recording_camera_streams:
        device_id = stream.device_id or ""
        matches = tuple(path for path in entries if device_id and device_id in path.name)
        checks.append(
            HardwareCheck(
                f"camera_{stream.role}",
                "PASS" if matches else "FAIL",
                (
                    f"{device_id} -> {', '.join(str(path) for path in matches)}"
                    if matches
                    else f"configured device {device_id or '<unset>'} is not enumerated"
                ),
            )
        )

    if config.system.ft_sensor.enabled:
        ft_present = config.system.ft_sensor.port.exists()
        checks.append(
            HardwareCheck(
                "ft_sensor",
                "PASS" if ft_present else "WARN",
                str(config.system.ft_sensor.port)
                if ft_present
                else f"enabled in config but missing: {config.system.ft_sensor.port}",
            )
        )
    else:
        checks.append(HardwareCheck("ft_sensor", "PASS", "disabled in openarm.toml"))

    if config.system.scale.enabled:
        scale_present = config.system.scale.port.exists()
        checks.append(
            HardwareCheck(
                "scale",
                "PASS" if scale_present else "WARN",
                str(config.system.scale.port)
                if scale_present
                else f"enabled in config but missing: {config.system.scale.port}",
            )
        )
    else:
        checks.append(HardwareCheck("scale", "PASS", "disabled in openarm.toml"))
    return tuple(checks)


def print_hardware_report(checks: tuple[HardwareCheck, ...], *, json_output: bool) -> int:
    return finish_checks(checks, json_output=json_output)
