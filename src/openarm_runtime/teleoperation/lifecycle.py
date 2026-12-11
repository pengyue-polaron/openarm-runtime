"""Read-only CAN link health and physical USB identity helpers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..configuration import SystemConfig


@dataclass(frozen=True)
class _CanLinkHealth:
    interface: str
    parentdev: str
    state: str
    txerr: int
    rxerr: int

    @property
    def healthy(self) -> bool:
        return self.state == "ERROR-ACTIVE" and self.txerr == 0 and self.rxerr == 0

    def detail(self) -> str:
        return (
            f"{self.interface} parent={self.parentdev} state={self.state} "
            f"txerr={self.txerr} rxerr={self.rxerr}"
        )


def _decode_can_health(interface: str, payload: str) -> _CanLinkHealth:
    try:
        entries = json.loads(payload)
        if len(entries) != 1:
            raise ValueError("expected exactly one CAN link")
        entry = entries[0]
        data = entry["linkinfo"]["info_data"]
        errors = data["berr_counter"]
        parentdev = entry["parentdev"]
        state = data["state"]
        txerr = errors["tx"]
        rxerr = errors["rx"]
        if (
            not isinstance(parentdev, str)
            or not isinstance(state, str)
            or not isinstance(txerr, int)
            or not isinstance(rxerr, int)
        ):
            raise TypeError("CAN health fields have invalid types")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot decode {interface} CAN health") from exc
    return _CanLinkHealth(interface, parentdev, state, txerr, rxerr)


def _read_can_health(interface: str) -> _CanLinkHealth:
    result = subprocess.run(
        ("ip", "-j", "-details", "-statistics", "link", "show", "dev", interface),
        check=True,
        capture_output=True,
        text=True,
        start_new_session=True,
    )
    return _decode_can_health(interface, result.stdout)


def _decode_link_is_up(interface: str, payload: str) -> bool:
    try:
        entries = json.loads(payload)
        if len(entries) != 1:
            raise ValueError("expected exactly one network link")
        flags = entries[0]["flags"]
        if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
            raise TypeError("network link flags have invalid types")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot decode {interface} administrative state") from exc
    return "UP" in flags


def _read_link_is_up(interface: str) -> bool:
    result = subprocess.run(
        ("ip", "-j", "link", "show", "dev", interface),
        check=True,
        capture_output=True,
        text=True,
        start_new_session=True,
    )
    return _decode_link_is_up(interface, result.stdout)


def _configured_parentdev(config: SystemConfig, interface: str) -> str:
    matches = [
        endpoint.parentdev for endpoint in config.can.endpoints if endpoint.interface == interface
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{interface} is not a unique tracked CAN endpoint")
    return matches[0]


def _require_can_identity(
    config: SystemConfig,
    interface: str,
    *,
    sysfs_root: Path = Path("/sys"),
) -> str:
    expected = _configured_parentdev(config, interface)
    device_link = sysfs_root / "class/net" / interface / "device"
    try:
        device = device_link.resolve(strict=True)
        driver = (device / "driver").resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"cannot resolve {interface} physical identity") from exc
    if device.name != expected:
        raise RuntimeError(
            f"{interface} USB identity mismatch: expected {expected}, found {device.name}"
        )
    if driver.name != "peak_usb":
        raise RuntimeError(f"{interface} driver mismatch: expected peak_usb, found {driver.name}")
    return expected
