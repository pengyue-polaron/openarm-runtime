"""Offline unit tests for the OpenArm OSS drop-in runtime in vlai-l1-runtime."""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from pathlib import Path

import pytest
from legacy_bimanual import config as legacy_bimanual_config

from vlai_l1_runtime.collection.configuration import load_collection_config
from vlai_l1_runtime.collection.live import LiveCollectionSource
from vlai_l1_runtime.collection.managed import (
    ManagedXAirRuntimes,
    default_runtime_factory,
)
from vlai_l1_runtime.collection.schema import (
    FT_WRENCH_KEY,
    SCALE_WEIGHT_KEY,
    canonical_dataset_contract,
)
from vlai_l1_runtime.teleoperation import openarm_oss
from vlai_l1_runtime.teleoperation.can_probe import (
    decode_damiao_state,
    encode_damiao_refresh_frame,
)
from vlai_l1_runtime.teleoperation.lifecycle import _find_competing_control
from vlai_l1_runtime.teleoperation.openarm_bimanual_policy import (
    OpenArmBimanualPolicyClient,
    encode_oap1_packet,
)
from vlai_l1_runtime.teleoperation.openarm_oss import (
    ManagedOpenArmRuntime,
    _can_interfaces_for_sides,
    _side_flag,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_BOTH = legacy_bimanual_config()
CONFIG_RIGHT = load_collection_config(REPO_ROOT / "configs/collection/right_only.toml")


def test_default_runtime_factory_prefers_openarm_oss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLAI_TELEOP_BACKEND", raising=False)
    assert default_runtime_factory() is ManagedOpenArmRuntime
    monkeypatch.setenv("VLAI_TELEOP_BACKEND", "openarm_oss")
    assert default_runtime_factory() is ManagedOpenArmRuntime
    monkeypatch.setenv("VLAI_TELEOP_BACKEND", "xair")
    assert default_runtime_factory() is ManagedXAirRuntimes


def test_side_and_can_mapping() -> None:
    assert _side_flag(("left", "right")) == "both"
    assert _side_flag(("left",)) == "left"
    assert _side_flag(("right",)) == "right"
    assert _can_interfaces_for_sides(("left", "right")) == ("can0", "can1", "can2", "can3")
    assert _can_interfaces_for_sides(("left",)) == ("can1", "can3")
    assert _can_interfaces_for_sides(("right",)) == ("can0", "can2")
    with pytest.raises(ValueError, match="unsupported teleoperation sides"):
        _side_flag(("middle",))


def test_build_command_flags_and_no_right_ft(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLAI_OPENARM_NO_RIGHT_FT", raising=False)
    rt = ManagedOpenArmRuntime(CONFIG_BOTH, home_first=True, park_on_exit=True)
    cmd = rt._build_command()
    assert "--side" in cmd
    assert cmd[cmd.index("--side") + 1] == "both"
    assert "--mode" in cmd
    assert cmd[cmd.index("--mode") + 1] == "teleop"
    assert "--home-first" in cmd
    assert "--park-on-exit" in cmd
    assert "--no-right-ft" not in cmd
    assert "--vl1s-socket" in cmd
    assert "--control-socket" in cmd
    assert "--rt-priority" in cmd
    assert cmd[cmd.index("--rt-priority") + 1] == str(CONFIG_BOTH.system.teleoperation.rt_priority)

    monkeypatch.setenv("VLAI_OPENARM_NO_RIGHT_FT", "1")
    rt_right = ManagedOpenArmRuntime(CONFIG_RIGHT, home_first=False, park_on_exit=False)
    cmd_right = rt_right._build_command()
    assert cmd_right[cmd_right.index("--side") + 1] == "right"
    assert "--home-first" not in cmd_right
    assert "--park-on-exit" not in cmd_right
    assert "--no-right-ft" in cmd_right


def test_adjust_position_unix_socket_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock_path = tmp_path / "openarm-control.sock"
    monkeypatch.setattr(openarm_oss, "CONTROL_SOCKET_PATH", sock_path)
    received: list[str] = []

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)

    def serve_once() -> None:
        conn, _ = server.accept()
        with conn:
            data = conn.recv(256).decode("utf-8")
            received.append(data)
            conn.sendall(b"OK\n")

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()

    class _FakeProc:
        def poll(self) -> None:
            return None

    class _FakeReceiver:
        def __init__(self) -> None:
            self.reset_called = False

        def reset_pairing(self) -> None:
            self.reset_called = True

        def receive(self, *, timeout_s: float) -> dict[str, float]:
            assert timeout_s > 0
            return {"ok": time.monotonic()}

    rt = ManagedOpenArmRuntime(CONFIG_BOTH)
    rt._process = _FakeProc()  # type: ignore[assignment]
    receiver = _FakeReceiver()
    rt.adjust_position(receiver)  # type: ignore[arg-type]

    thread.join(timeout=2.0)
    server.close()
    assert received == ["ADJUST_POSITION\n"]
    assert receiver.reset_called is True


def test_lifecycle_detects_openarm_unified_as_competing_control() -> None:
    commands = (("/home/nvidia/openarm-oss/install/bin/openarm_unified_150hz", "--side", "both"),)
    found = _find_competing_control(("can0", "can2"), commands)
    assert found is not None
    assert "openarm_unified_150hz" in found


def test_stop_raises_on_nonzero_exit() -> None:
    class _FailedProc:
        returncode = 1

        def poll(self) -> int:
            return 1

    rt = ManagedOpenArmRuntime(CONFIG_BOTH)
    rt._process = _FailedProc()  # type: ignore[assignment]
    rt._output.append("FAIL: disable verification incomplete")
    with pytest.raises(RuntimeError, match="did not verify clean disable"):
        rt._stop(raise_on_error=True)


def test_pure_socketcan_damiao_refresh_and_decode() -> None:
    frame_fd = encode_damiao_refresh_frame(0x03, can_fd=True)
    assert len(frame_fd) == 72
    can_id, length, flags = struct.unpack_from("=IBB", frame_fd, 0)
    assert can_id == 0x7FF
    assert length == 8
    assert flags == 0x01
    assert frame_fd[8:16] == bytes((0x03, 0x00, 0xCC, 0, 0, 0, 0, 0))

    frame_classic = encode_damiao_refresh_frame(0x08, can_fd=False)
    assert len(frame_classic) == 16
    assert frame_classic[8:16] == bytes((0x08, 0x00, 0xCC, 0, 0, 0, 0, 0))

    # Mid-scale raw values (p=32768 -> ~0 rad, v=2048 -> ~0, t=2048 -> ~0)
    payload = bytes((0x01, 0x80, 0x00, 0x80, 0x08, 0x00, 28, 30))
    pos, vel, tau = decode_damiao_state("DM4340", payload)
    assert math.isclose(pos, 0.0, abs_tol=1e-3)
    assert math.isclose(vel, 0.0, abs_tol=1e-2)
    assert math.isclose(tau, 0.0, abs_tol=2e-2)


def test_bimanual_policy_oap1_client_roundtrip(tmp_path: Path) -> None:
    sock_path = tmp_path / "openarm-policy.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    server.bind(str(sock_path))
    server.settimeout(2.0)
    try:
        pkt = encode_oap1_packet("left", 1, [0.1] * 8)
        assert len(pkt) == 152
        with OpenArmBimanualPolicyClient(sock_path) as client:
            s_left, s_right = client.send_bimanual_degrees([10.0] * 8, [-15.0] * 8)
            assert (s_left, s_right) == (1, 1)
        raw_left = server.recv(256)
        raw_right = server.recv(256)
        assert len(raw_left) == 152
        assert len(raw_right) == 152
        hdr_l = struct.unpack_from("<4sHBBQQ", raw_left, 0)
        hdr_r = struct.unpack_from("<4sHBBQQ", raw_right, 0)
        assert hdr_l[:4] == (b"OAP1", 1, 0, 0)
        assert hdr_r[:4] == (b"OAP1", 1, 1, 0)
        q_l = struct.unpack_from("<8d", raw_left, 24)
        q_r = struct.unpack_from("<8d", raw_right, 24)
        assert math.isclose(math.degrees(q_l[0]), 10.0, abs_tol=1e-6)
        assert math.isclose(math.degrees(q_r[7]), -15.0, abs_tol=1e-6)
    finally:
        server.close()


def test_optional_ft_and_scale_decoupling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLAI_COLLECT_NO_FT", "1")
    monkeypatch.setenv("VLAI_COLLECT_NO_SCALE", "1")
    cfg = load_collection_config(REPO_ROOT / "configs/collection/right_only.toml")
    assert cfg.record_ft is False
    assert cfg.record_scale is False

    features = canonical_dataset_contract(cfg).features()
    assert FT_WRENCH_KEY not in features
    assert SCALE_WEIGHT_KEY not in features
    assert "observation.state" in features
    assert "action" in features

    class _DummySource:
        def __enter__(self) -> _DummySource:
            return self

        def __exit__(self, *_a) -> None:
            return None

    class _ForbiddenSensor:
        def __enter__(self) -> _ForbiddenSensor:
            raise AssertionError("disabled optional sensor must not be opened")

        def __exit__(self, *_a) -> None:
            return None

    live = LiveCollectionSource(
        cfg,
        state_source=_DummySource(),  # type: ignore[arg-type]
        camera_source=_DummySource(),  # type: ignore[arg-type]
        ft_source=_ForbiddenSensor(),  # type: ignore[arg-type]
        scale_source=_ForbiddenSensor(),  # type: ignore[arg-type]
    )
    with live:
        assert live._ft_source is None
        assert live._scale_source is None
