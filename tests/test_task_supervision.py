"""Original automatic task launch composition, with every resource call mocked."""

import io
import json
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_automatic import fake_hardware as fake_hardware

from vlai_l1_runtime import task_runtime
from vlai_l1_runtime.configuration import load_system_config
from vlai_l1_runtime.teleoperation import can_probe, lifecycle
from vlai_l1_runtime.teleoperation.automatic import run_automatic
from vlai_l1_runtime.teleoperation.feedback_capture import _require_healthy as real_require_healthy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_system_config(ROOT / "configs/system/vlai_l1.toml")
POLICY_PATH = ROOT / "configs/diagnostics/right_automatic_motion.json"


@pytest.mark.parametrize("probe_failure", [False, True])
@pytest.mark.parametrize("native_fault", [False, True])
@pytest.mark.parametrize("stopped_errors", [False, True])
def test_task_launch_uses_only_original_follower_owner_and_never_retries_enable(
    fake_hardware, monkeypatch, tmp_path, probe_failure, native_fault, stopped_errors
):
    if stopped_errors:
        fake_hardware.baseline["linkinfo"]["info_data"]["berr_counter"]["tx"] = 128
    monkeypatch.setattr(os, "chown", lambda *_, **__: None)
    monkeypatch.setattr(os, "set_blocking", lambda *_, **__: None)
    monkeypatch.setattr(signal, "signal", lambda *_, **__: None)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    monkeypatch.setattr(lifecycle, "_invoking_identity", lambda: (1000, 1000))
    probes, launches, closed = [], [], []

    def probe(config, interface, library, **kwargs):
        probes.append(interface)
        if probe_failure:
            raise RuntimeError("injected preflight failure")
        return SimpleNamespace(rounds=40)

    monkeypatch.setattr(can_probe, "probe_motor_feedback", probe)

    class Input(io.BytesIO):
        def fileno(self):
            return 456

    class Child:
        def __init__(self, command, **kwargs):
            launches.append((command, kwargs))
            self.stdout = io.BytesIO(b'{"state":"disabled"}\n')
            self.stdin = Input()
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if native_fault and self.polls <= 2 else int(native_fault)

        def wait(self, **kwargs):
            return int(native_fault)

    if native_fault:

        class Selector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def register(self, *args):
                pass

            def select(self, **kwargs):
                return [(SimpleNamespace(fd=123), None)]

        chunks = iter(
            [
                b'{"state":"disabled"}\n',
                b"FAIL motor torque:joint_7\n",
            ]
        )
        monkeypatch.setattr(selectors, "DefaultSelector", Selector)
        monkeypatch.setattr(os, "read", lambda *_: next(chunks))

    monkeypatch.setattr(subprocess, "Popen", Child)

    class Controller:
        def __init__(self, *args):
            pass

        def status(self):
            return {"phase": "returned_hold"}

        def service_request(self):
            raise AssertionError("must not schedule after native disabled")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(task_runtime, "TaskController", Controller)
    pose = tmp_path / "pose.json"
    pose.write_text(json.dumps({"follower_deg": [0] * 8}))
    task = SimpleNamespace(
        prompt="将方块向前推动10厘米",
        distance_cm=10,
        id="push-distance",
        start_pose=pose,
        expected_checkpoint={"kind": "pi0"},
        settings={"observation_max_age_s": 1, "producer_timeout_s": 0.25},
    )
    report = run_automatic(CONFIG, POLICY_PATH, tmp_path / "run", mode="task", task=task)
    assert fake_hardware.events.count("configured") == 1
    assert report["can_before"]["linkinfo"]["info_data"]["berr_counter"]["tx"] == (
        128 if stopped_errors else 0
    )
    if stopped_errors:
        assert report["startup_can_initialization"]["attempts"] == 1
    else:
        assert "startup_can_initialization" not in report
    assert probes == ["can2"]
    assert closed == [True]
    terminal = json.loads((tmp_path / "run/task-status.json").read_text())
    assert terminal["phase"] == "stopped"
    assert terminal["active"] is False
    assert terminal["disabled_verified"] == report["disabled_verified"]
    assert "status_writer_error" not in report
    if probe_failure:
        assert not launches
        assert report["status"] == "failed"
        assert "preflight failure" in report["error"]
    else:
        assert len(launches) == 1
        command, kwargs = launches[0]
        assert command[3].endswith("build/openarm-follower/vlai_l1_automatic_follower")
        assert command[5] == "task"
        assert kwargs["stdin"] == subprocess.PIPE
        assert report["disabled_verified"] is True
        assert report["status"] == ("failed" if native_fault else "passed")
        if native_fault:
            assert "motor torque:joint_7" in report["error"]
            assert "feedback stale" not in report["error"]
            assert "fallback_cleanup" not in report
        spec = (tmp_path / "run/native_spec.txt").read_text()
        assert spec.startswith("VLAI_RIGHT_FOLLOWER_TASK_V6\ncan2\n")
        assert "analysis_status" not in report


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("missing_reply", "missed response ids"),
        ("persistent_error", "txerr=128"),
        ("new_bus_error", "cumulative CAN health counters changed"),
        ("new_drop", "dropped changed"),
        ("qdisc_drop", "nonzero qdisc drops"),
        ("not_stopped", "startup CAN fault"),
        ("owner", "existing motor owner"),
        ("identity", "physical identity mismatch"),
    ],
)
def test_task_initialization_never_hides_live_faults_or_retries(
    fake_hardware, monkeypatch, tmp_path, fault, expected
):
    from vlai_l1_runtime.teleoperation import feedback_capture

    monkeypatch.setattr(os, "chown", lambda *_, **__: None)
    monkeypatch.setattr(signal, "signal", lambda *_, **__: None)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    monkeypatch.setattr(lifecycle, "_invoking_identity", lambda: (1000, 1000))
    baseline = fake_hardware.baseline
    baseline["linkinfo"]["info_data"]["berr_counter"]["tx"] = 128
    baseline["stats64"] = {side: {"errors": 0, "dropped": 0} for side in ("rx", "tx")}
    if fault == "not_stopped":
        baseline["linkinfo"]["info_data"]["state"] = "ERROR-PASSIVE"

    def refuse(*_):
        raise RuntimeError(expected)

    if fault == "owner":
        monkeypatch.setattr(lifecycle, "_require_exclusive_control", refuse)
    elif fault == "identity":
        monkeypatch.setattr(lifecycle, "_require_can_identity", refuse)

    def configure(*_):
        fake_hardware.events.append("configured")
        data = baseline["linkinfo"]["info_data"]
        data["state"] = "ERROR-ACTIVE"
        data["berr_counter"]["tx"] = 128 if fault == "persistent_error" else 0
        if fault == "new_bus_error":
            baseline["linkinfo"]["info_xstats"]["bus_off"] += 1
        if fault == "new_drop":
            baseline["stats64"]["tx"]["dropped"] += 1

    monkeypatch.setattr(lifecycle, "_configure_can", configure)
    monkeypatch.setattr(lifecycle, "_qdisc_drops", lambda _: int(fault == "qdisc_drop"))
    monkeypatch.setattr(feedback_capture, "_require_healthy", real_require_healthy)
    probes = []

    def probe(*_, **kwargs):
        probes.append(True)
        kwargs["check_health"]()
        raise RuntimeError("missed response ids: 0x011, 0x012")

    monkeypatch.setattr(can_probe, "probe_motor_feedback", probe)

    class Controller:
        def __init__(self, *_):
            pass

        def status(self):
            return {"phase": "starting"}

        def close(self):
            pass

    monkeypatch.setattr(task_runtime, "TaskController", Controller)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("native must not start"))
    pose = tmp_path / "pose.json"
    pose.write_text(json.dumps({"follower_deg": [0] * 8}))
    task = SimpleNamespace(
        id="pour-mass-unified",
        start_pose=pose,
        expected_checkpoint={"kind": "unified"},
        settings={"observation_max_age_s": 1.5, "producer_timeout_s": 0.5},
    )
    report = run_automatic(CONFIG, POLICY_PATH, tmp_path / "run", mode="task", task=task)
    assert report["status"] == "failed"
    assert expected in report["error"]
    configured = fault not in ("owner", "identity", "not_stopped")
    assert fake_hardware.events.count("configured") == int(configured)
    assert fake_hardware.events.count("down") == int(configured)
    assert len(probes) == int(fault == "missing_reply")
    assert "fallback_cleanup" not in report
