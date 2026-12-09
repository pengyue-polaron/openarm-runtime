"""Real TaskController + native simulator process; never an SDK/CAN executable."""

import json
import os
import selectors
import subprocess
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlai_l1_runtime.configuration import load_system_config
from vlai_l1_runtime.task_runtime import FEATURES, TaskController, render_task_spec

ROOT = Path(__file__).resolve().parents[1]


def simulator():
    for path in (
        ROOT / "build/openarm-follower/vlai_l1_task_session_sim",
        ROOT / "build/task-session-safety/vlai_l1_task_session_sim",
    ):
        if path.is_file():
            return path
    pytest.skip("hardware-free vlai_l1_task_session_sim has not been built")


@pytest.mark.parametrize("suffix", ["warn ignore", "warn", "warn stop trailing", "ignore stop"])
def test_native_rejects_invalid_warning_modes_before_enable(tmp_path, suffix):
    config = load_system_config(ROOT / "configs/system/vlai_l1.toml")
    policy = json.loads((ROOT / "configs/tasks/pour_follower_control.json").read_text())
    task = SimpleNamespace(settings={"observation_max_age_s": 1.5, "producer_timeout_s": 0.5})
    lines = render_task_spec(config, policy, task).splitlines()
    assert lines[0] == "VLAI_RIGHT_FOLLOWER_TASK_V6"
    lines[-1] = " ".join(lines[-1].split()[:3]) + " " + suffix
    spec = tmp_path / "spec.txt"
    spec.write_text("\n".join(lines) + "\n")
    pose = tmp_path / "pose.txt"
    pose.write_text("0 0 0 0 0 0 0 0\n")
    result = subprocess.run(
        [str(simulator()), str(spec), str(pose)], capture_output=True, text=True, timeout=5
    )
    assert result.returncode != 0
    terminal = json.loads(result.stdout)
    assert terminal["enable_calls"] == 0
    assert terminal["command_frames"] == 0


@pytest.mark.parametrize(
    ("recorded", "torque_warn", "torque_grace"),
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
    ids=["synthetic64", "recorded32", "recorded32-torque-warn", "recorded32-torque-grace"],
)
def test_task_controller_native_process_policy_clock_then_persistent_return_hold(
    tmp_path, recorded, torque_warn, torque_grace, monkeypatch
):
    from vlai_l1_runtime.teleoperation.task_status_writer import TaskStatusWriter

    binary = simulator()
    config = load_system_config(ROOT / "configs/system/vlai_l1.toml")
    manifest = json.loads((ROOT / "configs/tasks/push-distance.json").read_text())
    policy = json.loads((ROOT / manifest["automatic_policy"]).read_text())
    if torque_warn:
        policy["torque_limit_action"] = "warn"
    if torque_grace:
        policy["torque_grace_seconds"] = 0.1
        policy["torque_hard_limit_ratio"] = 1.1
    fixture = json.loads((ROOT / "tests/fixtures/recorded_policy_20261109.json").read_text())
    initial = fixture["start_deg"] if recorded else [0.0] * 8
    action_count = 32 if recorded else 64
    task = SimpleNamespace(
        prompt="将方块向前推动10厘米",
        distance_cm=10,
        target_mass_g=None,
        target_metadata={"distance_cm": 10},
        id="offline-push-distance",
        root=tmp_path,
        start_pose=tmp_path / "pose.json",
        pose={"follower_deg": dict(zip(FEATURES, initial, strict=True))},
        expected_checkpoint={"kind": "fake-predictor-offline-only"},
        settings={
            "observation_max_age_s": 8.0,
            "producer_timeout_s": 0.5,
            "arrival_tolerance_deg": manifest["settings"]["arrival_tolerance_deg"],
        },
    )
    if torque_warn:
        task.settings.update(
            arrival_mode="settled",
            arrival_settle_seconds=0.5,
            arrival_settle_speed_deg_s=3.0,
            arrival_settle_span_deg=0.3,
            arrival_timeout_s=5.0,
        )
    calls = []

    def predict():
        offset = 32 * len(calls)
        stamp = time.monotonic_ns()
        calls.append(stamp)
        if recorded:
            return fixture["actions"], stamp
        chunk = []
        for index in range(32):
            row = initial.copy()
            row[6] = (offset + index + 1) * 0.00001
            chunk.append(row)
        return chunk, stamp

    spec = tmp_path / "task.spec"
    spec.write_text(render_task_spec(config, policy, task))
    pose = tmp_path / "initial8.txt"
    pose.write_text(" ".join(map(str, initial)))
    controller = TaskController(config, task, policy, tmp_path, predictor=predict)
    command = [str(binary), str(spec), str(pose)]
    if recorded:
        # Explicit kinematic fake feedback, not motor physics or hardware safety
        # evidence. The simulator uses the configured task feedback guards.
        command.extend(("--plant", "bounded-slew"))
    child = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    write_status = TaskStatusWriter._write

    def slow_disk(self, snapshot):
        time.sleep(0.25)  # exceeds the unchanged 100 ms feedback freshness limit
        write_status(self, snapshot)

    monkeypatch.setattr(TaskStatusWriter, "_write", slow_disk)
    status_writer = TaskStatusWriter(tmp_path)
    last_status = 0.0
    selector = selectors.DefaultSelector()
    selector.register(child.stdout, selectors.EVENT_READ)
    buffer = b""
    states = []
    commands = []
    terminal = None
    requested = False
    returned_at = None
    deadline = time.monotonic() + (45 if recorded else 15)
    try:
        while time.monotonic() < deadline:
            assert child.poll() is None, child.stderr.read().decode()
            now = time.monotonic_ns()
            if controller.phase == "ready" and not requested:
                controller.request("policy", actions=action_count)
                requested = True
            line = controller.tick(now)
            if line is not None:
                commands.append(line.split())
                child.stdin.write(line.encode())
                child.stdin.flush()
            # Same <=20ms select / os.read / newline parsing as automatic's
            # supervisor. Inference uses the real separate worker thread.
            for key, _mask in selector.select(timeout=0.02):
                chunk = os.read(key.fd, 65536)
                assert chunk, "native simulator output closed during task"
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    event = json.loads(raw)
                    if event["state"] == "task_state":
                        states.append(event)
                        controller.on_state(event)
            if time.monotonic() - last_status >= 0.1:
                status_writer.submit(controller.status())
                last_status = time.monotonic()
            assert controller.phase != "policy_rejected_hold", controller.status()
            if controller.phase == "returned_hold":
                returned_at = returned_at or time.monotonic()
                assert controller.state["desired_deg"] == initial
                if time.monotonic() - returned_at >= 2:
                    break
        else:
            pytest.fail(f"native controller integration deadline: {controller.status()}")
        assert controller.actions_sent == action_count
        assert controller.chunks_received == len(calls) == action_count // 32
        operations = [parts[4] for parts in commands]
        assert operations.count("start") == operations.count("return") == 1
        assert operations.count("target") == action_count
        assert all(float(p[5]) == 1 / 30 for p in commands if p[4] == "target")
        assert {s["owner_pid"] for s in states} == {child.pid}
        targets = {
            int(parts[1]): list(map(float, parts[6:])) for parts in commands if parts[4] == "target"
        }
        applied = {}
        for state in states:
            seq = state["applied_sequence"]
            if seq in targets and seq not in applied:
                applied[seq] = state
        assert list(applied) == list(targets), "native skipped/reordered a predicted target"
        for seq, event in applied.items():
            assert event["desired_deg"] == pytest.approx(targets[seq], abs=1e-12)
        # Model sample selection stays exact; only the motor reference is conditioned.
        for before, after in pairwise(states):
            assert (
                max(
                    abs(a - b)
                    for a, b in zip(after["reference_deg"], before["reference_deg"], strict=True)
                )
                <= 0.2000001
            )
        assert controller.state["reference_deg"] == pytest.approx(initial, abs=1e-4)
        if recorded:
            assert list(targets.values()) == fixture["actions"]
        application_times = [event["monotonic_ns"] for event in applied.values()]
        applied_span_s = (application_times[-1] - application_times[0]) / 1e9
        # Serial inference deliberately holds between chunks; the 30 Hz clock
        # remains exact within each chunk, not across inference waits.
        for offset in range(0, action_count, 32):
            times = application_times[offset : offset + 32]
            assert abs((times[-1] - times[0]) / 1e9 - (len(times) - 1) / 30) < 0.05
        assert max(event["policy_gap_count"] for event in states) == action_count // 32 - 1
        sequences = list(targets)
        for index, request_time in enumerate(calls[1:], start=1):
            previous_last = sequences[index * 32 - 1]
            assert any(
                event["phase"] == "holding"
                and event["completed_sequence"] >= previous_last
                and event["monotonic_ns"] <= request_time
                for event in states
            ), "prediction began before the previous chunk completed"
        assert not controller.shutdown_requested
        assert child.poll() is None
        assert status_writer.statistics()["maximum_write_s"] >= 0.25
        assert status_writer.statistics()["snapshots_coalesced"] > 0
        child.stdin.close()  # Explicit test teardown; EOF is a native fault.
        remainder = child.stdout.read()
        stderr = child.stderr.read().decode()
        assert child.wait(timeout=3) == 1
        for raw in (buffer + remainder).splitlines():
            event = json.loads(raw)
            if event["state"] == "simulation_terminal":
                terminal = event
        assert terminal is not None
        assert terminal["owner_pid"] == child.pid
        assert terminal["enable_calls"] == terminal["disable_calls"] == 1
        if recorded:
            assert terminal["simulated_plant"] == "kinematic_rate_limited_not_physics"
        assert "task producer EOF" in stderr
        evidence = {
            "simulation_only": True,
            "real_task_controller": True,
            "normal_completion_owner_alive": True,
            "terminal_fault_expected_from_test_stdin_eof": True,
            "native_process": terminal,
            "actions_sent": controller.actions_sent,
            "chunks_received": controller.chunks_received,
            "target_duration_s": 1 / 30,
            "applied_target_count": len(applied),
            "applied_target_span_s": applied_span_s,
            "recorded_policy_replay": recorded,
            "policy_gap_count": max(event["policy_gap_count"] for event in states),
            "return_duration_s": next(
                float(parts[5]) for parts in commands if parts[4] == "return"
            ),
            "applied_targets": [
                {
                    "sequence": seq,
                    "monotonic_ns": event["monotonic_ns"],
                    "reference_deg": event["reference_deg"],
                }
                for seq, event in applied.items()
            ],
            "returned_hold_alive_s": time.monotonic() - returned_at,
            "transit_speed_limit_deg_s": policy["maximum_reference_speed_deg_s"],
            "transit_acceleration_limit_deg_s2": policy["maximum_reference_acceleration_deg_s2"],
            "final_reference_deg": controller.state["reference_deg"],
            "feedback_events": len(states),
        }
        (tmp_path / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    finally:
        controller.close()
        selector.close()
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)
        status_writer.finish({"phase": "stopped", "active": False})


def test_parking_native_process_holds_then_returns_without_model(tmp_path, monkeypatch):
    from vlai_l1_runtime import parking_pose
    from vlai_l1_runtime.teleoperation.task_health import TaskHealthMonitor

    config = load_system_config(ROOT / "configs/system/vlai_l1.toml")
    policy = json.loads((ROOT / "configs/tasks/right_follower_control.json").read_text())
    target = [0.0, 0.0, 0.0, 0.3, 0.0, 0.0, -0.2, 0.0]
    monkeypatch.setattr(
        parking_pose,
        "load_parking_pose",
        lambda _: {"follower_deg": dict(zip(FEATURES, target, strict=True))},
    )
    task = SimpleNamespace(
        prompt="将方块向前推动10厘米",
        distance_cm=10,
        target_mass_g=None,
        target_metadata={"distance_cm": 10},
        id="parking-simulation",
        start_pose=tmp_path / "pose.json",
        pose={"follower_deg": dict.fromkeys(FEATURES, 0.0)},
        expected_checkpoint={"kind": "no-model"},
        settings={"observation_max_age_s": 8.0, "producer_timeout_s": 0.5},
    )

    def no_model():
        pytest.fail("parking must not invoke the model")

    controller = TaskController(config, task, policy, tmp_path, predictor=no_model)
    spec, initial = tmp_path / "spec.txt", tmp_path / "initial.txt"
    spec.write_text(render_task_spec(config, policy, task))
    initial.write_text(" ".join(["0"] * 8))
    child = subprocess.Popen(
        [str(simulator()), str(spec), str(initial)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    selector = selectors.DefaultSelector()
    selector.register(child.stdout, selectors.EVENT_READ)
    buffer, parked_at = b"", None
    returned = False
    deadline = time.monotonic() + 10
    # A synchronous query of this duration exceeds the native 0.5s heartbeat.
    # The worker must allow both native feedback and producer heartbeats to run.
    health = TaskHealthMonitor(lambda: time.sleep(0.6), interval_s=0.1, timeout_s=1)
    try:
        while time.monotonic() < deadline:
            health.check()
            assert child.poll() is None
            if controller.phase == "ready":
                controller.request("park")
            if controller.phase == "parked_hold":
                parked_at = parked_at or time.monotonic()
                assert controller.state["desired_deg"] == target
                assert not controller.shutdown_requested
                if time.monotonic() - parked_at > 1:
                    controller.request("finish")
                    returned = True
            if controller.phase == "returned_hold" and returned:
                assert controller.state["desired_deg"] == [0.0] * 8
                assert controller.state["owner_pid"] == child.pid
                assert controller.actions_sent == 0
                break
            line = controller.tick(time.monotonic_ns())
            if line:
                child.stdin.write(line.encode())
                child.stdin.flush()
            for key, _mask in selector.select(timeout=0.01):
                buffer += os.read(key.fd, 65536)
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    event = json.loads(raw)
                    if event["state"] == "task_state":
                        controller.on_state(event)
        else:
            pytest.fail(f"parking timed out: {controller.status()}")
        assert child.poll() is None
        assert health.maximum_check_s >= 0.6
        child.stdin.close()
        remainder = child.stdout.read()
        assert child.wait(timeout=3) == 1
        terminal = [
            json.loads(raw)
            for raw in (buffer + remainder).splitlines()
            if json.loads(raw).get("state") == "simulation_terminal"
        ][-1]
        assert terminal["enable_calls"] == terminal["disable_calls"] == 1
    finally:
        health.close()
        controller.close()
        selector.close()
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)
