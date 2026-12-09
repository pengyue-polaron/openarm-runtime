"""Parking targets must retain their physical identity and stationary evidence."""

import json
from pathlib import Path

import pytest

from vlai_l1_runtime import parking_pose
from vlai_l1_runtime.configuration import load_system_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_system_config(ROOT / "configs/system/vlai_l1.toml")


def test_saved_parking_pose_is_valid():
    pose = parking_pose.load_parking_pose(CONFIG)
    assert pose["source"] == "idle_right_follower_readonly_feedback"


def test_pouring_park_is_separate_and_rejects_wrong_task():
    from vlai_l1_runtime.task_definition import load_task

    task = load_task(CONFIG, ROOT / "configs/tasks/pour-mass-unified.json")
    assert task.parking_pose != parking_pose.parking_path(CONFIG)
    record = parking_pose.load_parking_pose(CONFIG, task.parking_pose, task_id=task.id)
    assert record["source"] == "existing_x_air_right_state_ipc"
    with pytest.raises(ValueError, match="task identity"):
        parking_pose.load_parking_pose(CONFIG, task.parking_pose, task_id="push-distance")


def test_failed_teleop_park_capture_keeps_both_saved_poses(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vlai_l1_runtime import start_pose

    path = tmp_path / "pour-park.json"
    path.write_text("old pouring park")
    shared = parking_pose.parking_path(CONFIG).read_bytes()

    def fail(*_):
        raise start_pose.PoseCaptureError("no fresh stationary feedback")

    monkeypatch.setattr(start_pose, "read_teleop_pose", fail)
    task = SimpleNamespace(id="pour-mass-unified", parking_pose=path)
    with pytest.raises(start_pose.PoseCaptureError, match="no fresh"):
        parking_pose.capture_parking_pose(CONFIG, task=task, teleop=True)
    assert path.read_text() == "old pouring park"
    assert parking_pose.parking_path(CONFIG).read_bytes() == shared


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("side", "left"),
        ("role", "leader"),
        ("position_unit", "radian"),
        ("validation_config_sha256", "wrong"),
        ("max_span_deg", 2),
        ("follower_deg", {"right_joint_1.pos": 0}),
    ],
)
def test_parking_rejects_incompatible_or_unsettled_pose(tmp_path, monkeypatch, key, value):
    pose = parking_pose.load_parking_pose(CONFIG)
    pose[key] = value
    path = tmp_path / "parking.json"
    path.write_text(json.dumps(pose))
    monkeypatch.setattr(parking_pose, "parking_path", lambda _: path)
    with pytest.raises(ValueError, match=r"mismatch|stationary limits|eight-joint order"):
        parking_pose.load_parking_pose(CONFIG)
