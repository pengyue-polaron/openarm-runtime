"""Offline camera roundtrip and separation of perceived and physical scenes."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")

from openarm_runtime.control.depth_scene import DESK, Pose
from openarm_runtime.control.real2sim_runner import transfer_motion, verify
from openarm_runtime.control.virtual_scan import (
    LAYOUTS,
    build,
    estimate,
    scan,
    tubes,
    unproject,
)


@pytest.mark.parametrize("task", LAYOUTS)
def test_depth_to_layout(task):
    truth = {
        k: replace(v, x=v.x + 0.012, y=v.y - 0.010, yaw=v.yaw + 0.08)
        for k, v in LAYOUTS[task].items()
    }
    obs = scan(task, build(task, truth), np.random.default_rng(99), 0.5)
    cloud = unproject(obs["depth_mm"], obs["world_from_camera"], obs["focal_px"])
    seen = estimate(task, cloud)
    for name, p in truth.items():
        assert np.linalg.norm(seen[name].xyz - p.xyz) < 0.002
        if task != "pour":
            assert abs(seen[name].yaw - p.yaw) < np.deg2rad(2)


def test_wrong_physical_pickup_does_not_replan():
    poses = LAYOUTS["insert"]
    expected = tubes(poses)
    goal = Pose(*expected.holes[0, :2], DESK + 0.006)
    motion = transfer_motion(poses["red"], goal, flow=True)
    verify(expected, 0, goal, flow=True, motion=motion)
    actual = tubes(dict(poses, red=replace(poses["red"], x=0.4)))
    with pytest.raises(ValueError, match="No bilateral grip"):
        verify(actual, 0, goal, flow=True, motion=motion)
