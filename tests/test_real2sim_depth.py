"""Offline only. Set OPENARM_RS_FACTORY and OPENARM_CAD_ROOT for other worktrees."""

import os
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from openarm_runtime.control import depth_scene as depth
from openarm_runtime.control import real2sim_runner as runner
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service

FACTORY = Path(
    os.getenv(
        "OPENARM_RS_FACTORY",
        Path.home() / ".local/state/ai-control/profiles/agy/gmail-3/.gemini/antigravity-cli/brain/"
        "d9645788-fbb3-4912-b232-d04dcd7c2772/scratch/calib_sweep/rs_factory",
    )
)


@pytest.fixture(scope="module")
def captured():
    if not FACTORY.is_dir() or not depth.RACK.is_file():
        pytest.skip("requires recorded RealSense views and printed CAD")
    frames = depth.capture_rs_scene(FACTORY)
    assert set(frames) == set(depth.ROLES)
    points = depth.fuse(frames)
    return points, depth.reconstruct(points)


def test_five_view_fit(captured, tmp_path):
    points, scene = captured
    assert scene.occupancy == (True, True, False)
    assert [(t.hole, t.color) for t in scene.tubes] == [(1, "red"), (2, "yellow")]
    np.testing.assert_allclose(scene.holes[0], [0.296, -0.067, 0.306], atol=0.002)
    np.testing.assert_allclose(np.diff(scene.holes, axis=0), [[0, 0.06, 0]] * 2, atol=0.002)
    median, p95 = depth.overlay(scene, points, tmp_path / "depth.png")
    assert median < 2.5
    assert p95 < 7


def test_standalone_and_color_independence(captured):
    points, scene = captured
    tube = depth.Tube(depth.Pose(0.30, -0.21, yaw=0.4), "white")
    p = depth.surface(tube.mesh).data[::6] @ tube.pose.rotation.T + tube.pose.xyz
    cloud = np.vstack([points[:, :3], p[p[:, 2] > depth.DESK + 0.008]])
    grey = np.full_like(cloud, 180)
    fitted = depth.reconstruct(np.c_[cloud, grey])
    assert fitted.occupancy == scene.occupancy
    (standalone,) = [t for t in fitted.tubes if t.hole is None]
    np.testing.assert_allclose(standalone.pose.xyz, tube.pose.xyz, atol=0.001)
    assert abs(np.sin(4 * (standalone.pose.yaw - 0.4))) < 0.25


def test_red_tube_with_connected_floor_returns(captured):
    points, _ = captured
    tube = depth.Tube(depth.Pose(0.30, -0.13), "red")
    p = depth.surface(tube.mesh).data[::6] + tube.pose.xyz
    p = p[p[:, 2] > depth.DESK + 0.008]
    noise = np.random.default_rng(1).uniform(
        [0.31, -0.14, depth.DESK + 0.01], [0.35, -0.12, depth.DESK + 0.021], (1200, 3)
    )
    cloud = np.vstack(
        [
            points,
            np.c_[p, np.tile([180, 22, 20], (len(p), 1))],
            np.c_[noise, np.full_like(noise, 20)],
        ]
    )
    (red,) = [t for t in depth.reconstruct(cloud).tubes if t.hole is None]
    assert red.color == "red"
    np.testing.assert_allclose(red.pose.xyz, tube.pose.xyz, atol=0.001)


@pytest.mark.parametrize("degrees", [-11, 4, 79])
def test_handle_yaw_ignores_base_and_cap(degrees):
    pose = depth.Pose(0.28, -0.128)
    yaw = np.deg2rad(degrees)
    points = depth.surface(depth.TUBE_MESH["red"]).data[::4]
    rotation = replace(pose, yaw=yaw).rotation
    fitted = depth._handle_yaw(points @ rotation.T + pose.xyz, pose)
    assert abs(np.sin(2 * (fitted - yaw))) < 0.04


def test_insert_clears_torso_at_negative_yaw():
    from openarm_runtime.control.collision import SceneCollisionChecker

    rack = depth.Pose(0.292, 0.0035, yaw=np.pi / 2)
    tubes = (
        depth.Tube(depth.Pose(0.280, -0.1276, yaw=np.deg2rad(-11)), "red"),
        depth.Tube(depth.Pose(0.292, 0.0035, 0.254, 0.1), "yellow", 2),
        depth.Tube(depth.Pose(0.292, 0.0635, 0.254, 0.35), "white", 3),
    )
    scene = depth.Scene(rack, (0.058, 0.118, 0.119), tubes)
    result = runner.verify_request(asdict(scene), 0, 1, flow=True)
    assert result.error_m < 0.001
    kin = runner.OpenArmKinematics()
    checker = SceneCollisionChecker(kinematics=kin)
    for s in result.trajectory.samples[::3]:
        assert not checker.check_state(s.q_left, s.q_right).collision
    velocities = np.stack([s.dq_right for s in result.trajectory.samples])
    assert np.max(abs(velocities)) < 1.4
    assert np.max(abs(np.diff(velocities, axis=0))) * 150 < 3.5


def test_wrist_only():
    # Optical +Z faces down, 25 cm above horizontal desk.
    d = np.full((100, 120), 0.25)
    d[30:50, 50:70] = 0.14
    k = {"fx": 130, "fy": 130, "cx": 60, "cy": 50, "coeffs": [0.0] * 5}
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[:3, 3] = [0.35, -0.2, depth.DESK + 0.25]
    pts = depth.fuse({"wrist_right": (d, np.zeros((*d.shape, 3)), k)}, wrist_to_base=T)
    assert len(pts) == 400
    np.testing.assert_allclose(pts[:, 2], depth.DESK + 0.11)


def test_physics_round_trip(captured, tmp_path):
    _, scene = captured
    place = runner.verify(scene, 0, runner.DESK_DROP)
    assert place.error_m < 0.002
    # These frames contain no desk tube: use the actual release from the first run.
    red = replace(scene.tubes[0], pose=replace(place.final, z=depth.DESK), hole=None)
    desk = replace(
        scene,
        rack=replace(place.rack, z=depth.DESK),
        tubes=(red, scene.tubes[1]),
        heights=(0.058, *scene.heights[1:]),
    )
    target = depth.Pose(*desk.holes[0, :2], depth.DESK + 0.006)
    insert = runner.verify(desk, 0, target, render=tmp_path / "transfer.png")
    assert insert.error_m < 0.001
    assert insert.final.z == pytest.approx(0.254, abs=0.0003)
    assert (tmp_path / "transfer.png").stat().st_size > 10000
    for run in [place, insert]:
        assert run.lift_m == pytest.approx(0.125, abs=0.002)
        assert 10 < run.trajectory.duration_s < 15
        q = np.stack([s.q_right for s in run.trajectory.samples])
        np.testing.assert_allclose(q[0], q[-1])
        assert np.max(abs(np.diff(q, axis=0))) < 0.01


def test_single_verified_dispatch(captured):
    _, scene = captured
    service = build_skill_service("dryrun")
    try:
        client = SkillClient(service)
        with (
            patch.object(
                service.backend, "execute_trajectory", wraps=service.backend.execute_trajectory
            ) as execute,
            patch.object(runner, "verify_request") as verify,
        ):
            verify.return_value.trajectory = runner.plan(scene.tubes[0].pose, runner.DESK_DROP)[0]
            result = client.call("real2sim_transfer", scene=asdict(scene), index=0, hole=1)
            assert result["ok"]
            execute.assert_called_once()
            assert execute.call_args.args[0] is verify.return_value.trajectory
            verify.side_effect = ValueError("No bilateral grip")
            with pytest.raises(RuntimeError, match="No bilateral grip"):
                client.call("real2sim_transfer", scene=asdict(scene), index=0, hole=1)
            execute.assert_called_once()
    finally:
        service.close()


def test_station_desk_pick_is_vertical_wide_and_settled():
    source = depth.Pose(0.28257, -0.12883, yaw=np.deg2rad(30))
    target = depth.Pose(0.28048, -0.05235, depth.DESK + 0.006)
    traj, ends = runner.transfer_motion(source, target, legacy_grasp=True)
    kin = runner.OpenArmKinematics()
    descent = traj.samples[ends["approach"] : ends["grasp"] + 1]
    xyz = np.stack([kin.forward_kinematics("right", s.q_right).position for s in descent])
    assert np.max(abs(xyz[:, :2] - source.xyz[:2])) < 1e-5
    assert np.all(np.diff(xyz[:, 2]) <= 1e-7)
    assert all(s.gripper_right == pytest.approx(0.90) for s in descent)
    pause = traj.samples[ends["grasp"] : ends["settle"] + 1]
    assert pause[-1].t_s - pause[0].t_s == pytest.approx(0.30)
    for s in pause:
        np.testing.assert_allclose(s.q_right, pause[0].q_right)
        np.testing.assert_allclose(s.dq_right, 0, atol=1e-10)
        assert s.gripper_right == pytest.approx(0.90)
    close = traj.samples[ends["settle"] : ends["clamp"] + 1]
    assert np.max(abs(np.diff([s.gripper_right for s in close]))) <= 1.875 * 0.50 / 53
    assert close[-1].gripper_right == pytest.approx(0.05)
    assert traj.samples[ends["release"]].gripper_right == pytest.approx(0.55)
    _, extraction = runner.transfer_motion(target, source, legacy_grasp=True)
    assert "settle" not in extraction
