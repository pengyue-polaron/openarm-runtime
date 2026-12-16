"""Real JPEG observations, dryrun skills and free-body physics. No station services."""

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import real2sim_runner as r
from openarm_runtime.control.hover_insertion import HoverInsertion, center_pick, correction
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service
from openarm_runtime.control.tube_alignment import Observation, TubeFitter


@pytest.fixture(scope="module")
def replay():
    local = d.ROOT / "scans/task1_take2_20261215"
    two = Path(
        os.getenv(
            "OPENARM_TAKE2", local if local.is_dir() else Path.home() / "scans/task1_take2_20261215"
        )
    )
    raw = two / "raw" if (two / "raw").exists() else Path("data/recordings")
    if not (two / "check.log").exists() or not (raw / "task1_tube_7cam_v2").exists():
        pytest.skip("Requires Task 1 Take 2 raw recording")
    path = raw / "task1_tube_7cam_v2/52e53b248fb548b8826961a67801a38b"
    data = json.loads(
        (two / "check.log").read_text().split("Verified request ")[1].splitlines()[0]
    )["scene"]
    scene = d.Scene(
        d.Pose(**data["rack"]),
        data["heights"],
        tuple(d.Tube(d.Pose(**t["pose"]), t["color"], t["hole"]) for t in data["tubes"]),
    )
    rows = [json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()]

    def views(i):
        images = {}
        with (path / "frames.bin").open("rb") as file:
            for role in d.ROLES:
                a, b, *_ = rows[i]["images"]["observation.images." + role]
                file.seek(a)
                images[role] = cv2.imdecode(np.frombuffer(file.read(b), np.uint8), 1)[:, :, ::-1]
        return images

    refs = [views(i) for i in [0, 20, 50, 100]]
    fitter = TubeFitter(
        json.loads((two / "parked/role_factory_calibration.json").read_text()),
        scene.holes[0] * 1000,
        refs,
    )
    return fitter, views, scene, refs, rows


def test_closing_and_lift(replay):
    fit, views, scene, refs, rows = replay
    src = scene.tubes[0].pose
    pick = center_pick(fit, refs, src)
    np.testing.assert_allclose((pick.xyz - src.xyz) * 1000, [-0.38, -4.43, 0], atol=0.2)
    kin = r.OpenArmKinematics()
    for i, tilt in [
        (115, 2.53),
        (120, 2.36),
        (134, 1.41),
        (136, 4.73),
        (140, 5.30),
        (145, 6.4),
        (150, 13.9),
        (157, 16.69),
        (175, 14.65),
    ]:
        q = np.deg2rad(rows[i]["action"][8:15])
        seed = kin.forward_kinematics("right", q).position * 1000 - fit.hole - [0, 0, 106]
        obs = fit.fit(views(i), [*seed, -2, 5, 22])
        if i == 120:
            np.testing.assert_allclose(obs.bottom, [-7.28, -99.16, -56.71], atol=0.2)
        assert np.linalg.norm(obs.tilt) == pytest.approx(tilt, abs=0.25)


@pytest.mark.parametrize(
    ("frame", "bottom", "tilt"),
    [(205, [-10.46, -1.53, 66.19], [-3.70, 14.58]), (230, [-12.93, -1.55, 3.09], [-3.52, 12.53])],
)
def test_replay(replay, frame, bottom, tilt):
    fit, views, _, _, _ = replay
    obs = fit.fit(views(frame))
    np.testing.assert_allclose(obs.bottom, bottom, atol=0.15)
    np.testing.assert_allclose(obs.tilt, tilt, atol=0.15)
    assert obs.residual < 1.2
    pose = r.PoseSE3((fit.hole + np.array([0, 0, 102 + bottom[2]])) * 0.001, np.eye(3))
    next_pose = correction(pose, obs, fit.hole, 0)
    np.testing.assert_allclose(
        Rotation.from_matrix(next_pose.rotation).as_rotvec(degrees=True),
        [-tilt[0], -tilt[1], 0],
        atol=0.15,
    )
    lever = obs.bottom + fit.hole - 1000 * pose.position
    new_bottom = next_pose.rotation @ lever + 1000 * next_pose.position - fit.hole
    np.testing.assert_allclose(new_bottom, obs.bottom * [0.15, 0.15, 1], atol=0.01)


def test_travel_limits_and_missing_object(replay):
    fit, views, *_ = replay
    pose = r.PoseSE3(np.zeros(3), np.eye(3))
    for travel, expected in ((0, 20), (23, 12), (35, 0)):
        o = Observation(np.array([50.0, 50.0, 0.0]), np.zeros(2), 0, 0)
        p = correction(pose, o, np.zeros(3), travel)
        assert np.linalg.norm(p.position) * 1000 == pytest.approx(expected)
    images = views(230)
    images["agent"][:] = 0
    with pytest.raises(ValueError, match="No red"):
        fit.fit(images)


def test_real_replay_dryrun(replay):
    fitter, views, scene, refs, _ = replay
    pick = center_pick(fitter, refs, scene.tubes[0].pose)
    scene = replace(scene, tubes=(d.Tube(pick, "red"), *scene.tubes[1:]))
    args = {"scene": asdict(scene), "index": 0, "hole": 1, "hover": True}
    verified = r.verify_request(**args)
    assert verified.lift_m >= 0.115
    assert verified.error_m < 0.001
    assert verified.peak_rack_xy_m < 0.002
    controller = HoverInsertion(scene, 0, fitter, None, None)
    controller.prepare(verified)
    assert len(controller.exit_path(controller.start, controller.pose)) == 4
    service = build_skill_service("dryrun")
    client = SkillClient(service)
    try:
        with patch.object(r, "verify_request", return_value=verified):
            key = client.call("prepare_real2sim", **args)["plan_id"]
        client.call("run_prepared", plan_id=key, stage="ready")
        client.call("run_prepared", plan_id=key, stage="transfer")
        np.testing.assert_allclose(service.backend.get_state().q_right, controller.start.q_right)
        # Rebase the observed pose to hover height. Later readings model rigid following.
        obs = replace(fitter.fit(views(230)), bottom=np.array([-12.93, -1.55, 20]))
        initial = controller.pose

        def observe(i):
            rot = controller.pose.rotation @ initial.rotation.T
            bottom = (
                rot @ (obs.bottom + fitter.hole - 1000 * initial.position)
                + controller.pose.position * 1000
                - fitter.hole
            )
            axis = rot @ Rotation.from_rotvec([*obs.tilt, 0], degrees=True).as_matrix()
            tilt = Rotation.from_matrix(axis).as_rotvec(degrees=True)[:2]
            return replace(obs, bottom=bottom, tilt=tilt)

        final = controller.align(client, observe)
        assert final.aligned
        np.testing.assert_allclose(final.bottom, [-0.291, -0.035, 20], atol=0.01)
        parts = controller.exit_path(controller.start, controller.pose)
        np.testing.assert_allclose(
            [motion.samples[-1].gripper_right for _, _, motion in parts], [0.05, 0.32, 0.32, 0.90]
        )
        assert parts[2][0].position[2] - parts[1][0].position[2] > 0.114
        for target, speed, motion in parts:
            controller.send(client, target, speed, motion)
            np.testing.assert_allclose(
                service.backend.get_state().q_right, motion.samples[-1].q_right, atol=1e-6
            )
        assert client.call("go_ready", speed_scale=0.85)["ok"]
    finally:
        service.close()


def test_free_body_disturbance(replay):
    """Inject a Take-2-scale tilt, then use measured MuJoCo poses as feedback."""
    fit, _, scene, refs, _ = replay
    pick = center_pick(fit, refs, scene.tubes[0].pose)
    scene = replace(scene, tubes=(d.Tube(pick, "red"), *scene.tubes[1:]))
    controller = HoverInsertion(scene, 0, fit, None, None)
    goal = d.Pose(*scene.holes[0, :2], d.DESK + 0.006)
    traj, ends = r.plan(pick, goal, desk_pick=True, hover=True)
    twin = r.MuJoCoSimTwin(scene_xml=r.scene_xml(scene, free_rack=True))
    samples = []

    def apply(part):
        controller.check_props(part)
        for p in part:
            twin.command_side("right", p.q_right, p.gripper_right, dq_rad_s=p.dq_right)
            twin.step()
            samples.append(replace(p, t_s=len(samples) / 150))

    def observe():
        tube = twin.data.body("tube0")
        axis = tube.xmat.reshape(3, 3)[:, 2]
        tilt = Rotation.align_vectors([axis], [[0, 0, 1]])[0].as_rotvec(degrees=True)
        return Observation(tube.xpos * 1000 - fit.hole, tilt[:2], 0, 0)

    def fk():
        return controller.kin.forward_kinematics("right", samples[-1].q_right)

    apply(traj.samples[: ends["hover"] + 1])
    pose = fk()
    rotation = Rotation.from_rotvec([-3.5, 12.53, 0], degrees=True)
    upset = r.PoseSE3(
        pose.position + np.array([0.010, 0.004, 0]), rotation.as_matrix() @ pose.rotation
    )
    apply(controller.stroke(samples[-1], upset, r.CLAMP, 0.75).samples)
    obs = observe()
    assert np.linalg.norm(obs.tilt) > 12
    assert np.linalg.norm(obs.bottom[:2]) > 10
    travel = 0
    for _ in range(3):
        target = correction(fk(), obs, fit.hole, travel)
        travel += np.linalg.norm(target.position[:2] - fk().position[:2]) * 1000
        apply(controller.stroke(samples[-1], target, r.CLAMP, 0.75).samples)
        obs = observe()
        if obs.aligned:
            break
    assert obs.aligned
    assert travel <= 35
    ends["hover"] = len(samples) - 1
    for _, _, part in controller.exit_path(samples[-1], fk()):
        apply(part.samples)
    assert np.min([p.q_right[6] for p in samples]) >= np.deg2rad(-55)
    # Replay all samples through the bilateral, lift, free rack and seating checks.
    result = r.verify(
        scene, 0, goal, motion=(replace(traj, samples=samples, duration_s=samples[-1].t_s), ends)
    )
    assert result.error_m < 0.001
    assert result.lift_m >= 0.115


def test_three_steps_even_if_alignment_stalls():
    from types import SimpleNamespace
    from unittest.mock import Mock

    ctrl = HoverInsertion.__new__(HoverInsertion)
    ctrl.fitter = SimpleNamespace(hole=np.zeros(3))
    ctrl.pose = r.PoseSE3(np.array([0.0, 0.0, 0.12]), np.eye(3))
    ctrl.start = None
    obs = Observation(np.array([8.0, 0.0, 20.0]), np.zeros(2), 0, 0)
    readings = Mock(return_value=obs)
    with patch.object(ctrl, "stroke"), patch.object(ctrl, "send") as send:
        assert ctrl.align(None, readings) is obs
        assert send.call_count == 3
        assert readings.call_count == 4
        assert not replace(obs, bottom=np.zeros(3), tilt=np.array([0.0, 2.5])).aligned


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import task1_take3

    return task1_take3


def test_parked_cli_with_saved_rgbd(replay, tmp_path, launcher):
    from openarm_runtime.control import hover_insertion as hover

    t = launcher

    _, _, _, refs, _ = replay
    local = d.ROOT / "scans/task1_take2_20261215"
    old = (
        Path(
            os.getenv(
                "OPENARM_TAKE2",
                local if local.is_dir() else Path.home() / "scans/task1_take2_20261215",
            )
        )
        / "parked"
    )
    frames = d.capture_rs_scene(old)
    with (
        patch.object(r, "capture_with_handoff", return_value=frames),
        patch.object(r, "check_recording"),
        patch.object(hover, "RawCameraBridgeClient"),
        patch.object(hover, "capture", side_effect=refs),
    ):
        parked = r.main(
            [
                *t.COMMON,
                "--live-calibration",
                str(old / "role_factory_calibration.json"),
                "--handoff-cameras",
                "--check-recording",
                "--save-scan",
                str(tmp_path / "parked"),
            ]
        )
    assert parked.request["hover"]
    assert parked.alignment.pose.position[2] == pytest.approx(0.428, abs=0.00001)
    assert (tmp_path / "parked/verify.png").is_file()
    assert all((tmp_path / f"parked/rim_{role}.png").is_file() for role in d.ROLES)


def test_export_quality_gate(tmp_path, launcher):
    t = launcher

    cfg = t.load_collection_config(t.PROFILE)
    health = {
        "camera_sequence_gaps": dict.fromkeys(cfg.record_camera_roles, 0),
        "max_state_action_skew_ns": 49999999,
        "max_robot_camera_skew_ns": 40000000,
    }
    episode = {
        "episode_health": health,
        "status": "finalized",
        "disposition": "save",
        "automatic_export": False,
        "experiment": t.NAME,
        "fps": 30,
        "sampled_frames": 123,
        "camera_roles": cfg.record_camera_roles,
    }
    path = tmp_path / "episode.json"
    path.write_text(json.dumps(episode))
    assert t.validate_episode(cfg, tmp_path) == 123
    health["max_robot_camera_skew_ns"] = 50000000
    path.write_text(json.dumps(episode))
    with pytest.raises(RuntimeError, match="Skew"):
        t.validate_episode(cfg, tmp_path)
    health["camera_sequence_gaps"]["agent"] = 1
    path.write_text(json.dumps(episode))
    with pytest.raises(RuntimeError, match="Frame gaps"):
        t.validate_episode(cfg, tmp_path)
