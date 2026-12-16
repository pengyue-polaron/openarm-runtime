from dataclasses import asdict

import numpy as np
import pytest

from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import hybrid
from openarm_runtime.control import real2sim_runner as run
from openarm_runtime.control import side_transfer as side
from openarm_runtime.control import steep_transfer as steep
from openarm_runtime.control.skill_server import _verify_transfer
from openarm_runtime.control.tube_alignment import Observation


@pytest.mark.parametrize("index", [0, 1])
def test_hybrid(index):
    rack = d.Pose(0.26498, 0.01402, yaw=1.66173)
    tubes = [
        d.Tube(d.Pose(*xy[:2], 0.254, np.radians(yaw)), color, i)
        for i, (xy, color, yaw) in enumerate(
            zip(d.hole_centers(rack), ("red", "yellow", "white"), (22, 42, 30), strict=True), 1
        )
    ]
    source = d.Pose(*steep.SPOTS[0], yaw=np.radians(25))
    tubes[index] = d.Tube(source, tubes[index].color)
    scene = d.Scene(rack, tuple(0.058 if i == index else 0.12 for i in range(3)), tuple(tubes))
    args = {
        "scene": asdict(scene),
        "index": index,
        "hole": index + 1,
        "hybrid": True,
        "hover": True,
        "grasp_z_m": 0.096,
        "pinch_tilt_deg": 80,
        "clamp_frac": 0.05,
    }
    with pytest.raises(ValueError, match="guarded side"):
        run.verify_request(**{**args, "clamp_frac": 0.03})
    with pytest.raises(ValueError, match="guarded side"):
        run.verify_request(**{**args, "pinch_tilt_deg": 35})
    start = _verify_transfer(args).samples[-1]
    pose = side.KIN.forward_kinematics("right", start.q_right)
    assert start.gripper_right == pytest.approx(0.90)
    assert pose.position[2] == pytest.approx(0.344, abs=1e-6)
    target = d.Pose(*scene.holes[index, :2], 0.254)
    parts = list(side.pickup(start, pose, target, index == 1))
    assert all(m.samples[-1].gripper_right == pytest.approx(0.05) for *_, m in parts)
    _, _top, _, motion = parts[-1]
    low = run.PoseSE3(target.xyz + np.array([0, 0, 0.1543]), side.orientation(25))
    start = side.stroke(
        motion.samples[-1], low, 0.05, 0.5, "middle_adjust" if index else "adjust"
    ).samples[-1]
    parts = list(side.finish(start, low, 0.0063, index == 1))
    assert parts[0][1].position[2] == pytest.approx(0.387)
    assert parts[1][1].position[2] == pytest.approx(0.350)
    assert 25 < 1.875 * 21.3 / parts[0][-1].duration_s <= 28.01
    assert parts[-1][1].position[2] == pytest.approx(0.469)
    assert all(m.samples[-1].gripper_right == pytest.approx(0.32) for *_, m in parts[2:-1])
    assert parts[-1][-1].samples[-1].gripper_right == pytest.approx(0.9)
    assert all(abs(x.q_right[6]) < np.deg2rad(55) for *_, m in parts for x in m.samples)
    with pytest.raises(ValueError, match="low hover"):
        list(side.finish(start, low, 0.018, index == 1))


def test_precision_gate():
    def obs(x, z, roll):
        return Observation(np.array([x, 0, z]), np.array([roll, 0]), 25, 1)

    assert hybrid.aligned("red", obs(0.5, 5, 0.6))
    assert hybrid.aligned("yellow", obs(0.35, 8, 0))
    assert not hybrid.aligned("yellow", obs(0.35, 8, 0.45))
    assert not hybrid.aligned("red", obs(0, 8.001, 0))
    assert not hybrid.aligned("red", obs(0.51, 6, 0))
    assert not hybrid.aligned("yellow", obs(0, 6, 0.46))


def test_free_desk_and_rack():
    from openarm_runtime.control.precision_hover import desk_safe

    rack = d.Pose(0.264, 0.014, yaw=1.647)
    assert desk_safe([242, -168], rack)
    assert not desk_safe([242, -153], rack, landing=True)
    assert desk_safe([268, -160], rack, landing=True)
    assert desk_safe([256, -189.6], rack)
    assert not desk_safe([265, -95], rack)
    assert not desk_safe([306, -160], rack)
    assert not desk_safe([240, -210], rack)


@pytest.mark.parametrize("spot", steep.SPOTS)
def test_desk_setdown(spot):
    from types import SimpleNamespace

    from openarm_runtime.control import precision_hover as ph

    ctrl = object.__new__(ph.PrecisionHover)
    ctrl.extract = True
    ctrl.camera = None
    photos = []
    ctrl.pick_views = lambda camera, name: photos.append(name)
    ctrl.azimuth = 75
    ctrl.clamp = 0.05
    ctrl.scene = SimpleNamespace(rack=d.Pose(0.264, 0.014, yaw=1.647))
    ctrl.fitter = SimpleNamespace(hole=d.Pose(*spot).xyz * 1000)
    plan, ends = steep.plan(d.Pose(0.269, -0.046, 0.254), d.Pose(*spot), 75, 0.115, 0.05, True)
    ctrl.start = plan.samples[ends["hover"]]
    ctrl.pose = steep.KIN.forward_kinematics("right", ctrl.start.q_right)
    xy = ctrl.pose.position[:2].copy()
    # Hybrid Red 1 measured initial tilt and a synthetic within-zone endpoint.
    frames = iter(
        [
            Observation(np.array([6, -44.6, 33]), np.array([-11.13, 6.68]), 75, 1.2),
            Observation(np.array([4, -35, 31]), np.array([-8.0, 2.5]), 75, 1.2),
            Observation(np.array([7, -34, 32]), np.array([-2.0, 1.0]), 75, 1.2),
        ]
    )
    ctrl.observe = lambda *_: next(frames)

    def move(_client, target, speed):
        np.testing.assert_allclose(target.position[:2], xy)
        ctrl.start = steep.stroke(ctrl.start, target, 0.05, speed, "adjust").samples[-1]
        ctrl.pose = target

    ctrl.move = move
    obs = ctrl.desk_align(None, None)
    np.testing.assert_allclose(ctrl.landing_xy, xy + np.array([0.007, -0.034]))
    for recovery in (True, False):
        ctrl.recovering = recovery
        goals = []
        ctrl.check_path = lambda _: None
        ctrl.dispatch = lambda client, name, target, *args, goals=goals: goals.append(
            (name, target)
        )
        ctrl.place(SimpleNamespace(call=lambda *a, **k: None), obs, True)
        assert [n for n, _ in goals] == ["adjust", "release", "retract"]
        assert photos[-3:] == ["desk_adjust", "desk_release", "desk_retract"]
        assert goals[0][1].position[2] == pytest.approx(
            ctrl.pose.position[2] - (0.030 if recovery else 0.031)
        )
        np.testing.assert_allclose(goals[-1][1].position - goals[0][1].position, [0, 0, 0.120])


def test_loaded_recover_before_unwind(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from openarm_runtime.control import precision_hover as ph

    ctrl = object.__new__(ph.PrecisionHover)
    ctrl.phase = "adjust"
    ctrl.loaded = True
    ctrl.config = SimpleNamespace(system=None)

    def fail(_client):
        raise ValueError("bad fit")

    ctrl.finish = fail

    def recover(*_):
        ctrl.loaded = False

    ctrl.recover = recover
    monkeypatch.setattr(ph, "RawCameraBridgeClient", lambda _: nullcontext())
    with pytest.raises(ValueError, match="bad fit"):
        ctrl.protected_finish(None)
    assert not ctrl.loaded


def test_rebound_keeps_gate_and_lifts_clear():
    pose = hybrid.PoseSE3(np.array([0.260, -0.049, 0.412]), side.orientation(25))
    obs = Observation(np.array([-1.414, -0.43, 4.006]), np.array([-0.223, 0.258]), 25, 0.586)
    assert not hybrid.aligned("red", obs)
    goal = hybrid.trim(pose, obs, np.array([268.5, -47.1, 306]))
    assert 0.002 < goal.position[2] - pose.position[2] < 0.003
    assert goal.position[0] > pose.position[0]
