"""Task 3 stays in-process, including campaign and agent previews."""

import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from openarm_runtime.control import autofactory, hang_factory, hang_vision
from openarm_runtime.control.depth_scene import DESK, ROLES, Pose
from openarm_runtime.control.hang import PALM, HangAgent, aperture, validate
from openarm_runtime.control.hang_clearance import approach
from openarm_runtime.control.hang_sim import OPEN, Stop, check_wrist, station
from openarm_runtime.control.hang_vision import AXIS, CENTER, MUG, TIP, InvalidFit, apply, fit
from openarm_runtime.control.openarm_model import PoseSE3
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service
from openarm_runtime.control.tabletop_runner import HANG
from openarm_runtime.control.virtual_scan import build, scan, unproject


def test_alignment_in_peg_frame():
    stand = Pose(0.40, -0.06, yaw=0.19)
    tree = PoseSE3(stand.xyz, stand.rotation)
    goal = aperture(tree, -0.042)
    views = {key: apply(goal, MUG) for key in ROLES}
    result = fit(MUG, views)
    np.testing.assert_allclose(apply(result, CENTER), apply(tree, TIP - 0.042 * AXIS), atol=1e-9)
    np.testing.assert_allclose(result.rotation[:, 1], tree.rotation @ AXIS, atol=1e-9)
    views["agent"][1, 0] += 0.02
    with pytest.raises(InvalidFit, match="inconsistent"):
        fit(MUG, views)
    views.pop("agent")
    with pytest.raises(InvalidFit, match="missing"):
        fit(MUG, views)


def test_parked_depth_contract(monkeypatch, tmp_path):
    with pytest.raises(InvalidFit, match="saved"):
        hang_vision.parked(None)
    obs = scan("hang", build("hang", HANG), np.random.default_rng(81), 0.5)
    xyz = unproject(obs["depth_mm"], obs["world_from_camera"], obs["focal_px"])
    frames = {role: (d, None, None) for role, d in zip(ROLES, obs["depth_mm"] * 0.001, strict=True)}
    monkeypatch.setattr(hang_vision, "capture_rs_scene", lambda _: frames)
    monkeypatch.setattr(hang_vision, "fuse", lambda *a, **kw: np.add(xyz, [0, 0, DESK]))
    result = hang_vision.parked(tmp_path)
    for key, truth in HANG.items():
        assert np.linalg.norm(result[key].xyz - truth.xyz) < 0.002
        assert abs(result[key].yaw - truth.yaw) < np.radians(2)
    del frames["agent"]
    with pytest.raises(InvalidFit, match="missing"):
        hang_vision.parked(tmp_path)


@pytest.mark.parametrize("angle", [50, -50, 55, -56, np.nan])
def test_wrist_guard(angle):
    q = np.zeros((7, 7))
    q[3, 6] = np.radians(angle)
    with pytest.raises(Stop, match="J7"):
        check_wrist(q)


def test_guards():
    validate(Pose(0.260, -0.23), HANG["tree"])
    for pose in (Pose(0.259, -0.24), Pose(0.4, -0.085), Pose(0.31, np.nan)):
        with pytest.raises(Stop):
            validate(pose, HANG["tree"])
    agent = HangAgent(None, 0)
    agent.loaded = True
    with pytest.raises(Stop, match="loaded"):
        agent.move("ready", ready=True)


def test_jaw_geometry():
    t = station(HANG, 0.75)
    t.set_bimanual_state(t.kinematics.ready_rad["left"], t.kinematics.ready_rad["right"], 1.0, 1.0)
    for side, width in OPEN.items():
        a, b = (t.data.geom(f"{side}_f{i}_1").xpos for i in (1, 2))
        assert np.linalg.norm(a - b) * 1000 - 10 == pytest.approx(width, abs=0.001)
        assert t.model.geom(f"{side}_f1_0").friction[0] == 0.75
    for direction in ([0, 0, 1], [-1, 0, 0]):
        wall, handle = approach(PALM, np.array(direction))
        assert wall > 5
        assert handle > 40


def test_roundtrip_and_record_boundary():
    p = hang_factory.simulate("sweep", 1, replay=True)
    s = p.stats
    assert s["hang"]
    assert s["reset"]
    assert s["unhang"]
    assert not s["reason"]
    assert s["true_gap_mm"] < 1.5
    assert s["true_angle_deg"] < 1.1
    assert s["shift_mm"] < 2
    assert s["before_release"]
    assert not s["loaded"]
    assert max(s[k] for k in ("right_deg", "left_deg", "cmd_deg", "servo_deg")) < 50
    assert not s["rim_hits"]
    assert not s["handle_hits"]
    assert not p.recording
    assert len(p.take) == s["take_ticks"] < p.tick
    assert p.take[-1][1] == 1.0
    assert p.d.time > len(p.take) / 150 + 5
    assert p.on_desk
    assert not p.m.neq


@pytest.mark.parametrize("index", [0, 1, 2])
def test_reject_and_retreat(index):
    p = hang_factory.simulate("fault", index, replay=True)
    s = p.stats
    assert s["retreat_ok"]
    assert s["loaded"]
    assert s["reason"].startswith("retreated")
    assert s["shift_mm"] < 0.01
    assert not s["peg_hits"]
    assert not s["forbidden"]
    assert p.frames[-1][0] == "hold"
    assert not any(k in ("thread", "release", "ready") for k, _ in p.frames)


def test_offline_cli_excludes_motor_path(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["factory", "run", "--task", "task3"])
    monkeypatch.setattr(autofactory, "idle", lambda: pytest.fail("entered live path"))
    with pytest.raises(SystemExit) as exc:
        autofactory.main()
    assert exc.value.code == 2


def test_registry_reacquires_after_swing(monkeypatch):
    # Contact solvers can settle case 8 without drifting on aarch64. Exercise
    # the same recovery path on both CPUs with one displaced observation.
    from openarm_runtime.control.hang import shift

    move, observe = HangAgent.move, HangAgent.observe
    approaches = 0
    displaced = False

    def track(self, label, *args, **kwargs):
        nonlocal approaches
        move(self, label, *args, **kwargs)
        if label == "regrasp":
            approaches += 1

    def swing(self, *args, **kwargs):
        nonlocal displaced
        mug, tree = observe(self, *args, **kwargs)
        if approaches == 1 and not displaced:
            displaced = True
            mug = shift(mug, [0.012, 0, 0])
        return mug, tree

    monkeypatch.setattr(HangAgent, "move", track)
    monkeypatch.setattr(HangAgent, "observe", swing)
    service = build_skill_service("dryrun")
    try:
        result = SkillClient(service).call("simulate_task3", index=8)
        assert result["offline"]
        assert displaced
        assert approaches == 2
        assert result["trial"]["refit"]
        assert result["trial"]["reset"]
        assert result["trial"]["shift_mm"] < 2
    finally:
        service.close()
