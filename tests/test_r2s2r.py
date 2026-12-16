"""All tests are in-process and use synthetic observations."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openarm_runtime.collection.campaign import Campaign, Ledger, Resample
from openarm_runtime.control import reciprocal
from openarm_runtime.control.depth_scene import ROLES, Pose
from openarm_runtime.control.hang_vision import CENTER, apply
from openarm_runtime.control.layouts import Frame
from openarm_runtime.control.multiview import supports
from openarm_runtime.control.openarm_model import PoseSE3
from openarm_runtime.control.peg_frame import PegFrame
from openarm_runtime.control.peg_selector import Selector, Stop
from openarm_runtime.control.residual import Episode, Evidence, Grasp, Session, compose, features
from openarm_runtime.control.tabletop import PEGS


def pose(x, y, z, a):
    return PoseSE3(np.array([x, y, z]), Rotation.from_euler("z", a).as_matrix())


def test_registration_and_rls():
    g = pose(0.3, 0.1, 0.4, 0.8)
    o = pose(0.28, 0.09, 0.32, 0.56)
    goal = pose(0.42, 0.04, 0.48, -1.4)
    grasp = Grasp.measure(g, o)
    fitted = compose(grasp.target(goal), grasp.object_in_hand)
    np.testing.assert_allclose(fitted.position, goal.position)
    np.testing.assert_allclose(fitted.rotation, goal.rotation)
    session = Session()
    arm = session.arm("left", "cup")
    q = np.zeros(7)
    x = features(q, g, 1, "carry")
    before = arm.predict(x)[1]
    for t in range(20):
        assert arm.update(
            q, g, pose(0.3, 0.1, 0.38, 0.8), 1, "carry", Evidence(t, t + 0.045, 3, 0.2)
        )
    error, after = arm.predict(x)
    assert error[2] == pytest.approx(-0.02, abs=0.001)
    assert after < before
    for side, family in [("right", "cup"), ("left", "tube")]:
        assert not session.arm(side, family).w.any()
    assert Grasp.measure(g, o).target(o, error).position[2] > 0.419
    ep = Episode(arm, 1)
    ok = Evidence(21, 21.01, 4, 0.5)
    assert ep.observe(q, g, g, o, "proof", ok)
    last = ep.grasp
    for kw in (
        {"contact": True},
        {"recovery": True},
        {"ambiguous": True},
        {"slip": True},
        {"views": 2},
        {"now": 23},
        {"rms_mm": np.nan},
        {"now": 20},
    ):
        assert not ep.observe(q, g, g, goal, "carry", replace(Evidence(22, 22.01, 4, 0.5), **kw))
        assert last is ep.grasp
    assert not ep.observe(q, g, g, goal, "carry", ok)


@pytest.mark.parametrize("side", ["left", "right"])
def test_tree_frames(side):
    for deg in (0, 45, 90, 135, 180, 270):
        tree = Pose(0.4, 0.081, yaw=np.deg2rad(deg))
        for number, ((x, y), root, tip) in enumerate(PEGS, 1):
            f = PegFrame.from_tree(tree, number, side)
            np.testing.assert_allclose(
                f.tip, tree.xyz + tree.rotation @ [0.068 * x, 0.068 * y, tip]
            )
            delta = tree.xyz + tree.rotation @ [0.011 * x, 0.011 * y, root] - f.tip
            np.testing.assert_allclose(f.axis, delta / np.linalg.norm(delta), atol=1e-12)
            obj = f.object(-0.042)
            assert np.linalg.det(obj.rotation) == pytest.approx(1)
            assert abs(obj.rotation[:, 1] @ f.axis) == pytest.approx(1)
            np.testing.assert_allclose(apply(obj, CENTER), f.tip - 0.042 * f.axis)


def test_impossible_before_plant():
    s = Selector()
    tree = Pose(2.0, 0.0)
    src = Pose(0.32, 0.1)
    with pytest.raises(Stop, match="Resample"):
        s.select({"tree": tree, "amber": src}, src, None)
    assert not s.twins


def test_view_quorum():
    fitter = Mock(directions=np.zeros((2, 3)))
    fitter._support.return_value = np.arange(3.0)
    frames = dict.fromkeys(ROLES[:3], 1)
    assert np.isfinite(supports(fitter, frames, np.zeros((5, 2)), True)).sum() == 9
    del frames[ROLES[0]]
    with pytest.raises(ValueError, match="Insufficient visible views"):
        supports(fitter, frames, np.zeros((5, 2)), True)


def test_frame_and_noop_arc():
    white, yellow = reciprocal.INITIAL
    frame = Frame.cups(white, yellow)
    np.testing.assert_allclose(frame.world(frame.local(white)), white)
    dest = next(reciprocal.layouts(26, 1))[1]
    m = reciprocal.plan("right", yellow, white, dest)
    dp = reciprocal.dp
    wrist = dp.calibrated_fk("right", m.samples[m.ends["test"]].q_right)
    obj = pose(*(0.001 * yellow), 0.273, 0)
    ep = Episode(Session().arm("right", "cup"), 1, Grasp.measure(wrist, obj))
    corrected = dp.corrected_arc(m, ep, obj)
    np.testing.assert_allclose(
        [s.q_right for s in corrected.samples], [s.q_right for s in m.samples], atol=1e-6
    )
    assert corrected.samples[m.ends["test"]] is m.samples[m.ends["test"]]


def test_daemon_quarantine_and_reset(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path)
    agent = Mock(stop_requested=False)
    driver = Mock(agent=agent, task="tube", proposals=2)
    driver.verify.side_effect = [Resample(), None, None]
    driver.execute.return_value = {}
    driver.relocalize.return_value = []
    outcomes = iter(["quarantine", "clean"])
    monkeypatch.setattr(
        "openarm_runtime.collection.campaign.Take.admit",
        lambda _, r: dict(r, status=next(outcomes)),
    )
    c = Campaign(ledger, SimpleNamespace(), "mock", driver)
    c.run(1)
    assert len(ledger.clean) == 1
    assert len(ledger.rows) == 2
    assert driver.pick.call_count == driver.reset.call_count == 2
    driver.verify.side_effect = None
    driver.reset.side_effect = RuntimeError("grip")
    with pytest.raises(RuntimeError, match="grip"):
        c.run(2)
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        c.run(2)


def test_reusing_tube_geometry_resets_dynamics():
    from openarm_runtime.control.real2sim_runner import tube_session, verification_twin
    from openarm_runtime.control.route_a_sim import CASES

    first, second = CASES[0].scene(), CASES[1].scene()
    second = replace(second, rack=replace(second.rack, yaw=0.44, x=0.29))
    with tube_session():
        twin = verification_twin(first, True)
        twin.step()
        reused = verification_twin(second, True)
        assert reused.model is twin.model
        assert reused.data.time == 0
        assert not reused.data.qvel.any()
        np.testing.assert_allclose(reused.data.body("rack").xpos, second.rack.xyz)
        np.testing.assert_allclose(
            reused.data.body("rack").xmat.reshape(3, 3), second.rack.rotation
        )
        np.testing.assert_allclose(reused.data.body("tube0").xpos, second.tubes[0].pose.xyz)


def test_object_only_does_not_double_count():
    g = pose(0.32, 0.08, 0.48, 0)
    o = pose(0.31, 0.08, 0.39, 0)
    q = np.zeros(7)
    arm = Session().arm("right", "tube")
    arm.w[2, 0] = -0.018
    ep = Episode(arm, 1)
    assert ep.observe(q, g, None, o, "carry", Evidence(1, 1.02, 3, 1))
    np.testing.assert_allclose(ep.target(o, q, "approach").position, g.position)
    assert arm.last == -np.inf


def test_three_landmark_views():
    from openarm_runtime.control.hang_vision import TREE, InvalidFit, fit

    observed = pose(0.3, 0.08, 0.248, 0.37)
    packet = {k: apply(observed, TREE) for k in ROLES[2:]}
    np.testing.assert_allclose(
        fit(TREE, packet, allow_occlusion=True).rotation, observed.rotation, atol=1e-12
    )
    del packet[ROLES[-1]]
    with pytest.raises(InvalidFit, match="missing view"):
        fit(TREE, packet, allow_occlusion=True)


def test_proof_retargets_unexecuted_carry(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import task3_smooth as smooth

    scene = {
        "tree": Pose(0.34123, 0.09728, yaw=np.radians(6.6)),
        "teal": smooth.desk((291.65, -139.05), -3.49),
    }
    r, paths = smooth.pickup(scene, split=True)
    proof = paths["proof"].samples[-1].q_right
    obs = pose(0.29165, -0.13905, 0.273, np.radians(-3.49))
    carry = smooth.corrected_carry(r, Session(), obs, proof, Evidence(1, 1.03, 4, 0.5))
    np.testing.assert_allclose(carry.samples[0].q_right, proof, atol=1e-8)
    assert smooth.clearance({"carry": carry}) >= 25
    np.testing.assert_allclose(
        carry.samples[-1].q_right, paths["carry"].samples[-1].q_right, atol=1e-5
    )


@pytest.mark.parametrize(("side", "y"), [("left", 0.23), ("right", -0.23)])
def test_cross_body_hanging(side, y):
    """Preserve the earlier shared-tree layout alongside the side-specific fixtures."""
    from openarm_runtime.control.tabletop_runner import HANG, rollout

    twin, _, metrics = rollout(dict(HANG, amber=Pose(0.33, y)), side)
    assert twin.model.neq == 0
    assert metrics["after_retract_s"] >= 1.5
    assert metrics["tool_clearance_mm"] > 25
    assert metrics["margin_deg"] > 5
    assert metrics["last_contact_s"] == 0
    assert np.isfinite(twin.data.qpos).all()
