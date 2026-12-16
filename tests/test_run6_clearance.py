"""Run 6 and Run 7 geometry only. No hardware imports or services."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def motion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import task3_motion

    return task3_motion


def test_run7_nominal_preview(motion):
    from task3_preflight import Pose

    scene = {
        "tree": Pose(0.3417, 0.0987, yaw=np.radians(6.6)),
        "teal": Pose(0.312, -0.125, yaw=np.radians(-6)),
    }
    route = motion.Route(motion.Plan(), scene, 0.36)
    route.pickup()
    start = route.q.copy()
    tree = route.tree()
    nominal = motion.h.aperture(tree, -0.042)
    probe, pending = route.preview(motion.h.shift(nominal, -0.018 * motion.h.Z), tree)
    assert pending is None
    np.testing.assert_array_equal(route.q, start)
    assert route.loaded
    assert np.linalg.norm(probe.pose.position - route.pose.position) <= 0.025001
    _, finish = probe.preview(nominal, tree, aligned=True)
    assert list(finish) == [
        "thread",
        "level",
        "advance",
        "lower",
        "release",
        "retract",
        "exit",
        "ready",
    ]
    previous = probe.q - motion.dp.BIAS
    for path in finish.values():
        np.testing.assert_allclose(path.samples[0].q_right, previous)
        assert max(abs(s.q_right[6]) for s in path.samples) < np.radians(50)
        previous = path.samples[-1].q_right
    np.testing.assert_allclose(previous, motion.dp.READY, atol=1e-9)


def test_run6_forearm_reserve(motion):
    from scipy.spatial.transform import Rotation
    from task3_feedback import pose
    from task3_preflight import Pose

    scene = {
        "tree": Pose(0.3417, 0.0987, yaw=np.radians(6.6)),
        "teal": Pose(0.310, -0.123, yaw=np.radians(-6)),
    }
    r = motion.Route(motion.Plan(), scene, 0.36)
    r.elbow_out = 0
    r.pickup()
    tree = r.tree()

    def mug(xyz, angles):
        return pose(xyz, Rotation.from_euler("xyz", angles, degrees=True).as_matrix())

    first = mug([295.62, -49.95, 128.62], [-31.69, 9.04, 11.77])
    second = mug([303.64, -32.04, 135.75], [-22.88, 0.36, 5.43])
    goal = motion.h.aperture(tree, -0.042)
    r.move("align", motion.h.correct(r.pose, first, goal), 1)
    from copy import deepcopy

    old = deepcopy(r)
    old.move("thread", motion.h.shift(old.pose, tree.rotation @ motion.h.AXIS * 0.048))
    checker = motion.dp.SceneCollisionChecker(motion.dp.KIN)
    q = old.q - motion.dp.BIAS
    assert checker.forearm_torso_gap("right", q) < 0.015
    assert checker.check_state(motion.LEFT, q).reason == "TORSO_COLLISION"
    fixed, pending = r.preview(second, tree, aligned=True)
    assert pending is None
    assert fixed.elbow_out > 0
    _, paths = fixed.preview(goal, tree, aligned=True)
    assert paths is not None
    assert (
        min(
            checker.forearm_torso_gap("right", s.q_right)
            for path in paths.values()
            for s in path.samples
        )
        >= 0.025
    )


def test_hover_jpeg_refit_has_clear_retreat(motion):
    from scipy.spatial.transform import Rotation
    from task3_feedback import pose
    from task3_preflight import Pose

    scene = {
        "tree": Pose(0.3417, 0.0987, yaw=np.radians(6.6)),
        "teal": Pose(0.310, -0.123, yaw=np.radians(-6)),
    }
    r = motion.Route(motion.Plan(), scene, 0.36)
    r.pickup()
    tree = pose([341.305, 98.751, -0.352], scene["tree"].rotation)
    observed = pose(
        [301.63, -47.66, 130.12],
        Rotation.from_euler("xyz", [-31.33, 5.23, 15.11], degrees=True).as_matrix(),
    )
    candidate, pending = r.preview(observed, tree)
    assert pending is None
    assert not np.allclose(candidate.retreat, r.retreat)
    assert candidate.entry_bias <= 6
