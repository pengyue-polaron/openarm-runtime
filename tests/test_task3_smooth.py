"""No device access. Exercise actual 150 Hz samples, including the first desk reset."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def smooth(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import task3_smooth

    return task3_smooth


def test_series_desk_and_insert(smooth):
    from task3_motion import LEFT, READY, dp
    from task3_preflight import Pose

    for xy in [*smooth.SPOTS, (291.65, -139.05)]:
        scene = {"tree": Pose(0.34123, 0.09728, yaw=np.radians(6.6)), "teal": smooth.desk(xy)}
        r, pa = smooth.pickup(scene)
        tree = r.tree()
        goal = smooth.h.aperture(tree, -0.042)
        _, trim, end, gap = smooth.preview(r, goal, tree)
        assert trim is None
        assert gap >= 25
        assert smooth.clearance(pa) >= 25
        paths = {**pa, **end}
        assert list(paths) == ["approach", "close", "carry", "insert", "release", "ready"]
        start = READY - dp.BIAS
        checker = dp.SceneCollisionChecker(dp.KIN)
        for key, path in paths.items():
            ss = path.samples
            np.testing.assert_allclose(ss[0].q_right, start, atol=1e-8)
            start = ss[-1].q_right
            np.testing.assert_allclose(np.diff([s.t_s for s in ss]), 1 / 150, atol=1e-10)
            if key not in ("close", "release"):
                speeds = np.linalg.norm([s.dq_right for s in ss], axis=1)
                assert speeds[2:-2].min() > 1e-6
                assert max(speeds[0], speeds[-1]) < 1e-8
            for s in ss[::15]:
                assert not checker.check_state(LEFT, s.q_right).collision
                assert checker.forearm_torso_gap("right", s.q_right) >= 0.025
        np.testing.assert_allclose(start, READY - dp.BIAS, atol=1e-8)


def test_reset_from_swing(smooth):
    from scipy.spatial.transform import Rotation
    from task3_feedback import pose
    from task3_preflight import Pose

    mug = pose(
        [378.77, 31.21, 65.24],
        Rotation.from_euler("xyz", [-10.66, -54.08, 16.96], degrees=True).as_matrix(),
    )
    scene = {"tree": Pose(0.34123, 0.09728, yaw=np.radians(6.6)), "teal": smooth.desk((315, -126))}
    paths = smooth.reset_strokes(scene, mug)
    assert smooth.clearance(paths) > 28
    assert paths["remove"].samples[0].gripper_right == pytest.approx(0.36)
    assert paths["ready"].samples[0].gripper_right == pytest.approx(1.0)


def test_displaced_desk_landing(smooth):
    import cv2
    from task3_feedback import Tracker, desk_fit

    scans = Path(__file__).resolve().parents[2] / "g3vla-workspace/real_robot/scans"
    series = scans / "task3_smooth_series"
    if not (series / "1_desk_agent.jpg").exists():
        pytest.skip("needs the first live reset frames")
    tracker = Tracker(scans / "task3_live/task3_live_run4/retry2")
    f = {k: cv2.imread(str(series / f"1_desk_{k}.jpg"))[:, :, ::-1].copy() for k in tracker.views}
    xy = desk_fit(tracker, f, (315, -126))
    np.testing.assert_allclose(xy[:2], [291.65, -139.05], atol=1.0)


def test_hanging_requires_both_rings(smooth):
    from task3_feedback import supported_rings

    # Observed fractions within 3 px after the mug slipped next to the base.
    def errors(counts):
        return [np.where(np.arange(100) < np.array(pair)[:, None], 1.0, 6.0) for pair in counts]

    assert not supported_rings(errors([(79, 44), (75, 61), (71, 51), (41, 48), (71, 94)]))
    assert supported_rings(errors([(99, 100), (100, 81), (91, 83), (86, 75), (97, 99)]))


def test_desk_yaw_multistart(smooth):
    import cv2
    from task3_feedback import Tracker, desk_fit

    scans = Path(__file__).resolve().parents[2] / "g3vla-workspace/real_robot/scans"
    if not scans.exists():
        scans = Path.home() / "scans"
    folder = scans / "task3_live/task3_live_run4/retry2"
    series = scans / "task3_smooth_series/from_desk/session_3"
    if not (series / "3_desk_agent.jpg").exists():
        pytest.skip("needs registered mug views")
    tracker = Tracker(folder)
    known = {
        k: cv2.imread(str(folder / f"after_{k}.png"))[:, :, ::-1].copy() for k in tracker.views
    }
    expected = np.degrees(np.arctan2(*tracker.origin.rotation[1::-1, 0]))
    observed = desk_fit(tracker, known, (310, -110, 16))
    assert abs(observed[2] - expected) < 2
    views = {
        k: cv2.imread(str(series / f"3_desk_{k}.jpg"))[:, :, ::-1].copy() for k in tracker.views
    }
    a, b = [desk_fit(tracker, views, seed) for seed in [(310, -115, 16), (315, -126, -6)]]
    np.testing.assert_allclose(a, b, atol=0.5)
    assert abs(a[2] - observed[2]) > 5


def test_axial_withdrawal(smooth):
    from scipy.spatial.transform import Rotation
    from task3_feedback import pose
    from task3_motion import dp, h

    mug = pose(
        [388, 55.8, 64.8],
        Rotation.from_euler("xyz", [-6.93, -53.34, 22.93], degrees=True).as_matrix(),
    )
    scene = {"tree": smooth.desk((345.8, 97.84), 14.45), "teal": smooth.desk((326, -92), -8)}
    paths = smooth.reset_strokes(scene, mug)
    samples = paths["remove"].samples
    stop = next(i for i, s in enumerate(samples[1:-1], 1) if np.linalg.norm(s.dq_right) < 1e-8)
    xyz = np.stack(
        [dp.KIN.forward_kinematics("right", s.q_right + dp.BIAS).position for s in samples[stop:]]
    )
    direction = -scene["tree"].rotation @ h.AXIS
    travel = (xyz - xyz[0]) @ direction
    assert np.min(np.diff(travel)) >= -1e-9
    assert travel[-1] == pytest.approx(0.094)
    np.testing.assert_allclose(xyz - xyz[0], travel[:, None] * direction, atol=1e-6)


def test_grasp_offset_and_square_peg(smooth):
    from task3_grasp import endpoints, level_grasp, ranked_offsets

    from openarm_runtime.control.residual import compose

    scene = {"teal": smooth.desk((353.5, -161), 36), "tree": smooth.desk((345.81, 97.84), 14.45)}
    mug, hover, thread = endpoints(scene)
    grasp = level_grasp(-36)
    hand = grasp.target(mug)
    assert hand.position[1] == pytest.approx(mug.position[1])
    for goal in (hover, thread):
        result = compose(grasp.target(goal), grasp.object_in_hand)
        np.testing.assert_allclose(result.position, goal.position, atol=1e-10)
        np.testing.assert_allclose(result.rotation, goal.rotation, atol=1e-10)
    assert not ranked_offsets(scene)
    with pytest.raises(ValueError, match="No common"):
        smooth.pickup(scene, delta_grasp_yaw=None)
    scene["teal"] = smooth.desk((310, -110), 0)
    route, paths = smooth.pickup(scene, delta_grasp_yaw=None)
    assert smooth.clearance(paths) >= 30
    assert route.grasp.object_in_hand.position.shape == (3,)


def test_outboard_pick_reaches_proof_but_not_hover(smooth):
    from task3_motion import LEFT, READY, Plan, Route, actual, sim
    from task3_smooth_sim import play

    scene = {"teal": smooth.desk((353.5, -161), 36), "tree": smooth.desk((345.81, 97.84), 14.45)}
    route = Route(Plan(), scene, 0.36, delta_grasp_yaw=-24)
    with pytest.raises(sim.Stop, match="carry"):
        route.pickup()
    parts = dict(route.p.paths)
    paths = {
        "approach": smooth.join(parts, "approach standoff slide", [1.0, 1.22, 1.05]),
        "close": smooth.jaw(parts["close"], 0.72),
        "proof": parts["proof lift"],
    }
    assert smooth.clearance(paths) >= 30
    plant = sim.Plant(scene, sim.Stress(0, 0, 0, 0, 90, 0.85, 45), visual=actual)
    plant.t.set_bimanual_state(LEFT, READY, 0.5, 1.0)
    for label, path in paths.items():
        play(plant, label, path, 0, label == "proof")
    assert not plant.stats["rim_hits"]
    assert not plant.stats["handle_hits"]
    assert plant.stats["right_deg"] <= 50
    assert np.degrees(np.arccos(plant.mug.xmat[8])) < 10
    assert plant.mug.xpos[2] - scene["teal"].z > 0.018


def test_reorient_desk_mug(smooth):
    from task3_reorient import plan_stage

    scene = {"tree": smooth.desk((345.81, 97.84), 14.45), "teal": smooth.desk((353.5, -161), 36)}
    for first in (True, False):
        paths, row = plan_stage(scene, first)
        assert row["simulation"]["gap_mm"] >= 30
        assert row["simulation"]["j7"] <= 50
        assert row["simulation"]["tilt"] < 2
        x, y, a = row["simulation"]["landed"]
        scene["teal"] = smooth.desk((x, y), a)
        assert paths["close"].samples[-1].gripper_right == pytest.approx(0.36)
    np.testing.assert_allclose([x, y, a], [310, -110, -6], atol=2)
    assert smooth.clearance(smooth.pickup(scene, split=True)[1]) >= 30


def test_corrected_hover_exit(smooth):
    from scipy.spatial.transform import Rotation
    from task3_feedback import pose
    from task3_motion import dp, h

    scene = {
        "teal": smooth.desk((305.5, -112.5), -9.5),
        "tree": smooth.desk((345.69, 98.27), 14.51),
    }
    r, _ = smooth.pickup(scene, split=True)
    q = (
        np.radians([9.128259, 27.771395, -46.594499, 91.554064, 5.252556, -6.439009, 15.550102])
        + dp.BIAS
    )
    r.q = r.p.q = q
    r.pose = dp.KIN.forward_kinematics("right", q)
    r.phi = h.ik.swivel_of(r.pose, q)
    obj = pose(
        [326.26, -45.3, 132.51],
        Rotation.from_euler("xyz", [-27.62, 1.12, 17.85], degrees=True).as_matrix(),
    )
    a, trim, ft, gap = smooth.preview(r, obj, r.tree())
    assert trim is not None
    assert gap >= 30
    assert a.retreat[2] > 0
    assert max(abs(np.degrees(s.q_right[6])) for s in ft["ready"].samples) < 50
