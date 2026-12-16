"""Dry-pour regressions. No policy socket or camera owner."""

from itertools import pairwise

import numpy as np
import pytest

from openarm_runtime.control.cup_vision import held, wrist_cup
from openarm_runtime.control.dry_pour import ANGLE, KIN, SPOTS, YELLOW, plan


def test_grip_loss_replay():
    # J8 in degrees at the successful test lift, carry and onset of loss.
    def opening(degrees):
        return KIN.j8_rad_to_gripper_open_frac("right", np.radians(degrees))

    ref = opening(-22.043)
    assert held(opening(-22.021), ref)
    assert not held(opening(-20.95), ref)
    assert not held(opening(-20.338), ref)
    assert not held(float("nan"), ref)
    assert not held(ref, float("nan"))


def test_bright_background_alone_is_not_a_cup():
    image = np.zeros((480, 640, 3), np.uint8)
    image[290:, 270:420] = 210
    assert not wrist_cup(image)
    image[191:, 259:425] = 210
    assert wrist_cup(image)


@pytest.mark.parametrize(("src", "dest"), list(pairwise([*SPOTS, SPOTS[0]])))
def test_each_spot(src, dest):
    motion = plan(src, YELLOW, dest)
    q = np.stack([s.q_right for s in motion.samples])
    assert np.max(abs(np.degrees(q[:, 6]))) < 50
    assert 90 <= ANGLE <= 110
    assert motion.ends["wait"] - motion.ends["pour"] >= 75
    assert motion.ends["test"] < motion.ends["lift"]
    np.testing.assert_allclose(q[[0, -1]], [KIN.ready_rad["right"]] * 2)
    assert motion.samples[motion.ends["release"]].gripper_right == 1.0
    assert len(motion.samples) / 150 < 18


@pytest.mark.parametrize("bad", [[249, -200], YELLOW, np.add(YELLOW, [0, -119])])
def test_excluded_spots(bad):
    with pytest.raises(ValueError, match="spacing"):
        plan(SPOTS[0], YELLOW, bad)


def test_left_lip_center_and_full_cylinder_droop():
    from openarm_runtime.control.dry_pour import DROOP, HEIGHT, LEFT_TARGET, lip_arc, rot

    target = LEFT_TARGET * [1, -1]
    for tilt in np.linspace(0, ANGLE, 981):
        x, y, z, az, t, skew = lip_arc(target, tilt)
        r = rot(az + skew) @ rot(-t, "x")
        lip = np.array([x, y, z]) + r @ [0, 32, 88 - HEIGHT]
        np.testing.assert_allclose(lip[:2], target, atol=1e-7)
        low = z + min(-HEIGHT * r[2, 2], (88 - HEIGHT) * r[2, 2]) - 32 * np.linalg.norm(r[2, :2])
        assert low - 90 - DROOP >= 30


def test_left_loop():
    from openarm_runtime.control.dry_pour import LEFT_SPOTS, LEFT_TARGET

    for a, b in pairwise([*LEFT_SPOTS, LEFT_SPOTS[0]]):
        m = plan(a, LEFT_TARGET, b, side="left")
        q = np.stack([s.q_left for s in m.samples])
        assert np.max(abs(np.degrees(q[:, 6]))) < 48
        assert all(np.array_equal(s.q_right, KIN.ready_rad["right"]) for s in m.samples)
        assert m.samples[m.ends["close"]].gripper_left == pytest.approx(0.36)
        assert m.samples[-1].gripper_left == 1.0
        assert m.ends["wait"] - m.ends["pour"] >= 75
        np.testing.assert_allclose(q[[0, -1]], [KIN.ready_rad["left"]] * 2)


def test_optional_physical_xy_compensation():
    from openarm_runtime.control.dry_pour import LEFT_TARGET, lip_arc

    target = LEFT_TARGET * [1, -1]
    for angle, expected in [(0, [0, 0]), (ANGLE, [2, 9])]:
        adjusted = lip_arc(target, angle, (2, -9))
        np.testing.assert_allclose(adjusted[:2] - lip_arc(target, angle)[:2], expected)
    with pytest.raises(ValueError, match="correction"):
        plan(SPOTS[0], YELLOW, SPOTS[1], correction_xy=(np.nan, 0))


def test_left_rim_in_shadow_and_empty_background():
    from openarm_runtime.control.cup_vision import left_wrist_rim

    y, x = np.indices((480, 640))
    distance = np.hypot(x - 373, y - 355)
    img = np.full((480, 640, 3), 20, dtype=np.uint8)
    img[distance < 150] = [123, 106, 97]
    img[(distance >= 146) & (distance < 152)] = [215, 210, 210]
    assert left_wrist_rim(img)
    assert not left_wrist_rim(np.full_like(img, 155))
    assert not left_wrist_rim(np.roll(img, 90, axis=1))
    assert not left_wrist_rim(img[::2, ::2])
    img[distance < 70] = [184, 37, 62]
    assert not left_wrist_rim(img)
    assert left_wrist_rim(img, red_balls=True)
    assert not left_wrist_rim(np.roll(img, 90, axis=1), red_balls=True)
    img[distance < 145] = [184, 37, 62]
    assert not left_wrist_rim(img, red_balls=True)


def test_bead_arc_and_setback():
    from openarm_runtime.control.dry_pour import HEIGHT, BeadArc, rot

    arc = BeadArc()
    goal = arc.point(np.zeros(2), arc.angle)
    r = rot(goal[3] + goal[5]) @ rot(-goal[4], "x") @ rot(-goal[5])
    axis = r[:, 2]
    lip = (
        goal[:3]
        + (88 - HEIGHT) * axis
        + 32 * (axis * axis[2] - [0, 0, 1]) / np.linalg.norm(axis[:2])
    )
    assert np.linalg.norm(lip[:2]) == pytest.approx(arc.setback)
    assert 18 <= lip[2] - 90 <= 25
    assert 108 <= arc.angle <= 115
    assert 0.6 <= arc.dwell <= 1


def test_carry_pause_and_stop_priorities(tmp_path):
    import threading
    import time
    from unittest.mock import Mock

    from openarm_runtime.control.backends import RealOap1Backend
    from openarm_runtime.control.planner import PlannedTrajectory, TrajectorySample

    # No live sockets or keepalive thread. The fingers are wider than their
    # existing commanded opening because they are under load.
    b = RealOap1Backend.__new__(RealOap1Backend)
    b.policy_socket = tmp_path
    b.vl1s_socket = tmp_path / "feedback"
    b._lock = threading.Lock()
    b._ft_reader = None
    b._start_tol_rad = 0.1
    b._hold_active = True
    b._streaming_traj = False
    b._is_live_locked = Mock(return_value=True)
    b._send_oap1_pair = Mock()
    b._hold_gl, b._hold_gr = 0.36, 0.5
    b._gl, b._gr = 0.632, 0.48
    b._hold_ql = b._hold_qr = np.zeros(7)
    b._ql = b._qr = np.full(7, 0.001)
    b._commands = [(time.monotonic_ns(),)]
    q = np.zeros(7)
    traj = PlannedTrajectory(True, "OK", "test", [TrajectorySample(0, q, q, q, q, 0.36, 0.5)])
    pause = threading.Event()
    stop = threading.Event()
    pause.set()
    assert b.execute_trajectory(traj, stop, carry_pause=pause).reason == "CARRY_PAUSED"
    assert b._hold_gl == 0.36
    assert np.allclose(b._hold_ql, b._ql)
    b._hold_ql = b._hold_qr = q
    stop.set()
    assert b.execute_trajectory(traj, stop, carry_pause=pause).reason == "ABORTED"
    assert b._hold_gl == 0.632
    b._is_live_locked.return_value = False
    assert b.execute_trajectory(traj, stop, carry_pause=pause).reason == "NOT_LIVE"
