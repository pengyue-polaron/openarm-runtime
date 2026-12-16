import numpy as np
import pytest

from openarm_runtime.control import route_a as a
from openarm_runtime.control import steep_transfer as st
from openarm_runtime.control.tube_alignment import Observation


def estimate(x=0.0, gap=7.0, pitch=0.0, uncertainty=0.1, tick=a.GATE - 8):
    obs = Observation(np.array([x, 0.0, gap]), np.array([0.0, pitch]), 25.0, 0.3)
    return a.Estimate(tick, obs, uncertainty)


def controller(check=lambda *_: None):
    return a.RollingInsertion([255, -165, 248], [265, 15, 306], "yellow", check)


def test_gate_limits():
    assert a.accepts("red", estimate(0.5, pitch=-0.6), a.GATE)
    assert not a.accepts("red", estimate(0.5, pitch=0.6), a.GATE)
    assert not a.accepts("red", estimate(0.501), a.GATE)
    assert not a.accepts("red", estimate(gap=8.01), a.GATE)
    assert not a.accepts("yellow", estimate(gap=4.99), a.GATE)
    assert not a.accepts("yellow", estimate(pitch=0.451), a.GATE)
    assert not a.accepts("yellow", estimate(0.351), a.GATE)
    assert a.accepts("yellow", estimate(0.35, pitch=-0.45), a.GATE)
    assert not a.accepts("yellow", estimate(0.35, uncertainty=0.16), a.GATE)
    assert not a.accepts("red", estimate(tick=a.GATE - 41), a.GATE)
    assert not a.accepts("red", estimate(tick=a.GATE + 1), a.GATE)
    assert not a.accepts("red", estimate(float("nan")), a.GATE)


def test_vector_ik_and_station_fk():
    c = controller()
    for p, q in zip(c.path[345 : a.GATE : 31], c.q[345 : a.GATE : 31], strict=True):
        pose = st.KIN.forward_kinematics("right", q)
        np.testing.assert_allclose(pose.position * 1000, p[:3], atol=1e-5)
        np.testing.assert_allclose(pose.rotation, a.HAND, atol=1e-7)
        np.testing.assert_allclose(st.elbow_ik(pose, [p[5]])[0], q, atol=1e-7)


def test_rolling_replacement_continuity():
    c = controller()
    k = 900
    before = c.q.copy()
    obs = Observation(
        c.path[k - 9, :3] - a.LEVER - c.hole + [9, 0, 2], np.array([0.0, -6.0]), 25.0, 0.2
    )
    c.update(k, a.Estimate(k - 9, obs, 0.1))
    assert c.splices == [k]
    np.testing.assert_array_equal(c.q[:k], before[:k])
    assert np.linalg.norm(c.q[k + 200] - before[k + 200]) > 0.01
    # One-sided degree-six derivative stencil at the splice. Two-point
    # differences include true motion over the next several samples.
    coeff = np.polynomial.polynomial.polyfit(np.arange(7) / a.HZ, (c.q - before)[k : k + 7], 6)
    for change, atol in zip(coeff[:3], (1e-12, 1e-8, 1e-6), strict=True):
        assert abs(change).max() < atol
    c.update(k + 33)
    assert c.status == "braked"
    assert c.end == k + 33 + a.BRAKE


def test_rejected_replacement_is_atomic():
    calls = []

    def check(now, poses, q, grip, stop):
        calls.append(stop)
        if now and stop == a.GATE:
            raise ValueError("obstacle")

    c = controller(check)
    old = c.path.copy()
    c.update(1510, estimate(gap=c.path[1502, 2] - 402, tick=1502))
    assert calls == [a.GATE, a.GATE, 1510]
    assert c.reason == "obstacle"
    np.testing.assert_array_equal(c.path, old)
    assert c.end == 1510 + a.BRAKE
    c.update(1520, estimate(tick=1515))
    assert c.status == "braked"


@pytest.mark.parametrize(("x", "expected"), [(0.1, "entry"), (0.4, "braked")])
def test_delayed_moving_gate(x, expected):
    c = controller()
    exposure = a.GATE - 9
    c.update(a.GATE, estimate(x, gap=c.path[exposure, 2] - 402, tick=exposure))
    assert c.status == expected
    assert c.gate.obs.bottom[2] == pytest.approx(7.0)
    assert c.grip[a.LIFT] == pytest.approx(0.05)
    assert c.grip[a.RELEASE] == pytest.approx(0.32)
    end = a.SEAT if expected == "entry" else c.end
    q = c.q[a.LIFT : end + 1]
    assert np.min(abs(np.diff(q, axis=0)).max(1)) > 1e-12
    z = np.array(
        [
            st.KIN.forward_kinematics("right", v).position[2] * 1000 - 402
            for v in c.q[a.GATE - 2 : end + 1]
        ]
    )
    assert np.all(np.diff(z) < 0)
    assert z[-1] == pytest.approx(-52 if expected == "entry" else 3.76, abs=0.001)


def test_bad_fit_brakes_before_gate():
    c = controller()
    c.update(1500, estimate(pitch=25, tick=1492))
    assert c.status == "braked"
    assert c.end < a.GATE
    assert c.grip[c.end] == pytest.approx(0.05)
    assert np.max(abs(c.q[c.end] - c.q[c.end - 1])) < 1e-6


def test_worker_poll_and_fault():
    from concurrent.futures import Future

    pending = Future()
    c = controller()
    assert not c.receive(900, pending)
    assert not c.splices
    pending.set_exception(ValueError("missing silhouette"))
    assert c.receive(901, pending)
    assert c.status == "braked"
    assert c.end == 901 + a.BRAKE
    assert "missing silhouette" in c.reason
    pos, vel, grip = c.sample(c.end)
    assert grip == pytest.approx(0.05)
    assert np.linalg.norm(vel) < 0.001
    pos[:] = 0
    assert np.linalg.norm(c.sample(c.end)[0]) > 0
    with pytest.raises(IndexError):
        c.sample(c.end + 1)
