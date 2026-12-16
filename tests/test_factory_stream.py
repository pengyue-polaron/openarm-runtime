"""No listeners or sockets, including when testing the real backend."""

import socket
from threading import Event

import numpy as np
import pytest

from openarm_runtime.control import route_a as a
from openarm_runtime.control import route_stream as rs
from openarm_runtime.control.autofactory import main
from openarm_runtime.control.backends import RealOap1Backend
from openarm_runtime.control.factory_sim import agent_simulate
from openarm_runtime.control.skill_server import OpenArmSkillService
from openarm_runtime.control.tube_alignment import Observation
from openarm_runtime.control.tube_factory import Loopback


def plan(check=lambda *_: None):
    return a.RollingInsertion([255, -165, 248], [265, 15, 306], "yellow", check)


def fit(p, t):
    return a.Estimate(t, Observation(p.path[t, :3] - a.LEVER - p.hole, np.zeros(2), 25.0, 0.2), 0.1)


def test_slow_checker_cannot_block_or_rewrite():
    started, finish = Event(), Event()

    def slow(t, *_):
        if t:
            started.set()
            finish.wait(2)

    p = plan(slow)
    s = rs.RouteStream(p)
    try:
        for i in range(901):
            s.read(i)
        assert s.submit(892, fit, p, 892)
        assert started.wait(1)
        for i in range(901, 930):
            q, *_ = s.read(i)
            np.testing.assert_array_equal(q, p.q[i])
        f = s.pending
        finish.set()
        f.result(2)
        assert s.buffer.plan is p
        assert s.late == 1
        assert s.read(930)[-1] is False
        assert s.stop == 930
    finally:
        finish.set()
        s.close()


def test_unchecked_discontinuity_rejected():
    p = plan()
    for degree in range(3):
        candidate = plan()
        candidate.q[900:907, 0] += 1e-4 * np.arange(7) ** degree
        with pytest.raises(ValueError, match="Discontinuous"):
            rs.continuity(p, candidate, 900)


def test_loopback_brakes_preserving_grip(monkeypatch):
    import time

    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pytest.fail("socket opened"))
    p = plan()

    class Memory(Loopback):
        def feedback(self, b):
            b._gl, b._gr = 0.5, 0.5
            b._last_rx = dict.fromkeys(("left", "right"), time.monotonic())

        def advance(self, b, i, s):
            self.feedback(b)
            if i == 1099:
                service.stop()

    wire = Memory(None, None)
    service = OpenArmSkillService(RealOap1Backend(loopback=wire))
    s = rs.RouteStream(p)
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    def sleep(dt):
        now[0] += dt

    monkeypatch.setattr(time, "sleep", sleep)
    try:
        result = service.stream_route_a(s)
        assert not result["ok"]
        assert result["reason"] == "cancelled"
        assert len(wire.packets) == 1101 + a.BRAKE
        packets = [r for _, r in wire.packets]
        q = np.array([r[3] for r in packets])
        assert np.max(abs(np.diff(q[:, :7], axis=0))) < 0.012
        assert q[-1, 7] == q[1099, 7]
        np.testing.assert_allclose(q[-1, :7], p.q[1100 + a.BRAKE // 2])
        np.testing.assert_allclose(packets[-1][4], 0)
        np.testing.assert_allclose(service.backend._hold_qr, q[-1, :7])
        assert service.backend._hold_gr == pytest.approx(0.05)
    finally:
        s.close()
        service.close()


@pytest.mark.parametrize("task", ["task1", "task2", "task3"])
def test_agent_contract(task, monkeypatch):
    from openarm_runtime.control import factory_sim
    from openarm_runtime.control.skill_client import SkillClient
    from openarm_runtime.control.skill_server import build_skill_service

    monkeypatch.setattr(
        factory_sim,
        "simulate",
        lambda args: {"ok": True, "offline": True, "task": args.task, "episodes": args.goal},
    )
    service = build_skill_service("dryrun")
    try:
        result = SkillClient(service).call(
            "simulate_factory", task=task, reciprocal=task == "task2", goal=3
        )
        assert result["task"] == task
        assert result["offline"]
        assert result["episodes"] == 3
    finally:
        service.close()


def test_reject_live_and_bad_modes(monkeypatch):
    import sys

    for args in (
        ["run", "--task", "task1"],
        ["simulate", "--task", "task1", "--reciprocal"],
        ["simulate", "--task", "task3", "--tube", "red"],
    ):
        monkeypatch.setattr(sys, "argv", ["factory", *args])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
    with pytest.raises(ValueError, match="reciprocal"):
        agent_simulate({"task": "task2", "goal": 1})


@pytest.mark.parametrize("fault", ["overrun", "stale", "vision", "collision"])
def test_fallback_stays_on_checked_curve(fault):
    def check(t, *_):
        if t and fault == "collision":
            raise ValueError("obstacle")

    p = plan(check)
    s = rs.RouteStream(p)
    try:
        for i in range(901):
            s.read(i)
        if fault in ("vision", "collision"):

            def observe():
                if fault == "vision":
                    raise RuntimeError("sensor error")
                return fit(p, 892)

            assert s.submit(892, observe)
            s.pending.result(timeout=2)
        elif fault == "stale":
            for i in range(901, a.GATE - 300):
                s.read(i)
        start = s.tick + 1
        for j in range(a.BRAKE + 1):
            q, v, g, last = s.read(start + j, overrun=fault == "overrun")
            np.testing.assert_allclose(q, s.buffer.curve(start + rs.CLOCK[j]))
            assert last == (j == a.BRAKE)
            assert g == pytest.approx(0.05)
        np.testing.assert_allclose(v, 0)
        assert s.fault
        assert s.buffer.plan is p
        assert s.stop == start
        assert not s.submit(start, fit, p, start)
    finally:
        s.close()
