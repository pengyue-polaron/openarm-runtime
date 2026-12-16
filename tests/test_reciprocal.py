"""Task 2 reciprocal regressions. In-process MuJoCo and mock campaign only."""

import json
import sys
from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from openarm_runtime.collection.campaign import Ledger
from openarm_runtime.control import autofactory as factory
from openarm_runtime.control import reciprocal as sim


@pytest.mark.parametrize(
    ("diameter", "mu", "loaded"),
    [(11, 0.85, sim.WHITE), (6, 1.0, sim.YELLOW), (18, 0.85, sim.YELLOW), (18, 0.85, sim.WHITE)],
)
def test_reciprocal_physical_model(diameter, mu, loaded):
    twin = sim.station(diameter, mu, loaded=loaded)
    m, d = twin.model, twin.data
    assert m.body(sim.YELLOW).mass[0] > m.body(sim.WHITE).mass[0]
    assert m.body(sim.YELLOW).ipos[2] < m.body(sim.WHITE).ipos[2]
    for side in ("left", "right"):
        pads = sim.dp.pads(m, side)
        assert len(pads) == 6
        assert np.allclose(m.geom_friction[list(pads), 0], mu)
        a, b = [d.geom(f"{side}_f{i}_1").xpos for i in (1, 2)]
        assert np.linalg.norm(a - b) * 1000 - 10 == pytest.approx(97.4)
    beads = [d.body(f"bead{i}").id for i in range(sim.LOADS[diameter])]
    assert sim.inside(d, beads, loaded).all()
    assert np.allclose(m.geom_size[m.body_geomadr[beads], 0] * 2000, diameter)
    assert m.neq == 0


@pytest.mark.parametrize("z", [-10, 0, 10])
def test_right_trajectory(z):
    white, yellow = sim.INITIAL
    dest = next(sim.layouts(26, 1))[1]
    m = sim.plan("right", yellow, white, dest, z)
    samples = m.samples
    assert max(abs(np.degrees(s.q_right[6])) for s in samples) < 50
    assert m.ends["wait"] - m.ends["pour"] == 150
    assert m.ends["pour"] - m.ends["lower"] >= 480
    assert samples[m.ends["close"]].gripper_right == 0.5
    assert samples[-1].gripper_right == 1
    assert all(np.array_equal(s.q_left, sim.dp.KIN.ready_rad["left"]) for s in samples)
    arc = sim.dp.ReturnArc(z_offset=z)
    x, y, h, az, tilt, skew = arc.point(white, arc.angle)
    lip = np.array([x, y, h]) + sim.dp.rot(az + skew) @ sim.dp.rot(-tilt, "x") @ [0, 37, 44]
    assert np.linalg.norm(lip[:2] - white) == pytest.approx(32)
    assert 15 <= lip[2] - 88 - z <= 22


def test_wrong_side_and_friction_rejected():
    with pytest.raises(ValueError, match="White"):
        sim.plan("right", *sim.INITIAL, sim.INITIAL[0])
    with pytest.raises(ValueError, match="friction"):
        sim.station(11, 1.4)


def test_continuous_trial_preserves_every_body(monkeypatch):
    stations = []
    make = sim.station

    def create(*args):
        stations.append(make(*args))
        return stations[-1]

    seen = []

    def inspect(t, m, dest, beads, survivors, trace):
        assert t is stations[0]
        seen.append((m.side, t.data.time, tuple(beads), survivors.copy()))
        survivors[0] = False
        sim.mj.mj_step(t.model, t.data)
        return {"receiver": 23, "perfect": 23, "errors": ""}

    monkeypatch.setattr(sim, "station", create)
    monkeypatch.setattr(sim, "pour", inspect)
    monkeypatch.setattr(sim, "plan", lambda side, *a: Mock(side=side))
    sim.trial(11, 0, 0.85)
    assert len(stations) == 1
    assert [s[0] for s in seen] == ["left", "right"] * 5
    assert len({s[2] for s in seen}) == 1
    np.testing.assert_allclose([s[1] for s in seen], np.arange(10) * 0.001)
    assert [s[3].sum() for s in seen] == [24] + [23] * 9


@pytest.mark.parametrize("fault", [False, True])
def test_record_boundary_and_reset_checkpoint(tmp_path, monkeypatch, fault):
    events = []

    class Episode:
        def __init__(self, *args, task):
            assert task == factory.BEAD_TASK

        @contextmanager
        def record(self):
            events.append("start")
            yield
            events.append("end")

        def review(self, result):
            return {**result, "status": "clean", "reasons": []}

    class Arms:
        stop_requested = False
        client = object()

        def pour_cup(self, side, white, yellow, dest, *, out, record, bead_mm):
            with record():
                events.append(side)
            return {"post": [dest.tolist(), yellow.tolist()], "shift_mm": 0.1}

        def return_beads(self, w, y, dest, *, bead_mm, out):
            events.append("right")
            if fault:
                raise RuntimeError("grip")
            return np.array([w, dest]), {"tilt_deg": 114.0, "clearance_mm": 18.0}

    monkeypatch.setattr(factory, "Take", Episode)
    ledger = Ledger(tmp_path)
    targets = list(sim.layouts(26, 2))
    args = Arms(), ledger, None, "test", tmp_path, targets, 2, sim.INITIAL, 11
    if fault:
        with pytest.raises(RuntimeError, match="grip"):
            factory.collect_reciprocal(*args)
        assert not ledger.rows
        assert json.loads((tmp_path / "pending_reset.json").read_text())["phase"] == "reset"
        with pytest.raises(RuntimeError, match="inventory"):
            factory.collect_reciprocal(*args)
        assert events == ["start", "left", "end", "right"]
    else:
        factory.collect_reciprocal(*args)
        assert events == ["start", "left", "end", "right"] * 2
        assert not (tmp_path / "pending_reset.json").exists()
        np.testing.assert_allclose([r["post"] for r in ledger.clean], targets)


def test_offline_cli_never_enters_live_path(tmp_path, monkeypatch):
    for name in ("idle", "run", "Scene", "Agent", "load_collection_config"):
        monkeypatch.setattr(factory, name, Mock(side_effect=AssertionError(name)))
    benchmark = Mock(return_value=[{"receiver": 24}])
    monkeypatch.setattr(sim, "benchmark", benchmark)
    monkeypatch.setattr(sim, "qualified", lambda r: r["receiver"] == 24)
    monkeypatch.setattr(
        sys, "argv", ["factory", "simulate", "--reciprocal", "--root", str(tmp_path)]
    )
    factory.main()
    benchmark.assert_called_once_with(tmp_path, 5, 4, (11, 6))
    monkeypatch.setattr(sys, "argv", ["factory", "simulate", "--task", "task3", "--reciprocal"])
    with pytest.raises(SystemExit):
        factory.main()


@pytest.mark.parametrize("residual", [0.70, 1.00, 1.50])
def test_flared_base_at_test_height(residual):
    from openarm_runtime.control.cup_scene import ROLES, Scene

    scene = Scene.__new__(Scene)
    images = {key: np.zeros((24, 32, 3), dtype=np.uint8) for key in ROLES}
    xy = sim.INITIAL[1]
    scene.pose = Mock(
        side_effect=[
            (np.r_[xy, 273.82, 0, 0, 0], np.full(5, 1.06)),
            (np.r_[xy, 255.78, 0, 0, 0], np.full(5, residual)),
        ]
    )
    if residual == 1.00:
        with pytest.raises(ValueError, match="Ambiguous"):
            scene.lift(images, xy, "right")
    else:
        rise = scene.lift(images, xy, "right")["rise_mm"]
        assert rise == pytest.approx(7.78 if residual == 0.70 else 25.82)


def test_live_layout_guard_and_test_lift():
    from openarm_runtime.control.cup_peek import check_layout

    with pytest.raises(RuntimeError, match="layout"):
        check_layout(np.array([[335, 60], [349, -65]]))
    with pytest.raises(ValueError, match="placement"):
        sim.plan("right", sim.INITIAL[1], sim.INITIAL[0], [259.0, -75.0])
    with pytest.raises(ValueError, match="grip"):
        sim.plan("right", sim.INITIAL[1], sim.INITIAL[0], [365.0, -75.0], clamp=0.42)
    for clamp in (0.5, 0.46):
        m = sim.plan("right", sim.INITIAL[1], sim.INITIAL[0], [365.0, -75.0], clamp=clamp)
        assert m.samples[m.ends["close"]].gripper_right == pytest.approx(clamp)

        def tcp(k, m=m):
            return sim.dp.KIN.forward_kinematics(
                "right", m.samples[m.ends[k]].q_right + sim.dp.BIAS
            ).position

        np.testing.assert_allclose(tcp("test") - tcp("close"), [0, 0, 0.025], atol=1e-7)


def test_live_skips_sweep_and_bounds_intervention(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    ledger = Ledger(tmp_path)
    args = SimpleNamespace(
        name="unused", goal=1, attempts=1, reciprocal=True, reference=tmp_path, bead_mm=18
    )
    cfg = Mock()
    cfg.dataset_root_for.return_value = tmp_path / "dataset"
    for name in ("idle", "check_recording"):
        monkeypatch.setattr(factory, name, Mock())
    monkeypatch.setattr(factory.signal, "signal", Mock())
    monkeypatch.setattr(factory.plans, "register_left", Mock())
    monkeypatch.setattr(sim, "benchmark", Mock(side_effect=AssertionError("offline sweep")))
    scene = Mock()
    monkeypatch.setattr(factory, "Scene", lambda *_: nullcontext(scene))
    agent = Mock(stage="test", loaded=True)
    agent.policy.poll.return_value = None
    agent.policy.pid = 1
    agent.policy.wait.side_effect = subprocess.TimeoutExpired("policy", 5)
    agent.safe_setdown_and_park.side_effect = RuntimeError("setdown failed")
    agent.observe_scene.return_value = {
        k: {"upright": True, "xy_mm": p}
        for k, p in zip(("white", "yellow"), sim.INITIAL, strict=True)
    }
    monkeypatch.setattr(factory, "Agent", lambda *_: agent)
    monkeypatch.setattr(factory, "collect_reciprocal", Mock())
    with pytest.raises(RuntimeError, match="setdown failed"):
        factory.run(args, ledger, cfg)
    agent.policy.wait.assert_called_once_with(timeout=5)
    agent.policy.kill.assert_not_called()
    agent.policy.terminate.assert_not_called()
    assert json.loads((tmp_path / "status.json").read_text())["phase"] == "intervention"
