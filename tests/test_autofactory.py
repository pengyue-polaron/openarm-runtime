"""Task 2 offline control, admission, quarantine and resume contracts."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from openarm_runtime.collection.campaign import Ledger, Take, audit
from openarm_runtime.control import cup_layouts as layouts
from openarm_runtime.control import cup_transfer as transfer
from openarm_runtime.control.agent_api import Agent, positions

ROLES = ("agent", "agent_2", "agent_3", "agent_4", "agent_5", "wrist_left", "wrist_right")


def raw(tmp_path, bag="abc", delta=1):
    path = tmp_path / "recordings" / "campaign" / bag
    path.mkdir(parents=True)
    health = {
        "camera_sequence_gaps": dict.fromkeys(ROLES, 0),
        "max_camera_age_ns": 40000000,
        "max_state_action_skew_ns": 1000000,
        "max_robot_camera_skew_ns": 10000000,
    }
    manifest = {
        "episode_health": health,
        "status": "finalized",
        "disposition": "save",
        "automatic_export": False,
        "fps": 30,
        "sampled_frames": 2,
        "camera_roles": ROLES,
        "bag_id": bag,
    }
    (path / "episode.json").write_text(json.dumps(manifest))
    with (path / "samples.jsonl").open("w") as stream:
        for i in range(2):
            seq = dict.fromkeys(ROLES, 99 + i)
            seq["wrist_left"] = 99 + i * delta
            spans = {
                "observation.images." + k: [7 * i + j, 1, 480, 640] for j, k in enumerate(ROLES)
            }
            stream.write(json.dumps({"timing": {"camera_sequence": seq}, "images": spans}) + "\n")
    (path / "frames.bin").write_bytes(b"x" * 14)
    return path


@pytest.mark.parametrize("delta", [0, 2, -1])
def test_exact_sequence_and_quarantine(tmp_path, delta):
    take = Take(None, SimpleNamespace(record_camera_roles=ROLES), "campaign")
    result = {"peak": {"clearance_mm": 24, "edge_px": [1] * 5, "tilt_deg": 110}, "shift_mm": 0.5}
    take.path = raw(tmp_path, delta=delta)
    row = take.review(result)
    assert "wrist_left frame 1" in row["reasons"][0]
    assert take.path.is_dir()
    assert "quarantine" in take.path.parts
    ledger = Ledger(tmp_path)
    ledger.append(row)
    second = Take(*take.args[:3])
    second.path = raw(tmp_path, "def")
    ledger.append(second.review(result))
    resumed = Ledger(tmp_path)
    assert len(resumed.rows) == 2
    assert len(resumed.clean) == 1
    assert resumed.clean[0]["raw"] == str(second.path)


def test_truncated_payload(tmp_path):
    path = raw(tmp_path)
    (path / "frames.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="payload"):
        audit(path, ROLES)


def test_forbid_park_during_carry(tmp_path, monkeypatch):
    agent = Agent(None, tmp_path)
    agent.loaded = True
    agent.stage = "moving"
    agent.feedback = Mock(return_value={})
    stop = Mock()
    monkeypatch.setattr("openarm_runtime.control.agent_api.sp.run", stop)
    with pytest.raises(RuntimeError, match="empty Ready"):
        agent.safe_setdown_and_park()
    stop.assert_not_called()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("bad", [-55, 50, 56, np.nan])
def test_both_wrist_limits(side, bad):
    s = transfer.plan(layouts.INITIAL_WHITE, layouts.INITIAL_YELLOW, layouts.SMOKE).samples[0]
    q = getattr(s, "q_" + side).copy()
    q[6] = np.radians(bad)
    with pytest.raises(ValueError, match="margin"):
        transfer.check_joints([s, replace(s, **{"q_" + side: q})])


def test_reject_unsafe_intermediate_spacing():
    with pytest.raises(ValueError, match="spacing"):
        transfer.plan([390, 85], [288, -10], [499, -10])


def test_smoke_plan_returns_ready():
    motion = transfer.plan(layouts.INITIAL_WHITE, layouts.INITIAL_YELLOW, layouts.SMOKE)
    assert motion.side == "right"
    assert motion.ends["close"] < motion.ends["test"] < motion.ends["place"]
    np.testing.assert_allclose(motion.samples[-1].q_right, motion.samples[0].q_right, atol=1e-10)
    assert all(s.gripper_right == transfer.CLAMP for s in motion.part("test", "place").samples)
    assert motion.samples[-1].gripper_right == 1


def test_unconfirmed_scene():
    with pytest.raises(RuntimeError, match="white"):
        positions({"white": {"upright": False}})


def test_resume_after_transfer(tmp_path):
    from openarm_runtime.collection.campaign import write_json
    from openarm_runtime.control.autofactory import scene_seed

    ledger = Ledger(tmp_path)
    scene = [[371, 121], [380, -45]]
    write_json(tmp_path / "transfer.json", {"attempt": 1, "positions": scene})
    assert scene_seed(ledger) == (scene, True)
    with pytest.raises(RuntimeError, match="override"):
        scene_seed(ledger, [371, -44])
    ledger.append({"status": "clean", "post": [[330, 165], [380, -45]]})
    assert scene_seed(ledger, [376, -22]) == ([[330, 165], [376, -22]], False)
    with pytest.raises(RuntimeError, match="seed"):
        scene_seed(ledger, [np.nan, 0])


def test_warm_campaign_replaces_gap_then_resumes(tmp_path, monkeypatch):
    from openarm_runtime.control import autofactory as factory

    calls = []

    class Episode:
        def __init__(self, *args):
            self.record = None

        def review(self, result):
            status = "quarantine" if len(calls) == 1 else "clean"
            return {
                **result,
                "reasons": ["gap"] if status == "quarantine" else [],
                "status": status,
            }

    class Station:
        stop_requested = False
        extrema = None
        client = object()

        def reposition_cup(self, arm, color, target, *, white, yellow, out):
            calls.append(id(self.client))
            return white, target

        def pour_cup(self, arm, src, y, dest, **kw):
            return {"post": [dest.tolist(), y.tolist()], "peak": {}, "shift_mm": 0.0}

    monkeypatch.setattr(factory, "Take", Episode)
    ledger = Ledger(tmp_path)
    station = Station()
    rows = [{"layout": [[0, 0], [0, 0], [365 + i, -31], [336 + i, 169]]} for i in range(5)]
    initial = np.array([[340, 166], [395, -22]])
    factory.collect(station, ledger, None, "test", tmp_path, rows, 5, 2, initial, False)
    assert calls == [id(station.client)] * 3
    assert len(ledger.clean) == 2
    ledger = Ledger(tmp_path)
    positions, pending = factory.scene_seed(ledger)
    factory.collect(
        station, ledger, None, "test", tmp_path, rows, 5, 3, np.array(positions), pending
    )
    assert len(ledger.clean) == 3
    assert len(calls) == 4
    assert ledger.rows[-1]["attempt"] == 4
