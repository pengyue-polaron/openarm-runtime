import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from vlai_l1_runtime.collection.ft import FTSample
from vlai_l1_runtime.configuration import load_system_config
from vlai_l1_runtime.contracts import NamedJointVector, SampleMetadata
from vlai_l1_runtime.pi0_inference import Pi0PredictionClient, Pi0Spec
from vlai_l1_runtime.task_definition import FEATURES, load_task
from vlai_l1_runtime.unified_inference import EpisodeHistory, UnifiedFeatures

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_system_config(ROOT / "configs/system/vlai_l1.toml")


def features():
    return UnifiedFeatures(ROOT / "configs/inference/unified")


@pytest.mark.parametrize(
    "case", json.loads((ROOT / "tests/fixtures/unified_features.json").read_text())
)
def test_features_match_training_observations(case):
    encoder = features()
    previous, actual = None, []
    for row in case["short_state"]:
        value, previous = encoder.encode(row[:8], row[8:], previous)
        actual.append(value)
    np.testing.assert_allclose(actual[1:], case["expected_features"], atol=5e-5, rtol=1e-4)


def sample(i, stamp=None, force_stamp=None):
    stamp = 1_000_000_000 + round(i * 1e9 / 30) if stamp is None else stamp
    state = NamedJointVector(dict.fromkeys(FEATURES, 0.0), SampleMetadata(i, stamp), FEATURES)
    force = FTSample((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), force_stamp or stamp, i)
    return state, force


def test_history_padding_causality_and_reset():
    history = EpisodeHistory(features())
    for i in range(12):
        state, force = sample(i)
        history.append(state, force, now_ns=state.metadata.monotonic_ns)
    state, payload, _ = history.snapshot(sample(5)[0].metadata.monotonic_ns)
    assert state.metadata.source_sequence == 5
    assert payload["interaction_mask"].sum() == 6
    assert not payload["interaction_history"][6:].any()
    assert not payload["interaction_dt"][6:].any()
    assert payload["short_state"].shape == (10, 14)
    np.testing.assert_array_equal(payload["short_state"][0], payload["short_state"][4])
    np.testing.assert_array_equal(payload["force_history_mask"], np.ones(10, bool))
    np.testing.assert_array_equal(payload["interaction_history"][0, 16:], np.zeros(6))
    assert EpisodeHistory(features()).rows == []


@pytest.mark.parametrize(
    "fault", ["stale_joint", "stale_force", "skew", "regression", "gap", "capacity"]
)
def test_bad_history_is_rejected(fault):
    history = EpisodeHistory(features())
    state, force = sample(0)
    history.append(state, force, now_ns=1_000_000_000)
    state, force = sample(1)
    now = state.metadata.monotonic_ns
    if fault == "stale_joint":
        now += 100_000_001
    elif fault == "stale_force":
        force = FTSample(force.values, now - 100_000_001, 1)
    elif fault == "skew":
        force = FTSample(force.values, now - 60_000_000, 1)
    elif fault == "regression":
        state, force = sample(0)
    elif fault == "gap":
        state, force = sample(1, stamp=1_200_000_000)
        now = state.metadata.monotonic_ns
    elif fault == "capacity":
        history.rows *= history.features.settings["capacity"]
    with pytest.raises(ValueError, match=r"fresh|skew|regressed|capacity"):
        history.append(state, force, now_ns=now)


def test_unified_manifest_reuses_saved_start_and_requires_matching_spec():
    pi0 = load_task(CONFIG, ROOT / "configs/tasks/push-distance.json")
    unified = load_task(CONFIG, ROOT / "configs/tasks/push-distance-unified.json")
    assert pi0.start_pose == unified.start_pose
    assert pi0.pose == unified.pose
    assert unified.expected_checkpoint["kind"] == "unified"
    assert Pi0Spec.load(unified.inference_spec, kind="unified").endpoint.endswith(":8809")
    with pytest.raises(ValueError, match="unsupported inference"):
        Pi0Spec.load(unified.inference_spec)


def test_unified_client_rejects_pi0_and_accepts_unified(monkeypatch):
    from test_pi0_inference import METADATA, SPEC, connect_fake

    connection = connect_fake(monkeypatch, METADATA)
    with (
        pytest.raises(ValueError, match="pinned native unified"),
        Pi0PredictionClient(SPEC, expected_kind="unified"),
    ):
        pytest.fail("pi0 accepted as Unified")
    assert connection.closed
    assert not connection.sent
    connection = connect_fake(monkeypatch, METADATA | {"kind": "unified"})
    with Pi0PredictionClient(SPEC, expected_kind="unified"):
        pass
    assert connection.closed


def test_live_history_worker_uses_force_source_and_closes(monkeypatch, tmp_path):
    import csv
    import time

    from vlai_l1_runtime import unified_inference as unified

    closed = []

    class Source:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def wait_first(self, **kwargs):
            pass

        def closest(self, *, target_monotonic_ns, timeout_s):
            return FTSample((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), target_monotonic_ns - 1_000_000, 1)

        def __exit__(self, *args):
            closed.append(True)

    monkeypatch.setattr(unified, "HKVLCollectionSource", Source)
    force_log = tmp_path / "force.csv"
    history = unified.UnifiedHistory(
        CONFIG,
        lambda _: sample(0, stamp=time.monotonic_ns())[0],
        force_log_path=force_log,
    ).start()
    try:
        state, payload, force_stamp = history.snapshot(time.monotonic_ns())
        assert payload["interaction_mask"].sum() >= 2
        assert force_stamp < state.metadata.monotonic_ns
        np.testing.assert_array_equal(payload["short_state"][-1, 8:], [1, 2, 3, 4, 5, 6])
    finally:
        history.close()
    assert closed == [True]
    assert not history._thread.is_alive()
    with force_log.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 2
    assert all(float(row["fz_n"]) == 3.0 for row in rows)
    assert all(float(row["right_joint_1_deg"]) == 0.0 for row in rows)
    assert all(int(row["joint_monotonic_ns"]) > int(row["ft_monotonic_ns"]) for row in rows)


@pytest.mark.parametrize("case", ["recovered", "stopped", "gap", "stale_force", "skew"])
def test_delayed_lookup_refreshes_once_and_preserves_guards(monkeypatch, case):
    from types import SimpleNamespace

    from vlai_l1_runtime import unified_inference as unified

    old, force = sample(0, stamp=1_000_000_000)
    fresh_stamp = 1_110_000_000 if case == "gap" else 1_080_000_000
    fresh, _ = sample(1, stamp=fresh_stamp)
    calls = []
    now = [1_005_000_000]

    def lookup(stamp):
        calls.append(stamp)
        now[0] = 1_120_000_000  # descheduled during the first lookup
        return fresh if case != "stopped" and len(calls) > 1 else old

    history = unified.UnifiedHistory(CONFIG, lookup)
    history.episode.append(old, force, now_ns=1_000_000_000)

    def force_lookup(*, target_monotonic_ns, timeout_s):
        assert target_monotonic_ns == fresh_stamp
        history.stop()  # finish after this iteration without a real wait
        stamp = target_monotonic_ns
        if case == "stale_force":
            stamp = 1_000_000_000
        elif case == "skew":
            stamp = 1_025_000_000
        return FTSample(force.values, stamp, 1)

    history.source = SimpleNamespace(closest=force_lookup)
    monkeypatch.setattr(unified.time, "monotonic_ns", lambda: now[0])
    history._sample()
    assert calls == [None, None]  # bounded refresh, never busy polling
    if case == "recovered":
        assert history._error is None
        assert len(history.episode.rows) == 2
        assert history.episode.rows[-1][0] is fresh
    else:
        assert isinstance(history._error, ValueError)
        expected = {
            "stopped": "joint feedback stopped updating",
            "gap": "history regressed or has a gap",
            "stale_force": "fresh real force feedback",
            "skew": "force/joint timestamp skew",
        }[case]
        assert expected in str(history._error)
        assert len(history.episode.rows) == 1
        if case == "stopped":
            assert "selected_age_ms=120.000" in str(history._error)


@pytest.mark.parametrize("fault_during_build", [False, True])
def test_payload_build_does_not_block_sampling_and_uses_frozen_prefix(
    monkeypatch, fault_during_build
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from vlai_l1_runtime import unified_inference as unified

    history = unified.UnifiedHistory(CONFIG, lambda _: None)
    state, force = sample(0)
    history.episode.append(state, force, now_ns=state.metadata.monotonic_ns)
    entered, release = Event(), Event()
    build = history.episode.snapshot

    def slow_build(stamp, *, prefix):
        entered.set()
        assert release.wait(2)
        return build(stamp, prefix=prefix)

    monkeypatch.setattr(history.episode, "snapshot", slow_build)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(history.snapshot, 1_040_000_000)
        try:
            assert entered.wait(2)
            acquired = history._condition.acquire(timeout=0.5)
            assert acquired, "full-prefix payload construction blocks the sampler"
            try:
                state, force = sample(1)
                history.episode.append(state, force, now_ns=state.metadata.monotonic_ns)
                if fault_during_build:
                    history._error = ValueError("test sampling fault")
            finally:
                history._condition.release()
        finally:
            release.set()
        if fault_during_build:
            with pytest.raises(RuntimeError, match="test sampling fault"):
                future.result(timeout=2)
        else:
            _, payload, _ = future.result(timeout=2)
            assert payload["interaction_mask"].sum() == 1
            assert len(history.episode.rows) == 2


@pytest.mark.parametrize("task_name", ["push-distance-unified", "pour-mass-unified"])
def test_predictor_unified_payload_and_episode_reset(monkeypatch, task_name):
    from types import SimpleNamespace

    from vlai_l1_runtime import camera_ipc, task_runtime, unified_inference
    from vlai_l1_runtime.pi0_inference import Pi0Observation

    task = load_task(CONFIG, ROOT / f"configs/tasks/{task_name}.json")
    histories, sent, stopped = [], [], []

    class History:
        def __init__(self, *_, features_directory):
            assert features_directory == task.features_directory
            histories.append(self)

        def start(self):
            return self

        def snapshot(self, stamp):
            assert stamp == 120
            return None, {"short_state": np.ones((10, 14))}, 99

        def stop(self):
            stopped.append(self)

        def close(self):
            self.stop()

    class Client:
        def __init__(self, spec, *, expected_kind):
            assert expected_kind == "unified"
            self.server_metadata = {
                "checkpoint": task.expected_checkpoint,
                "task": "pour_sand" if task.target_mass_g is not None else "distance",
                "features_sha256": hashlib.sha256(
                    (task.features_directory / "features.json").read_bytes()
                ).hexdigest(),
                "history_delivery": "full_causal_prefix",
                "history_capacity": features().settings["capacity"],
            }

        def __enter__(self):
            return self

        def predict(self, observation):
            sent.append(observation)
            return np.zeros((32, 8)), b""

        def close(self):
            pass

    class Cameras:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def capture(self, **_):
            return {
                name: SimpleNamespace(metadata=SimpleNamespace(monotonic_ns=stamp))
                for name, stamp in (("agent", 100), ("wrist_right", 120))
            }

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(unified_inference, "UnifiedHistory", History)
    monkeypatch.setattr(task_runtime, "Pi0PredictionClient", Client)
    monkeypatch.setattr(camera_ipc, "RawCameraBridgeClient", Cameras)
    monkeypatch.setattr(
        task_runtime,
        "Pi0ObservationBuilder",
        lambda *a, **k: SimpleNamespace(
            validate_camera_timestamps=lambda *a, **k: None,
            build=lambda *a, **k: Pi0Observation({"target_distance_cm": 10}, 100, 1),
        ),
    )
    predictor = task_runtime.LivePredictor(CONFIG, task, lambda _: None)
    try:
        predictor.begin_episode()
        _, stamp = predictor()
        assert stamp == 99
        assert sent[-1].payload["short_state"].shape == (10, 14)
        predictor()
        assert len(histories) == 1
        predictor.end_episode()
        assert histories[0] in stopped
        predictor.begin_episode()
        predictor()
        assert len(histories) == 2
    finally:
        predictor.close()


def test_camera_pair_skew_is_not_added_to_history_sampling_lag():
    from dataclasses import replace

    from test_pi0_inference import builder, images

    from vlai_l1_runtime.collection.schema import CameraSample

    history = EpisodeHistory(features())
    for index in range(3):
        state, force = sample(index)
        history.append(state, force, now_ns=state.metadata.monotonic_ns)
    cameras = images(source=1_020_000_000)
    wrist = cameras["wrist_right"]
    cameras["wrist_right"] = CameraSample(
        replace(wrist.metadata, monotonic_ns=1_060_000_000), wrist.image
    )
    old_state, _, _ = history.snapshot(1_020_000_000)
    with pytest.raises(ValueError, match="image/joint source timestamp skew"):
        builder().build(old_state, cameras, now_ns=1_070_000_000)
    selected, _, _ = history.snapshot(1_060_000_000)
    assert selected.metadata.source_sequence == 1
    observation = builder().build(selected, cameras, now_ns=1_070_000_000)
    assert observation.oldest_source_ns == 1_020_000_000
    # A genuinely mismatched pair still fails; no guard or timestamp was relaxed.
    cameras["wrist_right"] = CameraSample(
        replace(wrist.metadata, monotonic_ns=1_090_000_000), wrist.image
    )
    selected, _, _ = history.snapshot(1_090_000_000)
    with pytest.raises(ValueError, match="image/joint source timestamp skew"):
        builder().build(selected, cameras, now_ns=1_090_000_000)


def test_full_16384_history_preserves_prefix_and_stops_at_capacity():
    history = EpisodeHistory(features())
    assert history.features.settings["capacity"] == 16384
    for i in range(16384):
        state, force = sample(i)
        history.append(state, force, now_ns=state.metadata.monotonic_ns)
        if i in (2048, 8192):
            _, payload, _ = history.snapshot(state.metadata.monotonic_ns)
            assert payload["interaction_mask"].sum() == i + 1
    _, payload, _ = history.snapshot(state.metadata.monotonic_ns)
    assert payload["interaction_history"].shape == (16384, 22)
    assert payload["interaction_mask"].all()
    assert payload["interaction_force_mask"].all()
    assert (payload["interaction_dt"] > 0).all()
    np.testing.assert_array_equal(payload["interaction_history"][0], history.rows[0][2])
    np.testing.assert_array_equal(payload["interaction_history"][-1], history.rows[-1][2])
    state, force = sample(16384)
    with pytest.raises(ValueError, match="capacity reached"):
        history.append(state, force, now_ns=state.metadata.monotonic_ns)
