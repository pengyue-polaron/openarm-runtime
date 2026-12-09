"""Bounded observation retry, independent of model/device I/O."""

from types import SimpleNamespace

import pytest

from vlai_l1_runtime import task_runtime as runtime
from vlai_l1_runtime.pi0_inference import ObservationAlignmentError


@pytest.fixture
def harness(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock.now)
    predictor = object.__new__(runtime.LivePredictor)
    predictor.config = SimpleNamespace(cameras=SimpleNamespace(startup_timeout_s=2))
    predictor._episode_active = True
    predictor.unified = object()
    captures = []

    def capture(*, timeout_s):
        captures.append(timeout_s)
        clock.now += min(0.033, timeout_s)
        return {"agent": SimpleNamespace(metadata=SimpleNamespace(monotonic_ns=len(captures)))}

    predictor.cameras = SimpleNamespace(capture=capture)
    return predictor, clock, captures


def test_transient_mismatch_uses_new_frame_then_succeeds(harness):
    predictor, _, captures = harness
    seen = []

    def build(images):
        stamp = images["agent"].metadata.monotonic_ns
        seen.append(stamp)
        if stamp < 3:
            raise ObservationAlignmentError("history lag_ms=60")
        return "observation", "state"

    predictor._build_observation = build
    assert predictor._capture_observation() == ("observation", "state")
    assert seen == [1, 2, 3]
    assert predictor.alignment_retries == 2
    assert predictor.alignment_retry_elapsed_s == pytest.approx(0.066)
    assert captures[1] == pytest.approx(0.1)
    assert captures[2] == pytest.approx(0.067)


def test_persistent_mismatch_exhausts_one_total_budget(harness):
    predictor, clock, captures = harness

    def build(images):
        raise ObservationAlignmentError("selected_joint_ns=42, latest_force_ns=43")

    predictor._build_observation = build
    with pytest.raises(ObservationAlignmentError, match="latest_force_ns=43"):
        predictor._capture_observation()
    assert clock.now == pytest.approx(0.033 + 0.1)
    assert len(captures) == 5


@pytest.mark.parametrize(
    "error",
    [
        ValueError("observation source timestamp is future or stale"),
        ValueError("camera restarted or source did not increase"),
        RuntimeError("Unified history failed: Unified joint history regressed or has a gap"),
        RuntimeError("HKVL serial stream failed"),
    ],
)
def test_source_faults_are_not_retried(harness, error):
    predictor, _, captures = harness

    def build(images):
        raise error

    predictor._build_observation = build
    with pytest.raises(type(error), match=str(error)):
        predictor._capture_observation()
    assert len(captures) == 1


def test_pi0_does_not_retry_alignment(harness):
    predictor, _, captures = harness
    predictor.unified = None

    def build(images):
        raise ObservationAlignmentError("skew")

    predictor._build_observation = build
    with pytest.raises(ObservationAlignmentError, match="skew"):
        predictor._capture_observation()
    assert len(captures) == 1


def test_finish_during_retry_prevents_more_observation_work(harness):
    predictor, _, captures = harness

    def build(images):
        predictor._episode_active = False
        raise ObservationAlignmentError("skew")

    predictor._build_observation = build
    with pytest.raises(RuntimeError, match="episode ended"):
        predictor._capture_observation()
    assert len(captures) <= 2


def test_camera_timeout_keeps_alignment_diagnostics(harness):
    predictor, _, captures = harness
    capture = predictor.cameras.capture

    def timed_capture(**kwargs):
        if captures:
            raise TimeoutError("no new frames")
        return capture(**kwargs)

    def build(images):
        raise ObservationAlignmentError("lag_ms=70")

    predictor.cameras.capture = timed_capture
    predictor._build_observation = build
    with pytest.raises(ObservationAlignmentError, match="lag_ms=70"):
        predictor._capture_observation()


def test_real_history_and_builder_recover_without_relaxing_skew(harness, monkeypatch):
    from test_pi0_inference import NS, builder, images
    from test_unified_inference import EpisodeHistory, features, sample

    predictor, clock, captures = harness
    history = EpisodeHistory(features())
    state, force = sample(0)
    history.append(state, force, now_ns=state.metadata.monotonic_ns)
    predictor.unified = history
    predictor.builder = builder()
    monkeypatch.setattr(
        runtime.time, "monotonic_ns", lambda: NS + 60_000_000 + round(clock.now * 1e9)
    )

    def capture(*, timeout_s):
        captures.append(timeout_s)
        clock.now += 0.033
        if len(captures) == 2:
            for i in (1, 2):
                state, force = sample(i)
                history.append(state, force, now_ns=state.metadata.monotonic_ns)
        return images(
            sequence=len(captures), source=NS + 60_000_000 + (len(captures) - 1) * 33_000_000
        )

    predictor.cameras.capture = capture
    observation, selected = predictor._capture_observation()
    assert predictor.alignment_retries == 1
    assert selected.metadata.monotonic_ns == sample(2)[0].metadata.monotonic_ns
    assert observation.payload["interaction_mask"].sum() == 3
    assert NS + 93_000_000 - selected.metadata.monotonic_ns < 50_000_000
    assert observation.oldest_source_ns == selected.metadata.monotonic_ns


@pytest.mark.parametrize("fault", ["future", "stale", "restart", "regression"])
def test_invalid_camera_is_rejected_before_retryable_history_match(harness, monkeypatch, fault):
    from dataclasses import replace

    from test_pi0_inference import NS, builder, images, state

    from vlai_l1_runtime.collection.schema import CameraSample

    predictor, _, captures = harness
    predictor.builder = builder()
    predictor.builder.build(state(), images(), now_ns=NS)
    frames = images(sequence=1, source=NS + 10_000_000)
    item = frames["agent"]
    fields = {
        "future": {"monotonic_ns": NS + 100_000_000},
        "stale": {"monotonic_ns": 0},
        "restart": {"stream_epoch": "changed"},
        "regression": {"monotonic_ns": NS - 1},
    }[fault]
    frames["agent"] = CameraSample(replace(item.metadata, **fields), item.image)
    monkeypatch.setattr(runtime.time, "monotonic_ns", lambda: NS + 20_000_000)

    def capture(**kwargs):
        captures.append(kwargs)
        return frames

    def snapshot(stamp):
        pytest.fail("invalid camera reached history matching")

    predictor.cameras.capture = capture
    predictor.unified = SimpleNamespace(snapshot=snapshot)
    with pytest.raises(ValueError, match=r"future or stale|restarted or source"):
        predictor._capture_observation()
    assert len(captures) == 1
