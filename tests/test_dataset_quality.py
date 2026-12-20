"""Offline metrics and cross-repository parity, using synthetic episodes only."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from openarm_runtime.collection.quality import (
    OPENARM_THRESHOLDS,
    audit_dataset,
    compute_active_indices,
    find_joint_action_step_violation,
    smoothness_metrics,
    spatial_diversity,
)
from openarm_runtime.contracts import FEATURE_NAMES
from openarm_runtime.control.openarm_model import OpenArmKinematics


def test_first_violation_is_strict_and_excludes_grippers():
    actions = np.zeros((4, 16))
    actions[1, 7] = 50
    actions[1:, 1] = 5
    actions[2:, 9] = -6
    actions[3, 0] = 10
    assert find_joint_action_step_violation(actions[:2], max_step_deg=5) is None
    bad = find_joint_action_step_violation(iter(actions), max_step_deg=5)
    assert bad.frame_index == 2
    assert bad.joint_name == "right_joint_2.pos"
    assert bad.step_deg == -6
    assert "1->2" in bad.describe()
    with pytest.raises(ValueError, match="sample"):
        find_joint_action_step_violation([[1]], max_step_deg=1)
    with pytest.raises(ValueError, match="positive"):
        find_joint_action_step_violation([], max_step_deg=0)


def test_smoothness_jerk_and_pause_exclude_resets():
    values = np.array([0, 0, 1, 1, 1, 3, 3, 100, 101, 101, 102], dtype=float)
    episodes = np.repeat([0, 1], [7, 4])
    actions = np.repeat(values[:, None], 16, axis=1)
    result = smoothness_metrics(actions, episodes, fps=2, max_step_deg=1)
    assert result["max_step_deg"] == 2
    assert result["p95_speed_deg_s"] == 4
    assert result["violation_frames"] == 1
    assert result["violations"][0]["frames"] == [5]
    # Third differences are -2, 1, 2, -4 and 2, scaled by fps cubed.
    assert result["rms_jerk_deg_s3"] == pytest.approx(8 * np.sqrt(29 / 5))
    assert result["leading_still_pct"] == pytest.approx(100 / 9)
    assert result["trailing_still_pct"] == pytest.approx(100 / 9)
    assert result["mid_still_pct"] == pytest.approx(300 / 9)
    assert result["longest_mid_pause_s"] == 1


def test_short_and_all_idle():
    result = smoothness_metrics(np.zeros((4, 16)), [0, 1, 1, 1], fps=30)
    assert result["leading_still_pct"] == 100
    assert result["trailing_still_pct"] == result["mid_still_pct"] == 0
    assert result["rms_jerk_deg_s3"] == 0
    np.testing.assert_array_equal(compute_active_indices(np.zeros((4, 16)), [0, 1, 1, 1]), [0, 1])
    assert compute_active_indices(np.empty((0, 16)), []).size == 0


@pytest.mark.parametrize(("side", "offset"), [("left", 0), ("right", 8)])
def test_tcp_spans_and_missing_events(side, offset):
    states = np.zeros((6, 16))
    states[:, offset + 7] = [-60, -25, -58] * 2
    states[3:, offset + 1] = [12, 20, 30]
    report = spatial_diversity(states, np.repeat([0, 1], 3))
    kin = OpenArmKinematics(prefer_mink=False)
    for i, event in enumerate(("start", "grasp", "release")):
        points = [
            kin.forward_kinematics(side, np.deg2rad(states[row, offset : offset + 7])).position
            for row in (i, i + 3)
        ]
        span = np.abs(points[1] - points[0]) * 1000
        assert span.max() > 0
        assert report[side][event]["count"] == 2
        np.testing.assert_allclose(report[side][event]["span_mm"], span, atol=1e-10)
        np.testing.assert_allclose(report[side][event]["std_mm"], span / 2, atol=1e-10)
    other = "left" if side == "right" else "right"
    assert report[other]["grasp"] == {"count": 0, "span_mm": None, "std_mm": None}
    assert report[other]["release"]["count"] == 0


def test_idle_preview_boundaries_equal_threshold_and_resumption():
    values = np.zeros((11, 16))
    values[5:, 8] = -0.5
    values[6:, 7] = 0.75
    values[7:, 15] = 1.0
    values[9:] = 20
    indices = compute_active_indices(values, [0] * 9 + [1, 1], window_steps=2)
    np.testing.assert_array_equal(indices, [3, 4, 5, 6, 9])
    assert indices.dtype == np.int64


def test_openpi_parity(monkeypatch, tmp_path):
    # Thor can run all other tests independently of a training installation.
    default = Path(__file__).resolve().parents[2] / "g3vla-workspace/openpi_cam"
    source = Path(os.environ.get("OPENPI_CAM_ROOT", default)) / "src"
    if not (source / "openpi/training/idle_filter.py").is_file():
        pytest.skip("Set OPENPI_CAM_ROOT to enable direct openpi parity")
    monkeypatch.syspath_prepend(str(source))
    from openpi.training.idle_filter import IdleFilterConfig
    from openpi.training.idle_filter import compute_active_indices as train_indices

    rng = np.random.default_rng(42)
    episodes = np.repeat(np.arange(6), [1, 2, 16, 21, 92, 503])
    actions = rng.normal(scale=0.05, size=(len(episodes), 16)).cumsum(axis=0).astype(np.float32)
    actions[:19] = 0
    actions[5:12, 15] = 1
    for window in (1, 7, 15, 30, 1100):
        for threshold in (OPENARM_THRESHOLDS, 0.2):
            cfg = IdleFilterConfig(enabled=True, window_steps=window, action_threshold=threshold)
            preview = compute_active_indices(
                actions, episodes, window_steps=window, thresholds=threshold
            )
            np.testing.assert_array_equal(preview, train_indices(actions, episodes, cfg))
    path = tmp_path / "active_indices.json"
    path.write_text(json.dumps({"active_indices": preview.tolist(), "total_frames": len(actions)}))
    explicit = IdleFilterConfig(enabled=True, precomputed_indices_path=str(path))
    np.testing.assert_array_equal(preview, train_indices(None, episodes, explicit))


def test_audit_cli_reorders_shards_and_exports_indices(tmp_path, monkeypatch, capsys):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_dataset_quality import main

    root = tmp_path / "data_fixture"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    info = {
        "codebase_version": "v3.0",
        "total_frames": 6,
        "total_episodes": 2,
        "fps": 30,
        "features": {key: {"names": FEATURE_NAMES} for key in ("observation.state", "action")},
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    actions = np.zeros((6, 16))
    actions[2, 5] = 0.5
    actions[3:] = 15
    table = pa.table(
        {
            "index": range(6),
            "frame_index": [0, 1, 2] * 2,
            "episode_index": [0] * 3 + [1] * 3,
            "action": actions.tolist(),
            "observation.state": actions.tolist(),
        }
    )
    pq.write_table(table.slice(2), root / "data/a.parquet")
    pq.write_table(table.slice(0, 2), root / "data/b.parquet")
    path = tmp_path / "report.json"
    main(
        [
            str(root),
            "--window-steps",
            "1",
            "30",
            "--json",
            str(path),
            "--indices-dir",
            str(tmp_path / "indices"),
        ]
    )
    (report,) = json.loads(path.read_text())
    assert report["idle_preview"]["1"]["skipped_frames"] == 4
    assert report["idle_preview"]["30"]["skipped_pct"] == 50
    assert report["smoothness"]["violation_frames"] == 0
    assert "W=30" in capsys.readouterr().out
    output = tmp_path / "indices" / root.name / "w1/active_indices.json"
    assert json.loads(output.read_text())["active_indices"] == [1, 3]
    pq.write_table(table.slice(1, 2), root / "data/b.parquet")
    with pytest.raises(ValueError, match="global indices"):
        audit_dataset(root)
