import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vlai_l1_runtime.policy_recording import ROLES, record


class Source:
    def __init__(self, count, fail=False):
        self.count = count
        self.fail = fail

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def capture(self, **_):
        self.count[0] += 1
        if self.fail and self.count[0] == 3:
            raise RuntimeError("camera disconnected")
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        rgb[:, :, 0] = 240
        return {
            role: SimpleNamespace(
                image=rgb,
                metadata=SimpleNamespace(
                    monotonic_ns=self.count[0] * 33333333,
                    source_sequence=self.count[0],
                    stream_epoch="test",
                ),
            )
            for role in ROLES
        }


def test_segmented_video_decodes_and_preserves_timestamps(tmp_path):
    count = [0]
    record(
        None,
        tmp_path,
        lambda: count[0] >= 7,
        source_factory=lambda _: Source(count),
        segment_frames=3,
    )
    assert (tmp_path / "ready").exists()
    status = json.loads((tmp_path / "recording.json").read_text())
    assert status["status"] == "completed"
    for role in ROLES:
        decoded = 0
        for path in sorted(tmp_path.glob(f"{role}-*.avi")):
            cap = cv2.VideoCapture(str(path))
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                assert image[:, :, 2].mean() > 220  # RGB red encoded as BGR red
                decoded += 1
            cap.release()
        assert decoded == 7
        with (tmp_path / f"{role}_frames.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 7
        assert int(rows[-1]["source_monotonic_ns"]) == 7 * 33333333
        assert int(rows[-1]["segment"]) == 2


def test_failure_closes_video_and_marks_partial_recording(tmp_path):
    count = [0]
    with pytest.raises(RuntimeError, match="disconnected"):
        record(None, tmp_path, lambda: False, source_factory=lambda _: Source(count, True))
    status = json.loads((tmp_path / "recording.json").read_text())
    assert status["status"] == "failed"
    assert status["frames"]["agent"] == 2
    cap = cv2.VideoCapture(str(tmp_path / "agent-0000.avi"))
    assert cap.read()[0]
    cap.release()
