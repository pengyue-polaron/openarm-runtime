import cv2
import numpy as np
import pytest

from openarm_runtime.control.wrist_feedback import WristFeedback, fit_hover_map


def image(offset=(0, 0)):
    frame = np.zeros((240, 320, 3), np.uint8)
    center = tuple(np.array([150, 160]) + offset)
    cv2.ellipse(frame, center, (34, 27), 18, 0, 360, (150, 150, 150), 6)
    cv2.rectangle(frame, (115, 40), (185, 115), (190, 10, 10), -1)
    return frame


def test_feedback_stale_hidden_and_repeat():
    loop = WristFeedback(image(), (110, 140, 85, 55))
    assert loop.step(image(), 1, 100_000_002) is None
    assert loop.step(np.zeros_like(image()), 2, 3) is None
    assert loop.step(image(), 2, 4) is None
    hidden = image()
    hidden[120:] = 0
    assert loop.step(hidden, 3, 4) is None


def test_hover_calibration_and_feedback():
    xy = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1], [2, 0], [0, 2]], dtype=float)
    jac = np.array([[0.0, 3.0], [-4.0, 0.0]])
    samples = np.c_[xy, xy @ jac]
    mapping = fit_hover_map(samples)
    loop = WristFeedback(image(), (110, 140, 85, 55))
    position = np.array([2.0, -2.0])
    for i in range(10):
        step = loop.step(image(np.rint(position @ jac).astype(int)), i, i)
        assert step is not None
        position += step @ mapping
    assert np.linalg.norm(position) < 0.25
    samples[1, 2] += 10
    with pytest.raises(ValueError, match="Inconsistent"):
        fit_hover_map(samples)
    samples[:, 0] = 0
    with pytest.raises(ValueError, match="independent"):
        fit_hover_map(samples)
