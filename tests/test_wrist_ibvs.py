"""Offline image fixtures and deterministic plants only."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openarm_runtime.control.wrist_ibvs import (
    CharucoCenterExtractor,
    HoverIBVSController,
    LocalJacobianCalibrator,
    RimCenterExtractor,
    ServoAbort,
)

spec = spec_from_file_location(
    "wrist_ibvs_demo", Path(__file__).resolve().parents[1] / "scripts/wrist_ibvs_demo.py"
)
demo = module_from_spec(spec)
spec.loader.exec_module(demo)

J = np.array([[-1970.0, 140.0], [150.0, 1950.0]])
CENTER = np.array([320.0, 180.0])


def test_map_and_damping():
    cal = LocalJacobianCalibrator()
    probes = cal.probe_offsets()
    np.testing.assert_allclose(np.linalg.norm(probes, axis=1), 0.012)
    result = cal.fit(probes @ J.T + CENTER)
    np.testing.assert_allclose(result.J, J)
    assert result.condition < 1.1
    assert result.determinant < 0
    assert result.rms_px < 1e-8
    assert np.linalg.norm(result.J_inv @ J - np.eye(2)) < 0.001
    assert np.linalg.norm(result.J_inv) < np.linalg.norm(np.linalg.inv(J))


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2)),
        np.diag([2000.0, 2000.0]),
        np.diag([-3100.0, 200.0]),
        np.diag([-50.0, 50.0]),
        np.diag([-3e4, 3e4]),
        np.full((2, 2), np.nan),
    ],
)
def test_reject_map(bad):
    cal = LocalJacobianCalibrator()
    with pytest.raises(ValueError, match=r"conditioned|determinant|finite"):
        cal.fit(cal.probe_offsets() @ bad.T)


def test_residual_and_shape():
    cal = LocalJacobianCalibrator()
    uv = cal.probe_offsets() @ J.T + CENTER
    uv[0, 1] += 10
    with pytest.raises(ValueError, match="residual"):
        cal.fit(uv)
    with pytest.raises(ValueError, match="Four"):
        cal.fit(uv[:3])
    with pytest.raises(ValueError, match="probe"):
        LocalJacobianCalibrator(probe_m=0.013)


def controller(**kw):
    return HoverIBVSController(CENTER, np.linalg.inv(J), **kw)


@pytest.mark.parametrize(
    ("pixel", "stamp", "now"),
    [
        (CENTER, 1, 150_000_001),
        (CENTER, 20, 19),
        (None, 1, 2),
        ([np.nan, 0], 1, 2),
        ([1, 2, 3], 1, 2),
    ],
)
def test_latched_abort(pixel, stamp, now):
    loop = controller()
    with pytest.raises(ServoAbort):
        loop.step(pixel, stamp, now)
    with pytest.raises(ServoAbort, match="closed"):
        loop.step(CENTER, 22, 22)
    assert loop.iters == 0


def test_boundaries():
    loop = controller()
    delta = loop.step(CENTER + np.array([1.5, 0]), 1, 150_000_000)
    np.testing.assert_allclose(delta, -0.75 * np.linalg.solve(J, [1.5, 0]))
    with pytest.raises(ServoAbort, match="repeated"):
        loop.step(CENTER, 1, 2)
    loop = controller(max_iters=1)
    assert np.linalg.norm(loop.step(CENTER + np.array([200.0, 100.0]), 1, 1)) == pytest.approx(
        0.006
    )
    assert not loop.step(CENTER + np.array([1.499, 0]), 2, 3).any()
    assert loop.converged


def test_travel_and_iteration_guards():
    loop = controller(max_total_shift_m=0.009)
    loop.step(CENTER + 50, 0, 0)
    with pytest.raises(ServoAbort, match="travel"):
        loop.step(CENTER - 50, 1, 1)
    loop = controller(max_step_m=0.004)
    for i in range(8):
        loop.step(CENTER + 50, i, i)
    assert loop.travel_m == pytest.approx(0.032)
    with pytest.raises(ServoAbort, match="Iteration"):
        loop.step(CENTER + 50, 8, 8)
    with pytest.raises(ValueError, match="parameters"):
        controller(max_step_m=0.007)


def test_charuco_occlusion_and_loss():
    board = cv2.aruco.CharucoBoard(
        (12, 9), 0.015, 0.01125, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    )
    image = np.full((480, 640, 3), 255, np.uint8)
    image[60:420, 80:560] = board.generateImage((480, 360))[:, :, None]
    image[350:] = 255
    detector = CharucoCenterExtractor()
    np.testing.assert_allclose(detector.observe(image, 1, 2), [319.5, 239.5], atol=0.6)
    assert detector.observe(image, 1, 2) is None
    assert detector.observe(image, 2, 150_000_002) is None
    assert detector.observe(np.zeros_like(image), 3, 4) is None


def test_rim():
    def image(x):
        rgb = np.zeros((240, 320, 3), np.uint8)
        cv2.ellipse(rgb, (150 + x, 160), (34, 27), 18, 0, 360, (150, 150, 150), 6)
        cv2.rectangle(rgb, (115, 40), (185, 115), (190, 10, 10), -1)
        return rgb

    tracker = RimCenterExtractor(image(0), (110, 140, 85, 55))
    np.testing.assert_allclose(
        tracker.observe(image(16), 1, 2), tracker.target + np.array([16, 0]), atol=0.1
    )
    assert tracker.observe(image(2), 1, 2) is None
    assert tracker.observe(np.zeros_like(image(0)), 2, 3) is None


def test_droop():
    mm, px, steps = demo.dryrun()
    assert mm < 0.5
    assert px < 1.5
    assert steps <= 5


def test_no_implicit_live():
    for argv in (
        [],
        ["--live"],
        ["--live", "--dryrun"],
        ["--live", "--approve-motion", "--target", "-1", "0"],
    ):
        with pytest.raises(SystemExit) as exc:
            demo.main(argv)
        assert exc.value.code == 2


class FakeHover:
    def __init__(self):
        self.start = np.array([0.242, -0.110, 0.424])
        self.position = self.start.copy()
        self.commands = []
        self.clock = 0

    def state(self):
        return {
            "backend": "real",
            "contacts": [],
            "right": {"tcp": {"position": self.position.tolist(), "quat_wxyz": [0, 1, 0, 0]}},
        }

    def call(self, name, **kw):
        assert name == "move_eef"
        assert kw["linear"]
        assert kw["side"] == "right"
        self.position = np.array(kw["position"])
        assert self.position[2] == self.start[2]
        self.commands.append(self.position.copy())

    def capture(self, **kw):
        frame = SimpleNamespace(
            image=np.zeros((480, 640, 3), np.uint8),
            metadata=SimpleNamespace(monotonic_ns=self.clock),
        )
        return {"wrist_right": frame}

    def sleep(self, s):
        self.clock += round(s * 1e9)


@pytest.mark.parametrize("lose", [True, False])
def test_attended_adapter_with_fakes(monkeypatch, lose):
    plant = FakeHover()

    def observe(*args):
        if lose and plant.commands:
            return None
        return CENTER + J @ ((plant.position - plant.start)[:2] + np.array([0.018, 0]))

    monkeypatch.setattr(
        demo, "time", SimpleNamespace(monotonic_ns=lambda: plant.clock, sleep=plant.sleep)
    )
    monkeypatch.setattr(
        demo, "CharucoCenterExtractor", lambda **kw: SimpleNamespace(observe=observe)
    )
    if lose:
        with pytest.raises(ServoAbort, match="lost"):
            demo.attended(plant, plant, CENTER)
        assert len(plant.commands) == 1
    else:
        demo.attended(plant, plant, CENTER)
        assert len(plant.commands) == 8 + 4
        assert np.linalg.norm(plant.position - plant.start + [0.018, 0, 0]) < 0.0005


def test_directional_returns():
    cal = LocalJacobianCalibrator()
    returns = CENTER + np.array([[2.239, 0], [-1, 0], [0, 5.999], [0, 2]])
    report = cal.return_report(CENTER, returns)
    assert report["hysteresis_px"] == pytest.approx({"X": 3.239, "Y": 3.999})
    with pytest.raises(ServoAbort, match="drift"):
        cal.check_return(CENTER, CENTER + np.array([0, 6.0]))
    with pytest.raises(ValueError, match="probe"):
        LocalJacobianCalibrator(max_center_drift_px=6.1)
    with pytest.raises(ValueError, match="finite"):
        cal.check_return(CENTER, [np.nan, 0])


def test_default_travel_limit():
    loop = controller()
    assert loop.max_total_shift_m == 0.035
    for i in range(5):
        loop.step(CENTER + 100, i, i)
    with pytest.raises(ServoAbort, match="travel"):
        loop.step(CENTER + 100, 5, 5)
    with pytest.raises(ValueError, match="parameters"):
        controller(max_iters=9)
