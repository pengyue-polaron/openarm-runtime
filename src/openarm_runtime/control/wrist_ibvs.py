"""Local fixed-height image servo. No kinematics, motor or network dependencies.

Coordinates are column vectors. Refit after changing height, wrist attitude,
payload or feature. A positive camera translation generally moves a stationary
feature in the opposite direction. Learn that sign from paired measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .wrist_feedback import WristFeedback


class ServoAbort(RuntimeError):
    """End the episode immediately. Do not issue a corrective or return move."""


def vector(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 2-vector")
    return a


def fresh(stamp_ns, now_ns, previous_ns):
    if stamp_ns <= previous_ns or not 0 <= now_ns - stamp_ns < 150_000_000:
        raise ServoAbort("Stale, repeated or future frame")


@dataclass(frozen=True)
class LocalMap:
    J: np.ndarray
    J_inv: np.ndarray
    condition: float
    determinant: float
    rms_px: float


@dataclass(frozen=True)
class LocalJacobianCalibrator:
    """Four central differences. Supply observations in probe_offsets order.

    With image v down, a downward-facing camera viewing a horizontal plane
    reverses handedness. Set expected_sign=+1 for a mirrored image stream.
    """

    probe_m: float = 0.012
    damping: float = 0.02  # dimensionless fraction of the largest singular value
    expected_sign: int = -1
    max_center_drift_px: float = 6.0

    def __post_init__(self):
        if (
            not 0 < self.probe_m <= 0.012
            or not 0 < self.max_center_drift_px <= 6.0
            or not 0 < self.damping <= 0.1
            or self.expected_sign not in (-1, 1)
        ):
            raise ValueError("Invalid probe, damping or handedness")

    def probe_offsets(self):
        return self.probe_m * np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]])

    def check_return(self, start, returned):
        drift = float(np.linalg.norm(vector(returned) - vector(start)))
        if not drift < self.max_center_drift_px:
            raise ServoAbort(
                f"Probe centre drift {drift:.3f} px >= {self.max_center_drift_px:g} px"
            )
        return drift

    def return_report(self, start, returns):
        """Opposite-direction returns to one command, independent of the fitted slope."""
        if len(returns) != 4:
            raise ValueError("Expected returns after +X, -X, +Y, -Y")
        drift = [self.check_return(start, r) for r in returns]
        gap = np.asarray(returns)[::2] - np.asarray(returns)[1::2]
        return {
            "probe_m": self.probe_m,
            "max_center_drift_px": self.max_center_drift_px,
            "return_order": ["+X", "-X", "+Y", "-Y"],
            "return_drift_px": drift,
            "return_uv": np.asarray(returns),
            "opposite_return_delta_uv": gap,
            "hysteresis_px": dict(zip(("X", "Y"), np.linalg.norm(gap, axis=1), strict=True)),
        }

    def fit(self, pixels, *, center_uv=None):
        uv = np.asarray(pixels, dtype=float)
        if uv.shape != (4, 2) or not np.isfinite(uv).all():
            raise ValueError("Four finite probe observations required")
        xy = self.probe_offsets()
        center = uv.mean(axis=0) if center_uv is None else vector(center_uv)
        J = np.linalg.lstsq(xy, uv - center, rcond=None)[0].T
        s = np.linalg.svd(J, compute_uv=False)
        if s[1] <= 0 or s[0] >= 15 * s[1]:
            raise ValueError("Ill-conditioned image Jacobian")
        det = float(np.linalg.det(J))
        # Reject wrong orientation and implausible scale for a VGA wrist at hover.
        if self.expected_sign * det <= 0 or s[1] < 100 or s[0] > 20000:
            raise ValueError("Invalid determinant sign or scale (px/m)")
        errors = np.linalg.norm(xy @ J.T + center - uv, axis=1)
        if errors.max() >= 2.0:
            raise ValueError("Probe fit residual >= 2 px")
        damping = (self.damping * s[0]) ** 2
        inverse = np.linalg.solve(J.T @ J + damping * np.eye(2), J.T)
        return LocalMap(J, inverse, float(s[0] / s[1]), det, float(np.sqrt(np.mean(errors**2))))


class HoverIBVSController:
    """One episode. Each call consumes a fresh settled frame and returns ΔXY in m.

    Zero is a confirmed convergence, including on the observation after the
    last allowed step. Any abort latches until a new controller is constructed.
    """

    def __init__(
        self,
        target_uv,
        J_inv,
        *,
        gain=0.75,
        max_step_m=0.006,
        max_total_shift_m=0.035,
        converge_px=1.5,
        max_iters=8,
    ):
        self.target = vector(target_uv).copy()
        self.inverse = np.array(J_inv, dtype=float, copy=True)
        if (
            self.inverse.shape != (2, 2)
            or not np.isfinite(self.inverse).all()
            or np.linalg.cond(self.inverse) >= 15
            or not 0 < gain <= 1
            or not 0 < max_step_m <= 0.006
            or not 0 < max_total_shift_m <= 0.035
            or not 0 < converge_px <= 1.5
            or not isinstance(max_iters, int)
            or not 1 <= max_iters <= 8
        ):
            raise ValueError("Invalid controller parameters")
        self.gain = gain
        self.max_step_m = max_step_m
        self.max_total_shift_m = max_total_shift_m
        self.converge_px = converge_px
        self.max_iters = max_iters
        self.iters = 0
        self.travel_m = 0.0
        self.last_ns = -1
        self.converged = False
        self.aborted = False

    def step(self, uv, stamp_ns, now_ns):
        if self.converged or self.aborted:
            raise ServoAbort("Episode closed")
        self.aborted = True
        fresh(stamp_ns, now_ns, self.last_ns)
        self.last_ns = stamp_ns
        try:
            error = self.target - vector(uv)
        except (TypeError, ValueError) as exc:
            raise ServoAbort("Missing or invalid detection") from exc
        if np.linalg.norm(error) < self.converge_px:
            self.aborted = False
            self.converged = True
            return np.zeros(2)
        if self.iters >= self.max_iters:
            raise ServoAbort("Iteration limit")
        step = self.gain * (self.inverse @ error)
        length = np.linalg.norm(step)
        if not np.isfinite(length) or length == 0:
            raise ServoAbort("Invalid correction")
        if length > self.max_step_m:
            step *= self.max_step_m / length
            length = self.max_step_m
        if self.travel_m + length > self.max_total_shift_m + 1e-12:
            raise ServoAbort("Total travel limit")
        self.travel_m += length
        self.iters += 1
        self.aborted = False
        return step


class CharucoCenterExtractor:
    """Project the physical board centre even with asymmetric corner occlusion."""

    def __init__(self, preset="dfoptix_12x9", scale=3):
        if preset != "dfoptix_12x9" or scale not in (1, 2, 3, 4):
            raise ValueError("Unsupported board or scale")
        self.scale = scale
        board = cv2.aruco.CharucoBoard(
            (12, 9), 0.015, 0.01125, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        )
        self.detector = cv2.aruco.CharucoDetector(board)
        self.points = board.getChessboardCorners()[:, :2]
        self.center = np.array([[[0.09, 0.0675]]], np.float32)
        self.last_ns = -1

    def observe(self, rgb, stamp_ns, now_ns):
        try:
            fresh(stamp_ns, now_ns, self.last_ns)
        except ServoAbort:
            return None
        self.last_ns = stamp_ns
        s = self.scale
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        uv, ids, *_ = self.detector.detectBoard(
            cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        )
        if ids is None or len(ids) < 10:
            return None
        obj = self.points[ids.ravel()]
        px = (uv[:, 0] + 0.5) / s - 0.5
        H, mask = cv2.findHomography(obj, px, cv2.RANSAC, 1.5)
        if H is None or mask.sum() < max(10, 0.8 * len(ids)):
            return None
        hull = cv2.convexHull(obj[mask.ravel().astype(bool)])
        if cv2.pointPolygonTest(hull, (0.09, 0.0675), False) < 0:
            return None
        return cv2.perspectiveTransform(self.center, H)[0, 0].astype(float)


class RimCenterExtractor:
    """Rim centre compensated for held-tube drift. Target is the taught ROI centre.

    WristFeedback also rejects clipped, ambiguous, repeated and >100 ms observations.
    """

    def __init__(self, reference, rim_xywh, radius=32):
        self.tracker = WristFeedback(reference, rim_xywh, radius)
        x, y, w, h = rim_xywh
        self.target = np.array([x + w / 2, y + h / 2])

    def observe(self, rgb, stamp_ns, now_ns):
        offset = self.tracker.observe(rgb, stamp_ns, now_ns)
        return None if offset is None else self.target + offset
