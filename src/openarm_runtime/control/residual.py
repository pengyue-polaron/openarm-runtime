"""Session wrist RLS and per-pick object registration. SI, world-frame errors."""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .openarm_model import PoseSE3


def compose(a, b):
    return PoseSE3(a.position + a.rotation @ b.position, a.rotation @ b.rotation)


def inverse(p):
    return PoseSE3(-p.rotation.T @ p.position, p.rotation.T)


def valid(p):
    r = p.rotation
    return (
        np.isfinite(p.position).all()
        and np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        and np.linalg.det(r) > 0
    )


@dataclass(frozen=True)
class Evidence:
    stamp: float
    now: float
    views: int
    rms_mm: float
    contact: bool = False
    recovery: bool = False
    ambiguous: bool = False
    slip: bool = False

    def clean(self):
        return (
            0 <= self.now - self.stamp <= 0.28
            and self.views >= 3
            and 0 <= self.rms_mm <= 3
            and not (self.contact or self.recovery or self.ambiguous or self.slip)
        )


@dataclass(frozen=True)
class Grasp:
    """If the wrist comes from FK, object_in_hand includes unobserved flex."""

    object_in_hand: PoseSE3

    @classmethod
    def measure(cls, hand, obj):
        if not valid(hand) or not valid(obj):
            raise ValueError("Invalid grasp observation")
        return cls(compose(inverse(hand), obj))

    def target(self, obj, error=None):
        hand = compose(obj, inverse(self.object_in_hand))
        if error is None:
            return hand
        return compensate(hand, error)


def compensate(hand, error):
    return PoseSE3(
        hand.position - error[:3], Rotation.from_rotvec(-error[3:]).as_matrix() @ hand.rotation
    )


def features(q, wrist, load, phase):
    q = np.asarray(q, float)
    if q.shape != (7,) or not valid(wrist) or phase not in ("proof", "carry", "approach", "return"):
        raise ValueError("Invalid wrist context")
    x = np.r_[
        1.0,
        wrist.position,
        np.linalg.norm(wrist.position[:2]),
        np.sin(q[2:4]),
        wrist.rotation[:, 2],
        load,
        float(load > 0),
        [float(phase == k) for k in ("proof", "carry", "approach")],
    ]
    if not np.isfinite(x).all() or load < 0:
        raise ValueError("Invalid features")
    return x


@dataclass
class Arm:
    w: np.ndarray = field(default_factory=lambda: np.zeros((6, 15)))
    covariance: np.ndarray = field(default_factory=lambda: np.eye(15))
    last: float = -np.inf

    def predict(self, x):
        return self.w @ x, float(np.sqrt(x @ self.covariance @ x))

    def update(self, q, nominal, measured_wrist, load, phase, evidence):
        # Never attribute an object-only error to the arm.
        if (
            not evidence.clean()
            or evidence.stamp <= self.last
            or measured_wrist is None
            or not valid(measured_wrist)
        ):
            return False
        x = features(q, nominal, load, phase)
        y = np.r_[
            measured_wrist.position - nominal.position,
            Rotation.from_matrix(measured_wrist.rotation @ nominal.rotation.T).as_rotvec(),
        ]
        innovation = y - self.w @ x
        if any(
            np.linalg.norm(d[:3]) > 0.035 or np.linalg.norm(d[3:]) > 0.15 for d in (y, innovation)
        ):
            return False
        px = self.covariance @ x
        gain = px / (1 + evidence.rms_mm**2 + x @ px)
        self.w += np.outer(innovation, gain)
        self.covariance -= np.outer(gain, px)
        self.last = evidence.stamp
        return True


class Session:
    def __init__(self):
        self.arms = {}

    def arm(self, side, family):
        if side not in ("right", "left") or not family:
            raise ValueError("Invalid arm or family")
        return self.arms.setdefault((side, family), Arm())


@dataclass
class Episode:
    arm: Arm
    load: float
    grasp: Grasp | None = None
    last: float = -np.inf

    def observe(self, q, nominal, wrist, obj, phase, evidence):
        if not evidence.clean() or evidence.stamp <= self.last:
            return False
        if wrist is None:
            error, _ = self.arm.predict(features(q, nominal, self.load, phase))
            hand = compensate(nominal, -error)
        else:
            hand = wrist
        grasp = Grasp.measure(hand, obj)
        if wrist is not None and not self.arm.update(q, nominal, wrist, self.load, phase, evidence):
            return False
        self.grasp, self.last = grasp, evidence.stamp
        return True

    def target(self, obj, q_seed, phase):
        if self.grasp is None:
            raise ValueError("No verified grasp")
        wrist = self.grasp.target(obj)
        return self.grasp.target(
            obj, self.arm.predict(features(q_seed, wrist, self.load, phase))[0]
        )
