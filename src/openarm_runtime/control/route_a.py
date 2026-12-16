"""Offline Route A command generator. No transport, clock thread or device access.

Positions in base mm, tilt vectors and elbow swivel in degrees. Each replacement
adds a septic correction to the existing future. The uncommitted path always
ends in a stop outside the bore. A successful moving gate replaces that tail.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BPoly, make_interp_spline
from scipy.spatial.transform import Rotation

from . import steep_transfer as st
from .openarm_model import PoseSE3
from .residual import Episode, Evidence, Session
from .side_transfer import orientation
from .tube_alignment import Observation

HZ = 150
GRASP, LIFT, GATE, SEAT, RELEASE, HIGH, DONE = 600, 735, 1635, 1980, 2070, 2310, 2640
BRAKE = 36
READY = st.KIN.ready_rad["right"]
HAND = orientation(25)
LEVER = np.array([0.0, 0.0, 96.0])
LIMITS = {"red": (0.50, 0.60, 1.0), "yellow": (0.35, 0.45, 0.5)}


def smooth(u):
    """Septic step with zero first through third derivatives at both ends."""
    x = np.clip(u, 0.0, 1.0)
    return x**4 * (35 + x * (-84 + x * (70 - 20 * x)))


def brake_clock(t):
    """Integrate a smooth speed change from 1 to 0 over BRAKE ticks."""
    u = np.clip(t / BRAKE, 0.0, 1.0)
    return BRAKE * (u - u**4 * (2.5 - 3 * u + u**2))


def tilt_matrix(tilt):
    return Rotation.from_rotvec(np.c_[tilt, np.zeros(len(tilt))], degrees=True).as_matrix()


def joints(path):
    """Batched right elbow-circle IK on the same branch as steep_transfer.elbow_ik."""
    rot = tilt_matrix(path[:, 3:5]) @ HAND
    wrist = path[:, :3] * 0.001 - 0.1801 * rot[:, :, 2] - [0, -0.1535, 0.698]
    length = np.linalg.norm(wrist, axis=1, keepdims=True)
    if not np.all((length > 0.004) & (length < 0.436)):
        raise ValueError("Unreachable wrist")
    n = wrist / length
    u = np.cross([0, 0, 1], n)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    p = np.radians(path[:, 5:])
    c = (length**2 + 0.220**2 - 0.216**2) / (0.440 * length)
    upper = c * n + np.sqrt(1 - c * c) * (np.cos(p) * u + np.sin(p) * v)
    fore = (wrist - 0.220 * upper) / 0.216
    y = np.cross(upper, fore)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, upper)
    j1 = np.arctan2(upper[:, 0], -upper[:, 2])
    j2 = np.arcsin(-upper[:, 1])
    x2 = np.column_stack([np.cos(j1), np.zeros_like(j1), np.sin(j1)])
    j3 = np.arctan2(-(x2 * y).sum(1), (x2 * x).sum(1))
    j4 = np.arccos((length**2 - 0.220**2 - 0.216**2) / (2 * 0.220 * 0.216))
    w = np.stack([np.cross(y, fore), y, fore], axis=1) @ rot
    return np.column_stack(
        [
            j1,
            j2,
            j3,
            j4,
            np.arctan2(-w[:, 0, 1], w[:, 1, 1]),
            np.arcsin(w[:, 2, 1]),
            np.arctan2(-w[:, 2, 0], w[:, 2, 2]),
        ]
    )


def nominal(source, hole, color):
    """A fly-through in TCP coordinates. Gate and entry share -27 mm/s."""
    xyz = np.array(source) + LEVER
    top = np.array(hole) + LEVER
    elbow = -108 if color == "yellow" else -130
    knots, values = [], []

    def add(tick, pos, swivel, vz=0):
        knots.append(tick)
        values.append([[*pos, 0, 0, swivel], [0, 0, vz / HZ, 0, 0, 0], np.zeros(6), np.zeros(6)])

    z = np.array([0.0, 0.0, 1.0])
    add(345, xyz + 120 * z, -143)
    add(GRASP, xyz, -143)
    add(LIFT, xyz, -143)
    add(LIFT + 225, xyz + 121 * z, -143, 49)
    add(GATE - 300, top + 95 * z, elbow, -53)
    add(GATE, top + 7 * z, elbow, -27)
    add(GATE + 125, top - 15.5 * z, elbow, -27)
    add(SEAT, top - 52 * z, elbow)
    add(RELEASE, top - 52 * z, elbow)
    add(HIGH, top + 67 * z, elbow)
    spline = BPoly.from_derivatives(knots, values)
    t = np.arange(DONE + 1)
    grip = (
        0.9
        - 0.85 * smooth((t - GRASP) / (LIFT - GRASP))
        + 0.27 * smooth((t - SEAT) / (RELEASE - SEAT))
    )
    grip += 0.58 * smooth((t - HIGH) / 80)
    # Match both ready poses without a J8 step at the round-trip boundaries.
    ready = st.KIN.ready_gripper_open_frac
    grip += (ready - 0.9) * (1 - smooth(t / HZ) + smooth((t - DONE + HZ) / HZ))
    return spline(np.clip(t, knots[0], HIGH)), grip


@dataclass(frozen=True)
class Estimate:
    tick: int
    obs: Observation
    uncertainty_mm: float
    views: int = 5
    ambiguous: bool = False
    slip: bool = False

    def valid(self, now):
        o = self.obs
        return (
            isinstance(self.tick, (int, np.integer))
            and 0 <= self.tick <= now
            and now - self.tick <= 40
            and self.views >= 3
            and not self.slip
            and not self.ambiguous
            and 0 <= o.residual <= 1.5
            and np.linalg.norm(o.tilt) <= 15
            and 0 <= self.uncertainty_mm < 0.35
            and np.isfinite([*o.bottom, o.yaw]).all()
        )


def accepts(color, estimate, now):
    if not estimate.valid(now):
        return False
    o = estimate.obs
    xy, tilt, clearance = LIMITS[color]
    axis = tilt_matrix(o.tilt[None])[0, :, 2]
    end = o.bottom[:2] + 52 * axis[:2] / axis[2]
    radial = np.linalg.norm(o.bottom[:2])
    return (
        5 <= o.bottom[2] <= 8
        and radial <= xy
        and np.linalg.norm(o.tilt) <= tilt
        and max(radial, np.linalg.norm(end)) + estimate.uncertainty_mm < clearance
    )


def propagate(obs, old, new):
    """Transport the observed bottom and axis by the wrist delta since exposure."""
    before, after = tilt_matrix(np.array([old[3:5], new[3:5]]))
    delta = after @ before.T
    bottom = new[:3] + delta @ (obs.bottom - old[:3])
    axis = delta @ tilt_matrix(obs.tilt[None])[0, :, 2]
    tilt = np.cross([0, 0, 1], axis)[:2]
    norm = np.linalg.norm(tilt)
    tilt *= np.degrees(np.arctan2(norm, axis[2])) / max(norm, 1e-12)
    return Observation(bottom, tilt, obs.yaw, obs.residual)


class RollingInsertion:
    """150 Hz future buffer. A checker must validate every proposed tail and stop."""

    def __init__(self, source, hole, color, check, *, session=None):
        self.episode = Episode((session or Session()).arm("right", color), 1.0)
        if color not in LIMITS:
            raise ValueError("Unknown tube")
        self.color = color
        self.hole = np.asarray(hole)
        self.check = check
        self.path, self.grip = nominal(source, hole, color)
        self.last = None
        self.recent = deque(maxlen=3)
        self.splices = []
        self.status = "tracking"
        self.reason = ""
        self.gate = None
        self.q = np.full((DONE + 1, 7), np.nan)
        self._install(0, self.path, GATE)

    def _install(self, now, path, stop):
        # Materialize the reserve BEFORE accepting a new approach. Reparameterize
        # the path in time so even an early abort retains velocity and acceleration.
        if stop is not None:
            clock = stop + brake_clock(np.arange(BRAKE + 1))
            future = np.arange(stop, stop + BRAKE + 1)
            tail = make_interp_spline(future, path[future], k=5)(clock)
            poses = np.vstack([path[now:stop], tail])
        else:
            poses = path[now:]
        q = joints(poses)
        if now == 0:
            q[:345] = READY + smooth(np.arange(345) / 345)[:, None] * (q[345] - READY)
        if stop is None:
            k = HIGH - now
            q[k:] = q[k] + smooth(np.arange(DONE - HIGH + 1) / (DONE - HIGH))[:, None] * (
                READY - q[k]
            )
        if not np.all((q >= st.LOW) & (q <= st.HIGH)) or np.max(abs(np.diff(q, axis=0))) > 0.012:
            raise ValueError("joint or speed limit")
        if now and not np.allclose(q[0], self.q[now], atol=1e-11, rtol=0):
            raise ValueError("splice position jump")
        self.check(now, poses, q, self.grip[now : now + len(q)], stop)
        self.q[now : now + len(q)] = q
        self.end = now + len(q) - 1
        self.path = path
        if now:
            self.splices.append(now)

    def sample(self, tick):
        """Read one checked tick. Position and velocity use radians and seconds."""
        if not 0 <= tick <= self.end:
            raise IndexError("Outside checked trajectory")
        vel = (self.q[min(self.end, tick + 1)] - self.q[max(0, tick - 1)]) * HZ / 2
        return self.q[tick].copy(), vel, float(self.grip[tick])

    def predict(self, tick, measurement=None):
        measurement = measurement or self.last
        old = measurement.tick
        wrist = self.path[[old, tick]].copy()
        wrist[:, :3] -= self.hole
        return propagate(measurement.obs, *wrist)

    def gate_estimate(self):
        """Combine recent exposures in the gate frame. Disagreement consumes clearance."""
        samples = [self.predict(GATE, fit) for fit in self.recent if GATE - fit.tick <= 60]
        values = np.array([np.r_[o.bottom, o.tilt] for o in samples])
        center = values.mean(0)
        spread = np.linalg.norm(values[:, :2] - center[:2], axis=1).max()
        obs = Observation(
            center[:3], center[3:], self.last.obs.yaw, max(o.residual for o in samples)
        )
        return Estimate(self.last.tick, obs, max(spread, self.last.uncertainty_mm))

    def receive(self, tick, future):
        """Poll a single pending estimate without waiting for a camera worker.

        The caller retains the future until consumed. Calling once per tick,
        including ticks without a frame, enables the freshness watchdog.
        """
        if future is None or not future.done():
            self.update(tick)
            return False
        if self.status == "tracking":
            try:
                fit = future.result()
            except Exception as error:
                self.brake(tick, f"vision failure: {error}")
            else:
                self.update(tick, fit)
        return True

    def brake(self, tick, reason):
        self.status, self.reason = "braked", reason
        try:
            self._install(tick, self.path, tick)
        except ValueError:
            # Retain only the previously checked approach and its terminal stop.
            self.reason += " (reserved stop)"

    def update(self, tick, measurement=None):
        if self.status != "tracking":
            return
        if measurement is not None:
            if (
                not measurement.valid(tick)
                or measurement.tick < LIFT
                or (self.last and measurement.tick <= self.last.tick)
            ):
                self.brake(tick, "bad fit or timestamp")
                return
            self.last = measurement
            self.recent.append(measurement)
            remaining = GATE - tick
            if remaining >= 36:
                # Predict residual at the end of the already scheduled corrections.
                obs = self.predict(GATE)
                desired = np.array([0.0, 0.0, 7.0])
                # The future wrist is already expressed in the bore frame.
                # A projected observation and its wrist must use the same tick.
                xyz = (self.path[GATE, :3] - self.hole) * 0.001
                wrist = PoseSE3(xyz, tilt_matrix(self.path[GATE : GATE + 1, 3:5])[0] @ HAND)
                obj = PoseSE3(obs.bottom * 0.001, tilt_matrix(obs.tilt[None])[0])
                proof = Evidence(
                    measurement.tick / HZ,
                    tick / HZ,
                    measurement.views,
                    measurement.uncertainty_mm,
                    slip=measurement.slip,
                    ambiguous=measurement.ambiguous,
                )
                if not self.episode.observe(self.q[GATE], wrist, None, obj, "approach", proof):
                    self.brake(tick, "untrusted grasp")
                    return
                target = self.episode.target(
                    PoseSE3(desired * 0.001, np.eye(3)), self.q[GATE], "approach"
                )
                correction = np.r_[(target.position - xyz) * 1000, -obs.tilt]
                if np.linalg.norm(correction[:3]) > 30:
                    self.brake(tick, "implausible fit")
                    return
                duration = min(remaining, 195 if not self.splices else 85)
                gain = 1.0 if not self.splices else 0.42 * min(1.0, (remaining / 55) ** 2)
                proposal = self.path.copy()
                proposal[tick:, :5] += (
                    gain * smooth(np.arange(len(proposal) - tick) / duration)[:, None] * correction
                )
                try:
                    self._install(tick, proposal, GATE)
                except ValueError as e:
                    self.brake(tick, str(e))
                    return
        if (self.last and not self.last.valid(tick)) or (tick >= GATE - 300 and not self.last):
            self.brake(tick, "stale tracking")
        elif tick == GATE:
            self.gate = self.gate_estimate()
            if accepts(self.color, self.gate, tick):
                try:
                    self._install(tick, self.path, None)
                    self.status = "entry"
                    return
                except ValueError as e:
                    self.reason = str(e)
            self.status = "braked"
            self.reason = self.reason or "moving gate"
