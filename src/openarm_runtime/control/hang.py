"""Stopped, vision-gated Task 3 strokes at 150 Hz. Offline only."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from . import steep_transfer as ik
from .depth_scene import DESK, Pose
from .hang_sim import OPEN, Plant, Stop
from .hang_vision import AXIS, CENTER, MUG, TIP, TREE, InvalidFit, apply, fit
from .openarm_model import PoseSE3
from .peg_frame import PegFrame
from .residual import Grasp
from .tabletop_runner import HZ, grip, progress

CLAMP = 0.65
Z = np.array([0.0, 0.0, 1.0])
PALM = Rotation.from_euler("z", 12, degrees=True).as_matrix() @ grip(12, 0)
OFFSET = np.array([-0.010, 0, 0.052])
SLOPE = Rotation.from_euler("x", np.arctan2(AXIS[2], AXIS[1])).as_matrix()


def shift(p, delta):
    return PoseSE3(p.position + delta, p.rotation)


def validate(pose, tree):
    if (
        not np.isfinite([*pose.xyz, pose.yaw, *tree.xyz, tree.yaw]).all()
        or pose.x < 0.260
        or abs(pose.z - DESK) > 1e-6
    ):
        raise Stop("desk boundary")
    if np.linalg.norm(pose.xyz - tree.xyz) < 0.15:
        raise Stop("tree spacing")


def correct(command, observed, desired):
    return Grasp.measure(command, observed).target(desired)


def aperture(tree, distance, orientation=SLOPE, down=0):
    center = apply(tree, TIP + AXIS * distance) - Z * down
    R = tree.rotation @ orientation
    return PoseSE3(center - R @ CENTER, R)


class HangAgent:
    palm = PALM
    offset = OFFSET
    clamp = CLAMP
    ready_q = ik.KIN.ready_rad["right"]

    def __init__(self, plant, seed, fault=None):
        self.p = plant
        self.q = self.ready_q
        self.pose = None
        self.phi = None
        self.g = ik.KIN.ready_gripper_open_frac
        self.loaded = False
        self.rng = np.random.default_rng(seed)
        self.fault = fault

    side = "right"
    peg = 2

    def frame(self, tree):
        return PegFrame.from_tree(tree, self.peg, self.side)

    def local(self, pose):
        if self.side == "right":
            return pose
        from .dry_pour import MIRROR

        return PoseSE3(MIRROR @ pose.position, MIRROR @ pose.rotation @ MIRROR)

    def swivel(self, label, dest):
        return ik.swivel(dest)

    def move(self, label, dest=None, sec=0.35, *, opening=None, level=None, ready=False):
        if ready:
            if self.loaded or self.p.grasp:
                raise Stop("loaded return")
            points = [self.q, self.ready_q]
        elif dest is None:
            points = [self.q, self.q]
        else:
            local = self.local(dest)
            phi = self.swivel(label, local)
            if self.pose is None:
                points = [self.q, ik.elbow_ik(local, [phi])[0]]
            else:
                points = ik.knots(self.local(self.pose), local, self.phi, phi)
            if self.side == "left":
                from .dry_pour import SIGNS

                points = np.asarray(points) * SIGNS
                if self.pose is None:
                    points[0] = self.q
        curve = CubicSpline(np.linspace(0, 1, len(points)), points)
        x, dx = progress(np.linspace(0, 1, 160))
        n = int(np.ceil(HZ * max(sec, np.max(abs(curve(x, 1) * dx[:, None])) / 1.06)))
        x, dx = progress(np.arange(1, n + 1) / n)
        g = self.g + x * ((self.g if opening is None else opening) - self.g)
        self.p.execute(
            label,
            curve(x),
            curve(x, 1) * dx[:, None] * HZ / n,
            g,
            self.p.level if level is None else level,
            require_grip=self.loaded and opening is None,
        )
        self.q, self.g = points[-1], g[-1]
        if ready or dest is not None:
            self.phi = None if ready else phi
            self.pose = dest

    def observe(self, gate=False):
        self.move("settle", sec=0.12)
        stamp, packets = self.p.capture(self.rng)
        self.move("exposure", sec=self.p.stress.latency_ms / 1000)
        if gate and self.fault == "stale":
            stamp -= 0.1
        if gate and self.fault == "bias":
            for view in packets[0].values():
                view[:, 0] += 0.06
        if gate and self.fault == "outlier":
            packets[0]["agent"][0, 0] += 0.02
        if not 0 <= self.p.d.time - stamp <= 0.068:
            raise InvalidFit("stale observation")
        return fit(MUG, packets[0], allow_occlusion=True), fit(
            TREE, packets[1], allow_occlusion=True
        )

    def observe_scene(self):
        def upright(p):
            if abs(p.position[2] - DESK) > 0.002 or p.rotation[2, 2] < 0.999:
                raise Stop("not upright")
            return Pose(*p.position[:2], yaw=np.arctan2(p.rotation[1, 0], p.rotation[0, 0]))

        mug, tree = self.observe()
        return {self.p.mug_name: upright(mug), "tree": upright(tree)}

    def feedback(self):
        return ik.KIN.forward_kinematics(self.side, self.p.d.qpos[self.p.t._qpos_idx[self.side]])

    def adjust(self, mug, goal):
        actual = self.feedback()
        target = correct(actual, mug, goal)
        return PoseSE3(
            target.position + self.pose.position - actual.position,
            self.pose.rotation @ actual.rotation.T @ target.rotation,
        )

    def approach(self, entry):
        return PoseSE3(apply(entry, self.offset), entry.rotation @ self.palm)

    def hang(self, poses):
        p = self.p
        src, stand = poses[p.mug_name], poses["tree"]
        pick = PoseSE3(src.xyz + src.rotation @ self.offset, src.rotation @ self.palm)
        above = shift(pick, 0.115 * Z)
        self.move("approach", above, 1.0, opening=1.0)
        width = sum(p.d.qpos[p.t._finger_qpos[self.side]]) * 1000 + OPEN[self.side] - 88
        p.stats["opening_mm"] = width
        if width < OPEN[self.side] - 0.5:
            raise Stop("jaw opening")
        self.move("down", pick, 0.95)
        self.move("close", sec=0.5, opening=self.clamp)
        self.loaded = True
        self.move("proof lift", shift(pick, 0.018 * Z), 0.45)
        if p.on_desk or len(p.grasp) != 2:
            raise Stop("unsupported lift")
        self.move("lift", above, 1.0, level=1.0)
        entry = self.frame(stand).object(-0.042)
        front = self.approach(entry)
        self.move("carry", front, 1.3)
        try:
            for step in range(3):
                mug, tree = self.observe(True)
                frame = self.frame(tree)
                target = frame.object(-0.042)
                gap = np.linalg.norm(apply(mug, CENTER) - apply(target, CENTER))
                angle = Rotation.from_matrix(target.rotation @ mug.rotation.T).magnitude()
                p.gate_metrics(target)
                p.stats["corrections"] = step
                p.stats["gap_mm"] = gap * 1000
                p.stats["angle_deg"] = np.degrees(angle)
                if gap < 0.00145 and angle < np.radians(1.0):
                    break
                if step == 2 or gap > 0.042 or angle > np.radians(15):
                    raise InvalidFit("alignment rejected")
                self.move("align", self.adjust(mug, target), 0.60)
        except InvalidFit as exc:
            self.move("abort retreat", shift(self.pose, stand.rotation @ [0, -0.055, 0]), 0.7)
            self.move("hold", sec=0.5)
            p.stats["retreat_ok"] = (
                len(p.grasp) == 2 and not p.stats["peg_hits"] and not p.stats["post_hits"]
            )
            raise Stop("retreated: " + str(exc)) from exc
        self.move("thread", shift(self.pose, frame.axis * 0.048), 1.0)
        self.move("level", self.adjust(frame.object(0.006), frame.object(0.006, level=True)), 0.9)
        self.move("advance", shift(self.pose, frame.axis * 0.014), 0.42)
        self.move("lower", shift(self.pose, -Z * 0.0235), 0.8)
        if not p.on_peg:
            self.move("seat", shift(self.pose, -0.002 * Z), 0.25)
            if not p.on_peg:
                raise Stop("missing support before release")
        if not p.threaded():
            raise Stop("peg outside aperture")
        self.move("release", sec=0.32, opening=1.0)
        self.loaded = False
        self.move(
            "retract",
            shift(
                self.pose, frame.level @ [-0.088, -0.019 if self.side == "right" else 0.019, -0.018]
            ),
            0.72,
        )
        self.move("verify", sec=5.0)
        if not p.supported():
            raise Stop("unsupported hang")
        p.stats["hang"] = True

    regrasp_yaw = 22.5
    regrasp_pitch = 61

    def regrasp(self, *, reacquire=False):
        """Approach empty. If the hook swings again, back out before refitting."""
        stable = 0
        mug, _ = self.observe()
        p = self.p
        for _ in range(30 if reacquire else 20):
            previous = mug
            self.move("wait for swing", sec=0.32)
            mug, _ = self.observe()
            if (
                np.linalg.norm(previous.position - mug.position) < 0.0012
                and np.linalg.norm(previous.rotation - mug.rotation) < 0.030
            ):
                stable += 1
                if stable >= (3 if reacquire else 1):
                    break
            else:
                stable = 0
        else:
            raise Stop("swing not settled")
        if not p.supported():
            raise Stop("support lost")
        yaw = Rotation.from_euler("z", self.regrasp_yaw, degrees=True).as_matrix()
        offset = yaw @ [-0.014, 0, 0.083]
        rot = yaw @ grip(self.regrasp_pitch, 0)
        relative = self.local(PoseSE3(offset, rot))
        offset, rot = relative.position, relative.rotation
        tool = PoseSE3(apply(mug, offset), mug.rotation @ rot)
        actual = self.feedback()

        def compensate(goal):
            return PoseSE3(
                goal.position + self.pose.position - actual.position,
                self.pose.rotation @ actual.rotation.T @ goal.rotation,
            )

        target = compensate(tool)
        clear = shift(target, -0.075 * tool.rotation[:, 2])
        self.move("pregrasp", clear, 1.0)
        self.move("regrasp", target, 0.95)
        mug2, _ = self.observe()
        if np.linalg.norm(apply(mug2, offset) - tool.position) > 0.003:
            if p.grasp or not p.supported():
                raise Stop("regrasp drift without clearance")
            self.move("back out", clear, 0.95)
            if reacquire:
                raise Stop("persistent regrasp drift")
            p.stats["refit"] = True
            return self.regrasp(reacquire=True)
        self.move(
            "center grasp",
            PoseSE3(
                self.pose.position + apply(mug2, offset) - tool.position,
                self.pose.rotation @ self.feedback().rotation.T @ mug2.rotation @ rot,
            ),
            0.32,
        )
        self.move("clamp", sec=0.55, opening=CLAMP)
        self.loaded = True
        return offset, rot

    def reset(self, dest):
        p = self.p
        offset, rot = self.regrasp()
        mug, tree = self.observe()
        frame = self.frame(tree)
        axis, tip = frame.axis, frame.tip
        if abs(axis @ mug.rotation[:, 1]) < 0.65 or not p.threaded():
            raise Stop("oblique peg")
        along = (mug.position - tip) @ mug.rotation[:, 1] / (axis @ mug.rotation[:, 1])
        delta = tip + along * axis - apply(mug, CENTER)
        if np.linalg.norm(delta) > 0.034 or not 0.003 < along < 0.060:
            raise Stop("invalid unseat path")
        self.move("unseat", shift(self.pose, delta), 0.65)
        self.move("withdraw", shift(self.pose, -(0.070 + along) * axis), 1.15)
        if p.on_peg or len(p.grasp) != 2:
            raise Stop("withdrawal failed")
        p.stats["unhang"] = True
        drop = PoseSE3(dest.xyz + dest.rotation @ offset, dest.rotation @ rot)
        self.move("transport", shift(drop, 0.045 * Z), 1.8, level=0.0)
        mug, _ = self.observe()
        goal = PoseSE3(dest.xyz + Z * 0.00025, dest.rotation)
        self.move("place", correct(self.pose, mug, goal), 0.95)
        if not p.on_desk:
            self.move("touch down", shift(self.pose, -0.0007 * Z), 0.25)
        if not p.on_desk:
            raise Stop("missing desk support")
        self.move("open", sec=0.62, opening=1.0)
        self.loaded = False
        self.move("clear", shift(self.pose, -0.065 * drop.rotation[:, 2]), 0.9)
        self.move("ready", sec=1.15, ready=True, opening=ik.KIN.ready_gripper_open_frac)
        self.move("rest", sec=0.5)
        yaw_error = Rotation.from_matrix(dest.rotation.T @ p.mug.xmat.reshape(3, 3)).magnitude()
        p.stats["reset_mm"] = np.linalg.norm(p.mug.xpos - dest.xyz) * 1000
        p.stats["reset_deg"] = np.degrees(yaw_error)
        p.stats["reset"] = bool(
            p.mug.xpos[0] >= 0.26
            and yaw_error < np.radians(2)
            and p.on_desk
            and p.mug.xmat[8] > 0.999
            and np.linalg.norm(p.mug.xpos - dest.xyz) < 0.005
        )
        if not p.stats["reset"]:
            raise Stop("reset error")


def cycle(poses, dest, stress, seed=0, fault=None, *, plant=None, **kw):
    p = plant or Plant(poses, stress, **kw)
    if plant is not None:
        if not p.stats["reset"] or p.stats["reason"] or p.grasp:
            raise Stop("unconfirmed previous reset")
        p.begin_take()
    agent = HangAgent(p, seed, fault)
    try:
        for pose in (poses[p.mug_name], dest):
            validate(pose, poses["tree"])
        estimated = agent.observe_scene()
        validate(estimated[p.mug_name], estimated["tree"])
        p.recording = True
        agent.hang(estimated)
        p.recording = False
        agent.reset(dest)
    except ValueError as exc:
        p.stats["reason"] = str(exc)
    p.recording = False
    p.stats.update(loaded=agent.loaded, seconds=p.d.time - p.start, take_ticks=len(p.take))
    return p
