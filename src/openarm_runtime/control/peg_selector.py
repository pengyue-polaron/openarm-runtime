"""Offline full-cycle selection. Candidates never reach a hardware transport."""

from copy import copy, deepcopy
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import hang as h
from .collision import _ARM_CAPSULES, SceneCollisionChecker
from .dry_pour import SIGNS
from .hang_sim import Plant, Stop, station
from .peg_frame import PegFrame
from .residual import Episode, Evidence, Session, features
from .tabletop import PEGS


def forearm(side, q):
    """Conservative clearance to the infinite vertical torso cylinder, in m."""
    xyz = np.zeros((len(q), 3))
    rot = np.eye(3)
    j = 0
    for link in h.ik.KIN._chains[side]:
        xyz = xyz + rot @ link.pos
        rot = rot @ link.rot
        if link.axis is not None:
            rot = rot @ Rotation.from_rotvec(q[:, j, None] * link.axis).as_matrix()
            j += 1
        if link.name.endswith("_link5"):
            a = xyz[:, :2]
        if link.name.endswith("_link6"):
            b = xyz[:, :2] - a
            u = np.clip(-(a * b).sum(1) / np.maximum((b * b).sum(1), 1e-20), 0, 1)
            radius = next(r for s, e, r in _ARM_CAPSULES if (s, e) == ("link5", "link6"))
            return (
                np.linalg.norm(a + u[:, None] * b, axis=1)
                - radius
                - SceneCollisionChecker(h.ik.KIN).station.torso_radius_m
            )
    raise Stop("Missing forearm")


@dataclass(frozen=True)
class Candidate:
    side: str
    peg: int
    yaw: float
    elbow: float


class Agent(h.HangAgent):
    def __init__(self, plant, seed, candidate):
        self.side, self.peg = candidate.side, candidate.peg
        self.ready_q = h.ik.KIN.ready_rad[self.side]
        self.elbow = candidate.elbow
        if self.peg in (3, 4):
            self.regrasp_yaw = 35
        a = Rotation.from_euler("z", candidate.yaw, degrees=True).as_matrix()
        pick = self.local(h.PoseSE3(a @ h.OFFSET, a @ h.PALM))
        self.palm, self.offset = pick.rotation, pick.position
        super().__init__(plant, seed)

    def approach(self, entry):
        mug, _ = self.observe()
        p = self.p
        now = p.d.time
        actual = self.feedback()
        proof = Evidence(
            now - p.stress.latency_ms / 1000,
            now,
            5,
            0.25,
            contact=p.on_desk or p.on_peg,
            slip=len(p.grasp) != 2,
        )
        if not self.episode.observe(self.q, self.pose, actual, mug, "carry", proof):
            raise Stop("unconfirmed proof")
        goal = self.episode.target(entry, self.q, "approach")
        _, p.stats["uncertainty"] = self.episode.arm.predict(features(self.q, goal, 1, "approach"))
        return goal

    def recover(self):
        # Branch at the last clear hover. Preserve the exact loaded state of
        # the main physics run, including solver warm start and random stream.
        p = self.p
        backup = copy(p.d)
        state = p.__dict__.copy()
        a = copy(self)
        a.rng = deepcopy(self.rng)
        p.stats = dict(p.stats)
        p.frames = None
        p.recording = False
        try:
            target = self.source
            goal = h.PoseSE3(target.xyz, target.rotation)
            mug, _ = a.observe()
            a.move("recover above", a.adjust(mug, h.shift(goal, 0.085 * h.Z)), 1.6)
            mug, _ = a.observe()
            a.move("recover down", a.adjust(mug, goal), 1.4)
            if not p.on_desk:
                a.move("recover touch", h.shift(a.pose, -0.001 * h.Z), 0.3)
            if not p.on_desk:
                raise Stop("recovery support")
            a.move("recover open", sec=0.6, opening=1.0)
            a.loaded = False
            a.move("recover clear", h.shift(a.pose, 0.115 * h.Z), 1.1, level=0.0)
            a.move("recover ready", ready=True, sec=1.5)
            if p.grasp or not p.on_desk or p.mug.xmat[8] < 0.999:
                raise Stop("recovery setdown")
            gap, margin = p.stats["gap"], p.stats["margin"]
        finally:
            p.__dict__.update(state)
            mj.mj_copyData(p.d, p.m, backup)
        p.stats.update(recovery=True, gap=gap, margin=margin)

    def move(self, label, *args, **kw):
        if label == "thread":
            self.recover()
        super().move(label, *args, **kw)

    def swivel(self, label, dest):
        return super().swivel(label, dest) + self.elbow


class CheckedPlant(Plant):
    def check_path(self, label, q):
        s = self.stats
        gap = forearm(self.side, q).min()
        s["gap"] = min(gap, s.get("gap", np.inf))
        if gap < 0.025:
            raise Stop(f"{label} forearm {gap * 1000:.1f}")
        lo, hi = self.kin.joint_limits(self.side)
        margin = min(np.min(q - lo), np.min(hi - q), np.radians(50) - abs(q[:, 6]).max())
        s["margin"] = min(margin, s.get("margin", np.inf))
        if margin <= 0:
            raise Stop(label + " margin")

    def execute(self, label, q, v, *args, **kw):
        if abs(v).max() > 1.1:
            raise Stop(label + " velocity")
        self.check_path(label, q)
        self.actual_q = []
        super().execute(label, q, v, *args, **kw)
        self.check_path(label, np.array(self.actual_q))


class Selector:
    def __init__(self, session=None):
        self.session = session or Session()
        self.twins = {}

    def world(self, poses, stress, choice, replay):
        key = (stress.mu, tuple(poses))
        if key not in self.twins:
            self.twins[key] = station(poses, stress.mu)
        t = self.twins[key]
        mj.mj_resetData(t.model, t.data)
        for name, p in poses.items():
            joint = t.model.body(name).jntadr[0]
            i = t.model.jnt_qposadr[joint]
            t.data.qpos[i : i + 7] = np.r_[p.xyz, np.cos(p.yaw / 2), 0, 0, np.sin(p.yaw / 2)]
        kin = t.kinematics
        g = kin.ready_gripper_open_frac
        t.set_bimanual_state(kin.ready_rad["left"], kin.ready_rad["right"], g, g)
        return CheckedPlant(poses, stress, side=choice.side, peg=choice.peg, twin=t, replay=replay)

    def verify(self, poses, dest, stress, candidate, seed=0, replay=False):
        p = self.world(poses, stress, candidate, replay)
        a = Agent(p, seed, candidate)
        a.episode = Episode(deepcopy(self.session.arm(candidate.side, "mug")), 1)
        try:
            scene = a.observe_scene()
            a.source = scene[p.mug_name]
            p.recording = True
            a.hang(scene)
            p.recording = False
            a.reset(dest)
        except ValueError as exc:
            p.stats["reason"] = str(exc)
        p.stats.update(seconds=p.d.time, loaded=a.loaded)
        return p

    def rank(self, poses, dest):
        src, tree = poses["teal" if "teal" in poses else "amber"], poses["tree"]
        h.validate(src, tree)
        h.validate(dest, tree)
        ranked = []
        for side in ("right", "left"):
            for peg in range(1, len(PEGS) + 1):
                frame = PegFrame.from_tree(tree, peg, side)
                for yaw in (0, -6, 6):
                    agent = Agent(None, 0, Candidate(side, peg, yaw, 0))
                    pick = h.PoseSE3(
                        src.xyz + src.rotation @ agent.offset, src.rotation @ agent.palm
                    )
                    path = [pick, h.shift(pick, 0.115 * h.Z)]
                    for depth, level, down in [
                        (-0.042, False, 0),
                        (0.006, False, 0),
                        (0.020, True, 0.024),
                    ]:
                        obj = frame.object(depth, level=level)
                        path.append(
                            h.PoseSE3(
                                h.apply(obj, agent.offset) - down * h.Z, obj.rotation @ agent.palm
                            )
                        )
                    path.append(
                        h.shift(
                            path[-1],
                            frame.level @ [-0.088, -0.019 if side == "right" else 0.019, -0.018],
                        )
                    )
                    try:
                        local = list(map(agent.local, path))
                        angles = list(map(h.ik.swivel, local))
                    except ValueError:
                        continue
                    for elbow in (0, -6):
                        q = np.array(
                            [
                                h.ik.elbow_ik(p, [phi + elbow])[0]
                                for p, phi in zip(local, angles, strict=True)
                            ]
                        )
                        margin = min(
                            (q - h.ik.LOW).min(),
                            (h.ik.HIGH - q).min(),
                            np.radians(50) - abs(q[:, 6]).max(),
                        )
                        if margin <= 0:
                            continue
                        if side == "left":
                            q *= SIGNS
                        gap = forearm(side, q).min()
                        if gap < 0.025:
                            continue
                        arm = self.session.arm(side, "mug")
                        uncertainty = arm.predict(features(q[2], path[2], 1, "approach"))[1]
                        duration = abs(np.diff(q, axis=0)).max(1).sum()
                        score = 100 * min(0.08, gap) + 10 * margin - 0.2 * duration - uncertainty
                        ranked.append((score, Candidate(side, peg, yaw, elbow)))
        return [c for _, c in sorted(ranked, key=lambda item: -item[0])]

    def select(self, poses, dest, stress, seed=0, replay=False):
        errors = []
        best = None
        for c in self.rank(poses, dest):
            p = self.verify(poses, dest, stress, c, seed, replay)
            stats = p.stats
            if (
                stats["reason"]
                or stats["loaded"]
                or not all(stats.get(k) for k in ("hang", "unhang", "reset", "recovery"))
            ):
                errors.append(stats["reason"])
                continue
            # Re-rank only complete cycles. Include the separately simulated
            # loaded recovery in the worst-case gap and joint reserve.
            score = (
                100 * min(0.08, stats["gap"])
                + 10 * stats["margin"]
                - 0.05 * stats["seconds"]
                - stats["uncertainty"]
            )
            if best is None or score > best[0]:
                best = score, c
        if best is None:
            raise Stop("Resample layout: " + str(errors))
        score, choice = best
        # The shared twin holds only the most recent candidate.
        if choice != c:
            p = self.verify(poses, dest, stress, choice, seed, replay)
            if p.stats["reason"] or not p.stats["reset"] or p.stats["loaded"]:
                raise Stop("Selected path did not reproduce")
        p.stats["score"] = score
        return choice, p
