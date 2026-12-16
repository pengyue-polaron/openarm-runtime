"""Calibrated right arm paths for the measured upright mug. No hardware I/O."""

import json
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from task3_grasp import level_grasp
from task3_preflight import Trial, poses

from openarm_runtime.control import dry_pour as dp
from openarm_runtime.control import hang as h
from openarm_runtime.control import hang_sim as sim
from openarm_runtime.control.cup_scene import require
from openarm_runtime.control.cup_transfer import check_joints
from openarm_runtime.control.residual import inverse

LEFT = np.radians([35, -20, 0, 104, 0, 0, 0])
READY = dp.READY + dp.BIAS
YAW = 25
PITCH = 4
DEPTH = 18
CLAMPS = (0.40, 0.36)
STANDOFF = 0.060
ENTRY_YAW = 16
OFFSET = dp.rot(YAW) @ np.array([DEPTH, 0, 48]) * 0.001
PALM = dp.rot(YAW) @ dp.grip(PITCH, 0)
RETREAT = np.array([-0.073, -0.054, -0.013])


def actual(root):
    dp.calibrated(root)
    for name, sign in [("right", -1), ("left", 1)]:
        finger = root.find(f".//body[@name='xarm_right_{name}_finger']")
        finger.set("pos", " ".join(map(str, (np.add(dp.TOOL, [0, sign * 11.7, 15])) * 0.001)))


def trajectory(q, v, g):
    samples = [
        dp.TrajectorySample(i / 150, LEFT, np.zeros(7), j - dp.BIAS, w, 0.5, float(a))
        for i, (j, w, a) in enumerate(zip(q, v, g, strict=True))
    ]
    return check_joints(samples)


def check_clearance(q):
    checker = dp.SceneCollisionChecker(dp.KIN)
    for j in q:
        rep = checker.check_state(LEFT, j - dp.BIAS)
        require(not rep.collision, rep.detail)
        require(
            checker.forearm_torso_gap("right", j - dp.BIAS) >= 0.025,
            "right forearm below 25 mm planning reserve",
        )


def reverse(traj, n=None):
    points = traj.samples[:n]
    return check_joints(
        [replace(s, t_s=i / 150, dq_right=-s.dq_right) for i, s in enumerate(reversed(points))]
    )


class Plan:
    def __init__(self):
        self.level = 0.0
        self.grasp = set()
        self.paths = []
        self.q = READY
        self.g = 1.0

    def execute(self, label, q, v, g, level, **kwargs):
        q1 = np.vstack([self.q, q])
        v1 = np.vstack([np.zeros(7), v])
        g1 = np.r_[self.g, g]
        self.paths.append((label, trajectory(q1, v1, g1)))
        self.q, self.g, self.level = q[-1], g[-1], level


class Replay(sim.Plant):
    def __init__(self, scene, stress):
        super().__init__(scene, stress, visual=actual)
        self.t.set_bimanual_state(LEFT, READY, 0.5, 1.0)
        self.plan = Plan()

    def execute(self, label, q, v, g, level, **kwargs):
        self.plan.execute(label, q, v, g, level, **kwargs)
        check_clearance(q)
        super().execute(label, q, v, g, level, **kwargs)


class Route(Trial):
    palm = PALM
    offset = OFFSET
    ready_q = READY

    def __init__(self, plant, scene, clamp, *, delta_grasp_yaw=YAW):
        super().__init__(plant, 41)
        self.delta_grasp_yaw = delta_grasp_yaw
        self.grasp = level_grasp(delta_grasp_yaw, PITCH)
        relative = inverse(self.grasp.object_in_hand)
        self.offset, self.palm = relative.position, relative.rotation
        self.entry_yaw = delta_grasp_yaw + ENTRY_YAW - YAW
        self.g = 1.0
        self.short = True
        self.advance = 0.014
        self.retreat = scene["tree"].rotation @ RETREAT
        self.clamp = clamp
        self.scene = scene

    entry_yaw = ENTRY_YAW
    elbow_out = 14
    entry_bias = 0.0

    def swivel(self, label, dest):
        phi = super().swivel(label, dest)
        if label in {"align", "thread", "level", "advance", "lower", "retract"}:
            return phi - self.elbow_out
        return phi

    def move(self, label, dest=None, sec=0.35, **kw):
        if label in ("approach", "down"):
            # Approach from behind the handle. Turn in yaw while sliding on a
            # horizontal line to keep the low standoff within the wrist range.
            src = self.scene["teal"]
            facing = src.rotation @ dp.rot(self.entry_yaw)
            entry = h.PoseSE3(
                src.xyz
                + facing[:, 0] * (DEPTH * 0.001 - STANDOFF)
                + h.Z * (dest.position[2] - src.xyz[2]),
                facing @ dp.grip(PITCH, 0),
            )
            if label == "approach":
                dest = entry
            else:
                self.move("standoff", entry, 2.3)
                label = "slide"
                sec = 1.9
        if dest is not None and label in ("approach", "standoff", "slide", "lift", "carry"):
            dest = h.shift(dest, -0.001 * (dp.BASE + dest.rotation @ dp.TOOL))
        if label in ("unseat", "withdraw"):
            # Move away from the post while lifting free. Preserve total travel.
            offset = -0.018 if label == "unseat" else 0.018
            dest = h.shift(dest, offset * (self.tree().rotation @ h.AXIS))
        if label == "close":
            sec = 1.0
        if label == "release":
            sec = 0.32
        if label == "retract":
            sec = 0.72
        if isinstance(self.p, Plan) and label == "proof lift":
            return h.HangAgent.move(self, label, h.shift(self.pose, 0.025 * h.Z), 0.65)
        return super().move(label, dest, sec, **kw)

    def pickup(self):
        src = self.scene["teal"]
        pick = self.grasp.target(h.PoseSE3(src.xyz, src.rotation))
        above = h.shift(pick, 0.115 * h.Z)
        self.move("approach", above, 1.0, opening=1.0)
        self.move("down", pick)
        self.move("close", opening=self.clamp)
        self.loaded = True
        self.move("proof lift")
        self.move("lift", above, 1.0, level=1.0)
        entry = h.aperture(self.tree(), -0.042)
        self.move("carry", self.grasp.target(entry), 1.3)
        return dict(self.p.paths)

    def tree(self):
        tree = self.scene["tree"]
        return h.PoseSE3(tree.xyz, tree.rotation)

    def regrasp(self):
        """Offline reset from READY, approaching the settled mug from outside."""
        yaw = dp.rot(50)
        offset = yaw @ [-0.014, 0, 0.075]
        rot = yaw @ dp.grip(45, 0)

        def tool():
            mug, _ = self.observe()
            if not self.p.supported():
                raise sim.Stop("lost support")
            t = h.PoseSE3(h.apply(mug, offset), mug.rotation @ rot)
            return h.shift(t, -0.001 * (dp.BASE + t.rotation @ dp.TOOL))

        t = tool()
        self.move("pregrasp", h.shift(t, [-0.063, -0.145, 0.045]), 1.7)
        self.move("pregrasp", h.shift(t, -0.105 * t.rotation[:, 2]), 1.6)
        self.move("regrasp", tool(), 0.95)
        self.move("clamp", sec=0.65, opening=0.48)
        self.loaded = True
        return offset, rot

    def correction(self, obj, tree, yaw):
        """Rotate about the aperture, keeping its centre on the insertion axis."""
        self.entry_bias = yaw
        goal = h.aperture(tree, -0.042, dp.rot(yaw) @ h.SLOPE)
        dest = h.correct(self.pose, obj, goal)
        delta = dest.position - self.pose.position
        scale = 0.025 / max(0.025, np.linalg.norm(delta))
        self.move("align", h.PoseSE3(self.pose.position + scale * delta, dest.rotation), 1.0)

    def preview(self, obj, tree, *, aligned=False):
        """Plan through open-jaw exit before committing the next stroke."""
        checker = dp.SceneCollisionChecker(dp.KIN)
        errors = []
        options = [(None, self.elbow_out)] if aligned else []
        options.extend([(6, 14), (5, 10)] if aligned else [(4, 10), (6, 14), (6, 8), (5, 18)])
        # When the pullback itself is tight, bias it away from the post
        # without rotating the handle any farther from the peg axis.
        alternatives = [(yaw, elbow, self.retreat) for yaw, elbow in options]
        alternatives.append((6, 14, self.tree().rotation @ [-0.068, -0.061, -0.013]))
        for yaw, elbow, retreat in alternatives:
            candidate = copy(self)
            candidate.p = copy(self.p)
            candidate.p.paths = []
            candidate.elbow_out = elbow
            candidate.retreat = retreat
            try:
                if yaw is not None:
                    candidate.correction(obj, tree, yaw)
                after = copy(candidate)
                after.p = copy(candidate.p)
                after.p.paths = []
                finish = after.finish()
                # Cheap rejection before checking every sample of the selected plan.
                for _, path in after.p.paths:
                    require(
                        checker.forearm_torso_gap("right", path.samples[-1].q_right) >= 0.025,
                        "forearm reserve",
                    )
                for _, path in candidate.p.paths + after.p.paths:
                    check_clearance(np.array([s.q_right for s in path.samples]) + dp.BIAS)
                return candidate, finish if yaw is None else None
            except (RuntimeError, ValueError) as exc:
                errors.append(str(exc))
        raise sim.Stop("No clear exit: " + ", ".join(errors))

    def finish(self, entry_delta=None):
        tree = self.tree()
        travel = tree.rotation @ h.AXIS * 0.048
        if entry_delta is not None:
            travel += entry_delta
        self.move("thread", h.shift(self.pose, travel))
        # Level about the handle in the grasp frame. A world-frame droop
        # correction must stay vertical while the mug rolls upright.
        yaw = dp.rot(self.entry_bias)
        start = h.aperture(tree, 0.006, yaw @ h.SLOPE)
        end = h.aperture(tree, 0.006, yaw)
        lever = self.offset - h.CENTER - self.palm @ dp.TOOL * 0.001
        delta = (end.rotation - start.rotation) @ lever
        rot = self.palm.T @ start.rotation.T @ end.rotation @ self.palm
        self.move("level", h.PoseSE3(self.pose.position + delta, self.pose.rotation @ rot), 0.9)
        self.move("advance", h.shift(self.pose, tree.rotation @ h.AXIS * 0.014))
        self.move("lower", h.shift(self.pose, -h.Z * 0.0235), 0.8)
        self.move("release", opening=1.0)
        self.loaded = False
        self.move("retract", h.shift(self.pose, self.retreat))
        self.move("exit", h.shift(self.pose, np.array([0.030, -0.075, 0.020])), 0.85)
        self.move("ready", sec=1.8, ready=True, level=0.0)
        return dict(self.p.paths)


def verify(args):
    scene, d, sg, clamp, abort = args
    p = Replay(scene, sim.Stress(d, 3 * sg, -3 * sg, 3 * sg, 0, 0.85, 45))
    a = Route(p, scene, clamp)
    r = Route(Plan(), scene, clamp)
    try:
        h.validate(scene["teal"], scene["tree"])
        paths = r.pickup()
        if abort:
            labels = ["approach", "standoff", "slide", "close", "proof lift", "lift", "carry"]
            labels = labels[: labels.index(abort) + 1]
            commands = []
            for i, k in enumerate(labels):
                commands.append((k, paths[k], int(i >= 5), i > 3))
            for i in reversed(range(len(labels))):
                k = labels[i]
                commands.append(("undo " + k, reverse(paths[k]), int(i >= 6), i > 3))
            for k, tr, lev, loaded in commands:
                samples = tr.samples[1:]
                p.execute(
                    k,
                    np.array([s.q_right + dp.BIAS for s in samples]),
                    np.array([s.dq_right for s in samples]),
                    np.array([s.gripper_right for s in samples]),
                    lev,
                    require_grip=loaded,
                )
            require(
                p.on_desk and not p.grasp and p.mug.xmat[8] > 0.995 and not p.stats["peg_hits"],
                "setdown",
            )
        else:
            a.hang(scene)
            a.move("ready", sec=1.8, ready=True, level=0.0)
            require(p.supported(), "lost after retreat")
            for k, t in p.plan.paths:
                if k == "settle":
                    break
                ref = paths[k].samples
                require(
                    len(ref) == len(t.samples)
                    and all(
                        np.allclose(u.q_right, w.q_right) and u.gripper_right == w.gripper_right
                        for u, w in zip(ref, t.samples, strict=True)
                    ),
                    "plan mismatch",
                )
    except (ValueError, RuntimeError) as exc:
        p.stats["reason"] = str(exc)
    return dict(droop=d, sign=sg, clamp=clamp, abort=abort, **p.stats)


if __name__ == "__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor

    scene = poses(Path(sys.argv[1]))
    cases = [
        (scene, d, s, c, None)
        for c in CLAMPS
        for d, s in [(0, 0), (15, 1), (20, -1), (25, 1), (25, -1)]
    ]
    cases.extend((scene, 25, 1, c, k) for c in CLAMPS for k in ("proof lift", "carry"))
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(verify, cases):
            print(json.dumps(row, default=float), flush=True)
