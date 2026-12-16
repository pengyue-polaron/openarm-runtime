"""Offline only. Screen both arms, then replay the peg 2 controller on a registered scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.control import hang as h
from openarm_runtime.control import hang_sim as sim
from openarm_runtime.control.depth_scene import DESK, Pose
from openarm_runtime.control.dry_pour import MIRROR, SIGNS
from openarm_runtime.control.tabletop import PEGS
from openarm_runtime.control.tabletop_runner import grip


def poses(path):
    data = json.loads((path / "scene.json").read_text())
    if data["upside"] is not False:
        raise ValueError("Upright scan required")

    def pose(name):
        x, y, a = data[f"{name}_xy_mm_yaw_deg"]
        return Pose(x * 0.001, y * 0.001, yaw=np.radians(a))

    return {"teal": pose("mug"), "tree": pose("tree")}


def reach(side, pose):
    ref = (
        pose
        if side == "right"
        else h.PoseSE3(MIRROR @ pose.position, MIRROR @ pose.rotation @ MIRROR)
    )
    try:
        q = h.ik.elbow_ik(ref, [h.ik.swivel(ref)])[0]
        if side == "left":
            q = q * SIGNS
        lo, hi = h.ik.KIN.joint_limits(side)
        if not ((q > lo) & (q < hi)).all():
            raise ValueError("joint range")
        sim.check_wrist(q)
        actual = h.ik.KIN.forward_kinematics(side, q)
        if (
            np.linalg.norm(actual.position - pose.position) > 1e-5
            or np.linalg.norm(actual.rotation - pose.rotation) > 1e-4
        ):
            raise ValueError("FK")
        return round(float(np.degrees(q[6])), 2)
    except ValueError as exc:
        return str(exc)


def screen(scene):
    mug, tree = scene["teal"], scene["tree"]
    for side in ("right", "left"):
        palm = Rotation.from_euler(
            "z", 12 if side == "right" else -12, degrees=True
        ).as_matrix() @ grip(12, 0)
        print(
            side,
            "pick J7",
            reach(side, h.PoseSE3(mug.xyz + mug.rotation @ h.OFFSET, mug.rotation @ palm)),
        )
        for i, ((x, y), a, b) in enumerate(PEGS, 1):
            inward = tree.rotation @ np.array([-0.057 * x, -0.057 * y, a - b])
            inward /= np.linalg.norm(inward)
            end = tree.xyz + tree.rotation @ [0.068 * x, 0.068 * y, b]
            results = []
            for sign in (1, -1):
                handle = sign * tree.rotation @ [-y, x, 0]
                r = np.column_stack([handle, sign * inward, np.cross(handle, sign * inward)])
                results.append(
                    [
                        reach(
                            side, h.PoseSE3(end + u * inward + r @ (h.OFFSET - h.CENTER), r @ palm)
                        )
                        for u in (-0.042, 0.006)
                    ]
                )
            print(side, "peg", i, "J7 [hover, entry] for both handle directions", results)


class Trial(h.HangAgent):
    def move(self, label, dest=None, sec=0.35, **kw):
        if label == "proof lift":
            dest = h.shift(self.pose, 0.025 * h.Z)
            sec = 0.65
        if label == "advance":
            dest = h.shift(self.pose, self.advance * (dest.position - self.pose.position) / 0.014)
        if label in ("thread", "advance"):
            # Peak of the cubic-ramp speed profile is 1/(1-.26) times mean.
            sec = np.linalg.norm(dest.position - self.pose.position) / (0.030 * 0.74)
        if label == "retract" and self.short:
            dest = h.shift(self.pose, self.retreat)
        try:
            super().move(label, dest, sec, **kw)
        except ValueError as exc:
            raise sim.Stop(label + " / " + str(exc)) from exc
        if label == "proof lift":
            s = self.p.stats
            s["lift_mm"] = 1000 * (self.p.mug.xpos[2] - DESK)
            s["tilt_deg"] = np.degrees(np.arccos(np.clip(self.p.mug.xmat[8], -1, 1)))
            if s["lift_mm"] < 18 or s["tilt_deg"] >= 6:
                raise sim.Stop("test lift failed")


def replay(scene, stress, short=False, advance=0.014):
    p = sim.Plant(scene, stress, replay=True)
    agent = Trial(p, 41)
    agent.short = short
    agent.advance = advance
    agent.retreat = scene["tree"].rotation @ [-0.060, -0.028, -0.012]
    try:
        h.validate(scene["teal"], scene["tree"])
        agent.hang(scene)
    except ValueError as exc:
        p.stats["reason"] = str(exc)
    print(
        stress, "short", short, "advance", advance, json.dumps(p.stats, default=float), flush=True
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    scene = poses(ap.parse_args().path)
    print(scene)
    screen(scene)
    for short, advance in [
        (False, 0.014),
        (True, 0.014),
        (True, 0.010),
        (True, 0.006),
        (True, 0.003),
    ]:
        for d, sign in [(0, 0), (15, 1), (20, -1), (25, 1)]:
            replay(scene, sim.Stress(d, 3 * sign, -3 * sign, 3 * sign, 0, 0.85, 45), short, advance)
