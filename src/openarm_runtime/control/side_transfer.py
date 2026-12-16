"""Task 1 side grasp. Identical stopped segments on the client and motor owner."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import depth_scene as d
from . import real2sim_runner as run
from . import steep_transfer as st
from .openarm_model import PoseSE3

KIN = st.KIN
GAP = 0.006
DEPTH = 0.052
HEIGHT = 0.096
YAW = 25.0


def orientation(yaw):
    return Rotation.from_euler("ZYX", [yaw, -80, 180], degrees=True).as_matrix()


def stroke(start, target, opening, speed, phase):
    if not 0 < speed <= 1 or not 0 <= opening <= 1:
        raise ValueError("Bad side stroke")
    origin = KIN.forward_kinematics("right", start.q_right)
    delta = target.position - origin.position
    name = phase.removeprefix("middle_")
    if name in ("entry", "seat"):
        if (
            np.linalg.norm(delta[:2]) > 2e-6
            or np.linalg.norm(target.rotation - origin.rotation) > 2e-5
            or opening != run.CLAMP
            or (name == "entry" and not 0.01999 <= -delta[2] <= 0.02301)
            or (name == "seat" and abs(delta[2] + 0.037) > 2e-6)
        ):
            raise ValueError("Invalid measured bore stroke")
        minimum = 1.875 * abs(delta[2]) / (0.028 if name == "entry" else 0.040)
    else:
        minimum = {
            "clamp": 0.82,
            "lift": 0.6,
            "carry": 0.8,
            "adjust": 0.44,
            "retract": 0.65,
            "release": 0.5,
        }[name]
    if phase.startswith("middle_"):
        phi = st.swivel_of(origin, start.q_right)
        end = -123.0 if name == "carry" else phi
        path = st.knots(origin, target, phi, end)
        path[0] = start.q_right
        samples = []
        run._stroke(
            samples,
            path,
            start.q_left,
            start.gripper_left,
            start.gripper_right,
            opening,
            speed,
            minimum,
        )
        return st.checked(samples)
    motion = run.insertion_stroke(KIN, start, target, opening, speed, minimum=minimum)
    return st.checked(motion.samples)


def segments(start, instructions, middle):
    for phase, target, opening, speed in instructions:
        if middle:
            phase = "middle_" + phase
        motion = stroke(start, target, opening, speed, phase)
        yield phase, target, speed, motion
        start = motion.samples[-1]


def pickup(start, pick, target, middle):
    def lift(z):
        return PoseSE3(pick.position + np.array([0, 0, z]), pick.rotation)

    def over(z, yaw):
        return PoseSE3(target.xyz + np.array([0, 0, HEIGHT + z]), orientation(yaw))

    steps = [
        ("clamp", pick, 0.05, 0.50),
        ("lift", lift(0.025), 0.05, 0.48),
        ("lift", lift(0.125), 0.05, 0.55),
        ("carry", over(0.119, 32 if middle else YAW), 0.05, 0.8),
    ]
    if middle:
        steps.append(("adjust", over(0.075, 27), 0.05, 0.5))
    steps.append(("adjust", over(0.072, YAW if not middle else 26), 0.05, 0.5))
    return segments(start, steps, middle)


def finish(start, pose, gap, middle):
    if not 0.005 <= gap <= 0.008:
        raise ValueError("Outside low hover")
    low = PoseSE3(pose.position - [0, 0, DEPTH + gap], pose.rotation)
    entry = PoseSE3(pose.position - [0, 0, 0.015 + gap], pose.rotation)
    steps = [("entry", entry, 0.05, 0.35), ("seat", low, 0.05, 0.45), ("release", low, 0.32, 0.50)]
    if middle:
        steps.append(
            ("retract", PoseSE3(low.position + np.array([0, 0, 0.040]), low.rotation), 0.32, 0.50)
        )
    high = PoseSE3(
        low.position + np.array([0, 0, 0.119]), orientation(32) if middle else low.rotation
    )
    steps.extend([("retract", high, 0.32, 0.75), ("release", high, 0.90, 0.5)])
    return segments(start, steps, middle)


def plan(source, target, middle, yaw=YAW):
    pick = PoseSE3(source.xyz + np.array([0, 0, HEIGHT]), orientation(yaw))
    samples = []
    ends = {}
    ready = KIN.ready_rad["right"]
    opening = KIN.ready_gripper_open_frac
    above = PoseSE3(pick.position + np.array([0, 0, 0.125]), pick.rotation)
    ik = KIN.solve_ik_dls(
        "right", above, q_init=ready, nullspace_gain=0, pos_tol_m=1e-6, rot_tol_rad=1e-5, restarts=0
    )
    if not ik.success:
        raise ValueError("Side approach unreachable")
    run._stroke(samples, [ready, ik.q_rad], KIN.ready_rad["left"], opening, opening, 0.90, 0.85)
    ends["approach"] = len(samples) - 1

    def append(name, motion, wait=0):
        for s in motion.samples[1:]:
            samples.append(replace(s, t_s=len(samples) / 150))
        for _ in range(wait):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
        ends[name] = len(samples) - 1

    append("grasp", stroke(samples[-1], pick, 0.90, 0.50, "adjust"), 38)
    names = ["clamp", "lift25", "lift", "transfer"] + (["turn"] if middle else []) + ["hover"]
    for name, (_, _pose, _, motion) in zip(
        names, pickup(samples[-1], pick, target, middle), strict=True
    ):
        append(name, motion, 30 if name in ("clamp", "lift25", "hover") else 0)
    low = PoseSE3(target.xyz + np.array([0, 0, HEIGHT + DEPTH + GAP]), orientation(YAW))
    append("low", stroke(samples[-1], low, 0.05, 0.5, "middle_adjust" if middle else "adjust"))
    for phase, _, _, motion in finish(samples[-1], low, GAP, middle):
        append(
            "clear" if motion.samples[-1].gripper_right > 0.8 else phase.removeprefix("middle_"),
            motion,
        )
    run._stroke(
        samples, [samples[-1].q_right, ready], KIN.ready_rad["left"], opening, 0.9, opening, 0.85
    )
    ends["ready"] = len(samples) - 1
    return st.checked(samples), ends


def verify(scene, index, hole, yaw):
    tube = scene.tubes[index]
    if (
        st.HOLES.get(tube.color) != hole
        or tube.hole is not None
        or scene.occupancy != tuple(i != hole for i in (1, 2, 3))
        or len(scene.tubes) != 3
        or {(t.color, t.hole) for j, t in enumerate(scene.tubes) if j != index}
        != {(c, h) for h, c in enumerate(("red", "yellow", "white"), 1) if h != hole}
        or not 21 <= yaw <= 32
    ):
        raise ValueError("Invalid side transfer")
    target = d.Pose(*scene.holes[hole - 1, :2], d.DESK + 0.006)
    motion = plan(tube.pose, target, hole == 2, yaw)
    result = run.verify(scene, index, target, motion=motion)
    result.hover_end = motion[1]["grasp"]
    return result
