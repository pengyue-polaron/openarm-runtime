"""Empty-hand D405 look-down paths, one arm at a time, coordinates in mm."""

import time
from dataclasses import replace
from itertools import product

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from openarm_runtime.collection import diagnostics

from . import dry_pour as dp
from .cup_scene import require
from .cup_transfer import check_joints


def check_layout(xy):
    require(
        np.shape(xy) == (2, 2)
        and np.isfinite(xy).all()
        and min(xy[:, 0]) >= 260
        and xy[0, 1] > 0 > xy[1, 1]
        and np.linalg.norm(xy[0] - xy[1]) >= 135,
        f"Unsafe layout {xy}",
    )


def peek_path(side, xy):
    check_layout(xy)
    left = side == "left"
    center = xy[0 if left else 1]
    base, tool, bias = (
        (dp.LEFT_BASE, dp.LEFT_TOOL, dp.LEFT_BIAS) if left else (dp.BASE, dp.TOOL, dp.BIAS)
    )
    yaw = dp.rot(-50 if left else 50)
    ready = dp.KIN.ready_rad

    def ik(u):
        # Approximate D405 optical center and 29 degree cant, used only for framing.
        rot = yaw @ dp.grip(46 + 12 * u, 0)
        p = (
            np.r_[center, 248 + 290 - 90 * u]
            - yaw[:, 0] * 20
            - rot @ np.add([90, 0, -86], tool)
            - base
        )
        if left:
            p, rot = dp.MIRROR @ p, dp.MIRROR @ rot @ dp.MIRROR
        q = dp.elbow_ik(dp.PoseSE3(p * 0.001, rot), [-170])[0]
        return q * (dp.SIGNS if left else 1) - bias

    samples = []

    def stroke(points, seconds):
        path = CubicSpline(np.linspace(0, 1, len(points)), points)
        u, v = dp.progress(np.linspace(0, 1, round(seconds * dp.HZ) + 1))
        for q, dq in zip(path(u), path(u, 1) * v[:, None] / seconds, strict=True):
            require(np.max(abs(dq)) < 1.05, "Peek speed")
            t = len(samples) / dp.HZ
            samples.append(
                dp.TrajectorySample(t, q, dq, ready["right"], np.zeros(7), 1.0, 0.5)
                if left
                else dp.TrajectorySample(t, ready["left"], np.zeros(7), q, dq, 0.5, 1.0)
            )

    stroke([ready[side], ik(0)], 2.25)
    stroke([ik(u) for u in np.linspace(0, 1, 31)], 1.25)
    traj = check_joints(samples)
    checker = dp.SceneCollisionChecker(dp.KIN)
    # Enclose both fully open TPU fingers and hand housing, including the flared base.
    boxes = [
        ([-14, 46, -56], [14, 81, 17]),
        ([-14, -81, -56], [14, -46, 17]),
        ([-32, -88, -90], [32, 88, -63]),
    ]
    bounds = np.array([list(product(*zip(a, b, strict=True))) for a, b in boxes])
    minimum = np.inf
    for s in samples:
        require(not checker.check_state(s.q_left, s.q_right).collision, "Peek collision")
        fk = dp.KIN.forward_kinematics(side, getattr(s, "q_" + side) + bias)
        origin = fk.position * 1000 + base + fk.rotation @ tool
        world = bounds @ fk.rotation.T + origin
        require(world[:, :, 2].min() > 248 + 24, "Peek desk clearance")
        # Distance of the cup axis segment to each oriented box. Sample every
        # millimeter in Z and subtract one extra millimeter for discretization.
        points = np.column_stack([np.repeat(xy, 91, axis=0), np.tile(np.arange(248, 339), 2)])
        local = (points - origin) @ fk.rotation
        for a, b in boxes:
            distance = np.linalg.norm(local - np.clip(local, a, b), axis=1).reshape(2, 91)
            distance[0] -= 32
            distance[1] -= np.where(np.arange(91) <= 21, 42, 37)
            minimum = min(minimum, distance.min() - 1)
    print(side, "peek clearance lower bound mm", minimum, flush=True)
    require(minimum >= 12, "Peek cup clearance")
    return traj


def peek(agent, xy, label):
    for side, color in [("left", "white"), ("right", "yellow")]:
        path = peek_path(side, xy)
        back = check_joints(
            [
                replace(s, t_s=i / dp.HZ, dq_left=-s.dq_left, dq_right=-s.dq_right)
                for i, s in enumerate(reversed(path.samples))
            ]
        )
        agent.prepare(side)
        require(agent.calibrated[side] >= 94 and not agent.stop_requested, "Peek opening or stop")
        agent.dispatch(path, "peek", side)
        try:
            time.sleep(0.45)
            agent.feedback()
            frames = agent.scene.capture()
            for role in ("wrist_" + side, "agent_5"):
                name = f"peek_{color}_{label}" + ("_external" if role == "agent_5" else "")
                diagnostics.image(
                    str(agent.root / (name + ".jpg")),
                    frames[role][:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 97],
                )
        finally:
            agent.dispatch(back, "ready", side)
            agent.ready()
