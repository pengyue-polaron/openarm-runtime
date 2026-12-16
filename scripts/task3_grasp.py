"""Offline rigid-grasp screening before Task 3 trajectory construction."""

import numpy as np

from openarm_runtime.control import dry_pour as dp
from openarm_runtime.control import hang as h
from openarm_runtime.control.residual import Grasp, inverse


def level_grasp(delta_grasp_yaw, pitch=4):
    """Return G_T_O. The handle defines object +X, independent of desk yaw."""
    turn = dp.rot(delta_grasp_yaw)
    return Grasp(inverse(h.PoseSE3(turn @ [0.018, 0, 0.048], turn @ dp.grip(pitch, 0))))


def endpoint_margin(hand, swivels, reserve=4):
    """Best minimum joint margin (degrees) over the complete elbow circle."""
    raw = h.shift(hand, -0.001 * (dp.BASE + hand.rotation @ dp.TOOL))
    try:
        q = np.degrees(h.ik.elbow_ik(raw, swivels) - dp.BIAS)
    except ValueError:
        return -np.inf
    low, high = np.degrees(dp.KIN.joint_limits("right"))
    low += reserve
    high -= reserve
    low[6], high[6] = -50, 50
    return float(np.minimum(q - low, high - q).min(axis=1).max())


def endpoints(scene):
    mug, tree = (h.PoseSE3(scene[k].xyz, scene[k].rotation) for k in ("teal", "tree"))
    return mug, h.aperture(tree, -0.042), h.aperture(tree, 0.006)


def ranked_offsets(scene, step=2):
    """Screen grasp angles for pickup, hover and square threading. No dispatch."""
    poses = endpoints(scene)
    swivels = np.arange(-360.0, 0.0, 1.0)
    candidates = []
    for delta in np.arange(-180.0, 180.0, step):
        grasp = level_grasp(delta)
        margins = []
        for pose in poses:
            margin = endpoint_margin(grasp.target(pose), swivels)
            if margin <= 0:
                break
            margins.append(margin)
        else:
            candidates.append((min(margins), float(delta)))
    return sorted(candidates, reverse=True)
