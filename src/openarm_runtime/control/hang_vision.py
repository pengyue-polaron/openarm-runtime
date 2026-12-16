"""Five-view Task 3 pose contracts in base metres. No camera acquisition."""

from pathlib import Path

import numpy as np

from .depth_scene import DESK, ROLES, capture_rs_scene, fuse
from .openarm_model import PoseSE3
from .virtual_scan import estimate

TIP = np.array([0, -0.068, 0.166])
AXIS = np.array([0, 0.057, -0.029])
AXIS /= np.linalg.norm(AXIS)
CENTER = np.array([0.04975, 0, 0.054])
MUG = np.array(
    [
        [0, 0, 0],
        [0, 0, 0.104],
        [0.065, 0, 0.020],
        [0.065, 0, 0.088],
        [-0.0385, 0, 0.104],
        [0, 0.0385, 0],
    ]
)
TREE = np.array(
    [[0, 0, 0], [0, 0, 0.295], [0, -0.011, 0.137], TIP, [-0.068, 0, 0.206], [0.068, 0, 0.228]]
)


def apply(p, x):
    return p.position + np.asarray(x) @ p.rotation.T


class InvalidFit(ValueError):
    """No authorization to enter the aperture."""


def fit(template, views, *, allow_occlusion=False):
    """Kabsch fit of corresponding landmarks already transformed into the base."""
    if not set(views) <= set(ROLES) or len(views) < (3 if allow_occlusion else len(ROLES)):
        raise InvalidFit("missing view")
    pts = np.array([views[k] for k in ROLES if k in views])
    if pts.shape != (len(views), *template.shape) or not np.isfinite(pts).all():
        raise InvalidFit("invalid landmarks")
    target = np.median(pts, axis=0)
    u, _, v = np.linalg.svd((target - target.mean(0)).T @ (template - template.mean(0)))
    R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    pose = PoseSE3(target.mean(0) - R @ template.mean(0), R)
    if np.linalg.norm(apply(pose, template) - pts, axis=2).max() > 0.003:
        raise InvalidFit("inconsistent views")
    return pose


def parked(path):
    if not path or not Path(path).is_dir():
        raise InvalidFit("a saved five-camera directory is required")
    frames = capture_rs_scene(Path(path))
    if set(frames) != set(ROLES) or any(
        np.count_nonzero(np.isfinite(d) & (d > 0.05)) < 100 for d, _, _ in frames.values()
    ):
        raise InvalidFit("missing or invalid depth")

    cloud = fuse(frames, max_height=0.33)[:, :3] - [0, 0, DESK]
    poses = estimate("hang", cloud)
    tree = poses["tree"]
    local = (np.add(cloud, [0, 0, DESK]) - tree.xyz) @ tree.rotation
    base = local[(local[:, 2] > 0.009) & (local[:, 2] < 0.017)]
    tip = local[np.linalg.norm(local - TIP, axis=1) < 0.008]
    if len(tip) < 8 or (abs(np.linalg.norm(base[:, :2], axis=1) - 0.070) < 0.003).sum() < 30:
        raise InvalidFit("tree base or peg 2 not confirmed")
    return poses
