"""35-degree wrist view. Work in the jaw frame, independent of world azimuth."""

from dataclasses import dataclass

import cv2
import numpy as np

from .depth_scene import ROLES


def tube_mask(rgb, color):
    if color == "yellow":
        hue, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        return (hue >= 14) & (hue <= 38) & (s > 95) & (v > 55)
    if color != "red":
        raise ValueError("Unsupported tube")
    r, g, b = cv2.split(rgb.astype(np.float32))
    return (r > 55) & (r > 1.65 * g) & (r > 1.2 * b)


def wrist_handle(rgb, color):
    mask = tube_mask(rgb, color)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    x, y = centers[1:].T
    valid = (abs(x - 340) < 165) & (y > 223) & (stats[1:, 4] > 900)
    if not valid.any():
        raise ValueError(f"No {color} handle between fingers")
    i = 1 + np.argmax(valid * stats[1:, 4])
    return labels == i


@dataclass(frozen=True)
class Center:
    left_px: float
    right_px: float
    tube_px: float
    width_px: float
    row: float = 370.0

    @property
    def offset_px(self):
        return self.tube_px - (self.left_px + self.right_px) / 2

    @property
    def offset_mm(self):
        # Perspective scale from the observed section of the 28 mm handle.
        return self.offset_px * 28 / self.width_px

    @property
    def forward_mm(self):
        # At 35 degrees, the projected square centre is near row 370 at +12 mm.
        # Downward image motion is opposite the horizontal approach direction.
        return (370.0 - self.row) * 28 / self.width_px

    def shift(self, rotation):
        axis = rotation[:, 1]
        forward = np.cross([0.0, 0.0, 1.0], axis)
        lateral = 0.9 * self.offset_mm
        forward_trim = 0.85 * self.forward_mm if abs(self.forward_mm) > 3 else 0.0
        delta = axis * lateral + forward * forward_trim
        return delta * min(1.0, 18.0 / max(np.linalg.norm(delta), 1e-6)) * 0.001


def measure(rgb, color):
    if rgb.shape != (480, 640, 3):
        raise ValueError("Expected the 640x480 wrist profile")
    r, g, b = cv2.split(rgb.astype(np.float32))
    blue = (b > 45) & (b > 1.6 * r) & (b > 1.15 * g)
    tube = wrist_handle(rgb, color)
    # Use the same image rows on both fingers, rejecting background and wrist housing.
    y, x = np.nonzero(tube)
    (cx, cy), edges, _ = cv2.minAreaRect(np.c_[x, y].astype(np.float32))
    spans = []
    jaws = []
    for j in range(320, 421):
        left = np.flatnonzero(blue[j, 20:275]) + 20
        right = np.flatnonzero(blue[j, 415:633]) + 415
        obj = np.flatnonzero(tube[j])
        if len(left) < 10 or len(right) < 10:
            continue
        lo, r = left[-1], right[0]
        if not 215 < r - lo < 413:
            continue
        jaws.append((lo, r))
        if len(obj) >= 55 and lo - 24 < obj[0] and obj[-1] < r + 24:
            spans.append((lo, r, (obj[0] + obj[-1]) / 2, obj[-1] - obj[0] + 1))
    if len(jaws) < 25:
        raise ValueError("Cannot see both open fingertips")
    if cy < 345:
        # High in the wrist view the square may share no rows with the fingers.
        if min(edges) < 85 or max(edges) > 225 or min(edges) < 0.6 * max(edges):
            raise ValueError("Invalid handle silhouette")
        center = Center(*np.median(jaws, axis=0), cx, min(edges), cy)
    elif len(spans) >= 25:
        span = np.asarray(spans)
        core = span[span[:, 3] > 0.82 * np.percentile(span[:, 3], 90)]
        center = Center(*np.median(core, axis=0), cy)
    else:
        raise ValueError("Invalid handle/finger overlap")
    # The apparent face width shrinks with raised grasp height. Use the actual
    # jaw span to gate initial acquisition. Motion remains capped at 18 mm.
    margin = center.width_px * 0.25
    if not (
        85 < center.width_px < 220
        and center.left_px + margin < center.tube_px < center.right_px - margin
    ):
        raise ValueError(f"Invalid wrist geometry {center}")
    return center


def held(rgb, color, reference=None):
    handle = wrist_handle(rgb, color)
    y, x = np.nonzero(handle)
    # A seated tube remains visible between the fingers after a failed lift.
    # A held handle stays at roughly the same scale and location in wrist pixels.
    if reference is not None:
        v, u = np.nonzero(wrist_handle(reference, color))
        ratio = len(x) / len(u)
        movement = np.hypot(np.median(x) - np.median(u), np.median(y) - np.median(v))
        if not 0.5 < ratio < 1.8 or movement > 0.35 * np.sqrt(len(u)):
            return False
    return bool(
        abs(np.median(x) - 340) < 75 and np.median(y) > 258 and handle[290:, 258:425].sum() > 1400
    )


def rise_mm(fitter, source, before, after, *, color=None):
    """Track upper colour edges against projected heights, including a seated tube."""
    tops = source.xyz * 1000 + np.array([[0, 0, 114], [0, 0, 139]])
    uv = fitter.project(tops) + fitter.offset[:, None]
    rises = []
    for role, points in zip(ROLES, uv, strict=True):
        if before.get(role) is None or after.get(role) is None:
            continue
        x, y = points[0]
        scale = (y - points[1, 1]) / 25
        if scale < 0.3:
            continue

        def edge(rgb, x=x, y=y):
            ys, xs = np.nonzero(tube_mask(rgb, color or fitter.color))
            support = ys[(abs(xs - x) < 34) & (ys > y - 65) & (ys < y + 90)]
            return np.percentile(support, 4) if support.size > 110 else np.nan

        rises.append((edge(before[role]) - edge(after[role])) / scale)
    valid = np.array(rises)[np.isfinite(rises)]
    if len(valid) < 3:
        raise ValueError("Too few external views for lift check")
    return valid


def check_lift(fitter, source, closed, after, neighbor=None):
    rise = np.median(rise_mm(fitter, source, closed, after))
    other = 0.0
    if neighbor is not None:
        other = np.median(rise_mm(fitter, neighbor.pose, closed, after, color=neighbor.color))
    print("Lift mm target / neighbor / relative", rise, other, rise - other, flush=True)
    if abs(other) > 4:
        raise RackLift("Neighbour moved during extraction")
    if not 15 < rise - other < 35 or not held(
        after["wrist_right"], fitter.color, closed["wrist_right"]
    ):
        raise ValueError("Unconfirmed grasp at 25 mm")


class RackLift(ValueError):
    """An ungrasped tube rose with the rack."""


def fingertip_z_mm(fitter, views, source_xy_mm, axis):
    """Five-view visual hull of the exposed jaw, aligned to the closing axis.

    At 90 degrees the near finger is on the +X side. Rotate the search
    volume with the grasp for desk picks. Use absolute calibrated world Z.
    """
    axis = np.asarray(axis)
    if abs(axis[2]) > 1e-4 or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("Expected horizontal jaw axis")
    coords = np.mgrid[0:74:2, -34:36:2, 270:366:2].reshape(3, -1).T
    basis = np.stack([axis, np.cross([0, 0, 1], axis), [0, 0, 1]])
    points = coords @ basis + np.array([*source_xy_mm, 0])
    pixels = np.rint(fitter.project(points)).astype(int)
    masks = []
    for role, uv in zip(ROLES, pixels, strict=True):
        if views.get(role) is None:
            continue
        h, w = views[role].shape[:2]
        x, y = uv.T
        if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
            continue
        r, g, b = views[role][y, x].astype(float).T
        mask = (b > 42) & (b > 1.8 * r) & (b > 1.22 * g)
        if mask.sum() >= 100:
            masks.append(mask)
    if len(masks) < 3:
        raise ValueError("Cannot localize near jaw relative to rim")
    support = np.logical_and.reduce(masks)
    if support.sum() < 100:
        support = np.sum(masks, axis=0) >= max(3, len(masks) - 1)
    if support.sum() < 100:
        raise ValueError("Cannot localize near jaw relative to rim")
    return float(np.percentile(points[support, 2], 1))


def rim_gap_mm(fitter, views):
    return fingertip_z_mm(fitter, views, fitter.hole[:2], [1, 0, 0]) - fitter.hole[2]


def clearance_trim_mm(z, extract):
    """Allow for the fingers flexing down as the gripper loads."""
    floor = 316.0 if extract else 315.0
    if not np.isfinite(z):
        raise ValueError("Invalid fingertip height")
    return max(0.0, floor + 5 - z)
