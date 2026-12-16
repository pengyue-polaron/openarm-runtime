"""Offline parked scene registration. Requires manually marked RGB observations.
The pose estimate and diagnostic image are not motor commands.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from openarm_runtime.control import depth_scene as ds
from openarm_runtime.control.cup_vision import boundary, dist, ring
from openarm_runtime.control.tabletop import PEGS

ROOTS = np.array([[11 * x, 11 * y, 1000 * h] for (x, y), h, z in PEGS])
TIPS = np.array([[68 * x, 68 * y, 1000 * z] for (x, y), h, z in PEGS])
RIM = ring(38.5, 104)
BODY = np.vstack([RIM, ring(38.5, 0)])
BASE = np.vstack([ring(70, 0), ring(70, 14)])
HANDLE = np.array(
    [
        [38.5, 0, 92],
        [69, 0, 92],
        [69, 0, 16],
        [38.5, 0, 16],
        [38.5, 0, 24],
        [61, 0, 24],
        [61, 0, 84],
        [38.5, 0, 84],
    ]
)
POST = np.array(
    [[a, b, z] for z in (14, 295) for a, b in ((11, 11), (-11, 11), (-11, -11), (11, -11))]
)


def rot(yaw):
    return Rotation.from_euler("z", yaw, degrees=True).as_matrix()


def world(points, q):
    return points @ rot(q[2]).T + np.r_[q[:2], 0.0]


class View:
    def __init__(self, i, frame, spec, marks):
        _, self.rgb, k = frame
        self.im = cv2.distanceTransform(
            255 - cv2.Canny(cv2.GaussianBlur(self.rgb, (3, 3), 0.7), 20, 50), cv2.DIST_L2, 5
        )
        tf = ds.RIG_TO_BASE @ ds.camera_mount(i, spec[i])
        self.origin = (tf[:3, 3] - [0, 0, ds.DESK]) * 1000
        self.r = tf[:3, :3]
        self.k = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
        self.d = np.array(k["coeffs"])
        self.uv = np.array([pt if pt else [np.nan] * 2 for pt in marks])

    def project(self, xyz):
        return cv2.projectPoints(
            (xyz - self.origin) @ self.r, np.zeros(3), np.zeros(3), self.k, self.d
        )[0][:, 0]

    def residual(self, q, tree):
        def proj(pts):
            return self.project(world(pts, q))

        if tree:
            e = proj(TIPS) - self.uv[:6]
            hull = boundary(proj(BASE))
            return e[np.isfinite(e)], dist(self.im, hull)
        rim = proj(RIM)
        center = (rim.min(0) + rim.max(0)) / 2
        e = np.vstack([center, proj(HANDLE[1:3])]) - self.uv[6:]
        return e.ravel(), dist(self.im, np.vstack([rim, boundary(proj(BODY))]))


def fit(views, cloud, seed, tree):
    x, y, z = cloud.T
    rad = np.hypot(x - seed[0], y - seed[1])
    if tree:
        points = cloud[(rad < 21) & (z > 22) & (z < 104)]
    else:
        points = cloud[(abs(rad - 38.5) < 9) & (z > 12) & (z < 103)]
    # Bound the influence of spurious wall depth on the translucent mug.
    sample = points[:: max(len(points) // 120, 1)]

    def residual(q):
        local = (sample - np.r_[q[:2], 0]) @ rot(q[2])
        depth = (
            abs(local[:, :2]).max(1) - 11 if tree else np.linalg.norm(local[:, :2], axis=1) - 38.5
        )
        out = [depth * (0.27 if tree else 0.10)]
        for v in views.values():
            e, edges = v.residual(q, tree)
            out.extend([e, edges[::4] * (0.52 if tree else 0.33)])
        return np.concatenate(out)

    r = least_squares(residual, seed, loss="soft_l1", f_scale=2, xtol=1e-7)
    if not r.success or not len(sample):
        raise ValueError("No RGB-D fit")
    print("tree" if tree else "mug", r.x, "depth candidates", len(points))
    return r.x


def triangulate(views, j, seed):
    use = [v for v in views.values() if np.isfinite(v.uv[j]).all()]

    def residual(q):
        return np.concatenate([v.project(q[None])[0] - v.uv[j] for v in use])

    return least_squares(residual, seed).x


def register(path):
    frames = ds.capture_rs_scene(path / "parked")
    marks = json.loads((path / "landmarks.json").read_text())
    spec = json.loads((ds.ROOT / "mujoco/rig_spec.json").read_text())["local_cameras"]
    views = {role: View(i, frames[role], spec, marks[role]) for i, role in enumerate(ds.ROLES)}
    cloud = ds.fuse(frames, max_height=0.35)[:, :3] * 1000 - [0, 0, ds.DESK * 1000]
    tree = fit(views, cloud, [345, 99, 5], True)
    mug = fit(views, cloud, [330, -81, 0], False)
    tip = world(TIPS, tree)[1]
    axis = world(ROOTS, tree)[1] - tip
    axis /= np.linalg.norm(axis)
    keys = [1, 7, 8]
    seeds = np.vstack([tip, world(HANDLE[1:3], mug)])

    def free(cams):
        return np.stack([triangulate(cams, j, x) for j, x in zip(keys, seeds, strict=True)])

    xyz = free(views)
    print("independent triangulation [peg2, handle outer top, bottom]", xyz)
    print("nominal model", seeds)
    results = {}
    for role, v in views.items():
        omit = free({k: w for k, w in views.items() if k != role})
        t, te = v.residual(tree, True)
        m, me = v.residual(mug, False)
        results[role] = {
            "peg2_px": np.linalg.norm(t[2:4]),
            "all_visible_pegs_rms_px": np.sqrt(t @ t / (len(t) / 2)),
            "base_edge_median_px": float(np.median(te)),
            "rim_center_px": np.linalg.norm(m[:2]),
            "handle_outer_rms_px": np.linalg.norm(m[2:]) / np.sqrt(2),
            "mug_edge_median_px": float(np.median(me)),
            "omission_shift_mm": np.linalg.norm(omit - xyz, axis=1).tolist(),
        }
    data = {
        "tree_xy_mm_yaw_deg": tree.tolist(),
        "mug_xy_mm_yaw_deg": mug.tolist(),
        "upside": False,
        "peg2_tip_mm_above_desk": tip.tolist(),
        "peg2_axis_inward": axis.tolist(),
        "handle_direction": rot(mug[2])[:, 0].tolist(),
        "nominal_aperture_mm": 22.5,
        "inner_aperture_measured": False,
        "free_xyz_mm_above_desk_peg2_handle_top_bottom": xyz.tolist(),
        "views": results,
    }
    print(json.dumps(data, indent=2))
    (path / "scene.json").write_text(json.dumps(data, indent=2) + "\n")
    return views, tree, mug, data


def projection(view, tree, mug, scale=2):
    wood = (255, 196, 74)
    mint = (64, 250, 226)
    lime = (161, 255, 76)
    im = cv2.resize(view.rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def px(x):
        return np.rint((x + 0.5) * scale - 0.5).astype(np.int32)

    def path(x, c, closed=False, width=2):
        pts = px(x)
        cv2.polylines(im, [pts], closed, (9, 21, 29), width + 2, cv2.LINE_AA)
        cv2.polylines(im, [pts], closed, c, width, cv2.LINE_AA)

    def t(x):
        return view.project(world(x, tree))

    def m(x):
        return view.project(world(x, mug))

    path(boundary(t(BASE)), wood, True)
    path(boundary(t(POST)), wood, True)
    for i, (root, tip) in enumerate(zip(ROOTS, TIPS, strict=True)):
        c = lime if i == 1 else wood
        path(t(np.stack([root, tip])), c, width=4 if i == 1 else 2)
        cv2.circle(im, px(t(tip[None])[0]), 8 if i == 1 else 5, c, 2, cv2.LINE_AA)
    path(boundary(m(BODY)), mint, True)
    path(m(RIM), mint, True)
    path(m(HANDLE), mint, True)
    for mark in view.uv:
        if np.isfinite(mark).all():
            for col, w in [((10, 14, 23), 5), ((255, 87, 149), 3)]:
                cv2.drawMarker(im, px(mark), col, cv2.MARKER_CROSS, 16, w, cv2.LINE_AA)
    return im


def overlay(path, views, tree, mug, data):
    from PIL import Image, ImageDraw, ImageFont

    board = Image.new("RGB", (2460, 1940), "#0b1520")
    draw = ImageDraw.Draw(board)

    def label(x, y, s, size=30, c="#eaf4fc", bold=False):
        font = "DejaVuSans-Bold" if bold else "DejaVuSans"
        draw.text((x, y), s, font=ImageFont.truetype(font + ".ttf", size), fill=c)

    label(32, 20, "TASK 3    /    Thor    •    Parked RGB-D + RGB", 43, bold=True)
    label(1520, 26, "REGISTRATION CHECK    /    MOTION HELD", 36, "#ffbd85", True)
    cells = [("agent", 175), ("agent_4", 230), ("agent_5", 204), ("agent_3", 191), ("agent_2", 115)]
    for i, (key, x0) in enumerate(cells):
        x, y = 24 + 812 * (i % 3), 106 + 910 * (i // 3)
        v = views[key]
        im = projection(v, tree, mug)
        top = 80 if key == "agent_3" else 26
        board.paste(Image.fromarray(im[top : top + 828, 2 * x0 : 2 * x0 + 788]), (x, y))
        info = data["views"][key]
        label(x + 4, y + 840, key, 28, bold=True)
        label(
            x + 188,
            y + 842,
            f"Tip {info['peg2_px']:.2f} px    /    Handle RMS {info['handle_outer_rms_px']:.2f} px",
            25,
        )
    x = 1670
    label(x, 1038, "Five-view fit", 40, bold=True)
    for j, (s, c) in enumerate(
        [
            ("Tree model and six peg axes", "#ffc44a"),
            ("Peg 2   /   insertion toward post", "#a1ff4c"),
            ("Upright mug and nominal handle", "#40fae2"),
            ("+   Marked RGB landmarks", "#ff5795"),
        ]
    ):
        label(x, 1110 + j * 53, s, 30, c, True)
    label(x, 1354, "Base XY in mm   /   yaw in degrees", 26, "#acc3d7")
    for j, (name, q) in enumerate([("Tree", tree), ("Mug", mug)]):
        label(x, 1401 + j * 50, f"{name}     {q[0]:.1f}    {q[1]:+.1f}      {q[2]:+.1f}°", 30)
    a, b, z = data["peg2_tip_mm_above_desk"]
    label(x, 1530, f"Tip     {a:.1f}    {b:+.1f}      {z:.1f} above desk", 28)
    label(x, 1625, "Inner opening unverified", 33, "#ffbd85", True)
    delta = max(max(d["omission_shift_mm"][1:]) for d in data["views"].values())
    label(x, 1686, "Leaving out one camera moved a", 29)
    label(x, 1731, f"handle endpoint by up to {delta:.2f} mm.", 29)
    label(x, 1815, "Errors use original 640 x 480 pixels.", 25, "#acc3d7")
    board.save(path / "scene_fit.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    path = ap.parse_args().path
    overlay(path, *register(path))
