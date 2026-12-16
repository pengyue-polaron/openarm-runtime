"""Fit a V5 silhouette relative to the parked bore. Base axes, millimetres, degrees."""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from . import depth_scene as depth
from .multiview import quorum, supports


def _directions(n):
    a = np.arange(n) * (2 * np.pi / n)
    return np.array([np.cos(a), np.sin(a)])


def _rim_offset(rgb, center, ring):
    """Subpixel registration of the dark-to-light inner edge of an empty bore."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rays = ring[None] * np.linspace(0.65, 1.35, 36)[:, None, None]
    normals = ring @ np.linalg.inv(ring.T @ ring) * len(ring) / 2
    xy = np.zeros(2)
    for _ in range(6):
        coordinates = (center + xy + rays).astype("float32")
        v = cv2.remap(gray, coordinates, None, cv2.INTER_LINEAR).astype(float)
        gradients = v[5:] - v[:-5]
        best = gradients.argmax(0) + 2.5
        take = (gradients.max(0) > 9) & (best > 3) & (best < 32)
        if take.sum() < 2 or np.linalg.matrix_rank(normals[take]) < 2:
            raise ValueError("Missing parked rim")
        xy += 0.5 * np.linalg.lstsq(normals[take], (best[take] - 17.5) * 0.02, rcond=None)[0]
    return xy


@dataclass(frozen=True)
class Observation:
    bottom: np.ndarray  # relative to bore entrance
    tilt: np.ndarray  # rotation vector (roll, pitch) from Z
    yaw: float
    residual: float

    @property
    def aligned(self):
        return np.linalg.norm(self.bottom[:2]) <= 1.2 and np.linalg.norm(self.tilt) < 2.5


class TubeFitter:
    def __init__(self, calibration, hole_mm, references, *, color="red"):
        if color not in ("red", "yellow"):
            raise ValueError("Unknown handle")
        self.color = color
        cameras = json.loads((depth.ROOT / "mujoco/rig_spec.json").read_text())["local_cameras"]
        self.hole = np.asarray(hole_mm)
        self.views = []
        for i, role in enumerate(depth.ROLES):
            transform = depth.RIG_TO_BASE @ depth.camera_mount(i, cameras[i])
            k = calibration[role]["color_intrinsics"]
            K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
            self.views.append(
                (transform[:3, 3] * 1000, transform[:3, :3], K, np.array(k["coeffs"]))
            )
        self.centers = self.project(self.hole[None])[:, 0]
        ring = (
            self.project(self.hole + 17.5 * np.c_[_directions(160).T, np.zeros(160)])
            - self.centers[:, None]
        )
        self.offset = np.zeros((len(depth.ROLES), 2))
        self.calibrated = set(depth.ROLES)
        if references is not None:
            for j, role in enumerate(depth.ROLES):
                offsets = []
                for ref in references:
                    if ref.get(role) is None:
                        continue
                    try:
                        offsets.append(_rim_offset(ref[role], self.centers[j], ring[j]))
                    except (cv2.error, ValueError):
                        continue
                if offsets:
                    self.offset[j] = np.mean(offsets, axis=0)
                else:
                    self.calibrated.discard(role)
            quorum(self.calibrated)
        pts = np.unique(
            np.fromfile(depth.TUBE_MESH[color], dtype="3f4,(3,3)f4,u2", offset=84)["f1"].reshape(
                -1, 3
            ),
            axis=0,
        ).astype(float)
        self.vertices = pts[ConvexHull(pts).vertices]
        self.directions = _directions(48)

    def project(self, obj):
        zero = np.zeros(3)
        return np.stack(
            [
                cv2.projectPoints((obj - xyz) @ R, zero, zero, K, dist)[0][:, 0, :]
                for xyz, R, K, dist in self.views
            ]
        )

    def _support(self, role, image, center, *, split_handle=False):
        x, y = np.rint(center).astype(int)
        x0, y0 = max(0, x - 76), max(0, y - 205)
        rgb = image[y0 : y + 52, x0 : x + 76]
        red, g, b = cv2.split(rgb.astype(np.float32))
        mask = ((red > 48) & (red > 1.63 * g) & (red > 1.22 * b)).astype("uint8")
        if self.color == "yellow":
            hue, sat, value = cv2.split(cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV))
            mask = ((hue >= 14) & (hue <= 38) & (sat > 95) & (value > 55)).astype("uint8")
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n == 1:
            raise ValueError(f"No {self.color} tube in {role}")
        # The side view can have two red regions separated by the near finger.
        ids = 1 + np.flatnonzero(stats[1:, 4] > 230) if role == "agent" else []
        if self.color == "yellow":
            # Exclude the yellow cup in the background and small highlights.
            cx, cy = center - [x0, y0]
            distances = np.hypot(
                stats[1:, 0] + stats[1:, 2] / 2 - cx, stats[1:, 1] + stats[1:, 3] / 2 - (cy - 55)
            )
            score = np.where(
                (distances < 100) & (stats[1:, 4] > 100), stats[1:, 4] / (100 + distances**2), 0
            )
            if not score.max():
                raise ValueError(f"Missing yellow handle in {role}")
            ids = [1 + score.argmax()]
        if not len(ids):
            ids = [1 + np.argmax(stats[1:, 4])]
        if split_handle:
            # A steep jaw can cut the square off from the cylindrical silhouette
            # in any camera. Only merge vertically adjacent, overlapping blobs.
            base = ids[0]
            bx, by, bw, bh, _ = stats[base]
            for j, (xj, yj, wj, hj, area) in enumerate(stats[1:], 1):
                if j in ids or area < 130:
                    continue
                overlap = min(bx + bw, xj + wj) - max(bx, xj)
                gap = max(yj - (by + bh), by - (yj + hj))
                if overlap >= 0.25 * min(wj, bw) and -12 <= gap <= 35:
                    ids = [*ids, j]
        v, u = np.nonzero(np.isin(lab, ids))
        return (np.stack([u + x0, v + y0], axis=1) @ self.directions).max(0)

    def seated_handle(self, images):
        """Full rack: only the upper handle silhouette is visible. Fit at known seat Z."""
        measured = supports(self, images, self.centers, False)
        good = np.isfinite(measured).all(1)
        upper = self.directions[1] < 0.1
        vertices = self.vertices[self.vertices[:, 2] >= 60]

        def error(p):
            xyz = Rotation.from_euler("z", p[2], degrees=True).apply(vertices)
            uv = self.project(xyz + self.hole + [p[0], p[1], -52])
            return ((uv @ self.directions).max(1) - measured)[good][:, upper].ravel()

        result = min(
            (
                least_squares(error, [0.0, 0.0, a], loss="soft_l1", f_scale=0.8)
                for a in (-20.0, 25.0)
            ),
            key=lambda r: r.cost,
        )
        xy = result.x[:2].copy()
        # The 33 mm cylinder has just 1 mm of radial play in the 35 mm bore.
        # Keep the bore as the reference when absolute RGB calibration is biased.
        xy *= min(1.0, (35 - depth.DIAMETER[self.color]) * 0.375 / max(1e-9, np.linalg.norm(xy)))
        yaw = (result.x[2] + 45) % 90 - 45
        print(
            "Seated handle RGB XY mm / yaw deg",
            result.x,
            "constrained XY mm",
            xy,
            "median px",
            np.median(abs(result.fun)),
        )
        return xy, float(yaw)

    def rack_shift(self, rack, before, after, *, se2=False):
        """Track base and unchanged neighbours. Return XY mm and optional yaw radians."""
        adjacent = 0 if self.color == "red" else -60
        points = (
            rack.xyz * 1000
            + np.array(
                [[u, v, 4] for u in (-84, -30, 30, 84) for v in (29, -29)]
                + [[adjacent, 0, 55], [60, 0, 55], [adjacent, 0, 119], [60, 0, 119]]
            )
            @ rack.rotation.T
        )
        uv = self.project(points)
        flow, valid = [], []
        for j, role in enumerate(depth.ROLES):
            if role not in before or role not in after:
                flow.append(np.zeros_like(uv[j]))
                valid.append(np.zeros(len(points), bool))
                continue
            start = (uv[j] + self.offset[j]).astype(np.float32)
            a, b = (cv2.cvtColor(images[role], cv2.COLOR_RGB2GRAY) for images in (before, after))
            end, status, _ = cv2.calcOpticalFlowPyrLK(
                a, b, start, None, winSize=(17, 17), maxLevel=1
            )
            flow.append(end - start)
            valid.append(status[:, 0].astype(bool))
        valid = np.stack(valid)
        if (valid.sum(1) >= 3).sum() < 3:
            raise ValueError("No rack tracks")

        center = rack.xyz * 1000

        def err(x):
            xyz = Rotation.from_euler("z", x[2]).apply(points - center) + center + np.r_[x[:2], 0]
            return (self.project(xyz) - uv - flow)[valid].ravel()

        result = least_squares(err, np.zeros(3), loss="soft_l1", f_scale=0.25)
        if (
            not result.success
            or np.linalg.matrix_rank(result.jac) != 3
            or np.median(abs(result.fun)) > 1.5
        ):
            raise ValueError("Unresolved rack pose")
        return result.x if se2 else result.x[:2]

    def visible_desk_edges(self, images, seed):
        """Reject support directions hidden by the blue jaws in READY.

        Use the table plane only to locate the predicted silhouette. The actual
        orientation check below remains a free six-parameter fit.
        """
        nominal = self.fit(images, seed, standing=True)
        verts = Rotation.from_euler("z", nominal.yaw, degrees=True).apply(self.vertices)
        uv = self.project(verts + self.hole + nominal.bottom) + self.offset[:, None]
        visible = []
        for role, points in zip(depth.ROLES, uv, strict=True):
            if role not in images:
                visible.append(np.zeros(self.directions.shape[1], bool))
                continue
            r, g, b = cv2.split(images[role].astype(np.float32))
            blue = (b > 55) & (b > 1.7 * r) & (b > 1.15 * g)
            # Include a small border for shadows, edge blur and projection error.
            mask = cv2.dilate(blue.astype(np.uint8), np.ones((17, 17), np.uint8))
            x, y = points[(points @ self.directions).argmax(0)].astype(int).T
            if (
                (x < 0).any()
                or (x >= mask.shape[1]).any()
                or (y < 0).any()
                or (y >= mask.shape[0]).any()
            ):
                visible.append(np.zeros(self.directions.shape[1], bool))
                continue
            visible.append(mask[y, x] == 0)
        visible = np.stack(visible)
        if np.count_nonzero(visible.sum(axis=1) >= self.directions.shape[1] // 3) < 3:
            raise ValueError("Insufficient unoccluded tube edges")
        return visible

    def fit(
        self, images, seed=(0, 0, 20, 0, 0, 25), *, standing=False, visible=None, split_handle=False
    ):
        centers = self.project((self.hole + seed[:3])[None])[:, 0]
        # The archive contract flags entirely zeroed buffers as corrupt.
        # Absent views and ordinary arm occlusion use the remaining support.
        if any(im is not None and not im.any() for k, im in images.items() if k in depth.ROLES):
            raise ValueError(f"No {self.color} signal in corrupt RGB frame")
        obs = supports(self, images, centers + self.offset, split_handle)
        mask = np.isfinite(obs)
        if visible is not None:
            mask &= visible
        quorum(np.flatnonzero(mask.any(1)))

        def err(p):
            rot = Rotation.from_rotvec([*p[3:5], 0], degrees=True) * Rotation.from_euler(
                "z", p[5], degrees=True
            )
            uv = self.project(rot.apply(self.vertices) + self.hole + p[:3]) + self.offset[:, None]
            residual = (uv @ self.directions).max(1) - obs
            return residual[mask]

        if standing:
            # A tube resting flat has three unknowns, independent of wrist droop.
            def upright(v):
                return np.array([v[0], v[1], seed[2], 0, 0, v[2]])

            res = least_squares(
                lambda v: err(upright(v)), np.asarray(seed)[[0, 1, 5]], loss="soft_l1", f_scale=0.9
            )
            p = upright(res.x)
            return Observation(p[:3], p[3:5], p[5], float(np.median(abs(res.fun))))
        res = least_squares(err, seed, loss="soft_l1", f_scale=0.9, max_nfev=70)
        p = res.x
        return Observation(p[:3], p[3:5], p[5], float(np.median(abs(res.fun))))
