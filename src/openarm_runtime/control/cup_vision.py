"""Track CAD silhouettes from the parked 5-view reference. Dimensions in mm."""

import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from . import depth_scene as ds
from .dry_pour import SPOTS, YELLOW
from .multiview import preprocess, quorum
from .refined_twin import STL, finray_mesh


def ring(r, z):
    a = np.arange(96) * np.pi / 48
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), z)]


WHITE = np.vstack([ring(32, 0), ring(32, 88)])
GOLD = np.vstack([ring(42, 0), ring(42, 4), ring(37, 21), ring(37, 90)])


def edges(rgb):
    return cv2.distanceTransform(
        255 - cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.8), 38, 85), cv2.DIST_L2, 5
    )


def boundary(uv):
    hull = cv2.convexHull(uv.astype(np.float32))[:, 0, :]
    hull = np.vstack([hull, hull[0]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hull, axis=0), axis=1))]
    a = np.arange(100) * arc[-1] / 100
    return np.stack([np.interp(a, arc, z) for z in hull.T], axis=1)


def dist(im, uv):
    from scipy.ndimage import map_coordinates

    return map_coordinates(im, uv.T[::-1], order=1, cval=30)


def fit(fun, x, scale=3):
    def jac(x):
        return np.stack([(fun(x + v) - fun(x - v)) / 0.6 for v in 0.3 * np.eye(len(x))], axis=1)

    return least_squares(fun, x, jac=jac, loss="soft_l1", f_scale=scale, max_nfev=28, ftol=1e-4)


class Cups:
    def __init__(self, path, source=SPOTS[0], target=YELLOW):
        self.target = target
        spec = json.loads((ds.ROOT / "mujoco/rig_spec.json").read_text())["local_cameras"]
        cal = json.loads((path / "parked/role_factory_calibration.json").read_text())
        self.cams = {}
        self.offset = {}
        for i, role in enumerate(ds.ROLES):
            k = cal[role]["color_intrinsics"]
            t = ds.RIG_TO_BASE @ ds.camera_mount(i, spec[i])
            self.cams[role] = (
                t[:3, 3] * 1000,
                t[:3, :3],
                np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]),
                np.array(k["coeffs"]),
            )
            im = edges(cv2.imread(str(path / f"after_{role}.png"))[:, :, ::-1])
            self.offset[role] = np.zeros(2)
            off = []
            for mesh, p in [(WHITE, source), (GOLD, target)]:
                b = boundary(self.project(role, mesh + np.r_[p, 248]))
                res = fit(lambda x, im=im, b=b: dist(im, b + x), np.zeros(2))
                off.append(res.x)
            self.offset[role] = np.mean(off, 0)

    def project(self, role, points):
        c, r, k, d = self.cams[role]
        return (
            cv2.projectPoints((points - c) @ r, np.zeros(3), np.zeros(3), k, d)[0][:, 0]
            + self.offset[role]
        )

    def locate(self, views, start, target=False, tilted=None):
        images = quorum({k: v for k, v in preprocess(views, edges).items() if np.ptp(v) > 0})

        def residual(x):
            if tilted is None:
                obj = (GOLD if target else WHITE) + np.r_[x[:2], 248]
            else:
                obj = (
                    WHITE @ (Rotation.from_rotvec(np.radians(x[3:])).as_matrix() @ tilted).T + x[:3]
                )
            return np.concatenate(
                [dist(im, boundary(self.project(role, obj))) for role, im in images.items()]
            )

        r = fit(residual, start, scale=2)
        med = np.median(r.fun.reshape(len(images), -1), axis=1)
        print(
            "target" if target else "source",
            r.x.round(3),
            "edge residual px",
            med.round(2),
            flush=True,
        )
        quorum(np.flatnonzero(med < 2.5))
        return r.x, med

    def desk(self, views, guess):
        src, r = self.locate(views, guess)
        dst, s = self.locate(views, self.target, True)
        if (
            np.median(r) > 1.8
            or np.median(s) > 1.6
            or np.linalg.norm(dst - self.target) > 3
            or np.linalg.norm(src - guess) > 18
        ):
            raise ValueError("Unconfirmed desk poses")
        return src, dst

    def gap(self, v, tcp, initial=100, offset=(5, -4, -37)):
        jaws = []
        for sign in [-1, 1]:
            w = finray_mesh(STL, sign)[0] * 1000
            jaws.append((sign, w[ConvexHull(w).vertices] + [0, sign * 7, -65]))
        a = np.arange(32) * np.pi / 16
        dirs = np.array([np.cos(a), np.sin(a)])
        obs = []
        for role in ds.ROLES:
            if role not in v:
                continue
            rgb = v[role]
            r, g, b = cv2.split(rgb.astype(np.float32))
            mask = ((b > 65) & (b > 2.1 * r) & (b > 1.29 * g)).astype(np.uint8)
            if role == "agent" and tcp.position[1] > 0:
                # Backlit oblique view, include the shadowed side of each fin.
                mask = ((b > 50) & (b > 1.85 * r) & (b > 1.16 * g)).astype(np.uint8)
            cons, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pts = [
                e[:, 0]
                for e in cons
                if cv2.contourArea(e) > 320
                and (e[:, 0, 0].mean() > 260 if tcp.position[1] > 0 else e[:, 0, 0].mean() < 385)
                and e[:, 0, 0].min() > 1
                and e[:, 0, 1].min() > 1
            ]
            for point in pts:
                pred = [
                    self.project(
                        role,
                        tcp.position * 1000
                        + offset
                        + (np.add(w, [0, sign * initial / 2, 0])) @ tcp.rotation.T,
                    ).mean(0)
                    for sign, w in jaws
                ]
                err = np.linalg.norm(pred - point.mean(0), axis=1)
                if err.min() < 37:
                    obs.append((role, err.argmin(), (point @ dirs).max(0)))

        def residual(x):
            r = Rotation.from_rotvec(np.radians(x[4:])).as_matrix() @ tcp.rotation
            objs = [
                (np.add(w, [0, sign * x[3] / 2, 0])) @ r.T + tcp.position * 1000 + x[:3]
                for sign, w in jaws
            ]
            return np.array(
                [(self.project(role, objs[j]) @ dirs).max(0) - p for role, j, p in obs]
            ).ravel()

        r = least_squares(residual, [*offset, initial, 0, 0, 0], loss="soft_l1", f_scale=1.7)

        med = np.median(abs(r.fun).reshape(-1, 32), axis=1)
        valid = [obs[j][:2] for j in np.flatnonzero(med < 5)]
        print(
            "Jaw offset and inner width mm", r.x[:4].round(2), "contour residuals px", med.round(2)
        )
        if (
            not r.success
            or min(sum(k == sign for _, k in valid) for sign in (0, 1)) < 2
            or not 80 < r.x[3] < 115
        ):
            raise ValueError("Open jaw measurement inconclusive")
        return float(r.x[3])


def held(opening, baseline):
    """Loss seen on the live take was a 0.023 reduction at constant command."""
    return (
        np.isfinite(opening)
        and np.isfinite(baseline)
        and baseline - 0.012 <= opening <= baseline + 0.045
    )


def wrist_cup(rgb):
    # A bright background can occupy the lower ROI after losing the cup.
    # Require the upper part of the vessel as well as its centre.
    if rgb.shape != (480, 640, 3):
        return False

    def white(a):
        return ((a.min(2) > 105) & (np.ptp(a, axis=2) < 45)).mean()

    return white(rgb[245:420, 282:417]) > 0.90 and white(rgb[180:360, 260:415]) > 0.63


def left_wrist_rim(rgb, *, red_balls=False):
    """Verify the circular lip in the left D405 view, including the shadowed pour."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        return False
    # In the fixed wrist frame the upper half of the rim stays near (373,355)
    # with radius ~150 px. Look for its outward edge along 90 rays. The
    # interior can fall below the old brightness threshold during forearm roll.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    angles = np.linspace(1.06 * np.pi, 1.94 * np.pi, 90)[:, None]
    radii = np.arange(124, 186)
    u = np.rint(373 + np.cos(angles) * radii).astype(int)
    v = np.rint(355 + np.sin(angles) * radii).astype(int)
    rays = gray[v, u].astype(np.int16)
    edge = (rays[:, :-7] > 115) & (rays[:, :-7] - rays[:, 7:] > 26)
    detected = np.where(edge, radii[:-7], 0).max(axis=1)
    if np.mean(detected > 0) < 0.85:
        return False
    agreement = np.abs(detected[:, None] - np.arange(133, 171, 3)) < 17
    interior = rgb[245:412, 285:415]
    white = (interior.min(2) > 72) & (np.ptp(interior, axis=2) < 69)
    if red_balls:
        # Red balls can occlude the cavity but must never substitute for the rim.
        r, g, b = cv2.split(interior.astype(np.int16))
        red = (r > 60) & (r > g * 1.6) & (r > b * 1.25) & (r - g > 35)
        if white.mean() < 0.20:
            return False
        white |= red
    return bool(agreement.mean(0).max() >= 0.65 and white.mean() > 0.90)
