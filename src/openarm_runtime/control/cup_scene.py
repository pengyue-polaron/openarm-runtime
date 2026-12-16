"""One persistent bridge reader, shared 5-view silhouette fits and station health."""

import json
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.collection import diagnostics

from ..camera_ipc import RawCameraBridgeClient
from ..camera_service import CameraServiceController
from .cup_layouts import INITIAL_WHITE, INITIAL_YELLOW
from .cup_vision import GOLD, WHITE, Cups, boundary, dist, edges, fit
from .depth_scene import ROLES as ROLES
from .multiview import preprocess, quorum


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def can_status(*, can3_rx_limit=0):
    result = {}
    for iface in ("can2", "can3"):
        row = json.loads(
            subprocess.check_output(["ip", "-j", "-details", "-statistics", "link", "show", iface])
        )[0]
        link = row["linkinfo"]
        info = link["info_data"]
        require(
            row["operstate"] == "UP"
            and info["state"] == "ERROR-ACTIVE"
            and info["berr_counter"]["tx"] == 0
            and 0 <= info["berr_counter"]["rx"] <= (can3_rx_limit if iface == "can3" else 0),
            f"{iface} unhealthy",
        )
        result[iface] = {
            **link["info_xstats"],
            **{k: row["stats64"][k]["errors"] for k in ("rx", "tx")},
        }
        if can3_rx_limit and iface == "can3":
            result[iface]["berr_rx"] = info["berr_counter"]["rx"]
    return result


class Scene:
    def __init__(self, cfg, reference, *, allow_idle_can3_rx_one=False, cups=True):
        cv2.setNumThreads(1)
        self.cfg = cfg
        self.vision = (
            Cups(reference, np.array([346.65, 150.36]), np.array([391.0, -27.5])) if cups else None
        )
        self.svc = CameraServiceController(cfg.system)
        self.pid = self.svc.status().pid
        self.before = can_status(can3_rx_limit=int(allow_idle_can3_rx_one))
        self.can3_rx_limit = self.before["can3"].get("berr_rx", 0)
        self.bridge = RawCameraBridgeClient(cfg.system)
        self.epochs = None

    def __enter__(self):
        self.bridge.__enter__()
        return self

    def __exit__(self, *args):
        self.bridge.__exit__(*args)

    def health(self):
        status = self.svc.status()
        require(status.healthy and self.pid == status.pid, "Camera owner changed or unhealthy")
        current = can_status(can3_rx_limit=self.can3_rx_limit)
        if "berr_rx" in self.before["can3"]:
            self.can3_rx_limit = current["can3"].get("berr_rx", 0)
            self.before["can3"]["berr_rx"] = self.can3_rx_limit
            current["can3"]["berr_rx"] = self.can3_rx_limit
        require(current == self.before, "CAN counters changed")
        return {"camera_pid": self.pid, "can": self.before}

    def capture(self):
        frames = self.bridge.capture(timeout_s=self.cfg.max_sample_age_s)
        epochs = {k: f.metadata.stream_epoch for k, f in frames.items()}
        require(
            set(frames) == set(self.cfg.record_camera_roles) and len(frames) == 7, "Missing stream"
        )
        if self.epochs is None:
            self.epochs = epochs
        require(epochs == self.epochs, "Camera restarted")
        stamps = [f.metadata.monotonic_ns for f in frames.values()]
        now = time.monotonic_ns()
        require(
            now - max(stamps) >= 0
            and now - min(stamps) < self.cfg.max_sample_age_s * 1e9
            and max(stamps) - min(stamps) < self.cfg.max_robot_camera_skew_s * 1e9,
            "Stale/skewed frames",
        )
        return {k: f.image for k, f in frames.items()}

    def pose(self, images, mesh, guess, orientation=None, free=False):
        if orientation is None:
            orientation = np.eye(3)

        def residual(x):
            if free:
                rot = Rotation.from_rotvec(np.radians(x[3:])).as_matrix() @ orientation
                pts = mesh @ rot.T + x[:3]
            else:
                pts = mesh + np.r_[x, 248]
            return np.concatenate(
                [dist(im, boundary(self.vision.project(role, pts))) for role, im in images.items()]
            )

        images = quorum({k: v for k, v in images.items() if np.ptp(v) > 0})
        result = fit(residual, np.array(guess, dtype=float), scale=2)
        medians = np.median(result.fun.reshape(len(images), -1), axis=1)
        quorum(np.flatnonzero(medians < 2.5))
        return result.x, medians

    def resting(self, images, mesh, seed):
        xy, res = self.pose(images, mesh, seed)
        # Fit the axis independently of the desk constraint to reject a tilted cup.
        p, _ = self.pose(images, mesh, np.r_[xy, 248.0, 0.0, 0.0, 0.0], free=True)
        tilt = float(np.linalg.norm(p[3:5]))
        dz = float(p[2] - 248)
        confirmed = bool(
            np.median(res) < (1.8 if mesh is WHITE else 1.6)
            and np.linalg.norm(xy - seed) < 16
            and tilt < 6
            and abs(dz) < 6
        )
        return {
            "xy_mm": xy.tolist(),
            "edge_px": res.tolist(),
            "tilt_deg": tilt,
            "desk_clearance_mm": dz,
            "upright": confirmed,
        }

    def observe_scene(self, white=INITIAL_WHITE, yellow=INITIAL_YELLOW, save=None):
        start = time.monotonic()
        health = self.health()
        frames = self.capture()
        images = preprocess(frames, edges)
        result = {
            "white": self.resting(images, WHITE, white),
            "yellow": self.resting(images, GOLD, yellow),
            "hardware": health,
            "desk_z_mm": 248,
            "views": list(images),
        }
        result["latency_ms"] = (time.monotonic() - start) * 1000
        if save:
            save.mkdir(parents=True, exist_ok=True)
            for role, rgb in frames.items():
                diagnostics.image(str(save / f"{role}.png"), rgb[:, :, ::-1])
            (save / "scene.json").write_text(json.dumps(result, allow_nan=False))
        return result

    def peak(self, views, yellow):
        from . import dry_pour as dp
        from .cup_layouts import ARC

        target = np.multiply(yellow, [1, -1])
        x, y, z, az, angle, skew = ARC.point(target, ARC.angle)
        rotation = dp.MIRROR @ dp.rot(az + skew) @ dp.rot(-angle, "x") @ dp.rot(-skew) @ dp.MIRROR
        start = np.array([x, -y, z + 248]) - rotation[:, 2] * dp.HEIGHT
        images = preprocess(views, edges)
        p, err = self.pose(images, WHITE, np.r_[start, 0.0, 0.0, 0.0], rotation, True)
        if np.median(err) > 1:
            # The wrist can obscure one silhouette. Select by edge residual only,
            # independently of tilt or the episode acceptance window.
            for offset in ((0, 8, 0), (0, -8, 0), (6, 6, 4), (-6, 6, 4)):
                candidate, residual = self.pose(
                    images, WHITE, np.r_[start + offset, 0.0, 0.0, 0.0], rotation, True
                )
                if np.median(residual) < np.median(err):
                    p, err = candidate, residual
        axis = Rotation.from_rotvec(np.radians(p[3:])).as_matrix() @ rotation[:, 2]
        tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
        gap = p[2] + 88 * axis[2] - 32 * np.linalg.norm(axis[:2]) - 338
        return {"tilt_deg": tilt, "clearance_mm": gap, "edge_px": err.tolist()}

    def return_peak(self, views, white):
        from . import dry_pour as dp

        arc = dp.ReturnArc()
        x, y, z, yaw, angle, skew = arc.point(white, arc.angle)
        rotation = dp.rot(yaw + skew) @ dp.rot(-angle, "x") @ dp.rot(-skew)
        start = np.array([x, y, z + 248]) - rotation[:, 2] * arc.height
        images = preprocess(views, edges)
        p, err = self.pose(images, GOLD, np.r_[start, 0.0, 0.0, 0.0], rotation, True)
        axis = Rotation.from_rotvec(np.radians(p[3:])).as_matrix() @ rotation[:, 2]
        tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
        gap = p[2] + 90 * axis[2] - 37 * np.linalg.norm(axis[:2]) - (248 + 88)
        return {"tilt_deg": tilt, "clearance_mm": gap, "edge_px": err.tolist()}

    def lift(self, views, xy, side, *, rise=25):
        left = side == "left"
        images = preprocess(views, edges)
        p, err = self.pose(
            images,
            WHITE if left else GOLD,
            np.r_[xy, 248 + (28 if left else rise), 0.0, 0.0, 0.0],
            free=True,
        )
        if not left and rise == 25:
            # The upper edge of the flare can mimic the base, biasing a fit
            # initialized at the commanded height by almost 20 mm. Also fit
            # from the desk. Reject competing heights of comparable quality.
            low, low_err = self.pose(images, GOLD, np.r_[xy, 248.0, 0.0, 0.0, 0.0], free=True)
            if np.median(low_err) < np.median(err):
                p, err, low, low_err = low, low_err, p, err
            if abs(low[2] - p[2]) > 5 and np.median(low_err) <= np.median(err) + 0.2:
                raise ValueError(
                    f"Ambiguous yellow lift heights {p[2] - 248:.1f}/{low[2] - 248:.1f} mm"
                )
        return {
            "rotation": Rotation.from_rotvec(np.radians(p[3:])).as_matrix().tolist(),
            "rise_mm": p[2] - 248,
            "tilt_deg": np.linalg.norm(p[3:5]),
            "edge_px": err.tolist(),
            "xy_mm": p[:2].tolist(),
        }
