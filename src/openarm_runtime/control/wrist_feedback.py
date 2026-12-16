"""Fixed-height wrist feedback monitor. Never opens a motor connection."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def fit_hover_map(samples):
    """Fit local base XY mm -> image error px from measured, synchronized hover samples."""
    data = np.asarray(samples, dtype=float)
    if data.ndim != 2 or data.shape[1] != 4 or len(data) < 6 or not np.isfinite(data).all():
        raise ValueError("Expected six or more finite x_mm,y_mm,u_px,v_px rows")
    xy, pixels = data[:, :2], data[:, 2:]
    design = np.c_[xy - xy.mean(axis=0), np.ones(len(data))]
    if np.linalg.cond(design) > 20:
        raise ValueError("Need independent X and Y motion at fixed height")
    coeff = np.linalg.lstsq(design, pixels, rcond=None)[0]
    if np.linalg.cond(coeff[:2]) > 10:
        raise ValueError("Unobservable image direction")
    inverse = np.linalg.inv(coeff[:2])
    # Leave-one-out residuals expose single bad correspondences and leverage points.
    leverage = np.sum(np.linalg.qr(design)[0] ** 2, axis=1)
    errors = (design @ coeff - pixels) @ inverse
    if np.any(1 - leverage < 1e-6) or np.max(np.linalg.norm(errors, axis=1) / (1 - leverage)) > 0.4:
        raise ValueError("Inconsistent hover calibration")
    return inverse


def _features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    red, green, blue = cv2.split(rgb)
    tube = (red > 70) & (red > 1.6 * green) & (red > 1.4 * blue)
    # Only the neutral rim should drive registration, never the moving fingers.
    neutral = (np.ptp(rgb, axis=2) < 36) & (gray > 66)
    return tube.astype(np.uint8), neutral.astype(np.uint8)


class WristFeedback:
    """Track a taught relative image pose near hover, never extrapolate across occlusion."""

    def __init__(self, reference, rim_xywh, radius=14):
        self.shape = reference.shape
        tube, rim = _features(reference)
        self.box = tuple(rim_xywh)
        x, y, w, h = self.box
        self.radius = radius
        if min(x, y, rim.shape[0] - y - h, rim.shape[1] - x - w) < radius:
            raise ValueError("Rim search window clipped")
        self.template = rim[y : y + h, x : x + w]
        self.center = self._tube(tube)
        if self.center is None or not 0.05 < self.template.mean() < 0.8:
            raise ValueError("Reference needs a visible held red tube and hole rim")
        self.last_ns = -1

    def _tube(self, mask):
        x, y, w, h = self.box
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        hits = [
            centers[i]
            for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] > w * h
            and x - w / 2 < centers[i, 0] < x + 1.5 * w
            and y - 4 * h < centers[i, 1] < y
        ]
        return hits[0] if len(hits) == 1 else None

    def observe(self, rgb, stamp_ns, now_ns):
        if stamp_ns <= self.last_ns or not 0 <= now_ns - stamp_ns <= 100_000_000:
            return None
        self.last_ns = stamp_ns
        if rgb.shape != self.shape:
            return None
        tube, rim = _features(rgb)
        center = self._tube(tube)
        if center is None or np.linalg.norm(center - self.center) > 5:
            return None
        x, y, w, h = self.box
        r = self.radius
        crop = rim[y - r : y + h + r, x - r : x + w + r]
        score = cv2.matchTemplate(crop, self.template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(score)
        if peak < 0.72 or min(u, v, 2 * r - u, 2 * r - v) == 0:
            return None

        # Quadratic refinement about the correlation maximum.
        def refine(row):
            a, b, c = map(float, row)
            return 0.5 * (a - c) / (a - 2 * b + c) if 2 * b > a + c else 0.0

        shift = (
            np.array([u + refine(score[v, u - 1 : u + 2]), v + refine(score[v - 1 : v + 2, u])]) - r
        )
        return shift - (center - self.center)

    def step(self, rgb, stamp_ns, now_ns):
        error = self.observe(rgb, stamp_ns, now_ns)
        if error is None:
            return None
        length = np.linalg.norm(error)
        if length < 0.5:
            return np.zeros(2)
        return -error * min(0.45, 3.0 / length)


def main():
    from ..camera_ipc import RawCameraBridgeClient
    from ..collection.configuration import load_collection_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--rim", type=int, nargs=4, required=True)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument(
        "--hover-map", type=Path, help="CSV: measured x_mm,y_mm,u_px,v_px at reference hover"
    )
    args = parser.parse_args()
    ref = cv2.imread(str(args.reference))
    if ref is None:
        parser.error("Cannot open reference")
    loop = WristFeedback(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), args.rim)
    mapping = fit_hover_map(np.loadtxt(args.hover_map, delimiter=",")) if args.hover_map else None
    cfg = load_collection_config(Path("configs/collection/real2sim_5cam.toml"))
    accepted = 0
    with RawCameraBridgeClient(cfg.system) as camera:
        for _ in range(args.frames):
            frame = camera.capture(timeout_s=0.5)["wrist_right"]
            stamp = frame.metadata.monotonic_ns
            step = loop.step(frame.image, stamp, time.monotonic_ns())
            if step is not None:
                print(
                    stamp,
                    "image step px",
                    step,
                    "XY mm",
                    step @ mapping if mapping is not None else "uncalibrated",
                    flush=True,
                )
                accepted += 1
    print(f"Valid observations: {accepted}/{args.frames}; no motion sent")


if __name__ == "__main__":
    main()
