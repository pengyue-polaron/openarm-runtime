"""Live DFOPTIX preview and pose selection. Imported only on camera demand."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from numpy.linalg import inv, norm

from . import rig_recovery as rig

ORDER = rig.ROLES[::-1]
CENTER = np.array([0.09, 0.0675, 0, 1])
QUAD = np.array([[0.0, 0, 0], [0.18, 0, 0], [0.18, 0.135, 0], [0, 0.135, 0]])
GREEN = (67, 255, 94)


@dataclass
class Pose:
    matrix: np.ndarray
    views: set[str]

    @property
    def center(self):
        return (self.matrix @ CENTER)[:3]

    def distinct(self, other):
        delta = self.matrix[:3, :3].T @ other.matrix[:3, :3]
        angle = np.degrees(np.arccos(np.clip((delta.trace() - 1) / 2, -1, 1)))
        return angle >= 6 - 1e-8 or norm(self.center - other.center) >= 0.035 - 1e-9


def coverage(poses):
    counts = Counter(k for p in poses for k in p.views)
    distance = max((norm(a.center - b.center) for a, b in combinations(poses, 2)), default=0)
    # Use the first board's axes, so translation and in-plane spin cannot fill tilt coverage.
    spans = np.zeros(2)
    if poses:
        normals = np.array([p.matrix[:3, 2] for p in poses]) @ poses[0].matrix[:3, :3]
        spans = np.ptp(np.degrees(np.arctan2(normals[:, :2], normals[:, 2:])), axis=0)
    varied = bool(min(spans) >= 15 - 1e-8)
    return {
        "tilt_deg": spans.tolist(),
        "tilt_span_deg": float(max(spans)),
        "translation_span_mm": float(distance * 1000),
        "angles_ready": varied,
        "ready": len(poses) >= 5 and varied and all(counts[k] >= 3 for k in ORDER),
        "counts": {k: counts[k] for k in ORDER},
    }


class Selector:
    def __init__(self):
        self.previous = {}
        self.since = None
        self.origin = {}

    def consider(self, now, pose, centers, poses):
        previous, self.previous = self.previous, centers
        if pose is None:
            self.since = None
            return False, "保持清晰 · 至少 3 路可见"

        def still(base):
            common = centers.keys() & base.keys()
            return len(common) >= 3 and all(norm(centers[k] - base[k]) < 6 for k in common)

        if self.since is None or not still(previous) or not still(self.origin):
            self.since, self.origin = now, centers
            return False, "保持静止 0.3 s"
        if not all(pose.distinct(p) for p in poses):
            return False, "换个倾角 ≥ 6° 或平移 ≥ 35 mm"
        if len(centers) < 5 and now - self.since < 2:
            return False, f"等待 5 路 · 保持静止 {2 - now + self.since:.1f} s"
        return True, "姿态已更新"


def live(images, pool):
    gray = {k: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for k, im in images.items()}
    # The middle trio usually supplies the best ID seed. Retry all views for partial poses.
    seeds = {}
    for keys, scale in ((ORDER[1:4], 3), (ORDER, None), (ORDER, 4), (ORDER, 2)):
        if scale is None:
            results = pool.map(lambda k: rig.perimeter_seed(k, gray[k], live=True), keys)
        else:
            results = pool.map(lambda k, s=scale: rig.decode(k, gray[k], s), keys)
        seeds = {k: o for k, o in zip(keys, results, strict=True) if o}
        if seeds:
            break
    board = None
    if seeds:
        best = max(seeds, key=lambda k: len(seeds[k][1][0]))
        board = rig.BASE[best] @ seeds[best][0]

    def render(k):
        im = images[k].copy()
        g = gray[k]
        obs = seeds[k][1] if k in seeds else None
        if board is not None and (obs is None or len(obs[0]) < 12):
            obs = rig.rectify(k, g, inv(rig.BASE[k]) @ board, live=True) or obs
        row = {"corners": 0, "rms_px": None, "quality": "none"}
        center = None
        if obs:
            T, e = rig.pnp(k, obs)
            uv = obs[1].round().astype(np.int32)
            inside = uv[((uv >= 0) & (uv < [640, 480])).all(axis=1)]
            # Measure sharpness on the printed intersections, never on the background.
            lap = cv2.Laplacian(g, cv2.CV_32F)
            sharp = len(inside) >= 10 and lap[inside[:, 1], inside[:, 0]].std() >= 15
            ok = sharp and e < 1.0
            row = {"corners": len(uv), "rms_px": e, "quality": "ok" if ok else "weak"}
            quad = rig.project(k, T, QUAD).round().astype(np.int32)
            color = GREEN if ok else (30, 186, 251)
            cv2.polylines(im, [quad], True, color, 2, cv2.LINE_AA)
            for pt in inside:
                cv2.circle(im, pt, 2, color, -1, cv2.LINE_AA)
            if ok:
                center = rig.project(k, T, CENTER[None, :3])[0]
        strip, markers = rig.detect_column_anchor(g)
        row["column_strip"] = strip
        row["column_ids"] = list(markers)
        for quad in markers.values():
            cv2.polylines(
                im, [np.rint(quad * 16).astype(np.int32)], True, (255, 214, 71), 1, cv2.LINE_AA, 4
            )
        label = f"{k}   {row['corners']} pts"
        cv2.rectangle(im, (8, 8), (209, 38), (22, 25, 28), -1)
        cv2.putText(
            im,
            label,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            GREEN if center is not None else (200, 205, 214),
            1,
            cv2.LINE_AA,
        )
        jpeg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        return row, jpeg, center, obs

    rows, frames, centers, good = {}, {}, {}, {}
    for k, (row, jpeg, center, obs) in zip(ORDER, pool.map(render, ORDER), strict=True):
        rows[k], frames[k] = row, jpeg
        if center is not None:
            centers[k], good[k] = center, obs
    pose = None
    if len(good) >= 3:
        try:
            T, residual = rig.fit_board(rig.BASE, good)
            if rig.rms(np.vstack(list(residual.values()))) < 3:
                pose = Pose(T, set(good))
        except (ValueError, cv2.error):
            pass
    return rows, frames, centers, pose


def solve(session: Path, root: Path, progress):
    folders = sorted(session.glob("pose_*"))
    for i, folder in enumerate(folders, 1):
        progress(f"全分辨率精修 {i} / {len(folders)}")
        images = {k: cv2.imread(str(folder / f"{k}.png")) for k in ORDER}
        obs = rig.detect(images, rig.BASE)
        rig.save_corners(folder, images, obs, json.loads((folder / "timestamps.json").read_text()))
    progress("联合优化 · 逐姿态留一验证")
    target = root / "rig_internal.json"
    cams, joint, folds, poses = rig.solve_rig(session, session / "rig_internal.json")
    errors = {k: [] for k in ORDER}
    best = max(poses, key=lambda n: (len(poses[n]), sum(len(o[0]) for o in poses[n].values())))
    for name, obs in poses.items():
        B, res = rig.fit_board(cams, obs)
        for k, v in res.items():
            errors[k].append(v)
        if name == best:
            images = {k: cv2.imread(str(session / name / f"{k}.png")) for k in ORDER}
            rig.overlay(session / "solve.png", images, obs, {k: inv(cams[k]) @ B for k in ORDER})
    # Preserve a previously calibrated rig if the operator only captured a bootstrap.
    bootstrap = len(poses) == 1
    if bootstrap and target.exists():
        target = root / "rig_bootstrap.json"
    (session / "rig_internal.json").replace(target)
    (session / "solve.png").replace(root / "solve.png")
    return {
        "rms_px": joint,
        "poses": len(poses),
        "bootstrap": bootstrap,
        "file": target.name,
        "leave_one_out_px": {n: f["rms_px"] for n, f in folds.items()},
        "per_view_px": {k: rig.rms(np.vstack(v)) for k, v in errors.items()},
        "overlay": "/api/calibration/artifact/solve.png",
    }
