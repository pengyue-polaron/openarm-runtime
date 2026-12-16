"""Archived RGB and command replay only. Counterfactuals assume rigid incremental response."""

import ast
import csv
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from task3_feedback import Tracker, desk_fit, pose
from task3_motion import OFFSET, PALM, dp, h, poses

from openarm_runtime.control import depth_scene as ds
from openarm_runtime.control.residual import Episode, Evidence, Grasp, Session, compose, inverse
from openarm_runtime.control.route_a_vision import FastTubeFitter


def images(folder, prefix, ext="jpg"):
    return {k: cv2.imread(str(folder / f"{prefix}_{k}.{ext}"))[:, :, ::-1].copy() for k in ds.ROLES}


def sample(raw, row):
    result = {}
    with (raw / "frames.bin").open("rb") as f:
        for role in ds.ROLES:
            start, n, *_ = row["images"]["observation.images." + role]
            f.seek(start)
            result[role] = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), 1)[:, :, ::-1].copy()
    return result


def fk(row, field):
    q = np.radians(row[field][8:15]) + dp.BIAS
    t = dp.KIN.forward_kinematics("right", q)
    return q, h.shift(t, 0.001 * (dp.BASE + t.rotation @ dp.TOOL))


def logged(log, key):
    m = re.search(key + r" five-view candidates .*?\[\([\d.]+, (\[.*?\]), (\[.*?\])\)", log)
    return pose(
        ast.literal_eval(m[1]),
        Rotation.from_euler("xyz", ast.literal_eval(m[2]), degrees=True).as_matrix(),
    )


def tube(root, letter):
    folder = root / "task1_hybrid2" / ("task1_hybrid2" + letter)
    req = json.loads(
        (folder / "check.log").read_text().split("Verified request ")[1].splitlines()[0]
    )
    hole = ds.hole_centers(ds.Pose(**req["scene"]["rack"]))[0] * 1000
    f = FastTubeFitter(
        json.loads((folder / "parked/role_factory_calibration.json").read_text()),
        hole,
        [images(folder / "red1", "pre", "png")],
    )
    obs = f.fit_moving(
        images(folder / "red1", "pick_carry", "png"), np.array([0.0, 0.0, 67.0, 0.0, 0.0, 25.0])
    )
    data = np.loadtxt(folder / "red1/alignment.csv", delimiter=",", skiprows=1)
    tilt = Rotation.from_rotvec([*obs.tilt, 0], degrees=True).as_matrix()
    g = h.PoseSE3(np.array([0.0, 0.0, 0.116]), np.eye(3))
    carry = h.PoseSE3(np.array([0.0, 0.0, 0.163]), np.eye(3))
    grasp = Grasp.measure(carry, h.PoseSE3(obs.bottom * 0.001, tilt))
    goal = h.PoseSE3(np.array([0.0, 0.0, 0.020]), np.eye(3))
    step = compose(grasp.target(goal), inverse(g))
    if obs.residual > 1.5 or np.linalg.norm(obs.tilt) > 15:
        step = compose(g, inverse(g))
    end = h.apply(step, data[0, 1:4] * 0.001) * 1000
    return {
        "task": "T1",
        "run": letter.upper(),
        "before_mm": np.linalg.norm(data[0, 1:3]),
        "predicted_mm": np.linalg.norm(end[:2]),
        "first_trim_mm": np.linalg.norm(data[1, 1:3]),
        "source": "pick_carry frozen"
        if obs.residual > 1.5 or np.linalg.norm(obs.tilt) > 15
        else "pick_carry",
        "fit_px": obs.residual,
    }


def mug(root, tr, session, i):
    series = root / "task3_smooth_series"
    smooth = i <= 3
    d = root / f"task3_live/task3_live_run{i}"
    if smooth:
        d = series / "from_desk"
        if i > 1:
            d /= f"session_{i}"
    log = (d / "session.log").read_text()
    chart = [
        np.fromstring(x, sep=" ")
        for x in re.findall(r"(?:prethread axial mm, radial mm, deg|alignment) \[([^\]]+)\]", log)
    ]
    hover = logged(log, "hover")
    scene = poses(root / "task3_live/task3_live_run10" if smooth else d)
    tree = scene["tree"]
    goal = h.aperture(h.PoseSE3(tree.xyz, tree.rotation), -0.042)
    axis = tree.rotation @ h.AXIS
    radial = np.eye(3) - np.outer(axis, axis)
    # The logs retain scalar alignment (including tree tracking), but only
    # rounded XYZ/RPY. Recover radial direction from the nominal scene.
    direction = radial @ (h.apply(hover, h.CENTER) - h.apply(goal, h.CENTER))
    before = chart[0][1] * direction / np.linalg.norm(direction)
    if i == 6:
        src = scene["teal"]
        early = h.PoseSE3(src.xyz + src.rotation @ OFFSET + h.Z * 0.025, src.rotation @ PALM)
        measured = logged(log, "lift")
        nominal = h.PoseSE3(h.apply(goal, OFFSET), goal.rotation @ PALM)
        new = Grasp.measure(early, measured).target(goal)
        source = "proof + nominal wrist"
        fit_px = None
    else:
        if smooth:
            bag = next(
                r["bag_id"]
                for r in csv.DictReader((series / "cycles.csv").open())
                if r["cycle"] == str(i) and r["hang"] == "True"
            )
            raw = series / "raw" / bag
        else:
            raw = next((d / "raw").iterdir())
        rows = list(map(json.loads, (raw / "samples.jsonl").read_text().splitlines()))
        start = next(j for j, r in enumerate(rows) if r["action"][-1] > -20)
        early_idx = next(
            j
            for j in range(start, len(rows))
            if fk(rows[j], "action")[1].position[2] > ds.DESK + 0.145
        )
        row = rows[early_idx]
        q, early = fk(row, "action")
        _, actual = fk(row, "state")
        seed = compose(actual, inverse(h.PoseSE3(OFFSET, PALM)))
        measured, _, med, _ = tr.measure(
            sample(raw, row), seed, [0, -10, [-10, -3, -5, -4, 12, 0]], label="carry"
        )
        fit_px = float(np.median(med))
        # First loaded hold by the tree. No hover RGB is used to compute the command.
        j = next(
            j
            for j in range(early_idx, len(rows) - 5)
            if fk(rows[j], "action")[1].position[1] > -0.05
            and np.max(np.ptp([r["action"][8:15] for r in rows[j : j + 5]], axis=0)) < 0.03
        )
        seed_q, nominal = fk(rows[j], "action")
        ep = Episode(session.arm("right", "mug"), 1)
        t = row["timing"]
        stamp = min(t["camera_ns"].values()) * 1e-9
        e = Evidence(stamp, row["t_ns"] * 1e-9, tr.inliers, tr.fit_error_mm, ambiguous=tr.ambiguous)
        # Freeze both levels if the exposure or fit is untrusted.
        if ep.observe(q, early, actual, measured, "carry", e):
            new = ep.target(goal, seed_q, "approach")
            source = f"frame {early_idx} + FK"
        else:
            new = nominal
            source = f"frame {early_idx} frozen"
    delta = compose(new, inverse(nominal))
    point = h.apply(hover, h.CENTER)
    after = before + radial @ (h.apply(delta, point) - point) * 1000
    return {
        "task": "T3",
        "run": f"S{i}" if smooth else str(i),
        "before_mm": chart[0][1],
        "predicted_mm": np.linalg.norm(after),
        "first_trim_mm": chart[1][1],
        "source": source,
        "fit_px": fit_px,
    }


def bench(root, tr):
    data = []
    for i in (6, 7, 8, 9, 10, 1, 2, 3):
        folder = root / f"task3_live/task3_live_run{i}"
        if i <= 3:
            folder = root / "task3_smooth_series/from_desk"
            if i > 1:
                folder /= f"session_{i}"
            frames = images(folder, f"{i}_desk")
            seed = [(292, -139), (300, -108), (287, -129)][i - 1]
        else:
            frames = images(folder, "start")
            seed = json.loads((folder / "scene.json").read_text())["mug_xy_mm_yaw_deg"]
        data.append((frames, seed))
    times = []
    for repeat in range(6):
        for frames, seed in data:
            t = perf_counter()
            tr.stand(frames)
            desk_fit(tr, frames, seed)
            if repeat:
                times.append((perf_counter() - t) * 1000)
    print("warm combined", len(times), np.percentile(times, [50, 95, 100]))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    tr = Tracker(root / "task3_live/task3_live_run4/retry2")
    ref = root / "task3_live/task3_live_run10"
    tree = poses(ref)["tree"]
    tr.tree = h.PoseSE3(tree.xyz, tree.rotation)
    tr.set_parked_reference(images(ref, "start"))
    session = Session()
    rows = [tube(root, k) for k in "bcdef"] + [
        mug(root, tr, session, i) for i in (6, 7, 8, 9, 10, 1, 2, 3)
    ]
    with (root / "r2s2r_upgrade/residual_replay.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    bench(root, tr)
