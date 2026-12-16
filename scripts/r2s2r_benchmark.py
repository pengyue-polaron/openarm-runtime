"""Reproducible offline worlds and dynamic verification. No controller clients."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from openarm_runtime.control.depth_scene import Pose
from openarm_runtime.control.hang_sim import Stress
from openarm_runtime.control.peg_selector import Selector, Stop


def case(i):
    rng = np.random.default_rng(800 + i)
    sign = (-1) ** (i // 6)
    yaw = [0, 45, 90, 135, 180, 270][i % 6]
    if i >= 24:
        sign = (-1) ** i
        yaw = (0, 180, 90, 90)[i % 4] + rng.uniform(-15, 15)
    tree = Pose(rng.uniform(0.385, 0.43), sign * rng.uniform(-0.085, -0.035), yaw=np.deg2rad(yaw))
    src = Pose(
        rng.uniform(0.282, 0.33),
        sign * rng.uniform(-0.27, -0.20),
        yaw=np.deg2rad(rng.uniform(-12, 12)),
    )
    if i >= 24:
        src = Pose(
            rng.uniform(0.3, 0.349),
            sign * rng.uniform(-0.267, -0.21),
            yaw=np.deg2rad(rng.uniform(-16, 9) * sign),
        )
    dest = Pose(0.305, -0.236 * sign, yaw=np.radians(sign * 3))
    return (
        {"amber": src, "tree": tree},
        dest,
        Stress(
            15 + i % 8,
            2,
            -2,
            2,
            40,
            0.85,
            45,
            ((-1) ** i * (3 + i % 10) if i < 24 else (-1) ** (i // 4) * (3 + i % 5)),
        ),
    )


def run(i):
    scene, dest, stress = case(i)
    row = dict(id=i, **asdict(stress))
    for name, pose in {**scene, "reset_target": dest}.items():
        for k, value in zip(
            ("x_mm", "y_mm", "yaw_deg"),
            (pose.x * 1000, pose.y * 1000, np.degrees(pose.yaw)),
            strict=True,
        ):
            row[name + "_" + k] = value
    try:
        candidate, p = Selector().select(scene, dest, stress, i)
        s = p.stats
        row.update(
            **asdict(candidate),
            hang=s["hang"],
            unhang=s["unhang"],
            reset=s["reset"],
            recovery=s["recovery"],
            min_forearm_mm=s["gap"] * 1000,
            margin_deg=np.degrees(s["margin"]),
            j7_deg=max(s[k] for k in ("left_deg", "right_deg", "cmd_deg", "servo_deg")),
            slip_measured_deg=s["slip_actual_deg"],
            reset_mm=s["reset_mm"],
            seconds=s["seconds"],
            forbidden=s["forbidden"],
            reason="",
        )
    except Stop as exc:
        row.update(reason=str(exc))
    print(i, row.get("side"), row.get("peg"), row["reason"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    rows = []
    if args.extend:
        with (args.folder / "peg_random_sim.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert all(int(row["id"]) == i for i, row in enumerate(rows))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows.extend(pool.map(run, range(len(rows), args.count)))
    with (args.folder / "peg_random_sim.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
