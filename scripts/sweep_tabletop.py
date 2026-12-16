"""Paired layout perturbations in MuJoCo. No hardware or sensor noise."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openarm_runtime.control.depth_scene import DESK, Pose
from openarm_runtime.control.real2sim_runner import verify
from openarm_runtime.control.tabletop_runner import HANG, POUR, insertion_scene, rollout


def shifted(pose, delta):
    x, y, angle = delta
    return replace(pose, x=pose.x + x / 1000, y=pose.y + y / 1000, yaw=pose.yaw + np.deg2rad(angle))


def evaluate(case):
    task = case["task"]
    options = {"refined": case.get("refined", False), "flow": case.get("flow", False)}
    src, dst = case["delta_mm_deg"]
    try:
        if task == "insert":
            scene = insertion_scene()
            red, *seated = scene.tubes
            scene = replace(scene, rack=shifted(scene.rack, dst))
            tubes = [replace(red, pose=shifted(red.pose, src))]
            for tube in seated:
                x, y = scene.holes[tube.hole - 1, :2]
                tubes.append(replace(tube, pose=replace(tube.pose, x=x, y=y)))
            scene = replace(scene, tubes=tuple(tubes))
            result = verify(scene, 0, Pose(*scene.holes[0, :2], DESK + 0.006), **options)
            stats = {"error_mm": result.error_m * 1000, "seconds": result.trajectory.duration_s}
        elif task == "pour":
            poses = {"source": shifted(POUR["source"], src), "target": shifted(POUR["target"], dst)}
            stats = rollout(poses, "left", **options)[-1]
        else:
            poses = {"amber": shifted(HANG["amber"], src), "tree": shifted(HANG["tree"], dst)}
            stats = rollout(poses, "right", **options)[-1]
    except ValueError as exc:
        return dict(case, ok=False, error=str(exc))
    return dict(case, ok=True, stats=stats)


def cases(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        # Keep the initial objects apart even at the largest perturbation.
        for task, layout, distance in [
            ("insert", (insertion_scene().tubes[0].pose, insertion_scene().rack), 120),
            ("pour", (POUR["source"], POUR["target"]), 85),
            ("hang", (HANG["amber"], HANG["tree"]), 145),
        ]:
            separation = (layout[0].xyz[:2] - layout[1].xyz[:2]) * 1000
            while True:
                noise = rng.uniform(-1, 1, (2, 3))
                if np.linalg.norm(separation + 50 * (noise[0, :2] - noise[1, :2])) >= distance:
                    break
            for mm, deg in [(15, 0), (15, 5), (50, 0), (50, 15)]:
                yield {
                    "task": task,
                    "id": i,
                    "mm": mm,
                    "deg": deg,
                    "delta_mm_deg": (noise * [mm, mm, deg]).tolist(),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument("--flow", action="store_true")
    args = parser.parse_args()
    totals, passed = Counter(), Counter()
    with args.output.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(
            evaluate,
            (
                dict(c, refined=args.refined or args.flow, flow=args.flow)
                for c in cases(args.seed, args.count)
            ),
        ):
            print(json.dumps(row, default=float, allow_nan=False), file=out, flush=True)
            key = row["task"], row["mm"], row["deg"]
            totals[key] += 1
            passed[key] += row["ok"]
    for key, n in totals.items():
        print(*key, passed[key], "/", n)


if __name__ == "__main__":
    main()
