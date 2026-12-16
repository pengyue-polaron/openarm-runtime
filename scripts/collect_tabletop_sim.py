"""Single-target, depth-driven tabletop trials. Offline MuJoCo only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from openarm_runtime.control.depth_scene import DESK, Pose
from openarm_runtime.control.real2sim_runner import transfer_motion, verify
from openarm_runtime.control.tabletop_runner import rollout, tabletop_motion
from openarm_runtime.control.virtual_scan import LAYOUTS, build, estimate, scan, tubes, unproject


def layout(task, rng):
    props = {}
    for name, p in LAYOUTS[task].items():
        x, y, angle = rng.uniform(-1, 1, 3) * [0.025, 0.025, np.deg2rad(8)]
        props[name] = replace(p, x=p.x + x, y=p.y + y, yaw=p.yaw + angle)
    return props


def goal(scene):
    return Pose(*scene.holes[0, :2], DESK + 0.006)


def motion_for(task, seen):
    if task == "insert":
        return transfer_motion(seen["red"], goal(tubes(seen)), flow=True)
    return tabletop_motion(seen, "left" if task == "pour" else "right", flow=True)


def check(task, props, motion, observe=None):
    if task == "insert":
        scene = tubes(props)
        result = verify(scene, 0, goal(scene), flow=True, motion=motion, observe=observe)
        return {"error_mm": result.error_m * 1000, "lift_mm": result.lift_m * 1000}
    return rollout(
        props, "left" if task == "pour" else "right", motion=motion, observe=observe, flow=True
    )[2]


def trial(job):
    folder, task, index, seed, noise = job
    key = f"{task}_{index:03d}"
    rng = np.random.default_rng([seed, list(LAYOUTS).index(task), index])
    truth = layout(task, rng)
    views = scan(task, build(task, truth), rng, noise)
    record = {
        "task": task,
        "index": index,
        "seed": seed,
        "noise_mm": noise,
        "truth": {k: asdict(p) for k, p in truth.items()},
        "accepted": False,
    }
    trace = []

    def observe(twin, side, q, v, grip):
        d = twin.data
        measured = np.r_[
            d.qpos[twin._qpos_idx[side]], np.mean(d.qpos[twin._finger_qpos[side]]) / 0.044
        ]
        trace.append((d.time, measured, np.r_[q, grip], v, d.qpos.copy()))

    record["stage"] = "perception"
    try:
        cloud = unproject(views["depth_mm"], views["world_from_camera"], views["focal_px"])
        seen = estimate(task, cloud)
        record["seen"] = {k: asdict(p) for k, p in seen.items()}
        record["stage"] = "plan"
        motion = motion_for(task, seen)
        record["stage"] = "preflight"
        record["predicted"] = check(task, seen, motion)
        record["stage"] = "execution"
        record["actual"] = check(task, truth, motion, observe)
    except ValueError as exc:
        record["error"] = str(exc)
    else:
        clock, state, action, dq, qpos = map(np.asarray, zip(*trace, strict=True))
        if not np.isfinite(qpos).all() or not np.all(np.diff(clock) > 0):
            raise RuntimeError("invalid simulator trace")
        np.savez_compressed(
            folder / f"{key}.npz", time=clock, state=state, action=action, dq=dq, qpos=qpos, **views
        )
        record.update(accepted=True, stage="accepted", samples=len(trace))
    tmp = folder / f"{key}.tmp"
    tmp.write_text(json.dumps(record, allow_nan=False, default=float))
    tmp.replace(folder / f"{key}.json")
    return key, record["stage"], record.get("error", "")[:70]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--noise-mm", type=float, default=0.5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(args.count):
        for task in LAYOUTS:
            result = args.output / f"{task}_{i:03d}.json"
            if result.exists():
                row = json.loads(result.read_text())
                if (row["seed"], row["noise_mm"]) != (args.seed, args.noise_mm):
                    parser.error("choose a new output directory for a new protocol")
                continue
            jobs.append((args.output, task, i, args.seed, args.noise_mm))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(trial, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
