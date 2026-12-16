"""Task 3 autofactory operations. These always run inside a private offline twin."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .depth_scene import Pose
from .hang import cycle, validate
from .hang_sim import Stress, baseline
from .hang_vision import AXIS, TIP, parked
from .tabletop_runner import HANG

OUTPUT = Path("outputs/task3_hang_sim")
SEED = 20261217


def sample(rng, origin):
    x, y = rng.uniform(-0.018, 0.018, 2)
    return Pose(origin.x + x, origin.y + y, yaw=np.radians(rng.uniform(-7, 7)))


def destination(rng, poses):
    for _ in range(100):
        goal = sample(rng, HANG["amber"])
        src = poses["amber"]
        if np.linalg.norm(goal.xyz - src.xyz) > 0.012 and abs(goal.yaw - src.yaw) > 0.035:
            validate(goal, poses["tree"])
            return goal
    raise ValueError("no distinct reset")


def case(group, i):
    rng = np.random.default_rng(SEED + i)
    poses = {name: sample(rng, pose) for name, pose in HANG.items()}
    dest = destination(rng, poses)
    sign = (-1) ** i
    stress = Stress(
        15 + i % 6,
        3 * sign,
        3 * (-1) ** (i // 2),
        3 + i % 4,
        30 * i,
        0.85,
        (6 + i % 4) * 1000 / 150,
    )
    fault = None
    if group in ("stock", "fixed"):
        poses = HANG
    if group == "sweep":
        stress = replace(
            stress,
            droop_mm=15 + i % 8,
            tilt_deg=2 + i % 5,
            mu=round(0.75 + 0.05 * (i % 6), 2),
            slip_deg=sign * (2 + (3 * i) % 5),
        )
    if group == "edge":
        stress = replace(stress, droop_mm=25, tilt_deg=6, mu=(0.7, 1.1)[i], slip_deg=sign * 6)
    if group == "fault":
        fault = ("outlier", "stale", "bias")[i]
    return poses, dest, stress, fault


def simulate(group, i, legacy=False, *, replay=False):
    poses, dest, stress, fault = case(group, i)
    if legacy:
        return baseline(poses, stress, replay=replay, stock=group == "stock")
    return cycle(poses, dest, stress, SEED + i, fault, replay=replay)


def row(spec):
    group, i, legacy = spec
    poses, dest, stress, fault = case(group, i)
    p = simulate(group, i, legacy)
    result = {
        "group": group,
        "id": i,
        "controller": "flow" if legacy else "aligned",
        "fault": fault,
        "seed": SEED + i,
    }
    for name, pose in {**poses, "target": dest}.items():
        if name == "target" and legacy:
            continue
        for k, v in zip(
            ("x_mm", "y_mm", "yaw_deg"),
            [pose.x * 1000, pose.y * 1000, np.degrees(pose.yaw)],
            strict=True,
        ):
            result[name + "_" + k] = v
    return {**result, **asdict(stress), **p.stats}


def benchmark(root, jobs):
    specs = [("fixed", i, True) for i in range(12)]
    specs.extend(("paired", i, legacy) for i in range(12) for legacy in (True, False))
    specs.extend(
        (group, i, False)
        for group, count in [("sweep", 16), ("edge", 2), ("fault", 3)]
        for i in range(count)
    )
    specs.extend(("stock", i, True) for i in range(12))
    with ProcessPoolExecutor(jobs) as pool:
        rows = []
        for r in pool.map(row, specs):
            print(r["group"], r["id"], r["controller"], r["reason"] or "pass", flush=True)
            rows.append(r)
    root.mkdir(exist_ok=True, parents=True)
    with (root / "sim_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def preview(index=0):
    if type(index) is not int or not 0 <= index < 16:
        raise ValueError("unknown simulation case")
    return {"ok": True, "offline": True, "trial": row(("sweep", index, False))}


def collect(root, poses, goal, seed=SEED):
    """One physical world, re-observed after every successful desk reset."""
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    p = None
    stress = Stress(20, 3, -3, 4, 90, 0.85, 60, 3)
    with (root / "manifest.jsonl").open("x") as log:
        for i in range(goal):
            dest = destination(rng, poses)
            p = cycle(poses, dest, stress, seed + i, plant=p)
            take = None
            if p.stats["hang"]:
                take = f"hang_{i:04}.npz"
                q, g, state = zip(*p.take, strict=True)
                with (root / take).open("xb") as file:
                    np.savez_compressed(file, q_right=q, gripper_right=g, qpos=state, hz=150)
            result = dict(
                i=i,
                hang_take=take,
                source=asdict(poses["amber"]),
                tree=asdict(poses["tree"]),
                target=asdict(dest),
                stress=asdict(stress),
                **p.stats,
            )
            print(json.dumps(result), file=log, flush=True)
            print(json.dumps(result), flush=True)
            if not p.stats["reset"]:
                raise ValueError("stopped: " + p.stats["reason"])
            poses = {
                name: Pose(*body.xpos[:2], yaw=np.arctan2(body.xmat[3], body.xmat[0]))
                for name, body in [("amber", p.mug), ("tree", p.tree)]
            }


def offline(args):
    root = args.root or OUTPUT
    if args.action == "simulate" and args.scan is None and args.goal is None:
        return benchmark(root, args.jobs)
    poses = parked(args.scan) if args.scan is not None else HANG
    tree = poses["tree"]
    validate(poses["amber"], tree)
    print(
        json.dumps(
            {
                "amber": asdict(poses["amber"]),
                "tree": asdict(tree),
                "tip_m": (tree.xyz + tree.rotation @ TIP).tolist(),
                "axis_in": (tree.rotation @ AXIS).tolist(),
            }
        )
    )
    if args.action == "simulate":
        collect(root, poses, args.goal or 1)
