"""Offline factory. All trajectories stored at camera cadence, angles in radians."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .openarm_model import OpenArmKinematics

DEFAULT_ROOT = Path("outputs/all3_autofactory_sim")
KIN = OpenArmKinematics()


def vector(left, gl, right, gr):
    return np.r_[left, gl, right, gr]


def task2(args):
    from . import reciprocal as r

    diameter = args.bead_mm or 11
    seed = 26 if args.seed is None else args.seed
    t = r.station(diameter, 0.85)
    d = t.data
    beads = [d.body(f"bead{i}").id for i in range(r.LOADS[diameter])]
    survivors = np.ones(len(beads), dtype=bool)
    for w, y in r.layouts(seed, args.goal):
        frames, commands, labels, rows = [], [], [], []
        for side, src, dst, dest in [
            ("left", r.WHITE, r.YELLOW, w),
            ("right", r.YELLOW, r.WHITE, y),
        ]:
            motion = r.plan(side, d.body(src).xpos[:2] * 1000, d.body(dst).xpos[:2] * 1000, dest)
            trace = []
            row = dict(diameter_mm=diameter, **r.pour(t, motion, dest, beads, survivors, trace))
            if not r.qualified(row):
                raise ValueError(f"Reciprocal verification failed {row}")
            rows.append(row)
            for i, (q, s) in enumerate(zip(trace[0][1], motion.samples, strict=True)):
                labels.append(side + " " + next(k for k, end in motion.ends.items() if i <= end))
                frames.append(q)
                # The inactive arm stays at its station opening.
                commands.append(
                    vector(
                        s.q_left,
                        s.gripper_left if side == "left" else 1.0,
                        s.q_right,
                        s.gripper_right if side == "right" else 1.0,
                    )
                )
        yield (
            frames[::5],
            commands[::5],
            labels[::5],
            {"seed": seed, "diameter": diameter, "forward": rows[0], "reverse": rows[1]},
        )


def task3(args):
    from . import hang_factory as h

    seed = h.SEED if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    poses = h.parked(args.scan) if args.scan else h.HANG
    from .peg_selector import Selector, Stop

    selector = Selector()
    stress = h.Stress(20, 3, -3, 4, 90, 0.85, 60, 3)
    for i in range(args.goal):
        # Only synthetic starts can be resampled. A measured scene stays fixed.
        for attempt in range(16):
            if attempt and not args.scan and not i:
                poses = {name: h.sample(rng, pose) for name, pose in h.HANG.items()}
            src = poses["amber"]
            delta = rng.uniform(-0.018, 0.018, 2)
            dest = h.Pose(*(src.xyz[:2] + delta), yaw=src.yaw + np.radians(rng.uniform(-7, 7)))
            if np.linalg.norm(delta) < 0.012:
                continue
            try:
                choice, plant = selector.select(poses, dest, stress, seed + i, replay=True)
                break
            except Stop:
                continue
        else:
            raise Stop("No verified reset from this scene")
        if not all(plant.stats[k] for k in ("hang", "unhang", "reset")) or plant.stats["reason"]:
            raise ValueError(f"Hang verification failed {plant.stats}")
        labels, frames = zip(*plant.frames, strict=True)
        commands = [
            vector(KIN.ready_rad["left"], KIN.ready_gripper_open_frac, row[:7], row[7])
            if choice.side == "right"
            else vector(row[:7], row[7], KIN.ready_rad["right"], KIN.ready_gripper_open_frac)
            for row in plant.frame_commands
        ]
        yield (
            frames,
            commands,
            labels,
            dict(seed=seed + i, target=asdict(dest), **asdict(choice), **plant.stats),
        )
        plant.frames.clear()
        plant.frame_commands.clear()
        poses = {
            name: h.Pose(*body.xpos[:2], yaw=np.arctan2(body.xmat[3], body.xmat[0]))
            for name, body in [("amber", plant.mug), ("tree", plant.tree)]
        }


def encode(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def simulate(args):
    task = args.task
    root = args.root or DEFAULT_ROOT
    args.goal = args.goal or 1
    folder = root / "traces" / task
    folder.mkdir(parents=True, exist_ok=True)
    output = root / "datasets" / task
    if output.exists():
        raise FileExistsError(output)
    if task == "task1":
        from .tube_factory import task1

        generator = task1(args, folder)
    else:
        generator = {"task2": task2, "task3": task3}[task](args)
    paths = []
    for i, (frames, commands, labels, metrics) in enumerate(generator):
        if not len(frames) == len(commands) == len(labels) or np.shape(commands) != (
            len(frames),
            16,
        ):
            raise ValueError("Invalid simulation trace")
        path = folder / f"{i:04}.npz"
        np.savez_compressed(
            path,
            qpos=frames,
            commands=commands,
            labels=labels,
            metrics=json.dumps(metrics, default=encode, allow_nan=False),
        )
        paths.append(path)
        print(task, i, len(frames), "frames verified", file=sys.stderr, flush=True)
    if len(paths) != args.goal:
        raise ValueError("Incomplete campaign")
    from .factory_dataset import export

    total = export(paths, output, task)
    return {
        "ok": True,
        "offline": True,
        "action": "simulate",
        "task": task,
        "episodes": len(paths),
        "frames": total,
        "dataset": str(output),
    }


def agent_simulate(arguments):
    """Dry-run registry entry. Clients cannot supply paths or live operations."""
    from argparse import Namespace
    from uuid import uuid4

    task = arguments["task"]
    goal = arguments["goal"]
    if type(goal) is not int or goal < 1 or task not in ("task1", "task2", "task3"):
        raise ValueError("Expected task and positive episode count")
    if (task == "task2") != arguments.get("reciprocal", False):
        raise ValueError("Use reciprocal only for Task 2")
    if "tube" in arguments and (
        task != "task1" or arguments["tube"] not in ("red", "yellow", "both")
    ):
        raise ValueError("Invalid tube selection")
    return simulate(
        Namespace(
            task=task,
            goal=goal,
            root=DEFAULT_ROOT / "agent" / uuid4().hex,
            seed=arguments.get("seed"),
            scan=None,
            tube=arguments.get("tube"),
            bead_mm=None,
        )
    )
