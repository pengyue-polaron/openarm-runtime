"""Seeded Task 2 layouts. Candidate generation never grants motion permission."""

import json
from pathlib import Path

import numpy as np

from . import cup_transfer as transfer
from . import dry_pour as dp
from .layouts import Frame

REFERENCE = Path.home() / "scans/task2_pour_v4"
INITIAL_WHITE = (404.67, 100.69)
INITIAL_YELLOW = (386.88, -28.46)
SMOKE = (365.0, -55.0)
ARC = dp.BeadArc()


def register_left(root):
    params = np.array(json.loads((root / "left_fit.json").read_text()))
    if params.shape != (13,) or not np.isfinite(params).all():
        raise ValueError("Invalid left survey")
    dp.LEFT_BIAS[:] = np.radians(params[:7])
    dp.LEFT_BASE[:] = params[7:10]
    dp.LEFT_TOOL[:] = params[10:13]


def pour_plan(src, target, dest, insertion_mm=0.0):
    if not 0 <= insertion_mm <= 3 or not np.isfinite([src, target, dest]).all():
        raise ValueError("Invalid grasp")
    if min(np.linalg.norm(np.subtract(p, target)) for p in (src, dest)) < 135:
        raise ValueError("Cup spacing")
    pickup = np.add(src, insertion_mm * dp.rot(-10)[:2, 0])
    m = dp.plan(pickup, target, dest, side="left", bead_arc=ARC)
    transfer.check_joints(m.samples)
    return m


def pour_verify(m, src, target, dest):
    stats = dp.verify(m, src, target, dest, bead_arc=ARC, beads=True)
    if not (
        min(stats["drooped_min_sim"], stats["drooped_min_fk"]) >= 18
        and 18 <= stats["peak_gap"] <= 27
        and stats["jaw_rim_z"] >= 15
        and stats["caught"] == 24
        and stats["rim_contacts"] == stats["spilled"] == 0
    ):
        raise ValueError("Pour clearance or bead replay")
    return stats


def layouts(seed, count, *, measured=None):
    rng = np.random.default_rng(seed)
    w, y = np.asarray((INITIAL_WHITE, INITIAL_YELLOW) if measured is None else measured, float)
    for i in range(count):
        frame = Frame.cups(w, y)
        for _ in range(200):
            target = frame.world(rng.uniform([-55, -45], [45, 45])).round(1)
            dest = frame.world(frame.local(w) + rng.uniform([-88, -55], [80, 65])).round(1)
            if (
                min(np.linalg.norm(p - target) for p in (w, dest)) < 144
                or np.linalg.norm(w - dest) < 36
                or np.linalg.norm(y - target) < 24
                or transfer.segment_distance(w, y, target) < 125
            ):
                continue
            try:
                transfer.plan(w, y, target)
                pour_plan(w, target, dest)
            except ValueError:
                continue
            yield [p.tolist() for p in (w, y, target, dest)]
            w, y = dest, target
            break
        else:
            raise ValueError(f"No feasible layout at {i}")


def replay(layout):
    white, yellow, target, dest = np.array(layout)
    right = transfer.verify(transfer.plan(white, yellow, target), white, yellow, target)
    left = pour_verify(pour_plan(white, target, dest), white, target, dest)
    return {"layout": layout, "right": right, "left": left}


def sweep(path, reference, seed, count, jobs):
    from concurrent.futures import ProcessPoolExecutor

    register_left(reference)
    with ProcessPoolExecutor(jobs, initializer=register_left, initargs=(reference,)) as pool:
        pending = [pool.submit(replay, row) for row in layouts(seed, count)]
        results = [job.result() for job in pending]
    path.write_text(json.dumps(results, allow_nan=False, indent=2))
