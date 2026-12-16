"""7 real cameras + offline Task 1 fits. No policy connection or motor client."""

import argparse
import csv
import json
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.camera_service import _preview_health
from openarm_runtime.collection.autonomous import record_episode
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.raw_recording import RawEpisodeRecorder
from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import hybrid
from openarm_runtime.control import side_transfer as side
from openarm_runtime.control.precision_hover import snapshot
from openarm_runtime.control.side_clearance import Neighbors
from openarm_runtime.control.tube_alignment import TubeFitter

clock = time.monotonic_ns


class ReplayClock:
    """No socket. Nearest tick on a 150 Hz clock with dummy bimanual data."""

    def call(self, name, *, target_ns, **after):
        if name != "command_sample":
            raise AssertionError(name)
        t = round(round(target_ns * 150 / 1e9) * 1e9 / 150)
        time.sleep(0.002)
        return {"state_ns": t, "monotonic_ns": t, "state_rad": [0.0] * 16, "action_rad": [0.0] * 16}


def workload(root, cfg):
    def views(label):
        return {k: np.array(Image.open(root / "red1" / f"{label}_{k}.png")) for k in d.ROLES}

    req = json.loads((root / "check.log").read_text().split("Verified request ")[1].splitlines()[0])
    src = req["scene"]
    scene = d.Scene(
        d.Pose(**src["rack"]),
        tuple(src["heights"]),
        tuple(d.Tube(d.Pose(**t["pose"]), t["color"], t["hole"]) for t in src["tubes"]),
    )
    fit = TubeFitter(
        json.loads((root / "parked/role_factory_calibration.json").read_text()),
        scene.holes[0] * 1000,
        [views("pre")],
    )
    images = [views(f"hover_{j}") for j in range(5)]
    ctrl = hybrid.Insertion(
        scene,
        req["index"],
        fit,
        cfg,
        None,
        extract=False,
        grasp_z_m=side.HEIGHT,
        clamp_frac=0.05,
        guard=None,
    )
    ctrl.middle = False
    ctrl.target = d.Pose(*scene.holes[0, :2], d.DESK + 0.006)
    ctrl.cad = Neighbors(scene, req["index"])
    motion, ends = side.plan(ctrl.source, ctrl.target, False)

    def check(stage):
        start = motion.samples[ends["grasp"]]
        pick = side.KIN.forward_kinematics("right", start.q_right)
        with stage("plan_pickup"):
            parts = list(side.pickup(start, pick, ctrl.target, False))
        for *_, m in parts:
            ctrl.check_path(m)

    return fit, images, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--scan", type=Path, default=Path.home() / "scans/task1_hybrid2b")
    p.add_argument("--seconds", type=float, default=45.0)
    p.add_argument("--delay-ms", type=int, default=0)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False, parents=True)
    cfg = load_collection_config(Path("configs/collection/real2sim_7cam.toml"))
    roles = cfg.record_camera_roles
    cv2.setNumThreads(1)
    fit, images, check = workload(args.scan, cfg)
    print(
        "CPU", len(os.sched_getaffinity(0)), "cv2 threads", cv2.getNumThreads(), "pid", os.getpid()
    )
    trace, stages, writes = [], [], []
    capture = RawCameraBridgeClient.capture
    add = RawEpisodeRecorder.add_sample

    def timed_read(cam, **kwargs):
        before = clock()
        frames = capture(cam, **kwargs)
        if cam is not camera:
            meta = [frames[r].metadata for r in roles]
            trace.append(
                [
                    before,
                    clock(),
                    *[m.source_sequence for m in meta],
                    *[m.monotonic_ns for m in meta],
                ]
            )
        return frames

    def timed_write(sink, *a, **kw):
        before = clock()
        if args.delay_ms and len(writes) in (120, 820):
            time.sleep(args.delay_ms / 1000)
        add(sink, *a, **kw)
        writes.append([before, clock()])

    @contextmanager
    def stage(name):
        t = clock()
        cpu = time.process_time_ns()
        yield
        stages.append([name, t, clock(), time.process_time_ns() - cpu])

    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        RawCameraBridgeClient(cfg.system) as camera,
        patch.object(RawCameraBridgeClient, "capture", timed_read),
        patch.object(RawEpisodeRecorder, "add_sample", timed_write),
    ):
        cfg = replace(cfg, dataset_root=Path(tmp) / "datasets")

        def stats(label):
            code, health = _preview_health(cfg.system)
            (out / f"{label}.json").write_text(json.dumps(health, indent=2))
            assert code == 200
            assert health["ok"]
            return {r: health["streams"][r]["capture"]["kernel_drops"] for r in roles}

        before = stats("before")
        # Include the first synchronous preflight read, exclude the foreground observer.
        with record_episode(
            ReplayClock(), cfg, "camera_stress", "synthetic state, no motion", defer_export=True
        ) as take:
            deadline = clock() + args.seconds * 1e9
            j = 0
            while clock() < deadline:
                if j % 5 == 0:
                    with stage("pickup_path_checks"):
                        check(stage)
                with stage("snapshots"):
                    for _ in range(3):
                        snapshot(camera, cfg)
                # Red is absent. Exercise the exact solver on archived real hover silhouettes.
                yaw = 25
                for k, im in enumerate(images):
                    with stage("fit"):
                        obs = fit.fit(
                            im, [0, 0, 15 if k == 0 else 6.5, 0, 0, yaw], split_handle=True
                        )
                    yaw = obs.yaw
                    if obs.residual > 2.5:
                        raise ValueError(obs)
                j += 1
        after = stats("after")
        doc = json.loads((take / "episode.json").read_text())
        count = sum(1 for _ in (take / "samples.jsonl").open())
        assert count == doc["sampled_frames"] == len(writes)
        print("Recorded bytes", (take / "frames.bin").stat().st_size)
    for file, header, rows in (
        ("reads", ["start_ns", "end_ns", *roles, *[r + "_ns" for r in roles]], trace),
        ("writes", ["start_ns", "end_ns"], writes),
        ("stages", ["name", "start_ns", "end_ns", "cpu_ns"], stages),
    ):
        with (out / f"{file}.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def metrics(vals):
        return np.round(np.percentile(vals, [50, 95, 99, 100]), 3).tolist()

    data = np.array(trace)
    seq = data[:, 2:9]
    stamps = data[:, 9:]
    h = doc["episode_health"]
    totals = {
        "frames": count,
        "seconds": (writes[-1][1] - writes[0][0]) / 1e9,
        "fit_count": j * 5,
        "health": h,
        "kernel_drops": {r: after[r] - before[r] for r in roles},
        "write_ms": metrics([(b - a) / 1e6 for a, b in writes]),
        "read_ms": metrics((data[:, 1] - data[:, 0]) / 1e6),
        "camera_spread_ms": metrics(np.ptp(stamps, axis=1) / 1e6),
        "oldest_ms": metrics((data[:, 1] - stamps.min(1)) / 1e6),
        "gap_rows": (np.where(np.any(np.diff(seq, axis=0) != 1, axis=1))[0] + 1).tolist(),
        "role_period_ms": np.round(np.mean(np.diff(stamps, axis=0), axis=0) * 1e-6, 5).tolist(),
    }
    for key in {r[0] for r in stages}:
        totals[key + "_ms"] = metrics([(b - a) / 1e6 for n, a, b, c in stages if n == key])
        totals[key + "_cores"] = metrics([c / (b - a) for n, a, b, c in stages if n == key])
    (out / "results.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    main()
