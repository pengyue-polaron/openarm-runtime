"""Decode every seven-view v3 frame and run the G³VLA converter for both wrists."""

import argparse
import json
import sys
from pathlib import Path

import av
import mujoco as mj
import numpy as np
import pyarrow.dataset as ds
from embodied_ops.datasets.lerobot import validate_lerobot_v3_dataset

from openarm_runtime.contracts import FEATURE_NAMES
from openarm_runtime.control.depth_scene import ROLES, ROOT
from openarm_runtime.control.factory_dataset import KEY, VIEWS, station


class RegisteredFK:
    """Adapt the converter's fixed right-hand call to the selected wrist and station."""

    def __init__(self, fk, arm, spec):
        self.fk, self.arm, self.spec = fk, arm, spec

    def hand_to_base(self, q, *, side, degrees):
        if not degrees or side != "right":
            raise ValueError("Unexpected converter convention")
        H = self.fk.hand_to_base(np.radians(q) + self.spec["bias_rad"], self.arm, degrees=False)
        H[:3, 3] += self.spec["base_m"]
        return H


def check(condition, label):
    if not condition:
        raise ValueError(label)


def convert(root, task, robot_root):
    sys.path.insert(0, str(robot_root / "data_pipeline"))
    from convert_openarm_multiview import (
        LightweightOpenArmFK,
        expand_multiview_episode,
        validate_stream_timestamps,
    )

    fk = LightweightOpenArmFK(robot_root / "assets/openarm/v10_follower.urdf")
    dataset = root / "datasets" / task
    rig = json.loads((dataset / "meta/sim_calibration.json").read_text())
    summary = validate_lerobot_v3_dataset(
        dataset, required_stat_features=["action", "observation.state", *[KEY + k for k in VIEWS]]
    )
    info = summary.info
    check(info["fps"] == 30 and rig["units"] == "degrees" and rig["simulation"], "metadata")
    check(set(summary.video_keys) == {KEY + k for k in VIEWS}, "roles")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        check(
            tuple(feature["names"]) == FEATURE_NAMES
            and feature["shape"] == [16]
            and feature["dtype"] == "float32",
            key,
        )
    stamps = {}
    for role in VIEWS:
        check(info["features"][KEY + role]["shape"] == [480, 640, 3], role)
        ts = []
        for video in sorted((dataset / "videos" / (KEY + role)).glob("*/*.mp4")):
            with av.open(str(video)) as source:
                start = len(ts) / 30
                for frame in source.decode(video=0):
                    check((frame.width, frame.height) == (640, 480) and frame.pts is not None, role)
                    ts.append(start + frame.time)
        check(
            len(ts) == summary.total_frames
            and np.allclose(ts, np.arange(len(ts)) / 30, rtol=0, atol=1e-5),
            role + " PTS",
        )
        stamps[role] = np.asarray(ts)
    timing = validate_stream_timestamps(stamps)
    check(timing["pass"], "stream timestamps")
    table = (
        ds.dataset(dataset / "data", format="parquet").to_table().sort_by([("index", "ascending")])
    )
    episodes = (
        ds.dataset(dataset / "meta/episodes", format="parquet")
        .to_table()
        .sort_by([("episode_index", "ascending")])
    )
    for i, meta in enumerate(episodes.to_pylist()):
        n = meta["length"]
        data = table.slice(meta["dataset_from_index"], n)
        check(
            np.array_equal(data["frame_index"].to_numpy(), np.arange(n))
            and set(data["episode_index"].to_pylist()) == {i},
            "index",
        )
        check(np.allclose(data["timestamp"].to_numpy(), np.arange(n) / 30), "time")
        prompt = summary.tasks[data["task_index"][0].as_py()]
        check(meta["tasks"] == [prompt] and len(set(data["task_index"].to_pylist())) == 1, "task")
        for role in VIEWS:
            prefix = "videos/" + KEY + role + "/"
            check(
                abs((meta[prefix + "to_timestamp"] - meta[prefix + "from_timestamp"]) * 30 - n)
                < 0.01,
                role,
            )
        state, action = (
            np.array(data[k].to_pylist(), np.float32) for k in ("observation.state", "action")
        )
        for vec in (state, action):
            check(
                vec.shape == (n, 16)
                and np.isfinite(vec).all()
                and np.max(abs(vec[:, [6, 14]])) <= 55,
                "invalid joint vector",
            )
        with np.load(root / "traces" / task / f"{i:04}.npz") as trace:
            twin = station(task, json.loads(str(trace["metrics"])))
            poses = trace["qpos"]
        expected = np.tile(np.eye(4), (2, n, 1, 1))
        for j, q in enumerate(poses):
            twin.data.qpos[:] = q
            mj.mj_forward(twin.model, twin.data)
            for k, role in enumerate(VIEWS[-2:]):
                cam = twin.data.cam(role)
                expected[k, j, :3, :3] = cam.xmat.reshape(3, 3) * [1, -1, -1]
                expected[k, j, :3, 3] = cam.xpos
        for k, side in enumerate(("left", "right")):
            wrist = "wrist_" + side
            adapter = RegisteredFK(fk, side, rig["wrist"][wrist])
            split = f"{task}_{i:04}"
            views = expand_multiview_episode(
                split + "_" + side, prompt, task, wrist, state[:, 8 * k : 8 * k + 7], rig, adapter
            )
            check(len(views) == 5 and {v["cam_id"] for v in views} == set(ROLES), "expansion")
            for view in views:
                for name in ("agent", "wrist"):
                    for field, shape in (("extrinsic", (n, 4, 4)), ("intrinsics", (3, 3))):
                        val = view[name + "_" + field]
                        check(
                            val.shape == shape
                            and val.dtype == np.float32
                            and np.isfinite(val).all(),
                            name + field,
                        )
                check(
                    np.allclose(view["wrist_extrinsic"], expected[k], atol=2e-5, rtol=0),
                    wrist + " FK",
                )
                yield dict(
                    **view,
                    split_key=split,
                    agent_key=KEY + view["cam_id"],
                    wrist_key=KEY + wrist,
                    state=state,
                    action=action,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", choices=["task1", "task2", "task3"])
    p.add_argument("--root", type=Path, default=Path("outputs/all3_autofactory_sim"))
    p.add_argument("--robot-root", type=Path, default=ROOT)
    args = p.parse_args()
    for task in args.tasks:
        sizes = [v["num_frames"] for v in convert(args.root, task, args.robot_root)]
        print(
            json.dumps(
                {
                    "task": task,
                    "views": len(sizes),
                    "frames": sum(sizes) // 10,
                    "decoded": sum(sizes) // 10 * 7,
                }
            ),
            flush=True,
        )
