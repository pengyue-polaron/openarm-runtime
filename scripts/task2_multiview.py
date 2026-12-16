"""Read canonical v3 episodes and feed the five-view converter with LEFT wrist FK.

Only calibration metadata is expanded. Images and labels stay indexed by their
source episode/frame in v3. All views of an episode share the same split key.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from openarm_runtime.contracts import FEATURE_NAMES
from openarm_runtime.control.depth_scene import ROLES, ROOT


def episodes(dataset):
    import pyarrow.dataset as ds

    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 30:
        raise ValueError("Expected 30 Hz LeRobot v3.0")
    keys = info["features"]
    for field in ["observation.state", "action"]:
        if tuple(keys[field]["names"]) != FEATURE_NAMES:
            raise ValueError(f"Unexpected {field} order")
    for role in (*ROLES, "wrist_left", "wrist_right"):
        if keys["observation.images." + role]["shape"] != [480, 640, 3]:
            raise ValueError(f"Unexpected resolution: {role}")
    table = ds.dataset(dataset / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "observation.state", "action", "task_index"]
    )
    if len(table) != info["total_frames"]:
        raise ValueError("v3 frame count mismatch")
    table = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    indices = table["episode_index"].to_numpy()
    if not np.array_equal(np.unique(indices), np.arange(info["total_episodes"])):
        raise ValueError("v3 episode IDs")
    for i in range(info["total_episodes"]):
        frame = table.filter(indices == i)
        if not np.array_equal(frame["frame_index"].to_numpy(), np.arange(len(frame))):
            raise ValueError(f"Episode {i} frame index mismatch")
        if set(frame["task_index"].to_pylist()) != {0}:
            raise ValueError("Expected a single Task 2 prompt")
        state, action = (np.array(frame[k].to_pylist()) for k in ("observation.state", "action"))
        for vector in (state, action):
            if (
                vector.shape != (len(frame), 16)
                or not np.isfinite(vector).all()
                or np.max(abs(vector[:, [6, 14]])) > 55
            ):
                raise ValueError(f"Episode {i} invalid bimanual vector")
        yield i, state, action


class LeftFK:
    """The legacy converter passes side='right' unconditionally."""

    def __init__(self, fk):
        self.fk = fk

    def hand_to_base(self, joints, *, side, degrees):
        return self.fk.hand_to_base(joints, side="left", degrees=degrees)


def expand(dataset, robot_root, calibration):
    from openarm_runtime.collection.campaign import TASK

    sys.path.insert(0, str(robot_root / "data_pipeline"))
    from convert_openarm_multiview import LightweightOpenArmFK, expand_multiview_episode

    fk = LeftFK(LightweightOpenArmFK(robot_root / "assets/openarm/v10_follower.urdf"))
    if "xarm_left_hand" not in fk.fk.joints_by_child:
        raise ValueError("Missing xarm_left_hand")
    if set(calibration["external"]["task2"]) != set(ROLES):
        raise ValueError("Require five external roles keyed by recorded camera name")
    if calibration["wrist"]["wrist_left"].get("calibrated") is not True:
        raise ValueError("Require calibrated wrist_left T_wrist_to_hand")
    for i, state, action in episodes(dataset):
        key = f"{dataset.name}_{i:06d}"
        views = expand_multiview_episode(
            key, TASK, "task2", "wrist_left", state[:, :7], calibration, fk
        )
        for view in views:
            yield {
                **view,
                "split_key": key,
                "episode_index": i,
                "agent_key": "observation.images." + view["cam_id"],
                "wrist_key": "observation.images.wrist_left",
                "state": state,
                "action": action,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--robot-root", type=Path, default=ROOT)
    p.add_argument("--calibration", type=Path)
    args = p.parse_args()
    if args.calibration:
        data = expand(args.dataset, args.robot_root, json.loads(args.calibration.read_text()))
        print(json.dumps({"expanded_views": sum(1 for _ in data)}))
    else:
        sizes = [len(state) for _, state, _ in episodes(args.dataset)]
        print(
            json.dumps(
                {
                    "episodes": len(sizes),
                    "frames": sum(sizes),
                    "lengths": sizes,
                    "calibration_applied": False,
                }
            )
        )
