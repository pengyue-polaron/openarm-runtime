"""Replay accepted motion traces as synchronized five-view LeRobot v3 episodes."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from embodied_ops.datasets.lerobot import validate_lerobot_v3_dataset
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from render_tabletop import detailed

from openarm_runtime.control.virtual_scan import LAYOUTS, build, cameras

TASKS = {
    "insert": "Insert the red tube in hole 1 with the right arm.",
    "pour": "Pour all beads from white to yellow with the left arm and return the white cup.",
    "hang": "Hang the mug on peg 2 with the right arm.",
}
H, W = 240, 320
KEYS = [f"observation.images.view_{i}" for i in range(5)]


def export(source, output, task, limit):
    paths = [
        p for p in sorted(source.glob(f"{task}_*.json")) if json.loads(p.read_text())["accepted"]
    ][:limit]
    if not paths:
        raise ValueError("no accepted trials")
    names = [f"joint_{i}_rad" for i in range(1, 8)] + ["gripper_fraction"]
    features = {
        k: {"dtype": "float32", "shape": (8,), "names": names}
        for k in ["observation.state", "action"]
    }
    features.update(
        {
            k: {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
            for k in KEYS
        }
    )
    dataset = LeRobotDataset.create(
        repo_id=f"local/openarm_sim_{task}",
        root=output,
        robot_type="openarm_sim_active_arm",
        fps=30,
        features=features,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="veryfast", crf=17, g=15),
        streaming_encoding=True,
        encoder_threads=1,
    )
    twin = build(task, LAYOUTS[task], visual=detailed)
    m, d = twin.model, twin.data
    m.vis.quality.offsamples = 0
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[5] = 0
    views = list(cameras(task))
    total = 0
    with mj.Renderer(m, height=H, width=W) as renderer:
        for file in paths:
            with np.load(file.with_suffix(".npz")) as data:
                states = data["state"].astype(np.float32)
                actions = data["action"].astype(np.float32)
                positions = data["qpos"]
                if not len(actions) == len(states) == len(positions):
                    raise ValueError(f"trace mismatch: {file}")
                for i in range(0, len(actions), 5):
                    d.qpos[:] = positions[i]
                    mj.mj_forward(m, d)
                    frame = {
                        "observation.state": states[i],
                        "action": actions[i],
                        "task": TASKS[task],
                    }
                    for key, cam in zip(KEYS, views, strict=True):
                        renderer.update_scene(d, camera=cam, scene_option=opt)
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                        frame[key] = renderer.render()
                    dataset.add_frame(frame)
                    total += 1
                dataset.save_episode()
                print(file.stem, total, flush=True)
    dataset.finalize()
    validate_lerobot_v3_dataset(output, expected_episodes=len(paths), expected_frames=total)
    (output / "meta/sources.json").write_text(json.dumps([p.stem for p in paths]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    export(args.source, args.output, args.task, args.limit)
