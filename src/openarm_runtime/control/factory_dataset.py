"""Render synchronized simulator state into the runtime's native seven-view v3 schema."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from ..contracts import FEATURE_NAMES
from .depth_scene import ROLES
from .virtual_scan import calibration, cameras

VIEWS = (*ROLES, "wrist_left", "wrist_right")
KEY = "observation.images."
PROMPTS = {
    "task1": "Extract the {color} tube, set it on the desk and insert it back into the rack.",
    "task2": "Pour the beads from White into Yellow, then from Yellow back into White.",
    "task3": "Hang the amber mug on peg {peg}, then unhang it and set it down on the desk.",
}


def station(task, metrics):
    if task == "task1":
        from .route_a_sim import CASES, model_for

        return model_for(CASES[0].scene(), 0)
    if task == "task2":
        from .reciprocal import station as pour

        return pour(metrics["diameter"], 0.85)
    from .hang_factory import HANG
    from .hang_sim import station as hang

    return hang(HANG, 0.85)


def vectors(twin, task, qpos, command):
    state = []
    action = []
    for side, offset in (("left", 0), ("right", 8)):
        j8 = twin.kinematics.gripper_open_frac_to_j8_rad
        grip = np.mean(qpos[twin._finger_qpos[side]]) / 0.044
        q = qpos[twin._qpos_idx[side]]
        if task == "task2":
            from .reciprocal import BIAS

            q = q - BIAS[side]
        state.extend([*q, j8(side, grip)])
        action.extend([*command[offset : offset + 7], j8(side, command[offset + 7])])
    return np.degrees([state, action]).astype(np.float32)


def camera_spec(task, renderer, d, role):
    f, T = calibration(renderer)
    spec = {"K": [[f, 0, 320], [0, f, 240], [0, 0, 1]]}
    if role in ROLES:
        return dict(spec, T_cam_to_base=T.tolist())
    side = role.split("_")[1]
    hand = d.body(f"xarm_{side}_hand")
    H = np.eye(4)
    H[:3, :3] = hand.xmat.reshape(3, 3)
    H[:3, 3] = hand.xpos
    base = np.zeros(3)
    if task == "task2":
        from .reciprocal import BIAS, dp

        base = (dp.LEFT_BASE if side == "left" else dp.BASE) * 0.001
        bias = BIAS[side]
    else:
        bias = np.zeros(7)
    return dict(
        spec,
        T_wrist_to_hand=(np.linalg.inv(H) @ T).tolist(),
        base_m=base.tolist(),
        bias_rad=bias.tolist(),
    )


def render(task, path, rig):
    with np.load(path) as trace:
        metrics = json.loads(str(trace["metrics"]))
        qpos, commands = trace["qpos"], trace["commands"]
    twin = station(task, metrics)
    m, d = twin.model, twin.data
    m.vis.quality.offsamples = 0
    m.vis.map.znear = 0.001
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    views = list(cameras({"task1": "insert", "task2": "pour", "task3": "hang"}[task]))
    if task == "task1":
        for cam in views:
            cam.lookat[:] = [0.265, -0.07, 0.35]
    views.extend(VIEWS[-2:])
    with mj.Renderer(m, height=480, width=640) as renderer:
        for i, (q, cmd) in enumerate(zip(qpos, commands, strict=True)):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            state, action = vectors(twin, task, q, cmd)
            frame = {
                "observation.state": state,
                "action": action,
                "task": PROMPTS[task].format(**metrics),
            }
            for role, cam in zip(VIEWS, views, strict=True):
                renderer.update_scene(d, camera=cam, scene_option=opt)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                if not i:
                    group = rig["external"][task] if role in ROLES else rig["wrist"]
                    group[role] = camera_spec(task, renderer, d, role)
                frame[KEY + role] = renderer.render()
            yield frame


def export(paths, output, task):
    from embodied_ops.datasets.lerobot import validate_lerobot_v3_dataset
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        k: {"dtype": "float32", "shape": (16,), "names": list(FEATURE_NAMES)}
        for k in ("observation.state", "action")
    }
    for role in VIEWS:
        features[KEY + role] = {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        }
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    staging = output.with_name("." + task + ".building")
    dataset = LeRobotDataset.create(
        repo_id="local/openarm_sim_" + task,
        root=staging,
        robot_type="openarm_bimanual_sim",
        fps=30,
        features=features,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="veryfast", crf=17, g=15),
        streaming_encoding=True,
        encoder_threads=1,
        encoder_queue_maxsize=12,
    )
    total = 0
    rig = {"external": {task: {}}, "wrist": {}, "simulation": True, "units": "degrees"}
    try:
        for path in paths:
            for frame in render(task, path, rig):
                dataset.add_frame(frame)
                total += 1
                if total % 300 == 0:
                    print(task, total, file=sys.stderr, flush=True)
            dataset.save_episode()
    finally:
        dataset.finalize()
    validate_lerobot_v3_dataset(
        staging,
        expected_episodes=len(paths),
        expected_frames=total,
        required_stat_features=features,
    )
    (staging / "meta/sim_calibration.json").write_text(json.dumps(rig, indent=2))
    staging.rename(output)
    return total
